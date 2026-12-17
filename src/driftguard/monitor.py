from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from driftguard.batch import EventBatch
from driftguard.slices import Slice, find_degradation_slices, find_drift_slices
from driftguard.stats import (
    ADWIN,
    PageHinkley,
    SlidingWindowReservoir,
    bin_proportions,
    js_from_proportions,
    ks_2samp,
    median_bandwidth,
    mmd_permutation_test,
    psi_from_proportions,
    reference_edges,
)

SCORE_COLUMN = "_score"


@dataclass(frozen=True)
class MonitorConfig:
    reference_size: int = 2000
    window: int = 1000
    sample_size: int = 400
    min_samples: int = 400
    check_every: int = 250
    bins: int = 10
    ks_alpha: float = 0.001
    psi_threshold: float = 0.2
    js_threshold: float = 0.05
    mmd_alpha: float = 0.01
    mmd_samples: int = 200
    mmd_permutations: int = 100
    mmd_confirmations: int = 2
    adwin_delta: float = 0.002
    ph_delta: float = 0.05
    ph_threshold: float = 100.0
    slice_delay: int = 500
    slice_cooldown: int = 2000
    min_labelled_for_error_slices: int = 100


@dataclass(frozen=True)
class MetricPoint:
    ts: float
    seq: int
    feature: str
    detector: str
    statistic: float
    p_value: float | None
    drifted: bool


@dataclass(frozen=True)
class Alert:
    ts: float
    seq: int
    detector: str
    feature: str | None
    statistic: float
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SliceReport:
    ts: float
    seq: int
    kind: str
    triggers: tuple[str, ...]
    sample_size: int
    base_rate: float
    slices: tuple[Slice, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "triggers": list(self.triggers),
            "sample_size": self.sample_size,
            "base_rate": self.base_rate,
            "slices": [s.to_dict() for s in self.slices],
        }


@dataclass
class MonitorOutput:
    metrics: list[MetricPoint] = field(default_factory=list)
    alerts: list[Alert] = field(default_factory=list)
    slice_reports: list[SliceReport] = field(default_factory=list)

    def extend(self, other: MonitorOutput) -> None:
        self.metrics += other.metrics
        self.alerts += other.alerts
        self.slice_reports += other.slice_reports


class DriftMonitor:
    """Per-model drift state machine.

    The first ``reference_size`` events freeze the reference. Afterwards a sliding-window reservoir
    sample is compared to the reference every ``check_every`` events (KS, PSI, JS per input and per
    score column, MMD on embeddings). ADWIN and Page-Hinkley run per event on the confidence stream
    and, when labels exist, on the error stream. Alerts are edge-triggered; each incident schedules
    one root-cause slice analysis once ``slice_delay`` further events have accumulated.
    """

    def __init__(
        self,
        feature_names: Sequence[str],
        embedding_dim: int = 0,
        config: MonitorConfig | None = None,
        seed: int = 0,
    ) -> None:
        self.cfg = config or MonitorConfig()
        self.features = list(feature_names)
        self.columns = [*self.features, SCORE_COLUMN]
        self.emb_dim = embedding_dim
        self._rng = np.random.default_rng(seed)
        self._seq = 0
        self._ref_rows: list[np.ndarray] = []
        self._ref_fill = 0
        self._ref: np.ndarray | None = None
        self._ref_emb: np.ndarray | None = None
        self._edges: list[np.ndarray] = []
        self._ref_props: list[np.ndarray] = []
        self._sigma = 1.0
        self._conf_q10 = 0.0
        # reservoir row layout: columns | error | embedding
        width = len(self.columns) + 1 + embedding_dim
        self._reservoir = SlidingWindowReservoir(
            self.cfg.window, self.cfg.sample_size, width, seed=seed + 1
        )
        self._until_check = self.cfg.check_every
        self._active: set[tuple[str, str | None]] = set()
        self._mmd_streak = 0
        self._online = {
            "adwin_confidence": ADWIN(self.cfg.adwin_delta),
            "ph_confidence": PageHinkley(self.cfg.ph_delta, self.cfg.ph_threshold, "decrease"),
            "adwin_error": ADWIN(self.cfg.adwin_delta),
            "ph_error": PageHinkley(self.cfg.ph_delta, self.cfg.ph_threshold, "increase"),
        }
        self._pending: dict[str, int] = {}
        self._pending_since = 0
        self._last_slice_seq = -(10**12)

    @property
    def seq(self) -> int:
        return self._seq

    @property
    def reference_ready(self) -> bool:
        return self._ref is not None

    def observe(self, batch: EventBatch) -> MonitorOutput:
        out = MonitorOutput()
        n = len(batch)
        if n == 0:
            return out
        if batch.features.shape[1] != len(self.features):
            raise ValueError("feature width does not match monitor schema")
        score = batch.score.astype(float)
        confidence = np.maximum(score, 1.0 - score)
        error = np.where(
            np.isnan(batch.label), np.nan, ((score >= 0.5) != (batch.label >= 0.5)).astype(float)
        )
        self._run_online(confidence, error, batch.ts, out)

        columns = np.column_stack((batch.features, score))
        emb = (
            batch.embedding
            if batch.embedding is not None and self.emb_dim
            else np.zeros((n, self.emb_dim))
        )
        rows = np.column_stack((columns, error, emb))
        pos = 0
        while pos < n:
            if self._ref is None:
                take = min(n - pos, self.cfg.reference_size - self._ref_fill)
                self._ref_rows.append(rows[pos : pos + take])
                self._ref_fill += take
                pos += take
                if self._ref_fill == self.cfg.reference_size:
                    self._freeze_reference()
                continue
            take = min(n - pos, self._until_check)
            self._reservoir.push_many(rows[pos : pos + take])
            pos += take
            self._until_check -= take
            if self._until_check == 0:
                self._until_check = self.cfg.check_every
                at = self._seq + pos
                self._check(at, float(batch.ts[pos - 1]), out)
        self._seq += n
        return out

    def _run_online(
        self, confidence: np.ndarray, error: np.ndarray, ts: np.ndarray, out: MonitorOutput
    ) -> None:
        ac, pc = self._online["adwin_confidence"], self._online["ph_confidence"]
        ae, pe = self._online["adwin_error"], self._online["ph_error"]
        for i, (c, e) in enumerate(zip(confidence.tolist(), error.tolist(), strict=True)):
            seq = self._seq + i + 1
            fired = []
            if ac.update(c):
                fired.append(("adwin_confidence", ac.mean))
            if pc.update(c):
                fired.append(("ph_confidence", c))
            if not math.isnan(e):
                if ae.update(e):
                    fired.append(("adwin_error", ae.mean))
                if pe.update(e):
                    fired.append(("ph_error", e))
            for name, stat in fired:
                out.alerts.append(Alert(float(ts[i]), seq, name, None, float(stat)))
                self._note_incident(name, seq)

    def _note_incident(self, trigger: str, seq: int) -> None:
        if seq - self._last_slice_seq < self.cfg.slice_cooldown:
            return
        if not self._pending:
            self._pending_since = seq
        self._pending.setdefault(trigger, seq)

    def _freeze_reference(self) -> None:
        ref_rows = np.vstack(self._ref_rows)
        self._ref_rows = []
        ncol = len(self.columns)
        self._ref = ref_rows[:, :ncol]
        self._ref_emb = ref_rows[:, ncol + 1 :] if self.emb_dim else None
        self._edges = [reference_edges(self._ref[:, j], self.cfg.bins) for j in range(ncol)]
        self._ref_props = [bin_proportions(self._ref[:, j], e) for j, e in enumerate(self._edges)]
        score = self._ref[:, -1]
        self._conf_q10 = float(np.quantile(np.maximum(score, 1.0 - score), 0.10))
        if self._ref_emb is not None:
            self._sigma = median_bandwidth(self._ref_emb, self._rng)

    def _check(self, seq: int, ts: float, out: MonitorOutput) -> None:
        assert self._ref is not None
        if len(self._reservoir) < self.cfg.min_samples:
            return
        sample = self._reservoir.sample()
        ncol = len(self.columns)
        cur = sample[:, :ncol]
        alpha = self.cfg.ks_alpha / ncol
        seen: set[tuple[str, str | None]] = set()

        def flag(
            key: tuple[str, str | None], on: bool, stat: float, detail: dict[str, Any]
        ) -> None:
            if not on:
                return
            seen.add(key)
            if key not in self._active:
                out.alerts.append(Alert(ts, seq, key[0], key[1], stat, detail))
                self._note_incident(key[0], seq)

        for j, name in enumerate(self.columns):
            ks = ks_2samp(cur[:, j], self._ref[:, j])
            q = bin_proportions(cur[:, j], self._edges[j])
            psi = psi_from_proportions(self._ref_props[j], q)
            js = js_from_proportions(self._ref_props[j], q)
            ks_on, psi_on, js_on = (
                ks.pvalue < alpha,
                psi >= self.cfg.psi_threshold,
                js >= self.cfg.js_threshold,
            )
            out.metrics += [
                MetricPoint(ts, seq, name, "ks", ks.statistic, ks.pvalue, ks_on),
                MetricPoint(ts, seq, name, "psi", psi, None, psi_on),
                MetricPoint(ts, seq, name, "js", js, None, js_on),
            ]
            flag(
                ("feature_drift", name),
                ks_on and psi_on,
                psi,
                {"ks": ks.statistic, "ks_p": ks.pvalue, "psi": psi, "js": js},
            )

        if self._ref_emb is not None:
            take = self.cfg.mmd_samples
            cur_emb = sample[:, ncol + 1 :]
            a = cur_emb[self._rng.choice(len(cur_emb), min(take, len(cur_emb)), replace=False)]
            b = self._ref_emb[self._rng.choice(len(self._ref_emb), take, replace=False)]
            mmd = mmd_permutation_test(a, b, self._sigma, self._rng, self.cfg.mmd_permutations)
            significant = mmd.pvalue < self.cfg.mmd_alpha
            self._mmd_streak = self._mmd_streak + 1 if significant else 0
            on = self._mmd_streak >= self.cfg.mmd_confirmations
            out.metrics.append(
                MetricPoint(ts, seq, "_embedding", "mmd", mmd.statistic, mmd.pvalue, on)
            )
            flag(("mmd", None), on, mmd.statistic, {"p_value": mmd.pvalue})

        self._active = seen
        self._maybe_slice(seq, ts, sample, out)

    def _maybe_slice(self, seq: int, ts: float, sample: np.ndarray, out: MonitorOutput) -> None:
        if not self._pending or seq - self._pending_since < self.cfg.slice_delay:
            return
        triggers = tuple(sorted(self._pending))
        self._pending = {}
        self._last_slice_seq = seq
        nf = len(self.features)
        cur_x = sample[:, :nf]
        error = sample[:, nf + 1]
        score = sample[:, nf]
        if any(t in ("feature_drift", "mmd") for t in triggers):
            assert self._ref is not None
            ref_idx = self._rng.choice(
                len(self._ref), min(len(self._ref), len(sample)), replace=False
            )
            slices = find_drift_slices(self._ref[ref_idx, :nf], cur_x, self.features)
            out.slice_reports.append(
                SliceReport(ts, seq, "drift", triggers, len(sample), 0.5, tuple(slices))
            )
        if any(t.endswith("_error") for t in triggers):
            labelled = ~np.isnan(error)
            if labelled.sum() >= self.cfg.min_labelled_for_error_slices:
                bad = error[labelled]
                slices = find_degradation_slices(cur_x[labelled], bad, self.features)
                out.slice_reports.append(
                    SliceReport(
                        ts,
                        seq,
                        "error",
                        triggers,
                        int(labelled.sum()),
                        float(bad.mean()),
                        tuple(slices),
                    )
                )
        elif any(t.endswith("_confidence") for t in triggers):
            low = np.maximum(score, 1.0 - score) <= self._conf_q10
            slices = find_degradation_slices(cur_x, low, self.features)
            out.slice_reports.append(
                SliceReport(
                    ts,
                    seq,
                    "low_confidence",
                    triggers,
                    len(sample),
                    float(low.mean()),
                    tuple(slices),
                )
            )
