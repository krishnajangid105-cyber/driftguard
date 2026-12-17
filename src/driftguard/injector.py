from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from driftguard.batch import EventBatch

DriftKind = Literal["none", "covariate", "prior", "concept"]


@dataclass(frozen=True)
class DriftSpec:
    """Drift to apply to the labelled stream.

    covariate: shift ``feature`` by ``magnitude`` standard deviations, optionally only where
        ``slice_feature > slice_threshold``; P(y|x) is unchanged.
    prior: positive-class prior becomes ``0.5 + magnitude / 2`` (rejection sampling keeps P(x|y)).
    concept: P(y|x) changes by moving the label weight of ``feature`` from w to
        w * (1 - 2 * magnitude); P(x) is unchanged and the deployed model is not updated.
    """

    kind: DriftKind = "none"
    magnitude: float = 0.0
    feature: int = 0
    slice_feature: int | None = None
    slice_threshold: float = 0.0


NO_DRIFT = DriftSpec()


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


class SyntheticStream:
    """Binary-classification event generator with a fixed deployed model."""

    def __init__(
        self,
        n_features: int = 6,
        emb_dim: int = 16,
        seed: int = 0,
        weight_norm: float = 3.0,
        label_rate: float = 1.0,
        emb_noise: float = 0.3,
    ) -> None:
        self.rng = np.random.default_rng(seed)
        self.n_features, self.emb_dim = n_features, emb_dim
        self.label_rate, self.emb_noise = label_rate, emb_noise
        w = self.rng.normal(size=n_features)
        self.w = w * weight_norm / np.linalg.norm(w)
        self._proj = self.rng.normal(size=(n_features, emb_dim)) / np.sqrt(n_features)
        self._clock = 0

    @property
    def names(self) -> list[str]:
        return [f"x{i}" for i in range(self.n_features)]

    def _draw(self, n: int, spec: DriftSpec) -> tuple[np.ndarray, np.ndarray]:
        x = self.rng.standard_normal((n, self.n_features))
        if spec.kind == "covariate":
            mask = (
                np.ones(n, dtype=bool)
                if spec.slice_feature is None
                else x[:, spec.slice_feature] > spec.slice_threshold
            )
            x[mask, spec.feature] += spec.magnitude
        w_label = self.w.copy()
        if spec.kind == "concept":
            w_label[spec.feature] *= 1.0 - 2.0 * spec.magnitude
        y = (self.rng.random(n) < _sigmoid(x @ w_label)).astype(float)
        return x, y

    def sample(self, n: int, spec: DriftSpec = NO_DRIFT) -> EventBatch:
        if spec.kind == "prior":
            pi = min(0.95, max(0.05, 0.5 + spec.magnitude / 2.0))
            top = max(pi, 1.0 - pi)
            accept = {1.0: pi / top, 0.0: (1.0 - pi) / top}
            xs, ys, have = [], [], 0
            while have < n:
                x, y = self._draw(2 * n, spec)
                keep = self.rng.random(2 * n) < np.where(y == 1.0, accept[1.0], accept[0.0])
                xs.append(x[keep])
                ys.append(y[keep])
                have += int(keep.sum())
            x, y = np.vstack(xs)[:n], np.concatenate(ys)[:n]
        else:
            x, y = self._draw(n, spec)
        score = _sigmoid(x @ self.w)
        labelled = self.rng.random(n) < self.label_rate
        emb = x @ self._proj + self.emb_noise * self.rng.standard_normal((n, self.emb_dim))
        ts = 1.7e9 + np.arange(self._clock, self._clock + n, dtype=float)
        self._clock += n
        return EventBatch(x, score, np.where(labelled, y, np.nan), ts, emb)

    def to_payload(self, batch: EventBatch, model_id: str) -> dict[str, Any]:
        events = []
        for i in range(len(batch)):
            ev: dict[str, Any] = {
                "ts": float(batch.ts[i]),
                "features": dict(zip(self.names, batch.features[i].tolist(), strict=True)),
                "prediction": float(batch.score[i]),
            }
            if not np.isnan(batch.label[i]):
                ev["label"] = int(batch.label[i])
            if batch.embedding is not None:
                ev["embedding"] = batch.embedding[i].tolist()
            events.append(ev)
        return {"model_id": model_id, "events": events}
