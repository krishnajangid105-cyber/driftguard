"""Samples-to-detect versus false-alarm rate for every DriftGuard detector.

Each replicate is an independent synthetic stream (own model weights and data seed). The real
DriftMonitor runs once per stream with its raw statistics recorded at every check; alarm
thresholds are then re-applied offline. Online detectors are re-run per setting on the same
confidence and error streams. Drift starts at event T0 (reference + warm-up); delay is measured
in events after T0, and only detections within POST events count.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from driftguard.injector import DriftSpec, SyntheticStream
from driftguard.monitor import DriftMonitor, MonitorConfig
from driftguard.stats import ADWIN, PageHinkley

CFG = MonitorConfig()
REF, WARM = CFG.reference_size, 2000
T0 = REF + WARM
CHUNK = 500

Scenario = tuple[Callable[[SyntheticStream], DriftSpec], float]


def _top(s: SyntheticStream) -> int:
    return int(np.argmax(np.abs(s.w)))


SCENARIOS: dict[str, Scenario] = {
    "covariate sigma=0.5": (lambda s: DriftSpec("covariate", 0.5, 0), 1.0),
    "covariate sigma=1.0": (lambda s: DriftSpec("covariate", 1.0, 0), 1.0),
    "covariate sigma=2.0": (lambda s: DriftSpec("covariate", 2.0, 0), 1.0),
    "local covariate sigma=2.5 (x2>0.5)": (lambda s: DriftSpec("covariate", 2.5, 0, 2, 0.5), 1.0),
    "prior pi=0.6": (lambda s: DriftSpec("prior", 0.2), 1.0),
    "prior pi=0.8": (lambda s: DriftSpec("prior", 0.6), 1.0),
    "concept m=0.5": (lambda s: DriftSpec("concept", 0.5, _top(s)), 1.0),
    "concept m=1.0": (lambda s: DriftSpec("concept", 1.0, _top(s)), 1.0),
    "concept m=1.0, 10% labels": (lambda s: DriftSpec("concept", 1.0, _top(s)), 0.1),
}
QUICK_SCENARIOS = ["covariate sigma=1.0", "prior pi=0.8", "concept m=1.0"]

# threshold sweeps: family -> list of (label, parameter)
KS_ALPHA = [0.05, 1e-2, 1e-3, 1e-4, 1e-6, 1e-9]
PSI_THR = [0.05, 0.1, 0.2, 0.25, 0.4]
JS_THR = [0.005, 0.01, 0.02, 0.05, 0.1]
MMD_GRID = [(0.05, 1), (0.01, 1), (0.01, 2), (0.01, 3)]
ADWIN_DELTA = [0.1, 0.01, 0.002, 1e-4]
PH_THR = [10.0, 20.0, 40.0, 60.0, 100.0]

SWEEP_SCENARIOS = {
    "ks": ["covariate sigma=1.0", "prior pi=0.8", "local covariate sigma=2.5 (x2>0.5)"],
    "psi": ["covariate sigma=1.0", "prior pi=0.8", "local covariate sigma=2.5 (x2>0.5)"],
    "js": ["covariate sigma=1.0", "prior pi=0.8", "local covariate sigma=2.5 (x2>0.5)"],
    "mmd": ["covariate sigma=1.0", "prior pi=0.8", "local covariate sigma=2.5 (x2>0.5)"],
    "adwin_error": ["concept m=0.5", "concept m=1.0", "concept m=1.0, 10% labels"],
    "ph_error": ["concept m=0.5", "concept m=1.0", "concept m=1.0, 10% labels"],
    "adwin_confidence": ["covariate sigma=2.0", "prior pi=0.8"],
    "ph_confidence": ["covariate sigma=2.0", "prior pi=0.8"],
}


@dataclass
class Record:
    n_events: int
    seqs: np.ndarray
    ks_p: np.ndarray
    psi: np.ndarray
    js: np.ndarray
    mmd_p: np.ndarray
    confidence: np.ndarray
    error: np.ndarray
    monitor_alerts: list[tuple[str, int]]


def run_stream(seed: int, spec_fn: Callable | None, label_rate: float, post: int) -> Record:
    s = SyntheticStream(seed=seed, label_rate=label_rate)
    spec = spec_fn(s) if spec_fn else DriftSpec()
    mon = DriftMonitor(s.names, s.emb_dim, CFG, seed=seed)
    points, alerts, scores, labels = [], [], [], []
    plan = [(T0, DriftSpec()), (post, spec)]
    for n, sp in plan:
        for _ in range(n // CHUNK):
            b = s.sample(CHUNK, sp)
            out = mon.observe(b)
            points += out.metrics
            alerts += [(a.detector, a.seq) for a in out.alerts]
            scores.append(b.score)
            labels.append(b.label)
    score, label = np.concatenate(scores), np.concatenate(labels)
    error = np.where(np.isnan(label), np.nan, ((score >= 0.5) != (label >= 0.5)).astype(float))
    seqs = np.array(sorted({p.seq for p in points if p.detector == "psi"}))
    cols = [c for c in dict.fromkeys(p.feature for p in points) if c != "_embedding"]
    at = {q: i for i, q in enumerate(seqs.tolist())}
    ci = {c: j for j, c in enumerate(cols)}
    shape = (len(seqs), len(cols))
    ks_p, psi, js = (np.full(shape, np.nan) for _ in range(3))
    mmd_p = np.full(len(seqs), np.nan)
    for p in points:
        i = at[p.seq]
        if p.detector == "mmd":
            mmd_p[i] = p.p_value
        elif p.detector == "ks":
            ks_p[i, ci[p.feature]] = p.p_value
        elif p.detector == "psi":
            psi[i, ci[p.feature]] = p.statistic
        elif p.detector == "js":
            js[i, ci[p.feature]] = p.statistic
    return Record(
        len(score), seqs, ks_p, psi, js, mmd_p, np.maximum(score, 1 - score), error, alerts
    )


def rising_edges(flags: np.ndarray) -> int:
    return int(np.sum(flags & ~np.concatenate(([False], flags[:-1]))))


def streak(sig: np.ndarray, k: int) -> np.ndarray:
    out = sig.copy()
    for i in range(len(sig)):
        out[i] = bool(sig[max(0, i - k + 1) : i + 1].all()) and i >= k - 1
    return out


def check_flags(rec: Record, family: str, param) -> np.ndarray:
    ncols = rec.ks_p.shape[1]
    if family == "ks":
        return (rec.ks_p < param / ncols).any(axis=1)
    if family == "psi":
        return (rec.psi >= param).any(axis=1)
    if family == "js":
        return (rec.js >= param).any(axis=1)
    if family == "mmd":
        alpha, k = param
        return streak(rec.mmd_p < alpha, k)
    raise ValueError(family)


def online_alarms(family: str, param, rec: Record) -> list[int]:
    if family.startswith("adwin"):
        det = ADWIN(param)
    else:
        det = PageHinkley(0.05, param, "increase" if family.endswith("error") else "decrease")
    series = rec.error if family.endswith("error") else rec.confidence
    return [i for i, x in enumerate(series.tolist(), 1) if x == x and det.update(x)]


def alarm_times(rec: Record, family: str, param) -> tuple[list[int], int]:
    """Return (alarm event indices, monitored event count)."""
    if family in ("ks", "psi", "js", "mmd"):
        flags = check_flags(rec, family, param)
        prev = np.concatenate(([False], flags[:-1]))
        return rec.seqs[flags & ~prev].tolist(), rec.n_events - REF
    return online_alarms(family, param, rec), rec.n_events


def first_flag_after_t0(rec: Record, family: str, param, post: int) -> int | None:
    if family in ("ks", "psi", "js", "mmd"):
        flags = check_flags(rec, family, param)
        hit = rec.seqs[flags & (rec.seqs > T0)]
        return int(hit[0] - T0) if hit.size and hit[0] - T0 <= post else None
    hit = [t for t in online_alarms(family, param, rec) if t > T0]
    return hit[0] - T0 if hit and hit[0] - T0 <= post else None


def summarize(delays: list[int | None]) -> dict:
    ok = [d for d in delays if d is not None]
    return {
        "detected": len(ok),
        "runs": len(delays),
        "median_delay": float(np.median(ok)) if ok else None,
        "p90_delay": float(np.percentile(ok, 90)) if ok else None,
    }


def policy_delay(rec: Record, detectors: set[str], post: int) -> int | None:
    hit = [s for d, s in rec.monitor_alerts if d in detectors and s > T0]
    return min(hit) - T0 if hit and min(hit) - T0 <= post else None


def fmt(x, nd=0):
    return "-" if x is None else f"{x:.{nd}f}"


def table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows]) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--replicates", type=int, default=20)
    ap.add_argument("--null-events", type=int, default=12000)
    ap.add_argument("--post", type=int, default=3000)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "results")
    args = ap.parse_args()
    reps, null_events, post = args.replicates, args.null_events, args.post
    scenarios = SCENARIOS
    if args.quick:
        reps, null_events, post = 3, 3000, 2000
        scenarios = {k: SCENARIOS[k] for k in QUICK_SCENARIOS}
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    null_runs = [run_stream(10_000 + i, None, 1.0, null_events) for i in range(reps)]
    drift_runs: dict[str, list[Record]] = {}
    for name, (fn, lr) in scenarios.items():
        drift_runs[name] = [run_stream(i, fn, lr, post) for i in range(reps)]
        print(f"[{time.time() - started:6.1f}s] {name}", flush=True)

    default_families = {
        "feature_drift (KS & PSI gate)": {"feature_drift"},
        "mmd": {"mmd"},
        "adwin_error": {"adwin_error"},
        "ph_error": {"ph_error"},
        "adwin_confidence": {"adwin_confidence"},
        "ph_confidence": {"ph_confidence"},
        "any": {
            "feature_drift",
            "mmd",
            "adwin_error",
            "ph_error",
            "adwin_confidence",
            "ph_confidence",
        },
    }
    results: dict = {"default_policy": {}, "null_default": {}, "sweeps": {}}
    null_events_total = sum(r.n_events for r in null_runs)
    for fam, dets in default_families.items():
        alarms = [sum(1 for d, s in r.monitor_alerts if d in dets) for r in null_runs]
        results["null_default"][fam] = {
            "alarms_per_10k": 1e4 * sum(alarms) / null_events_total,
            "runs_with_alarm": sum(a > 0 for a in alarms),
            "runs": len(null_runs),
        }
        results["default_policy"][fam] = {
            sc: summarize([policy_delay(r, dets, post) for r in recs])
            for sc, recs in drift_runs.items()
        }

    grids = {
        "ks": KS_ALPHA,
        "psi": PSI_THR,
        "js": JS_THR,
        "mmd": MMD_GRID,
        "adwin_error": ADWIN_DELTA,
        "adwin_confidence": ADWIN_DELTA,
        "ph_error": PH_THR,
        "ph_confidence": PH_THR,
    }
    for fam, params in grids.items():
        wanted = [s for s in SWEEP_SCENARIOS[fam] if s in drift_runs]
        for p in params:
            counts, evs, with_alarm = 0, 0, 0
            for r in null_runs:
                times, n = alarm_times(r, fam, p)
                counts += len(times)
                evs += n
                with_alarm += bool(times)
            results["sweeps"][f"{fam}|{p}"] = {
                "family": fam,
                "param": p,
                "alarms_per_10k": 1e4 * counts / evs,
                "runs_with_alarm": with_alarm,
                "runs": len(null_runs),
                "scenarios": {
                    sc: summarize([first_flag_after_t0(r, fam, p, post) for r in drift_runs[sc]])
                    for sc in wanted
                },
            }
        print(f"[{time.time() - started:6.1f}s] sweep {fam}", flush=True)

    meta = {
        "replicates": reps,
        "null_events_per_run": null_runs[0].n_events,
        "post_events": post,
        "reference_size": REF,
        "drift_at_event": T0,
        "window": CFG.window,
        "sample_size": CFG.sample_size,
        "check_every": CFG.check_every,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "cpu_count": __import__("os").cpu_count(),
        "runtime_seconds": time.time() - started,
    }
    (args.out / "detection.json").write_text(json.dumps({"meta": meta, **results}, indent=1))

    md = [
        f"Replicates per cell: {reps}. Drift starts at event {T0}; delays are events after onset.\n"
    ]
    md.append("### Default policy: detection rate and median samples-to-detect\n")
    rows = []
    for fam in default_families:
        row = [fam]
        for sc in scenarios:
            s = results["default_policy"][fam][sc]
            row.append(f"{s['detected']}/{s['runs']} @ {fmt(s['median_delay'])}")
        nd = results["null_default"][fam]
        row.append(f"{nd['alarms_per_10k']:.2f} ({nd['runs_with_alarm']}/{nd['runs']})")
        rows.append(row)
    md.append(table(["detector", *scenarios, "false alarms /10k events (runs with any)"], rows))
    for fam in grids:
        md.append(f"\n### Sweep: {fam}\n")
        wanted = [s for s in SWEEP_SCENARIOS[fam] if s in drift_runs]
        rows = []
        for v in results["sweeps"].values():
            if v["family"] != fam:
                continue
            row = [
                str(v["param"]),
                f"{v['alarms_per_10k']:.2f}",
                f"{v['runs_with_alarm']}/{v['runs']}",
            ]
            for sc in wanted:
                s = v["scenarios"][sc]
                row.append(f"{s['detected']}/{s['runs']} @ {fmt(s['median_delay'])}")
            rows.append(row)
        md.append(table(["setting", "false alarms /10k", "null runs with alarm", *wanted], rows))
    (args.out / "detection.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
