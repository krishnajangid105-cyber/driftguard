from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Predicate:
    feature: str
    op: str
    value: float

    def __str__(self) -> str:
        return f"{self.feature} {self.op} {self.value:.4g}"


@dataclass(frozen=True)
class Slice:
    predicates: tuple[Predicate, ...]
    n: int
    support: float
    rate: float
    base_rate: float
    lift: float
    z: float

    def describe(self) -> str:
        return " AND ".join(str(p) for p in self.predicates)

    def to_dict(self) -> dict[str, Any]:
        return {
            "slice": self.describe(),
            "predicates": [
                {"feature": p.feature, "op": p.op, "value": p.value} for p in self.predicates
            ],
            "n": self.n,
            "support": self.support,
            "rate": self.rate,
            "base_rate": self.base_rate,
            "lift": self.lift,
            "z": self.z,
        }


def _gini_mass(pos: np.ndarray, mass: np.ndarray) -> np.ndarray:
    """Weighted Gini impurity times total weight: 2 * pos * (mass - pos) / mass."""
    return 2.0 * pos * (mass - pos) / mass


def discover_slices(
    x: np.ndarray,
    y: np.ndarray,
    names: list[str],
    *,
    weights: np.ndarray | None = None,
    max_depth: int = 3,
    min_leaf: int = 40,
    n_bins: int = 20,
    min_z: float = 3.0,
    top_k: int = 5,
    min_gain: float = 1e-3,
) -> list[Slice]:
    """Greedy weighted-Gini decision tree whose leaves are ranked as subgroups.

    ``y`` is a binary target (cohort membership for drift, error indicator for degradation). A leaf
    is reported when its weighted positive rate exceeds the global rate by at least ``min_z``
    standard errors (Kish effective sample size). Thresholds are restricted to quantile bin edges so
    each node evaluates every candidate split with one weighted histogram per feature.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n, d = x.shape
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    wy = w * y
    edges = [
        np.unique(np.quantile(x[:, j], np.linspace(0.0, 1.0, n_bins + 1)[1:-1])) for j in range(d)
    ]
    bins = np.column_stack([np.searchsorted(edges[j], x[:, j], side="left") for j in range(d)])

    total_w, total_pos = w.sum(), wy.sum()
    if total_w <= 0 or total_pos <= 0 or total_pos >= total_w:
        return []
    base = total_pos / total_w

    def best_split(idx: np.ndarray) -> tuple[int, int] | None:
        wi, wyi = w[idx], wy[idx]
        mass, pos = wi.sum(), wyi.sum()
        if mass <= 0:
            return None
        parent = float(_gini_mass(np.array(pos), np.array(mass)))
        best_gain, best = min_gain * mass, None
        for j in range(d):
            if edges[j].size == 0:
                continue
            nb = edges[j].size + 1
            b = bins[idx, j]
            lw = np.cumsum(np.bincount(b, weights=wi, minlength=nb))[:-1]
            lp = np.cumsum(np.bincount(b, weights=wyi, minlength=nb))[:-1]
            ln = np.cumsum(np.bincount(b, minlength=nb))[:-1]
            rw, rp, rn = mass - lw, pos - lp, idx.size - ln
            ok = (ln >= min_leaf) & (rn >= min_leaf) & (lw > 0) & (rw > 0)
            if not ok.any():
                continue
            with np.errstate(divide="ignore", invalid="ignore"):
                gain = parent - _gini_mass(lp, lw) - _gini_mass(rp, rw)
            gain = np.where(ok, gain, -np.inf)
            k = int(np.argmax(gain))
            if gain[k] > best_gain:
                best_gain, best = float(gain[k]), (j, k)
        return best

    leaves: list[tuple[np.ndarray, list[tuple[int, str, float]]]] = []

    def grow(idx: np.ndarray, depth: int, path: list[tuple[int, str, float]]) -> None:
        split = best_split(idx) if depth < max_depth else None
        if split is None:
            leaves.append((idx, path))
            return
        j, k = split
        go_left = bins[idx, j] <= k
        thr = float(edges[j][k])
        grow(idx[go_left], depth + 1, [*path, (j, "<=", thr)])
        grow(idx[~go_left], depth + 1, [*path, (j, ">", thr)])

    grow(np.arange(n), 0, [])

    found: list[Slice] = []
    for idx, path in leaves:
        if not path:
            continue
        mass, pos, sq = w[idx].sum(), wy[idx].sum(), (w[idx] ** 2).sum()
        rate = pos / mass
        n_eff = mass * mass / sq
        se = math.sqrt(base * (1.0 - base) / n_eff)
        z = (rate - base) / se if se > 0 else 0.0
        if rate <= base or z < min_z:
            continue
        lo: dict[int, float] = {}
        hi: dict[int, float] = {}
        for j, op, thr in path:
            if op == ">":
                lo[j] = max(lo.get(j, -math.inf), thr)
            else:
                hi[j] = min(hi.get(j, math.inf), thr)
        preds = [Predicate(names[j], ">", v) for j, v in sorted(lo.items())]
        preds += [Predicate(names[j], "<=", v) for j, v in sorted(hi.items())]
        found.append(Slice(tuple(preds), int(idx.size), idx.size / n, rate, base, rate / base, z))
    found.sort(key=lambda s: s.z, reverse=True)
    return found[:top_k]


def find_drift_slices(
    ref: np.ndarray, cur: np.ndarray, names: list[str], **kwargs: Any
) -> list[Slice]:
    """Slices where the current cohort is over-represented relative to the reference cohort."""
    x = np.vstack((ref, cur))
    y = np.concatenate((np.zeros(len(ref)), np.ones(len(cur))))
    w = np.concatenate((np.full(len(ref), 0.5 / len(ref)), np.full(len(cur), 0.5 / len(cur))))
    return discover_slices(x, y, names, weights=w, **kwargs)


def find_degradation_slices(
    x: np.ndarray, bad: np.ndarray, names: list[str], **kwargs: Any
) -> list[Slice]:
    """Slices where the failure indicator (error or low confidence) is concentrated."""
    return discover_slices(x, bad.astype(float), names, **kwargs)
