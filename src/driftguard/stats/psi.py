from __future__ import annotations

import numpy as np

_FLOOR = 1e-4


def reference_edges(ref: np.ndarray, bins: int = 10) -> np.ndarray:
    """Interior quantile edges of the reference sample; duplicates collapse for discrete data."""
    qs = np.linspace(0.0, 1.0, bins + 1)[1:-1]
    return np.unique(np.quantile(np.asarray(ref, dtype=float), qs))


def bin_proportions(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(edges, np.asarray(x, dtype=float), side="right")
    counts = np.bincount(idx, minlength=edges.size + 1).astype(float)
    p = np.clip(counts / counts.sum(), _FLOOR, None)
    return p / p.sum()


def psi_from_proportions(p_ref: np.ndarray, p_cur: np.ndarray) -> float:
    return float(np.sum((p_cur - p_ref) * np.log(p_cur / p_ref)))


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10, edges: np.ndarray | None = None) -> float:
    """Population stability index using reference-quantile bins."""
    if edges is None:
        edges = reference_edges(ref, bins)
    return psi_from_proportions(bin_proportions(ref, edges), bin_proportions(cur, edges))
