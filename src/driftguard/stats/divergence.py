from __future__ import annotations

import numpy as np

from driftguard.stats.psi import bin_proportions, reference_edges


def _kl_bits(p: np.ndarray, m: np.ndarray) -> float:
    mask = p > 0
    return float(np.sum(p[mask] * np.log2(p[mask] / m[mask])))


def js_from_proportions(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence in bits, bounded to [0, 1]."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    m = 0.5 * (p + q)
    return 0.5 * _kl_bits(p, m) + 0.5 * _kl_bits(q, m)


def js_divergence(
    ref: np.ndarray, cur: np.ndarray, bins: int = 10, edges: np.ndarray | None = None
) -> float:
    if edges is None:
        edges = reference_edges(ref, bins)
    return js_from_proportions(bin_proportions(ref, edges), bin_proportions(cur, edges))
