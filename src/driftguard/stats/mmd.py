from __future__ import annotations

from typing import NamedTuple

import numpy as np


class MMDResult(NamedTuple):
    statistic: float
    pvalue: float


def _sq_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d2 = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2.0 * a @ b.T
    return np.maximum(d2, 0.0)


def median_bandwidth(x: np.ndarray, rng: np.random.Generator, max_n: int = 400) -> float:
    """Median-heuristic RBF bandwidth from a subsample of x."""
    x = np.asarray(x, dtype=float)
    if x.shape[0] > max_n:
        x = x[rng.choice(x.shape[0], max_n, replace=False)]
    d2 = _sq_dists(x, x)
    upper = d2[np.triu_indices_from(d2, k=1)]
    upper = upper[upper > 0]
    return float(np.sqrt(np.median(upper))) if upper.size else 1.0


def _rbf(a: np.ndarray, b: np.ndarray, sigma: float) -> np.ndarray:
    return np.exp(-_sq_dists(a, b) / (2.0 * sigma * sigma))


def mmd2_unbiased(x: np.ndarray, y: np.ndarray, sigma: float) -> float:
    n, m = x.shape[0], y.shape[0]
    kxx, kyy, kxy = _rbf(x, x, sigma), _rbf(y, y, sigma), _rbf(x, y, sigma)
    return float(
        (kxx.sum() - n) / (n * (n - 1)) + (kyy.sum() - m) / (m * (m - 1)) - 2.0 * kxy.mean()
    )


def mmd_permutation_test(
    x: np.ndarray, y: np.ndarray, sigma: float, rng: np.random.Generator, n_perm: int = 100
) -> MMDResult:
    """Unbiased MMD^2 with a permutation p-value; all permutations share one pooled Gram matrix."""
    n, m = x.shape[0], y.shape[0]
    z = np.vstack((x, y))
    gram = _rbf(z, z, sigma)

    def stat(member: np.ndarray) -> np.ndarray:
        other = 1.0 - member
        gm, go = member @ gram, other @ gram
        xx = (gm * member).sum(1) - n
        yy = (go * other).sum(1) - m
        xy = (gm * other).sum(1)
        return xx / (n * (n - 1)) + yy / (m * (m - 1)) - 2.0 * xy / (n * m)

    observed_member = np.zeros((1, n + m))
    observed_member[0, :n] = 1.0
    observed = float(stat(observed_member)[0])

    order = rng.random((n_perm, n + m)).argsort(axis=1)[:, :n]
    members = np.zeros((n_perm, n + m))
    np.put_along_axis(members, order, 1.0, axis=1)
    null = stat(members)
    return MMDResult(observed, float((1 + np.sum(null >= observed)) / (1 + n_perm)))
