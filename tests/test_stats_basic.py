import numpy as np
import pytest
from scipy import stats as sps
from scipy.spatial.distance import jensenshannon

from driftguard.stats import (
    bin_proportions,
    js_divergence,
    js_from_proportions,
    kolmogorov_sf,
    ks_2samp,
    median_bandwidth,
    mmd2_unbiased,
    mmd_permutation_test,
    psi,
    psi_from_proportions,
    reference_edges,
)


@pytest.mark.parametrize("shift", [0.0, 0.1, 0.3])
def test_ks_matches_scipy(shift):
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=600), rng.normal(shift, 1.0, size=900)
    ours = ks_2samp(a, b)
    ref = sps.ks_2samp(a, b)
    assert ours.statistic == pytest.approx(ref.statistic, abs=1e-12)
    limiting = sps.kstwobign.sf(np.sqrt(a.size * b.size / (a.size + b.size)) * ours.statistic)
    assert ours.pvalue == pytest.approx(limiting, abs=1e-7)
    assert ours.pvalue == pytest.approx(ref.pvalue, abs=0.02)


def test_kolmogorov_sf_matches_scipy_across_range():
    for x in np.linspace(0.05, 3.0, 40):
        assert kolmogorov_sf(float(x)) == pytest.approx(sps.kstwobign.sf(x), abs=1e-7)


def test_ks_ties_and_empty():
    r = ks_2samp(np.zeros(50), np.zeros(50))
    assert r.statistic == 0.0 and r.pvalue == 1.0
    with pytest.raises(ValueError):
        ks_2samp(np.array([]), np.array([1.0]))


def test_psi_matches_manual_formula():
    rng = np.random.default_rng(2)
    ref, cur = rng.normal(size=5000), rng.normal(0.5, 1.2, size=5000)
    edges = reference_edges(ref, 10)
    p, q = bin_proportions(ref, edges), bin_proportions(cur, edges)
    assert psi(ref, cur, edges=edges) == pytest.approx(float(np.sum((q - p) * np.log(q / p))))
    assert psi(ref, rng.normal(size=5000)) < 0.02
    assert psi(ref, cur) > 0.2
    assert psi_from_proportions(p, p) == 0.0


def test_js_matches_scipy_and_bounds():
    rng = np.random.default_rng(3)
    p, q = rng.dirichlet(np.ones(10)), rng.dirichlet(np.ones(10))
    assert js_from_proportions(p, q) == pytest.approx(jensenshannon(p, q, base=2) ** 2)
    assert js_from_proportions(p, q) == pytest.approx(js_from_proportions(q, p))
    assert js_from_proportions(p, p) == 0.0
    disjoint = js_from_proportions(np.array([1.0, 0.0]), np.array([0.0, 1.0]))
    assert disjoint == pytest.approx(1.0)
    ref = rng.normal(size=4000)
    assert js_divergence(ref, rng.normal(size=4000)) < 0.01
    assert js_divergence(ref, rng.normal(2.0, 1.0, size=4000)) > 0.2


def test_mmd_unbiased_matches_bruteforce():
    rng = np.random.default_rng(4)
    x, y = rng.normal(size=(40, 3)), rng.normal(0.5, 1.0, size=(35, 3))
    sigma = 1.3
    k = lambda a, b: np.exp(-np.sum((a - b) ** 2) / (2 * sigma**2))  # noqa: E731
    xx = sum(k(x[i], x[j]) for i in range(40) for j in range(40) if i != j) / (40 * 39)
    yy = sum(k(y[i], y[j]) for i in range(35) for j in range(35) if i != j) / (35 * 34)
    xy = sum(k(a, b) for a in x for b in y) / (40 * 35)
    assert mmd2_unbiased(x, y, sigma) == pytest.approx(xx + yy - 2 * xy)


def test_mmd_permutation_test_size_and_power():
    rng = np.random.default_rng(5)
    ref = rng.normal(size=(300, 8))
    sigma = median_bandwidth(ref, rng)
    null_p = [
        mmd_permutation_test(rng.normal(size=(150, 8)), ref[:150], sigma, rng, 200).pvalue
        for _ in range(40)
    ]
    assert np.mean(np.array(null_p) < 0.05) < 0.15
    shifted = rng.normal(0.0, 1.0, size=(150, 8)) + np.array([0.6] + [0.0] * 7)
    assert mmd_permutation_test(shifted, ref[:150], sigma, rng, 200).pvalue < 0.02
