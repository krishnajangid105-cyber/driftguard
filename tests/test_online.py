import numpy as np
import pytest

from driftguard.stats import ADWIN, PageHinkley, SlidingWindowReservoir


def test_reservoir_is_bounded_and_inside_window():
    r = SlidingWindowReservoir(window=1000, k=100, dim=2, seed=1)
    rows = np.column_stack([np.arange(5000.0), np.zeros(5000)])
    r.push_many(rows)
    s = r.sample()
    assert s.shape == (100, 2)
    assert s[:, 0].min() >= 4000 and s[:, 0].max() <= 4999
    assert len(set(s[:, 0])) == 100


def test_reservoir_partial_window_returns_everything():
    r = SlidingWindowReservoir(window=1000, k=100, dim=1)
    r.push_many(np.arange(60.0)[:, None])
    assert sorted(r.sample()[:, 0]) == list(range(60))
    assert len(r) == 60


def test_reservoir_is_uniform_over_window():
    window, k, trials = 200, 20, 600
    hits = np.zeros(window)
    for t in range(trials):
        r = SlidingWindowReservoir(window, k, 1, seed=t)
        r.push_many(np.arange(500.0)[:, None])
        hits[(r.sample()[:, 0] - 300).astype(int)] += 1
    freq = hits / trials
    assert freq.mean() == pytest.approx(k / window)
    assert freq[:100].mean() == pytest.approx(freq[100:].mean(), rel=0.1)


def test_reservoir_candidate_set_stays_small():
    r = SlidingWindowReservoir(window=5000, k=200, dim=1)
    r.push_many(np.random.default_rng(0).normal(size=(20000, 1)))
    assert r._seq.size < 200 * (1 + np.log(5000 / 200)) * 2


def test_adwin_quiet_on_stationary_stream():
    rng = np.random.default_rng(0)
    d = ADWIN(delta=0.002)
    alarms = sum(d.update(float(x)) for x in rng.random(30000) < 0.2)
    assert alarms <= 2


def test_adwin_detects_abrupt_change_quickly():
    rng = np.random.default_rng(1)
    d = ADWIN(delta=0.002)
    for x in rng.random(3000) < 0.2:
        d.update(float(x))
    delay = next(i for i, x in enumerate(rng.random(3000) < 0.5, 1) if d.update(float(x)))
    assert delay < 250
    assert d.width < 3000 + delay


def test_adwin_window_tracks_mean_after_drift():
    rng = np.random.default_rng(2)
    d = ADWIN()
    for x in rng.normal(0, 1, 2000):
        d.update(float(x))
    for x in rng.normal(5, 1, 2000):
        d.update(float(x))
    assert d.mean > 4.0


def test_adwin_internal_totals_stay_consistent():
    rng = np.random.default_rng(3)
    d = ADWIN()
    xs = np.concatenate([rng.normal(0, 1, 1500), rng.normal(3, 2, 1500)])
    for x in xs:
        d.update(float(x))
    window = xs[-d.width :]
    assert d.mean == pytest.approx(window.mean(), abs=1e-9)
    assert d._m2 / d._n == pytest.approx(window.var(), rel=1e-6)


def test_page_hinkley_quiet_then_fires_on_increase():
    rng = np.random.default_rng(4)
    ph = PageHinkley(threshold=60.0)
    assert sum(ph.update(float(x)) for x in rng.normal(0, 1, 20000)) == 0
    delay = next(i for i, x in enumerate(rng.normal(1.0, 1, 2000), 1) if ph.update(float(x)))
    assert delay < 250


def test_page_hinkley_direction_is_respected():
    rng = np.random.default_rng(5)
    inc = PageHinkley(direction="increase")
    dec = PageHinkley(direction="decrease")
    stream = np.concatenate([rng.normal(0, 1, 500), rng.normal(-1.5, 1, 500)])
    assert not any(inc.update(float(x)) for x in stream)
    assert any(dec.update(float(x)) for x in stream)
