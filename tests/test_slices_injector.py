import numpy as np
import pytest

from driftguard.injector import DriftSpec, SyntheticStream
from driftguard.slices import discover_slices, find_degradation_slices, find_drift_slices


def _accuracy(b):
    m = ~np.isnan(b.label)
    return float(np.mean((b.score[m] >= 0.5) == (b.label[m] >= 0.5)))


def _confidence(b):
    return float(np.mean(np.maximum(b.score, 1 - b.score)))


def test_covariate_drift_shifts_marginal_only():
    s = SyntheticStream(seed=1)
    base = s.sample(20000)
    shifted = s.sample(20000, DriftSpec("covariate", 1.5, feature=2))
    assert shifted.features[:, 2].mean() - base.features[:, 2].mean() == pytest.approx(
        1.5, abs=0.06
    )
    assert shifted.features[:, 0].mean() == pytest.approx(base.features[:, 0].mean(), abs=0.06)
    assert _accuracy(shifted) == pytest.approx(_accuracy(base), abs=0.02)


def test_localized_covariate_drift_touches_only_the_slice():
    s = SyntheticStream(seed=2)
    b = s.sample(
        30000, DriftSpec("covariate", 3.0, feature=0, slice_feature=1, slice_threshold=0.5)
    )
    inside = b.features[:, 1] > 0.5
    assert b.features[inside, 0].mean() > 2.5
    assert abs(b.features[~inside, 0].mean()) < 0.1


def test_prior_drift_changes_label_rate_but_not_conditionals():
    s = SyntheticStream(seed=3)
    base = s.sample(20000)
    drifted = s.sample(20000, DriftSpec("prior", 0.6))
    assert np.nanmean(base.label) == pytest.approx(0.5, abs=0.02)
    assert np.nanmean(drifted.label) == pytest.approx(0.8, abs=0.02)
    assert drifted.score.mean() > base.score.mean() + 0.1


def test_concept_drift_is_silent_in_inputs_and_confidence():
    s = SyntheticStream(seed=4)
    base = s.sample(20000)
    drifted = s.sample(20000, DriftSpec("concept", 1.0, feature=int(np.argmax(np.abs(s.w)))))
    assert _accuracy(drifted) < _accuracy(base) - 0.08
    assert _confidence(drifted) == pytest.approx(_confidence(base), abs=0.01)
    assert drifted.features.mean() == pytest.approx(base.features.mean(), abs=0.02)


def test_label_rate_masks_labels():
    b = SyntheticStream(seed=5, label_rate=0.25).sample(20000)
    assert np.mean(~np.isnan(b.label)) == pytest.approx(0.25, abs=0.02)


def test_payload_roundtrip_shape():
    s = SyntheticStream(seed=6, label_rate=0.5)
    p = s.to_payload(s.sample(10), "m")
    assert p["model_id"] == "m" and len(p["events"]) == 10
    assert set(p["events"][0]["features"]) == set(s.names)


def test_drift_slice_recovers_planted_region():
    s = SyntheticStream(seed=7)
    ref = s.sample(2000)
    cur = s.sample(
        1000, DriftSpec("covariate", 2.5, feature=0, slice_feature=2, slice_threshold=0.5)
    )
    found = find_drift_slices(ref.features, cur.features, s.names)
    assert found
    top = found[0]
    feats = {p.feature for p in top.predicates}
    assert {"x0", "x2"} <= feats
    x2 = next(p for p in top.predicates if p.feature == "x2" and p.op == ">")
    assert 0.2 < x2.value < 0.9
    assert top.lift > 1.4 and top.z > 5


def test_no_slices_when_nothing_drifted():
    s = SyntheticStream(seed=8)
    found = find_drift_slices(s.sample(2000).features, s.sample(1000).features, s.names)
    assert found == []


def test_degradation_slice_recovers_error_hotspot():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4000, 4))
    hot = (x[:, 1] > 0.0) & (x[:, 3] <= -0.3)
    bad = rng.random(4000) < np.where(hot, 0.6, 0.08)
    top = find_degradation_slices(x, bad, ["a", "b", "c", "d"])[0]
    assert {p.feature for p in top.predicates} == {"b", "d"}
    assert top.rate > 0.45 and top.base_rate < 0.25


def test_degenerate_targets_return_nothing():
    x = np.random.default_rng(1).normal(size=(500, 3))
    assert discover_slices(x, np.zeros(500), ["a", "b", "c"]) == []
    assert discover_slices(x, np.ones(500), ["a", "b", "c"]) == []
