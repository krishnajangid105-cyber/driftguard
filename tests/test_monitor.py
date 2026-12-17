import numpy as np

from driftguard.injector import DriftSpec, SyntheticStream
from driftguard.monitor import DriftMonitor, MonitorConfig, MonitorOutput

CFG = MonitorConfig()


def run(stream, monitor, phases, chunk=250):
    out = MonitorOutput()
    marks = []
    for n, spec in phases:
        marks.append(monitor.seq)
        for _ in range(n // chunk):
            out.extend(monitor.observe(stream.sample(chunk, spec)))
    return out, marks


def make(seed=0, **kw):
    s = SyntheticStream(seed=seed, **kw)
    return s, DriftMonitor(s.names, s.emb_dim, CFG, seed=seed)


def detectors(out, after=0):
    return {a.detector for a in out.alerts if a.seq > after}


def test_stationary_stream_stays_quiet():
    s, m = make(1)
    out, _ = run(s, m, [(20000, DriftSpec())])
    assert len(out.alerts) <= 1
    assert any(p.detector == "mmd" for p in out.metrics)


def test_covariate_drift_flags_feature_and_embedding_and_localizes_slice():
    s, m = make(2)
    spec = DriftSpec("covariate", 2.5, feature=0, slice_feature=2, slice_threshold=0.5)
    out, marks = run(s, m, [(4000, DriftSpec()), (4000, spec)])
    changed = marks[1]
    flagged = {(a.detector, a.feature) for a in out.alerts if a.seq > changed}
    assert ("feature_drift", "x0") in flagged
    assert ("mmd", None) in flagged
    assert not any(a.seq <= changed and a.detector in ("feature_drift", "mmd") for a in out.alerts)
    report = next(r for r in out.slice_reports if r.kind == "drift")
    assert report.slices
    assert {"x0", "x2"} <= {p.feature for p in report.slices[0].predicates}


def test_prior_drift_is_seen_in_score_column():
    s, m = make(3)
    out, marks = run(s, m, [(4000, DriftSpec()), (3000, DriftSpec("prior", 0.7))])
    flagged = {a.feature for a in out.alerts if a.detector == "feature_drift" and a.seq > marks[1]}
    assert "_score" in flagged


def test_concept_drift_is_caught_only_by_error_stream():
    s, m = make(4)
    top = int(np.argmax(np.abs(s.w)))
    out, marks = run(s, m, [(4000, DriftSpec()), (3000, DriftSpec("concept", 1.0, feature=top))])
    after = detectors(out, marks[1])
    assert after & {"adwin_error", "ph_error"}
    assert not after & {"feature_drift", "mmd"}
    err = next(r for r in out.slice_reports if r.kind == "error")
    assert err.base_rate > 0.3


def test_unlabelled_stream_has_no_error_alerts():
    s, m = make(5, label_rate=0.0)
    out, _ = run(s, m, [(5000, DriftSpec()), (3000, DriftSpec("covariate", 2.0))])
    assert not detectors(out) & {"adwin_error", "ph_error"}


def test_alerts_are_edge_triggered():
    s, m = make(6)
    out, marks = run(s, m, [(4000, DriftSpec()), (5000, DriftSpec("covariate", 2.5, feature=1))])
    fd = [a for a in out.alerts if a.detector == "feature_drift" and a.feature == "x1"]
    assert len(fd) == 1


def test_incidents_produce_one_slice_report_per_cooldown():
    s, m = make(7)
    out, _ = run(s, m, [(4000, DriftSpec()), (6000, DriftSpec("covariate", 2.5, feature=3))])
    assert len([r for r in out.slice_reports if r.kind == "drift"]) == 1


def test_batch_boundaries_do_not_change_results():
    a_s, a = make(8)
    b_s, b = make(8)
    spec = DriftSpec("covariate", 2.0, feature=0)
    seqs = []
    for mon, stream, chunk in ((a, a_s, 250), (b, b_s, 1000)):
        out = MonitorOutput()
        for n, sp in ((4000, DriftSpec()), (2000, spec)):
            for _ in range(n // chunk):
                out.extend(mon.observe(stream.sample(chunk, sp)))
        seqs.append({(x.detector, x.feature) for x in out.alerts if x.detector == "feature_drift"})
    assert seqs[0] == seqs[1] and ("feature_drift", "x0") in seqs[0]
