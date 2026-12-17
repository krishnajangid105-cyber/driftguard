from driftguard.monitor import Alert, MetricPoint, SliceReport
from driftguard.slices import Predicate, Slice


def test_roundtrip_and_ordering(store):
    store.insert_metrics(
        "m",
        [
            MetricPoint(1.0, 250, "x0", "psi", 0.01, None, False),
            MetricPoint(2.0, 500, "x0", "psi", 0.4, None, True),
            MetricPoint(2.0, 500, "x0", "ks", 0.3, 1e-9, True),
        ],
    )
    psi = store.query_metrics("m", detector="psi")
    assert [p["seq"] for p in psi] == [250, 500] and psi[1]["drifted"] is True
    assert store.query_metrics("m", detector="ks")[0]["p_value"] == 1e-9
    assert store.query_metrics("other") == []
    assert len(store.query_metrics("m", limit=1)) == 1


def test_alerts_slices_and_models(store):
    store.insert_alerts("m", [Alert(1.0, 10, "adwin_error", None, 0.3, {"k": 1})])
    store.insert_alerts("m", [Alert(2.0, 20, "feature_drift", "x1", 0.5)])
    alerts = store.query_alerts("m")
    assert [a["seq"] for a in alerts] == [20, 10] and alerts[1]["detail"] == {"k": 1}
    sl = Slice((Predicate("x1", ">", 0.5),), 100, 0.1, 0.6, 0.2, 3.0, 8.0)
    store.insert_slice_reports("m", [SliceReport(3.0, 30, "error", ("ph_error",), 400, 0.2, (sl,))])
    rep = store.query_slice_reports("m")[0]
    assert rep["kind"] == "error" and rep["slices"][0]["slice"] == "x1 > 0.5"
    store.upsert_model("m", ["x1"], 0, 100, False, 5.0)
    store.upsert_model("m", ["x1"], 0, 900, True, 6.0)
    (model,) = store.list_models()
    assert model["events_seen"] == 900 and model["reference_ready"] is True


def test_empty_batches_are_noops(store):
    store.insert_metrics("m", [])
    store.insert_alerts("m", [])
    store.insert_slice_reports("m", [])
