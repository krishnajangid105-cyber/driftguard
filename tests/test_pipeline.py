import httpx
import numpy as np
import pytest

from driftguard.api import create_app
from driftguard.config import Settings
from driftguard.injector import DriftSpec, SyntheticStream
from driftguard.worker import Worker


@pytest.fixture
async def system(redis_client, store):
    settings = Settings(stream="dg:e2e", group="dg-e2e", max_backlog=10_000, worker_batch=8)
    app = create_app(settings, redis_client, store)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        yield client, Worker(redis_client, store, settings), settings


async def push(client, stream, model, n, spec, chunk=250):
    for _ in range(n // chunk):
        payload = stream.to_payload(stream.sample(chunk, spec), model)
        assert (await client.post("/v1/events", json=payload)).status_code == 202


async def test_end_to_end_covariate_drift_is_detected_and_localized(system):
    client, worker, _ = system
    stream = SyntheticStream(seed=11)
    await push(client, stream, "fraud", 4000, DriftSpec())
    spec = DriftSpec("covariate", 2.5, feature=0, slice_feature=2, slice_threshold=0.5)
    await push(client, stream, "fraud", 4000, spec)
    assert await worker.drain() == 8000

    (model,) = (await client.get("/v1/models")).json()
    assert model["model_id"] == "fraud" and model["events_seen"] == 8000
    assert model["reference_ready"] and model["features"] == stream.names

    alerts = (await client.get("/v1/models/fraud/alerts")).json()
    assert any(a["detector"] == "feature_drift" and a["feature"] == "x0" for a in alerts)
    assert all(a["seq"] > 4000 for a in alerts if a["detector"] in ("feature_drift", "mmd"))

    psi = (await client.get("/v1/models/fraud/metrics?detector=psi&feature=x0")).json()
    assert psi[-1]["statistic"] > 0.2 > psi[0]["statistic"]

    (report,) = (await client.get("/v1/models/fraud/slices?limit=5")).json()
    assert report["kind"] == "drift"
    feature_sets = [{p["feature"] for p in sl["predicates"]} for sl in report["slices"]]
    assert "x0" in feature_sets[0]
    assert any({"x0", "x2"} <= fs for fs in feature_sets)


async def test_models_are_isolated_and_events_all_ack(system, redis_client):
    client, worker, settings = system
    a, b = SyntheticStream(seed=1), SyntheticStream(seed=2, n_features=4)
    await push(client, a, "a", 2500, DriftSpec())
    await push(client, b, "b", 2500, DriftSpec())
    await worker.drain()
    models = {m["model_id"]: m for m in (await client.get("/v1/models")).json()}
    assert models["a"]["features"] == a.names and models["b"]["features"] == b.names
    pending = await redis_client.xpending(settings.stream, settings.group)
    assert pending["pending"] == 0


async def test_schema_mismatch_is_dropped_not_fatal(system, redis_client):
    client, worker, settings = system
    await push(client, SyntheticStream(seed=3), "m", 500, DriftSpec())
    await worker.drain()
    await push(client, SyntheticStream(seed=3, n_features=3), "m", 250, DriftSpec())
    await worker.drain()
    assert worker.monitors["m"].seq == 500
    assert (await redis_client.xpending(settings.stream, settings.group))["pending"] == 0


async def test_malformed_entry_goes_to_dead_letter(system, redis_client):
    _, worker, settings = system
    await redis_client.xadd(settings.stream, {"model": "m", "n": "1", "data": "not-json"})
    await worker.drain()
    dead = await redis_client.xrange(f"{settings.stream}:dead")
    assert len(dead) == 1 and "decode" in dead[0][1]["reason"]


async def test_unacked_entries_are_recovered_after_restart(system, redis_client):
    client, worker, settings = system
    await push(client, SyntheticStream(seed=4), "m", 500, DriftSpec())
    await worker.setup()
    await redis_client.xreadgroup(settings.group, worker.consumer, {settings.stream: ">"}, count=10)
    assert (await redis_client.xpending(settings.stream, settings.group))["pending"] == 2
    fresh = Worker(redis_client, worker.store, settings, consumer=worker.consumer)
    assert await fresh.drain() == 500
    assert (await redis_client.xpending(settings.stream, settings.group))["pending"] == 0


async def test_unlabelled_embedding_free_stream_still_works(system):
    client, worker, _ = system
    s = SyntheticStream(seed=5, label_rate=0.0)
    for _ in range(12):
        payload = s.to_payload(s.sample(250), "plain")
        for ev in payload["events"]:
            ev.pop("embedding")
        assert (await client.post("/v1/events", json=payload)).status_code == 202
    assert await worker.drain() == 3000
    metrics = (await client.get("/v1/models/plain/metrics")).json()
    assert metrics and not any(m["detector"] == "mmd" for m in metrics)
    assert np.isfinite([m["statistic"] for m in metrics]).all()
