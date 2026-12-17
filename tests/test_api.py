import httpx
import pytest

from driftguard.api import create_app

EVENT = {"features": {"a": 1.0, "b": 2.0}, "prediction": 0.7}


@pytest.fixture
async def client(redis_client, store, settings):
    app = create_app(settings, redis_client, store)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
        c.app, c.redis = app, redis_client
        yield c


async def test_ingest_buffers_one_entry_per_request(client, settings):
    body = {"model_id": "m1", "events": [EVENT, {**EVENT, "label": 1}]}
    r = await client.post("/v1/events", json=body)
    assert r.status_code == 202 and r.json() == {"accepted": 2}
    entries = await client.redis.xrange(settings.stream)
    assert len(entries) == 1 and entries[0][1]["model"] == "m1" and entries[0][1]["n"] == "2"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda b: b["events"][0].update(prediction=1.5),
        lambda b: b["events"][0].update(label=2),
        lambda b: b["events"][0].update(features={}),
        lambda b: b["events"][1].update(features={"a": 1.0}),
        lambda b: b["events"][1].update(embedding=[0.1]),
        lambda b: b.update(model_id="bad id!"),
        lambda b: b.update(events=[]),
    ],
)
async def test_invalid_payloads_are_rejected(client, mutate):
    body = {"model_id": "m", "events": [dict(EVENT), dict(EVENT)]}
    mutate(body)
    assert (await client.post("/v1/events", json=body)).status_code == 422
    assert await client.redis.xlen("dg:test") == 0


async def test_non_finite_numbers_rejected(client):
    raw = b'{"model_id":"m","events":[{"features":{"a":NaN},"prediction":0.5}]}'
    r = await client.post("/v1/events", content=raw, headers={"content-type": "application/json"})
    assert r.status_code == 422


async def test_backpressure_returns_429(client, settings):
    for _ in range(settings.max_backlog):
        await client.redis.xadd(settings.stream, {"model": "x", "n": "1", "data": "{}"})
    r = await client.post("/v1/events", json={"model_id": "m", "events": [EVENT]})
    assert r.status_code == 429 and r.headers["retry-after"] == "1"
    assert 'reason="backpressure"' in (await client.get("/metrics")).text


async def test_metrics_health_dashboard_and_empty_reads(client):
    await client.post("/v1/events", json={"model_id": "m", "events": [EVENT] * 3})
    text = (await client.get("/metrics")).text
    assert 'driftguard_ingested_events_total{model_id="m"} 3.0' in text
    assert (await client.get("/healthz")).json() == {"status": "ok"}
    assert "DriftGuard" in (await client.get("/")).text
    assert (await client.get("/v1/models")).json() == []
    assert (await client.get("/v1/models/nope/alerts")).json() == []
    assert (await client.get("/v1/models/nope/metrics?limit=0")).status_code == 422
