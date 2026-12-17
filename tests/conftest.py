import os

import pytest
import redis.asyncio as aioredis

from driftguard.config import Settings
from driftguard.store import Store


@pytest.fixture
async def redis_client():
    url = os.environ.get("REDIS_URL")
    if url:
        client = aioredis.from_url(url, decode_responses=True)
    else:
        import fakeredis

        client = fakeredis.FakeAsyncRedis(decode_responses=True)
    await client.flushall()
    yield client
    await client.flushall()
    await client.aclose()


def _backends():
    backends = ["sqlite"]
    if os.environ.get("DRIFTGUARD_TEST_POSTGRES_URL"):
        backends.append("postgres")
    return backends


@pytest.fixture(params=_backends())
def store(request, tmp_path):
    if request.param == "postgres":
        s = Store(os.environ["DRIFTGUARD_TEST_POSTGRES_URL"])
        for table in ("metrics", "alerts", "slice_reports", "models"):
            s._execute(f"TRUNCATE {table}")
    else:
        s = Store(f"sqlite:///{tmp_path / 'dg.db'}")
    yield s
    s.close()


@pytest.fixture
def settings():
    return Settings(stream="dg:test", group="dg-test", max_backlog=50, worker_batch=16)
