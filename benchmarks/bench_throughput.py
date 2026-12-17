"""Throughput (events/sec) of the three layers: monitor only, Redis Streams -> worker -> SQLite,
and HTTP ingestion. Every number is measured on the machine running the script; the client, the
API, Redis and the worker all share the same CPUs, which is reported in the output."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
import numpy as np
import redis
import redis.asyncio as aioredis

from driftguard.config import Settings
from driftguard.injector import DriftSpec, SyntheticStream
from driftguard.monitor import DriftMonitor, MonitorConfig
from driftguard.schemas import IngestRequest, encode_request
from driftguard.store import Store
from driftguard.worker import Worker


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_redis() -> tuple[str, subprocess.Popen | None]:
    url = os.environ.get("REDIS_URL")
    if url:
        return url, None
    port = free_port()
    proc = subprocess.Popen(
        ["redis-server", "--port", str(port), "--save", "", "--appendonly", "no"],
        stdout=subprocess.DEVNULL,
    )
    url = f"redis://127.0.0.1:{port}/0"
    for _ in range(50):
        try:
            redis.from_url(url).ping()
            return url, proc
        except redis.ConnectionError:
            time.sleep(0.1)
    raise RuntimeError("redis-server did not start")


def bench_monitor(events: int, batch: int, with_embedding: bool) -> dict:
    stream = SyntheticStream(seed=0, emb_dim=16, label_rate=1.0)
    spec = [DriftSpec()] * (events // batch)
    batches = [stream.sample(batch, sp) for sp in spec]
    if not with_embedding:
        for b in batches:
            b.embedding = None
    mon = DriftMonitor(stream.names, 16 if with_embedding else 0, MonitorConfig())
    t = time.perf_counter()
    for b in batches:
        mon.observe(b)
    dt = time.perf_counter() - t
    return {"events": events, "seconds": dt, "events_per_sec": events / dt}


async def bench_pipeline(url: str, events: int, entry: int) -> dict:
    client = aioredis.from_url(url, decode_responses=True)
    await client.flushall()
    stream = SyntheticStream(seed=1, label_rate=1.0)
    encoded = [
        encode_request(IngestRequest(**stream.to_payload(stream.sample(entry), "bench")))
        for _ in range(events // entry)
    ]
    settings = Settings(redis_url=url, stream="bench:events", group="bench", worker_batch=64)
    t = time.perf_counter()
    pipe = client.pipeline(transaction=False)
    for fields in encoded:
        pipe.xadd(settings.stream, fields)
    await pipe.execute()
    produce = time.perf_counter() - t
    with tempfile.TemporaryDirectory() as tmp:
        store = Store(f"sqlite:///{tmp}/bench.db")
        worker = Worker(client, store, settings)
        t = time.perf_counter()
        done = await worker.drain()
        consume = time.perf_counter() - t
        alerts = len(store.query_alerts("bench", 1000))
        store.close()
    await client.aclose()
    return {
        "events": done,
        "xadd_entries_per_sec": len(encoded) / produce,
        "worker_seconds": consume,
        "worker_events_per_sec": done / consume,
        "alerts_on_stationary_stream": alerts,
    }


async def bench_http(url: str, events: int, batch: int, concurrency: int) -> dict:
    port = free_port()
    with tempfile.TemporaryDirectory() as tmp:
        env = {
            **os.environ,
            "DRIFTGUARD_REDIS_URL": url,
            "DRIFTGUARD_DB_URL": f"sqlite:///{tmp}/api.db",
            "DRIFTGUARD_MAX_BACKLOG": "100000000",
        }
        server = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "driftguard.api:create_app",
                "--factory",
                "--port",
                str(port),
                "--log-level",
                "warning",
            ],
            env=env,
        )
        try:
            base = f"http://127.0.0.1:{port}"
            async with httpx.AsyncClient(base_url=base, timeout=30) as http:
                for _ in range(100):
                    try:
                        if (await http.get("/healthz")).status_code == 200:
                            break
                    except httpx.HTTPError:
                        await asyncio.sleep(0.1)
                stream = SyntheticStream(seed=2)
                bodies = [
                    json.dumps(stream.to_payload(stream.sample(batch), "http-bench")).encode()
                    for _ in range(32)
                ]
                total = events // batch
                counter = iter(range(total))
                headers = {"content-type": "application/json"}
                statuses: list[int] = []

                async def worker() -> None:
                    for i in counter:
                        r = await http.post("/v1/events", content=bodies[i % 32], headers=headers)
                        statuses.append(r.status_code)

                t = time.perf_counter()
                await asyncio.gather(*(worker() for _ in range(concurrency)))
                dt = time.perf_counter() - t
            ok = sum(s == 202 for s in statuses)
            return {
                "requests": total,
                "accepted_requests": ok,
                "batch": batch,
                "concurrency": concurrency,
                "seconds": dt,
                "events_per_sec": ok * batch / dt,
                "requests_per_sec": ok / dt,
            }
        finally:
            server.terminate()
            server.wait(timeout=10)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", type=int, default=100_000)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "results")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    url, proc = start_redis()
    try:
        info = redis.from_url(url).info("server")
        res = {
            "meta": {
                "cpu_count": os.cpu_count(),
                "platform": platform.platform(),
                "python": platform.python_version(),
                "numpy": np.__version__,
                "redis": info["redis_version"],
                "events": args.events,
            },
            "monitor_tabular_only": bench_monitor(args.events, 500, False),
            "monitor_with_16d_embedding_mmd": bench_monitor(args.events, 500, True),
            "redis_streams_worker_sqlite": asyncio.run(bench_pipeline(url, args.events, 250)),
            "http_ingest": asyncio.run(bench_http(url, args.events, 250, 8)),
        }
    finally:
        if proc:
            proc.terminate()
            proc.wait(timeout=10)
    (args.out / "throughput.json").write_text(json.dumps(res, indent=1))
    labels = {
        "monitor_tabular_only": ("Monitor only, 6 features + score, labels", "events_per_sec"),
        "monitor_with_16d_embedding_mmd": ("Monitor only, + 16-d embedding MMD", "events_per_sec"),
        "redis_streams_worker_sqlite": (
            "Redis Streams -> worker -> SQLite (drain)",
            "worker_events_per_sec",
        ),
        "http_ingest": ("HTTP ingest -> Redis (250-event requests, 8 clients)", "events_per_sec"),
    }
    rows = [(name, res[key][field]) for key, (name, field) in labels.items()]
    py = platform.python_version()
    md = [
        f"CPUs: {os.cpu_count()}, Redis {info['redis_version']}, Python {py}\n",
        "| stage | events/sec |",
        "|---|---|",
    ]
    md += [f"| {name} | {v:,.0f} |" for name, v in rows]
    (args.out / "throughput.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
