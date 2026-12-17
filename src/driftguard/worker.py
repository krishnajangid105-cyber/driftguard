from __future__ import annotations

import asyncio
import logging
import signal
import time
from dataclasses import dataclass

import numpy as np
import redis.asyncio as aioredis
from prometheus_client import start_http_server
from redis.exceptions import ResponseError

from driftguard.batch import EventBatch
from driftguard.config import Settings
from driftguard.metrics import WorkerMetrics
from driftguard.monitor import DriftMonitor
from driftguard.schemas import decode_entry
from driftguard.store import Store

log = logging.getLogger("driftguard.worker")


@dataclass
class _Decoded:
    entry_id: str
    names: list[str]
    batch: EventBatch


class Worker:
    """Consumes the event stream, drives one DriftMonitor per model, persists results."""

    def __init__(
        self,
        redis: aioredis.Redis,
        store: Store,
        settings: Settings,
        metrics: WorkerMetrics | None = None,
        consumer: str = "worker-1",
    ) -> None:
        self.redis, self.store, self.cfg = redis, store, settings
        self.metrics = metrics or WorkerMetrics()
        self.consumer = consumer
        self.monitors: dict[str, DriftMonitor] = {}
        self._seen: dict[str, int] = {}

    async def setup(self) -> None:
        try:
            await self.redis.xgroup_create(self.cfg.stream, self.cfg.group, id="0", mkstream=True)
        except ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise

    async def run(self, stop: asyncio.Event) -> None:
        await self.setup()
        await self._consume("0", block_ms=None, until_empty=True)
        while not stop.is_set():
            await self._consume(">", block_ms=self.cfg.worker_block_ms, until_empty=False)

    async def drain(self) -> int:
        """Process everything currently queued (pending first); returns events handled."""
        await self.setup()
        total = await self._consume("0", block_ms=None, until_empty=True)
        return total + await self._consume(">", block_ms=None, until_empty=True)

    async def _consume(self, start_id: str, block_ms: int | None, until_empty: bool) -> int:
        total = 0
        while True:
            resp = await self.redis.xreadgroup(
                self.cfg.group,
                self.consumer,
                {self.cfg.stream: start_id},
                count=self.cfg.worker_batch,
                block=block_ms,
            )
            entries = resp[0][1] if resp else []
            if not entries:
                break
            total += await self._handle(entries)
            if start_id != ">":
                start_id = entries[-1][0]
            if not until_empty:
                break
        self.metrics.backlog.set(await self._backlog())
        return total

    async def _backlog(self) -> int:
        try:
            groups = await self.redis.xinfo_groups(self.cfg.stream)
        except ResponseError:
            return 0
        for g in groups:
            if g["name"] == self.cfg.group:
                return int(g.get("lag") or 0) + int(g.get("pending") or 0)
        return 0

    async def _handle(self, entries: list) -> int:
        grouped: dict[str, list[_Decoded]] = {}
        done = 0
        for entry_id, fields in entries:
            try:
                model_id, names, batch = decode_entry(fields)
                grouped.setdefault(model_id, []).append(_Decoded(entry_id, names, batch))
            except Exception as exc:  # malformed payloads go to the dead-letter stream
                await self._dead_letter(entry_id, fields, f"decode: {exc!r}")
        for model_id, items in grouped.items():
            try:
                done += await asyncio.to_thread(self._process, model_id, items)
            except Exception as exc:
                log.exception("processing failed for %s", model_id)
                for it in items:
                    await self._dead_letter(it.entry_id, {"model": model_id}, f"process: {exc!r}")
        await self.redis.xack(self.cfg.stream, self.cfg.group, *[e[0] for e in entries])
        return done

    async def _dead_letter(self, entry_id: str, fields: dict, reason: str) -> None:
        self.metrics.dropped.labels("dead_letter").inc()
        await self.redis.xadd(
            f"{self.cfg.stream}:dead",
            {"origin_id": entry_id, "reason": reason, "model": fields.get("model", "")},
            maxlen=10_000,
            approximate=True,
        )

    def _process(self, model_id: str, items: list[_Decoded]) -> int:
        names = items[0].names
        emb_dim = items[0].batch.embedding.shape[1] if items[0].batch.embedding is not None else 0
        monitor = self.monitors.get(model_id)
        if monitor is None:
            monitor = DriftMonitor(names, emb_dim, self.cfg.monitor)
            self.monitors[model_id] = monitor
        good = [
            i
            for i in items
            if i.names == monitor.features
            and (i.batch.embedding.shape[1] if i.batch.embedding is not None else 0)
            == monitor.emb_dim
        ]
        dropped = sum(len(i.batch) for i in items) - sum(len(i.batch) for i in good)
        if dropped:
            self.metrics.dropped.labels("schema_mismatch").inc(dropped)
        if not good:
            return 0
        started = time.perf_counter()
        merged = EventBatch(
            features=np.vstack([i.batch.features for i in good]),
            score=np.concatenate([i.batch.score for i in good]),
            label=np.concatenate([i.batch.label for i in good]),
            ts=np.concatenate([i.batch.ts for i in good]),
            embedding=np.vstack([i.batch.embedding for i in good]) if monitor.emb_dim else None,
        )
        out = monitor.observe(merged)
        self.store.insert_metrics(model_id, out.metrics)
        self.store.insert_alerts(model_id, out.alerts)
        self.store.insert_slice_reports(model_id, out.slice_reports)
        self.store.upsert_model(
            model_id,
            monitor.features,
            monitor.emb_dim,
            monitor.seq,
            monitor.reference_ready,
            float(merged.ts[-1]),
        )
        n = len(merged)
        self.metrics.record(model_id, out, n, time.perf_counter() - started)
        return n


async def _amain() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    settings = Settings.from_env()
    redis = aioredis.from_url(settings.redis_url, decode_responses=True)
    worker = Worker(redis, Store(settings.db_url), settings)
    start_http_server(settings.metrics_port, registry=worker.metrics.registry)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    log.info("worker consuming %s as %s", settings.stream, worker.consumer)
    await worker.run(stop)
    await redis.aclose()


def main() -> None:
    asyncio.run(_amain())


if __name__ == "__main__":
    main()
