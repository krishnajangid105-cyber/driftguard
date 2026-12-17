from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field, fields

from driftguard.monitor import MonitorConfig


def monitor_config_from_env(env: Mapping[str, str]) -> MonitorConfig:
    overrides = {}
    for f in fields(MonitorConfig):
        raw = env.get(f"DRIFTGUARD_{f.name.upper()}")
        if raw is not None:
            overrides[f.name] = type(f.default)(raw)
    return MonitorConfig(**overrides)


@dataclass(frozen=True)
class Settings:
    redis_url: str = "redis://localhost:6379/0"
    db_url: str = "sqlite:///driftguard.db"
    stream: str = "driftguard:events"
    group: str = "driftguard-workers"
    stream_maxlen: int = 200_000
    max_backlog: int = 20_000
    worker_batch: int = 64
    worker_block_ms: int = 1000
    metrics_port: int = 9100
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    monitor: MonitorConfig = field(default_factory=MonitorConfig)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        env = os.environ if env is None else env
        d = cls()
        return cls(
            redis_url=env.get("DRIFTGUARD_REDIS_URL", d.redis_url),
            db_url=env.get("DRIFTGUARD_DB_URL", d.db_url),
            stream=env.get("DRIFTGUARD_STREAM", d.stream),
            group=env.get("DRIFTGUARD_GROUP", d.group),
            stream_maxlen=int(env.get("DRIFTGUARD_STREAM_MAXLEN", d.stream_maxlen)),
            max_backlog=int(env.get("DRIFTGUARD_MAX_BACKLOG", d.max_backlog)),
            worker_batch=int(env.get("DRIFTGUARD_WORKER_BATCH", d.worker_batch)),
            worker_block_ms=int(env.get("DRIFTGUARD_WORKER_BLOCK_MS", d.worker_block_ms)),
            metrics_port=int(env.get("DRIFTGUARD_METRICS_PORT", d.metrics_port)),
            api_host=env.get("DRIFTGUARD_API_HOST", d.api_host),
            api_port=int(env.get("DRIFTGUARD_API_PORT", d.api_port)),
            monitor=monitor_config_from_env(env),
        )
