from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterable
from typing import Any

from driftguard.monitor import Alert, MetricPoint, SliceReport

_TABLES = """
CREATE TABLE IF NOT EXISTS models (
    model_id TEXT PRIMARY KEY, features TEXT NOT NULL, embedding_dim INTEGER NOT NULL,
    events_seen BIGINT NOT NULL, reference_ready INTEGER NOT NULL,
    updated_at DOUBLE PRECISION NOT NULL
);
CREATE TABLE IF NOT EXISTS metrics (
    id {pk}, model_id TEXT NOT NULL, ts DOUBLE PRECISION NOT NULL, seq BIGINT NOT NULL,
    feature TEXT NOT NULL, detector TEXT NOT NULL, statistic DOUBLE PRECISION NOT NULL,
    p_value DOUBLE PRECISION, drifted INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS metrics_lookup ON metrics (model_id, detector, feature, seq);
CREATE TABLE IF NOT EXISTS alerts (
    id {pk}, model_id TEXT NOT NULL, ts DOUBLE PRECISION NOT NULL, seq BIGINT NOT NULL,
    detector TEXT NOT NULL, feature TEXT, statistic DOUBLE PRECISION NOT NULL, detail TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS alerts_lookup ON alerts (model_id, seq);
CREATE TABLE IF NOT EXISTS slice_reports (
    id {pk}, model_id TEXT NOT NULL, ts DOUBLE PRECISION NOT NULL, seq BIGINT NOT NULL,
    kind TEXT NOT NULL, payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS slice_lookup ON slice_reports (model_id, seq);
"""


class Store:
    """Time-series store over SQLite (default) or PostgreSQL (``postgresql://`` URLs)."""

    def __init__(self, url: str) -> None:
        self._lock = threading.Lock()
        self._pg = url.startswith(("postgres://", "postgresql://"))
        if self._pg:
            import psycopg

            self._conn: Any = psycopg.connect(url, autocommit=True)
            pk = "BIGSERIAL PRIMARY KEY"
        else:
            path = url.removeprefix("sqlite:///") or ":memory:"
            self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA busy_timeout=5000")
            pk = "INTEGER PRIMARY KEY AUTOINCREMENT"
        for stmt in _TABLES.format(pk=pk).split(";"):
            if stmt.strip():
                self._execute(stmt)

    def close(self) -> None:
        self._conn.close()

    def _sql(self, sql: str) -> str:
        return sql.replace("?", "%s") if self._pg else sql

    def _execute(self, sql: str, params: Iterable[Any] = ()) -> list[tuple]:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(self._sql(sql), tuple(params))
            return cur.fetchall() if cur.description else []

    def _executemany(self, sql: str, rows: list[tuple]) -> None:
        if not rows:
            return
        with self._lock:
            cur = self._conn.cursor()
            if not self._pg:
                self._conn.execute("BEGIN")
            try:
                cur.executemany(self._sql(sql), rows)
            except BaseException:
                if not self._pg:
                    self._conn.execute("ROLLBACK")
                raise
            if not self._pg:
                self._conn.execute("COMMIT")

    def upsert_model(
        self,
        model_id: str,
        features: list[str],
        embedding_dim: int,
        seen: int,
        ready: bool,
        ts: float,
    ) -> None:
        self._execute(
            "INSERT INTO models (model_id, features, embedding_dim, events_seen, reference_ready,"
            " updated_at) VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT (model_id) DO UPDATE SET"
            " events_seen = excluded.events_seen, reference_ready = excluded.reference_ready,"
            " updated_at = excluded.updated_at",
            (model_id, json.dumps(features), embedding_dim, seen, int(ready), ts),
        )

    def insert_metrics(self, model_id: str, points: list[MetricPoint]) -> None:
        self._executemany(
            "INSERT INTO metrics"
            " (model_id, ts, seq, feature, detector, statistic, p_value, drifted)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    model_id,
                    p.ts,
                    p.seq,
                    p.feature,
                    p.detector,
                    p.statistic,
                    p.p_value,
                    int(p.drifted),
                )
                for p in points
            ],
        )

    def insert_alerts(self, model_id: str, alerts: list[Alert]) -> None:
        self._executemany(
            "INSERT INTO alerts (model_id, ts, seq, detector, feature, statistic, detail)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (model_id, a.ts, a.seq, a.detector, a.feature, a.statistic, json.dumps(a.detail))
                for a in alerts
            ],
        )

    def insert_slice_reports(self, model_id: str, reports: list[SliceReport]) -> None:
        self._executemany(
            "INSERT INTO slice_reports (model_id, ts, seq, kind, payload) VALUES (?, ?, ?, ?, ?)",
            [(model_id, r.ts, r.seq, r.kind, json.dumps(r.to_dict())) for r in reports],
        )

    def list_models(self) -> list[dict[str, Any]]:
        rows = self._execute(
            "SELECT model_id, features, embedding_dim, events_seen, reference_ready, updated_at"
            " FROM models ORDER BY model_id"
        )
        return [
            {
                "model_id": r[0],
                "features": json.loads(r[1]),
                "embedding_dim": r[2],
                "events_seen": r[3],
                "reference_ready": bool(r[4]),
                "updated_at": r[5],
            }
            for r in rows
        ]

    def query_metrics(
        self,
        model_id: str,
        detector: str | None = None,
        feature: str | None = None,
        limit: int = 2000,
    ) -> list[dict[str, Any]]:
        sql = (
            "SELECT ts, seq, feature, detector, statistic, p_value, drifted"
            " FROM metrics WHERE model_id = ?"
        )
        params: list[Any] = [model_id]
        if detector:
            sql += " AND detector = ?"
            params.append(detector)
        if feature:
            sql += " AND feature = ?"
            params.append(feature)
        sql += " ORDER BY seq DESC, id DESC LIMIT ?"
        params.append(limit)
        rows = self._execute(sql, params)[::-1]
        return [
            {
                "ts": r[0],
                "seq": r[1],
                "feature": r[2],
                "detector": r[3],
                "statistic": r[4],
                "p_value": r[5],
                "drifted": bool(r[6]),
            }
            for r in rows
        ]

    def query_alerts(self, model_id: str, limit: int = 100) -> list[dict[str, Any]]:
        rows = self._execute(
            "SELECT ts, seq, detector, feature, statistic, detail FROM alerts WHERE model_id = ?"
            " ORDER BY seq DESC, id DESC LIMIT ?",
            (model_id, limit),
        )
        return [
            {
                "ts": r[0],
                "seq": r[1],
                "detector": r[2],
                "feature": r[3],
                "statistic": r[4],
                "detail": json.loads(r[5]),
            }
            for r in rows
        ]

    def query_slice_reports(self, model_id: str, limit: int = 5) -> list[dict[str, Any]]:
        rows = self._execute(
            "SELECT ts, seq, kind, payload FROM slice_reports WHERE model_id = ?"
            " ORDER BY seq DESC, id DESC LIMIT ?",
            (model_id, limit),
        )
        return [{"ts": r[0], "seq": r[1], **json.loads(r[3])} for r in rows]
