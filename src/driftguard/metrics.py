from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

from driftguard.monitor import MonitorOutput


class IngestMetrics:
    def __init__(self, registry: CollectorRegistry) -> None:
        self.events = Counter(
            "driftguard_ingested_events_total", "Events accepted", ["model_id"], registry=registry
        )
        self.rejected = Counter(
            "driftguard_rejected_requests_total", "Rejected requests", ["reason"], registry=registry
        )


class WorkerMetrics:
    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()
        r = self.registry
        self.events = Counter(
            "driftguard_events_processed_total", "Events analysed", ["model_id"], registry=r
        )
        self.dropped = Counter(
            "driftguard_dropped_events_total", "Events dropped", ["reason"], registry=r
        )
        self.alerts = Counter(
            "driftguard_alerts_total", "Alerts raised", ["model_id", "detector"], registry=r
        )
        self.slice_reports = Counter(
            "driftguard_slice_reports_total", "Slice reports", ["model_id", "kind"], registry=r
        )
        self.batch_seconds = Histogram(
            "driftguard_batch_seconds",
            "Time to analyse one model batch",
            buckets=(0.001, 0.005, 0.02, 0.1, 0.5, 2.0, 10.0),
            registry=r,
        )
        self.statistic = Gauge(
            "driftguard_drift_statistic",
            "Latest drift statistic",
            ["model_id", "feature", "detector"],
            registry=r,
        )
        self.backlog = Gauge("driftguard_stream_backlog", "Unread stream entries", registry=r)

    def record(self, model_id: str, out: MonitorOutput, n_events: int, seconds: float) -> None:
        self.events.labels(model_id).inc(n_events)
        self.batch_seconds.observe(seconds)
        for p in out.metrics:
            self.statistic.labels(model_id, p.feature, p.detector).set(p.statistic)
        for a in out.alerts:
            self.alerts.labels(model_id, a.detector).inc()
        for s in out.slice_reports:
            self.slice_reports.labels(model_id, s.kind).inc()
