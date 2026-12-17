import asyncio
import time
from contextlib import asynccontextmanager

import redis.asyncio as aioredis
import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, generate_latest
from redis.exceptions import RedisError

from driftguard.config import Settings
from driftguard.dashboard import PAGE
from driftguard.metrics import IngestMetrics
from driftguard.schemas import IngestRequest, encode_request
from driftguard.store import Store

_BACKLOG_CACHE_SECONDS = 0.25


def create_app(
    settings: Settings | None = None,
    redis: aioredis.Redis | None = None,
    store: Store | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    registry = CollectorRegistry()
    metrics = IngestMetrics(registry)
    state: dict = {"redis": redis, "store": store, "backlog": (0.0, 0)}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        owns_redis = state["redis"] is None
        if owns_redis:
            state["redis"] = aioredis.from_url(settings.redis_url, decode_responses=True)
        if state["store"] is None:
            state["store"] = Store(settings.db_url)
        yield
        if owns_redis:
            await state["redis"].aclose()

    app = FastAPI(title="DriftGuard", version="0.1.0", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def invalid(_: Request, exc: RequestValidationError) -> JSONResponse:
        metrics.rejected.labels("invalid").inc()
        detail = [{"loc": e["loc"], "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
        return JSONResponse({"detail": detail}, status_code=422)

    async def backlog() -> int:
        stamp, value = state["backlog"]
        now = time.monotonic()
        if now - stamp > _BACKLOG_CACHE_SECONDS:
            value = await state["redis"].xlen(settings.stream)
            state["backlog"] = (now, value)
        return value

    @app.post("/v1/events", status_code=202)
    async def ingest(req: IngestRequest) -> dict:
        try:
            if await backlog() >= settings.max_backlog:
                metrics.rejected.labels("backpressure").inc()
                raise HTTPException(429, "ingestion backlog is full", headers={"Retry-After": "1"})
            await state["redis"].xadd(
                settings.stream,
                encode_request(req),
                maxlen=settings.stream_maxlen,
                approximate=True,
            )
        except RedisError as exc:
            metrics.rejected.labels("redis_unavailable").inc()
            raise HTTPException(503, "event buffer unavailable") from exc
        state["backlog"] = (state["backlog"][0], state["backlog"][1] + 1)
        metrics.events.labels(req.model_id).inc(len(req.events))
        return {"accepted": len(req.events)}

    @app.get("/healthz")
    async def healthz() -> dict:
        try:
            await state["redis"].ping()
        except RedisError as exc:
            raise HTTPException(503, "redis unreachable") from exc
        return {"status": "ok"}

    @app.get("/metrics")
    async def prometheus() -> Response:
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/v1/models")
    async def models() -> list:
        return await asyncio.to_thread(state["store"].list_models)

    @app.get("/v1/models/{model_id}/metrics")
    async def model_metrics(
        model_id: str,
        detector: str | None = None,
        feature: str | None = None,
        limit: int = Query(2000, ge=1, le=20000),
    ) -> list:
        return await asyncio.to_thread(
            state["store"].query_metrics, model_id, detector, feature, limit
        )

    @app.get("/v1/models/{model_id}/alerts")
    async def model_alerts(model_id: str, limit: int = Query(100, ge=1, le=1000)) -> list:
        return await asyncio.to_thread(state["store"].query_alerts, model_id, limit)

    @app.get("/v1/models/{model_id}/slices")
    async def model_slices(model_id: str, limit: int = Query(5, ge=1, le=50)) -> list:
        return await asyncio.to_thread(state["store"].query_slice_reports, model_id, limit)

    @app.get("/", response_class=HTMLResponse)
    async def dashboard() -> str:
        return PAGE

    return app


def main() -> None:
    settings = Settings.from_env()
    uvicorn.run(
        "driftguard.api:create_app", factory=True, host=settings.api_host, port=settings.api_port
    )


if __name__ == "__main__":
    main()
