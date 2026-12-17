from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
from pydantic import BaseModel, Field, model_validator

from driftguard.batch import EventBatch

Finite = Field(allow_inf_nan=False)


class Event(BaseModel):
    ts: float | None = Field(default=None, allow_inf_nan=False)
    features: dict[str, float] = Field(min_length=1)
    prediction: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    label: int | None = Field(default=None, ge=0, le=1)
    embedding: list[float] | None = None

    @model_validator(mode="after")
    def _finite(self) -> Event:
        if not all(np.isfinite(v) for v in self.features.values()):
            raise ValueError("feature values must be finite")
        if self.embedding is not None and not all(np.isfinite(v) for v in self.embedding):
            raise ValueError("embedding values must be finite")
        return self


class IngestRequest(BaseModel):
    model_id: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.:-]+$")
    events: list[Event] = Field(min_length=1, max_length=5000)

    @model_validator(mode="after")
    def _consistent(self) -> IngestRequest:
        keys = set(self.events[0].features)
        emb = len(self.events[0].embedding) if self.events[0].embedding is not None else None
        for e in self.events:
            if set(e.features) != keys:
                raise ValueError("all events in a request must carry the same feature names")
            if (len(e.embedding) if e.embedding is not None else None) != emb:
                raise ValueError("all events in a request must carry embeddings of equal size")
        return self


def encode_request(req: IngestRequest, now: float | None = None) -> dict[str, str]:
    """Pack a request into one stream entry with a columnar JSON body."""
    now = time.time() if now is None else now
    names = sorted(req.events[0].features)
    has_emb = req.events[0].embedding is not None
    body: dict[str, Any] = {
        "names": names,
        "x": [[e.features[k] for k in names] for e in req.events],
        "score": [e.prediction for e in req.events],
        "label": [e.label for e in req.events],
        "ts": [e.ts if e.ts is not None else now for e in req.events],
        "emb": [e.embedding for e in req.events] if has_emb else None,
    }
    return {"model": req.model_id, "n": str(len(req.events)), "data": json.dumps(body)}


def decode_entry(fields: dict[str, str]) -> tuple[str, list[str], EventBatch]:
    body = json.loads(fields["data"])
    emb = np.asarray(body["emb"], dtype=float) if body["emb"] is not None else None
    batch = EventBatch(
        features=np.asarray(body["x"], dtype=float),
        score=np.asarray(body["score"], dtype=float),
        label=np.asarray(body["label"], dtype=float),
        ts=np.asarray(body["ts"], dtype=float),
        embedding=emb,
    )
    return fields["model"], list(body["names"]), batch
