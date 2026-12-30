"""Single-cycle, local-only condition monitoring prototype."""

import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Annotated

import numpy as np
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .data import LEVELS, RATES
from .models import restore

Reading = Annotated[float, Field(strict=True, allow_inf_nan=False, ge=-1e9, le=1e9)]


class Cycle(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sensors: dict[str, list[Reading]]

    @model_validator(mode="after")
    def validate_cycle(self):
        if self.sensors.keys() != RATES.keys():
            raise ValueError("Expected exactly the 17 UCI sensor names")
        for s, hz in RATES.items():
            if len(self.sensors[s]) != 60 * hz:
                raise ValueError(f"{s} needs {60 * hz} samples")
        return self


@asynccontextmanager
async def lifespan(app):
    name = os.getenv("FAULTSENSE_MODEL", "xgb")
    if name not in ("forest", "xgb", "cnn", "gru", "dummy"):
        raise ValueError("Unknown model")
    app.state.bundle = restore(name)
    yield


app = FastAPI(title="FaultSense · research prototype", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def invalid(request: Request, exc):
    error = exc.errors()[0]
    return JSONResponse(
        status_code=422,
        content={"detail": error["msg"], "location": list(error["loc"])},
    )


@app.get("/health")
def health():
    b = app.state.bundle
    return {"status": "ok", "model": b.name, "version": b.version}


@app.post("/predict")
def predict(cycle: Cycle):
    start = time.perf_counter()
    b = app.state.bundle
    raw = {
        s: np.asarray(values, dtype="f")[None] for s, values in cycle.sensors.items()
    }
    probs = b.probabilities(b.transform(raw))
    outputs = {
        s: {"condition": levels[int(p[0].argmax())], "confidence": float(p[0].max())}
        for (s, levels), p in zip(LEVELS.items(), probs)
    }
    ms = 1000 * (time.perf_counter() - start)
    logging.getLogger("uvicorn.error").info("model=%s latency_ms=%.3f", b.name, ms)
    return {
        "model": b.name,
        "version": b.version,
        "latency_ms": ms,
        "components": outputs,
    }
