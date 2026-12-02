"""REST service for one model.

    ESOXS_MODEL=general ESOXS_MODELS_DIR=/models uvicorn esoxs.api.main:app --port 8090

POST /v1/recognize        {"image": base64, "regions": [{x, y, w, h}] | null, "nbest": 3}
    -> {"model", "status", "lines": [{"text", "confidence", "box", "nbest": [{text, score}]}]}
    With regions: one line per region, in order (the contract HealthIO uses).
    Without regions (null/omitted): the page is preprocessed and lines are detected.
POST /v1/recognize/file   raw image bytes as the body (Content-Type image/*), ?nbest=&deskew=
    -> the full result: {"model", "status", "text", "confidence", "deskew_degrees", "lines"}
GET  /health              -> {"model", "status", "device"}
    status is read live from the registry. If the loaded version is rejected or retired
    while the service runs, every endpoint answers 503 until it is restarted on another.

The service keeps nothing: no image, crop or text is written to disk or logged. It has no
authentication; run it on an internal network only.
"""

import base64
import binascii
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from esoxs.core.detection import Box
from esoxs.core.pipeline import HandwritingRecognizer, open_image
from esoxs.models.registry import ModelNotFoundError

MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_REGIONS = 40
STATE: dict[str, HandwritingRecognizer] = {}


class Region(BaseModel):
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    w: float = Field(gt=0, le=1)
    h: float = Field(gt=0, le=1)


class RecognizeIn(BaseModel):
    image: str
    regions: list[Region] | None = Field(default=None, max_length=MAX_REGIONS)
    nbest: int = Field(default=3, ge=1, le=5)


def start(model: str, models_dir: str | None = None) -> None:
    STATE["rec"] = HandwritingRecognizer(model, models_dir=models_dir)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    if "rec" not in STATE:
        start(os.environ.get("ESOXS_MODEL", "general"), os.environ.get("ESOXS_MODELS_DIR"))
    yield


app = FastAPI(title="Esoxs", lifespan=lifespan, docs_url=None, redoc_url=None)


@app.exception_handler(ModelNotFoundError)
def _model_unusable(_: Request, exc: ModelNotFoundError) -> JSONResponse:
    """The loaded version was rejected or retired after start: stop serving it."""
    return JSONResponse({"detail": str(exc)}, status_code=503)


def _image(raw: bytes) -> Image.Image:
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "image too large")
    try:
        return open_image(raw)
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(422, "image could not be read") from exc


@app.get("/health")
def health() -> dict[str, str]:
    rec = STATE["rec"]
    return {"model": rec.version, "status": rec.status, "device": str(rec.device)}


@app.post("/v1/recognize")
def recognize(body: RecognizeIn) -> dict[str, Any]:
    try:
        raw = base64.b64decode(body.image, validate=True)
    except binascii.Error as exc:
        raise HTTPException(422, "image is not base64") from exc
    image = _image(raw)
    rec = STATE["rec"]
    regions = None if body.regions is None else [Box(**r.model_dump()) for r in body.regions]
    result = rec.predict(image, regions, nbest=body.nbest)
    return {"model": result.model, "status": result.status, "lines": result.as_dict()["lines"]}


@app.post("/v1/recognize/file")
async def recognize_file(request: Request, nbest: int = 1, deskew: bool = True) -> dict[str, Any]:
    if not 1 <= nbest <= 5:
        raise HTTPException(422, "nbest must be 1..5")
    raw = await request.body()
    return STATE["rec"].predict(_image(raw), nbest=nbest, deskew=deskew).as_dict()
