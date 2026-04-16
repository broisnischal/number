"""
FastAPI server for Nepali digit recognition.
Local: uv run uvicorn app:app --reload --host 0.0.0.0 --port 8000
HF Space: uvicorn listens on 7860 (see Dockerfile).
"""

import base64
import os
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from predict_multi import (
    DEFAULT_DATASET_DIR,
    DEFAULT_MODEL_PATH,
    build_embedding_bank,
    load_training_gallery,
    predict_multi_image,
)

MODEL_PATH = os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH)
DATASET_DIR = os.environ.get("DATASET_DIR", DEFAULT_DATASET_DIR)

_model = None
_gallery = None
_emb_bank = None
_emb_labels = None


def _load_artifacts():
    global _model, _gallery, _emb_bank, _emb_labels
    if not Path(MODEL_PATH).is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    _model = tf.keras.models.load_model(MODEL_PATH)
    _gallery = load_training_gallery(DATASET_DIR)
    if _gallery:
        _emb_bank, _emb_labels = build_embedding_bank(_model, _gallery)
    else:
        _emb_bank, _emb_labels = None, None


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_artifacts()
    yield


app = FastAPI(title="Nepali digits API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("CORS_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC = Path(__file__).resolve().parent / "static"
if STATIC.is_dir():
    app.mount("/assets", StaticFiles(directory=STATIC), name="assets")


@app.get("/")
async def serve_index():
    index = STATIC / "index.html"
    if not index.is_file():
        return {"message": "Place static/index.html next to app.py", "api": "/api/predict"}
    return FileResponse(index)


def _bytes_to_gray(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    if img is None:
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is not None:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def _debug_b64(gray_orig: np.ndarray, boxes: list) -> str | None:
    if gray_orig is None or not boxes:
        return None
    vis = cv2.cvtColor(gray_orig, cv2.COLOR_GRAY2BGR)
    for b in boxes:
        x1, y1, x2, y2 = b
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
    ok, buf = cv2.imencode(".png", vis)
    if not ok:
        return None
    return base64.b64encode(buf.tobytes()).decode("ascii")


@app.get("/health")
async def health():
    return {
        "ok": True,
        "model": MODEL_PATH,
        "model_loaded": _model is not None,
        "dataset_gallery_size": len(_gallery) if _gallery else 0,
    }


@app.post("/api/predict")
async def predict(
    file: UploadFile = File(...),
    layout: str = Query("blobs"),
    expected_digits: int = Query(3, ge=1, le=20),
    decode: str = Query("embedding"),
    preprocess: str = Query("box"),
    box_source: str = Query("original"),
    debug_image: bool = Query(False),
):
    """
    Upload a PNG/JPEG image. Returns JSON with digit predictions.

    Query params match predict_multi.py (layout, decode, etc.).
    """
    if _model is None:
        raise HTTPException(503, "Model not loaded")

    data = await file.read()
    if not data:
        raise HTTPException(400, "Empty file")

    gray_orig = _bytes_to_gray(data)
    if gray_orig is None:
        raise HTTPException(400, "Could not decode image (use PNG or JPEG)")

    try:
        result = predict_multi_image(
            gray_orig,
            _model,
            layout=layout,
            expected_digits=expected_digits,
            decode=decode,
            preprocess=preprocess,
            box_source=box_source,
            dataset_dir=DATASET_DIR,
            gallery=_gallery,
            emb_bank=_emb_bank,
            emb_labels=_emb_labels,
        )
    except Exception as e:
        raise HTTPException(500, str(e)) from e

    out = dict(result)
    if debug_image and result.get("boxes"):
        out["debug_image_png_base64"] = _debug_b64(gray_orig, result["boxes"])
    return out
