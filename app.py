"""FastAPI backend for Food Recognition (bonus).

Run from the repository root:
    uvicorn api.app:app --reload --port 8000
Then open http://127.0.0.1:8000/ (web UI with Grad-CAM) or http://127.0.0.1:8000/docs (Swagger UI).
"""
from __future__ import annotations

import base64
import io
import sys
import time
from contextlib import asynccontextmanager
from enum import Enum
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile  # noqa: E402
from fastapi.concurrency import run_in_threadpool  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from PIL import Image, UnidentifiedImageError  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from food_utils import ARCHS  # noqa: E402
from inference import ModelRegistry  # noqa: E402

WEB_DIR = Path(__file__).resolve().parents[1] / "frontend" / "web"
MAX_BYTES = 10 * 1024 * 1024
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}

# Enum -> Swagger UI shows a drop-down with the compared models
ModelName = Enum("ModelName", {a: a for a in ARCHS}, type=str)


class Prediction(BaseModel):
    label: str
    confidence: float


class PredictResponse(BaseModel):
    model: str
    predictions: list[Prediction]
    inference_ms: float


class ExplainResponse(BaseModel):
    model: str
    label: str                 # the class the heat map explains (= the model's top-1 prediction)
    confidence: float
    image: str                 # data URL (JPEG): Grad-CAM heat map blended onto the uploaded photo
    inference_ms: float


class HealthResponse(BaseModel):
    status: str
    device: str
    loaded_models: list[str]


@asynccontextmanager
async def lifespan(app: FastAPI):
    registry = ModelRegistry()
    registry.load_all()          # models are loaded ONCE at startup, never per request
    app.state.registry = registry
    print("Loaded models:", registry.available, "| device:", registry.device)
    yield


app = FastAPI(title="Food Recognition API", version="1.0.0", lifespan=lifespan,
              description="Classifies a food photo with any of the compared CNNs (Food-101 subset).")

# CORS lets the web UI also work when index.html is opened straight from disk (file://)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/", include_in_schema=False)
def web_ui():
    """Serve the web front end (frontend/web/index.html) from the same server as the API."""
    index = WEB_DIR / "index.html"
    if not index.exists():
        raise HTTPException(404, "frontend/web/index.html not found.")
    return FileResponse(index)


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health(request: Request):
    reg: ModelRegistry = request.app.state.registry
    if not reg.available:
        raise HTTPException(503, "No model checkpoints found in models/. Run the model notebooks first.")
    return HealthResponse(status="ok", device=str(reg.device), loaded_models=reg.available)


@app.get("/models", tags=["system"])
def list_models(request: Request):
    reg: ModelRegistry = request.app.state.registry
    return {"available": reg.available, "default": reg.default_model, "classes": reg.classes}


async def _read_request(request: Request, file: UploadFile, model_name):
    """Shared validation for /predict and /explain: returns (registry, model name, PIL image)."""
    reg: ModelRegistry = request.app.state.registry
    if not reg.available:
        raise HTTPException(503, "No models loaded.")

    name = model_name.value if model_name else reg.default_model
    if name not in reg.models:
        raise HTTPException(404, f"Model '{name}' is not loaded. Available: {reg.available}")

    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(415, f"Unsupported file type '{file.content_type}'. Use one of {sorted(ALLOWED_TYPES)}.")
    data = await file.read(MAX_BYTES + 1)
    if not data:
        raise HTTPException(400, "Uploaded file is empty.")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "File too large (max 10 MB).")
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "The file is not a valid image.")
    return reg, name, image


@app.post("/predict", response_model=PredictResponse, tags=["prediction"])
async def predict(
    request: Request,
    file: UploadFile = File(..., description="Food photo (jpeg/png/webp/bmp, max 10 MB)"),
    model_name: ModelName | None = Query(None, description="Model to use. Default = best model on the test set."),
):
    reg, name, image = await _read_request(request, file, model_name)
    top3, ms = await run_in_threadpool(reg.predict, name, image, 3)
    return PredictResponse(model=name, predictions=top3, inference_ms=round(ms, 2))


@app.post("/explain", response_model=ExplainResponse, tags=["prediction"])
async def explain(
    request: Request,
    file: UploadFile = File(..., description="Food photo (jpeg/png/webp/bmp, max 10 MB)"),
    model_name: ModelName | None = Query(None, description="Model to use. Default = best model on the test set."),
):
    """Grad-CAM: shows which parts of the photo pushed the model towards its top-1 prediction."""
    reg, name, image = await _read_request(request, file, model_name)
    t0 = time.perf_counter()
    overlay, label, conf = await run_in_threadpool(reg.gradcam_image, name, image)
    buf = io.BytesIO()
    Image.fromarray(overlay).save(buf, format="JPEG", quality=88)
    data_url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    return ExplainResponse(model=name, label=label, confidence=round(conf, 4), image=data_url,
                           inference_ms=round((time.perf_counter() - t0) * 1000, 2))
