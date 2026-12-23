#!/usr/bin/env python3
"""FastAPI backend for the Seed Germination Monitoring web dashboard.

The frontend can run as static HTML, but this backend is the integration point
for real PyTorch `.pth` inference. ONNX is optional and only needed for
browser-side or ONNX Runtime deployment.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, BinaryIO, Callable

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from src.inference.model_registry import load_registry


PROJECT_ROOT = Path(__file__).resolve().parents[2]
WEB_ROOT = PROJECT_ROOT / "web"
REGISTRY_PATH = PROJECT_ROOT / "configs" / "model_registry.json"
MAX_UPLOAD_BYTES = 15 * 1024 * 1024

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Seed Germination Monitoring API",
    description="Backend API for PyTorch checkpoint inference and dashboard integration.",
    version="1.0.0",
)


def is_available(model: dict[str, Any]) -> bool:
    """The detector checkpoint is too large for Git, so a fresh clone lacks it."""
    return model.get("status") == "ready" and (PROJECT_ROOT / model["checkpoint_path"]).is_file()


def run_prediction(file: UploadFile, predict: Callable[[BinaryIO], dict[str, Any]]) -> dict[str, Any]:
    if file.size is not None and file.size > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image is larger than 15 MB.")
    try:
        with Image.open(file.file) as image:
            image.verify()
        file.file.seek(0)
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=400, detail="The file is not a readable image.") from exc

    try:
        result = predict(file.file)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail="This model's checkpoint is not in the repository. See README, section Checkpoint.",
        ) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Unknown model for this task.") from exc
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed. See the server log.") from exc
    result.pop("image_path", None)
    return result


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/models")
def models() -> dict[str, Any]:
    registry = load_registry(REGISTRY_PATH)
    for model in registry["models"]:
        model["available"] = is_available(model)
    return registry


# Plain `def`: FastAPI runs these in a worker thread, so inference does not block the server.
@app.post("/api/predict/crop")
def predict_crop(
    file: UploadFile = File(...),
    model_id: str | None = Form(default=None),
) -> dict[str, Any]:
    from src.inference.predict_one import predict_image

    return run_prediction(
        file,
        lambda image: predict_image(image, model_id, REGISTRY_PATH, device_name="cpu"),
    )


@app.post("/api/predict/detect")
def predict_detect(
    file: UploadFile = File(...),
    model_id: str | None = Form(default=None),
    score_threshold: float | None = Form(default=None, ge=0, le=1),
) -> dict[str, Any]:
    from src.inference.predict_detection import predict_detections

    return run_prediction(
        file,
        lambda image: predict_detections(
            image, model_id, REGISTRY_PATH, score_threshold=score_threshold, device_name="cpu"
        ),
    )


@app.get("/")
def dashboard() -> FileResponse:
    return FileResponse(WEB_ROOT / "index.html")


app.mount("/assets", StaticFiles(directory=WEB_ROOT / "assets"), name="assets")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.webapp.api:app", host="127.0.0.1", port=8000, reload=True)
