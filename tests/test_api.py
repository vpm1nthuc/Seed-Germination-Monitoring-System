import csv
import json
import re
from io import BytesIO
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from src.inference.predict_detection import format_detections
from src.webapp.api import app

ROOT = Path(__file__).resolve().parents[1]
DEMO_IMAGE = ROOT / "data/demo/raw_images/zm4_3_img047.jpg"
client = TestClient(app)


def read_csv(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def detector_available():
    models = client.get("/api/models").json()["models"]
    return next(model["available"] for model in models if model["id"] == "faster_rcnn_scratch")


def test_dashboard_and_registry_are_served():
    assert "Seed Germination Monitoring" in client.get("/").text
    models = {model["id"]: model for model in client.get("/api/models").json()["models"]}
    assert models["custom_cnn_baseline"]["available"] is True


def test_crop_classifier_runs_with_the_committed_checkpoint():
    buffer = BytesIO()
    Image.open(DEMO_IMAGE).crop((100, 100, 160, 170)).save(buffer, "PNG")
    response = client.post("/api/predict/crop", files={"file": ("seed.png", buffer.getvalue())})
    assert response.status_code == 200, response.text
    body = response.json()
    assert sum(body["probabilities"].values()) == pytest.approx(1, abs=1e-5)
    assert body["confidence"] == max(body["probabilities"].values())
    assert body["display_state"] in {"germinated", "non_germinated", "transition"}
    assert "image_path" not in body


def test_missing_detector_checkpoint_is_explained():
    if detector_available():
        pytest.skip("Faster R-CNN checkpoint is present")
    response = client.post("/api/predict/detect", files={"file": DEMO_IMAGE.read_bytes()})
    assert response.status_code == 503
    assert "checkpoint" in response.json()["detail"]


def test_one_seed_is_counted_once():
    output = {
        "boxes": torch.tensor([[10.0, 10, 50, 50], [11, 11, 51, 51], [60, 60, 90, 90]]),
        "labels": torch.tensor([1, 2, 2]),
        "scores": torch.tensor([0.68, 0.52, 0.9]),
    }
    names = {1: "non_germinated", 2: "germinated"}
    detections = format_detections(output, names, (100, 100), score_threshold=0.5)
    assert [item["class_name"] for item in detections] == ["germinated", "non_germinated"]


@pytest.mark.parametrize("endpoint", ["crop", "detect"])
def test_non_image_is_rejected(endpoint):
    response = client.post(f"/api/predict/{endpoint}", files={"file": ("a.jpg", b"not an image")})
    assert response.status_code == 400


def test_unknown_model_is_rejected():
    response = client.post(
        "/api/predict/crop",
        files={"file": DEMO_IMAGE.read_bytes()},
        data={"model_id": "faster_rcnn_scratch"},
    )
    assert response.status_code == 404


def test_each_sequence_belongs_to_one_split():
    splits = {}
    for row in read_csv("outputs/reports/faster_rcnn_scratch/image_split.csv"):
        splits.setdefault(row["sequence_id"], set()).add(row["split"])
    assert splits and all(len(names) == 1 for names in splits.values())


def test_dashboard_numbers_match_the_logs():
    script = (ROOT / "web/assets/js/data.js").read_text(encoding="utf-8")
    history = read_csv("outputs/logs/baseline_cnn/training_history.csv")
    for name, column in (("lossCurve", "val_loss"), ("f1Curve", "val_macro_f1")):
        shown = json.loads(re.search(rf"{name}: (\[.*?\])", script).group(1))
        assert shown == [round(float(row[column]), 4) for row in history]

    matrix = [[int(n) for n in row] for row in re.findall(r"\[(\d+), (\d+)\]", script)]
    metrics = read_csv("outputs/reports/baseline_cnn/test_metrics.csv")
    for index, row in enumerate(metrics):
        assert sum(matrix[index]) == int(row["support"])
        assert matrix[index][index] / sum(matrix[index]) == pytest.approx(float(row["recall"]), abs=1e-6)
