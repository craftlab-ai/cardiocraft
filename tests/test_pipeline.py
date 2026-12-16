"""Unit and API integration tests for the CardioCraft 5-stage prototype."""

from __future__ import annotations

import cv2
import numpy as np
from fastapi.testclient import TestClient

from api.main import app
from src.preprocessing.quality import evaluate_quality
from src.preprocessing.redaction import redact_pii_and_header


def _make_synthetic_ecg_image(width: int = 1024, height: int = 768) -> np.ndarray:
    """Create a synthetic pink-grid 12-lead ECG image for deterministic tests."""
    img = np.full((height, width, 3), (242, 240, 255), dtype=np.uint8)  # light pinkish paper

    # Millimeter pink grid lines
    for x in range(0, width, 16):
        cv2.line(img, (x, 0), (x, height), (180, 175, 245), 1)
    for y in range(0, height, 16):
        cv2.line(img, (0, y), (width, y), (180, 175, 245), 1)

    # Simulated patient header text in upper 22%
    cv2.putText(img, "PATIENT: TEST NAME  HR: 78bpm  NORMAL ECG", (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (25, 25, 25), 2)

    # Simulated dark waveform traces across 4 rows below y=260
    xs = np.arange(40, width - 40, 4)
    for row_y in (300, 410, 520, 640):
        pts = []
        for x in xs:
            spike = -28 if (x % 96) == 0 else (10 if (x % 96) == 8 else 0)
            pts.append([int(x), int(row_y + spike)])
        cv2.polylines(img, [np.array(pts, dtype=np.int32)], False, (20, 20, 20), 2)

    return img


def test_quality_gate_approves_clean_ecg() -> None:
    img = _make_synthetic_ecg_image()
    res = evaluate_quality(img)
    assert res.approved is True
    assert res.grid_detected is True
    assert res.quality_score >= 0.45


def test_quality_gate_rejects_blurry_small_image() -> None:
    tiny_blank = np.full((200, 200, 3), 128, dtype=np.uint8)
    res = evaluate_quality(tiny_blank)
    assert res.approved is False
    assert "low_resolution" in res.reasons
    assert "missing_ecg_grid" in res.reasons


def test_redaction_removes_header_and_flags_pii() -> None:
    img = _make_synthetic_ecg_image()
    red = redact_pii_and_header(img)
    assert red.pii_redacted is True
    assert red.header_cut_y >= int(img.shape[0] * 0.24)
    assert red.traces_only_bgr.shape[0] < img.shape[0]


def test_api_predict_approved_and_rejected() -> None:
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    # Valid ECG image -> 200
    good_img = _make_synthetic_ecg_image()
    ok, buf = cv2.imencode(".jpg", good_img)
    assert ok
    resp = client.post("/predict", files={"file": ("ecg.jpg", buf.tobytes(), "image/jpeg")})
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["status"] == "approved"
    assert payload["is_trained_model"] is False
    assert payload["is_calibrated"] is False
    assert payload["privacy"]["pii_redacted"] is True
    assert payload["privacy"]["header_leakage_score"] == 0.0
    assert len(payload["predictions"]) == 6
    for pred in payload["predictions"]:
        assert 0.0 <= pred["demo_score"] <= 1.0
        assert pred["ppv"] is None
        assert pred["npv"] is None

    # Blurry/blank small image -> 422
    bad_img = np.full((180, 180, 3), 120, dtype=np.uint8)
    ok2, buf2 = cv2.imencode(".jpg", bad_img)
    assert ok2
    resp_bad = client.post("/predict", files={"file": ("bad.jpg", buf2.tobytes(), "image/jpeg")})
    assert resp_bad.status_code == 422
    assert resp_bad.json()["status"] == "rejected"
