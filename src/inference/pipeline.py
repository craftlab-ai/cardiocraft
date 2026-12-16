"""End-to-end 5-stage inference pipeline orchestrator."""

from __future__ import annotations

import base64
import time
import uuid

import cv2
import numpy as np

from src.explainability.heatmap import generate_explainability
from src.inference.predictor import ECGPrototypePredictor
from src.preprocessing.normalize import normalize_ecg
from src.preprocessing.quality import evaluate_quality
from src.preprocessing.redaction import redact_pii_and_header


def _encode_jpg_b64(image_bgr: np.ndarray, quality: int = 88) -> str:
    ok, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode image to JPEG.")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


class CardioCraftPipeline:
    """Runs Quality Gate -> PII Redaction -> Normalization -> Prediction -> Explainability."""

    def __init__(self) -> None:
        self.predictor = ECGPrototypePredictor()

    def run(self, image_bytes: bytes) -> dict:
        t0 = time.perf_counter()
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        image_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)

        # Stage 1: Quality Gate
        quality = evaluate_quality(image_bgr)
        if not quality.approved:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return {
                "status": "rejected",
                "analysis_id": str(uuid.uuid4()),
                "latency_ms": latency_ms,
                "quality": quality.to_dict(),
                "user_message": quality.user_message,
            }

        # Stage 2: Mandatory PII & printed-report redaction
        redaction = redact_pii_and_header(image_bgr)

        # Stage 3: Geometric & contrast normalization
        normalized = normalize_ecg(redaction.traces_only_bgr)

        # Stage 4: Multi-label calibrated prediction
        prediction = self.predictor.predict(normalized)

        # Stage 5: Lead-level explainability overlay
        xai = generate_explainability(redaction, normalized, prediction)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        return {
            "status": "approved",
            "analysis_id": str(uuid.uuid4()),
            "model_version": prediction.model_version,
            "is_prototype": prediction.is_prototype,
            "is_trained_model": prediction.is_trained_model,
            "is_calibrated": prediction.is_calibrated,
            "latency_ms": latency_ms,
            "quality": quality.to_dict(),
            "privacy": {
                "pii_redacted": redaction.pii_redacted,
                "redaction_method": "fixed_header_footer_crop_demo",
                "header_cut_y": redaction.header_cut_y,
                "footer_cut_y": redaction.footer_cut_y,
                "redacted_area_ratio": redaction.redacted_area_ratio,
                "header_leakage_score": xai.header_leakage_score,
            },
            "preprocessing": {
                "skew_angle_deg": normalized.skew_angle_deg,
                "leads_mapped": len(normalized.lead_boxes),
            },
            "top_finding": prediction.top_finding.to_dict(),
            "predictions": [p.to_dict() for p in prediction.predictions],
            "explainability": {
                "method": "trace_density_demo",
                "highlighted_leads": xai.highlighted_leads,
                "anatomical_summary": xai.anatomical_summary,
                "clinical_explanation": xai.clinical_explanation,
            },
            "images": {
                "redacted_ecg": _encode_jpg_b64(redaction.redacted_display_bgr),
                "heatmap_overlay": _encode_jpg_b64(xai.overlay_bgr),
            },
            "disclaimer": (
                "Demonstração de arquitetura sem modelo treinado. "
                "Números exibidos são ilustrativos e não têm valor diagnóstico."
            ),
        }
