"""Stage 4: Untrained heuristic demo predictor (placeholder for Phase 3 ONNX model).

IMPORTANT: This module is NOT a trained clinical model. It does not output calibrated
probabilities, clinical thresholds, or PPV/NPV values. Those metrics require a trained
and calibrated model evaluated on patient-split PTB-XL data (Phase 3).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.preprocessing.normalize import NormalizedECG

CLASSES: list[dict[str, str]] = [
    {"code": "NORM", "name": "ECG Normal", "severity": "low"},
    {"code": "MI", "name": "Infarto do Miocárdio (MI)", "severity": "high"},
    {"code": "STTC", "name": "Alteração de ST/T (STTC)", "severity": "medium"},
    {"code": "CD", "name": "Distúrbio de Condução (CD)", "severity": "medium"},
    {"code": "HYP", "name": "Hipertrofia (HYP)", "severity": "medium"},
    {"code": "AFIB", "name": "Fibrilação Atrial (AFIB)", "severity": "high"},
]


@dataclass
class ClassPrediction:
    code: str
    name: str
    demo_score: float
    ppv: float | None
    npv: float | None
    severity: str

    def to_dict(self) -> dict:
        return {
            "code": self.code,
            "name": self.name,
            "demo_score": self.demo_score,
            "ppv": self.ppv,
            "npv": self.npv,
            "severity": self.severity,
        }


@dataclass
class PredictionOutput:
    model_version: str
    is_prototype: bool
    is_trained_model: bool
    is_calibrated: bool
    predictions: list[ClassPrediction]
    top_finding: ClassPrediction
    lead_scores: dict[str, float]


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


class ECGPrototypePredictor:
    """Deterministic untrained heuristic placeholder ready to swap with ONNX in Phase 3."""

    model_version = "demo-heuristic-v0.1 (sem modelo treinado)"

    def predict(self, normalized: NormalizedECG) -> PredictionOutput:
        mask = normalized.trace_mask
        lead_scores: dict[str, float] = {}

        # Per-lead ink density & waveform excursion proxy (visual demo only)
        for name, (x1, y1, x2, y2) in normalized.lead_boxes.items():
            patch = mask[y1:y2, x1:x2]
            if patch.size == 0:
                lead_scores[name] = 0.0
                continue
            ink_density = float(np.mean(patch > 0))
            col_profile = np.mean(patch > 0, axis=0)
            variability = float(np.std(col_profile))
            lead_scores[name] = round(min(1.0, ink_density * 4.0 + variability * 6.0), 4)

        inferior = float(np.mean([lead_scores.get(k, 0.0) for k in ("II", "III", "aVF")]))
        anterior = float(np.mean([lead_scores.get(k, 0.0) for k in ("V1", "V2", "V3", "V4")]))
        lateral = float(np.mean([lead_scores.get(k, 0.0) for k in ("I", "aVL", "V5", "V6")]))
        rhythm_score = lead_scores.get("Rhythm_II", 0.3)

        rx1, ry1, rx2, ry2 = normalized.lead_boxes["Rhythm_II"]
        rhythm_patch = (mask[ry1:ry2, rx1:rx2] > 0).astype(np.float32)
        col_sum = rhythm_patch.sum(axis=0)
        if col_sum.size > 20 and float(col_sum.std()) > 1e-4:
            col_norm = (col_sum - col_sum.mean()) / (col_sum.std() + 1e-6)
            peaks = np.where(col_norm > 1.5)[0]
            if peaks.size >= 4:
                diffs = np.diff(peaks)
                rr_intervals = diffs[diffs > max(8, rhythm_patch.shape[1] // 40)]
                irregularity = (
                    float(np.std(rr_intervals) / (np.mean(rr_intervals) + 1e-5))
                    if rr_intervals.size >= 3
                    else 0.15
                )
            else:
                irregularity = 0.18
        else:
            irregularity = 0.15

        raw_scores = {
            "NORM": 1.20 - 0.6 * abs(inferior - anterior) - 0.8 * min(1.0, irregularity),
            "MI": -1.35 + 1.1 * abs(inferior - lateral),
            "STTC": -1.10 + 0.85 * abs(anterior - lateral),
            "CD": -1.45 + 0.7 * max(0.0, anterior - 0.45),
            "HYP": -1.60 + 0.9 * max(0.0, lateral - 0.45),
            "AFIB": -1.80 + 1.8 * min(1.0, irregularity) + 0.2 * rhythm_score,
        }

        predictions: list[ClassPrediction] = [
            ClassPrediction(
                code=meta["code"],
                name=meta["name"],
                demo_score=round(_sigmoid(raw_scores[meta["code"]]), 3),
                ppv=None,
                npv=None,
                severity=meta["severity"],
            )
            for meta in CLASSES
        ]

        predictions.sort(key=lambda item: item.demo_score, reverse=True)

        return PredictionOutput(
            model_version=self.model_version,
            is_prototype=True,
            is_trained_model=False,
            is_calibrated=False,
            predictions=predictions,
            top_finding=predictions[0],
            lead_scores=lead_scores,
        )
