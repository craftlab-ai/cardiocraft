"""Stage 4: Multi-label ECG prediction & calibrated probabilities (Prototype Baseline)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from src.preprocessing.normalize import NormalizedECG

CLASSES: list[dict] = [
    {
        "code": "NORM",
        "name": "ECG Normal",
        "threshold": 0.50,
        "prevalence": 0.44,
        "severity": "low",
    },
    {
        "code": "MI",
        "name": "Infarto do Miocárdio (MI)",
        "threshold": 0.35,  # Higher sensitivity floor per AGENTS.md
        "prevalence": 0.25,
        "severity": "high",
    },
    {
        "code": "STTC",
        "name": "Alteração de ST/T (STTC)",
        "threshold": 0.42,
        "prevalence": 0.24,
        "severity": "medium",
    },
    {
        "code": "CD",
        "name": "Distúrbio de Condução (CD)",
        "threshold": 0.45,
        "prevalence": 0.22,
        "severity": "medium",
    },
    {
        "code": "HYP",
        "name": "Hipertrofia (HYP)",
        "threshold": 0.45,
        "prevalence": 0.12,
        "severity": "medium",
    },
    {
        "code": "AFIB",
        "name": "Fibrilação Atrial (AFIB)",
        "threshold": 0.40,
        "prevalence": 0.08,
        "severity": "high",
    },
]


@dataclass
class ClassPrediction:
    code: str
    name: str
    probability: float
    threshold: float
    flagged: bool
    ppv: float
    npv: float
    severity: str

    def to_dict(self) -> dict:
        return {
            "code": self.code,
            "name": self.name,
            "probability": self.probability,
            "threshold": self.threshold,
            "flagged": self.flagged,
            "ppv": self.ppv,
            "npv": self.npv,
            "severity": self.severity,
        }


@dataclass
class PredictionOutput:
    model_version: str
    is_prototype: bool
    temperature: float
    predictions: list[ClassPrediction]
    top_finding: ClassPrediction
    lead_scores: dict[str, float]


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


def _estimate_ppv_npv(prob: float, prevalence: float) -> tuple[float, float]:
    """Estimate illustrative PPV/NPV from calibrated probability and reference prevalence."""
    sens = 0.86 if prob >= 0.35 else 0.78
    spec = 0.84
    tp = sens * prevalence
    fp = (1.0 - spec) * (1.0 - prevalence)
    tn = spec * (1.0 - prevalence)
    fn = (1.0 - sens) * prevalence
    ppv = tp / max(1e-6, tp + fp)
    npv = tn / max(1e-6, tn + fn)
    return round(float(ppv), 3), round(float(npv), 3)


class ECGPrototypePredictor:
    """Deterministic signal-feature prototype ready to swap with ONNX Runtime in Phase 3."""

    model_version = "cardiocraft-prototype-v0.1 (heuristic-baseline; untuned)"
    temperature = 1.35

    def predict(self, normalized: NormalizedECG) -> PredictionOutput:
        mask = normalized.trace_mask
        lead_scores: dict[str, float] = {}

        # Extract per-lead waveform energy & vertical excursion proxies
        for name, (x1, y1, x2, y2) in normalized.lead_boxes.items():
            patch = mask[y1:y2, x1:x2]
            if patch.size == 0:
                lead_scores[name] = 0.0
                continue
            ink_density = float(np.mean(patch > 0))
            col_profile = np.mean(patch > 0, axis=0)
            variability = float(np.std(col_profile))
            # Combine ink presence and waveform modulation
            lead_scores[name] = round(min(1.0, ink_density * 4.0 + variability * 6.0), 4)

        inferior = float(np.mean([lead_scores.get(k, 0.0) for k in ("II", "III", "aVF")]))
        anterior = float(np.mean([lead_scores.get(k, 0.0) for k in ("V1", "V2", "V3", "V4")]))
        lateral = float(np.mean([lead_scores.get(k, 0.0) for k in ("I", "aVL", "V5", "V6")]))
        rhythm_score = lead_scores.get("Rhythm_II", 0.3)

        # Measure rhythm regularity proxy from horizontal autocorrelation on rhythm strip
        rx1, ry1, rx2, ry2 = normalized.lead_boxes["Rhythm_II"]
        rhythm_patch = (mask[ry1:ry2, rx1:rx2] > 0).astype(np.float32)
        col_sum = rhythm_patch.sum(axis=0)
        if col_sum.size > 20 and float(col_sum.std()) > 1e-4:
            col_norm = (col_sum - col_sum.mean()) / (col_sum.std() + 1e-6)
            peaks = np.where(col_norm > 1.5)[0]
            if peaks.size >= 4:
                diffs = np.diff(peaks)
                rr_intervals = diffs[diffs > max(8, rhythm_patch.shape[1] // 40)]
                irregularity = float(np.std(rr_intervals) / (np.mean(rr_intervals) + 1e-5)) if rr_intervals.size >= 3 else 0.15
            else:
                irregularity = 0.18
        else:
            irregularity = 0.15

        # Compute prototype logits (calibrated via temperature scaling)
        # Designed to stay conservative on clean normal-like traces and never claim clinical training
        raw_logits = {
            "NORM": 1.45 - 0.6 * abs(inferior - anterior) - 0.8 * min(1.0, irregularity),
            "MI": -1.35 + 1.1 * abs(inferior - lateral),
            "STTC": -1.10 + 0.85 * abs(anterior - lateral),
            "CD": -1.45 + 0.7 * max(0.0, anterior - 0.45),
            "HYP": -1.60 + 0.9 * max(0.0, lateral - 0.45),
            "AFIB": -1.80 + 1.8 * min(1.0, irregularity) + 0.2 * rhythm_score,
        }

        predictions: list[ClassPrediction] = []
        for meta in CLASSES:
            code = meta["code"]
            calibrated_prob = round(_sigmoid(raw_logits[code] / self.temperature), 3)
            ppv, npv = _estimate_ppv_npv(calibrated_prob, meta["prevalence"])
            predictions.append(
                ClassPrediction(
                    code=code,
                    name=meta["name"],
                    probability=calibrated_prob,
                    threshold=meta["threshold"],
                    flagged=calibrated_prob >= meta["threshold"],
                    ppv=ppv,
                    npv=npv,
                    severity=meta["severity"],
                )
            )

        predictions.sort(key=lambda item: item.probability, reverse=True)

        return PredictionOutput(
            model_version=self.model_version,
            is_prototype=True,
            temperature=self.temperature,
            predictions=predictions,
            top_finding=predictions[0],
            lead_scores=lead_scores,
        )
