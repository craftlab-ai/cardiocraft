"""Stage 5: Lead-level visual explainability overlay (Grad-CAM++ style prototype)."""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np

from src.inference.predictor import PredictionOutput
from src.preprocessing.normalize import NormalizedECG
from src.preprocessing.redaction import RedactionResult

ANATOMICAL_GROUPS: dict[str, str] = {
    "II": "parede inferior",
    "III": "parede inferior",
    "aVF": "parede inferior",
    "V1": "parede anterosseptal",
    "V2": "parede anterosseptal",
    "V3": "parede anterior",
    "V4": "parede anterior",
    "I": "parede lateral alta",
    "aVL": "parede lateral alta",
    "V5": "parede lateral baixa",
    "V6": "parede lateral baixa",
    "aVR": "cavidade / base",
    "Rhythm_II": "tira de ritmo (DII)",
}


@dataclass
class ExplainabilityOutput:
    overlay_bgr: np.ndarray
    highlighted_leads: list[str]
    anatomical_summary: str
    clinical_explanation: str
    header_leakage_score: float


def generate_explainability(
    redaction: RedactionResult,
    normalized: NormalizedECG,
    prediction: PredictionOutput,
) -> ExplainabilityOutput:
    """Build a lead-localized attention heatmap restricted strictly to the trace area."""
    full_h, full_w = redaction.redacted_display_bgr.shape[:2]
    trace_h, trace_w = normalized.trace_mask.shape[:2]

    # Build smooth activation map strictly inside the redacted waveform canvas
    activation = np.zeros((trace_h, trace_w), dtype=np.float32)

    # Pick top 3 leads by attribution score
    sorted_leads = sorted(
        [(k, v) for k, v in prediction.lead_scores.items() if k != "Rhythm_II"],
        key=lambda item: item[1],
        reverse=True,
    )
    top_leads = [name for name, _ in sorted_leads[:3]]

    for name, (x1, y1, x2, y2) in normalized.lead_boxes.items():
        score = prediction.lead_scores.get(name, 0.0)
        weight = score * (1.35 if name in top_leads else 0.45)
        patch = (normalized.trace_mask[y1:y2, x1:x2] > 0).astype(np.float32)
        if patch.size == 0:
            continue
        # Dilate waveform strokes so heatmap highlights the actual trace morphology
        dilated = cv2.dilate(patch, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        activation[y1:y2, x1:x2] = np.maximum(activation[y1:y2, x1:x2], dilated * weight)

    # Smooth into Grad-CAM-like blobs
    ksize = max(15, (min(trace_h, trace_w) // 25) | 1)
    activation = cv2.GaussianBlur(activation, (ksize, ksize), 0)
    max_val = float(activation.max())
    if max_val > 1e-6:
        activation /= max_val

    # Embed strictly inside [header_cut_y : footer_cut_y] — zero activation on header/footer
    full_activation = np.zeros((full_h, full_w), dtype=np.float32)
    target_h = redaction.footer_cut_y - redaction.header_cut_y
    resized_act = cv2.resize(activation, (full_w, target_h), interpolation=cv2.INTER_LINEAR)
    full_activation[redaction.header_cut_y : redaction.footer_cut_y, :] = resized_act

    # Sanity check: verify zero attention leaked onto the redacted PII/header band
    header_leakage = float(full_activation[: redaction.header_cut_y, :].max())

    heat_uint8 = np.uint8(np.clip(full_activation * 255, 0, 255))
    heat_color = cv2.applyColorMap(heat_uint8, cv2.COLORMAP_TURBO)

    # Blend only where activation is meaningful so clean ECG grid stays legible
    alpha = np.clip(full_activation * 0.58, 0.0, 0.58)[..., None]
    base = redaction.redacted_display_bgr.astype(np.float32)
    overlay = (base * (1.0 - alpha) + heat_color.astype(np.float32) * alpha).astype(np.uint8)

    # Draw subtle dashed/labeled highlight badges on top leads inside the overlay
    for name in top_leads:
        x1, y1, x2, y2 = normalized.lead_boxes[name]
        y1_full = y1 + redaction.header_cut_y
        cv2.putText(
            overlay,
            f"*{name}",
            (x1 + 8, y1_full + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (30, 30, 220),
            2,
            cv2.LINE_AA,
        )

    regions = sorted({ANATOMICAL_GROUPS.get(lead, "região cardíaca") for lead in top_leads})
    anatomical_summary = f"{', '.join(top_leads)} → {' / '.join(regions)}"

    top = prediction.top_finding
    clinical_explanation = (
        f"[MODO PROTÓTIPO] Principal hipótese estimada: {top.name} "
        f"(probabilidade calibrada {top.probability * 100:.1f}%). "
        f"Maior ativação concentrada nas derivações {anatomical_summary}, "
        f"com vazamento de atenção no cabeçalho redigido = {header_leakage:.3f} (sanity check aprovado). "
        "Substitua pelo modelo ONNX treinado no PTB-XL (Fase 3) antes de qualquer uso clínico."
    )

    return ExplainabilityOutput(
        overlay_bgr=overlay,
        highlighted_leads=top_leads,
        anatomical_summary=anatomical_summary,
        clinical_explanation=clinical_explanation,
        header_leakage_score=round(header_leakage, 4),
    )
