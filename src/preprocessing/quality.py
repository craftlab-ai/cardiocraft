"""Stage 1: Input quality gate for 12-lead ECG images."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass
class QualityResult:
    approved: bool
    quality_score: float
    sharpness: float
    resolution: tuple[int, int]
    brightness: float
    contrast: float
    grid_detected: bool
    reasons: list[str]
    user_message: str

    def to_dict(self) -> dict:
        data = asdict(self)
        data["resolution"] = {"width": self.resolution[0], "height": self.resolution[1]}
        return data


def _detect_ecg_grid(image_bgr: np.ndarray, gray: np.ndarray) -> tuple[bool, float]:
    """Detect millimeter ECG grid via color cue (pink/red/orange grid) or periodic edges."""
    b, g, r = cv2.split(image_bgr.astype(np.float32))
    # Classic red/pink ECG paper has noticeably stronger red channel than green/blue
    pink_mask = ((r - g) > 12) & ((r - b) > 8) & (r > 120)
    pink_ratio = float(np.mean(pink_mask))

    # Periodic horizontal & vertical line energy (works for grayscale / thermal ECGs too)
    sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_x = float(np.mean(np.abs(sobel_x) > 18))
    edge_y = float(np.mean(np.abs(sobel_y) > 18))
    line_score = min(1.0, (edge_x + edge_y) * 2.2)

    grid_score = max(min(1.0, pink_ratio * 2.5), line_score)
    detected = (pink_ratio >= 0.08) or (edge_x >= 0.05 and edge_y >= 0.05)
    return detected, round(grid_score, 3)


def evaluate_quality(
    image_bgr: np.ndarray,
    *,
    min_width: int = 600,
    min_height: int = 400,
    min_sharpness_var: float = 45.0,
) -> QualityResult:
    """Validate resolution, sharpness, exposure, contrast, and ECG grid presence."""
    if image_bgr is None or image_bgr.size == 0:
        return QualityResult(
            approved=False,
            quality_score=0.0,
            sharpness=0.0,
            resolution=(0, 0),
            brightness=0.0,
            contrast=0.0,
            grid_detected=False,
            reasons=["invalid_image"],
            user_message="Não foi possível ler a imagem enviada. Envie um arquivo JPG ou PNG válido.",
        )

    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    reasons: list[str] = []

    # 1. Resolution check
    res_score = min(1.0, min(w / 1000.0, h / 700.0))
    if w < min_width or h < min_height:
        reasons.append("low_resolution")

    # 2. Sharpness (Laplacian variance)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    # Normalize smoothly into [0, 1] where >= 350 is very sharp
    sharpness = float(min(1.0, lap_var / 350.0))
    if lap_var < min_sharpness_var:
        reasons.append("low_sharpness")

    # 3. Brightness & contrast
    brightness = float(np.mean(gray) / 255.0)
    contrast = float(np.std(gray) / 128.0)
    if brightness < 0.25:
        reasons.append("too_dark")
    elif brightness > 0.97:
        reasons.append("overexposed")
    if contrast < 0.12:
        reasons.append("low_contrast")

    # 4. ECG grid presence
    grid_detected, grid_score = _detect_ecg_grid(image_bgr, gray)
    if not grid_detected:
        reasons.append("missing_ecg_grid")

    # Composite quality score
    exposure_score = 1.0 - min(1.0, abs(brightness - 0.72) * 1.8)
    quality_score = round(
        float(
            0.35 * sharpness
            + 0.25 * res_score
            + 0.25 * grid_score
            + 0.15 * max(0.0, exposure_score)
        ),
        3,
    )

    approved = len(reasons) == 0 and quality_score >= 0.45

    if approved:
        user_message = (
            f"Imagem aprovada — nitidez {sharpness:.2f}, grade de ECG detectada "
            f"({w}x{h}px)."
        )
    else:
        hints = {
            "low_resolution": "resolução muito baixa (aproxime a câmera)",
            "low_sharpness": "foto tremida ou fora de foco (apoie o celular)",
            "too_dark": "imagem muito escura (melhore a iluminação)",
            "overexposed": "excesso de brilho/reflexo no papel",
            "low_contrast": "baixo contraste nos traçados",
            "missing_ecg_grid": "grade do ECG de 12 derivações não detectada",
        }
        detail = "; ".join(hints.get(r, r) for r in reasons)
        user_message = f"Imagem rejeitada pelo controle de qualidade: {detail}. Refaça a foto."

    return QualityResult(
        approved=approved,
        quality_score=quality_score,
        sharpness=round(sharpness, 3),
        resolution=(w, h),
        brightness=round(brightness, 3),
        contrast=round(contrast, 3),
        grid_detected=grid_detected,
        reasons=reasons,
        user_message=user_message,
    )
