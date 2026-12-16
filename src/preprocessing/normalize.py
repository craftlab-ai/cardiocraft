"""Stage 3: Geometric & contrast normalization and 12-lead spatial grid extraction."""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np

LEAD_GRID_NAMES: list[list[str]] = [
    ["I", "aVR", "V1", "V4"],
    ["II", "aVL", "V2", "V5"],
    ["III", "aVF", "V3", "V6"],
]


@dataclass
class NormalizedECG:
    normalized_bgr: np.ndarray
    trace_mask: np.ndarray
    skew_angle_deg: float
    lead_boxes: dict[str, tuple[int, int, int, int]]


def _estimate_skew_angle(gray: np.ndarray) -> float:
    edges = cv2.Canny(gray, 40, 120)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=100, minLineLength=gray.shape[1] // 6, maxLineGap=15)
    if lines is None:
        return 0.0
    angles = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        dx = x2 - x1
        dy = y2 - y1
        if abs(dx) > abs(dy) * 3:
            angle = float(np.degrees(np.arctan2(dy, dx)))
            if abs(angle) <= 5.0:
                angles.append(angle)
    if not angles:
        return 0.0
    return round(float(np.median(angles)), 2)


def normalize_ecg(traces_only_bgr: np.ndarray) -> NormalizedECG:
    """Deskew, apply CLAHE contrast normalization, isolate dark traces, and map 12-lead regions."""
    h, w = traces_only_bgr.shape[:2]
    gray = cv2.cvtColor(traces_only_bgr, cv2.COLOR_BGR2GRAY)

    skew_angle = _estimate_skew_angle(gray)
    aligned = traces_only_bgr
    if abs(skew_angle) >= 0.35:
        center = (w / 2.0, h / 2.0)
        rot = cv2.getRotationMatrix2D(center, skew_angle, 1.0)
        aligned = cv2.warpAffine(
            traces_only_bgr,
            rot,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    # Enhance trace contrast using LAB + CLAHE
    lab = cv2.cvtColor(aligned, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    normalized_bgr = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    # Isolate waveform ink (suppress pink/red paper grid via red channel dominance)
    b_c, g_c, r_c = cv2.split(normalized_bgr)
    # Dark ink is dark in the red channel as well; red grid lines stay bright in red channel
    inv_r = 255 - r_c
    _, trace_mask = cv2.threshold(inv_r, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Clean salt-and-pepper noise
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    trace_mask = cv2.morphologyEx(trace_mask, cv2.MORPH_OPEN, kernel)

    # Standard 3x4 main grid occupies top ~68% of trace area; rhythm strips occupy bottom ~32%
    main_h = int(h * 0.68)
    col_w = w // 4
    row_h = main_h // 3

    lead_boxes: dict[str, tuple[int, int, int, int]] = {}
    for r_idx, row_names in enumerate(LEAD_GRID_NAMES):
        for c_idx, name in enumerate(row_names):
            x1 = c_idx * col_w
            y1 = r_idx * row_h
            x2 = w if c_idx == 3 else (c_idx + 1) * col_w
            y2 = main_h if r_idx == 2 else (r_idx + 1) * row_h
            lead_boxes[name] = (x1, y1, x2, y2)

    lead_boxes["Rhythm_II"] = (0, main_h, w, h)

    return NormalizedECG(
        normalized_bgr=normalized_bgr,
        trace_mask=trace_mask,
        skew_angle_deg=skew_angle,
        lead_boxes=lead_boxes,
    )
