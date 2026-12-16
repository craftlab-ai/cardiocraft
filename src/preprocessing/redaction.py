"""Stage 2: Mandatory PII & printed automated-report redaction (LGPD + anti-shortcut)."""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class RedactionResult:
    redacted_display_bgr: np.ndarray
    traces_only_bgr: np.ndarray
    header_cut_y: int
    footer_cut_y: int
    pii_redacted: bool
    redacted_area_ratio: float


def _estimate_header_boundary(image_bgr: np.ndarray) -> int:
    """Locate where the patient header / printed report ends and ECG traces begin."""
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # Isolate dark ink (traces + text) from colored millimeter grid
    b, g, r = cv2.split(image_bgr)
    # Dark neutral ink has low intensity across all channels, especially red
    dark_ink = ((r < 125) & (g < 125) & (b < 125)).astype(np.uint8)

    # Calibration pulses and lead baselines form wide horizontal spans across the page
    row_density = dark_ink.mean(axis=1)

    # Search in [18%, 36%] of image height for the quiet gap between header and first lead row
    y_start = int(h * 0.18)
    y_end = int(h * 0.36)
    window = row_density[y_start:y_end]

    if window.size == 0:
        return int(h * 0.28)

    # Smooth row density to find the valley right before the first trace band
    kernel = np.ones(max(3, h // 120), dtype=np.float32)
    kernel /= kernel.sum()
    smooth = np.convolve(window, kernel, mode="same")

    # Prefer a conservative cut at least 26% down if header text occupies the upper third
    min_cut_rel = int(h * 0.26) - y_start
    valley_idx = int(np.argmin(smooth[max(0, min_cut_rel):])) + max(0, min_cut_rel)
    cut_y = y_start + valley_idx

    # Clamp to safe bounds so we always remove printed headers without cutting upper leads
    return int(np.clip(cut_y, int(h * 0.24), int(h * 0.33)))


def redact_pii_and_header(image_bgr: np.ndarray) -> RedactionResult:
    """Mask top header (PII + automated diagnosis) and bottom device footer.

    Returns both:
    - `redacted_display_bgr`: full-frame image with opaque redaction bars for UI display
    - `traces_only_bgr`: cropped waveform-only image passed to downstream ML stages
    """
    h, w = image_bgr.shape[:2]
    header_cut_y = _estimate_header_boundary(image_bgr)
    footer_cut_y = int(h * 0.96)

    display = image_bgr.copy()

    # Solid dark slate mask over top header and bottom device strip
    mask_color = (32, 23, 15)  # BGR for deep slate #0f1720
    display[0:header_cut_y, :] = mask_color
    display[footer_cut_y:h, :] = mask_color

    # Subtle redaction notice on the top bar so clinicians see PII was removed
    label = "PII & LAUDO IMPRESSO REDIGIDOS AUTOMATICAMENTE (LGPD / ANTI-ATALHO)"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.45, min(0.85, w / 1500.0))
    thickness = max(1, int(round(scale * 2)))
    (tw, th), _ = cv2.getTextSize(label, font, scale, thickness)
    tx = max(12, (w - tw) // 2)
    ty = max(th + 8, (header_cut_y + th) // 2)
    cv2.putText(display, label, (tx, ty), font, scale, (148, 163, 184), thickness, cv2.LINE_AA)

    traces_only = image_bgr[header_cut_y:footer_cut_y, :].copy()
    redacted_ratio = round(float((header_cut_y + (h - footer_cut_y)) / h), 3)

    return RedactionResult(
        redacted_display_bgr=display,
        traces_only_bgr=traces_only,
        header_cut_y=header_cut_y,
        footer_cut_y=footer_cut_y,
        pii_redacted=True,
        redacted_area_ratio=redacted_ratio,
    )
