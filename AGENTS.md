# AGENTS.md — CardioCraft

Instructions and non-negotiable engineering rules for AI coding agents contributing to **CardioCraft** (`craftlab-ai/cardiocraft`).

## Source of Truth
Read the documentation under `docs/` before implementing any module:
- [`docs/architecture.md`](docs/architecture.md) — 5-stage pipeline, API contracts, database audit log
- [`docs/clinical-scope.md`](docs/clinical-scope.md) — class taxonomy (`NORM`, `MI`, `STTC`, `CD`, `HYP`, `AFIB`), datasets, metrics, Anvisa/LGPD
- [`docs/roadmap.md`](docs/roadmap.md) — Phases 0–7, DoD, Go/No-Go checkpoints
- [`docs/ui-spec.md`](docs/ui-spec.md) — UI layout and clinical disclaimers

## Non-Negotiable Engineering Rules
1. **Never commit medical data or datasets:** `data/raw/` and `data/processed/` must remain gitignored. Never commit patient-identifiable ECG images, raw recordings, or real test photos.
2. **Mandatory PII & printed-report redaction:** Every ECG image must pass header/text redaction (`src/preprocessing/redaction.py`) *before* training, inference, or persistence. Printed headers contain patient PII (LGPD violation) and automated device diagnoses (shortcut learning / data leakage).
3. **Patient-level splits only:** Train/validation/test splits MUST be grouped by `patient_id` (never by record or image) to prevent data leakage.
4. **Quality gate before inference:** Every image entering the inference pipeline must pass `src/preprocessing/quality.py` (sharpness, resolution, framing, 12-lead grid presence). Reject poor-quality images with actionable user feedback instead of silently predicting.
5. **Calibrated probabilities & clinical sensitivity floors:** Do not hardcode `0.5` decision thresholds. Calibrate outputs (temperature scaling / isotonic regression), optimize per-class thresholds, and always report `Macro F1`, `AUROC`, `MI sensitivity` (target ≥ `0.85`), `ECE` (target < `0.05`), and `Brier Score`.
6. **Naive baseline first:** Establish and log a naive/random baseline before training neural architectures, and validate early against real smartphone ECG photos to measure the synthetic-to-real gap.
7. **Clinical disclaimer required:** Any UI screen or exported report must prominently state that CardioCraft is a decision-support tool and does not replace medical diagnosis.
