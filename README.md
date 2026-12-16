# CardioCraft

Open-source multi-disease 12-lead ECG detection from smartphone photos or printed ECGs, with input quality gating, automatic PII/header redaction, calibrated probabilities, and lead-level visual explainability. Part of [CraftLab AI](https://github.com/craftlab-ai).

**Status: Phase 0–2 interactive prototype running.** Architecture, clinical scope, UI specification, and phased roadmap live in [`docs/`](docs/).

## Quickstart (Local Prototype)

```bash
pip install -e ".[dev]"
pytest -q
uvicorn api.main:app --reload
```

Open `http://127.0.0.1:8000` to upload a 12-lead ECG image, inspect automatic PII/header redaction, view the lead-level heatmap overlay, and test quality-gate rejections.

> **Medical Disclaimer:** CardioCraft is a clinical decision-support and triage research tool. It is **not** a standalone medical diagnosis system and does not replace evaluation by a qualified physician.

## Pipeline Overview

```mermaid
flowchart TD
  usuario["Usuário / Médico"] --> app["App Web (CardioCraft UI)"]
  app -->|"Upload / Câmera"| api["API FastAPI"]
  api --> qc["1. Controle de Qualidade<br/>(nitidez, resolução, grade 12-lead)"]
  qc -->|"rejeitada"| reject["Feedback acionável:<br/>refazer foto"]
  qc -->|"aprovada"| pii["2. Redação de PII e Laudo Impresso<br/>(crop/mask cabeçalho — LGPD + anti-atalho)"]
  pii --> prep["3. Normalização Geométrica e de Contraste<br/>(perspectiva, CLAHE, segmentação de derivações)"]
  prep --> modelo["4. Modelo Multi-Rótulo + Calibração<br/>(PyTorch → ONNX + Temperature Scaling)"]
  modelo --> xai["5. Explicabilidade por Derivação<br/>(Grad-CAM++ / Score-CAM + resumo clínico)"]
  modelo --> monitor["Monitoramento em Produção<br/>(drift, taxa de rejeição, latência)"]
  xai --> api
  api -->|"JSON: classes calibradas + VPP/VPN + heatmap"| app
  api -->|"imagem já anonimizada + auditoria"| db[("PostgreSQL")]
```

## MVP Targets

- **Classes (v1):** 5 PTB-XL diagnostic superclasses (`NORM`, `MI`, `STTC`, `CD`, `HYP`) + Atrial Fibrillation (`AFIB`).
- **Clinical & ML thresholds:** Macro F1 > `0.70`, `MI` (Myocardial Infarction) sensitivity ≥ `0.85`, calibration ECE < `0.05` on unseen patient-level test splits.
- **Latency:** End-to-end inference (upload → quality gate → PII redaction → classification → heatmap) in `< 10s`.

## Documentation

- [`docs/architecture.md`](docs/architecture.md): 5-stage inference pipeline, 2D vs. 2-stage modeling strategy, API contract, and audit schema.
- [`docs/clinical-scope.md`](docs/clinical-scope.md): class taxonomy, datasets (`PTB-XL` + `ECG-Image-Kit` + real smartphone photos), metrics, and regulatory/LGPD track (Anvisa RDC 757/2022).
- [`docs/roadmap.md`](docs/roadmap.md): Phases 0–7 with objective Definitions of Done (DoD), Go/No-Go checkpoints, and timeline.
- [`docs/ui-spec.md`](docs/ui-spec.md): CardioCraft web UI specification, screen flows, and mockup backlog.
- [`AGENTS.md`](AGENTS.md): non-negotiable engineering guardrails for AI coding agents.

## Repository Layout

```text
cardiocraft/
├── data/                    # raw and processed datasets (gitignored)
│   ├── raw/                 # PTB-XL, ECG-Image-Database, ECG-MRPC
│   └── processed/           # synthetic + normalized images and splits
├── notebooks/               # EDA and prototyping
├── src/
│   ├── preprocessing/       # quality gate, PII/header redaction, perspective/grid cleanup
│   ├── training/            # patient-grouped dataloaders, training, calibration
│   ├── models/              # ConvNeXt, EfficientNet, ViT, ECG-specific models
│   ├── explainability/      # Grad-CAM++ / Score-CAM + lead-level attribution
│   └── inference/           # ONNX export and prediction service
├── api/                     # FastAPI app, schemas, audit logging
├── frontend/                # Web UI
├── tests/                   # pytest suite
└── docs/                    # architecture, clinical scope, roadmap, UI spec
```

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11+ |
| Deep Learning | PyTorch + `timm` |
| Synthetic ECGs | `ECG-Image-Kit` (PhysioNet / Emory) |
| Inference | ONNX Runtime |
| Vision & Prep | OpenCV, Pillow, Albumentations |
| Explainability | `pytorch-grad-cam` / `torchcam` |
| Backend & DB | FastAPI, Uvicorn, PostgreSQL |
| Frontend | React / Next.js |
| Tracking & CI | MLflow / W&B, GitHub Actions, `pytest` |

## License

MIT — see [LICENSE](LICENSE).
