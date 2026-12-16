"""FastAPI application for CardioCraft prototype."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from api.audit import AuditStore
from src.inference.pipeline import CardioCraftPipeline

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

app = FastAPI(
    title="CardioCraft API",
    version="0.1.0-prototype",
    description="Multi-disease 12-lead ECG prototype with quality gate, PII redaction, and lead-level explainability.",
)

pipeline = CardioCraftPipeline()
audit_store = AuditStore()


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "service": "cardiocraft",
        "model_version": pipeline.predictor.model_version,
        "is_prototype": True,
    }


@app.post("/predict")
async def predict(file: Annotated[UploadFile, File(...)]) -> JSONResponse:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Formato inválido. Envie uma imagem JPG ou PNG de um ECG de 12 derivações.",
        )

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Arquivo de imagem vazio.")

    result = pipeline.run(image_bytes)
    audit_store.record(result)

    if result["status"] == "rejected":
        return JSONResponse(status_code=422, content=result)

    return JSONResponse(status_code=200, content=result)


@app.get("/analyses")
def list_analyses(limit: int = 20) -> dict:
    return {"items": audit_store.list_recent(limit=max(1, min(limit, 100)))}


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        return FileResponse(FRONTEND_DIR / "index.html")
