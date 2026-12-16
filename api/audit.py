"""PII-free audit log store (SQLite for local prototype; PostgreSQL schema compatible)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = REPO_ROOT / "data" / "processed" / "audit_log.sqlite3"


class AuditStore:
    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS analyses (
                    analysis_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    status TEXT NOT NULL,
                    model_version TEXT,
                    latency_ms REAL NOT NULL,
                    quality_score REAL NOT NULL,
                    pii_redacted INTEGER NOT NULL,
                    top_class TEXT,
                    top_probability REAL,
                    highlighted_leads TEXT,
                    predictions_json TEXT
                )
                """
            )

    def record(self, result: dict) -> None:
        now = datetime.now(timezone.utc).isoformat()
        status = result["status"]
        quality_score = float(result["quality"]["quality_score"])
        pii_redacted = 1 if result.get("privacy", {}).get("pii_redacted") else 0
        top = result.get("top_finding") or {}
        leads = result.get("explainability", {}).get("highlighted_leads") or []

        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO analyses (
                    analysis_id, created_at, status, model_version, latency_ms,
                    quality_score, pii_redacted, top_class, top_probability,
                    highlighted_leads, predictions_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result["analysis_id"],
                    now,
                    status,
                    result.get("model_version"),
                    float(result["latency_ms"]),
                    quality_score,
                    pii_redacted,
                    top.get("code"),
                    top.get("probability"),
                    json.dumps(leads),
                    json.dumps(result.get("predictions", [])),
                ),
            )

    def list_recent(self, limit: int = 20) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT analysis_id, created_at, status, model_version, latency_ms,
                       quality_score, pii_redacted, top_class, top_probability, highlighted_leads
                FROM analyses
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        items = []
        for row in rows:
            item = dict(row)
            item["pii_redacted"] = bool(item["pii_redacted"])
            item["highlighted_leads"] = json.loads(item["highlighted_leads"] or "[]")
            items.append(item)
        return items
