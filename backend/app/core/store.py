from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import httpx


class StudioStore:
    """SQLite store for docs, prompt versions, eval runs, guardrail audit logs & trace spans."""

    def __init__(self, db_path: str | None = None) -> None:
        self.db_path = Path(db_path or os.getenv("DB_PATH", "./data/rag_studio.db"))
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS prompts (
                    version_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    template TEXT NOT NULL,
                    notes TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS audit_logs (
                    id TEXT PRIMARY KEY,
                    event_type TEXT NOT NULL,
                    action TEXT NOT NULL,
                    detail TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS eval_runs (
                    eval_id TEXT PRIMARY KEY,
                    label TEXT NOT NULL,
                    retrieval_mode TEXT NOT NULL,
                    prompt_version TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS traces (
                    span_id TEXT PRIMARY KEY,
                    trace_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    latency_ms INTEGER NOT NULL,
                    metadata_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                """
            )
            # Seed prompt registry versions
            if conn.execute("SELECT COUNT(*) FROM prompts").fetchone()[0] == 0:
                now = time.time()
                conn.executemany(
                    "INSERT INTO prompts (version_id, name, template, notes, created_at) VALUES (?, ?, ?, ?, ?)",
                    [
                        (
                            "v1-baseline",
                            "Baseline RAG Prompt",
                            "Answer the question using the context below.\nContext:\n{context}\n\nQuestion: {question}",
                            "Initial prompt without explicit citation enforcement or abstain directive.",
                            now,
                        ),
                        (
                            "v2-strict-cited",
                            "Strict Grounded + Cite Prompt",
                            (
                                "You are an enterprise policy assistant. Answer ONLY from the provided context. "
                                "Cite exact document IDs like [DOC-ID]. If insufficient evidence exists, respond with ABSTAIN.\n\n"
                                "Context:\n{context}\n\nQuestion: {question}"
                            ),
                            "Enforces inline citation IDs and hallucination-safe abstention.",
                            now + 1,
                        ),
                    ],
                )
            conn.commit()

    def list_prompts(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            return [dict(r) for r in conn.execute("SELECT * FROM prompts ORDER BY created_at DESC").fetchall()]

    def create_prompt(self, version_id: str, name: str, template: str, notes: str = "") -> dict[str, Any]:
        now = time.time()
        with self._lock, self._conn() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO prompts (version_id, name, template, notes, created_at) VALUES (?, ?, ?, ?, ?)",
                (version_id, name, template, notes, now),
            )
            conn.commit()
        return {"version_id": version_id, "name": name, "template": template, "notes": notes, "created_at": now}

    def get_prompt(self, version_id: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            r = conn.execute("SELECT * FROM prompts WHERE version_id = ?", (version_id,)).fetchone()
            return dict(r) if r else None

    def log_audit(self, event_type: str, action: str, detail: str) -> None:
        with self._lock, self._conn() as conn:
            conn.execute(
                "INSERT INTO audit_logs (id, event_type, action, detail, created_at) VALUES (?, ?, ?, ?, ?)",
                (uuid.uuid4().hex[:10], event_type, action, detail, time.time()),
            )
            conn.commit()

    def list_audit_logs(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._conn() as conn:
            return [dict(r) for r in conn.execute("SELECT * FROM audit_logs ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()]

    def save_eval(self, eval_id: str, label: str, mode: str, prompt_version: str, metrics: dict[str, Any], details: list[dict[str, Any]]) -> None:
        with self._lock, self._conn() as conn:
            conn.execute(
                "INSERT INTO eval_runs (eval_id, label, retrieval_mode, prompt_version, metrics_json, details_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (eval_id, label, mode, prompt_version, json.dumps(metrics), json.dumps(details), time.time()),
            )
            conn.commit()

    def list_evals(self, limit: int = 15) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM eval_runs ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
            return [
                {
                    "eval_id": r["eval_id"],
                    "label": r["label"],
                    "retrieval_mode": r["retrieval_mode"],
                    "prompt_version": r["prompt_version"],
                    "metrics": json.loads(r["metrics_json"]),
                    "details": json.loads(r["details_json"]),
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

    def record_span(self, trace_id: str, name: str, latency_ms: int, metadata: dict[str, Any]) -> None:
        span_id = uuid.uuid4().hex[:12]
        with self._lock, self._conn() as conn:
            conn.execute(
                "INSERT INTO traces (span_id, trace_id, name, latency_ms, metadata_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (span_id, trace_id, name, latency_ms, json.dumps(metadata), time.time()),
            )
            conn.commit()
        pub, sec = os.getenv("LANGFUSE_PUBLIC_KEY"), os.getenv("LANGFUSE_SECRET_KEY")
        if pub and sec:
            host = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com").rstrip("/")
            try:
                with httpx.Client(timeout=2.0) as client:
                    client.post(
                        f"{host}/api/public/ingestion",
                        auth=(pub, sec),
                        json={
                            "batch": [
                                {
                                    "id": span_id,
                                    "type": "span-create",
                                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                    "body": {"id": span_id, "traceId": trace_id, "name": name, "metadata": metadata},
                                }
                            ]
                        },
                    )
            except (httpx.HTTPError, ValueError) as exc:
                import logging

                logging.getLogger(__name__).debug("Langfuse emit skipped: %s", exc)

    def recent_traces(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM traces ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
            return [
                {
                    "span_id": r["span_id"],
                    "trace_id": r["trace_id"],
                    "name": r["name"],
                    "latency_ms": r["latency_ms"],
                    "metadata": json.loads(r["metadata_json"]),
                    "created_at": r["created_at"],
                }
                for r in rows
            ]
