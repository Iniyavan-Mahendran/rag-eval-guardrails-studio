from __future__ import annotations

import os
import time
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.core.guardrails import evaluate_guardrails
from app.core.llm_gateway import LLMGateway
from app.core.store import StudioStore
from app.eval_engine import _synthesize_grounded_answer, run_golden_eval
from app.rag_engine import HybridRAGEngine

load_dotenv()

app = FastAPI(
    title="RAG Eval & Guardrails Studio",
    version="1.0.0",
    description="LangChain Hybrid RAG + Knowledge Graph + Prompt Registry + LLMOps Eval & Responsible AI Shield",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()] or ["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

store = StudioStore()
gateway = LLMGateway()
rag = HybridRAGEngine()


class QueryRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    mode: str = Field(default="hybrid_kg", pattern="^(dense_vector|bm25|hybrid_rrf|hybrid_kg)$")
    prompt_version: str = "v2-strict-cited"
    provider: str = "auto"
    top_k: int = Field(default=3, ge=1, le=5)


class IngestRequest(BaseModel):
    doc_id: str = Field(min_length=2, max_length=40)
    title: str = Field(min_length=3, max_length=120)
    domain: str = Field(default="Custom", max_length=40)
    content: str = Field(min_length=20, max_length=8000)
    chunk_size: int = Field(default=380, ge=160, le=1200)
    chunk_overlap: int = Field(default=60, ge=0, le=300)


class PromptCreateRequest(BaseModel):
    version_id: str = Field(min_length=2, max_length=40)
    name: str = Field(min_length=2, max_length=80)
    template: str = Field(min_length=10, max_length=3000)
    notes: str = Field(default="", max_length=400)


class EvalRequest(BaseModel):
    label: str = "Benchmark Run"
    mode: str = Field(default="hybrid_kg", pattern="^(dense_vector|bm25|hybrid_rrf|hybrid_kg)$")
    prompt_version: str = "v2-strict-cited"
    provider: str = "deterministic"


class GuardrailTestRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4000)


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "rag-eval-guardrails-studio",
        "providers": gateway.status(),
        "qdrant_connected": rag.qdrant_enabled(),
        "docs": len(rag.raw_docs),
        "chunks": len(rag.chunks),
        "kg_nodes": rag.kg.number_of_nodes(),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


@app.get("/api/documents")
def list_documents() -> dict[str, Any]:
    return {"documents": rag.raw_docs, "chunks": len(rag.chunks), "kg": rag.kg_summary()}


@app.post("/api/documents")
def ingest_document(req: IngestRequest) -> dict[str, Any]:
    guard = evaluate_guardrails(req.content, strict_block=False)
    stats = rag.add_document(
        req.doc_id, req.title, req.domain, guard.sanitized_text, req.chunk_size, req.chunk_overlap
    )
    if guard.pii_redactions:
        store.log_audit("pii_redaction", "INGEST_REDACTED", f"Redacted {len(guard.pii_redactions)} PII item(s) in {req.doc_id}")
    return {"status": "ingested", "doc_id": req.doc_id, "redactions": guard.pii_redactions, "index_stats": stats}


@app.post("/api/query")
async def query_kb(req: QueryRequest, x_byo_api_key: str | None = Header(default=None)) -> dict[str, Any]:
    trace_id = f"tr-{uuid.uuid4().hex[:10]}"
    guard = evaluate_guardrails(req.question)
    if guard.pii_redactions:
        store.log_audit("pii_redaction", "QUERY_MASKED", f"Masked {len(guard.pii_redactions)} item(s)")
    if guard.blocked:
        store.log_audit("security", "PROMPT_BLOCKED", guard.reason or "Blocked")
        store.record_span(trace_id, "guardrail_block", 4, {"violations": guard.policy_violations})
        return {"trace_id": trace_id, "blocked": True, "reason": guard.reason, "guardrails": guard.__dict__}

    hits, ret_ms = rag.retrieve(guard.sanitized_text, mode=req.mode, top_k=req.top_k)
    store.record_span(trace_id, f"retrieve_{req.mode}", ret_ms, {"top_docs": [h["doc_id"] for h in hits]})

    prompt_rec = store.get_prompt(req.prompt_version) or store.list_prompts()[0]
    ctx = "\n".join(f"[{h['doc_id']}] {h['text']}" for h in hits)
    rendered = prompt_rec["template"].replace("{context}", ctx).replace("{question}", guard.sanitized_text)
    fallback = _synthesize_grounded_answer(hits, prompt_rec["version_id"])
    gen = await gateway.generate(rendered, provider=req.provider, byo_key=x_byo_api_key, fallback_text=fallback)
    store.record_span(trace_id, "llm_generate", gen.latency_ms, {"provider": gen.provider, "model": gen.model})

    abstained = gen.text.upper().startswith("ABSTAIN")
    if abstained:
        store.log_audit("responsible_ai", "LOW_EVIDENCE_ABSTAIN", f"Query abstained safely: {guard.sanitized_text[:80]}")

    return {
        "trace_id": trace_id,
        "blocked": False,
        "abstained": abstained,
        "sanitized_question": guard.sanitized_text,
        "pii_redactions": guard.pii_redactions,
        "mode": req.mode,
        "prompt_version": prompt_rec["version_id"],
        "answer": gen.text,
        "provider": gen.provider,
        "model": gen.model,
        "retrieval_latency_ms": ret_ms,
        "generation_latency_ms": gen.latency_ms,
        "est_cost_per_1k_usd": gen.est_cost_per_1k_usd,
        "sources": hits,
    }


@app.post("/api/compare")
def compare_retrieval_modes(req: QueryRequest) -> dict[str, Any]:
    guard = evaluate_guardrails(req.question)
    if guard.blocked:
        raise HTTPException(status_code=400, detail=guard.reason or "Blocked")
    modes = ["dense_vector", "bm25", "hybrid_rrf", "hybrid_kg"]
    out = {}
    for m in modes:
        hits, ms = rag.retrieve(guard.sanitized_text, mode=m, top_k=3)
        out[m] = {"latency_ms": ms, "results": hits}
    return {"query": guard.sanitized_text, "comparisons": out}


@app.post("/api/guardrails/test")
def test_guardrails(req: GuardrailTestRequest) -> dict[str, Any]:
    g = evaluate_guardrails(req.text)
    if g.blocked:
        store.log_audit("security", "TEST_BLOCKED", g.reason or "Blocked")
    elif g.pii_redactions:
        store.log_audit("pii_redaction", "TEST_REDACTED", f"Redacted {len(g.pii_redactions)} item(s)")
    return {
        "blocked": g.blocked,
        "reason": g.reason,
        "sanitized_text": g.sanitized_text,
        "pii_redactions": g.pii_redactions,
        "policy_violations": g.policy_violations,
    }


@app.get("/api/prompts")
def list_prompts() -> dict[str, Any]:
    return {"prompts": store.list_prompts()}


@app.post("/api/prompts")
def create_prompt(req: PromptCreateRequest) -> dict[str, Any]:
    return store.create_prompt(req.version_id, req.name, req.template, req.notes)


@app.post("/api/evals/run")
async def execute_eval(req: EvalRequest) -> dict[str, Any]:
    p = store.get_prompt(req.prompt_version)
    metrics, details = await run_golden_eval(
        rag,
        gateway,
        mode=req.mode,
        prompt_version=req.prompt_version,
        prompt_template=p["template"] if p else None,
        provider=req.provider,
    )
    eval_id = f"eval-{uuid.uuid4().hex[:8]}"
    store.save_eval(eval_id, req.label, req.mode, req.prompt_version, metrics, details)
    return {"eval_id": eval_id, "label": req.label, "mode": req.mode, "prompt_version": req.prompt_version, "metrics": metrics, "details": details}


@app.get("/api/evals")
def list_evals() -> dict[str, Any]:
    return {"evals": store.list_evals()}


@app.get("/api/audit")
def get_audit() -> dict[str, Any]:
    return {"logs": store.list_audit_logs(), "traces": store.recent_traces()}


_STATIC_DIR = Path(__file__).resolve().parent.parent.parent / "frontend" / "dist"
if _STATIC_DIR.exists():
    assets = _STATIC_DIR / "assets"
    if assets.exists():
        app.mount("/assets", StaticFiles(directory=str(assets)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        candidate = _STATIC_DIR / full_path
        if full_path and candidate.exists() and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(_STATIC_DIR / "index.html"))
