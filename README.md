---
title: RAG Eval & Guardrails Studio
emoji: 🛡️
colorFrom: green
colorTo: teal
sdk: docker
app_port: 7860
pinned: false
---

# RAG Eval & Guardrails Studio — LLMOps & Responsible AI Workbench

Built with **LangChain**, **Hybrid RAG (Dense Vector + BM25 RRF + NetworkX Entity Knowledge Graph)**, **optional Qdrant Cloud Free Forever**, **Prompt & Model Version Registry**, **Automated Golden-Dataset Evals**, **PII/Prompt-Injection Guardrails**, **FastAPI**, and **React/TypeScript + Recharts**.

## Capabilities
- **4-Way Retrieval Lab:** compare `dense_vector`, `bm25`, `hybrid_rrf`, and `hybrid_kg` side-by-side.
- **Prompt Version Registry:** version & compare prompts (`v1-baseline`, `v2-strict-cited`, custom `v3+`).
- **Automated CI Eval Suite:** computes Faithfulness, Answer Relevancy, Context Precision@1, Context Recall@3, Citation Validity, Guardrail Block Rate, p95 Latency, and Est. \$/1K Queries.
- **Responsible AI Shield:** pre-LLM PII masking + prompt-injection blocking + low-evidence `ABSTAIN` mode + SQLite audit log + optional Langfuse Cloud sync.

## Quickstart
```bash
cd backend && pip install -r requirements.txt && uvicorn app.main:app --reload --port 7860
cd frontend && npm install && npm run dev
```
