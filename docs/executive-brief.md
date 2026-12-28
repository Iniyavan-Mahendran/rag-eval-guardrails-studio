# Executive Brief — RAG Eval & Guardrails Studio

- **Problem:** Enterprise RAG pilots often ship without regression metrics, PII controls, or cost visibility—leading to silent hallucinations and security blockers during client sign-off.
- **Solution:** A repeatable LLMOps workbench comparing 4 retrieval modes (`dense_vector`, `bm25`, `hybrid_rrf`, `hybrid_kg`), versioning prompts in SQLite, red-teaming guardrails, and gating releases with automated golden-set CI evaluations.
- **Cost:** **\$0/month** portfolio stack (Hugging Face Spaces + optional Qdrant Cloud Free Forever + Langfuse Hobby).
