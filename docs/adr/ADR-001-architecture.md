# ADR-001: Hybrid RAG (RRF + Entity Knowledge Graph) & Zero-Cost LLMOps

- **Status:** Accepted
- **Decision:** Combine LangChain `RecursiveCharacterTextSplitter`, BM25 lexical search, cosine vector similarity (with optional Qdrant Cloud Free Forever sync), and a NetworkX Entity Knowledge Graph under Reciprocal Rank Fusion (RRF).
- **Guardrails:** Redact PII before external free-tier LLM calls and enforce citation-grounded `ABSTAIN` responses when retrieval scores drop below threshold.
- **Observability:** Persist local trace spans in SQLite and forward automatically to Langfuse Cloud Hobby when credentials are set.
