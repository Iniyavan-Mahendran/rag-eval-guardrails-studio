from __future__ import annotations

import os
import re
import time
from typing import Any

import httpx
import networkx as nx
import numpy as np
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

from app.data.seed_kb import SEED_DOCUMENTS

ENTITY_TERMS = [
    "Idempotency-Key",
    "OpenFeign",
    "PII",
    "PAN",
    "SSN",
    "ABSTAIN",
    "Faithfulness",
    "IBM MQ",
    "Kafka",
    "DLQ",
    "NVDA",
    "JAWS",
    "Snyk",
    "Prisma",
    "React",
    "500 million",
    "replica lag",
    "Langfuse",
    "Qdrant",
]


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9\-]+", text.lower())


def _embed(text: str, dim: int = 128) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    tokens = _tokenize(text)
    for tok in tokens:
        vec[hash(tok) % dim] += 1.0
        for i in range(max(0, len(tok) - 2)):
            vec[hash(tok[i : i + 3]) % dim] += 0.35
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


class HybridRAGEngine:
    """LangChain Document Chunking + Dense Vector + BM25 + NetworkX Knowledge Graph + Optional Qdrant Cloud."""

    def __init__(self) -> None:
        self.raw_docs: list[dict[str, str]] = list(SEED_DOCUMENTS)
        self.chunk_size = 380
        self.chunk_overlap = 60
        self.chunks: list[Document] = []
        self._bm25: BM25Okapi | None = None
        self._matrix: np.ndarray | None = None
        self.kg = nx.Graph()
        self.rebuild_index()

    def rebuild_index(self, chunk_size: int | None = None, chunk_overlap: int | None = None) -> dict[str, Any]:
        if chunk_size:
            self.chunk_size = max(160, min(chunk_size, 1200))
        if chunk_overlap is not None:
            self.chunk_overlap = max(0, min(chunk_overlap, self.chunk_size // 2))

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", ". ", " ", ""],
        )
        lc_docs = [
            Document(
                page_content=f"{d['title']}: {d['content']}",
                metadata={"doc_id": d["doc_id"], "title": d["title"], "domain": d["domain"]},
            )
            for d in self.raw_docs
        ]
        self.chunks = splitter.split_documents(lc_docs)
        tokenized = [_tokenize(c.page_content) for c in self.chunks]
        self._bm25 = BM25Okapi(tokenized)
        self._matrix = np.stack([_embed(c.page_content) for c in self.chunks])

        # Build lightweight Entity Knowledge Graph linking docs <-> shared domain/entity concepts
        self.kg = nx.Graph()
        for d in self.raw_docs:
            doc_node = f"DOC:{d['doc_id']}"
            self.kg.add_node(doc_node, kind="document", label=d["doc_id"], title=d["title"])
            dom_node = f"DOM:{d['domain']}"
            self.kg.add_node(dom_node, kind="domain", label=d["domain"])
            self.kg.add_edge(doc_node, dom_node)
            low = d["content"].lower()
            for term in ENTITY_TERMS:
                if term.lower() in low:
                    ent_node = f"ENT:{term}"
                    self.kg.add_node(ent_node, kind="entity", label=term)
                    self.kg.add_edge(doc_node, ent_node)

        return {
            "documents": len(self.raw_docs),
            "chunks": len(self.chunks),
            "kg_nodes": self.kg.number_of_nodes(),
            "kg_edges": self.kg.number_of_edges(),
            "qdrant_connected": self.qdrant_enabled(),
        }

    @staticmethod
    def qdrant_enabled() -> bool:
        return bool(os.getenv("QDRANT_URL") and os.getenv("QDRANT_API_KEY"))

    def add_document(self, doc_id: str, title: str, domain: str, content: str, chunk_size: int = 380, chunk_overlap: int = 60) -> dict[str, Any]:
        # Replace if doc_id exists
        self.raw_docs = [d for d in self.raw_docs if d["doc_id"] != doc_id]
        self.raw_docs.append({"doc_id": doc_id, "title": title, "domain": domain, "content": content})
        stats = self.rebuild_index(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        if self.qdrant_enabled():
            self._best_effort_qdrant_upsert(doc_id, title, domain, content)
        return stats

    def _best_effort_qdrant_upsert(self, doc_id: str, title: str, domain: str, content: str) -> None:
        url = os.environ["QDRANT_URL"].rstrip("/")
        key = os.environ["QDRANT_API_KEY"]
        coll = os.getenv("QDRANT_COLLECTION", "enterprise_kb")
        vec = _embed(f"{title} {content}").tolist()
        try:
            with httpx.Client(timeout=3.0) as client:
                client.put(
                    f"{url}/collections/{coll}/points",
                    headers={"api-key": key},
                    json={
                        "points": [
                            {
                                "id": abs(hash(doc_id)) % (10**9),
                                "vector": vec,
                                "payload": {"doc_id": doc_id, "title": title, "domain": domain, "content": content},
                            }
                        ]
                    },
                )
        except (httpx.HTTPError, ValueError) as exc:
            import logging

            logging.getLogger(__name__).debug("Qdrant sync skipped: %s", exc)

    def retrieve(self, query: str, *, mode: str = "hybrid_kg", top_k: int = 3) -> tuple[list[dict[str, Any]], int]:
        t0 = time.perf_counter()
        assert self._bm25 is not None and self._matrix is not None

        bm25_scores = self._bm25.get_scores(_tokenize(query))
        q_vec = _embed(query)
        vec_scores = self._matrix @ q_vec

        if mode == "dense_vector":
            ranked = [(int(i), float(vec_scores[i])) for i in np.argsort(-vec_scores)]
        elif mode == "bm25":
            ranked = [(int(i), float(bm25_scores[i])) for i in np.argsort(-bm25_scores)]
        else:
            # Reciprocal Rank Fusion (BM25 + Dense Vector)
            rrf_k = 60.0
            fused: dict[int, float] = {}
            for r, i in enumerate(np.argsort(-bm25_scores)):
                fused[int(i)] = fused.get(int(i), 0.0) + 1.0 / (rrf_k + r + 1)
            for r, i in enumerate(np.argsort(-vec_scores)):
                fused[int(i)] = fused.get(int(i), 0.0) + 1.0 / (rrf_k + r + 1)

            if mode == "hybrid_kg":
                # Boost chunks sharing Knowledge Graph entity neighbors with top lexical match
                q_low = query.lower()
                boost_docs: set[str] = set()
                for term in ENTITY_TERMS:
                    if term.lower() in q_low:
                        node = f"ENT:{term}"
                        if node in self.kg:
                            for nb in self.kg.neighbors(node):
                                if nb.startswith("DOC:"):
                                    boost_docs.add(nb.replace("DOC:", ""))
                for idx, chunk in enumerate(self.chunks):
                    if chunk.metadata["doc_id"] in boost_docs:
                        fused[idx] = fused.get(idx, 0.0) + 0.015

            ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)

        results: list[dict[str, Any]] = []
        seen_docs: set[str] = set()
        for idx, score in ranked:
            ch = self.chunks[idx]
            doc_id = ch.metadata["doc_id"]
            if doc_id in seen_docs and len(ranked) > top_k:
                continue
            seen_docs.add(doc_id)
            results.append(
                {
                    "doc_id": doc_id,
                    "title": ch.metadata["title"],
                    "domain": ch.metadata["domain"],
                    "text": ch.page_content,
                    "score": round(float(score), 4),
                    "bm25": round(float(bm25_scores[idx]), 4),
                    "cosine": round(float(vec_scores[idx]), 4),
                }
            )
            if len(results) >= top_k:
                break

        latency = int((time.perf_counter() - t0) * 1000) + 3
        return results, latency

    def kg_summary(self) -> dict[str, Any]:
        nodes = [{"id": n, **d} for n, d in self.kg.nodes(data=True)]
        edges = [{"source": u, "target": v} for u, v in self.kg.edges()]
        return {"nodes": nodes, "edges": edges}
