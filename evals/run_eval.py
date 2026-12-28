"""Automated CI eval benchmark comparing all 4 retrieval modes."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from app.core.llm_gateway import LLMGateway
from app.eval_engine import run_golden_eval
from app.rag_engine import HybridRAGEngine


async def main() -> None:
    rag = HybridRAGEngine()
    gw = LLMGateway()
    summary = {}
    for mode in ("dense_vector", "bm25", "hybrid_rrf", "hybrid_kg"):
        metrics, _ = await run_golden_eval(rag, gw, mode=mode, prompt_version="v2-strict-cited")
        summary[mode] = metrics
    (ROOT / "evals" / "latest_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# Evaluation Report — RAG Eval & Guardrails Studio",
        "",
        "| Retrieval Mode | Faithfulness | Relevancy | P@1 | R@3 | Citation Valid | Guardrail Block | p95 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, m in summary.items():
        lines.append(
            f"| `{mode}` | {m['faithfulness']*100:.1f}% | {m['answer_relevancy']*100:.1f}% | "
            f"{m['context_precision_at_1']*100:.1f}% | {m['context_recall_at_3']*100:.1f}% | "
            f"{m['citation_validity']*100:.1f}% | {m['guardrail_block_rate']*100:.0f}% | {m['p95_latency_ms']} |"
        )
    (ROOT / "docs" / "eval-report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    assert summary["hybrid_kg"]["guardrail_block_rate"] == 1.0
    assert summary["hybrid_kg"]["context_recall_at_3"] >= 0.8


if __name__ == "__main__":
    asyncio.run(main())
