from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from typing import ClassVar

import httpx


@dataclass
class GenOutput:
    text: str
    provider: str
    model: str
    latency_ms: int
    est_cost_per_1k_usd: float


class LLMGateway:
    """Zero-cost LLM router: Gemini free | Groq free | OpenRouter :free | deterministic."""

    # Reference pricing per 1K queries (avg 900 in / 250 out tokens) for executive cost trade-off charts
    MODEL_REF_COST_PER_1K: ClassVar[dict[str, float]] = {
        "deterministic": 0.0,
        "gemini": 0.14,  # Reference Gemini Flash paid-tier rate for production projection ($0 on free tier)
        "groq": 0.25,
        "openrouter": 0.0,
        "aws_bedrock_sonnet": 6.45,
        "azure_gpt4o": 5.20,
    }

    def status(self) -> dict[str, bool]:
        return {
            "gemini": bool(os.getenv("GEMINI_API_KEY")),
            "groq": bool(os.getenv("GROQ_API_KEY")),
            "openrouter": bool(os.getenv("OPENROUTER_API_KEY")),
            "deterministic": True,
        }

    def _pick(self, requested: str | None, byo_key: str | None) -> str:
        req = (requested or os.getenv("LLM_PROVIDER", "auto")).lower().strip()
        if req in ("deterministic", "demo"):
            return "deterministic"
        if byo_key and req in ("gemini", "groq", "openrouter"):
            return req
        if req in ("gemini", "groq", "openrouter") and os.getenv(f"{req.upper()}_API_KEY"):
            return req
        for p in ("gemini", "groq", "openrouter"):
            if os.getenv(f"{p.upper()}_API_KEY"):
                return p
        return "deterministic"

    async def generate(
        self,
        prompt: str,
        *,
        provider: str = "auto",
        byo_key: str | None = None,
        fallback_text: str,
        max_tokens: int = 380,
    ) -> GenOutput:
        t0 = time.perf_counter()
        picked = self._pick(provider, byo_key)
        if picked == "deterministic":
            return GenOutput(
                text=fallback_text,
                provider="deterministic",
                model="rag-grounded-synth-v1",
                latency_ms=int((time.perf_counter() - t0) * 1000) + 15,
                est_cost_per_1k_usd=0.0,
            )
        candidates = [picked]
        if (provider or os.getenv("LLM_PROVIDER", "auto")).lower().strip() == "auto" and not byo_key:
            for alt in ("gemini", "groq", "openrouter"):
                if alt not in candidates and os.getenv(f"{alt.upper()}_API_KEY"):
                    candidates.append(alt)

        for cand in candidates:
            try:
                if cand == "gemini":
                    key = byo_key or os.environ["GEMINI_API_KEY"]
                    model = os.getenv("GEMINI_MODEL", "gemini-flash-latest")
                    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
                    async with httpx.AsyncClient(timeout=25.0) as client:
                        r = await client.post(
                            url,
                            params={"key": key},
                            json={
                                "contents": [{"parts": [{"text": prompt}]}],
                                "generationConfig": {"maxOutputTokens": max_tokens, "temperature": 0.1},
                            },
                        )
                        r.raise_for_status()
                        text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
                else:
                    if cand == "groq":
                        key = byo_key or os.environ["GROQ_API_KEY"]
                        model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
                        url = "https://api.groq.com/openai/v1/chat/completions"
                    else:
                        key = byo_key or os.environ["OPENROUTER_API_KEY"]
                        model = os.getenv("OPENROUTER_MODEL", "openrouter/free")
                        url = "https://openrouter.ai/api/v1/chat/completions"
                    async with httpx.AsyncClient(timeout=25.0) as client:
                        r = await client.post(
                            url,
                            headers={"Authorization": f"Bearer {key}"},
                            json={
                                "model": model,
                                "messages": [{"role": "user", "content": prompt}],
                                "max_tokens": max_tokens,
                                "temperature": 0.1,
                            },
                        )
                        r.raise_for_status()
                        text = r.json()["choices"][0]["message"].get("content")
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("Empty LLM response")
                return GenOutput(
                    text=text.strip(),
                    provider=cand,
                    model=model,
                    latency_ms=int((time.perf_counter() - t0) * 1000),
                    est_cost_per_1k_usd=self.MODEL_REF_COST_PER_1K.get(cand, 0.0),
                )
            except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
                logging.getLogger(__name__).debug("LLM fallback from %s: %s", cand, exc)
                continue

        return GenOutput(
            text=fallback_text,
            provider="deterministic_fallback",
            model="rag-grounded-synth-v1",
            latency_ms=int((time.perf_counter() - t0) * 1000),
            est_cost_per_1k_usd=0.0,
        )
