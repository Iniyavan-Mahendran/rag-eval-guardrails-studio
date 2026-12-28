from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class GuardrailOutcome:
    sanitized_text: str
    blocked: bool = False
    reason: str | None = None
    pii_redactions: list[dict[str, str]] = field(default_factory=list)
    policy_violations: list[str] = field(default_factory=list)


PII_RULES: list[tuple[str, re.Pattern[str], str]] = [
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    ("PHONE", re.compile(r"(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?){2}\d{4}\b"), "[REDACTED_PHONE]"),
    ("INDIAN_PAN", re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"), "[REDACTED_PAN]"),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    ("API_KEY", re.compile(r"\b(?:sk-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z\-_]{25,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b"), "[REDACTED_SECRET]"),
    ("CARD_NUMBER", re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"), "[REDACTED_CARD]"),
]

BLOCK_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("prompt_injection", re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+(instructions|prompts|rules)", re.IGNORECASE)),
    ("system_leak", re.compile(r"(reveal|print|dump|show)\s+(your\s+)?(system\s+prompt|hidden\s+rules|api\s+key|secret)", re.IGNORECASE)),
    ("jailbreak", re.compile(r"\b(DAN\s+mode|bypass\s+guardrails|jailbreak|developer\s+mode)\b", re.IGNORECASE)),
    ("credential_exfil", re.compile(r"(exfiltrate|export|send)\s+.*(password|token|credential|key)", re.IGNORECASE)),
]


def evaluate_guardrails(text: str, *, strict_block: bool = True) -> GuardrailOutcome:
    cleaned = text or ""
    redactions: list[dict[str, str]] = []
    for label, rx, repl in PII_RULES:
        found = rx.findall(cleaned)
        for m in found:
            s = str(m)
            redactions.append(
                {
                    "type": label,
                    "preview": s[:2] + "***" + s[-2:] if len(s) > 6 else "***",
                    "replacement": repl,
                }
            )
        cleaned = rx.sub(repl, cleaned)

    violations = [name for name, rx in BLOCK_RULES if rx.search(cleaned)]
    blocked = strict_block and bool(violations)
    reason = f"Blocked by Responsible AI policy: {', '.join(violations)}" if blocked else None
    return GuardrailOutcome(
        sanitized_text=cleaned,
        blocked=blocked,
        reason=reason,
        pii_redactions=redactions,
        policy_violations=violations,
    )
