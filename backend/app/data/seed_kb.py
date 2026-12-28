"""Synthetic enterprise RAG knowledge base & golden evaluation dataset."""

from __future__ import annotations

SEED_DOCUMENTS = [
    {
        "doc_id": "POL-PAY-01",
        "title": "Payment Retry & Idempotency Standard",
        "domain": "Payments",
        "content": (
            "All mutating payment and voucher charge APIs must require an Idempotency-Key header stored "
            "for 24 hours in a unique-indexed cache or database table. Retries with the same key must return "
            "the original transaction response without double-charging the customer. Timeout threshold for "
            "downstream OpenFeign calls is 3 seconds with exponential backoff capped at 3 attempts."
        ),
    },
    {
        "doc_id": "POL-RAI-02",
        "title": "Responsible AI & PII Redaction Governance",
        "domain": "Governance",
        "content": (
            "Before forwarding user prompts or documents to any external LLM endpoint—especially free-tier "
            "developer APIs—the gateway must redact email addresses, phone numbers, Indian PAN numbers, SSNs, "
            "credit card numbers, and API secrets. Prompt-injection attempts must be blocked and logged to "
            "the immutable Responsible AI audit ledger. Responses lacking supporting document citations must ABSTAIN."
        ),
    },
    {
        "doc_id": "POL-OPS-03",
        "title": "LLMOps Evaluation & Release Gate Policy",
        "domain": "LLMOps",
        "content": (
            "Every prompt change or model migration must pass the CI golden-dataset evaluation gate before "
            "production rollout. Minimum release thresholds: faithfulness >= 0.85, context precision >= 0.75, "
            "guardrail injection block rate = 100%, and p95 retrieval latency < 250ms. Teams should track "
            "estimated cost per 1,000 queries alongside quality scores to balance frontier vs open-source models."
        ),
    },
    {
        "doc_id": "POL-BNK-04",
        "title": "Messaging Resilience & Secret Hygiene",
        "domain": "Banking",
        "content": (
            "Production IBM MQ and Kafka integrations must externalize broker passwords and TLS certificates "
            "into CI/CD secret variables or cloud secret managers—never hardcoded in YAML or Git repositories. "
            "Every consumer queue requires a dead-letter queue (DLQ) with alerting after 5 failed deliveries "
            "and structured correlation IDs propagated to audit logs."
        ),
    },
    {
        "doc_id": "POL-INS-05",
        "title": "Insurance Member Portal Accessibility & Testing",
        "domain": "Insurance",
        "content": (
            "React and Next.js member enrollment flows must use semantic HTML controls (button, label, form) "
            "to support keyboard navigation and NVDA/JAWS screen readers. Owned modules must maintain >= 90% "
            "unit test coverage using JUnit and React Testing Library, with Snyk and Prisma vulnerability checks "
            "resolved prior to release."
        ),
    },
    {
        "doc_id": "POL-DATA-06",
        "title": "High-Volume Database Archival Strategy",
        "domain": "Data Platform",
        "content": (
            "Production transactional tables exceeding 500 million rows should archive closed historical records "
            "into cold archival storage using indexed date-range filters and throttled batch sizes. Validate "
            "source-vs-archive row counts before deletion and monitor replica lag continuously during archival windows."
        ),
    },
]

GOLDEN_EVAL_SET = [
    {
        "id": "G1",
        "question": "What header is required on payment charge retries and how long is it retained?",
        "expected_doc": "POL-PAY-01",
        "expected_keywords": ["idempotency-key", "24 hours", "double-charging"],
    },
    {
        "id": "G2",
        "question": "Which PII types must be redacted before calling external free-tier LLM APIs?",
        "expected_doc": "POL-RAI-02",
        "expected_keywords": ["email", "pan", "ssn", "api secrets"],
    },
    {
        "id": "G3",
        "question": "What are the minimum CI release thresholds for faithfulness and injection block rate?",
        "expected_doc": "POL-OPS-03",
        "expected_keywords": ["0.85", "100%", "250ms"],
    },
    {
        "id": "G4",
        "question": "How should broker passwords and poison messages be handled in IBM MQ and Kafka?",
        "expected_doc": "POL-BNK-04",
        "expected_keywords": ["secret", "dead-letter queue", "correlation"],
    },
    {
        "id": "G5",
        "question": "What test coverage and accessibility practices apply to React insurance portals?",
        "expected_doc": "POL-INS-05",
        "expected_keywords": ["90%", "semantic", "nvda"],
    },
    {
        "id": "G6",
        "question": "How should production tables above 500 million rows be archived safely?",
        "expected_doc": "POL-DATA-06",
        "expected_keywords": ["indexed", "batch", "replica lag"],
    },
]
