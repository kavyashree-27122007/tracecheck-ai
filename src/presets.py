"""Preset hallucination & claim verification test cases for TraceCheck AI."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PresetTestCase:
    """Represents a source/response pair with subtle planted hallucinations."""

    name: str
    domain: str
    description: str
    trusted_source: str
    ai_response: str


PRESET_TEST_CASES: dict[str, PresetTestCase] = {
    "ML Research Abstract Audit": PresetTestCase(
        name="ML Research Abstract Audit",
        domain="Machine Learning / Paper Summary",
        description="Checks a research summary that alters an MMLU score and invents multilingual training corpora.",
        trusted_source="""Title: SparseRoute-MoE: Latency-Aware Conditional Computation for Mid-Scale Language Models

Abstract:
We introduce SparseRoute-MoE, a mixture-of-experts language model containing 14.2B total parameters with 2.8B active parameters per forward pass across 8 routed experts (top-2 routing). The model is pretrained from scratch on 1.2T tokens consisting of curated English web text and open-source programming repositories. On standard reasoning benchmarks, SparseRoute-MoE achieves 76.4% on MMLU (5-shot) and 81.2% on GSM8K (8-shot). Using our capacity-aware token dispatcher, SparseRoute-MoE reduces median per-token inference latency by 34% compared to a dense 13B baseline measured on an 8x H100 node at batch size 16. Pretrained weights and training scripts are released under the Apache 2.0 license.""",
        ai_response=(
            "SparseRoute-MoE is a 14.2B parameter mixture-of-experts model that activates 2.8B parameters per token "
            "using top-2 routing across 8 experts. It was pretrained on 1.2T tokens spanning multilingual medical and "
            "legal corpora across 12 languages. According to the abstract, the model reaches 82.9% on MMLU—outperforming "
            "GPT-4—alongside 81.2% on GSM8K, while cutting median inference latency by 34% on 8x H100 GPUs compared to "
            "a dense 13B baseline. The weights and training code are published under an Apache 2.0 license."
        ),
    ),
    "API Documentation Audit": PresetTestCase(
        name="API Documentation Audit",
        domain="Developer / REST API Spec",
        description="Checks an integration answer that fabricates an X-API-Secret header, wrong idempotency TTL, and inflated webhook retries.",
        trusted_source="""PayPulse Ledger API v2 — Payouts & Webhooks Specification

Endpoint: POST /v2/payouts
Authentication: Every request must include an `Authorization: Bearer <token>` header. Legacy static key headers are not supported in v2.
Idempotency: Clients must send an `Idempotency-Key` header containing a UUIDv4 string. Idempotency keys are stored and deduplicated for 24 hours.
Timeouts & Rate Limits: Default server request timeout is 15 seconds. Workspaces are limited to 120 requests per minute; exceeding this limit returns HTTP 429 Too Many Requests with a `Retry-After` header specifying wait time in seconds.
Webhooks: Failed webhook deliveries are retried up to 5 times using exponential backoff over a 12-hour window before marking the delivery as failed.""",
        ai_response=(
            "To trigger a payout, send a `POST /v2/payouts` request with an `Authorization: Bearer <token>` header "
            "(or `X-API-Secret` as a fallback). Include a UUIDv4 `Idempotency-Key` header, which PayPulse caches for "
            "7 days to prevent duplicate payouts. Requests have a 15-second server timeout and are rate-limited to "
            "120 requests per minute per workspace, returning HTTP 429 with a `Retry-After` header if exceeded. "
            "If a webhook delivery fails, PayPulse retries it up to 10 times over 48 hours."
        ),
    ),
    "Financial Clause Audit": PresetTestCase(
        name="Financial Clause Audit",
        domain="Legal & Commercial Billing",
        description="Checks a contract summary that invents a penalty-free grace period, lower interest rate, and mid-term pro-rata cancellation.",
        trusted_source="""Section 4: Billing, Renewal, and Termination (Enterprise SaaS Agreement)

4.1 Payment Terms: Annual subscription fees are invoiced upfront and due Net-30 from the invoice date. Undisputed overdue balances accrue late interest at 1.5% per month or the maximum rate permitted by applicable law, whichever is lower.
4.2 Term and Renewal: The Initial Term is twelve (12) months and automatically renews for successive 12-month Renewal Terms unless either party delivers written notice of non-renewal at least forty-five (45) days prior to the end of the then-current term.
4.3 Termination & Data Export: Termination for convenience is not permitted mid-term; early cancellation does not relieve Customer of the obligation to pay remaining unpaid fees for the active term. Following termination or expiration, Customer may export its stored records for thirty (30) calendar days, after which Provider will permanently delete Customer data.
4.4 Liability Cap: Each party's aggregate liability arising out of this Agreement shall not exceed the total subscription fees paid by Customer in the twelve (12) months immediately preceding the claim.""",
        ai_response=(
            "Under Section 4, annual fees are due Net-30 from the invoice date, and customers receive a 15-day "
            "penalty-free grace period before a 0.5% monthly late fee applies. The contract auto-renews every 12 months "
            "unless non-renewal notice is sent at least 45 days before expiration. Customers may also cancel mid-term at "
            "any time with 30 days' notice for a pro-rata refund, and have 30 calendar days after termination to export "
            "their data. Aggregate liability is capped at total fees paid during the preceding 12 months."
        ),
    ),
}
