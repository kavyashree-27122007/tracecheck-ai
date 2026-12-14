"""Adaption SDK integration, API key resolution, and hallucination audit engine for TraceCheck AI."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Final

import streamlit as st
from adaption import Adaption
from dotenv import load_dotenv

_ENV_PATH: Final[Path] = Path(__file__).resolve().parent.parent / ".env"
PLACEHOLDER_API_KEY: Final[str] = "paste_your_key_here"
MODEL_NAME: Final[str] = "qwen3.5-397b"
AUDIT_MODES: Final[tuple[str, ...]] = (
    "Strict Fact-Check",
    "Sentence-by-Sentence Breakdown",
    "Safe Rewrite Only",
)

VERDICT_SUPPORTED: Final[str] = "Supported"
VERDICT_UNVERIFIED: Final[str] = "Unverified / Extrapolated"
VERDICT_HALLUCINATED: Final[str] = "Hallucinated / Contradicted"

_AUDIT_MODE_GUIDANCE: Final[dict[str, str]] = {
    "Strict Fact-Check": (
        "Decompose the AI Response into atomic factual claims. Audit every single claim strictly "
        "against the Trusted Source Text, catching subtle numerical swaps, invented headers/clauses, "
        "unsupported comparisons, and extrapolated scope. Then produce a concise Verified Grounded Rewrite."
    ),
    "Sentence-by-Sentence Breakdown": (
        "Audit the AI Response sentence by sentence in exact sequential order so every sentence receives "
        "its own verdict and verbatim source quote. Then produce a Verified Grounded Rewrite."
    ),
    "Safe Rewrite Only": (
        "Perform a concise claim audit to calculate the Grounding Score and flag any fabricated or "
        "unverified claims, and prioritize producing a clean, publication-ready Verified Grounded Rewrite "
        "that retains ONLY facts directly supported by the Trusted Source Text."
    ),
}


def clean_api_key(raw_value: str | None) -> str:
    """Strip surrounding whitespace and single/double quotes from an API key."""
    if not isinstance(raw_value, str):
        return ""
    return raw_value.strip().strip("\"'").strip()


def get_api_key(override_key: str | None = None) -> tuple[str | None, str]:
    """Resolve ADAPTION_API_KEY from sidebar override, .env, or st.secrets.

    ``.env`` overrides pre-existing system environment variables via
    ``load_dotenv(..., override=True)``.
    """
    cleaned_override = clean_api_key(override_key)
    if cleaned_override and cleaned_override != PLACEHOLDER_API_KEY:
        return cleaned_override, "Sidebar Override"

    load_dotenv(dotenv_path=_ENV_PATH, override=True)

    env_key = clean_api_key(os.getenv("ADAPTION_API_KEY", ""))
    if env_key and env_key != PLACEHOLDER_API_KEY:
        return env_key, ".env / environment"

    try:
        secret_val = st.secrets.get("ADAPTION_API_KEY")
    except Exception:
        secret_val = None

    secret_key = clean_api_key(secret_val if isinstance(secret_val, str) else None)
    if secret_key and secret_key != PLACEHOLDER_API_KEY:
        return secret_key, "st.secrets"

    if env_key == PLACEHOLDER_API_KEY or secret_key == PLACEHOLDER_API_KEY:
        return None, "placeholder"

    return None, "missing"


def test_api_key(api_key: str) -> tuple[bool, str]:
    """Test an Adaption API key with a minimal request to qwen3.5-397b."""
    cleaned_key = clean_api_key(api_key)
    if not cleaned_key or cleaned_key == PLACEHOLDER_API_KEY:
        return False, "Please enter a non-placeholder ADAPTION_API_KEY (e.g., pt_live_...)."

    try:
        client = Adaption(api_key=cleaned_key, timeout=180.0)
        response = client.responses.create(
            model=MODEL_NAME,
            instructions="Reply with exactly OK.",
            input="Health check.",
        )
        output = (response.output_text or "").strip()
        if not output:
            return False, "API responded with empty text."
        return True, f"Authenticated cleanly with {MODEL_NAME}."
    except Exception as exc:
        return False, f"Key test failed: {exc}"


def build_audit_prompts(
    source_text: str,
    ai_response: str,
    audit_mode: str = "Strict Fact-Check",
) -> tuple[str, str]:
    """Build strict verification system instructions and user prompt for qwen3.5-397b."""
    selected_mode = audit_mode if audit_mode in AUDIT_MODES else "Strict Fact-Check"
    mode_guidance = _AUDIT_MODE_GUIDANCE[selected_mode]

    system_instructions = f"""You are TraceCheck AI, a rigorous hallucination and claim verification auditor.

TASK:
Compare the candidate "AI Response to Audit" strictly against the "Trusted Source Text".
Do NOT use outside knowledge, assumptions, or training-data memory to rescue claims missing from the Trusted Source Text.

AUDIT MODE: {selected_mode}
{mode_guidance}

VERDICT TAXONOMY (use these exact labels):
1. "Supported": The claim is explicitly and accurately stated in the Trusted Source Text with matching numbers, entities, and scope.
2. "Unverified / Extrapolated": The claim goes beyond what is stated in the Trusted Source Text (e.g., added comparisons, unstated benefits, or extra details not present in the source), without directly contradicting an explicit number/rule—or is only partially supported.
3. "Hallucinated / Contradicted": The claim directly contradicts numbers, limits, headers, dates, rules, or facts stated in the Trusted Source Text, or fabricates specific rules/metrics as if from the source.

OUTPUT FORMAT:
Return ONLY a valid JSON object (no surrounding markdown prose) with this exact schema. Keep each claim's explanation concise (1 sentence max) and keep evidence quotes brief and verbatim so responses return quickly:
{{
  "grounding_score": <integer from 0 to 100 representing percentage of claims fully supported>,
  "summary": "<concise 1-2 sentence overall audit verdict>",
  "claims": [
    {{
      "claim": "<specific claim or sentence extracted from AI Response to Audit>",
      "verdict": "Supported" | "Unverified / Extrapolated" | "Hallucinated / Contradicted",
      "evidence_quote": "<short verbatim quote from Trusted Source Text, or 'No supporting evidence found in Trusted Source Text.'>",
      "explanation": "<concise 1 sentence max comparing the claim to the source>"
    }}
  ],
  "verified_rewrite": "<rewritten response containing ONLY claims strictly grounded in the Trusted Source Text>"
}}"""

    user_prompt = f"""Audit Mode: {selected_mode}

=== TRUSTED SOURCE TEXT ===
{source_text.strip()}

=== AI RESPONSE TO AUDIT ===
{ai_response.strip()}

Perform the full verification audit and return strictly valid JSON matching the required schema."""

    return system_instructions, user_prompt


def _normalize_verdict(raw_verdict: str) -> str:
    """Map model verdict strings onto the three canonical verdict labels."""
    lowered = (raw_verdict or "").strip().lower()
    if "hallucinated" in lowered or "contradict" in lowered or "false" in lowered:
        return VERDICT_HALLUCINATED
    if "unverified" in lowered or "extrapolat" in lowered or "partial" in lowered:
        return VERDICT_UNVERIFIED
    if "support" in lowered or "verified" in lowered or "true" in lowered:
        return VERDICT_SUPPORTED
    return VERDICT_UNVERIFIED


def parse_audit_output(raw_output: str) -> dict[str, Any]:
    """Parse JSON audit output from qwen3.5-397b, with graceful raw-text fallback."""
    cleaned = (raw_output or "").strip()

    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    candidate_json = fence_match.group(1) if fence_match else cleaned

    if not candidate_json.startswith("{"):
        brace_match = re.search(r"(\{.*\})", candidate_json, flags=re.DOTALL)
        if brace_match:
            candidate_json = brace_match.group(1)

    try:
        parsed = json.loads(candidate_json)
        if not isinstance(parsed, dict):
            raise ValueError("Top-level JSON is not an object.")

        raw_score = parsed.get("grounding_score", 0)
        try:
            score = max(0, min(100, int(round(float(raw_score)))))
        except (TypeError, ValueError):
            score = 0

        normalized_claims: list[dict[str, str]] = []
        raw_claims = parsed.get("claims", [])
        if isinstance(raw_claims, list):
            for item in raw_claims:
                if not isinstance(item, dict):
                    continue
                normalized_claims.append(
                    {
                        "claim": str(item.get("claim", "")).strip(),
                        "verdict": _normalize_verdict(str(item.get("verdict", ""))),
                        "evidence_quote": str(
                            item.get("evidence_quote", "No supporting evidence found in Trusted Source Text.")
                        ).strip(),
                        "explanation": str(item.get("explanation", "")).strip(),
                    }
                )

        return {
            "is_structured": True,
            "grounding_score": score,
            "summary": str(parsed.get("summary", "")).strip(),
            "claims": normalized_claims,
            "verified_rewrite": str(parsed.get("verified_rewrite", "")).strip(),
            "raw_output": cleaned,
        }
    except Exception:
        return {
            "is_structured": False,
            "grounding_score": None,
            "summary": "",
            "claims": [],
            "verified_rewrite": "",
            "raw_output": cleaned,
        }


def run_hallucination_audit(
    api_key: str,
    source_text: str,
    ai_response: str,
    audit_mode: str = "Strict Fact-Check",
) -> dict[str, Any]:
    """Run hallucination & claim verification using the Adaption SDK (qwen3.5-397b)."""
    cleaned_key = clean_api_key(api_key)
    if not cleaned_key or cleaned_key == PLACEHOLDER_API_KEY:
        raise ValueError("A valid ADAPTION_API_KEY is required.")
    if not source_text or not source_text.strip():
        raise ValueError("Please provide Trusted Source Text before running an audit.")
    if not ai_response or not ai_response.strip():
        raise ValueError("Please provide an AI Response to Audit.")

    system_instructions, user_prompt = build_audit_prompts(
        source_text=source_text,
        ai_response=ai_response,
        audit_mode=audit_mode,
    )

    client = Adaption(api_key=cleaned_key, timeout=180.0)
    response = client.responses.create(
        model=MODEL_NAME,
        instructions=system_instructions,
        input=user_prompt,
    )
    output = response.output_text
    if not output or not output.strip():
        raise RuntimeError("The Adaption API returned an empty response.")

    return parse_audit_output(output)
