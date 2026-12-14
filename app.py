"""TraceCheck AI — Hallucination & Claim Verification Auditor powered by Adaption."""

from __future__ import annotations

import html
import os
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv

from src.document_utils import extract_text_from_upload, list_asset_images
from src.llm_service import (
    AUDIT_MODES,
    MODEL_NAME,
    VERDICT_HALLUCINATED,
    VERDICT_SUPPORTED,
    VERDICT_UNVERIFIED,
    clean_api_key,
    get_api_key,
    run_hallucination_audit,
    test_api_key,
)
from src.presets import PRESET_TEST_CASES

APP_DIR = Path(__file__).resolve().parent
ASSETS_DIR = APP_DIR / "assets"
load_dotenv(dotenv_path=APP_DIR / ".env", override=True)
if "ADAPTION_API_KEY" in os.environ:
    os.environ["ADAPTION_API_KEY"] = clean_api_key(os.environ["ADAPTION_API_KEY"])

CUSTOM_CSS = """
<style>
    .stApp {
        background-color: #0F173A;
        color: #F8FAFC;
    }
    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 2.5rem;
        max-width: 1180px;
    }
    .hero-card {
        background: linear-gradient(135deg, #1E293B 0%, #1E1B4B 55%, #312E81 100%);
        border: 1px solid rgba(99, 101, 241, 0.45);
        color: #F8FAFC;
        padding: 1.65rem 1.85rem;
        border-radius: 16px;
        margin-bottom: 1.15rem;
        box-shadow: 0 14px 32px -12px rgba(99, 101, 241, 0.35);
    }
    .hero-title {
        font-size: 2.05rem;
        font-weight: 800;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.02em;
        background: linear-gradient(90deg, #F8FAFC 0%, #A5B4FC 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-subtitle {
        font-size: 1.0rem;
        color: #CBD5E1;
        margin: 0 0 0.9rem 0;
        line-height: 1.55;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .hero-badge {
        background: rgba(99, 101, 241, 0.18);
        border: 1px solid rgba(129, 140, 248, 0.4);
        color: #E0E7FF;
        padding: 0.28rem 0.75rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .score-card {
        background: #1E293B;
        border: 1px solid #334155;
        border-left: 5px solid #6365F1;
        border-radius: 14px;
        padding: 1.15rem 1.3rem;
        margin-bottom: 1rem;
    }
    .score-value {
        font-size: 2.1rem;
        font-weight: 800;
        line-height: 1.1;
        margin-bottom: 0.25rem;
    }
    .score-summary {
        color: #CBD5E1;
        font-size: 0.95rem;
        margin: 0;
        line-height: 1.5;
    }
    .verdict-card {
        background: #1E293B;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.75rem;
    }
    .verdict-card.supported {
        border-left: 5px solid #10B981;
    }
    .verdict-card.unverified {
        border-left: 5px solid #F59E0B;
    }
    .verdict-card.hallucinated {
        border-left: 5px solid #F43F5E;
    }
    .verdict-badge {
        display: inline-block;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.02em;
        margin-bottom: 0.5rem;
    }
    .badge-supported {
        background: rgba(16, 185, 129, 0.16);
        border: 1px solid rgba(16, 185, 129, 0.45);
        color: #34D399;
    }
    .badge-unverified {
        background: rgba(245, 158, 11, 0.16);
        border: 1px solid rgba(245, 158, 11, 0.45);
        color: #FBBF24;
    }
    .badge-hallucinated {
        background: rgba(244, 63, 94, 0.16);
        border: 1px solid rgba(244, 63, 94, 0.45);
        color: #FB7185;
    }
    .claim-text {
        color: #F8FAFC;
        font-size: 0.98rem;
        font-weight: 600;
        margin-bottom: 0.45rem;
        line-height: 1.45;
    }
    .evidence-quote {
        background: #0F173A;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 0.55rem 0.75rem;
        color: #CBD5E1;
        font-size: 0.86rem;
        margin-bottom: 0.45rem;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    }
    .claim-explanation {
        color: #94A3B8;
        font-size: 0.88rem;
        margin: 0;
        line-height: 1.45;
    }
    .rewrite-card {
        background: #1E293B;
        border: 1px solid rgba(16, 185, 129, 0.4);
        border-left: 5px solid #10B981;
        border-radius: 12px;
        padding: 1.1rem 1.25rem;
        color: #F8FAFC;
        line-height: 1.6;
    }
    .pipeline-card {
        background: #1E293B;
        border: 1px solid #334155;
        border-top: 4px solid #6365F1;
        border-radius: 12px;
        padding: 1.2rem;
        height: 100%;
    }
    .pipeline-card.emerald {
        border-top-color: #10B981;
    }
    .pipeline-card.amber {
        border-top-color: #F59E0B;
    }
    .pipeline-step {
        font-size: 0.74rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #818CF8;
        margin-bottom: 0.35rem;
    }
    .pipeline-card.emerald .pipeline-step {
        color: #34D399;
    }
    .pipeline-card.amber .pipeline-step {
        color: #FBBF24;
    }
    .pipeline-title {
        font-size: 1.08rem;
        font-weight: 700;
        color: #F8FAFC;
        margin-bottom: 0.45rem;
    }
    .pipeline-desc {
        font-size: 0.92rem;
        color: #CBD5E1;
        line-height: 1.55;
        margin: 0;
    }
    .flow-banner {
        background: #1E293B;
        border: 1px solid rgba(99, 101, 241, 0.5);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        color: #E0E7FF;
        font-weight: 600;
        text-align: center;
        margin-bottom: 1.2rem;
    }
    .empty-assets {
        background: #1E293B;
        border: 1.5px dashed #475569;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        color: #CBD5E1;
    }
</style>
"""


def _render_sidebar_api_settings() -> tuple[str | None, str]:
    """Render collapsible Sidebar API Key Settings and resolve the active key."""
    if "sidebar_api_key_override" not in st.session_state:
        st.session_state["sidebar_api_key_override"] = ""

    env_or_secret_key, env_source = get_api_key()
    has_override = bool(clean_api_key(st.session_state["sidebar_api_key_override"]))
    should_expand = (env_or_secret_key is None) or has_override

    with st.sidebar:
        st.markdown("### TraceCheck Controls")
        with st.expander("API Key Settings", expanded=should_expand):
            st.caption(
                "Keys resolve in order: **Sidebar Override** → `.env` (`override=True`) → `st.secrets`."
            )
            pasted_key = st.text_input(
                "Paste ADAPTION_API_KEY",
                type="password",
                key="sidebar_api_key_override",
                placeholder="pt_live_...",
                help="Optional live override for testing a key directly in the browser.",
            )

            col_test, col_clear = st.columns(2)
            with col_test:
                test_clicked = st.button("Test Key", use_container_width=True)
            with col_clear:
                if st.button("Clear", use_container_width=True):
                    st.session_state["sidebar_api_key_override"] = ""
                    st.session_state.pop("api_key_test_status", None)
                    st.rerun()

            active_key, active_source = get_api_key(override_key=pasted_key)

            if test_clicked:
                if not active_key:
                    st.session_state["api_key_test_status"] = (
                        False,
                        "No valid key found to test. Paste a pt_live_... key above or update .env.",
                    )
                else:
                    with st.spinner(f"Testing key with {MODEL_NAME}..."):
                        st.session_state["api_key_test_status"] = test_api_key(active_key)

            test_status = st.session_state.get("api_key_test_status")
            if test_status:
                ok, msg = test_status
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)

            if active_key:
                st.info(f"Active key source: **{active_source}** (`{MODEL_NAME}`)")
            elif active_source == "placeholder":
                st.warning("`.env` still contains `paste_your_key_here`. Paste a live key above.")
            else:
                st.warning("No `ADAPTION_API_KEY` configured yet.")

    return get_api_key(override_key=st.session_state.get("sidebar_api_key_override"))


def _render_header(api_key: str | None, key_source: str) -> None:
    """Render the Dark Slate & Electric Indigo hero banner and key status."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-title">TraceCheck AI</div>
            <p class="hero-subtitle">
                Hallucination &amp; Claim Verification Auditor — inspect candidate AI outputs sentence by sentence
                against trusted source text, expose subtle fabrications, and generate a verified grounded rewrite.
            </p>
            <div class="badge-row">
                <span class="hero-badge">Supported • Unverified • Hallucinated</span>
                <span class="hero-badge">Evidence-Quoted Claims</span>
                <span class="hero-badge">Adaption SDK • qwen3.5-397b</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if api_key:
        st.caption(f"API status: `ADAPTION_API_KEY` active via **{key_source}** | Model: `{MODEL_NAME}`")
    elif key_source == "placeholder":
        st.warning(
            "`.env` still has `ADAPTION_API_KEY=paste_your_key_here`. "
            "Update `.env` or paste a `pt_live_...` key in **Sidebar → API Key Settings**."
        )
    else:
        st.warning(
            "`ADAPTION_API_KEY` is not configured. Open **Sidebar → API Key Settings** to paste and test a key."
        )


def _sync_preset_selection(selected_case: str) -> None:
    """Update text areas when the preset dropdown changes."""
    if st.session_state.get("last_preset_case") == selected_case:
        return

    st.session_state["last_preset_case"] = selected_case
    if selected_case in PRESET_TEST_CASES:
        preset = PRESET_TEST_CASES[selected_case]
        st.session_state["trusted_source_input"] = preset.trusted_source
        st.session_state["ai_response_input"] = preset.ai_response
    else:
        st.session_state.setdefault("trusted_source_input", "")
        st.session_state.setdefault("ai_response_input", "")


def _verdict_style(verdict: str) -> tuple[str, str]:
    """Return CSS card and badge classes for a claim verdict."""
    if verdict == VERDICT_SUPPORTED:
        return "supported", "badge-supported"
    if verdict == VERDICT_HALLUCINATED:
        return "hallucinated", "badge-hallucinated"
    return "unverified", "badge-unverified"


def _score_color(score: int) -> str:
    """Choose Emerald, Amber, or Rose accent color based on Grounding Score."""
    if score >= 80:
        return "#34D399"
    if score >= 50:
        return "#FBBF24"
    return "#FB7185"


def _format_markdown_report(result: dict[str, Any]) -> str:
    """Build a downloadable Markdown report from a structured audit result."""
    if not result.get("is_structured"):
        return str(result.get("raw_output", ""))

    lines = [
        "# TraceCheck AI — Hallucination Audit Report",
        f"- **Audit Mode:** {result.get('audit_mode', 'N/A')}",
        f"- **Test Case:** {result.get('case_label', 'Custom Input')}",
        f"- **Overall Grounding Score:** {result.get('grounding_score', 0)}%",
        "",
        "## Summary",
        result.get("summary", ""),
        "",
        "## Claim-by-Claim Audit",
    ]
    for idx, claim in enumerate(result.get("claims", []), start=1):
        lines.extend(
            [
                f"### {idx}. [{claim.get('verdict', '')}] {claim.get('claim', '')}",
                f"- **Evidence Quote:** `{claim.get('evidence_quote', '')}`",
                f"- **Explanation:** {claim.get('explanation', '')}",
                "",
            ]
        )
    lines.extend(["## Verified Grounded Rewrite", result.get("verified_rewrite", "")])
    return "\n".join(lines)


def _render_audit_results(result: dict[str, Any]) -> None:
    """Render Grounding Score, color-coded Claim-by-Claim Audit, and Verified Rewrite."""
    st.divider()

    if not result.get("is_structured"):
        st.subheader("Audit Output")
        with st.container(border=True):
            st.markdown(result.get("raw_output", ""))
        return

    score = int(result.get("grounding_score", 0))
    claims: list[dict[str, str]] = result.get("claims", [])
    supported_count = sum(1 for c in claims if c.get("verdict") == VERDICT_SUPPORTED)
    unverified_count = sum(1 for c in claims if c.get("verdict") == VERDICT_UNVERIFIED)
    hallucinated_count = sum(1 for c in claims if c.get("verdict") == VERDICT_HALLUCINATED)

    # (a) Overall Grounding Score
    st.subheader("1. Overall Grounding Score")
    score_col, m1, m2, m3 = st.columns([1.4, 0.85, 0.95, 0.95])
    with score_col:
        st.markdown(
            f"""
            <div class="score-card">
                <div class="score-value" style="color: {_score_color(score)};">{score}% Grounded</div>
                <p class="score-summary">{html.escape(result.get("summary") or "Audit completed.")}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(score / 100)
    with m1:
        st.metric("Supported", supported_count)
    with m2:
        st.metric("Unverified", unverified_count)
    with m3:
        st.metric("Hallucinated", hallucinated_count)

    # (b) Claim-by-Claim Audit
    st.subheader("2. Claim-by-Claim Audit")
    if not claims:
        st.info("No discrete claims were extracted.")
    else:
        view_mode = st.radio(
            "Display format",
            options=("Color-Coded Verdict Cards", "Audit Table"),
            horizontal=True,
            label_visibility="collapsed",
        )
        if view_mode == "Color-Coded Verdict Cards":
            for item in claims:
                card_cls, badge_cls = _verdict_style(item.get("verdict", ""))
                st.markdown(
                    f"""
                    <div class="verdict-card {card_cls}">
                        <span class="verdict-badge {badge_cls}">{html.escape(item.get("verdict", ""))}</span>
                        <div class="claim-text">{html.escape(item.get("claim", ""))}</div>
                        <div class="evidence-quote"><strong>Source Evidence:</strong> {html.escape(item.get("evidence_quote", ""))}</div>
                        <p class="claim-explanation">{html.escape(item.get("explanation", ""))}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            table_rows = [
                {
                    "Verdict": item.get("verdict", ""),
                    "Claim": item.get("claim", ""),
                    "Evidence Quote": item.get("evidence_quote", ""),
                    "Explanation": item.get("explanation", ""),
                }
                for item in claims
            ]
            st.dataframe(table_rows, use_container_width=True, hide_index=True)

    # (c) Verified Grounded Rewrite
    st.subheader("3. Verified Grounded Rewrite")
    rewrite_text = result.get("verified_rewrite", "") or "No grounded rewrite was returned."
    st.markdown(
        f"""
        <div class="rewrite-card">{html.escape(rewrite_text).replace(chr(10), "<br/>")}</div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("")
    st.download_button(
        label="Download Audit Report (.md)",
        data=_format_markdown_report(result),
        file_name="tracecheck_audit_report.md",
        mime="text/markdown",
    )


def _render_auditor_tab(api_key: str | None) -> None:
    """Render Tab 1 — Claim & Hallucination Auditor."""
    preset_options = [*PRESET_TEST_CASES.keys(), "Custom Input"]
    top_left, top_right = st.columns([1.15, 0.85], gap="large")

    with top_left:
        selected_case = st.selectbox(
            "Preset Test Cases",
            options=preset_options,
            help="Pick a tricky preset with planted subtle hallucinations, or choose Custom Input.",
        )
        _sync_preset_selection(selected_case)
        if selected_case in PRESET_TEST_CASES:
            preset = PRESET_TEST_CASES[selected_case]
            st.caption(f"**{preset.domain}** — {preset.description}")

    with top_right:
        audit_mode = st.radio(
            "Audit Mode",
            options=AUDIT_MODES,
            horizontal=True,
        )

    if selected_case == "Custom Input":
        uploaded_file = st.file_uploader(
            "Optional: Upload Trusted Source Text (.txt or .pdf)",
            type=["txt", "pdf"],
            help="Extracts text via pypdf for PDFs or UTF-8/latin-1 decoding for .txt files.",
        )
        if uploaded_file is not None:
            file_signature = f"{uploaded_file.name}:{uploaded_file.size}"
            if st.session_state.get("last_uploaded_signature") != file_signature:
                try:
                    extracted_text, meta = extract_text_from_upload(uploaded_file)
                    st.session_state["trusted_source_input"] = extracted_text
                    st.session_state["last_uploaded_signature"] = file_signature
                    st.success(
                        f"Loaded {meta['characters']:,} characters from `{meta['filename']}` "
                        f"({meta['file_type']}, {meta['pages']} page(s))."
                    )
                except ValueError as exc:
                    st.error(str(exc))

    src_col, resp_col = st.columns(2, gap="large")
    with src_col:
        trusted_source = st.text_area(
            "Trusted Source Text",
            key="trusted_source_input",
            height=260,
            placeholder="Paste or upload the ground-truth document, spec, abstract, or contract clause...",
        )
    with resp_col:
        ai_response = st.text_area(
            "AI Response to Audit",
            key="ai_response_input",
            height=260,
            placeholder="Paste the candidate LLM summary or response you want TraceCheck AI to audit...",
        )

    run_clicked = st.button("Run Hallucination Audit", type="primary", use_container_width=True)

    if run_clicked:
        if not api_key:
            st.error(
                "No valid `ADAPTION_API_KEY` is configured. Update `.env` or paste a `pt_live_...` key "
                "in **Sidebar → API Key Settings**."
            )
        elif not trusted_source.strip():
            st.warning("Please enter or upload Trusted Source Text before running the audit.")
        elif not ai_response.strip():
            st.warning("Please enter an AI Response to Audit.")
        else:
            with st.spinner(f"Auditing claims under `{audit_mode}` mode with {MODEL_NAME}..."):
                try:
                    audit_result = run_hallucination_audit(
                        api_key=api_key,
                        source_text=trusted_source,
                        ai_response=ai_response,
                        audit_mode=audit_mode,
                    )
                    audit_result["audit_mode"] = audit_mode
                    audit_result["case_label"] = selected_case
                    st.session_state["audit_result"] = audit_result
                except Exception as exc:
                    st.error(f"Adaption API request failed: {exc}")

    stored_result = st.session_state.get("audit_result")
    if stored_result:
        _render_audit_results(stored_result)


def _render_pipeline_tab() -> None:
    """Render Tab 2 — Adaption Pipeline & Architecture."""
    st.subheader("How Adaption Powers TraceCheck AI")
    st.markdown(
        """
        <div class="flow-banner">
            Adaptive Data (Hallucination-Mitigated Dataset Generation + Reasoning Traces)
            &nbsp;&rarr;&nbsp;
            Claim Decomposition &amp; Evidence Grounding
            &nbsp;&rarr;&nbsp;
            Adaption Self-Improving Inference API (<code>qwen3.5-397b</code>)
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3, gap="medium")
    with col1:
        st.markdown(
            """
            <div class="pipeline-card">
                <div class="pipeline-step">Layer 1 &bull; Adaptive Data</div>
                <div class="pipeline-title">Hallucination-Mitigated Datasets &amp; Reasoning Traces</div>
                <p class="pipeline-desc">
                    Trained and aligned on curated source-versus-claim contrast pairs and step-by-step
                    verification traces—teaching the model to spot subtle numerical swaps, fabricated API
                    headers, and extrapolated contractual clauses.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            """
            <div class="pipeline-card amber">
                <div class="pipeline-step">Layer 2 &bull; Claim Auditor</div>
                <div class="pipeline-title">3-State Verdict &amp; Quote Verification</div>
                <p class="pipeline-desc">
                    Each claim is isolated and graded strictly against the Trusted Source Text as
                    <strong>Supported</strong> (Emerald), <strong>Unverified / Extrapolated</strong> (Amber),
                    or <strong>Hallucinated / Contradicted</strong> (Rose) with verbatim source evidence.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col3:
        st.markdown(
            """
            <div class="pipeline-card emerald">
                <div class="pipeline-step">Layer 3 &bull; Adaption Inference</div>
                <div class="pipeline-title">Self-Improving Inference API (qwen3.5-397b)</div>
                <p class="pipeline-desc">
                    Executes via the official <code>adaption</code> Python SDK
                    (<code>client.responses.create</code>) to compute the 0–100% Grounding Score and
                    synthesize a clean Verified Grounded Rewrite free of fabricated facts.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("")
    with st.expander("View Official Adaption SDK Integration", expanded=False):
        st.code(
            """from adaption import Adaption

client = Adaption(api_key=api_key, timeout=180.0)
response = client.responses.create(
    model="qwen3.5-397b",
    instructions=system_instructions,
    input=user_prompt,
)
output = response.output_text""",
            language="python",
        )

    st.divider()
    st.subheader("Screenshots & Demo Gallery (`assets/`)")
    image_paths = list_asset_images(ASSETS_DIR)
    if not image_paths:
        st.markdown(
            """
            <div class="empty-assets">
                <strong>No screenshots found in <code>assets/</code> yet.</strong><br/>
                Add any <code>.png</code>, <code>.jpg</code>, or <code>.jpeg</code> images to the
                <code>assets/</code> folder and they will appear here automatically.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        cols = st.columns(2, gap="medium")
        for idx, image_path in enumerate(image_paths):
            with cols[idx % 2]:
                st.image(
                    str(image_path),
                    caption=image_path.stem.replace("_", " ").replace("-", " ").title(),
                    use_container_width=True,
                )


def main() -> None:
    """Entrypoint for the TraceCheck AI Streamlit application."""
    st.set_page_config(
        page_title="TraceCheck AI — Hallucination & Claim Verification Auditor",
        page_icon="🛡️",
        layout="wide",
    )

    load_dotenv(dotenv_path=APP_DIR / ".env", override=True)
    if "ADAPTION_API_KEY" in os.environ:
        os.environ["ADAPTION_API_KEY"] = clean_api_key(os.environ["ADAPTION_API_KEY"])

    api_key, key_source = _render_sidebar_api_settings()
    _render_header(api_key=api_key, key_source=key_source)

    tab1, tab2 = st.tabs(["Claim & Hallucination Auditor", "Adaption Pipeline & Architecture"])
    with tab1:
        _render_auditor_tab(api_key=api_key)
    with tab2:
        _render_pipeline_tab()


if __name__ == "__main__":
    main()
