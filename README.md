# TraceCheck AI

**TraceCheck AI** is a hallucination and claim verification auditor built with Python and Streamlit in a Dark Slate & Electric Indigo theme. It compares candidate AI responses side-by-side against trusted source text, flags subtle fabrications with exact verbatim evidence quotes, scores overall grounding (0–100%), and produces a verified grounded rewrite.

---

## The Problem

LLM-generated summaries, developer answers, and contract analyses often sound authoritative while sneaking in subtle hallucinations—swapped benchmark numbers, fabricated API headers, or invented grace periods. **TraceCheck AI** audits every claim against ground-truth text using a 3-state verdict taxonomy:

- **Supported (Emerald)** — Explicitly backed by the Trusted Source Text.
- **Unverified / Extrapolated (Amber)** — Extends beyond what the source text states.
- **Hallucinated / Contradicted (Rose)** — Directly contradicts or fabricates source facts.

---

## How Adaption Powers TraceCheck AI

```text
Adaptive Data (Hallucination-Mitigated Dataset Generation + Reasoning Traces)
    └──► Claim Decomposition & Verbatim Evidence Grounding
            └──► Adaption Self-Improving Inference API (qwen3.5-397b)
```

- **SDK Integration**: Uses `adaption>=0.16.0` via `client.responses.create(model="qwen3.5-397b", instructions=..., input=...)` and `response.output_text`.
- **Tab 1 — Claim & Hallucination Auditor**:
  - 3 built-in tricky **Preset Test Cases** (**ML Research Abstract Audit**, **API Documentation Audit**, **Financial Clause Audit**) plus **Custom Input** with `.txt` / `.pdf` upload via `pypdf`.
  - Side-by-side **Trusted Source Text** and **AI Response to Audit** editors.
  - 3 Audit Modes: **Strict Fact-Check**, **Sentence-by-Sentence Breakdown**, and **Safe Rewrite Only**.
  - Outputs: **Overall Grounding Score (0–100%)**, **Claim-by-Claim Audit** (color-coded verdict cards or table with exact evidence quotes), and **Verified Grounded Rewrite**.
- **Tab 2 — Adaption Pipeline & Architecture**:
  - Explains the Adaptive Data + Self-Improving Inference pipeline and automatically renders screenshots placed in `assets/`.
- **Live Sidebar API Key Settings**:
  - Loads `ADAPTION_API_KEY` via `load_dotenv(override=True)` with fallback to `st.secrets.get("ADAPTION_API_KEY")`, stripping whitespace and surrounding quotes.
  - Includes a collapsible sidebar **API Key Settings** panel to paste and test a `pt_live_...` key directly in the browser.

---

## Project Structure

```text
locallens-ai/
├── .streamlit/
│   └── config.toml          # Dark Slate & Electric Indigo Streamlit theme
├── assets/
│   └── .gitkeep             # Drop .png/.jpg screenshots here for Tab 2 gallery
├── src/
│   ├── __init__.py
│   ├── document_utils.py    # .txt / .pdf extraction (pypdf) & assets/ scanner
│   ├── llm_service.py       # API key resolution, Adaption SDK & audit parser
│   └── presets.py           # 3 preset audit cases with subtle hallucinations
├── .env                     # Local ADAPTION_API_KEY (ignored by .gitignore)
├── .gitignore
├── app.py                   # TraceCheck AI Streamlit application
├── README.md
└── requirements.txt
```

---

## Local Setup

1. **Create and activate a virtual environment:**

   **Windows (PowerShell):**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

   **macOS / Linux:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure your Adaption API key:**
   Ensure `.env` contains (without quotes or trailing spaces):
   ```env
   ADAPTION_API_KEY=pt_live_your_key_here
   ```
   *(You can also paste and test a key live inside the sidebar **API Key Settings** panel.)*

4. **Run the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

---

## Streamlit Community Cloud Deployment

1. Push the repository to GitHub (`.env` remains excluded by `.gitignore`).
2. Set `app.py` as the entrypoint.
3. In **App Settings → Secrets**, add:
   ```toml
   ADAPTION_API_KEY = "pt_live_your_key_here"
   ```
