# RootsGoods Local 3-Agent Multi-Agentic RAG

A fully local, 3-agent Retrieval-Augmented Generation (RAG) web application built with **Python**, **LM Studio** (OpenAI-compatible API), **ChromaDB**, and **Streamlit**.

---

## Architecture

```text
User Query
    │
    ▼
┌───────────────────────────────────────────────────────────┐
│ AGENT 1 · Retrieval (llama-3.2-1b-instruct)               │
│  1. Rewrites query into keyword-rich semantic search text │
│  2. Embeds query via text-embedding-nomic-embed-text-v1.5 │
│  3. Queries local ChromaDB (./chroma_db) for Top-K chunks │
└───────────────────────────┬───────────────────────────────┘
                            │ chunks + metadata
                            ▼
┌───────────────────────────────────────────────────────────┐
│ AGENT 2 · Reasoning (qwen2.5-vl-3b-instruct)              │
│  1. Grades chunk sufficiency (SUFFICIENT: YES / NO)       │
│  2. Extracts verified KEY FACTS with [source] citations   │
│  3. Produces brief REASONING synthesis                    │
└───────────────────────────┬───────────────────────────────┘
                            │ structured trace
                            ▼
┌───────────────────────────────────────────────────────────┐
│ AGENT 3 · Final Response (phi-3.5-mini-instruct)          │
│  1. Generates grounded answer strictly from Agent 2 trace │
│  2. Enforces inline citations & anti-hallucination guard  │
└───────────────────────────┴───────────────────────────────┘
```

---

## Setup

### 1. Create a virtual environment & install dependencies

```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Start LM Studio Local Server

1. Open **LM Studio** and load the following models:
   - **Embeddings:** `text-embedding-nomic-embed-text-v1.5` (Nomic Embed Text v1.5 GGUF Q4_K_S)
   - **Agent 1:** `llama-3.2-1b-instruct` (Llama 3.2 1B Instruct Q4_K_M)
   - **Agent 2:** `qwen2.5-vl-3b-instruct` (Qwen2.5 VL 3B Instruct Q4_K_M)
   - **Agent 3:** `phi-3.5-mini-instruct` (Phi 3.5 Mini Instruct Q4_0)
2. Start the **Local Server** on port `1234` (`http://localhost:1234/v1`).
3. Verify the exact model IDs in LM Studio match `config.py` (or override them via environment variables).

> **Swapping to Ollama:**  
> Set `LLM_BASE_URL=http://localhost:11434/v1` (e.g., in `.env` or your shell) and update the model names in `config.py` to your pulled Ollama tags.

---

## Run

### 1. Ingest documents into ChromaDB

Place `.pdf`, `.txt`, or `.md` files inside `./data` (a sample handbook is already included at `data/sample_doc.md`), then run:

```bash
python ingest.py
```

### 2. Launch the Streamlit UI

```bash
streamlit run app.py
```
