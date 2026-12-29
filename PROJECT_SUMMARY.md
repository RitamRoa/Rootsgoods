# RootsGoods 3-Agent Local RAG — Project Summary & How It Works

A 100% local, privacy-preserving 3-agent Retrieval-Augmented Generation (RAG) web application built for **RootsGoods** (`https://rootsgoods.com/en/`). Everything runs locally on your machine using **LM Studio** (OpenAI-compatible API), **ChromaDB**, and **Streamlit**.

---

## 1. What Are "Top-K Chunks"?

When documents are ingested (`ingest.py`), they are too large to feed into a small local LLM all at once. Instead:
1. **Chunking:** Each `.pdf`, `.txt`, and `.md` file in `./data` is split into overlapping pieces of **700 characters** with **120 characters of overlap** (so sentences split across boundaries keep their context).
2. **Embedding:** Each chunk is converted into a numeric vector by `text-embedding-nomic-embed-text-v1.5@q4_k_s` and stored in local **ChromaDB** (`./chroma_db`) using cosine distance.
3. **Top-K Retrieval:** When you ask a question, Agent 1 embeds your rewritten query and asks ChromaDB for the **`K` most similar chunks** (`n_results=top_k`).
   - **Lower `K` (e.g., 2):** Faster, less noise, tighter context—best for simple factual lookups.
   - **Higher `K` (e.g., 5–6):** Pulls more evidence across multiple documents—best for broader or multi-part questions, at the cost of slightly more tokens for Agent 2.

---

## 2. End-to-End Architecture & How It Works

```text
User Query (or Quick Demo Button)
    │
    ▼
┌────────────────────────────────────────────────────────────────────┐
│ AGENT 1 · Retrieval (llama-3.2-1b-instruct)                        │
│  1. Rewrites the user query into a concise semantic search query   │
│     (preserving intent without inventing topics for greetings).    │
│  2. Embeds the rewritten query via nomic-embed-text-v1.5@q4_k_s.   │
│  3. Queries ChromaDB (./chroma_db) for the Top-K closest chunks.   │
└─────────────────────────────────┬──────────────────────────────────┘
                                  │ chunks + source metadata
                                  ▼
┌────────────────────────────────────────────────────────────────────┐
│ AGENT 2 · Reasoning (qwen2.5-vl-3b-instruct)                       │
│  1. Grades whether the query is a real document question and if    │
│     the retrieved chunks actually answer it (SUFFICIENT: YES / NO).│
│  2. Extracts bulleted KEY FACTS citing exact filenames             │
│     (e.g. [sample_doc.md], [farmgrade_product.pdf]).               │
│  3. Writes a brief REASONING synthesis.                            │
└─────────────────────────────────┬──────────────────────────────────┘
                                  │ verified reasoning trace
                                  ▼
┌────────────────────────────────────────────────────────────────────┐
│ AGENT 3 · Final Synthesis (phi-3.5-mini-instruct)                  │
│  1. Writes the final grounded answer strictly from Agent 2's trace.│
│  2. Handles greetings naturally without dumping doc summaries.     │
│  3. Refuses to hallucinate when SUFFICIENT: NO.                    │
└────────────────────────────────────────────────────────────────────┘
```

---

## 3. What We Built (File-by-File)

| File | Purpose |
| :--- | :--- |
| `config.py` | Shared `OpenAI` client pointed at `LLM_BASE_URL` (default `http://localhost:1234/v1`, swappable to Ollama `http://localhost:11434/v1`), plus model IDs, `CHROMA_DIR`, and `COLLECTION_NAME`. |
| `ingest.py` | Reads `.pdf`, `.txt`, and `.md` files from `./data`, chunks text (`700` chars / `120` overlap), generates batched embeddings via LM Studio, and cleanly recreates the persistent ChromaDB collection. |
| `agents.py` | Implements `retrieval_agent`, `reasoning_agent`, and `response_agent` with strict formatting, exact filename citations, repetition-loop guards (`frequency_penalty` / `presence_penalty`), and greeting/anti-hallucination guards. |
| `app.py` | Streamlit UI styled with the **Neubrutalism** system (`DESIGN(1).md`): muted stone-white `#E6E1D6` / `#EFECE4` surfaces, `#000000` `3px` borders, hard `4px 4px 0 #000` shadows, `#FFEB3B` / `#FF5252` / `#2196F3` accents, live 3-stage pipeline progress HUD, scrollable outputs, and 2×2 quick demo prompts. |
| `.streamlit/config.toml` | Forces Streamlit's native theme to match the `#E6E1D6` / `#EFECE4` / `#FFEB3B` Neubrutalism palette. |
| `requirements.txt` | Python dependencies: `openai`, `chromadb`, `pypdf`, `streamlit`, `python-dotenv`. |
| `data/sample_doc.md` | RootsGoods Platform & Operations Handbook (FarmGrade, StoreSafe, Maize GPT, quality & operational guidelines). |
| `data/farmgrade_product.pdf` | Product brief for RootsGoods FarmGrade (`rootsgoods.com/en/products/#farmgrade`). |
| `data/rootsgoods_blog.pdf` | Summary of RootsGoods Blog insights (`rootsgoods.com/en/blog/`). |
| `data/rootsgoods_about.pdf` | About RootsGoods Private Limited (`rootsgoods.com/en/about/` — mission, founders, ecosystem). |

---

## 4. LM Studio & JIT Setup

1. In **LM Studio → Developer (Local Server)**:
   - Enable **Just-In-Time (JIT) Model Loading** and **Auto-Unload** (with **Max Concurrent Loaded Models** set to `1` or `2` to avoid KV-cache OOM).
   - Set **Context Length** to `4096` for `phi-3.5-mini-instruct` (and `qwen2.5-vl-3b-instruct` / `llama-3.2-1b-instruct`) so KV-cache allocation stays lightweight.
   - Start the server on port `1234`.
2. **Ollama Swap:** Set `LLM_BASE_URL=http://localhost:11434/v1` in `.env` and update the model names in `config.py` to your Ollama tags.

---

## 5. How to Run

```powershell
# 1. Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 2. (Re)ingest documents in ./data into ./chroma_db
python ingest.py

# 3. Launch the Streamlit UI
streamlit run app.py
```
