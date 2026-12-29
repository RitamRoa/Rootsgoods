"""Streamlit UI for the 3-Agent Local Multi-Agentic RAG application."""

from pathlib import Path
import time
import chromadb
from openai import APIConnectionError, APITimeoutError
import streamlit as st

from agents import reasoning_agent, response_agent, retrieval_agent
from config import (
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBED_MODEL,
    LLM_BASE_URL,
    REASONER_MODEL,
    RESPONDER_MODEL,
    RETRIEVER_MODEL,
)

st.set_page_config(
    page_title="RootsGoods // 3-Agent Local RAG",
    page_icon="▪",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Minimalist, high-contrast black-and-white industrial theme
st.markdown(
    """
    <style>
    :root {
        --bg: #0a0a0a;
        --surface: #121212;
        --border: #2e2e2e;
        --text: #f5f5f5;
        --muted: #a0a0a0;
        --accent: #ffffff;
    }
    .stApp {
        background-color: var(--bg);
        color: var(--text);
        font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }
    section[data-testid="stSidebar"] {
        background-color: #050505;
        border-right: 1px solid var(--border);
    }
    h1, h2, h3 {
        font-family: "JetBrains Mono", "Fira Code", monospace;
        letter-spacing: -0.02em;
        color: var(--accent);
    }
    .mono-badge {
        display: inline-block;
        font-family: "JetBrains Mono", "Fira Code", monospace;
        font-size: 0.78rem;
        padding: 2px 8px;
        border: 1px solid #444;
        background: #161616;
        color: #ffffff;
        margin-bottom: 6px;
    }
    .agent-card {
        border: 1px solid var(--border);
        background: var(--surface);
        padding: 12px 14px;
        margin-bottom: 10px;
        font-family: "JetBrains Mono", "Fira Code", monospace;
        font-size: 0.82rem;
    }
    .latency-bar {
        font-family: "JetBrains Mono", "Fira Code", monospace;
        font-size: 0.8rem;
        color: var(--muted);
        border-top: 1px solid var(--border);
        padding-top: 8px;
        margin-top: 10px;
    }
    div[data-testid="stStatusWidget"] {
        border: 1px solid var(--border);
        background-color: var(--surface);
        border-radius: 0px;
    }
    div[data-testid="stChatMessage"] {
        border: 1px solid var(--border);
        background-color: #0f0f0f;
        border-radius: 0px;
        padding: 12px 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_chroma_collection():
    """Return the persistent ChromaDB collection, or (None, error_message) if unavailable."""
    db_path = Path(CHROMA_DIR)
    if not db_path.exists():
        return None, (
            f"Vector store directory `{CHROMA_DIR}` does not exist yet. "
            "Run `python ingest.py` first to index `./data`."
        )
    try:
        chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
        collection = chroma_client.get_collection(name=COLLECTION_NAME)
        if collection.count() == 0:
            return None, (
                f"Collection `{COLLECTION_NAME}` is empty. "
                "Add documents to `./data` and run `python ingest.py`."
            )
        return collection, None
    except Exception as exc:
        return None, (
            f"Could not open collection `{COLLECTION_NAME}` in `{CHROMA_DIR}` ({exc}). "
            "Run `python ingest.py` to build the index."
        )


# --- Sidebar ---
with st.sidebar:
    st.markdown("### SYSTEM // AGENTS")
    st.markdown(
        f"""
        <div class="agent-card">
            <strong>AGENT 1 · RETRIEVAL</strong><br/>
            <code>{RETRIEVER_MODEL}</code>
        </div>
        <div class="agent-card">
            <strong>AGENT 2 · REASONING</strong><br/>
            <code>{REASONER_MODEL}</code>
        </div>
        <div class="agent-card">
            <strong>AGENT 3 · RESPONSE</strong><br/>
            <code>{RESPONDER_MODEL}</code>
        </div>
        <div class="agent-card">
            <strong>EMBEDDINGS</strong><br/>
            <code>{EMBED_MODEL}</code>
        </div>
        """,
        unsafe_allow_html=True,
    )

    top_k = st.slider("Top-K Chunks", min_value=2, max_value=6, value=4, step=1)

    st.divider()
    st.markdown("### VECTOR STORE")
    collection, db_error = get_chroma_collection()
    if collection is not None:
        st.caption(f"Status: READY ({collection.count()} chunks)")
    else:
        st.warning("Index missing. Run `python ingest.py`.")

    st.divider()
    st.markdown("### INFERENCE BACKEND")
    st.caption(f"Active URL: `{LLM_BASE_URL}`")
    st.info(
        "To swap to **Ollama**, set `LLM_BASE_URL=http://localhost:11434/v1` "
        "(and update model IDs in `config.py` or `.env`)."
    )

    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# --- Main Header ---
st.markdown('<div class="mono-badge">LOCAL MULTI-AGENT RAG // 3-STAGE PIPELINE</div>', unsafe_allow_html=True)
st.title("RootsGoods Knowledge Engine")
st.caption("Retrieval (Llama 3.2 1B) → Reasoning (Qwen2.5 3B) → Grounded Synthesis (Phi 3.5 Mini)")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("latency"):
            st.markdown(
                f'<div class="latency-bar">Total Pipeline Latency: {msg["latency"]:.2f}s</div>',
                unsafe_allow_html=True,
            )

user_query = st.chat_input("Ask a question about the indexed documents...")

if user_query:
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        if db_error or collection is None:
            st.error(db_error or "Vector store unavailable.")
            st.stop()

        pipeline_start = time.perf_counter()

        try:
            # --- Agent 1: Retrieval ---
            with st.status(f"Agent 1 · Retrieval ({RETRIEVER_MODEL})", expanded=True) as status_1:
                t0 = time.perf_counter()
                retrieval_res = retrieval_agent(user_query, collection, top_k=top_k)
                lat_1 = time.perf_counter() - t0

                st.markdown(f"**Model:** `{retrieval_res['model']}` | **Latency:** `{lat_1:.2f}s`")
                st.markdown(f"**Rewritten Query:** `{retrieval_res['rewritten_query']}`")

                chunks = retrieval_res["chunks"]
                with st.expander(f"Retrieved Chunks ({len(chunks)})", expanded=False):
                    for idx, chunk in enumerate(chunks, start=1):
                        dist = chunk.get("distance")
                        dist_str = f"{dist:.4f}" if dist is not None else "n/a"
                        st.markdown(
                            f"**#{idx} · `{chunk['source']}` (chunk {chunk['chunk_index']}, cosine dist: {dist_str})**"
                        )
                        st.text(chunk["text"])

                status_1.update(
                    label=f"Agent 1 · Retrieval ({RETRIEVER_MODEL}) — {lat_1:.2f}s",
                    state="complete",
                    expanded=False,
                )

            # --- Agent 2: Reasoning ---
            with st.status(f"Agent 2 · Reasoning ({REASONER_MODEL})", expanded=True) as status_2:
                t0 = time.perf_counter()
                reasoning_output = reasoning_agent(user_query, chunks)
                lat_2 = time.perf_counter() - t0

                st.markdown(f"**Model:** `{REASONER_MODEL}` | **Latency:** `{lat_2:.2f}s`")
                st.code(reasoning_output, language="text")

                status_2.update(
                    label=f"Agent 2 · Reasoning ({REASONER_MODEL}) — {lat_2:.2f}s",
                    state="complete",
                    expanded=True,
                )

            # --- Agent 3: Final Response ---
            with st.status(f"Agent 3 · Synthesis ({RESPONDER_MODEL})", expanded=True) as status_3:
                t0 = time.perf_counter()
                final_answer = response_agent(user_query, reasoning_output)
                lat_3 = time.perf_counter() - t0

                st.markdown(f"**Model:** `{RESPONDER_MODEL}` | **Latency:** `{lat_3:.2f}s`")
                st.write("Synthesized grounded response from verified facts.")

                status_3.update(
                    label=f"Agent 3 · Synthesis ({RESPONDER_MODEL}) — {lat_3:.2f}s",
                    state="complete",
                    expanded=False,
                )

            total_latency = time.perf_counter() - pipeline_start

            st.markdown(final_answer)
            st.markdown(
                f'<div class="latency-bar">'
                f'Total Pipeline Latency: {total_latency:.2f}s '
                f'(Agent 1: {lat_1:.2f}s · Agent 2: {lat_2:.2f}s · Agent 3: {lat_3:.2f}s)'
                f"</div>",
                unsafe_allow_html=True,
            )

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": final_answer,
                    "latency": total_latency,
                }
            )

        except (APIConnectionError, APITimeoutError):
            st.error(
                f"Cannot reach local LLM server at `{LLM_BASE_URL}`. "
                "Start LM Studio's Local Server (or Ollama) and ensure all required models are loaded."
            )
        except Exception as exc:
            st.error(f"Pipeline error: {exc}")
