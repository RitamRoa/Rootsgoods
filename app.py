"""Streamlit UI for the 3-Agent Local Multi-Agentic RAG application (Neubrutalism)."""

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

# Neubrutalism Design System (from DESIGN(1).md)
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;700&display=swap');

    :root {
        --bg: #E6E1D6;
        --surface: #EFECE4;
        --primary: #FFEB3B;
        --secondary: #FF5252;
        --tertiary: #2196F3;
        --ink: #000000;
    }

    html, body, .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stAppViewContainer"] > .main,
    [data-testid="stMain"],
    [data-testid="stHeader"],
    [data-testid="stBottom"],
    [data-testid="stBottom"] > div {
        background-color: var(--bg) !important;
        color: var(--ink) !important;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
    }

    section[data-testid="stSidebar"] {
        background-color: #DED8CB !important;
        border-right: 3px solid var(--ink) !important;
    }

    h1, h2, h3 {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
        font-weight: 700 !important;
        letter-spacing: -0.02em;
        color: var(--ink) !important;
    }

    .nb-title {
        font-size: clamp(2.1rem, 4vw, 3.2rem);
        font-weight: 800;
        line-height: 1.05;
        letter-spacing: -0.03em;
        color: var(--ink);
        margin: 6px 0 6px 0;
    }

    .nb-badge {
        display: inline-block;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        padding: 4px 10px;
        background: var(--primary);
        color: var(--ink);
        border: 2px solid var(--ink);
        box-shadow: 3px 3px 0px var(--ink);
        margin-bottom: 6px;
    }

    .nb-subtitle {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.86rem;
        color: #2B2924;
        margin-bottom: 16px;
    }

    /* Sidebar Agent Cards */
    .agent-card {
        border: 3px solid var(--ink);
        background: var(--surface);
        padding: 10px 12px;
        margin-bottom: 10px;
        border-radius: 0px;
        box-shadow: 4px 4px 0px var(--ink);
        font-size: 0.82rem;
        color: var(--ink);
    }
    .agent-card.a1 { background: #F3ECA8; }
    .agent-card.a2 { background: #D4E6F5; }
    .agent-card.a3 { background: #F6D7D7; }
    .agent-card.embed { background: var(--surface); }
    .agent-card code {
        font-family: 'JetBrains Mono', monospace;
        color: var(--ink);
        background: var(--primary);
        border: 1px solid var(--ink);
        padding: 1px 5px;
        font-size: 0.75rem;
        font-weight: 700;
    }

    /* Live Pipeline Progress HUD (asymmetric grid, flat colors, hard shadows) */
    .pipeline-hud {
        background: var(--surface);
        border: 3px solid var(--ink);
        box-shadow: 4px 4px 0px var(--ink);
        padding: 14px 16px;
        margin: 8px 0 14px 0;
        border-radius: 0px;
    }
    .hud-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.8rem;
        font-weight: 700;
        text-transform: uppercase;
        color: var(--ink);
        margin-bottom: 8px;
    }
    .hud-bar-track {
        width: 100%;
        height: 14px;
        background: var(--bg);
        border: 2px solid var(--ink);
        margin-bottom: 12px;
    }
    .hud-bar-fill {
        height: 100%;
        background: var(--tertiary);
        transition: width 0.25s ease-out;
    }
    .hud-bar-fill.complete {
        background: var(--primary);
    }
    .hud-steps {
        display: grid;
        grid-template-columns: 1.15fr 1fr 1.15fr;
        gap: 10px;
    }
    @media (max-width: 768px) {
        .hud-steps {
            grid-template-columns: 1fr;
        }
    }
    .hud-step {
        background: var(--bg);
        border: 2px solid var(--ink);
        padding: 10px 12px;
        font-size: 0.78rem;
    }
    .hud-step.waiting {
        opacity: 0.55;
        border-style: dashed;
    }
    .hud-step.active {
        background: var(--primary);
        border: 3px solid var(--ink);
        box-shadow: 3px 3px 0px var(--ink);
    }
    .hud-step.done {
        background: var(--surface);
        border: 3px solid var(--ink);
        box-shadow: 3px 3px 0px var(--ink);
    }
    .hud-step-title {
        font-weight: 700;
        font-size: 0.9rem;
        text-transform: uppercase;
        color: var(--ink);
    }
    .hud-step-meta {
        font-family: 'JetBrains Mono', monospace;
        color: #2B2924;
        font-size: 0.72rem;
        margin-top: 3px;
    }
    .stamp {
        display: inline-block;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.68rem;
        font-weight: 700;
        padding: 2px 6px;
        text-transform: uppercase;
        margin-left: 6px;
        border: 2px solid var(--ink);
    }
    .stamp-active { background: var(--secondary); color: #FFFFFF; }
    .stamp-done { background: var(--tertiary); color: #FFFFFF; }
    .stamp-yes { background: var(--primary); color: var(--ink); }
    .stamp-no { background: var(--secondary); color: #FFFFFF; }
    .stamp-wait { background: var(--surface); color: var(--ink); }

    /* Answer & Scrollable Containers */
    .answer-card-wrap {
        background: #F6F3EA;
        border: 3px solid var(--ink);
        border-left: 8px solid var(--primary);
        box-shadow: 6px 6px 0px var(--ink);
        padding: 16px 20px;
        margin-top: 14px;
        border-radius: 0px;
    }
    .answer-label {
        display: inline-block;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        background: var(--primary);
        color: var(--ink);
        border: 2px solid var(--ink);
        padding: 2px 8px;
        margin-bottom: 10px;
    }
    .answer-box {
        color: var(--ink);
        font-size: 1.08rem;
        font-weight: 500;
        line-height: 1.65;
        max-height: 320px;
        overflow-y: auto;
        padding-right: 6px;
    }
    .scroll-panel {
        background: var(--bg);
        border: 2px solid var(--ink);
        padding: 12px 14px;
        max-height: 240px;
        overflow-y: auto;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.82rem;
        line-height: 1.5;
        color: var(--ink);
        white-space: pre-wrap;
    }
    .answer-box::-webkit-scrollbar,
    .scroll-panel::-webkit-scrollbar {
        width: 10px;
        height: 10px;
    }
    .answer-box::-webkit-scrollbar-track,
    .scroll-panel::-webkit-scrollbar-track {
        background: var(--bg);
        border-left: 2px solid var(--ink);
    }
    .answer-box::-webkit-scrollbar-thumb,
    .scroll-panel::-webkit-scrollbar-thumb {
        background: var(--primary);
        border: 2px solid var(--ink);
    }
    .answer-box::-webkit-scrollbar-thumb:hover,
    .scroll-panel::-webkit-scrollbar-thumb:hover {
        background: var(--secondary);
    }

    .latency-bar {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        font-weight: 600;
        color: #2B2924;
        border-top: 2px solid var(--ink);
        padding-top: 8px;
        margin-top: 12px;
    }

    div[data-testid="stStatusWidget"] {
        border: 3px solid var(--ink) !important;
        background-color: var(--surface) !important;
        border-radius: 0px !important;
        box-shadow: 4px 4px 0px var(--ink) !important;
    }
    div[data-testid="stChatMessage"] {
        border: 3px solid var(--ink) !important;
        background-color: var(--surface) !important;
        border-radius: 0px !important;
        padding: 16px 18px !important;
        margin-bottom: 18px !important;
        box-shadow: 4px 4px 0px var(--ink) !important;
        position: relative !important;
        z-index: 1 !important;
    }

    /* Chat Input */
    [data-testid="stChatInput"] {
        background-color: var(--surface) !important;
        border: 3px solid var(--ink) !important;
        border-radius: 0px !important;
        box-shadow: 4px 4px 0px var(--ink) !important;
    }
    [data-testid="stChatInput"] textarea {
        color: var(--ink) !important;
    }

    /* High-contrast Neubrutalist Slider (Top-K Chunks) */
    [data-testid="stSlider"] label,
    [data-testid="stSlider"] p {
        color: var(--ink) !important;
        font-weight: 700 !important;
    }
    [data-testid="stSlider"] [data-baseweb="slider"] > div > div {
        background-color: #B5AEA0 !important;
        border: 2px solid var(--ink) !important;
        height: 8px !important;
    }
    [data-testid="stSlider"] [data-baseweb="slider"] > div > div > div {
        background-color: var(--tertiary) !important;
    }
    [data-testid="stSlider"] [role="slider"] {
        background-color: var(--primary) !important;
        border: 3px solid var(--ink) !important;
        box-shadow: 2px 2px 0px var(--ink) !important;
        width: 18px !important;
        height: 18px !important;
    }
    [data-testid="stSliderThumbValue"] {
        color: var(--ink) !important;
        background-color: var(--primary) !important;
        border: 2px solid var(--ink) !important;
        padding: 1px 6px !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-weight: 700 !important;
        font-size: 0.78rem !important;
    }
    [data-testid="stTickBarMin"],
    [data-testid="stTickBarMax"] {
        color: var(--ink) !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-weight: 700 !important;
        font-size: 0.78rem !important;
    }

    /* Primary Buttons */
    .stButton > button {
        background-color: var(--primary) !important;
        color: var(--ink) !important;
        border: 3px solid var(--ink) !important;
        border-radius: 8px !important;
        box-shadow: 4px 4px 0px var(--ink) !important;
        font-weight: 700 !important;
        padding: 12px 14px !important;
        transition: transform 0.15s ease-out, box-shadow 0.15s ease-out !important;
    }
    .stButton > button:hover {
        background-color: var(--secondary) !important;
        color: #FFFFFF !important;
        box-shadow: 6px 6px 0px var(--ink) !important;
    }
    .stButton > button:active {
        transform: translate(2px, 2px) !important;
        box-shadow: 2px 2px 0px var(--ink) !important;
    }

    @media (prefers-reduced-motion: reduce) {
        .hud-bar-fill, .stButton > button { transition: none !important; }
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


def render_pipeline_hud(
    placeholder,
    progress_pct: int,
    headline: str,
    stage_states: list[dict],
    complete: bool = False,
) -> None:
    """Render/update the live 3-stage pipeline progress HUD in a Streamlit placeholder."""
    fill_cls = "hud-bar-fill complete" if complete else "hud-bar-fill"
    cards_html = []
    for idx, st_info in enumerate(stage_states, start=1):
        state = st_info["state"]
        if state == "active":
            stamp = '<span class="stamp stamp-active">RUNNING</span>'
        elif state == "done":
            stamp = f'<span class="stamp stamp-done">{st_info["latency"]:.2f}s</span>'
        else:
            stamp = '<span class="stamp stamp-wait">QUEUED</span>'

        cards_html.append(
            f'<div class="hud-step {state}">'
            f'<div class="hud-step-title">0{idx} · {st_info["name"]} {stamp}</div>'
            f'<div class="hud-step-meta">{st_info["model"]}</div>'
            f"</div>"
        )

    placeholder.markdown(
        f"""
        <div class="pipeline-hud">
            <div class="hud-header">
                <span>PIPELINE PROGRESS // {headline}</span>
                <span>{progress_pct}%</span>
            </div>
            <div class="hud-bar-track">
                <div class="{fill_cls}" style="width: {progress_pct}%;"></div>
            </div>
            <div class="hud-steps">
                {''.join(cards_html)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def extract_sufficiency_badge(reasoning_text: str) -> tuple[str, str]:
    """Return ('YES'|'NO'|'UNKNOWN', css_class) from Agent 2's structured output."""
    upper = reasoning_text.upper()
    if "SUFFICIENT: YES" in upper:
        return "YES", "stamp-yes"
    if "SUFFICIENT: NO" in upper:
        return "NO", "stamp-no"
    return "UNKNOWN", "stamp-wait"


def _queue_demo_prompt(prompt_text: str) -> None:
    """Callback to queue a quick demo prompt on button click."""
    st.session_state.pending_prompt = prompt_text


# --- Sidebar ---
with st.sidebar:
    st.markdown("### SYSTEM // AGENTS")
    st.markdown(
        f"""
        <div class="agent-card a1">
            <strong>AGENT 1 · RETRIEVAL</strong><br/>
            <code>{RETRIEVER_MODEL}</code>
        </div>
        <div class="agent-card a2">
            <strong>AGENT 2 · REASONING</strong><br/>
            <code>{REASONER_MODEL}</code>
        </div>
        <div class="agent-card a3">
            <strong>AGENT 3 · SYNTHESIS</strong><br/>
            <code>{RESPONDER_MODEL}</code>
        </div>
        <div class="agent-card embed">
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
        st.success(f"INDEX READY · {collection.count()} CHUNKS")
    else:
        st.warning("INDEX MISSING · RUN `python ingest.py`")

    st.divider()
    st.markdown("### INFERENCE BACKEND")
    st.caption(f"Endpoint: `{LLM_BASE_URL}`")
    st.info(
        "Swap to **Ollama** anytime by setting `LLM_BASE_URL=http://localhost:11434/v1` "
        "in `.env` and updating model tags in `config.py`."
    )

    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# --- Main Header ---
st.markdown('<div class="nb-badge">LOCAL MULTI-AGENT RAG // 3-STAGE PIPELINE</div>', unsafe_allow_html=True)
st.markdown('<div class="nb-title">RootsGoods Knowledge Engine</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="nb-subtitle">01 Retrieval (Llama 3.2 1B) &rarr; 02 Reasoning (Qwen2.5 3B) &rarr; 03 Grounded Synthesis (Phi 3.5 Mini)</div>',
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

# Quick demo prompts in 2x2 grid when conversation is empty
if not st.session_state.messages and not st.session_state.pending_prompt:
    st.markdown("**QUICK DEMO PROMPTS:**")
    sample_prompts = [
        "How does FarmGrade grade maize?",
        "What languages does Maize GPT support?",
        "How does StoreSafe reduce grain loss?",
        "What is the refund policy for electronics?",
    ]
    row1 = st.columns(2)
    row2 = st.columns(2)
    for idx, (col, prompt_text) in enumerate(zip(row1 + row2, sample_prompts)):
        col.button(
            prompt_text,
            key=f"demo_btn_{idx}",
            on_click=_queue_demo_prompt,
            args=(prompt_text,),
            use_container_width=True,
        )

# Render prior messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            st.markdown(
                f'<div class="answer-card-wrap">'
                f'<div class="answer-label">FINAL ANSWER</div>'
                f'<div class="answer-box">{msg["content"]}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )
            if msg.get("latency"):
                fallback_summary = f"Total Latency: {msg['latency']:.2f}s"
                summary_text = msg.get("summary_line", fallback_summary)
                st.markdown(
                    f'<div class="latency-bar">{summary_text}</div>',
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(msg["content"])

typed_query = st.chat_input("Ask a question about the indexed RootsGoods documents...")
user_query = typed_query or st.session_state.pending_prompt
st.session_state.pending_prompt = None

if user_query:
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        if db_error or collection is None:
            st.error(db_error or "Vector store unavailable.")
            st.stop()

        pipeline_start = time.perf_counter()
        hud_placeholder = st.empty()

        stages = [
            {"name": "Retrieval", "model": RETRIEVER_MODEL, "state": "active", "latency": 0.0},
            {"name": "Reasoning", "model": REASONER_MODEL, "state": "waiting", "latency": 0.0},
            {"name": "Synthesis", "model": RESPONDER_MODEL, "state": "waiting", "latency": 0.0},
        ]
        render_pipeline_hud(hud_placeholder, 10, "STAGE 1/3 · REWRITING & RETRIEVING", stages)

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
                    with st.container(height=260):
                        for idx, chunk in enumerate(chunks, start=1):
                            dist = chunk.get("distance")
                            dist_str = f"{dist:.4f}" if dist is not None else "n/a"
                            st.markdown(
                                f"**#{idx} · `{chunk['source']}` (chunk {chunk['chunk_index']}, cosine dist: {dist_str})**"
                            )
                            st.markdown(
                                f'<div class="scroll-panel">{chunk["text"]}</div>',
                                unsafe_allow_html=True,
                            )

                status_1.update(
                    label=f"Agent 1 · Retrieval ({RETRIEVER_MODEL}) — {lat_1:.2f}s",
                    state="complete",
                    expanded=False,
                )

            stages[0]["state"] = "done"
            stages[0]["latency"] = lat_1
            stages[1]["state"] = "active"
            render_pipeline_hud(hud_placeholder, 45, "STAGE 2/3 · GRADING EVIDENCE", stages)

            # --- Agent 2: Reasoning ---
            with st.status(f"Agent 2 · Reasoning ({REASONER_MODEL})", expanded=True) as status_2:
                t0 = time.perf_counter()
                reasoning_output = reasoning_agent(user_query, chunks)
                lat_2 = time.perf_counter() - t0

                suff_val, suff_cls = extract_sufficiency_badge(reasoning_output)
                st.markdown(
                    f'**Model:** `{REASONER_MODEL}` | **Latency:** `{lat_2:.2f}s` '
                    f'<span class="stamp {suff_cls}">SUFFICIENT: {suff_val}</span>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<div class="scroll-panel">{reasoning_output}</div>',
                    unsafe_allow_html=True,
                )

                status_2.update(
                    label=f"Agent 2 · Reasoning ({REASONER_MODEL}) — {lat_2:.2f}s [SUFFICIENT: {suff_val}]",
                    state="complete",
                    expanded=False,
                )

            stages[1]["state"] = "done"
            stages[1]["latency"] = lat_2
            stages[2]["state"] = "active"
            render_pipeline_hud(hud_placeholder, 80, "STAGE 3/3 · SYNTHESIZING ANSWER", stages)

            # --- Agent 3: Final Response ---
            with st.status(f"Agent 3 · Synthesis ({RESPONDER_MODEL})", expanded=True) as status_3:
                t0 = time.perf_counter()
                final_answer = response_agent(user_query, reasoning_output)
                lat_3 = time.perf_counter() - t0

                st.markdown(f"**Model:** `{RESPONDER_MODEL}` | **Latency:** `{lat_3:.2f}s`")
                st.write("Synthesized grounded response from Agent 2's verified facts.")

                status_3.update(
                    label=f"Agent 3 · Synthesis ({RESPONDER_MODEL}) — {lat_3:.2f}s",
                    state="complete",
                    expanded=False,
                )

            stages[2]["state"] = "done"
            stages[2]["latency"] = lat_3
            total_latency = time.perf_counter() - pipeline_start
            render_pipeline_hud(
                hud_placeholder,
                100,
                f"COMPLETE · {total_latency:.2f}s TOTAL",
                stages,
                complete=True,
            )

            st.markdown(
                f'<div class="answer-card-wrap">'
                f'<div class="answer-label">FINAL ANSWER</div>'
                f'<div class="answer-box">{final_answer}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )
            summary_line = (
                f"Total Pipeline Latency: {total_latency:.2f}s · "
                f"Agent 1: {lat_1:.2f}s · Agent 2: {lat_2:.2f}s · Agent 3: {lat_3:.2f}s · "
                f"Sufficient: {suff_val}"
            )
            st.markdown(f'<div class="latency-bar">{summary_line}</div>', unsafe_allow_html=True)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": final_answer,
                    "latency": total_latency,
                    "summary_line": summary_line,
                }
            )

        except (APIConnectionError, APITimeoutError):
            render_pipeline_hud(hud_placeholder, 0, "ERROR · SERVER UNREACHABLE", stages)
            st.error(
                f"Cannot reach local LLM server at `{LLM_BASE_URL}`. "
                "Start LM Studio's Local Server (or Ollama) and ensure all required models are available."
            )
        except Exception as exc:
            render_pipeline_hud(hud_placeholder, 0, "ERROR · PIPELINE FAILED", stages)
            st.error(f"Pipeline error: {exc}")
