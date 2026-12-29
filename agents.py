"""Three-agent RAG pipeline: Retrieval -> Reasoning -> Final Response."""

import re
from typing import Any

from config import (
    EMBED_MODEL,
    REASONER_MODEL,
    RESPONDER_MODEL,
    RETRIEVER_MODEL,
    client,
)


def retrieval_agent(user_query: str, collection: Any, top_k: int = 4) -> dict[str, Any]:
    """Agent 1: Rewrite user query for semantic search, embed it, and query ChromaDB."""
    rewrite_response = client.chat.completions.create(
        model=RETRIEVER_MODEL,
        temperature=0.1,
        max_tokens=100,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a search query optimizer. Rewrite the user's question into a concise, "
                    "keyword-rich semantic search query. Preserve the user's exact topic and intent—do "
                    "not invent topics if the input is just a greeting or vague. Output ONLY the "
                    "rewritten query with no quotes, labels, or explanation."
                ),
            },
            {"role": "user", "content": user_query},
        ],
    )
    rewritten_query = (rewrite_response.choices[0].message.content or user_query).strip()
    if not rewritten_query:
        rewritten_query = user_query

    embed_response = client.embeddings.create(
        model=EMBED_MODEL,
        input=rewritten_query,
    )
    query_embedding = embed_response.data[0].embedding

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    docs = (results.get("documents") or [[]])[0]
    metas = (results.get("metadatas") or [[]])[0]
    distances = (results.get("distances") or [[]])[0]

    chunks: list[dict[str, Any]] = []
    for doc, meta, dist in zip(docs, metas, distances):
        meta = meta or {}
        chunks.append(
            {
                "text": doc,
                "source": meta.get("source", "unknown"),
                "chunk_index": meta.get("chunk_index", 0),
                "distance": float(dist) if dist is not None else None,
            }
        )

    return {
        "model": RETRIEVER_MODEL,
        "rewritten_query": rewritten_query,
        "chunks": chunks,
    }


def _clean_citations(text: str) -> str:
    """Normalize citations to '[filename]' and truncate any quantized-model repetition loops."""
    text = re.sub(r"\[Source:\s*([^|\]]+?)\s*\|\s*Chunk\s*\d+\s*\]", r"[\1]", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*\|\s*Chunk\s*\d+", "", text, flags=re.IGNORECASE)

    # Guard against quantized model degeneration (e.g. 'worksh0000000000...')
    match = re.search(r"(.)\1{11,}", text)
    if match:
        prefix = text[: match.start()].rstrip()
        last_period = max(prefix.rfind("."), prefix.rfind("!"), prefix.rfind("?"))
        text = prefix[: last_period + 1] if last_period > 20 else prefix

    return text.strip()


def reasoning_agent(user_query: str, chunks: list[dict[str, Any]]) -> str:
    """Agent 2: Grade chunk relevance and extract structured, cited facts."""
    if not chunks:
        return (
            "SUFFICIENT: NO\n"
            "KEY FACTS:\n"
            "- None (no chunks retrieved).\n"
            "REASONING:\n"
            "No relevant context was returned from the vector store."
        )

    formatted_context = "\n\n".join(
        f"[Source: {c['source']} | Chunk {c['chunk_index']}]\n{c['text']}"
        for c in chunks
    )

    response = client.chat.completions.create(
        model=REASONER_MODEL,
        temperature=0.1,
        frequency_penalty=0.3,
        max_tokens=450,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a strict evidence-grading agent. Evaluate whether the user's input is a "
                    "real question about the documents AND whether the provided context chunks directly "
                    "answer that specific question.\n\n"
                    "Rules:\n"
                    "- If the user's input is just a greeting (e.g. 'hey', 'hi', 'hello'), small talk, "
                    "or unrelated to the chunks, you MUST output SUFFICIENT: NO.\n"
                    "- In KEY FACTS, write 3-5 descriptive bullet points capturing all relevant details "
                    "(what the feature/product is, how it works, numbers, languages, and context) and "
                    "cite ONLY the exact filename like [sample_doc.md] or [rootsgoods_blog.pdf].\n"
                    "- Never put '| Chunk' or section titles in citations.\n\n"
                    "You MUST reply using this exact format and nothing else:\n"
                    "SUFFICIENT: YES or NO\n"
                    "KEY FACTS:\n"
                    "- <fact> [<exact filename>]\n"
                    "REASONING:\n"
                    "<brief 2-3 sentence synthesis>\n\n"
                    "Do not invent facts outside the provided chunks."
                ),
            },
            {
                "role": "user",
                "content": f"Question: {user_query}\n\nRetrieved Context:\n{formatted_context}",
            },
        ],
    )
    raw = (response.choices[0].message.content or "").strip()
    return _clean_citations(raw)


def response_agent(user_query: str, reasoning_output: str) -> str:
    """Agent 3: Generate a grounded final answer strictly from Agent 2's verified reasoning."""
    response = client.chat.completions.create(
        model=RESPONDER_MODEL,
        temperature=0.1,
        frequency_penalty=0.4,
        presence_penalty=0.2,
        max_tokens=380,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a knowledgeable, clear technical assistant. Write a descriptive, "
                    "well-structured answer strictly from the verified reasoning below.\n"
                    "- If the user only sent a greeting (e.g. 'hey', 'hi', 'hello'), reply with a "
                    "one-line greeting inviting a question about the RootsGoods documents.\n"
                    "- If SUFFICIENT is NO (and it is not a greeting), state clearly that the indexed "
                    "documents do not contain enough information to answer the question.\n"
                    "- Otherwise, provide a complete, descriptive explanation (a clear summary sentence "
                    "followed by helpful details or bullet points when appropriate) covering what the "
                    "product/feature does and all relevant specifics—never give a bare 3-word list.\n"
                    "- Cite sources inline as plain bracketed filenames like [rootsgoods_blog.pdf] or "
                    "[sample_doc.md]. Never use markdown links like [here](...), never mention 'Chunk', "
                    "and never add meta-notes like '(Note: ...)' or 'Feel free to ask...'."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"User Question: {user_query}\n\n"
                    f"Verified Reasoning:\n{reasoning_output}"
                ),
            },
        ],
    )
    raw = (response.choices[0].message.content or "").strip()
    return _clean_citations(raw)
