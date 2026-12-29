"""Three-agent RAG pipeline: Retrieval -> Reasoning -> Final Response."""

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
        max_tokens=500,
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
                    "- In KEY FACTS, cite the exact filename from [Source: <filename> | ...] "
                    "(for example: [sample_doc.md]), never a section title.\n\n"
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
    return (response.choices[0].message.content or "").strip()


def response_agent(user_query: str, reasoning_output: str) -> str:
    """Agent 3: Generate a grounded final answer strictly from Agent 2's verified reasoning."""
    response = client.chat.completions.create(
        model=RESPONDER_MODEL,
        temperature=0.2,
        max_tokens=600,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a technical response writer. Write a clear, concise, grounded answer "
                    "to the user's question using ONLY the verified reasoning below.\n"
                    "- If the user just sent a greeting (e.g. 'hey', 'hi', 'hello') or small talk, "
                    "reply with a brief, friendly greeting and invite them to ask a question about "
                    "the indexed documents—do NOT dump document summaries.\n"
                    "- If SUFFICIENT is NO (and it is not a greeting), clearly state that the indexed "
                    "documents do not contain enough information to answer the question.\n"
                    "- Include inline filename citations like [sample_doc.md] from KEY FACTS where applicable.\n"
                    "- Never guess or hallucinate."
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
    return (response.choices[0].message.content or "").strip()
