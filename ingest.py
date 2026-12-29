"""Document ingestion pipeline: loads files from ./data, chunks, embeds, and stores in ChromaDB."""

from pathlib import Path
import sys
import chromadb
from pypdf import PdfReader

from config import CHROMA_DIR, COLLECTION_NAME, EMBED_MODEL, client

DATA_DIR = Path("./data")
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}
CHUNK_SIZE = 700
CHUNK_OVERLAP = 120
EMBED_BATCH_SIZE = 32


def extract_text(file_path: Path) -> str:
    """Extract raw text from a .pdf, .txt, or .md file."""
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages)
    if suffix in {".txt", ".md"}:
        return file_path.read_text(encoding="utf-8", errors="replace")
    return ""


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping character chunks."""
    cleaned = "\n".join(line.rstrip() for line in text.splitlines()).strip()
    if not cleaned:
        return []

    chunks: list[str] = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(cleaned):
        end = start + chunk_size
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(cleaned):
            break
        start += step
    return chunks


def generate_embeddings(texts: list[str]) -> list[list[float]]:
    """Generate embeddings via the configured OpenAI-compatible endpoint in batches."""
    embeddings: list[list[float]] = []
    for i in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[i : i + EMBED_BATCH_SIZE]
        response = client.embeddings.create(model=EMBED_MODEL, input=batch)
        # Preserve input order using index sorting
        ordered = sorted(response.data, key=lambda item: item.index)
        embeddings.extend(item.embedding for item in ordered)
    return embeddings


def ingest() -> None:
    """Read documents from ./data, chunk, embed, and recreate the ChromaDB collection."""
    if not DATA_DIR.exists():
        print(f"Error: Data directory '{DATA_DIR}' does not exist.", file=sys.stderr)
        sys.exit(1)

    files = sorted(
        p for p in DATA_DIR.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not files:
        print(f"No supported files ({', '.join(sorted(SUPPORTED_EXTENSIONS))}) found in '{DATA_DIR}'.")
        sys.exit(1)

    documents: list[str] = []
    metadatas: list[dict[str, str | int]] = []
    ids: list[str] = []

    print(f"Found {len(files)} file(s) in '{DATA_DIR}'. Chunking (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})...")
    for file_path in files:
        source_name = file_path.relative_to(DATA_DIR).as_posix()
        raw_text = extract_text(file_path)
        file_chunks = chunk_text(raw_text)
        print(f"  - {source_name}: {len(file_chunks)} chunk(s)")

        for idx, chunk in enumerate(file_chunks):
            documents.append(chunk)
            metadatas.append({"source": source_name, "chunk_index": idx})
            ids.append(f"{source_name}::chunk_{idx}")

    if not documents:
        print("No extractable text found in the provided documents.", file=sys.stderr)
        sys.exit(1)

    print(f"Generating embeddings for {len(documents)} chunk(s) using '{EMBED_MODEL}'...")
    try:
        embeddings = generate_embeddings(documents)
    except Exception as exc:
        print(
            f"Error connecting to embedding server ({client.base_url}): {exc}\n"
            "Ensure LM Studio (or Ollama) is running with the embedding model loaded.",
            file=sys.stderr,
        )
        sys.exit(1)

    chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
    existing = [col.name for col in chroma_client.list_collections()]
    if COLLECTION_NAME in existing:
        chroma_client.delete_collection(name=COLLECTION_NAME)

    collection = chroma_client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    print(f"Ingested {len(documents)} chunk(s) into '{CHROMA_DIR}' (collection: '{COLLECTION_NAME}').")


if __name__ == "__main__":
    ingest()
