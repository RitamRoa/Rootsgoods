"""Shared configuration, OpenAI-compatible client, and model constants."""

import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# OpenAI-compatible local server endpoint (LM Studio by default; swap to Ollama via env var)
LLM_BASE_URL: str = os.getenv("LLM_BASE_URL", "http://localhost:1234/v1")
LLM_API_KEY: str = os.getenv("LLM_API_KEY", "lm-studio")

# Model identifiers (update these to match exact loaded model IDs in LM Studio / Ollama)
EMBED_MODEL: str = os.getenv("EMBED_MODEL", "text-embedding-nomic-embed-text-v1.5@q4_k_s")
RETRIEVER_MODEL: str = os.getenv("RETRIEVER_MODEL", "llama-3.2-1b-instruct")
REASONER_MODEL: str = os.getenv("REASONER_MODEL", "qwen2.5-vl-3b-instruct")
RESPONDER_MODEL: str = os.getenv("RESPONDER_MODEL", "phi-3.5-mini-instruct")

# Local persistent ChromaDB settings
CHROMA_DIR: str = os.getenv("CHROMA_DIR", "./chroma_db")
COLLECTION_NAME: str = os.getenv("COLLECTION_NAME", "rootsgoods_docs")

# Shared OpenAI SDK client pointed at the local inference server
client = OpenAI(
    base_url=LLM_BASE_URL,
    api_key=LLM_API_KEY,
    timeout=120.0,
)
