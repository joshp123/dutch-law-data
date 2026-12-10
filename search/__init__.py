"""Local SQLite FTS5 and optional USearch hybrid search for dutch-law-data."""

from .embed_client import (
    CrossEncoderReranker,
    EmbedClient,
    OllamaEmbedClient,
    OpenAIEmbedClient,
    Reranker,
    SentenceTransformersEmbedClient,
    VoyageEmbedClient,
    create_embedder,
    create_reranker,
)
from .store import LegalSearchStore

__all__ = [
    "CrossEncoderReranker",
    "EmbedClient",
    "LegalSearchStore",
    "OllamaEmbedClient",
    "OpenAIEmbedClient",
    "Reranker",
    "SentenceTransformersEmbedClient",
    "VoyageEmbedClient",
    "create_embedder",
    "create_reranker",
]
