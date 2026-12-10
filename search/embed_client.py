"""Pluggable query-time embedding and reranking adapters with lazy imports.

FTS5-only users need zero ML packages; optional providers are imported only when
explicitly instantiated.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import Any, Sequence


class EmbedClient(ABC):
    """Abstract interface for query/document text embedding."""

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """Return a dense float vector for a single search query."""

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Return dense float vectors for a batch of documents."""
        return [self.embed_query(t) for t in texts]


class SentenceTransformersEmbedClient(EmbedClient):
    """Local sentence-transformers adapter (lazy-imports sentence_transformers)."""

    def __init__(
        self,
        model: str,
        *,
        device: str | None = None,
        query_prefix: str = "",
        prompt_name: str | None = None,
        normalize_embeddings: bool = True,
        trust_remote_code: bool = False,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is not installed. "
                "Install it with `pip install 'dutch-law-data[embed]'`."
            ) from exc

        self.model_name = model
        self.query_prefix = query_prefix
        self.prompt_name = prompt_name
        self.normalize_embeddings = normalize_embeddings
        self._model = SentenceTransformer(
            model,
            device=device,
            trust_remote_code=trust_remote_code,
        )

    def embed_query(self, text: str) -> list[float]:
        payload = f"{self.query_prefix}{text}" if self.query_prefix else text
        kwargs: dict[str, Any] = {"normalize_embeddings": self.normalize_embeddings}
        if self.prompt_name:
            kwargs["prompt_name"] = self.prompt_name
        vec = self._model.encode(payload, **kwargs)
        return [float(x) for x in vec.tolist()]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vecs = self._model.encode(
            list(texts),
            normalize_embeddings=self.normalize_embeddings,
        )
        return [[float(x) for x in row] for row in vecs.tolist()]


def _post_json(
    url: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 60.0,
) -> dict[str, Any]:
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=req_headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"Embedding HTTP {exc.code} from {url}: {body}") from exc


class OllamaEmbedClient(EmbedClient):
    """Stdlib HTTP adapter for local or remote Ollama `/api/embed`."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str | None = None,
        timeout: float = 60.0,
        query_prefix: str = "",
    ) -> None:
        self.model = model
        self.base_url = (base_url or os.environ.get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
        self.timeout = timeout
        self.query_prefix = query_prefix

    def embed_query(self, text: str) -> list[float]:
        payload = f"{self.query_prefix}{text}" if self.query_prefix else text
        resp = _post_json(
            f"{self.base_url}/api/embed",
            {"model": self.model, "input": payload},
            timeout=self.timeout,
        )
        embeddings = resp.get("embeddings")
        if embeddings and isinstance(embeddings, list):
            return [float(x) for x in embeddings[0]]
        if "embedding" in resp:
            return [float(x) for x in resp["embedding"]]
        raise RuntimeError(f"Unexpected Ollama embed response keys: {sorted(resp.keys())}")

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        resp = _post_json(
            f"{self.base_url}/api/embed",
            {"model": self.model, "input": list(texts)},
            timeout=self.timeout,
        )
        embeddings = resp.get("embeddings")
        if not embeddings:
            raise RuntimeError(f"Unexpected Ollama embed response keys: {sorted(resp.keys())}")
        return [[float(x) for x in vec] for vec in embeddings]


class OpenAIEmbedClient(EmbedClient):
    """Stdlib HTTP adapter for OpenAI or OpenAI-compatible `/v1/embeddings` endpoints."""

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        dimensions: int | None = None,
        timeout: float = 60.0,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY") or ""
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.dimensions = dimensions
        self.timeout = timeout

    def _call(self, inp: str | list[str]) -> list[list[float]]:
        headers: dict[str, str] = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload: dict[str, Any] = {"model": self.model, "input": inp}
        if self.dimensions is not None:
            payload["dimensions"] = self.dimensions
        resp = _post_json(
            f"{self.base_url}/embeddings",
            payload,
            headers=headers,
            timeout=self.timeout,
        )
        rows = sorted(resp.get("data", []), key=lambda item: item.get("index", 0))
        return [[float(x) for x in item["embedding"]] for item in rows]

    def embed_query(self, text: str) -> list[float]:
        return self._call(text)[0]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._call(list(texts))


class VoyageEmbedClient(EmbedClient):
    """Stdlib HTTP adapter for Voyage AI `/v1/embeddings` (including voyage-law-2 / voyage-3)."""

    def __init__(
        self,
        model: str = "voyage-3.5",
        *,
        api_key: str | None = None,
        base_url: str = "https://api.voyageai.com/v1",
        timeout: float = 60.0,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("VOYAGE_API_KEY") or ""
        if not self.api_key:
            raise ValueError("VOYAGE_API_KEY is required for the voyage embedder.")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _call(self, texts: list[str], input_type: str) -> list[list[float]]:
        resp = _post_json(
            f"{self.base_url}/embeddings",
            {"model": self.model, "input": texts, "input_type": input_type},
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=self.timeout,
        )
        rows = sorted(resp.get("data", []), key=lambda item: item.get("index", 0))
        return [[float(x) for x in item["embedding"]] for item in rows]

    def embed_query(self, text: str) -> list[float]:
        return self._call([text], input_type="query")[0]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._call(list(texts), input_type="document")


class Reranker(ABC):
    """Optional second-stage reranker for top search candidates."""

    @abstractmethod
    def rerank(self, query: str, results: list[dict[str, Any]], *, top_k: int) -> list[dict[str, Any]]:
        """Return results reordered by relevance score."""


class CrossEncoderReranker(Reranker):
    """Lazy-imported sentence-transformers CrossEncoder reranker."""

    def __init__(self, model: str, *, device: str | None = None) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ImportError(
                "CrossEncoder reranking requires sentence-transformers. "
                "Install it with `pip install 'dutch-law-data[embed]'`."
            ) from exc
        self._model = CrossEncoder(model, device=device)

    def rerank(self, query: str, results: list[dict[str, Any]], *, top_k: int) -> list[dict[str, Any]]:
        if not results:
            return []
        pairs = [(query, r.get("text") or r.get("raw_text") or "") for r in results]
        scores = self._model.predict(pairs)
        ranked = []
        for item, score in zip(results, scores):
            updated = dict(item)
            updated["rerank_score"] = float(score)
            ranked.append(updated)
        ranked.sort(key=lambda x: x["rerank_score"], reverse=True)
        return ranked[:top_k]


def create_embedder(
    provider: str = "none",
    *,
    model: str | None = None,
    **kwargs: Any,
) -> EmbedClient | None:
    """Create a query-time embedder adapter or None for FTS5-only mode."""
    p = (provider or "none").strip().lower()
    if p in {"", "none"}:
        return None
    if p in {"sentence-transformers", "sentence_transformers", "st", "local"}:
        if not model:
            raise ValueError("model is required for sentence-transformers embedder")
        return SentenceTransformersEmbedClient(model=model, **kwargs)
    if p == "ollama":
        if not model:
            raise ValueError("model is required for ollama embedder")
        return OllamaEmbedClient(model=model, **kwargs)
    if p == "openai":
        return OpenAIEmbedClient(model=model or "text-embedding-3-small", **kwargs)
    if p == "voyage":
        return VoyageEmbedClient(model=model or "voyage-3.5", **kwargs)
    raise ValueError(
        f"Unknown embedder provider {provider!r}. "
        "Choose one of: none, sentence-transformers, ollama, openai, voyage."
    )


def create_reranker(
    provider: str = "none",
    *,
    model: str | None = None,
    **kwargs: Any,
) -> Reranker | None:
    """Create an optional reranker or None."""
    p = (provider or "none").strip().lower()
    if p in {"", "none"}:
        return None
    if p in {"cross-encoder", "cross_encoder"}:
        if not model:
            raise ValueError("model is required for cross-encoder reranker")
        return CrossEncoderReranker(model=model, **kwargs)
    raise ValueError(f"Unknown reranker provider {provider!r}. Choose one of: none, cross-encoder.")
