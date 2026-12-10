"""Multilingual embedding model presets and prompt formatting (Dec 2026).

Each preset encodes the exact Hugging Face repository ID or API model name,
licence, context length, default and Matryoshka output dimensions, and
model-specific query/document formatting rules.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

DEFAULT_PRESET = "harrier-0.6b"

DEFAULT_LEGAL_TASK = (
    "Given a Dutch or EU legal search query, retrieve relevant statutory "
    "articles, recitals, or court decision passages that answer the query"
)


@dataclass(frozen=True)
class ModelPreset:
    """Metadata and prompt specification for an embedding model."""

    key: str
    model_id: str
    backend: Literal["local", "api"]
    licence: str
    params: str
    max_tokens: int
    default_dim: int
    matryoshka_dims: tuple[int, ...]
    architecture: str
    query_template: str
    doc_template: str
    default_task: str = DEFAULT_LEGAL_TASK
    api_provider: Literal["voyage", "openai"] | None = None
    shared_space_group: str | None = None
    mteb_multilingual_v2: float | None = None
    trust_remote_code: bool = False
    notes: str = ""

    @property
    def supports_matryoshka(self) -> bool:
        """Whether the model supports truncating embeddings to smaller dims."""
        return len(self.matryoshka_dims) > 1

    @property
    def max_dim(self) -> int:
        """Maximum supported embedding dimension."""
        return max((self.default_dim, *self.matryoshka_dims))


PRESETS: dict[str, ModelPreset] = {
    "harrier-0.6b": ModelPreset(
        key="harrier-0.6b",
        model_id="microsoft/harrier-oss-v1-0.6b",
        backend="local",
        licence="MIT",
        params="0.6B",
        max_tokens=32768,
        default_dim=1024,
        matryoshka_dims=(1024,),
        architecture="decoder-last-token",
        query_template="Instruct: {task}\nQuery: {text}",
        doc_template="{text}",
        mteb_multilingual_v2=69.0,
        notes=(
            "Default open-weights preset. Best quality-per-dollar on single "
            "Spot GPUs and Apple Silicon (MTEB Multilingual v2: 69.0)."
        ),
    ),
    "harrier-27b": ModelPreset(
        key="harrier-27b",
        model_id="microsoft/harrier-oss-v1-27b",
        backend="local",
        licence="MIT",
        params="27B",
        max_tokens=32768,
        default_dim=5376,
        matryoshka_dims=(5376,),
        architecture="decoder-last-token",
        query_template="Instruct: {task}\nQuery: {text}",
        doc_template="{text}",
        mteb_multilingual_v2=74.3,
        notes=(
            "#1 open-weights model on MTEB Multilingual v2 (74.3). Requires "
            "multi-GPU or 80 GB VRAM (e.g. A100/H100); best suited to bwb-current "
            "or targeted subsets rather than all 5B tokens."
        ),
    ),
    "qwen3-0.6b": ModelPreset(
        key="qwen3-0.6b",
        model_id="Qwen/Qwen3-Embedding-0.6B",
        backend="local",
        licence="Apache-2.0",
        params="0.6B",
        max_tokens=32768,
        default_dim=1024,
        matryoshka_dims=(1024, 768, 512, 256, 128, 64, 32),
        architecture="decoder-last-token",
        query_template="Instruct: {task}\nQuery: {text}",
        doc_template="{text}",
        notes=(
            "Compact Apache-2.0 multilingual model with Matryoshka truncation "
            "down to 32 dims."
        ),
    ),
    "qwen3-4b": ModelPreset(
        key="qwen3-4b",
        model_id="Qwen/Qwen3-Embedding-4B",
        backend="local",
        licence="Apache-2.0",
        params="4B",
        max_tokens=32768,
        default_dim=2560,
        matryoshka_dims=(2560, 1024, 512, 256, 128, 64, 32),
        architecture="decoder-last-token",
        query_template="Instruct: {task}\nQuery: {text}",
        doc_template="{text}",
        notes=(
            "#1 1B-5B open-weights model on MTEB Multilingual v2. Fits on a "
            "single 24 GB L4/A10G GPU in BF16 with Matryoshka truncation."
        ),
    ),
    "qwen3-8b": ModelPreset(
        key="qwen3-8b",
        model_id="Qwen/Qwen3-Embedding-8B",
        backend="local",
        licence="Apache-2.0",
        params="8B",
        max_tokens=32768,
        default_dim=4096,
        matryoshka_dims=(4096, 2048, 1024, 512, 256, 128, 64, 32),
        architecture="decoder-last-token",
        query_template="Instruct: {task}\nQuery: {text}",
        doc_template="{text}",
        notes=(
            "High-capacity Apache-2.0 multilingual model with full Matryoshka "
            "support; runs in BF16 on 24 GB+ GPUs with smaller batch sizes."
        ),
    ),
    "jina-v5-small": ModelPreset(
        key="jina-v5-small",
        model_id="jinaai/jina-embeddings-v5-text-small",
        backend="local",
        licence="Apache-2.0",
        params="677M",
        max_tokens=32768,
        default_dim=1024,
        matryoshka_dims=(1024, 768, 512, 256, 128, 64, 32),
        architecture="decoder-lora",
        query_template="Query: {text}",
        doc_template="Document: {text}",
        trust_remote_code=True,
        notes=(
            "677M Qwen3-backbone multilingual retrieval model with 'Query: ' / "
            "'Document: ' prefixes and Matryoshka dims."
        ),
    ),
    "jina-v5-nano": ModelPreset(
        key="jina-v5-nano",
        model_id="jinaai/jina-embeddings-v5-text-nano",
        backend="local",
        licence="Apache-2.0",
        params="239M",
        max_tokens=32768,
        default_dim=768,
        matryoshka_dims=(768, 512, 256, 128, 64, 32),
        architecture="encoder-mean",
        query_template="Query: {text}",
        doc_template="Document: {text}",
        trust_remote_code=True,
        notes=(
            "#1 RTEB Multilingual under 500M params (239M, EuroBERT backbone). "
            "Very fast on Apple Silicon laptops and CPU."
        ),
    ),
    "voyage-4-nano": ModelPreset(
        key="voyage-4-nano",
        model_id="voyageai/voyage-4-nano",
        backend="local",
        licence="Apache-2.0",
        params="340M",
        max_tokens=32768,
        default_dim=2048,
        matryoshka_dims=(2048, 1024, 512, 256),
        architecture="decoder-mean",
        query_template="Represent the query for retrieving supporting documents: {text}",
        doc_template="Represent the document for retrieval: {text}",
        shared_space_group="voyage-4",
        trust_remote_code=True,
        notes=(
            "Open-weights 340M model sharing the exact vector space of Voyage 4 "
            "API models: embed the corpus offline locally/Spot and query with "
            "voyage-4-large or voyage-4-lite (match Matryoshka dim, e.g. 1024)."
        ),
    ),
    "voyage-4-lite": ModelPreset(
        key="voyage-4-lite",
        model_id="voyage-4-lite",
        backend="api",
        licence="Proprietary (API)",
        params="API",
        max_tokens=32000,
        default_dim=1024,
        matryoshka_dims=(2048, 1024, 512, 256),
        architecture="api-voyage",
        query_template="{text}",
        doc_template="{text}",
        api_provider="voyage",
        shared_space_group="voyage-4",
        notes=(
            "Cost-optimised Voyage 4 API model ($0.02/M standard, $0.013/M "
            "batch, 200M free starter tokens). Shares vector space with "
            "voyage-4-nano and voyage-4-large."
        ),
    ),
    "voyage-4-large": ModelPreset(
        key="voyage-4-large",
        model_id="voyage-4-large",
        backend="api",
        licence="Proprietary (API)",
        params="API",
        max_tokens=32000,
        default_dim=1024,
        matryoshka_dims=(2048, 1024, 512, 256),
        architecture="api-voyage-moe",
        query_template="{text}",
        doc_template="{text}",
        api_provider="voyage",
        shared_space_group="voyage-4",
        notes=(
            "Flagship Voyage 4 MoE API model ($0.12/M standard, $0.08/M batch). "
            "Shares vector space with voyage-4-nano for cheap corpus indexing + "
            "high-accuracy query-time encoding."
        ),
    ),
    "bge-m3": ModelPreset(
        key="bge-m3",
        model_id="BAAI/bge-m3",
        backend="local",
        licence="MIT",
        params="567M",
        max_tokens=8192,
        default_dim=1024,
        matryoshka_dims=(1024,),
        architecture="encoder-cls",
        query_template="{text}",
        doc_template="{text}",
        notes=(
            "Established 567M dense multilingual baseline (8k context, no "
            "prompt prefixes required)."
        ),
    ),
}


def get_preset(name_or_model_id: str) -> ModelPreset:
    """Look up a preset by short key (e.g. 'harrier-0.6b') or exact model_id."""
    if name_or_model_id in PRESETS:
        return PRESETS[name_or_model_id]
    for preset in PRESETS.values():
        if preset.model_id == name_or_model_id:
            return preset
    valid = ", ".join(PRESETS.keys())
    raise KeyError(
        f"Unknown embedding preset {name_or_model_id!r}. Valid presets: {valid}"
    )


def list_presets() -> list[ModelPreset]:
    """Return all registered presets in display order."""
    return list(PRESETS.values())


def _resolve_preset(preset: ModelPreset | str) -> ModelPreset:
    return preset if isinstance(preset, ModelPreset) else get_preset(preset)


def format_document(preset: ModelPreset | str, text: str) -> str:
    """Format a document/chunk string according to the model's exact convention."""
    p = _resolve_preset(preset)
    return p.doc_template.format(text=text)


def format_query(
    preset: ModelPreset | str,
    text: str,
    task: str | None = None,
) -> str:
    """Format a search query string according to the model's exact convention."""
    p = _resolve_preset(preset)
    effective_task = p.default_task if task is None else task
    return p.query_template.format(task=effective_task, text=text)


def validate_truncate_dim(
    preset: ModelPreset | str,
    truncate_dim: int | None,
) -> int:
    """Validate and resolve the target output dimension for a preset."""
    p = _resolve_preset(preset)
    if truncate_dim is None:
        return p.default_dim
    if isinstance(truncate_dim, bool) or not isinstance(truncate_dim, int):
        raise ValueError(f"truncate_dim must be an integer, got {truncate_dim!r}")
    if truncate_dim <= 0:
        raise ValueError(f"truncate_dim must be positive, got {truncate_dim}")
    if truncate_dim > p.max_dim:
        raise ValueError(
            f"truncate_dim={truncate_dim} exceeds maximum dim {p.max_dim} for "
            f"preset {p.key!r}"
        )
    if not p.supports_matryoshka and truncate_dim != p.default_dim:
        raise ValueError(
            f"Preset {p.key!r} does not support Matryoshka truncation "
            f"(fixed dimension: {p.default_dim})"
        )
    return truncate_dim
