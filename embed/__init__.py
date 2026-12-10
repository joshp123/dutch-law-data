"""Optional embedding pipeline for dutch-law-data.

Supports local GPU/Apple Silicon/CPU inference via sentence-transformers,
remote Voyage AI / OpenAI-compatible embedding APIs, AWS Batch Spot GPU array
jobs, and deterministic zero-dependency dummy embeddings for CI verification.
"""

from embed.presets import (
    DEFAULT_LEGAL_TASK,
    DEFAULT_PRESET,
    PRESETS,
    ModelPreset,
    format_document,
    format_query,
    get_preset,
    list_presets,
    validate_truncate_dim,
)

__all__ = [
    "DEFAULT_LEGAL_TASK",
    "DEFAULT_PRESET",
    "PRESETS",
    "ModelPreset",
    "format_document",
    "format_query",
    "get_preset",
    "list_presets",
    "validate_truncate_dim",
]
