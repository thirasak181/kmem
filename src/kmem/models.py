from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

NodeKind = Literal["inline", "file_ref", "image_ref"]
EmbedStatus = Literal["pending", "embedded", "stale"]
SearchMode = Literal["auto", "fts", "hybrid"]
PoolingMode = Literal["mean", "cls", "last_token"]


@dataclass(slots=True)
class ModelSpec:
    """Configuration for a pluggable local embedding model."""

    model_id: str
    backend: Literal["onnx_local", "openai_http"] = "onnx_local"
    model_dir: str = ""
    onnx_file: str = "onnx/model_q4.onnx"
    external_data_file: str | None = None
    tokenizer_file: str = "tokenizer.json"
    dim: int = 768
    max_length: int = 512
    query_prefix: str = ""
    passage_prefix: str = ""
    pooling: PoolingMode = "mean"
    api_base: str = ""
    remote_model: str = ""


@dataclass(slots=True)
class KnowledgeNode:
    """Single knowledge entry addressed by a hierarchical virtual path."""

    path: str
    kind: NodeKind
    summary: str
    content: str | None = None
    file_path: str | None = None
    tags: list[str] = field(default_factory=list)
    content_hash: str = ""
    updated_at: str = ""


@dataclass(slots=True)
class SearchHit:
    """Compact ranked search result returned by FTS5 or hybrid retrieval."""

    path: str
    kind: NodeKind
    summary: str
    snippet: str
    score: float
    source: Literal["fts", "vector", "hybrid"]
