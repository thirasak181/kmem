from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Protocol

from kmem.models import ModelSpec

_LOG = logging.getLogger(__name__)

_PROVIDER_PRIORITY: dict[str, tuple[str, ...]] = {
    "auto": (
        "CUDAExecutionProvider",
        "ROCmExecutionProvider",
        "DmlExecutionProvider",
        "DirectMLExecutionProvider",
        "CoreMLExecutionProvider",
    ),
    "cuda": ("CUDAExecutionProvider",),
    "rocm": ("ROCmExecutionProvider",),
    "dml": ("DmlExecutionProvider", "DirectMLExecutionProvider"),
    "directml": ("DmlExecutionProvider", "DirectMLExecutionProvider"),
    "coreml": ("CoreMLExecutionProvider",),
}


def select_ort_providers(requested: str, available: list[str]) -> list[str]:
    """Select ordered ONNX Runtime ExecutionProviders with guaranteed CPU fallback."""
    key = (requested or "cpu").strip().lower()
    if key == "cpu":
        return ["CPUExecutionProvider"]
    candidates = _PROVIDER_PRIORITY.get(key, ())
    selected = [p for p in candidates if p in available]
    if "CPUExecutionProvider" not in selected:
        selected.append("CPUExecutionProvider")
    return selected


def _pool_embeddings(hidden: Any, attention_mask: Any, pooling: str = "mean") -> Any:
    import numpy as np

    mode = (pooling or "mean").strip().lower()
    if mode == "cls":
        return np.asarray(hidden[:, 0], dtype=np.float32)
    if mode == "last_token":
        seq_len = attention_mask.shape[1]
        left_padded = bool(np.all(attention_mask[:, -1] == 1)) if seq_len > 0 else False
        if left_padded:
            return np.asarray(hidden[:, -1], dtype=np.float32)
        indices = np.maximum(attention_mask.sum(axis=1) - 1, 0)
        batch_idx = np.arange(hidden.shape[0])
        return np.asarray(hidden[batch_idx, indices], dtype=np.float32)

    mask = attention_mask[..., None].astype(np.float32)
    summed = (hidden * mask).sum(axis=1)
    counts = np.maximum(mask.sum(axis=1), 1e-9)
    return summed / counts


class Embedder(Protocol):
    """Protocol for pluggable local or external text embedding providers."""

    model_id: str
    dim: int

    def embed_texts(self, texts: list[str], is_query: bool = False) -> list[bytes]:
        ...


class OnnxLocalEmbedder:
    """Lazy-loaded local ONNX embedder supporting text-only and multimodal Gemma ONNX models."""

    def __init__(
        self,
        spec: ModelSpec,
        onnx_providers: str = "cpu",
        onnx_threads: int = 0,
    ) -> None:
        self.spec = spec
        self.model_id = spec.model_id
        self.dim = spec.dim
        self.onnx_providers = onnx_providers
        self.onnx_threads = onnx_threads
        self._session: Any = None
        self._tokenizer: Any = None
        self._np: Any = None

    def _load(self) -> None:
        if self._session is not None:
            return
        import sys

        try:
            import numpy as np
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                'Vector dependencies missing. Install with: pip install "kmem[vector]"'
            ) from exc
        except (ImportError, OSError) as exc:
            if sys.platform == "win32" and ("dll" in str(exc).lower() or isinstance(exc, OSError)):
                raise RuntimeError(
                    "Failed to load onnxruntime DLL on Windows. "
                    "Install Microsoft Visual C++ Redistributable (x64) and use 64-bit Python 3.11-3.13."
                ) from exc
            raise RuntimeError(f"Failed to load vector runtime: {exc}") from exc

        model_dir = Path(self.spec.model_dir).expanduser()
        onnx_path = model_dir / self.spec.onnx_file
        tok_path = model_dir / self.spec.tokenizer_file

        if not onnx_path.exists():
            raise FileNotFoundError(f"ONNX model file not found: {onnx_path}")
        if not tok_path.exists():
            raise FileNotFoundError(f"Tokenizer file not found: {tok_path}")

        tokenizer = Tokenizer.from_file(str(tok_path))
        pad_id = tokenizer.token_to_id("<pad>")
        if pad_id is None:
            pad_id = tokenizer.token_to_id("[PAD]") or 0
        tokenizer.enable_truncation(max_length=self.spec.max_length)
        tokenizer.enable_padding(pad_id=pad_id, pad_token="<pad>")

        if hasattr(ort, "set_default_logger_severity"):
            try:
                ort.set_default_logger_severity(3)
            except Exception:
                pass
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        if self.onnx_threads > 0:
            opts.intra_op_num_threads = self.onnx_threads

        available = (
            list(ort.get_available_providers())
            if hasattr(ort, "get_available_providers")
            else ["CPUExecutionProvider"]
        )
        selected_providers = select_ort_providers(self.onnx_providers, available)
        try:
            session = ort.InferenceSession(
                str(onnx_path),
                sess_options=opts,
                providers=selected_providers,
            )
        except Exception as exc:
            if selected_providers == ["CPUExecutionProvider"]:
                raise
            _LOG.warning(
                "ONNX Runtime failed with providers %s (%s); falling back to CPUExecutionProvider.",
                selected_providers,
                exc,
            )
            session = ort.InferenceSession(
                str(onnx_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )

        self._np = np
        self._tokenizer = tokenizer
        self._session = session

    def embed_texts(self, texts: list[str], is_query: bool = False) -> list[bytes]:
        if not texts:
            return []

        self._load()
        np = self._np
        prefix = self.spec.query_prefix if is_query else self.spec.passage_prefix
        prepared = [f"{prefix}{t}" if prefix else t for t in texts]

        encoded = self._tokenizer.encode_batch(prepared)
        input_ids = np.array([e.ids for e in encoded], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)

        feed: dict[str, Any] = {}
        for inp in self._session.get_inputs():
            name = inp.name
            if name == "input_ids":
                feed[name] = input_ids
            elif name == "attention_mask":
                feed[name] = attention_mask
            elif name == "token_type_ids":
                feed[name] = np.zeros_like(input_ids, dtype=np.int64)
            elif name.endswith("_features"):
                last_dim = inp.shape[-1] if inp.shape and isinstance(inp.shape[-1], int) else 512
                feed[name] = np.zeros((0, last_dim), dtype=np.float32)

        output_names = [o.name for o in self._session.get_outputs()]
        outputs = self._session.run(output_names, feed)
        out_map = dict(zip(output_names, outputs, strict=True))

        if "sentence_embedding" in out_map:
            vecs = np.asarray(out_map["sentence_embedding"], dtype=np.float32)
        else:
            hidden = np.asarray(outputs[0], dtype=np.float32)
            vecs = _pool_embeddings(hidden, attention_mask, self.spec.pooling)

        norms = np.linalg.norm(vecs, axis=-1, keepdims=True)
        vecs = vecs / np.maximum(norms, 1e-12)
        return [np.ascontiguousarray(row, dtype=np.float32).tobytes() for row in vecs]


def _validate_local_api_base(api_base: str) -> str:
    import os
    import urllib.parse

    from kmem.security import ValidationError

    clean = api_base.strip().rstrip("/")
    parsed = urllib.parse.urlparse(clean)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValidationError(f"Invalid api_base URL: '{api_base}'.")
    host = (parsed.hostname or "").lower()
    allow_remote = os.environ.get("KMEM_ALLOW_REMOTE_EMBEDDER", "").strip() in {"1", "true", "yes"}
    if not allow_remote and host not in {"127.0.0.1", "localhost", "::1"}:
        raise ValidationError(
            f"api_base must target localhost/127.0.0.1 for local privacy (got '{host}'). "
            "Set KMEM_ALLOW_REMOTE_EMBEDDER=1 only if you explicitly want a remote endpoint."
        )
    return clean


class HttpOpenAIEmbedder:
    """Zero-dependency local OpenAI-compatible HTTP embedder (Ollama / llama.cpp / LM Studio)."""

    def __init__(self, spec: ModelSpec) -> None:
        self.spec = spec
        self.model_id = spec.model_id
        self.dim = spec.dim

    def embed_texts(self, texts: list[str], is_query: bool = False) -> list[bytes]:
        if not texts:
            return []

        import json
        import math
        import struct
        import urllib.error
        import urllib.request

        base = _validate_local_api_base(self.spec.api_base)
        prefix = self.spec.query_prefix if is_query else self.spec.passage_prefix
        prepared = [f"{prefix}{t}" if prefix else t for t in texts]
        payload = json.dumps(
            {
                "model": self.spec.remote_model or self.spec.model_id,
                "input": prepared,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/embeddings",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Local HTTP embedder failed at {base}/embeddings: {exc.reason}"
            ) from exc

        items = sorted(data.get("data", []), key=lambda item: int(item.get("index", 0)))
        if len(items) != len(texts):
            raise RuntimeError(
                f"HTTP embedder returned {len(items)} vectors for {len(texts)} inputs."
            )

        out: list[bytes] = []
        for item in items:
            raw_vec = [float(x) for x in item["embedding"]]
            norm = math.sqrt(sum(x * x for x in raw_vec)) or 1.0
            unit = [x / norm for x in raw_vec]
            out.append(struct.pack(f"<{len(unit)}f", *unit))
        return out


def create_embedder(
    spec: ModelSpec,
    onnx_providers: str = "cpu",
    onnx_threads: int = 0,
) -> Embedder:
    """Factory returning the configured Embedder implementation."""
    if spec.backend == "onnx_local":
        return OnnxLocalEmbedder(
            spec,
            onnx_providers=onnx_providers,
            onnx_threads=onnx_threads,
        )
    if spec.backend == "openai_http":
        return HttpOpenAIEmbedder(spec)
    raise ValueError(f"Unsupported embedder backend: {spec.backend}")
