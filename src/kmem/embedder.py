from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

from kmem.models import ModelSpec


class Embedder(Protocol):
    """Protocol for pluggable local or external text embedding providers."""

    model_id: str
    dim: int

    def embed_texts(self, texts: list[str], is_query: bool = False) -> list[bytes]:
        ...


class OnnxLocalEmbedder:
    """Lazy-loaded local ONNX embedder supporting text-only and multimodal Gemma ONNX models."""

    def __init__(self, spec: ModelSpec) -> None:
        self.spec = spec
        self.model_id = spec.model_id
        self.dim = spec.dim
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

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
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
            mask = attention_mask[..., None].astype(np.float32)
            summed = (hidden * mask).sum(axis=1)
            counts = np.maximum(mask.sum(axis=1), 1e-9)
            vecs = summed / counts

        norms = np.linalg.norm(vecs, axis=-1, keepdims=True)
        vecs = vecs / np.maximum(norms, 1e-12)
        return [np.ascontiguousarray(row, dtype=np.float32).tobytes() for row in vecs]


def create_embedder(spec: ModelSpec) -> Embedder:
    """Factory returning the configured Embedder implementation."""
    if spec.backend == "onnx_local":
        return OnnxLocalEmbedder(spec)
    raise ValueError(f"Unsupported embedder backend: {spec.backend}")
