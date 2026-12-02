from __future__ import annotations

import math
import struct
from pathlib import Path

import pytest

from kmem.config import default_models
from kmem.embedder import OnnxLocalEmbedder, create_embedder


def _unpack_f32(raw: bytes) -> list[float]:
    count = len(raw) // 4
    return list(struct.unpack(f"<{count}f", raw))


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_onnx_embedder_lazy_does_not_import_until_called(tmp_path: Path) -> None:
    spec = default_models()["embeddinggemma-2-q4"]
    spec.model_dir = str(tmp_path)
    embedder = create_embedder(spec)
    assert embedder.model_id == "embeddinggemma-2-q4"
    assert embedder.dim == 768
    # Empty list should short-circuit without loading ONNX session
    assert embedder.embed_texts([]) == []


@pytest.mark.local_model
def test_gemma2_text_only_real_onnx_embedding() -> None:
    import os

    spec = default_models()["embeddinggemma-2-q4"]
    if not os.environ.get("KMEM_MODELS_DIR"):
        fallback = Path("/d/tools/local_ai_models/embeddinggemma-2-q4")
        if fallback.exists():
            spec.model_dir = str(fallback)
    model_path = Path(spec.model_dir) / spec.onnx_file
    if not model_path.exists():
        pytest.skip("Local embeddinggemma-2-q4 ONNX model not present")

    embedder = OnnxLocalEmbedder(spec)
    passages = embedder.embed_texts(
        [
            "การวางแผนลดหย่อนภาษีเงินได้บุคคลธรรมดาด้วย SSF และ RMF",
            "สูตรผัดกะเพราหมูสับไข่ดาวกรอบ",
        ],
        is_query=False,
    )
    queries = embedder.embed_texts(["ลดหย่อนภาษีประจำปี"], is_query=True)

    assert len(passages) == 2
    assert len(queries) == 1

    v_tax = _unpack_f32(passages[0])
    v_food = _unpack_f32(passages[1])
    v_q = _unpack_f32(queries[0])

    assert len(v_tax) == 768
    assert math.isclose(math.sqrt(sum(x * x for x in v_q)), 1.0, rel_tol=1e-3)

    sim_tax = _cosine(v_q, v_tax)
    sim_food = _cosine(v_q, v_food)
    assert sim_tax > sim_food


class _FakeEmbedder:
    model_id = "fake-model"
    dim = 4

    def __init__(self) -> None:
        self.calls = 0

    def embed_texts(self, texts: list[str], is_query: bool = False) -> list[bytes]:
        self.calls += 1
        out: list[bytes] = []
        for t in texts:
            low = t.lower()
            if "tax" in low or "ภาษี" in low:
                vec = [1.0, 0.0, 0.0, 0.0]
            elif "python" in low or "sqlite" in low:
                vec = [0.0, 1.0, 0.0, 0.0]
            else:
                vec = [0.0, 0.0, 1.0, 0.0]
            out.append(struct.pack("<4f", *vec))
        return out


def test_knowledge_service_cpu_saving_and_hybrid_rrf(tmp_path: Path) -> None:
    from kmem.config import KmemConfig
    from kmem.models import ModelSpec
    from kmem.search import KnowledgeService
    from kmem.storage import KnowledgeStore

    cfg = KmemConfig(
        db_path=tmp_path / "k.db",
        vector_enabled=False,
        active_model="fake-model",
        models={"fake-model": ModelSpec(model_id="fake-model", dim=4)},
    )
    store = KnowledgeStore(cfg.db_path)
    fake = _FakeEmbedder()
    svc = KnowledgeService(store, cfg, embedder_factory=lambda _spec: fake)

    svc.put("finance/tax/2026", "inline", "Tax guide 2026", content="SSF RMF deductions")
    svc.put("projects/kmem/arch", "inline", "Python SQLite RAG", content="Local FTS5")
    svc.put("user/food", "inline", "Favorite dish", content="Pad kra pao")

    # CPU-saving mode: vector_enabled=False -> auto mode uses FTS5, never calls embedder
    hits_fts = svc.search("Tax", mode="auto", k=3)
    assert len(hits_fts) == 1
    assert hits_fts[0].path == "finance/tax/2026"
    assert hits_fts[0].source == "fts"
    assert fake.calls == 0

    # Batch embed with limit=2 -> 2 processed, 1 remaining
    res1 = svc.embed_pending(limit=2)
    assert res1 == {"model_id": "fake-model", "processed": 2, "remaining": 1}
    res2 = svc.embed_pending(limit=10)
    assert res2 == {"model_id": "fake-model", "processed": 1, "remaining": 0}

    # Enable vector mode -> hybrid RRF finds semantic match even if FTS keyword differs
    cfg.vector_enabled = True
    hits_hybrid = svc.search("ภาษี", mode="auto", k=3)
    assert hits_hybrid[0].path == "finance/tax/2026"
    assert hits_hybrid[0].source in {"vector", "hybrid"}
    store.close()


def test_knowledge_service_blocks_secrets_in_tags_and_file_path(tmp_path: Path) -> None:
    from kmem.config import KmemConfig
    from kmem.search import KnowledgeService
    from kmem.security import SecurityError
    from kmem.storage import KnowledgeStore

    cfg = KmemConfig(db_path=tmp_path / "k.db")
    store = KnowledgeStore(cfg.db_path)
    svc = KnowledgeService(store, cfg)

    with pytest.raises(SecurityError):
        svc.put("user/bad-tag", "inline", "tag test", content="ok", tags=["ghp_" + "0" * 36])

    bad_file = tmp_path / ("sk-proj-" + "a" * 32 + ".txt")
    bad_file.write_text("dummy", encoding="utf-8")
    with pytest.raises(SecurityError):
        svc.put("user/bad-path", "file_ref", "path test", file_path=str(bad_file))

    store.close()
