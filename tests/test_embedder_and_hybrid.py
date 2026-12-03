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
    spec = default_models()["embeddinggemma-2-q4"]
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


def test_auto_embed_on_put_and_batch_get_search_many(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    from kmem.config import KmemConfig
    from kmem.models import ModelSpec
    from kmem.search import KnowledgeService
    from kmem.storage import KnowledgeStore

    cfg = KmemConfig(
        db_path=tmp_path / "k.db",
        vector_enabled=True,
        active_model="fake-model",
        models={"fake-model": ModelSpec(model_id="fake-model", dim=4)},
    )
    store = KnowledgeStore(cfg.db_path)
    fake = _FakeEmbedder()
    svc = KnowledgeService(store, cfg, embedder_factory=lambda _spec: fake)

    # vector_enabled=True -> put() auto-embeds immediately
    svc.put("finance/tax/2026", "inline", "Tax guide", content="SSF RMF")
    svc.put("projects/kmem/db", "inline", "SQLite FTS5", content="Python local RAG")
    assert fake.calls == 2
    assert svc.status() == {"total": 2, "embedded": 2, "pending": 0, "stale": 0}

    # Missing model weights on auto-embed should fall back gracefully to pending
    broken_cfg = KmemConfig(
        db_path=tmp_path / "k2.db",
        vector_enabled=True,
        active_model="missing-model",
        models={"missing-model": ModelSpec(model_id="missing-model", model_dir=str(tmp_path / "nope"))},
    )
    store2 = KnowledgeStore(broken_cfg.db_path)
    svc2 = KnowledgeService(store2, broken_cfg)
    with caplog.at_level("WARNING"):
        svc2.put(
            "user/note",
            "inline",
            "Still saved",
            content="FTS5 works even without ONNX",
        )
    assert svc2.status() == {"total": 1, "embedded": 0, "pending": 1, "stale": 0}
    assert "vector embedding deferred" in caplog.text
    store2.close()

    # Batch get_many & multi-query search_many
    many = svc.get_many(["finance/tax/2026", "projects/kmem/db", "user/missing"])
    assert [p for p, _n in many] == ["finance/tax/2026", "projects/kmem/db", "user/missing"]
    assert many[0][1] is not None and many[1][1] is not None and many[2][1] is None

    hits = svc.search_many(["ภาษี", "Python"], k=5)
    hit_paths = {h.path for h in hits}
    assert {"finance/tax/2026", "projects/kmem/db"}.issubset(hit_paths)

    assert svc.rm("projects/kmem", recursive=True) == 1
    store.close()


def test_knowledge_service_edit_partial_append_replace_and_reembed(tmp_path: Path) -> None:
    from kmem.config import KmemConfig
    from kmem.models import ModelSpec
    from kmem.search import KnowledgeService
    from kmem.security import SecurityError, ValidationError
    from kmem.storage import KnowledgeStore

    cfg = KmemConfig(
        db_path=tmp_path / "k.db",
        vector_enabled=True,
        active_model="fake-model",
        models={"fake-model": ModelSpec(model_id="fake-model", dim=4)},
    )
    store = KnowledgeStore(cfg.db_path)
    fake = _FakeEmbedder()
    svc = KnowledgeService(store, cfg, embedder_factory=lambda _spec: fake)

    svc.put(
        "projects/app/status",
        "inline",
        "Initial status",
        content="Step 1 done.",
        tags=["app", "wip"],
    )
    assert fake.calls == 1

    # Append + add/remove tags without touching summary
    edited = svc.edit(
        "projects/app/status",
        append="Step 2 done.",
        add_tags=["v1"],
        remove_tags=["wip"],
    )
    assert edited.summary == "Initial status"
    assert edited.content == "Step 1 done.\nStep 2 done."
    assert edited.tags == ["app", "v1"]
    assert fake.calls == 2
    assert svc.status() == {"total": 1, "embedded": 1, "pending": 0, "stale": 0}

    # Targeted replace + summary update
    edited2 = svc.edit(
        "projects/app/status",
        summary="Updated status",
        old_text="Step 2 done.",
        new_text="Step 2 verified.",
    )
    assert edited2.summary == "Updated status"
    assert edited2.content == "Step 1 done.\nStep 2 verified."
    assert fake.calls == 3

    # Error cases: missing node, missing old_text, secret in append
    with pytest.raises(FileNotFoundError):
        svc.edit("projects/app/missing", summary="nope")
    with pytest.raises(ValidationError):
        svc.edit("projects/app/status", old_text="not present", new_text="x")
    with pytest.raises(SecurityError):
        svc.edit("projects/app/status", append="token=ghp_" + "0" * 36)

    store.close()


def test_search_auto_fallback_when_model_missing_with_existing_vectors(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    from kmem.config import KmemConfig
    from kmem.models import ModelSpec
    from kmem.search import KnowledgeService
    from kmem.storage import KnowledgeStore

    # Phase 1: store and embed using a working fake embedder
    cfg = KmemConfig(
        db_path=tmp_path / "k.db",
        vector_enabled=True,
        active_model="fake-model",
        models={"fake-model": ModelSpec(model_id="fake-model", dim=4)},
    )
    store = KnowledgeStore(cfg.db_path)
    fake = _FakeEmbedder()
    svc = KnowledgeService(store, cfg, embedder_factory=lambda _spec: fake)
    svc.put("finance/tax/2026", "inline", "Tax guide", content="SSF RMF deductions")
    store.close()

    # Phase 2: reopen with vector_enabled=True, but model directory does NOT exist
    broken_cfg = KmemConfig(
        db_path=cfg.db_path,
        vector_enabled=True,
        active_model="fake-model",
        models={
            "fake-model": ModelSpec(
                model_id="fake-model", model_dir=str(tmp_path / "missing_dir"), dim=4
            )
        },
    )
    store2 = KnowledgeStore(broken_cfg.db_path)
    svc2 = KnowledgeService(store2, broken_cfg)
    with caplog.at_level("WARNING"):
        hits = svc2.search("SSF", mode="auto", k=5)
    assert [h.path for h in hits] == ["finance/tax/2026"]
    assert hits[0].source == "fts"
    assert "falling back to FTS5" in caplog.text
    store2.close()


def test_long_note_chunking_and_vector_threshold(tmp_path: Path) -> None:
    from kmem.config import KmemConfig
    from kmem.models import ModelSpec
    from kmem.search import KnowledgeService, _chunk_text
    from kmem.storage import KnowledgeStore

    long_body = ("Alpha intro section. " * 45) + "\n\n" + ("Python sqlite needle detail. " * 25)
    chunks = _chunk_text(long_body, chunk_chars=900, overlap=150)
    assert len(chunks) >= 2

    cfg = KmemConfig(
        db_path=tmp_path / "k.db",
        vector_enabled=True,
        min_vector_score=0.25,
        active_model="fake-model",
        models={"fake-model": ModelSpec(model_id="fake-model", dim=4)},
    )
    store = KnowledgeStore(cfg.db_path)
    fake = _FakeEmbedder()
    svc = KnowledgeService(store, cfg, embedder_factory=lambda _spec: fake)
    svc.put("notes/long", "inline", "Mixed long doc", content=long_body)

    chunk_rows = store.get_chunk_vectors_for_model("fake-model")
    assert len(chunk_rows) >= 2
    assert svc.status()["embedded"] == 1

    # Query "python" matches later chunk (>= 0.25), whereas unrelated query filters out low-sim chunks
    hits_py = svc.search("python", mode="vector", k=5)
    assert [h.path for h in hits_py] == ["notes/long"]

    # _FakeEmbedder maps "zzz_unmatched_xyz" to [0,0,1,0]; note with "tax" only is [1,0,0,0] -> sim 0.0 < 0.25
    svc.put("notes/taxonly", "inline", "Tax", content="Tax rule")
    hits_unrelated = svc.search("python", mode="vector", k=5)
    assert all(h.path != "notes/taxonly" for h in hits_unrelated)
    store.close()


def test_select_ort_providers_and_pooling_modes() -> None:
    from kmem.embedder import _pool_embeddings, select_ort_providers

    # Requested cuda when only CPU is available -> graceful fallback to CPU
    assert select_ort_providers("cuda", ["CPUExecutionProvider"]) == ["CPUExecutionProvider"]
    # Auto picks best accelerator + CPU fallback
    assert select_ort_providers("auto", ["CPUExecutionProvider", "CUDAExecutionProvider"]) == [
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]
    assert select_ort_providers("auto", ["CoreMLExecutionProvider", "CPUExecutionProvider"]) == [
        "CoreMLExecutionProvider",
        "CPUExecutionProvider",
    ]
    assert select_ort_providers("cpu", ["CUDAExecutionProvider", "CPUExecutionProvider"]) == [
        "CPUExecutionProvider"
    ]

    np = pytest.importorskip("numpy")
    hidden = np.array(
        [
            [[1.0, 0.0], [3.0, 0.0], [99.0, 99.0]],
        ],
        dtype=np.float32,
    )
    mask = np.array([[1, 1, 0]], dtype=np.int64)
    assert np.allclose(_pool_embeddings(hidden, mask, "mean"), [[2.0, 0.0]])
    assert np.allclose(_pool_embeddings(hidden, mask, "cls"), [[1.0, 0.0]])
    assert np.allclose(_pool_embeddings(hidden, mask, "last_token"), [[3.0, 0.0]])


