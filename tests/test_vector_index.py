from __future__ import annotations

import builtins
import struct
from pathlib import Path

import pytest

from kmem.storage import KnowledgeStore


def _pack(vec: list[float]) -> bytes:
    return struct.pack(f"<{len(vec)}f", *vec)


def test_numpy_vector_index_and_sqlite_vec_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kmem.vector_index import (
        NumpyVectorIndex,
        create_vector_index,
        sqlite_vec_status,
    )

    store = KnowledgeStore(tmp_path / "k.db")
    n1 = store.put("notes/tax", "inline", "Tax", content="Tax deductions")
    n2 = store.put("notes/py", "inline", "Python", content="Python tips")
    n3 = store.put("notes/mixed", "inline", "Mixed", content="Half match")

    store.replace_chunk_vectors(
        n1.path, "fake", 4, n1.content_hash, [(0, "Tax deductions", _pack([1.0, 0.0, 0.0, 0.0]))]
    )
    store.replace_chunk_vectors(
        n2.path, "fake", 4, n2.content_hash, [(0, "Python tips", _pack([0.0, 1.0, 0.0, 0.0]))]
    )
    store.replace_chunk_vectors(
        n3.path, "fake", 4, n3.content_hash, [(0, "Half match", _pack([0.6, 0.8, 0.0, 0.0]))]
    )

    idx = NumpyVectorIndex(store)
    hits = idx.search([1.0, 0.0, 0.0, 0.0], "fake", scope=None, top_k=5, min_score=0.25)
    assert [node.path for node, _sim, _txt in hits] == ["notes/tax", "notes/mixed"]
    assert hits[0][1] == pytest.approx(1.0, abs=1e-5)
    assert hits[1][1] == pytest.approx(0.6, abs=1e-5)

    # Scoped search filters out non-matching subtrees
    scoped = idx.search([1.0, 0.0, 0.0, 0.0], "fake", scope="notes/mixed", top_k=5, min_score=0.25)
    assert [node.path for node, _s, _t in scoped] == ["notes/mixed"]

    # Simulate missing sqlite_vec module -> must fall back cleanly to NumpyVectorIndex
    real_import = builtins.__import__

    def fake_import(name: str, *args: object, **kwargs: object):
        if name == "sqlite_vec":
            raise ModuleNotFoundError("No module named 'sqlite_vec'", name="sqlite_vec")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    ok, msg = sqlite_vec_status()
    assert ok is False
    assert ("kmem[vector-ann]" in msg) or ("enable_load_extension" in msg)

    fallback_idx = create_vector_index("sqlite_vec", store)
    assert isinstance(fallback_idx, NumpyVectorIndex)
    hits_fb = fallback_idx.search([1.0, 0.0, 0.0, 0.0], "fake", scope=None, top_k=5, min_score=0.25)
    assert [node.path for node, _s, _t in hits_fb] == ["notes/tax", "notes/mixed"]
    store.close()
