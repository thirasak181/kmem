from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from kmem.security import ValidationError
from kmem.storage import KnowledgeStore


def test_store_crud_all_kinds_and_permissions(tmp_path: Path) -> None:
    db_path = tmp_path / "data" / "knowledge.db"
    store = KnowledgeStore(db_path)

    if os.name == "posix":
        assert stat.S_IMODE(db_path.parent.stat().st_mode) == 0o700
        assert stat.S_IMODE(db_path.stat().st_mode) == 0o600

    n1 = store.put(
        path="user/prefs/style",
        kind="inline",
        summary="ชอบตอบสั้นๆ ภาษาไทย และแยกไฟล์ชัดเจน",
        content="Prefer concise Thai answers and modular code.",
        tags=["style", "thai"],
    )
    assert n1.path == "user/prefs/style"
    assert len(n1.content_hash) == 64

    tax_file = tmp_path / "tax2026.csv"
    tax_file.write_text("tax data", encoding="utf-8")
    n2 = store.put(
        path="finance/tax/2026",
        kind="file_ref",
        summary="สเปรดชีตคำนวณภาษีปี 2026",
        file_path=str(tax_file),
        tags=["tax"],
    )
    assert n2.file_path == str(tax_file.resolve())

    receipt_file = tmp_path / "receipt.png"
    receipt_file.write_text("image placeholder", encoding="utf-8")
    n3 = store.put(
        path="finance/receipts/dec",
        kind="image_ref",
        summary="ใบเสร็จค่าอุปกรณ์คอมพิวเตอร์",
        file_path=str(receipt_file),
    )
    assert n3.kind == "image_ref"
    assert n3.content is None

    with pytest.raises(ValidationError):
        store.put(
            path="finance/receipts/bad",
            kind="image_ref",
            summary="bad",
            content="must not allow inline content for image_ref",
            file_path=str(tmp_path / "bad.png"),
        )

    fetched = store.get("user/prefs/style")
    assert fetched is not None
    assert fetched.summary == "ชอบตอบสั้นๆ ภาษาไทย และแยกไฟล์ชัดเจน"
    assert fetched.tags == ["style", "thai"]

    assert store.delete("finance/receipts/dec") == 1
    assert store.get("finance/receipts/dec") is None
    assert store.delete("finance/receipts/dec") == 0
    store.close()


def test_list_children_progressive_layers(tmp_path: Path) -> None:
    store = KnowledgeStore(tmp_path / "knowledge.db")
    store.put("user/prefs/style", "inline", "Coding style", content="Clean")
    store.put("user/prefs/editor", "inline", "Editor prefs", content="Neovim")
    store.put("finance/tax/2026", "inline", "Tax deductions", content="SSF RMF")
    store.put("projects/kmem", "inline", "Local RAG project", content="SQLite + ONNX")

    roots = {item["name"]: item for item in store.list_children("")}
    assert set(roots.keys()) == {"user", "finance", "projects"}
    assert roots["user"]["count"] == 2
    assert roots["projects"]["count"] == 1

    projects_lvl = {item["name"]: item for item in store.list_children("projects")}
    assert projects_lvl["kmem"]["summary"] == "Local RAG project"

    user_lvl = {item["name"]: item for item in store.list_children("user")}
    assert set(user_lvl.keys()) == {"prefs"}
    assert user_lvl["prefs"]["count"] == 2

    prefs_lvl = {item["name"]: item for item in store.list_children("user/prefs")}
    assert set(prefs_lvl.keys()) == {"style", "editor"}
    assert prefs_lvl["style"]["path"] == "user/prefs/style"
    store.close()


def test_fts_search_thai_english_and_malformed_queries(tmp_path: Path) -> None:
    store = KnowledgeStore(tmp_path / "knowledge.db")
    store.put("finance/tax/2026", "inline", "ลดหย่อนภาษี 2026", content="SSF และ RMF สูงสุด")
    store.put("projects/kmem/db", "inline", "SQLite FTS5 WAL", content="Supports C++ and Python")

    hits_th = store.fts_search("ลดหย่อนภาษี")
    assert len(hits_th) == 1
    assert hits_th[0].path == "finance/tax/2026"
    assert hits_th[0].source == "fts"

    hits_scope = store.fts_search("SQLite", scope="finance")
    assert hits_scope == []

    # Must not raise OperationalError on malformed FTS5 syntax
    hits_special = store.fts_search('C++ foo:bar "unclosed AND OR NEAR')
    assert isinstance(hits_special, list)
    store.close()


def test_embedding_status_queue_pending_embedded_stale_and_model_switch(tmp_path: Path) -> None:
    store = KnowledgeStore(tmp_path / "knowledge.db")
    n = store.put("user/bio", "inline", "About me", content="Linux Mint developer")

    stats = store.get_stats("embeddinggemma-2-q4")
    assert stats == {"total": 1, "embedded": 0, "pending": 1, "stale": 0}

    pending = store.get_pending_for_model("embeddinggemma-2-q4")
    assert [p.path for p in pending] == ["user/bio"]

    store.upsert_vector("user/bio", "embeddinggemma-2-q4", 4, n.content_hash, b"\x00" * 16)
    assert store.get_stats("embeddinggemma-2-q4") == {"total": 1, "embedded": 1, "pending": 0, "stale": 0}
    assert store.get_pending_for_model("embeddinggemma-2-q4") == []

    # Edit content -> hash changes -> becomes stale for embeddinggemma-2-q4
    store.put("user/bio", "inline", "About me", content="Linux Mint & Python developer")
    assert store.get_stats("embeddinggemma-2-q4") == {"total": 1, "embedded": 0, "pending": 0, "stale": 1}
    assert [p.path for p in store.get_pending_for_model("embeddinggemma-2-q4")] == ["user/bio"]

    # New model -> pending for new model without touching old model's rows
    assert store.get_stats("e5-small-onnx") == {"total": 1, "embedded": 0, "pending": 1, "stale": 0}
    store.close()


def test_content_hash_distinguishes_field_newlines(tmp_path: Path) -> None:
    store = KnowledgeStore(tmp_path / "knowledge.db")
    n1 = store.put("notes/newline", "inline", summary="a\nb", content="c", tags=["x"])
    store.upsert_vector("notes/newline", "embeddinggemma-2-q4", 4, n1.content_hash, b"\x00" * 16)

    n2 = store.put("notes/newline", "inline", summary="a", content="b\nc", tags=["x"])
    assert n1.content_hash != n2.content_hash
    assert store.get_stats("embeddinggemma-2-q4") == {"total": 1, "embedded": 0, "pending": 0, "stale": 1}
    store.close()


@pytest.mark.parametrize(
    ("first_kind", "second_kind", "second_is_different_file"),
    [
        ("file_ref", "file_ref", True),
        ("file_ref", "image_ref", False),
    ],
)
def test_content_hash_distinguishes_kind_and_file_path(
    tmp_path: Path,
    first_kind: str,
    second_kind: str,
    second_is_different_file: bool,
) -> None:
    store = KnowledgeStore(tmp_path / "knowledge.db")
    first_file = tmp_path / "a.txt"
    first_file.write_text("a", encoding="utf-8")
    second_file = (
        tmp_path / "b.txt"
        if second_is_different_file
        else first_file
    )
    if second_is_different_file:
        second_file.write_text("b", encoding="utf-8")
    n1 = store.put(
        "notes/reference",
        first_kind,
        summary="Reference",
        file_path=str(first_file),
        tags=["docs"],
    )
    store.upsert_vector(
        "notes/reference",
        "embeddinggemma-2-q4",
        4,
        n1.content_hash,
        b"\x00" * 16,
    )

    n2 = store.put(
        "notes/reference",
        second_kind,
        summary="Reference",
        file_path=str(second_file),
        tags=["docs"],
    )
    assert n1.content_hash != n2.content_hash
    assert store.get_stats("embeddinggemma-2-q4") == {
        "total": 1,
        "embedded": 0,
        "pending": 0,
        "stale": 1,
    }
    store.close()


def test_list_children_auto_collapse_depth_and_recursive_delete(tmp_path: Path) -> None:
    store = KnowledgeStore(tmp_path / "knowledge.db")
    store.put("projects/tenth-toll/overview", "inline", "Overview", content="Game")
    store.put("projects/tenth-toll/tech", "inline", "Tech", content="Canvas")
    store.put("projects/tenth-toll/done", "inline", "Done", content="57 tests")
    store.put("user/prefs/style", "inline", "Style", content="Thai")

    # Single-branch chain projects -> projects/tenth-toll collapses in 1 call
    roots = {item["name"]: item for item in store.list_children("")}
    assert roots["projects"]["path"] == "projects/tenth-toll"
    assert roots["projects"]["count"] == 3
    assert roots["projects"]["is_leaf"] is False

    # Single-leaf branch collapses all the way to the leaf
    assert roots["user"]["path"] == "user/prefs/style"
    assert roots["user"]["is_leaf"] is True
    assert roots["user"]["summary"] == "Style"

    # depth=2 includes children under collapsed directories
    deep = store.list_children("", depth=2)
    deep_paths = [str(item["path"]) for item in deep]
    assert "projects/tenth-toll" in deep_paths
    assert "projects/tenth-toll/overview" in deep_paths
    assert "projects/tenth-toll/tech" in deep_paths

    # Recursive delete removes whole subtree
    deleted = store.delete("projects/tenth-toll", recursive=True)
    assert deleted == 3
    assert store.list_children("projects") == []
    assert store.get("user/prefs/style") is not None
    store.close()


def test_underscores_are_literal_in_subtree_queries(tmp_path: Path) -> None:
    store = KnowledgeStore(tmp_path / "knowledge.db")
    target = store.put("projects/my_app/one", "inline", "Entry", content="shared needle")
    neighbor = store.put("projects/myxapp/one", "inline", "Entry", content="shared needle")

    children = store.list_children("projects/my_app")
    assert len(children) == 1
    assert children[0]["name"] == "one"
    assert children[0]["count"] == 1

    assert [
        hit.path for hit in store.fts_search("needle", scope="projects/my_app")
    ] == ["projects/my_app/one"]
    assert [
        node.path
        for node in store.get_pending_for_model(
            "embeddinggemma-2-q4", scope="projects/my_app"
        )
    ] == ["projects/my_app/one"]
    store.upsert_vector(
        target.path, "embeddinggemma-2-q4", 4, target.content_hash, b"\x00" * 16
    )
    store.upsert_vector(
        neighbor.path,
        "embeddinggemma-2-q4",
        4,
        neighbor.content_hash,
        b"\x00" * 16,
    )
    assert [
        node.path
        for node, _vector in store.get_vectors_for_model(
            "embeddinggemma-2-q4", scope="projects/my_app"
        )
    ] == ["projects/my_app/one"]

    assert store.delete("projects/my_app", recursive=True) == 1
    assert store.get("projects/my_app/one") is None
    assert store.get("projects/myxapp/one") is not None
    assert [
        hit.path for hit in store.fts_search("needle", scope="projects/myxapp")
    ] == ["projects/myxapp/one"]
    store.close()


def test_schema_migration_v1_to_v2(tmp_path: Path) -> None:
    import sqlite3

    db_path = tmp_path / "legacy_v1.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE nodes (
            path TEXT PRIMARY KEY,
            root TEXT NOT NULL,
            parent TEXT NOT NULL,
            depth INTEGER NOT NULL,
            kind TEXT NOT NULL,
            summary TEXT NOT NULL,
            content TEXT,
            file_path TEXT,
            tags_json TEXT NOT NULL DEFAULT '[]',
            content_hash TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE VIRTUAL TABLE nodes_fts USING fts5(
            path UNINDEXED,
            summary,
            content,
            tags,
            tokenize='unicode61'
        );
        CREATE TABLE node_vectors (
            path TEXT NOT NULL,
            model_id TEXT NOT NULL,
            dim INTEGER NOT NULL,
            content_hash TEXT NOT NULL,
            vector BLOB NOT NULL,
            embedded_at TEXT NOT NULL,
            PRIMARY KEY (path, model_id)
        );
        INSERT INTO nodes(
            path, root, parent, depth, kind, summary, content,
            file_path, tags_json, content_hash, created_at, updated_at
        ) VALUES (
            'user/legacy', 'user', 'user', 2, 'inline', 'Legacy summary',
            'Legacy content', NULL, '["v1"]', 'hash123',
            '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00'
        );
        INSERT INTO nodes_fts(path, summary, content, tags)
        VALUES ('user/legacy', 'Legacy summary', 'Legacy content', 'v1');
        INSERT INTO node_vectors(path, model_id, dim, content_hash, vector, embedded_at)
        VALUES ('user/legacy', 'e5-small-onnx', 4, 'hash123', X'0000803F000000000000000000000000', '2026-01-01T00:00:00+00:00');
        PRAGMA user_version = 1;
        """
    )
    conn.commit()
    conn.close()

    store = KnowledgeStore(db_path)
    assert store.get_schema_version() == 2
    legacy = store.get("user/legacy")
    assert legacy is not None
    assert legacy.summary == "Legacy summary"

    chunk_rows = store.get_chunk_vectors_for_model("e5-small-onnx")
    assert len(chunk_rows) == 1
    assert chunk_rows[0][0].path == "user/legacy"
    assert store.get_stats("e5-small-onnx")["embedded"] == 1
    assert len(store.list_all_nodes()) == 1
    store.close()


def test_fts_thai_substring_and_or_fallback(tmp_path: Path) -> None:
    store = KnowledgeStore(tmp_path / "knowledge.db")
    store.put(
        "notes/thai",
        "inline",
        "บันทึกการตั้งค่า",
        content="การทดสอบในคอนเทนเนอร์บนลินุกซ์",
    )
    store.put(
        "notes/multi",
        "inline",
        "PostgreSQL backup",
        content="Configure pg_dump daily rotation",
    )

    # Spaceless Thai substring should match via LIKE fallback when FTS5 unicode61 misses
    thai_hits = store.fts_search("คอนเทนเนอร์")
    assert [h.path for h in thai_hits] == ["notes/thai"]

    # Partial multi-keyword query should fall back from AND to OR
    or_hits = store.fts_search("PostgreSQL nonexistent_keyword")
    assert [h.path for h in or_hits] == ["notes/multi"]
    store.close()

