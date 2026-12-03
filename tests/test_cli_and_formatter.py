from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from kmem.formatter import (
    format_embed_result,
    format_ls,
    format_node,
    format_search_hits,
    format_status,
)
from kmem.models import KnowledgeNode, SearchHit


def test_formatter_compact_output_no_uuids() -> None:
    ls_out = format_ls(
        [
            {"name": "user", "path": "user", "count": 2, "is_leaf": False, "summary": "", "kind": ""},
            {"name": "bio", "path": "user/bio", "count": 1, "is_leaf": True, "summary": "About me", "kind": "inline"},
        ]
    )
    assert "user/ (2)" in ls_out
    assert "user/bio | inline | About me" in ls_out

    node_out = format_node(
        KnowledgeNode(
            path="finance/tax/2026",
            kind="inline",
            summary="Tax 2026",
            content="SSF and RMF",
            tags=["tax"],
        )
    )
    assert "path: finance/tax/2026" in node_out
    assert "SSF and RMF" in node_out

    search_out = format_search_hits(
        [
            SearchHit(
                path="finance/tax/2026",
                kind="inline",
                summary="Tax 2026",
                snippet="SSF and RMF",
                score=0.875,
                source="fts",
            )
        ]
    )
    assert search_out == "finance/tax/2026 | [fts:0.875] | Tax 2026 | SSF and RMF"

    status_out = format_status({"total": 3, "embedded": 1, "pending": 1, "stale": 1}, False, "embeddinggemma-2-q4")
    assert "fts-only (cpu-saving)" in status_out
    assert "pending: 1 | stale: 1" in status_out

    emb_out = format_embed_result({"model_id": "embeddinggemma-2-q4", "processed": 2, "remaining": 1})
    assert "processed: 2 | remaining: 1" in emb_out


def test_formatter_truncates_long_summary_in_ls_and_search_but_not_get() -> None:
    from kmem.formatter import format_nodes

    long_summary = "x" * 300
    ls_out = format_ls(
        [{"name": "note", "path": "user/note", "count": 1, "is_leaf": True, "summary": long_summary, "kind": "inline"}]
    )
    assert len(ls_out) < 180
    assert ls_out.endswith("...")

    search_out = format_search_hits(
        [SearchHit(path="user/note", kind="inline", summary=long_summary, snippet="snip", score=0.5, source="fts")]
    )
    assert "..." in search_out
    assert len(search_out) < 180

    node = KnowledgeNode(path="user/note", kind="inline", summary=long_summary, content="body")
    assert long_summary in format_node(node)

    batch_out = format_nodes([("user/note", node), ("user/missing", None)])
    assert "path: user/note" in batch_out
    assert "not found: user/missing" in batch_out


def test_cli_full_workflow_and_lazy_import(tmp_path: Path) -> None:
    from kmem.cli import main

    cfg_path = tmp_path / "cfg" / "config.toml"
    db_path = tmp_path / "data" / "knowledge.db"
    env = {
        "KMEM_CONFIG_PATH": str(cfg_path),
        "KMEM_DB_PATH": str(db_path),
    }

    # Test CLI via in-process main with monkeypatched env isn't isolated for sys.modules,
    # so test subprocess for lazy import below; here test commands functionally.
    import os
    old_env = os.environ.copy()
    os.environ.update(env)
    try:
        assert main(["init"]) == 0
        assert main(["put", "user/prefs", "--summary", "Coding style", "--content", "Modular Python", "--tags", "style,python"]) == 0
        assert main(["edit", "user/prefs", "--append", "And type hints", "--add-tags", "typing"]) == 0
        assert main(["ls"]) == 0
        assert main(["get", "user/prefs"]) == 0
        assert main(["search", "Modular", "--mode", "fts"]) == 0
        assert main(["status"]) == 0
        assert main(["config", "set", "vector_enabled", "true"]) == 0
        assert main(["config", "get", "vector_enabled"]) == 0
        assert main(["export-prompt", "--target", "generic"]) == 0
        assert main(["rm", "user/prefs"]) == 0
    finally:
        os.environ.clear()
        os.environ.update(old_env)

    # Subprocess check: running ls and fts search must NOT import onnxruntime
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; from kmem.cli import main; "
                "main(['status']); main(['ls']); main(['search', 'hello', '--mode', 'fts']); "
                "assert 'onnxruntime' not in sys.modules, 'onnxruntime was imported!'; "
                "print('LAZY_OK')"
            ),
        ],
        env={**old_env, **env},
        capture_output=True,
        text=True,
        check=True,
    )
    assert "LAZY_OK" in proc.stdout
