from __future__ import annotations

from pathlib import Path

import pytest

from kmem.config import KmemConfig
from kmem.search import KnowledgeService
from kmem.security import SecurityError
from kmem.storage import KnowledgeStore
from kmem.transfer import export_jsonl, import_jsonl


def test_export_import_jsonl_roundtrip_and_missing_file_skip(tmp_path: Path) -> None:
    src_db = tmp_path / "src.db"
    src_store = KnowledgeStore(src_db)
    src_svc = KnowledgeService(src_store, KmemConfig(db_path=src_db))

    ref_file = tmp_path / "doc.md"
    ref_file.write_text("# Doc", encoding="utf-8")

    src_svc.put(
        "user/prefs/lang",
        "inline",
        "ตอบภาษาไทย",
        content="Prefer concise Thai responses",
        tags=["lang", "thai"],
    )
    src_svc.put(
        "projects/kmem/readme",
        "file_ref",
        "Project readme",
        file_path=str(ref_file),
        tags=["docs"],
    )

    bundle = tmp_path / "backup.jsonl"
    exported = export_jsonl(src_store, bundle)
    assert exported == 2
    src_store.close()

    # Delete the referenced local file before importing to another host/container DB
    ref_file.unlink()

    dst_db = tmp_path / "dst.db"
    dst_store = KnowledgeStore(dst_db)
    dst_svc = KnowledgeService(dst_store, KmemConfig(db_path=dst_db))
    stats = import_jsonl(dst_svc, bundle, skip_missing_files=True)
    assert stats == {"imported": 1, "skipped": 1}

    node = dst_svc.get("user/prefs/lang")
    assert node is not None
    assert node.summary == "ตอบภาษาไทย"
    assert node.tags == ["lang", "thai"]
    assert dst_svc.get("projects/kmem/readme") is None
    dst_store.close()


def test_import_jsonl_enforces_secret_check_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from kmem.cli import main

    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text(
        '{"path":"user/bad","kind":"inline","summary":"Bad","content":"ghp_'
        + ("0" * 36)
        + '","tags":[]}\n',
        encoding="utf-8",
    )

    dst_db = tmp_path / "dst2.db"
    dst_store = KnowledgeStore(dst_db)
    dst_svc = KnowledgeService(dst_store, KmemConfig(db_path=dst_db))
    with pytest.raises(SecurityError):
        import_jsonl(dst_svc, bad_jsonl)
    dst_store.close()

    good_jsonl = tmp_path / "good.jsonl"
    monkeypatch.setenv("KMEM_CONFIG_PATH", str(tmp_path / "cfg" / "config.toml"))
    monkeypatch.setenv("KMEM_DB_PATH", str(tmp_path / "data" / "cli.db"))
    monkeypatch.setenv("KMEM_MODELS_DIR", str(tmp_path / "models"))

    assert main(["init"]) == 0
    assert main(["put", "notes/hello", "--summary", "Hello", "--content", "World"]) == 0
    assert main(["export", str(good_jsonl)]) == 0
    out_exp = capsys.readouterr().out
    assert "exported: 1" in out_exp

    monkeypatch.setenv("KMEM_DB_PATH", str(tmp_path / "data" / "cli2.db"))
    assert main(["import", str(good_jsonl)]) == 0
    out_imp = capsys.readouterr().out
    assert "imported: 1" in out_imp
