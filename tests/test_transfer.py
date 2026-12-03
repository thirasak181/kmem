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
    assert stats["imported"] == 1
    assert stats["skipped"] == 1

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


def test_export_import_vectors_conflict_and_bundle_security(tmp_path: Path) -> None:
    import io
    import struct
    import tarfile

    from kmem.models import ModelSpec
    from kmem.security import ValidationError
    from kmem.transfer import export_bundle, import_bundle

    class _FakeEmb:
        model_id = "fake-v"
        dim = 2

        def embed_texts(self, texts: list[str], is_query: bool = False) -> list[bytes]:
            return [struct.pack("<2f", 1.0, 0.0) for _ in texts]

    src_db = tmp_path / "src_v.db"
    src_cfg = KmemConfig(
        db_path=src_db,
        vector_enabled=True,
        active_model="fake-v",
        models={"fake-v": ModelSpec(model_id="fake-v", dim=2)},
    )
    src_store = KnowledgeStore(src_db)
    src_svc = KnowledgeService(src_store, src_cfg, embedder_factory=lambda _s: _FakeEmb())

    attached = tmp_path / "report.txt"
    attached.write_text("quarterly summary", encoding="utf-8")
    src_svc.put("notes/inline1", "inline", "Vec Note", content="Hello vectors")
    src_svc.put("notes/doc1", "file_ref", "Report ref", file_path=str(attached))

    vec_jsonl = tmp_path / "with_vecs.jsonl"
    assert export_jsonl(src_store, vec_jsonl, include_vectors=True, model_id="fake-v") == 2

    bundle_tgz = tmp_path / "portable.tar.gz"
    bundle_stats = export_bundle(
        src_store, bundle_tgz, include_vectors=True, model_id="fake-v"
    )
    assert bundle_stats["nodes"] == 2
    assert bundle_stats["files"] == 1
    src_store.close()
    attached.unlink()

    # Import with vectors restored (active model configured, no embedder called)
    dst_db = tmp_path / "dst_v.db"
    dst_cfg = KmemConfig(
        db_path=dst_db,
        vector_enabled=True,
        active_model="fake-v",
        models={"fake-v": ModelSpec(model_id="fake-v", dim=2)},
    )
    dst_store = KnowledgeStore(dst_db)

    def _boom(_spec: ModelSpec) -> _FakeEmb:
        raise AssertionError("Should not re-embed when vectors are restored or inline skipped")

    dst_svc = KnowledgeService(dst_store, dst_cfg, embedder_factory=_boom)
    res_vec = import_jsonl(dst_svc, vec_jsonl, skip_missing_files=True, import_vectors=True)
    assert res_vec["imported"] == 1
    assert res_vec["skipped"] == 1
    assert res_vec["vectors_restored"] == 1
    assert dst_svc.status()["embedded"] == 1

    # on_conflict="skip" leaves existing inline node untouched
    res_skip = import_jsonl(dst_svc, vec_jsonl, skip_missing_files=True, on_conflict="skip")
    assert res_skip["skipped_conflict"] == 1
    assert res_skip["imported"] == 0

    # Bundle import restores attached file into new directory cleanly
    restored_dir = tmp_path / "restored_files"
    bundle_db = tmp_path / "dst_bundle.db"
    bundle_store = KnowledgeStore(bundle_db)
    bundle_svc = KnowledgeService(bundle_store, KmemConfig(db_path=bundle_db, vector_enabled=False))
    res_bundle = import_bundle(bundle_svc, bundle_tgz, files_dest_dir=restored_dir)
    assert res_bundle["imported"] == 2
    restored_node = bundle_svc.get("notes/doc1")
    assert restored_node is not None and restored_node.file_path is not None
    assert Path(restored_node.file_path).is_file()
    assert Path(restored_node.file_path).read_text(encoding="utf-8") == "quarterly summary"

    # Malicious tar traversal must be rejected
    evil_tgz = tmp_path / "evil.tar.gz"
    with tarfile.open(evil_tgz, "w:gz") as tf:
        info = tarfile.TarInfo(name="../escape.txt")
        payload = b"pwned"
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    with pytest.raises(ValidationError):
        import_bundle(bundle_svc, evil_tgz, files_dest_dir=tmp_path / "safe_dir")

    bundle_store.close()
    dst_store.close()


def test_import_bundle_blocks_preexisting_symlink_and_enforces_limits(tmp_path: Path) -> None:
    import io
    import os
    import tarfile

    from kmem.security import ValidationError
    from kmem.transfer import export_bundle, import_bundle

    src_db = tmp_path / "src.db"
    src_store = KnowledgeStore(src_db)
    src_svc = KnowledgeService(src_store, KmemConfig(db_path=src_db))

    attached = tmp_path / "report.txt"
    attached.write_text("quarterly summary content", encoding="utf-8")
    src_svc.put("notes/doc1", "file_ref", "Report ref", file_path=str(attached))

    bundle_tgz = tmp_path / "bundle.tar.gz"
    export_bundle(src_store, bundle_tgz)
    src_store.close()

    dst_db = tmp_path / "dst.db"
    dst_store = KnowledgeStore(dst_db)
    dst_svc = KnowledgeService(dst_store, KmemConfig(db_path=dst_db))

    # 1. Pre-existing symlink at destination filename (0_report.txt) -> outside.txt
    if os.name == "posix":
        restored_dir = tmp_path / "restored_sym"
        restored_dir.mkdir(parents=True)
        outside = tmp_path / "outside.txt"
        outside.write_text("untouched", encoding="utf-8")
        (restored_dir / "0_report.txt").symlink_to(outside)

        with pytest.raises(ValidationError):
            import_bundle(dst_svc, bundle_tgz, files_dest_dir=restored_dir)
        assert outside.read_text(encoding="utf-8") == "untouched"

        # Pre-existing symlinked subdirectory in manifest bundle_relpath
        outside_dir = tmp_path / "outside_dir"
        outside_dir.mkdir()
        restored_sub_dir = tmp_path / "restored_subdir_sym"
        restored_sub_dir.mkdir()
        (restored_sub_dir / "sub").symlink_to(outside_dir)

        sub_tgz = tmp_path / "sub_bundle.tar.gz"
        with tarfile.open(sub_tgz, "w:gz") as tf:
            manifest = (
                b'{"path":"notes/doc2","kind":"file_ref","summary":"Symlink sub","tags":[],'
                b'"bundle_relpath":"files/sub/escape.txt"}\n'
            )
            mi = tarfile.TarInfo("nodes.jsonl")
            mi.size = len(manifest)
            tf.addfile(mi, io.BytesIO(manifest))
            fi = tarfile.TarInfo("files/sub/escape.txt")
            fi.size = 6
            tf.addfile(fi, io.BytesIO(b"secret"))

        with pytest.raises(ValidationError):
            import_bundle(dst_svc, sub_tgz, files_dest_dir=restored_sub_dir)
        assert not (outside_dir / "escape.txt").exists()

    # 2. Enforce member count and extracted byte limits
    with pytest.raises(ValidationError, match="members"):
        import_bundle(dst_svc, bundle_tgz, files_dest_dir=tmp_path / "lim1", max_members=1)

    with pytest.raises(ValidationError, match="bytes"):
        import_bundle(dst_svc, bundle_tgz, files_dest_dir=tmp_path / "lim2", max_total_bytes=10)

    dst_store.close()
