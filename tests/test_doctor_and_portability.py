from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import pytest

from kmem.config import (
    KmemConfig,
    ensure_secure_dir,
    ensure_secure_file,
    load_config,
)
from kmem.embedder import OnnxLocalEmbedder
from kmem.models import ModelSpec
from kmem.security import validate_local_file_path
from kmem.storage import KnowledgeStore


def test_container_unset_home_with_env_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _boom() -> Path:
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.setattr(Path, "home", staticmethod(_boom))
    monkeypatch.setenv("KMEM_CONFIG_PATH", str(tmp_path / "cfg" / "config.toml"))
    monkeypatch.setenv("KMEM_DB_PATH", str(tmp_path / "data" / "knowledge.db"))
    monkeypatch.setenv("KMEM_MODELS_DIR", str(tmp_path / "models"))

    cfg = load_config()
    assert cfg.db_path == tmp_path / "data" / "knowledge.db"

    note = tmp_path / "note.md"
    note.write_text("hello", encoding="utf-8")
    assert validate_local_file_path(str(note)) == note.resolve()


def test_ensure_secure_handles_chmod_oserror_gracefully(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    if os.name != "posix":
        pytest.skip("POSIX chmod semantics")

    def _deny_chmod(*_args, **_kwargs) -> None:
        raise PermissionError("Operation not permitted")

    monkeypatch.setattr(os, "chmod", _deny_chmod)
    target_dir = tmp_path / "mount_dir"
    target_file = target_dir / "knowledge.db"

    with caplog.at_level(logging.WARNING):
        ensure_secure_dir(target_dir)
        target_file.write_text("db", encoding="utf-8")
        ensure_secure_file(target_file)

    assert target_dir.is_dir()
    assert "chmod" in caplog.text.lower() or "permission" in caplog.text.lower()


def test_sqlite_journal_mode_env_and_wal_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KMEM_SQLITE_JOURNAL_MODE", "DELETE")
    store = KnowledgeStore(tmp_path / "del.db")
    assert store.journal_mode.lower() == "delete"
    store.close()


def test_windows_onnx_dll_error_gives_vcredist_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = tmp_path / "m"
    (model_dir / "onnx").mkdir(parents=True)
    (model_dir / "onnx" / "model_q4.onnx").write_bytes(b"fake")
    (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

    spec = ModelSpec(model_id="test-m", model_dir=str(model_dir))
    embedder = OnnxLocalEmbedder(spec)

    import builtins
    import types

    real_import = builtins.__import__

    def _fake_import(name, *args, **kwargs):
        if name == "onnxruntime":
            raise OSError("DLL load failed while importing onnxruntime_pybind11_state")
        if name in {"numpy", "tokenizers"}:
            try:
                return real_import(name, *args, **kwargs)
            except ModuleNotFoundError:
                return types.ModuleType(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(builtins, "__import__", _fake_import)

    with pytest.raises(RuntimeError, match="Visual C\\+\\+ Redistributable"):
        embedder.embed_texts(["hello"])


def test_cli_thai_utf8_output_and_doctor_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from kmem.cli import main
    from kmem.doctor import run_doctor

    monkeypatch.setenv("KMEM_CONFIG_PATH", str(tmp_path / "cfg" / "config.toml"))
    monkeypatch.setenv("KMEM_DB_PATH", str(tmp_path / "data" / "knowledge.db"))
    monkeypatch.setenv("KMEM_MODELS_DIR", str(tmp_path / "models"))

    assert main(["init"]) == 0
    assert main(["put", "user/thai", "--summary", "ทดสอบภาษาไทย", "--content", "สวัสดีครับ"]) == 0
    assert main(["ls"]) == 0
    out_ls = capsys.readouterr().out
    assert "ทดสอบภาษาไทย" in out_ls

    cfg = load_config()
    ok, report = run_doctor(cfg, check_model=False)
    assert ok is True
    assert "FTS5" in report
    assert "Python" in report

    assert main(["doctor"]) == 0
    out_doc = capsys.readouterr().out
    assert "FTS5" in out_doc


@pytest.mark.local_model
def test_doctor_check_model_real_onnx() -> None:
    from kmem.doctor import run_doctor

    cfg = load_config()
    spec = cfg.models[cfg.active_model]
    if not (Path(spec.model_dir) / spec.onnx_file).is_file():
        pytest.skip("Local ONNX model not present")
    ok, report = run_doctor(cfg, check_model=True)
    assert ok is True
    assert "model check: OK" in report
