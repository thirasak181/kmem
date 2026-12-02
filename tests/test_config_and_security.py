from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from kmem.config import (
    ensure_secure_dir,
    ensure_secure_file,
    load_config,
    save_config,
)


def test_load_config_defaults_and_env_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_file = tmp_path / "cfg" / "config.toml"
    db_file = tmp_path / "data" / "knowledge.db"
    monkeypatch.setenv("KMEM_CONFIG_PATH", str(cfg_file))
    monkeypatch.setenv("KMEM_DB_PATH", str(db_file))
    monkeypatch.setenv("KMEM_VECTOR_ENABLED", "true")

    cfg = load_config()
    assert cfg.db_path == db_file
    assert cfg.vector_enabled is True
    assert cfg.max_depth == 4
    assert cfg.active_model == "embeddinggemma-2-q4"
    assert cfg.allow_secrets is False
    assert "embeddinggemma-2-q4" in cfg.models
    assert "embeddinggemma-300m-q4" in cfg.models
    assert "e5-small-onnx" in cfg.models


def test_load_config_default_vector_disabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KMEM_VECTOR_ENABLED", raising=False)
    cfg = load_config(config_path=tmp_path / "nonexistent.toml")
    assert cfg.vector_enabled is False
    assert cfg.max_depth == 4


def test_save_and_reload_config_permissions(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "secure_cfg"
    cfg_file = cfg_dir / "config.toml"
    cfg = load_config(config_path=cfg_file)
    cfg.vector_enabled = True
    cfg.active_model = "embeddinggemma-300m-q4"

    save_config(cfg, config_path=cfg_file)

    assert stat.S_IMODE(cfg_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(cfg_file.stat().st_mode) == 0o600

    reloaded = load_config(config_path=cfg_file)
    assert reloaded.vector_enabled is True
    assert reloaded.active_model == "embeddinggemma-300m-q4"


def test_ensure_secure_dir_and_file(tmp_path: Path) -> None:
    d = tmp_path / "d"
    f = d / "secret.db"
    ensure_secure_dir(d)
    f.write_text("ok", encoding="utf-8")
    ensure_secure_file(f)
    assert stat.S_IMODE(d.stat().st_mode) == 0o700
    assert stat.S_IMODE(f.stat().st_mode) == 0o600
