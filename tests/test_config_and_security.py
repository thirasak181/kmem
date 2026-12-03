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

    if os.name == "posix":
        assert stat.S_IMODE(cfg_dir.stat().st_mode) == 0o700
        assert stat.S_IMODE(cfg_file.stat().st_mode) == 0o600

    reloaded = load_config(config_path=cfg_file)
    assert reloaded.vector_enabled is True
    assert reloaded.active_model == "embeddinggemma-300m-q4"
    assert (
        reloaded.models["embeddinggemma-2-q4"].external_data_file
        == "onnx/model_q4.onnx_data"
    )


def test_legacy_config_infers_default_model_external_weights(tmp_path: Path) -> None:
    import json

    cfg_file = tmp_path / "legacy.toml"
    model_dir = tmp_path / "models" / "embeddinggemma-2-q4"
    cfg_file.write_text(
        f'[models."embeddinggemma-2-q4"]\nmodel_dir = {json.dumps(str(model_dir))}\n'
        'onnx_file = "onnx/model_q4.onnx"\n',
        encoding="utf-8",
    )

    cfg = load_config(config_path=cfg_file)

    assert (
        cfg.models["embeddinggemma-2-q4"].external_data_file
        == "onnx/model_q4.onnx_data"
    )
    assert cfg.models["e5-small-onnx"].tokenizer_file == "onnx/tokenizer.json"


def test_legacy_e5_config_uses_existing_repository_onnx_file(tmp_path: Path) -> None:
    import json

    cfg_file = tmp_path / "legacy-e5.toml"
    model_dir = tmp_path / "models" / "e5-small-onnx"
    cfg_file.write_text(
        '[models."e5-small-onnx"]\n'
        f'model_dir = {json.dumps(str(model_dir))}\n'
        'onnx_file = "onnx/model_quantized.onnx"\n'
        'external_data_file = "onnx/model_quantized.onnx_data"\n'
        'tokenizer_file = "onnx/tokenizer.json"\n',
        encoding="utf-8",
    )

    spec = load_config(config_path=cfg_file).models["e5-small-onnx"]

    assert spec.onnx_file == "onnx/model.onnx"
    assert spec.external_data_file is None


def test_ensure_secure_dir_and_file(tmp_path: Path) -> None:
    d = tmp_path / "d"
    f = d / "secret.db"
    ensure_secure_dir(d)
    f.write_text("ok", encoding="utf-8")
    ensure_secure_file(f)
    if os.name == "posix":
        assert stat.S_IMODE(d.stat().st_mode) == 0o700
        assert stat.S_IMODE(f.stat().st_mode) == 0o600


def test_ensure_secure_dir_does_not_chmod_existing_directory(tmp_path: Path) -> None:
    if os.name != "posix":
        pytest.skip("POSIX permission semantics")
    existing = tmp_path / "shared_dir"
    existing.mkdir(mode=0o755)
    os.chmod(existing, 0o755)
    assert stat.S_IMODE(existing.stat().st_mode) == 0o755

    ensure_secure_dir(existing)
    assert stat.S_IMODE(existing.stat().st_mode) == 0o755


def test_default_models_are_portable_and_respect_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kmem.config import default_models

    monkeypatch.delenv("KMEM_MODELS_DIR", raising=False)
    models = default_models()
    for spec in models.values():
        assert spec.model_dir
        assert Path(spec.model_dir).is_absolute()

    custom_dir = tmp_path / "my_models"
    monkeypatch.setenv("KMEM_MODELS_DIR", str(custom_dir))
    models_env = default_models()
    assert models_env["embeddinggemma-2-q4"].model_dir == str(
        custom_dir / "embeddinggemma-2-q4"
    )


def test_validate_virtual_path_valid_and_invalid() -> None:
    from kmem.security import ValidationError, validate_virtual_path

    assert validate_virtual_path("user/prefs") == "user/prefs"
    assert validate_virtual_path("/finance/tax/2026/") == "finance/tax/2026"
    assert validate_virtual_path("projects/kmem/schema/chunks-table") == "projects/kmem/schema/chunks-table"

    for bad in [
        "",
        "/",
        "../etc",
        "user/../secret",
        "a/b/c/d/e",
        "User/Prefs",
        "user/my prefs",
        "user/bad$char",
        "-leading/dash",
    ]:
        with pytest.raises(ValidationError):
            validate_virtual_path(bad)


def test_validate_local_file_path_blocks_sensitive_paths(tmp_path: Path) -> None:
    from kmem.security import SecurityError, validate_local_file_path

    safe_file = tmp_path / "note.md"
    safe_file.write_text("hello", encoding="utf-8")
    assert validate_local_file_path(str(safe_file)) == safe_file.resolve()

    if os.name == "posix":
        for sensitive in [
            "~/.ssh/id_rsa",
            "~/.gnupg/secring.gpg",
            "~/.aws/credentials",
            "/etc/passwd",
            "/proc/self/environ",
            "/sys/kernel/notes",
            "/root/.bashrc",
        ]:
            with pytest.raises(SecurityError):
                validate_local_file_path(sensitive)
    elif os.name == "nt":
        windows_sensitive = []
        if system_root := os.environ.get("SystemRoot"):
            windows_sensitive.append(str(Path(system_root) / "System32"))
        if appdata := os.environ.get("APPDATA"):
            windows_sensitive.append(str(Path(appdata) / "Microsoft" / "Credentials"))
        for sensitive in windows_sensitive:
            with pytest.raises(SecurityError):
                validate_local_file_path(sensitive)


def test_validate_local_file_path_enforces_allowed_roots(tmp_path: Path) -> None:
    from kmem.security import SecurityError, validate_local_file_path

    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    f_in = allowed / "ok.txt"
    f_out = outside / "nope.txt"
    f_in.write_text("1", encoding="utf-8")
    f_out.write_text("2", encoding="utf-8")

    assert validate_local_file_path(str(f_in), allowed_roots=[allowed]) == f_in.resolve()
    with pytest.raises(SecurityError):
        validate_local_file_path(str(f_out), allowed_roots=[allowed])


def test_validate_local_file_path_rejects_missing_file_and_directory(
    tmp_path: Path,
) -> None:
    from kmem.security import ValidationError, validate_local_file_path

    missing = tmp_path / "missing.txt"
    directory = tmp_path / "directory"
    directory.mkdir()

    with pytest.raises(ValidationError):
        validate_local_file_path(str(missing))
    with pytest.raises(ValidationError):
        validate_local_file_path(str(directory))


def test_sanitize_fts_query_handles_special_chars() -> None:
    from kmem.security import sanitize_fts_query

    assert sanitize_fts_query("C++ foo:bar \"unclosed AND OR NEAR") != ""
    assert sanitize_fts_query("   ") == ""
    q = sanitize_fts_query("ลดหย่อนภาษี 2026")
    assert "ลดหย่อนภาษี" in q
    assert "2026" in q


def test_check_no_secrets_blocks_keys_and_allows_normal_text() -> None:
    from kmem.security import SecurityError, check_no_secrets

    check_no_secrets("Normal note about Python and SQLite FTS5.")
    dummy_secrets = [
        "-----BEGIN OPENSSH " + "PRIVATE KEY-----\ndummy\n-----END OPENSSH " + "PRIVATE KEY-----",
        "token is ghp_" + "0" * 36,
        "key=sk-proj-" + "a" * 32,
        "google=AIza" + "0" * 36,
        "aws=AKIA" + "0" * 16,
    ]
    for secret in dummy_secrets:
        with pytest.raises(SecurityError):
            check_no_secrets(secret)
