from __future__ import annotations

import json
from pathlib import Path

import pytest

from kmem.config import KmemConfig, load_config
from kmem.model_manager import (
    list_models_status,
    parse_hf_source,
    pull_hf_onnx_model,
)
from kmem.security import ValidationError


def test_parse_hf_source_presets_urls_and_invalid() -> None:
    name, repo, preset = parse_hf_source("embeddinggemma-2-q4")
    assert name == "embeddinggemma-2-q4"
    assert repo == "onnx-community/embeddinggemma-2-ONNX"
    assert preset is not None

    name2, repo2, preset2 = parse_hf_source(
        "https://huggingface.co/onnx-community/embeddinggemma-300m-ONNX/tree/main"
    )
    assert name2 == "embeddinggemma-300m-onnx"
    assert repo2 == "onnx-community/embeddinggemma-300m-ONNX"
    assert preset2 is None

    name3, repo3, _ = parse_hf_source("intfloat/multilingual-e5-small")
    assert name3 == "multilingual-e5-small"
    assert repo3 == "intfloat/multilingual-e5-small"

    for bad in [
        "",
        "https://evil.com/owner/repo",
        "http://huggingface.co/owner/repo",
        "https://huggingface.co/onlyone",
        "../traversal/repo",
        "no_slash_unknown",
    ]:
        with pytest.raises(ValidationError):
            parse_hf_source(bad)


def test_list_models_status_detects_installed_vs_missing(tmp_path: Path) -> None:
    cfg = KmemConfig(db_path=tmp_path / "k.db")
    installed_dir = tmp_path / "models" / "embeddinggemma-2-q4"
    (installed_dir / "onnx").mkdir(parents=True)
    (installed_dir / "onnx" / "model_q4.onnx").write_bytes(b"onnx")
    (installed_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    cfg.models["embeddinggemma-2-q4"].model_dir = str(installed_dir)
    cfg.models["embeddinggemma-300m-q4"].model_dir = str(tmp_path / "models" / "missing")

    items = {m["model_id"]: m for m in list_models_status(cfg)}
    assert items["embeddinggemma-2-q4"]["installed"] is True
    assert items["embeddinggemma-2-q4"]["active"] is True
    assert items["embeddinggemma-300m-q4"]["installed"] is False
    assert items["embeddinggemma-300m-q4"]["active"] is False


def test_pull_hf_onnx_model_with_mock_downloader_and_404_onnx_error(
    tmp_path: Path,
) -> None:
    cfg = KmemConfig(db_path=tmp_path / "k.db")
    models_root = tmp_path / "models"

    def fake_downloader(url: str, dest: Path) -> bool:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if url.endswith("/tokenizer.json"):
            dest.write_text("{}", encoding="utf-8")
            return True
        if url.endswith("/onnx/model_q4.onnx"):
            dest.write_bytes(b"onnx-bytes")
            return True
        if url.endswith("/onnx/model_q4.onnx_data"):
            dest.write_bytes(b"onnx-data")
            return True
        if url.endswith("/config.json"):
            dest.write_text(json.dumps({"hidden_size": 512}), encoding="utf-8")
            return True
        return False

    spec = pull_hf_onnx_model(
        source="https://huggingface.co/acme/custom-onnx-embed",
        cfg=cfg,
        onnx_file="onnx/model_q4.onnx",
        models_dir=models_root,
        activate=True,
        downloader=fake_downloader,
    )
    assert spec.model_id == "custom-onnx-embed"
    assert spec.dim == 512
    assert cfg.active_model == "custom-onnx-embed"
    assert (models_root / "custom-onnx-embed" / "onnx" / "model_q4.onnx").is_file()
    assert (models_root / "custom-onnx-embed" / "onnx" / "model_q4.onnx_data").is_file()

    def missing_onnx_downloader(url: str, dest: Path) -> bool:
        if url.endswith("/tokenizer.json"):
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text("{}", encoding="utf-8")
            return True
        return False

    with pytest.raises(ValidationError, match="ONNX-format models"):
        pull_hf_onnx_model(
            source="acme/pytorch-only-model",
            cfg=cfg,
            models_dir=models_root,
            downloader=missing_onnx_downloader,
        )


def test_cli_model_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from kmem.cli import main

    monkeypatch.setenv("KMEM_CONFIG_PATH", str(tmp_path / "cfg" / "config.toml"))
    monkeypatch.setenv("KMEM_DB_PATH", str(tmp_path / "data" / "k.db"))
    monkeypatch.setenv("KMEM_MODELS_DIR", str(tmp_path / "models"))

    assert main(["model", "list"]) == 0
    out = capsys.readouterr().out
    assert "embeddinggemma-2-q4" in out
    assert "missing" in out
