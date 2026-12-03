from __future__ import annotations

import json
from pathlib import Path

import pytest


def test_generate_mcp_config_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from kmem.cli import main
    from kmem.mcp_config import generate_mcp_config

    monkeypatch.setattr("shutil.which", lambda cmd: f"/usr/local/bin/{cmd}")

    claude_json = json.loads(generate_mcp_config(client="claude", mode="binary"))
    srv = claude_json["mcpServers"]["kmem"]
    assert Path(srv["command"]).name == "kmem-mcp"
    assert srv["command"].startswith("/") or ":" in srv["command"]

    uvx_json = json.loads(generate_mcp_config(client="cursor", mode="uvx"))
    srv_uvx = uvx_json["mcpServers"]["kmem"]
    assert Path(srv_uvx["command"]).name == "uvx"
    assert "--from" in srv_uvx["args"]
    assert "kmem-mcp" in srv_uvx["args"]

    docker_json = json.loads(generate_mcp_config(client="generic", mode="docker"))
    srv_docker = docker_json["mcpServers"]["kmem"]
    assert Path(srv_docker["command"]).name == "docker"
    assert "-i" in srv_docker["args"]
    assert "-t" not in srv_docker["args"]
    assert "kmem-mcp" in srv_docker["args"]

    monkeypatch.setenv("KMEM_CONFIG_PATH", str(tmp_path / "cfg" / "config.toml"))
    monkeypatch.setenv("KMEM_DB_PATH", str(tmp_path / "data" / "k.db"))
    assert main(["mcp-config", "--client", "antigravity", "--mode", "docker"]) == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert "kmem" in cli_out["mcpServers"]
