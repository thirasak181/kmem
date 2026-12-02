from __future__ import annotations

from pathlib import Path

import pytest

from kmem.mcp_server import (
    create_mcp_server,
    tool_get,
    tool_ls,
    tool_put,
    tool_search,
    tool_status,
)


def test_mcp_tool_handlers_and_server_registration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KMEM_CONFIG_PATH", str(tmp_path / "cfg" / "config.toml"))
    monkeypatch.setenv("KMEM_DB_PATH", str(tmp_path / "data" / "knowledge.db"))

    saved = tool_put(
        path="user/prefs/editor",
        summary="Preferred editor",
        kind="inline",
        content="Neovim with LSP",
        tags=["editor"],
    )
    assert "saved: user/prefs/editor" in saved

    ls_out = tool_ls("")
    assert "user/" in ls_out

    get_out = tool_get("user/prefs/editor")
    assert "Neovim with LSP" in get_out

    search_out = tool_search("Neovim", scope="user", mode="fts", k=3)
    assert "user/prefs/editor" in search_out

    status_out = tool_status()
    assert "fts-only (cpu-saving)" in status_out

    server = create_mcp_server()
    assert server is not None
