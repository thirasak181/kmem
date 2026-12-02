from __future__ import annotations

import os
import sys
from pathlib import Path

import anyio
import pytest

from kmem.mcp_server import (
    create_mcp_server,
    tool_get,
    tool_ls,
    tool_model_list,
    tool_put,
    tool_rm,
    tool_search,
    tool_status,
)


def test_mcp_tool_handlers_and_server_registration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KMEM_CONFIG_PATH", str(tmp_path / "cfg" / "config.toml"))
    monkeypatch.setenv("KMEM_DB_PATH", str(tmp_path / "data" / "knowledge.db"))
    monkeypatch.setenv("KMEM_MODELS_DIR", str(tmp_path / "models"))

    saved = tool_put(
        path="user/prefs/editor",
        summary="Preferred editor",
        kind="inline",
        content="Neovim with LSP",
        tags=["editor"],
    )
    assert "saved: user/prefs/editor" in saved

    # Invalid path & secret violation should return clean error strings, not raise
    err_path = tool_put(path="../bad", summary="oops", content="x")
    assert err_path.startswith("error:")
    err_secret = tool_put(path="user/secret", summary="oops", content="ghp_" + "0" * 36)
    assert err_secret.startswith("error:")

    ls_out = tool_ls("")
    assert "user/" in ls_out

    get_out = tool_get("user/prefs/editor")
    assert "Neovim with LSP" in get_out

    search_out = tool_search("Neovim", scope="user", mode="fts", k=3)
    assert "user/prefs/editor" in search_out

    status_out = tool_status()
    assert "fts-only (cpu-saving)" in status_out

    models_out = tool_model_list()
    assert "embeddinggemma-2-q4" in models_out

    rm_out = tool_rm("user/prefs/editor")
    assert rm_out == "removed: user/prefs/editor"
    assert tool_rm("user/prefs/editor") == "not found: user/prefs/editor"

    server = create_mcp_server()
    assert server is not None
    assert server.instructions and "kmem ls" in server.instructions


def test_mcp_stdio_end_to_end_handshake_and_tools(tmp_path: Path) -> None:
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    env = {
        **os.environ,
        "KMEM_CONFIG_PATH": str(tmp_path / "cfg" / "config.toml"),
        "KMEM_DB_PATH": str(tmp_path / "data" / "knowledge.db"),
        "KMEM_MODELS_DIR": str(tmp_path / "models"),
    }

    async def _run() -> None:
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "kmem.mcp_server"],
            env=env,
        )
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                init_res = await session.initialize()
                assert init_res.instructions is not None
                assert "kmem ls" in init_res.instructions
                assert "user/" in init_res.instructions

                tools_res = await session.list_tools()
                tool_names = {t.name for t in tools_res.tools}
                assert tool_names == {
                    "kmem_ls",
                    "kmem_get",
                    "kmem_put",
                    "kmem_search",
                    "kmem_rm",
                    "kmem_status",
                    "kmem_embed",
                    "kmem_model_list",
                }

                prompts_res = await session.list_prompts()
                assert any(p.name == "kmem_guide" for p in prompts_res.prompts)

                put_res = await session.call_tool(
                    "kmem_put",
                    {
                        "path": "finance/tax/2026",
                        "summary": "Tax plan 2026",
                        "kind": "inline",
                        "content": "SSF and RMF limits",
                        "tags": ["tax"],
                    },
                )
                assert "saved: finance/tax/2026" in put_res.content[0].text

                ls_res = await session.call_tool("kmem_ls", {"prefix": ""})
                assert "finance/ (1)" in ls_res.content[0].text

                search_res = await session.call_tool(
                    "kmem_search", {"query": "RMF", "scope": "finance", "mode": "fts"}
                )
                assert "finance/tax/2026" in search_res.content[0].text

                get_res = await session.call_tool("kmem_get", {"path": "finance/tax/2026"})
                assert "SSF and RMF limits" in get_res.content[0].text

                status_res = await session.call_tool("kmem_status", {})
                assert "nodes: 1" in status_res.content[0].text

                rm_res = await session.call_tool("kmem_rm", {"path": "finance/tax/2026"})
                assert "removed: finance/tax/2026" in rm_res.content[0].text

    anyio.run(_run)
