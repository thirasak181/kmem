from __future__ import annotations

import os
import sys
from pathlib import Path

import anyio
import pytest

from kmem.mcp_server import (
    create_mcp_server,
    tool_doctor,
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
    assert "user/prefs/editor" in ls_out

    get_out = tool_get("user/prefs/editor")
    assert "Neovim with LSP" in get_out

    search_out = tool_search("Neovim", scope="user", mode="fts", k=3)
    assert "user/prefs/editor" in search_out

    status_out = tool_status()
    assert "fts-only (cpu-saving)" in status_out

    models_out = tool_model_list()
    assert "embeddinggemma-2-q4" in models_out

    doc_out = tool_doctor(check_model=False)
    assert "Python:" in doc_out
    assert "FTS5: OK" in doc_out

    rm_out = tool_rm("user/prefs/editor")
    assert rm_out == "removed: user/prefs/editor (1)"
    assert tool_rm("user/prefs/editor") == "not found: user/prefs/editor"

    server = create_mcp_server()
    assert server is not None
    assert server.instructions and "kmem_ls" in server.instructions


def test_mcp_stdio_end_to_end_handshake_and_tools(
    tmp_path: Path, monkeypatch
) -> None:
    from mcp.shared.memory import create_connected_server_and_client_session

    monkeypatch.setenv("KMEM_CONFIG_PATH", str(tmp_path / "cfg" / "config.toml"))
    monkeypatch.setenv("KMEM_DB_PATH", str(tmp_path / "data" / "knowledge.db"))
    monkeypatch.setenv("KMEM_MODELS_DIR", str(tmp_path / "models"))

    async def _run() -> None:
        server = create_mcp_server()
        async with create_connected_server_and_client_session(server) as session:
            init_res = await session.initialize()
            assert init_res.instructions is not None
            assert "kmem_ls" in init_res.instructions
            assert "user/" in init_res.instructions

            tools_res = await session.list_tools()
            tools_by_name = {t.name: t for t in tools_res.tools}
            assert set(tools_by_name.keys()) == {
                "kmem_ls",
                "kmem_get",
                "kmem_put",
                "kmem_edit",
                "kmem_search",
                "kmem_rm",
                "kmem_status",
                "kmem_embed",
                "kmem_model_list",
                "kmem_doctor",
            }

            # Verify parameter-level rules are embedded in JSON schema
            put_props = tools_by_name["kmem_put"].inputSchema["properties"]
            assert "projects/<name>/" in put_props["path"]["description"]
            assert "<=120 chars" in put_props["summary"]["description"]
            assert "NOT for saving" in (tools_by_name["kmem_embed"].description or "")

            prompts_res = await session.list_prompts()
            assert any(p.name == "kmem_guide" for p in prompts_res.prompts)

            await session.call_tool(
                "kmem_put",
                {
                    "path": "projects/demo/overview",
                    "summary": "Demo project overview",
                    "kind": "inline",
                    "content": "Canvas 2D browser game",
                    "tags": ["game"],
                },
            )
            await session.call_tool(
                "kmem_put",
                {
                    "path": "projects/demo/status",
                    "summary": "Demo current progress",
                    "kind": "inline",
                    "content": "Integer scaling fixed",
                    "tags": ["scaling"],
                },
            )

            ls_res = await session.call_tool("kmem_ls", {"prefix": ""})
            assert "projects/demo/ (2)" in ls_res.content[0].text

            # Multi-query search in 1 call
            search_res = await session.call_tool(
                "kmem_search",
                {
                    "query": ["Canvas", "scaling"],
                    "scope": "projects/demo",
                    "mode": "fts",
                },
            )
            search_text = search_res.content[0].text
            assert "projects/demo/overview" in search_text
            assert "projects/demo/status" in search_text

            # Partial edit via kmem_edit in 1 call
            edit_res = await session.call_tool(
                "kmem_edit",
                {
                    "path": "projects/demo/status",
                    "append": "Tested over MCP.",
                    "add_tags": ["verified"],
                },
            )
            assert "updated: projects/demo/status" in edit_res.content[0].text

            # Multi-path get in 1 call
            get_res = await session.call_tool(
                "kmem_get",
                {"path": ["projects/demo/overview", "projects/demo/status"]},
            )
            get_text = get_res.content[0].text
            assert "Canvas 2D browser game" in get_text
            assert "Integer scaling fixed" in get_text
            assert "Tested over MCP." in get_text

            status_res = await session.call_tool("kmem_status", {})
            assert "nodes: 2" in status_res.content[0].text

            doc_res = await session.call_tool("kmem_doctor", {"check_model": False})
            assert "FTS5: OK" in doc_res.content[0].text

            # Recursive delete subtree in 1 call
            rm_res = await session.call_tool(
                "kmem_rm", {"path": "projects/demo", "recursive": True}
            )
            assert "removed: projects/demo (2)" in rm_res.content[0].text

    async def _timed_run() -> None:
        with anyio.fail_after(15):
            await _run()

    anyio.run(_timed_run, backend="asyncio")


def test_mcp_real_subprocess_stdio_jsonrpc(tmp_path: Path) -> None:
    import json
    import queue
    import subprocess
    import threading

    env = {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        "PYTHONUTF8": "1",
        "KMEM_CONFIG_PATH": str(tmp_path / "cfg" / "config.toml"),
        "KMEM_DB_PATH": str(tmp_path / "data" / "knowledge.db"),
        "KMEM_MODELS_DIR": str(tmp_path / "models"),
    }
    proc = subprocess.Popen(
        [
            sys.executable,
            "-u",
            "-c",
            "import faulthandler, sys; faulthandler.dump_traceback_later(10, file=sys.stderr); from kmem.mcp_server import main; main()",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        bufsize=1,
        env=env,
    )
    out_q: queue.Queue[dict] = queue.Queue()
    raw_stdout: list[str] = []
    stderr_lines: list[str] = []

    def _reader() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            if line.strip():
                raw_stdout.append(line)
                try:
                    out_q.put(json.loads(line))
                except json.JSONDecodeError:
                    pass

    def _stderr_reader() -> None:
        assert proc.stderr is not None
        for line in proc.stderr:
            stderr_lines.append(line)

    reader_thread = threading.Thread(target=_reader, daemon=True)
    reader_thread.start()
    stderr_thread = threading.Thread(target=_stderr_reader, daemon=True)
    stderr_thread.start()

    try:
        assert proc.stdin is not None

        def _send(msg: dict) -> None:
            proc.stdin.write(json.dumps(msg) + "\n")
            proc.stdin.flush()

        def _recv_id(expected_id: int) -> dict:
            while True:
                try:
                    msg = out_q.get(timeout=15)
                except queue.Empty as exc:
                    stderr_thread.join(timeout=0.2)
                    raise AssertionError(
                        f"Timeout waiting for id={expected_id}; poll={proc.poll()}; "
                        f"raw_stdout={raw_stdout!r}; stderr={''.join(stderr_lines)!r}"
                    ) from exc
                if msg.get("id") == expected_id:
                    return msg

        _send(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "kmem-test", "version": "0.1"},
                },
            }
        )
        init_msg = _recv_id(1)
        assert "result" in init_msg

        _send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        _send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tools_msg = _recv_id(2)
        tool_names = {t["name"] for t in tools_msg["result"]["tools"]}
        assert "kmem_doctor" in tool_names
        assert len(tool_names) == 10

        _send(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "kmem_status", "arguments": {}},
            }
        )
        status_msg = _recv_id(3)
        assert "nodes: 0" in status_msg["result"]["content"][0]["text"]

        _send(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "kmem_doctor", "arguments": {"check_model": False}},
            }
        )
        doc_msg = _recv_id(4)
        assert "FTS5: OK" in doc_msg["result"]["content"][0]["text"]
    finally:
        if proc.stdin is not None and not proc.stdin.closed:
            proc.stdin.close()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        stderr_thread.join(timeout=1)
    assert proc.returncode == 0, "".join(stderr_lines)


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="mcp 1.x stdio_client deadlocks on Windows pytest pipes; covered by real subprocess JSON-RPC test",
)
def test_mcp_stdio_client_posix(tmp_path: Path) -> None:
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    env = {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        "PYTHONUTF8": "1",
        "KMEM_CONFIG_PATH": str(tmp_path / "cfg" / "config.toml"),
        "KMEM_DB_PATH": str(tmp_path / "data" / "knowledge.db"),
        "KMEM_MODELS_DIR": str(tmp_path / "models"),
    }

    async def _run() -> None:
        params = StdioServerParameters(
            command=sys.executable,
            args=["-u", "-m", "kmem.mcp_server"],
            env=env,
        )
        with open(os.devnull, "w", encoding="utf-8") as devnull:
            async with stdio_client(params, errlog=devnull) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    tools_res = await session.list_tools()
                    assert len(tools_res.tools) == 10

    async def _timed_run() -> None:
        with anyio.fail_after(15):
            await _run()

    anyio.run(_timed_run, backend="asyncio")
