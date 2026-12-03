from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Literal

McpClient = Literal["claude", "cursor", "antigravity", "generic"]
McpLaunchMode = Literal["binary", "uvx", "docker"]


def _resolve_binary(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    exe_name = f"{name}.exe" if sys.platform == "win32" else name
    sibling = Path(sys.executable).parent / exe_name
    if sibling.is_file():
        return str(sibling)
    return name


def generate_mcp_config(
    client: McpClient = "generic",
    mode: McpLaunchMode = "binary",
    image: str = "kmem:full",
    volume: str = "kmem-data",
) -> str:
    """Return copy-paste JSON MCP configuration using absolute binary paths for GUI clients."""
    _ = client  # Reserved for client-specific wrapper keys if needed later.
    if mode == "uvx":
        command = _resolve_binary("uvx")
        args = ["--from", "kmem[vector,mcp]", "kmem-mcp"]
    elif mode == "docker":
        command = _resolve_binary("docker")
        args = ["run", "-i", "--rm", "-v", f"{volume}:/data", image, "kmem-mcp"]
    else:
        resolved = shutil.which("kmem-mcp")
        if resolved:
            command = resolved
            args = []
        else:
            exe_name = "kmem-mcp.exe" if sys.platform == "win32" else "kmem-mcp"
            sibling = Path(sys.executable).parent / exe_name
            if sibling.is_file():
                command = str(sibling)
                args = []
            else:
                command = sys.executable
                args = ["-m", "kmem.mcp_server"]

    payload = {
        "mcpServers": {
            "kmem": {
                "command": command,
                "args": args,
            }
        }
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)
