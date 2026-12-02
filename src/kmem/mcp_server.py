from __future__ import annotations

from typing import Literal

from kmem.config import default_config_path, load_config
from kmem.formatter import (
    format_embed_result,
    format_ls,
    format_node,
    format_search_hits,
    format_status,
)
from kmem.models import NodeKind, SearchMode
from kmem.search import KnowledgeService
from kmem.storage import KnowledgeStore


def _with_service(fn):
    cfg = load_config(default_config_path())
    store = KnowledgeStore(cfg.db_path, max_depth=cfg.max_depth)
    try:
        svc = KnowledgeService(store, cfg)
        return fn(svc, cfg)
    finally:
        store.close()


def tool_ls(prefix: str = "") -> str:
    """List one hierarchy layer under prefix (or root domains if empty)."""
    return _with_service(lambda svc, _cfg: format_ls(svc.ls(prefix), prefix))


def tool_get(path: str) -> str:
    """Read full details for a virtual path."""
    def _run(svc: KnowledgeService, _cfg) -> str:
        node = svc.get(path)
        return format_node(node) if node else f"not found: {path}"
    return _with_service(_run)


def tool_put(
    path: str,
    summary: str,
    kind: NodeKind = "inline",
    content: str | None = None,
    file_path: str | None = None,
    tags: list[str] | None = None,
) -> str:
    """Store or update a knowledge node at virtual path."""
    def _run(svc: KnowledgeService, _cfg) -> str:
        node = svc.put(
            path=path,
            kind=kind,
            summary=summary,
            content=content,
            file_path=file_path,
            tags=tags,
        )
        return f"saved: {node.path} ({node.kind})"
    return _with_service(_run)


def tool_search(
    query: str,
    scope: str | None = None,
    mode: SearchMode = "auto",
    k: int = 5,
) -> str:
    """Search knowledge nodes using FTS5 (default CPU-saving) or Hybrid RRF."""
    return _with_service(
        lambda svc, _cfg: format_search_hits(
            svc.search(query=query, scope=scope, mode=mode, k=k)
        )
    )


def tool_status() -> str:
    """Show active mode, active embedding model, and pending/stale counts."""
    return _with_service(
        lambda svc, cfg: format_status(
            svc.status(), cfg.vector_enabled, cfg.active_model
        )
    )


def tool_embed(scope: str | None = None, limit: int = 50) -> str:
    """Embed pending/stale nodes using the configured local ONNX model."""
    return _with_service(
        lambda svc, _cfg: format_embed_result(
            svc.embed_pending(scope=scope, limit=limit)
        )
    )


def create_mcp_server():
    try:
        from mcp.server.fastmcp import FastMCP
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            'MCP dependency missing. Install with: pip install "kmem[mcp]"'
        ) from exc

    mcp = FastMCP("kmem")
    mcp.tool(name="kmem_ls")(tool_ls)
    mcp.tool(name="kmem_get")(tool_get)
    mcp.tool(name="kmem_put")(tool_put)
    mcp.tool(name="kmem_search")(tool_search)
    mcp.tool(name="kmem_status")(tool_status)
    mcp.tool(name="kmem_embed")(tool_embed)
    return mcp


def main() -> None:
    import sys

    try:
        server = create_mcp_server()
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
