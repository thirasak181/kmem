from __future__ import annotations

import importlib.resources

from kmem.config import default_config_path, load_config
from kmem.formatter import (
    format_embed_result,
    format_ls,
    format_models,
    format_node,
    format_search_hits,
    format_status,
)
from kmem.model_manager import list_models_status
from kmem.models import NodeKind, SearchMode
from kmem.search import KnowledgeService
from kmem.security import SecurityError, ValidationError
from kmem.storage import KnowledgeStore

_FALLBACK_INSTRUCTIONS = """100% local, hierarchical general-knowledge RAG (kmem).
- Never load everything at once. Start with kmem_ls() or scoped kmem_search(query, scope=...).
- Drill down progressively: kmem_ls -> kmem_search -> kmem_get(path).
- Store user preferences/rules under user/...; projects under projects/<name>/...; create new roots (finance/, learning/, health/) as needed. Max depth = 4, lowercase a-z0-9_-.
- Use kind='inline' for short notes, kind='file_ref' for existing files, kind='image_ref' for image paths + summary (never inline image binaries).
- Respect CPU-saving mode: do not call kmem_embed unless requested."""


def _load_mcp_instructions() -> str:
    try:
        res = importlib.resources.files("kmem").joinpath("prompts/agent-instructions.md")
        if res.is_file():
            return res.read_text(encoding="utf-8")
    except (FileNotFoundError, ModuleNotFoundError):
        pass
    return _FALLBACK_INSTRUCTIONS


def _with_service(fn):
    try:
        cfg = load_config(default_config_path())
        store = KnowledgeStore(cfg.db_path, max_depth=cfg.max_depth)
        try:
            svc = KnowledgeService(store, cfg)
            return fn(svc, cfg)
        finally:
            store.close()
    except (ValidationError, SecurityError, FileNotFoundError, ValueError, RuntimeError) as exc:
        return f"error: {exc}"


def tool_ls(prefix: str = "") -> str:
    """List one hierarchy layer under prefix (or root domains if empty).

    Use this first to discover available domains (user/, projects/, finance/, etc.)
    before drilling deeper or running searches.
    """
    return _with_service(lambda svc, _cfg: format_ls(svc.ls(prefix), prefix))


def tool_get(path: str) -> str:
    """Read full stored content or file_path for an exact virtual path (e.g. user/prefs/style)."""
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
    """Store or update a knowledge node at a virtual path (max depth 4, lowercase a-z0-9_-).

    - kind='inline': store short text notes/rules in content.
    - kind='file_ref': store resolved path to an existing local file in file_path.
    - kind='image_ref': store resolved image path in file_path + caption in summary (content must be None).
    """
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
    """Search knowledge nodes using SQLite FTS5 (default CPU-saving) or Hybrid FTS5+Vector RRF.

    Pass scope (e.g. 'user', 'finance', 'projects/kmem') to narrow retrieval and save tokens.
    """
    return _with_service(
        lambda svc, _cfg: format_search_hits(
            svc.search(query=query, scope=scope, mode=mode, k=k)
        )
    )


def tool_rm(path: str) -> str:
    """Delete a knowledge node by exact virtual path."""
    def _run(svc: KnowledgeService, _cfg) -> str:
        removed = svc.rm(path)
        return f"removed: {path}" if removed else f"not found: {path}"
    return _with_service(_run)


def tool_status() -> str:
    """Show active search mode (fts-only vs hybrid-ready), active ONNX model, and pending/stale counts."""
    return _with_service(
        lambda svc, cfg: format_status(
            svc.status(), cfg.vector_enabled, cfg.active_model
        )
    )


def tool_embed(scope: str | None = None, limit: int = 50) -> str:
    """Vectorize pending/stale nodes locally using the active ONNX model (only run when requested)."""
    return _with_service(
        lambda svc, _cfg: format_embed_result(
            svc.embed_pending(scope=scope, limit=limit)
        )
    )


def tool_model_list() -> str:
    """List configured local ONNX embedding models, active selection, and installation status."""
    try:
        cfg = load_config(default_config_path())
        return format_models(list_models_status(cfg))
    except (ValidationError, SecurityError, FileNotFoundError, ValueError, RuntimeError) as exc:
        return f"error: {exc}"


def create_mcp_server():
    try:
        from mcp.server.fastmcp import FastMCP
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            'MCP dependency missing. Install with: pip install "kmem[mcp]"'
        ) from exc

    instructions = _load_mcp_instructions()
    mcp = FastMCP(name="kmem", instructions=instructions)
    mcp.tool(name="kmem_ls")(tool_ls)
    mcp.tool(name="kmem_get")(tool_get)
    mcp.tool(name="kmem_put")(tool_put)
    mcp.tool(name="kmem_search")(tool_search)
    mcp.tool(name="kmem_rm")(tool_rm)
    mcp.tool(name="kmem_status")(tool_status)
    mcp.tool(name="kmem_embed")(tool_embed)
    mcp.tool(name="kmem_model_list")(tool_model_list)
    mcp.prompt(name="kmem_guide")(lambda: instructions)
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
