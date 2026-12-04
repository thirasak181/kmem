from __future__ import annotations

import importlib.resources
from typing import Annotated

try:
    from pydantic import Field
except ModuleNotFoundError:  # pragma: no cover - optional [mcp] extra
    Field = None  # type: ignore[assignment]

from kmem.config import default_config_path, load_config
from kmem.formatter import (
    format_embed_result,
    format_ls,
    format_models,
    format_node,
    format_nodes,
    format_search_hits,
    format_status,
)
from kmem.model_manager import list_models_status
from kmem.models import NodeKind, SearchMode
from kmem.search import KnowledgeService
from kmem.security import SecurityError, ValidationError
from kmem.storage import KnowledgeStore

_FALLBACK_INSTRUCTIONS = """100% local, hierarchical general-knowledge RAG (kmem).
- Understand the user first: start with kmem_ls("", depth=2) to map nodes, then batch-read relevant user/ context and current project nodes via kmem_get([...]).
- Treat user/ entries as task-aware soft guidance, not rigid rules. Analyze the type of work you are doing, apply only what fits, and prioritize current user requests and real workspace/git state over stale memory (refresh with kmem_edit).
- Check kmem_ls("<prefix>") before kmem_put and prefer kmem_edit to avoid duplicates. Decide how to name and split user/ paths organically by theme or work type rather than fixed buckets; keep projects under projects/<name>/... (NOT user/) and other durable topics at root (max depth 4, lowercase a-z0-9_-).
- Keep summary <= 120 chars; put details in content. Never store secrets, API keys, tokens, passwords, or .env values.
- Use kind='inline' for short notes, kind='file_ref' for existing files, kind='image_ref' for image paths + summary.
- Use kmem_status / kmem_doctor(check_model=False) when unsure of search mode/health. Never call kmem_embed unless requested.
- Admin operations (export/import, model pull/test/detect, config set, mcp-config) are CLI-only (`kmem ...`)."""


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
    except (
        ValidationError,
        SecurityError,
        FileNotFoundError,
        ValueError,
        RuntimeError,
        OSError,
    ) as exc:
        return f"error: {exc}"


def tool_ls(prefix: str = "", depth: int = 1) -> str:
    """List knowledge tree nodes under prefix, auto-collapsing single-branch chains."""
    return _with_service(
        lambda svc, _cfg: format_ls(svc.ls(prefix, depth=depth), prefix)
    )


def tool_get(path: str | list[str]) -> str:
    """Read full stored content or file_path for one path or a list of paths in 1 call."""
    def _run(svc: KnowledgeService, _cfg) -> str:
        if isinstance(path, list):
            if not path:
                return "(empty path list)"
            return format_nodes(svc.get_many(path))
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
    """Save or update a durable knowledge node (auto-embeds if vector_enabled=true)."""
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


def tool_edit(
    path: str,
    summary: str | None = None,
    content: str | None = None,
    append: str | None = None,
    old_text: str | None = None,
    new_text: str | None = None,
    file_path: str | None = None,
    tags: list[str] | None = None,
    add_tags: list[str] | None = None,
    remove_tags: list[str] | None = None,
) -> str:
    """Partially update or append to an existing knowledge node without rewriting unchanged fields."""
    def _run(svc: KnowledgeService, _cfg) -> str:
        node = svc.edit(
            path=path,
            summary=summary,
            content=content,
            append=append,
            old_text=old_text,
            new_text=new_text,
            file_path=file_path,
            tags=tags,
            add_tags=add_tags,
            remove_tags=remove_tags,
        )
        return f"updated: {node.path} ({node.kind})"
    return _with_service(_run)


def tool_search(
    query: str | list[str],
    scope: str | None = None,
    mode: SearchMode = "auto",
    k: int = 5,
) -> str:
    """Search knowledge base using FTS5 or Hybrid RRF. Accepts 1 query or a list of queries."""
    def _run(svc: KnowledgeService, _cfg) -> str:
        queries = query if isinstance(query, list) else [query]
        return format_search_hits(
            svc.search_many(queries=queries, scope=scope, mode=mode, k=k)
        )
    return _with_service(_run)


def tool_rm(path: str, recursive: bool = False) -> str:
    """Delete one knowledge node or an entire subtree (when recursive=true)."""
    def _run(svc: KnowledgeService, _cfg) -> str:
        removed = svc.rm(path, recursive=recursive)
        if removed == 0:
            return f"not found: {path}"
        return f"removed: {path} ({removed})"
    return _with_service(_run)


def tool_status() -> str:
    """Show active search mode (fts-only vs hybrid-ready), active ONNX model, and pending/stale counts."""
    return _with_service(
        lambda svc, cfg: format_status(
            svc.status(), cfg.vector_enabled, cfg.active_model
        )
    )


def tool_embed(scope: str | None = None, limit: int = 50) -> str:
    """Vectorize ALREADY-SAVED pending/stale nodes (NOT for saving new data; use kmem_put to save)."""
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
    except (
        ValidationError,
        SecurityError,
        FileNotFoundError,
        ValueError,
        RuntimeError,
        OSError,
    ) as exc:
        return f"error: {exc}"


def tool_doctor(check_model: bool = False) -> str:
    """Run read-only environment, SQLite FTS5, ONNX runtime, and optional model inference diagnostics."""
    try:
        from kmem.doctor import run_doctor

        cfg = load_config(default_config_path())
        _ok, report = run_doctor(cfg, check_model=check_model)
        return report
    except (
        ValidationError,
        SecurityError,
        FileNotFoundError,
        ValueError,
        RuntimeError,
        OSError,
    ) as exc:
        return f"error: {exc}"


def create_mcp_server():
    try:
        from mcp.server.fastmcp import FastMCP
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            'MCP dependency missing. Install with: pip install "kmem[mcp]"'
        ) from exc
    if Field is None:
        raise RuntimeError(
            'MCP dependency missing. Install with: pip install "kmem[mcp]"'
        )

    instructions = _load_mcp_instructions()
    mcp = FastMCP(name="kmem", instructions=instructions)

    @mcp.tool(name="kmem_ls")
    def kmem_ls(
        prefix: Annotated[
            str,
            Field(
                description="Virtual path prefix to inspect (empty '' for roots: user/, projects/, finance/, etc.). Single-branch paths auto-collapse."
            ),
        ] = "",
        depth: Annotated[
            int,
            Field(description="Layers to expand (1-4). Use depth=2 to overview subtrees in one call."),
        ] = 1,
    ) -> str:
        """Browse knowledge hierarchy by layer. Start sessions with prefix='', depth=2 and read relevant user/ prefs as soft guidance first."""
        return tool_ls(prefix=prefix, depth=depth)

    @mcp.tool(name="kmem_get")
    def kmem_get(
        path: Annotated[
            str | list[str],
            Field(
                description="Exact virtual path (e.g. 'projects/app/arch') OR list of paths (e.g. ['p1', 'p2']) to read multiple nodes in 1 call."
            ),
        ],
    ) -> str:
        """Read full content or file_path for one or more exact virtual paths in a single call."""
        return tool_get(path=path)

    @mcp.tool(name="kmem_put")
    def kmem_put(
        path: Annotated[
            str,
            Field(
                description="Virtual path (max depth 4, lowercase a-z0-9_-). Personal context: 'user/profile', 'user/prefs/...', 'user/rules/...', 'user/env/...'. Work projects: 'projects/<name>/...' (NOT under 'user/'). Other topics at root: 'finance/...', 'learning/...'."
            ),
        ],
        summary: Annotated[
            str,
            Field(
                description="Short 1-line summary (<=120 chars). Put full details in 'content', NOT in summary."
            ),
        ],
        kind: Annotated[
            NodeKind,
            Field(
                description="'inline' for notes in content, 'file_ref' for existing file_path, 'image_ref' for image file_path + caption in summary (no content)."
            ),
        ] = "inline",
        content: Annotated[
            str | None,
            Field(description="Full text body for kind='inline'. Keep durable facts, decisions, and status; omit raw logs."),
        ] = None,
        file_path: Annotated[
            str | None,
            Field(description="Path to an existing local file (required for kind='file_ref' or 'image_ref')."),
        ] = None,
        tags: Annotated[
            list[str] | None,
            Field(description="Optional short lowercase keywords for cross-domain retrieval."),
        ] = None,
    ) -> str:
        """Store or update durable knowledge in kmem (auto-embeds if vector_enabled=true)."""
        return tool_put(
            path=path,
            summary=summary,
            kind=kind,
            content=content,
            file_path=file_path,
            tags=tags,
        )

    @mcp.tool(name="kmem_edit")
    def kmem_edit(
        path: Annotated[
            str,
            Field(description="Exact virtual path of an existing node to update."),
        ],
        summary: Annotated[
            str | None,
            Field(description="Optional new 1-line summary (<=120 chars)."),
        ] = None,
        content: Annotated[
            str | None,
            Field(description="Replace full inline content (cannot combine with append or old_text)."),
        ] = None,
        append: Annotated[
            str | None,
            Field(description="Append new text/progress lines to the end of existing content without resending old text."),
        ] = None,
        old_text: Annotated[
            str | None,
            Field(description="Exact existing substring to replace (must provide new_text too)."),
        ] = None,
        new_text: Annotated[
            str | None,
            Field(description="Replacement text for old_text."),
        ] = None,
        file_path: Annotated[
            str | None,
            Field(description="Optional updated local file path."),
        ] = None,
        tags: Annotated[
            list[str] | None,
            Field(description="Replace all tags with this list."),
        ] = None,
        add_tags: Annotated[
            list[str] | None,
            Field(description="Add tags while keeping existing ones."),
        ] = None,
        remove_tags: Annotated[
            list[str] | None,
            Field(description="Remove specific tags."),
        ] = None,
    ) -> str:
        """Partially update, append to, or patch an existing node (auto-re-embeds if vector_enabled=true)."""
        return tool_edit(
            path=path,
            summary=summary,
            content=content,
            append=append,
            old_text=old_text,
            new_text=new_text,
            file_path=file_path,
            tags=tags,
            add_tags=add_tags,
            remove_tags=remove_tags,
        )

    @mcp.tool(name="kmem_search")
    def kmem_search(
        query: Annotated[
            str | list[str],
            Field(
                description="Search query string OR list of queries (e.g. ['blur scaling', 'integer']) to run and fuse in 1 call."
            ),
        ],
        scope: Annotated[
            str | None,
            Field(description="Optional path prefix to narrow search (e.g. 'user', 'projects/myapp', 'finance')."),
        ] = None,
        mode: Annotated[
            SearchMode,
            Field(description="'auto' (recommended: uses Hybrid if vector_enabled=true else FTS5), 'fts', or 'hybrid'."),
        ] = "auto",
        k: Annotated[
            int,
            Field(description="Maximum results to return (default 5)."),
        ] = 5,
    ) -> str:
        """Search knowledge base with FTS5 or Hybrid Vector+FTS5. Supports multiple queries in 1 call."""
        return tool_search(query=query, scope=scope, mode=mode, k=k)

    @mcp.tool(name="kmem_rm")
    def kmem_rm(
        path: Annotated[
            str,
            Field(description="Virtual path of the node or subtree root to delete."),
        ],
        recursive: Annotated[
            bool,
            Field(description="Set true to delete an entire folder/project subtree (path and all descendants)."),
        ] = False,
    ) -> str:
        """Delete a single knowledge node or an entire subtree (recursive=true)."""
        return tool_rm(path=path, recursive=recursive)

    @mcp.tool(name="kmem_status")
    def kmem_status() -> str:
        """Show active search mode (fts-only vs hybrid-ready), active ONNX model, and pending/stale counts."""
        return tool_status()

    @mcp.tool(name="kmem_embed")
    def kmem_embed(
        scope: Annotated[
            str | None,
            Field(description="Optional virtual path prefix to limit vectorization."),
        ] = None,
        limit: Annotated[
            int,
            Field(description="Maximum pending/stale nodes to vectorize in this batch."),
        ] = 50,
    ) -> str:
        """Vectorize ALREADY-SAVED pending/stale nodes only (NOT for saving new data; use kmem_put to save). Only call when explicitly requested."""
        return tool_embed(scope=scope, limit=limit)

    @mcp.tool(name="kmem_model_list")
    def kmem_model_list() -> str:
        """List configured local ONNX embedding models, active selection, and installation status."""
        return tool_model_list()

    @mcp.tool(name="kmem_doctor")
    def kmem_doctor(
        check_model: Annotated[
            bool,
            Field(description="Set true to also run a 1-shot smoke inference with active_model."),
        ] = False,
    ) -> str:
        """Run read-only environment diagnostics (Python, SQLite FTS5, ONNX runtime, models, and schema)."""
        return tool_doctor(check_model=check_model)

    mcp.prompt(name="kmem_guide")(lambda: instructions)
    return mcp


def main() -> None:
    import sys

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", write_through=True)
            except (OSError, ValueError):
                pass

    try:
        server = create_mcp_server()
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    if sys.platform == "win32":
        # Pre-import numpy before anyio's stdio_server spawns Windows ReadFile
        # worker threads; dynamic OpenBLAS/_multiarray_umath DLL init can
        # otherwise deadlock under an active asyncio/anyio stdio loop.
        try:
            import numpy  # noqa: F401
        except Exception:
            pass
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
