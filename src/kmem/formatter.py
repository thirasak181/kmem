from __future__ import annotations

from kmem.models import KnowledgeNode, SearchHit


def format_ls(items: list[dict[str, object]], prefix: str = "") -> str:
    if not items:
        return "(empty)" if not prefix else f"(empty under {prefix})"
    lines: list[str] = []
    for item in items:
        path = str(item["path"])
        count = int(item["count"])
        summary = str(item.get("summary") or "")
        is_leaf = bool(item.get("is_leaf"))
        if is_leaf and count == 1:
            lines.append(f"{path} | {item.get('kind', 'inline')} | {summary}")
        elif is_leaf:
            lines.append(f"{path} ({count}) | {summary}")
        else:
            lines.append(f"{path}/ ({count})")
    return "\n".join(lines)


def format_node(node: KnowledgeNode) -> str:
    lines = [
        f"path: {node.path}",
        f"kind: {node.kind}",
        f"summary: {node.summary}",
    ]
    if node.tags:
        lines.append(f"tags: {','.join(node.tags)}")
    if node.file_path:
        lines.append(f"file: {node.file_path}")
    if node.content is not None and node.content != "":
        lines.append("---")
        lines.append(node.content)
    return "\n".join(lines)


def format_search_hits(hits: list[SearchHit]) -> str:
    if not hits:
        return "(no matches)"
    lines: list[str] = []
    for h in hits:
        lines.append(
            f"{h.path} | [{h.source}:{h.score:.3f}] | {h.summary} | {h.snippet}"
        )
    return "\n".join(lines)


def format_status(
    stats: dict[str, int], vector_enabled: bool, active_model: str
) -> str:
    mode = "hybrid-ready" if vector_enabled else "fts-only (cpu-saving)"
    return (
        f"mode: {mode} | model: {active_model}\n"
        f"nodes: {stats['total']} | embedded: {stats['embedded']} "
        f"| pending: {stats['pending']} | stale: {stats['stale']}"
    )


def format_embed_result(result: dict[str, object]) -> str:
    return (
        f"model: {result['model_id']} | processed: {result['processed']} "
        f"| remaining: {result['remaining']}"
    )


def format_models(items: list[dict[str, object]]) -> str:
    if not items:
        return "(no models configured)"
    lines: list[str] = []
    for item in items:
        mark = "*" if item["active"] else " "
        state = "installed" if item["installed"] else "missing"
        lines.append(
            f"{mark} {item['model_id']} | {state} | {item['dim']}d | {item['model_dir']}"
        )
    return "\n".join(lines)
