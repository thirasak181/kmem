from __future__ import annotations

from kmem.models import KnowledgeNode, SearchHit


def _truncate(text: str, max_len: int = 120) -> str:
    collapsed = " ".join(str(text).split())
    if len(collapsed) <= max_len:
        return collapsed
    return collapsed[: max_len - 3].rstrip() + "..."


def format_ls(items: list[dict[str, object]], prefix: str = "") -> str:
    if not items:
        return "(empty)" if not prefix else f"(empty under {prefix})"
    lines: list[str] = []
    for item in items:
        path = str(item["path"])
        count = int(item["count"])
        summary = _truncate(str(item.get("summary") or ""), 120)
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


def format_nodes(items: list[tuple[str, KnowledgeNode | None]]) -> str:
    blocks: list[str] = []
    for path, node in items:
        if node is None:
            blocks.append(f"not found: {path}")
        else:
            blocks.append(format_node(node))
    return "\n===\n".join(blocks)


def format_search_hits(hits: list[SearchHit]) -> str:
    if not hits:
        return "(no matches)"
    lines: list[str] = []
    for h in hits:
        summary = _truncate(h.summary, 120)
        snippet = _truncate(h.snippet, 120)
        lines.append(
            f"{h.path} | [{h.source}:{h.score:.3f}] | {summary} | {snippet}"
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


def format_presets(items: list[dict[str, object]]) -> str:
    lines: list[str] = []
    for item in items:
        lines.append(
            f"{item['preset']} | {item['dim']}d | {item['repo']} | {item['onnx_file']}"
        )
    return "\n".join(lines)


def format_detected_models(items: list[dict[str, object]]) -> str:
    if not items:
        return "(no local ONNX models detected)"
    lines: list[str] = []
    for item in items:
        mark = "*" if item["active"] else " "
        reg = "registered" if item["registered"] else "unregistered"
        lines.append(
            f"{mark} {item['model_id']} | {reg} | {item['dim']}d | {item['onnx_file']} | {item['model_dir']}"
        )
    return "\n".join(lines)
