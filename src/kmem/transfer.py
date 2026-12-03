from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from kmem.config import ensure_secure_dir, ensure_secure_file
from kmem.models import NodeKind
from kmem.search import KnowledgeService
from kmem.security import ValidationError
from kmem.storage import KnowledgeStore


def export_jsonl(
    store: KnowledgeStore, output_path: Path, scope: str | None = None
) -> int:
    """Export stored knowledge nodes to a portable UTF-8 JSONL file."""
    target = output_path.expanduser()
    nodes = store.list_all_nodes(scope=scope)
    ensure_secure_dir(target.parent)
    with target.open("w", encoding="utf-8") as fh:
        for node in nodes:
            record = {
                "path": node.path,
                "kind": node.kind,
                "summary": node.summary,
                "content": node.content,
                "file_path": node.file_path,
                "tags": node.tags,
                "content_hash": node.content_hash,
                "updated_at": node.updated_at,
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    ensure_secure_file(target)
    return len(nodes)


def import_jsonl(
    svc: KnowledgeService,
    input_path: Path,
    skip_missing_files: bool = True,
) -> dict[str, int]:
    """Import nodes from a UTF-8 JSONL file while enforcing security & validation checks."""
    source = input_path.expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"Import file not found: {source}")

    imported = 0
    skipped = 0
    for lineno, raw_line in enumerate(
        source.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except ValueError as exc:
            raise ValidationError(
                f"Invalid JSON on line {lineno} of {source}: {exc}"
            ) from exc
        if not isinstance(obj, dict):
            raise ValidationError(f"Line {lineno} in {source} must be a JSON object.")

        path = obj.get("path")
        kind = obj.get("kind", "inline")
        summary = obj.get("summary")
        if not isinstance(path, str) or not isinstance(summary, str) or not isinstance(kind, str):
            raise ValidationError(
                f"Line {lineno} in {source} must contain string 'path', 'kind', and 'summary'."
            )
        if kind not in {"inline", "file_ref", "image_ref"}:
            raise ValidationError(f"Invalid kind '{kind}' on line {lineno}.")

        file_path_raw = obj.get("file_path")
        file_path = str(file_path_raw) if file_path_raw is not None else None
        if kind in {"file_ref", "image_ref"} and skip_missing_files:
            if not file_path or not Path(file_path).expanduser().is_file():
                skipped += 1
                continue

        content_raw = obj.get("content")
        content = str(content_raw) if content_raw is not None else None
        tags_raw = obj.get("tags") or []
        if not isinstance(tags_raw, list):
            raise ValidationError(f"'tags' on line {lineno} must be a list.")
        tags = [str(t) for t in tags_raw]

        svc.put(
            path=path,
            kind=cast(NodeKind, kind),
            summary=summary,
            content=content,
            file_path=file_path,
            tags=tags,
        )
        imported += 1

    return {"imported": imported, "skipped": skipped}
