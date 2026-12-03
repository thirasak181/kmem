from __future__ import annotations

import base64
import io
import json
import os
import re
import shutil
import tarfile
import tempfile
from pathlib import Path
from typing import Literal, cast

from kmem.config import default_data_dir, ensure_secure_dir, ensure_secure_file
from kmem.models import NodeKind
from kmem.search import KnowledgeService
from kmem.security import ValidationError
from kmem.storage import KnowledgeStore

ConflictStrategy = Literal["overwrite", "skip", "newer"]
DEFAULT_MAX_BUNDLE_MEMBERS = 10_000
DEFAULT_MAX_BUNDLE_BYTES = 256 * 1024 * 1024


def _build_vector_map(
    store: KnowledgeStore, model_id: str, scope: str | None
) -> dict[str, dict[str, object]]:
    chunk_rows = store.get_chunk_vectors_for_model(model_id, scope=scope)
    grouped: dict[str, dict[str, object]] = {}
    for node, chunk_idx, chunk_text, raw_bytes in chunk_rows:
        entry = grouped.setdefault(
            node.path,
            {
                "model_id": model_id,
                "dim": len(raw_bytes) // 4,
                "content_hash": node.content_hash,
                "chunks": [],
            },
        )
        chunks_list = cast(list[dict[str, object]], entry["chunks"])
        chunks_list.append(
            {
                "chunk_index": chunk_idx,
                "chunk_text": chunk_text,
                "vector_b64": base64.b64encode(raw_bytes).decode("ascii"),
            }
        )
    return grouped


def export_jsonl(
    store: KnowledgeStore,
    output_path: Path,
    scope: str | None = None,
    include_vectors: bool = False,
    model_id: str | None = None,
) -> int:
    """Export stored knowledge nodes (and optional precomputed vectors) to portable UTF-8 JSONL."""
    target = output_path.expanduser()
    nodes = store.list_all_nodes(scope=scope)
    vec_map = (
        _build_vector_map(store, model_id, scope)
        if include_vectors and model_id
        else {}
    )
    ensure_secure_dir(target.parent)
    with target.open("w", encoding="utf-8") as fh:
        for node in nodes:
            record: dict[str, object] = {
                "path": node.path,
                "kind": node.kind,
                "summary": node.summary,
                "content": node.content,
                "file_path": node.file_path,
                "tags": node.tags,
                "content_hash": node.content_hash,
                "updated_at": node.updated_at,
            }
            if node.path in vec_map:
                record["vectors"] = vec_map[node.path]
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    ensure_secure_file(target)
    return len(nodes)


def export_bundle(
    store: KnowledgeStore,
    output_tar_gz: Path,
    scope: str | None = None,
    include_vectors: bool = False,
    model_id: str | None = None,
) -> dict[str, int]:
    """Export nodes JSONL plus existing referenced files into a portable .tar.gz bundle."""
    target = output_tar_gz.expanduser()
    nodes = store.list_all_nodes(scope=scope)
    vec_map = (
        _build_vector_map(store, model_id, scope)
        if include_vectors and model_id
        else {}
    )
    ensure_secure_dir(target.parent)

    jsonl_lines: list[str] = []
    bundled_files: list[tuple[str, Path]] = []
    for idx, node in enumerate(nodes):
        record: dict[str, object] = {
            "path": node.path,
            "kind": node.kind,
            "summary": node.summary,
            "content": node.content,
            "file_path": node.file_path,
            "tags": node.tags,
            "content_hash": node.content_hash,
            "updated_at": node.updated_at,
        }
        if node.kind in {"file_ref", "image_ref"} and node.file_path:
            src_file = Path(node.file_path).expanduser()
            if src_file.is_file():
                safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", src_file.name).strip("_") or "file"
                arc_name = f"files/{idx}_{safe_name}"
                bundled_files.append((arc_name, src_file))
                record["bundle_relpath"] = arc_name
        if node.path in vec_map:
            record["vectors"] = vec_map[node.path]
        jsonl_lines.append(json.dumps(record, ensure_ascii=False))

    jsonl_bytes = ("\n".join(jsonl_lines) + ("\n" if jsonl_lines else "")).encode("utf-8")
    with tarfile.open(target, "w:gz") as tf:
        manifest_info = tarfile.TarInfo(name="nodes.jsonl")
        manifest_info.size = len(jsonl_bytes)
        tf.addfile(manifest_info, io.BytesIO(jsonl_bytes))
        for arc_name, src_file in bundled_files:
            tf.add(str(src_file), arcname=arc_name, recursive=False)

    ensure_secure_file(target)
    return {"nodes": len(nodes), "files": len(bundled_files)}


def _validate_tar_member(member: tarfile.TarInfo, dest_root: Path) -> Path:
    name = member.name
    if not name or "\x00" in name or name.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", name):
        raise ValidationError(f"Unsafe archive entry path: '{name}'.")
    if member.issym() or member.islnk() or not (member.isfile() or member.isdir()):
        raise ValidationError(f"Unsupported archive entry type for '{name}'.")
    parts = name.replace("\\", "/").split("/")
    if any(part == ".." for part in parts):
        raise ValidationError(f"Archive path traversal rejected: '{name}'.")
    resolved_dest = (dest_root / name).resolve()
    resolved_root = dest_root.resolve()
    if resolved_dest != resolved_root and not resolved_dest.is_relative_to(resolved_root):
        raise ValidationError(f"Archive entry resolves outside target directory: '{name}'.")
    return resolved_dest


def _import_records(
    svc: KnowledgeService,
    records: list[dict[str, object]],
    skip_missing_files: bool = True,
    on_conflict: ConflictStrategy = "overwrite",
    import_vectors: bool = True,
) -> dict[str, int]:
    if on_conflict not in {"overwrite", "skip", "newer"}:
        raise ValidationError(f"Invalid on_conflict strategy: '{on_conflict}'.")

    imported = 0
    skipped = 0
    skipped_conflict = 0
    vectors_restored = 0

    for idx, obj in enumerate(records, start=1):
        path = obj.get("path")
        kind = obj.get("kind", "inline")
        summary = obj.get("summary")
        if not isinstance(path, str) or not isinstance(summary, str) or not isinstance(kind, str):
            raise ValidationError(
                f"Record {idx} must contain string 'path', 'kind', and 'summary'."
            )
        if kind not in {"inline", "file_ref", "image_ref"}:
            raise ValidationError(f"Invalid kind '{kind}' on record {idx}.")

        if on_conflict in {"skip", "newer"}:
            existing = svc.store.get(path)
            if existing is not None:
                if on_conflict == "skip":
                    skipped_conflict += 1
                    continue
                incoming_ts = str(obj.get("updated_at") or "")
                if existing.updated_at and incoming_ts <= existing.updated_at:
                    skipped_conflict += 1
                    continue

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
            raise ValidationError(f"'tags' on record {idx} must be a list.")
        tags = [str(t) for t in tags_raw]

        vec_payload = obj.get("vectors") if import_vectors else None
        has_matching_active_vec = (
            isinstance(vec_payload, dict)
            and str(vec_payload.get("model_id") or "") == svc.config.active_model
            and bool(vec_payload.get("chunks"))
        )

        node = svc.put(
            path=path,
            kind=cast(NodeKind, kind),
            summary=summary,
            content=content,
            file_path=file_path,
            tags=tags,
            auto_embed=not has_matching_active_vec,
        )
        imported += 1

        if isinstance(vec_payload, dict) and isinstance(vec_payload.get("chunks"), list):
            vec_model = str(vec_payload.get("model_id") or "")
            vec_dim = int(vec_payload.get("dim") or 0)
            vec_hash = str(vec_payload.get("content_hash") or "")
            if vec_model and vec_dim > 0 and vec_hash == node.content_hash:
                chunks: list[tuple[int, str, bytes]] = []
                for ch in vec_payload["chunks"]:
                    if not isinstance(ch, dict):
                        continue
                    raw_b = base64.b64decode(str(ch.get("vector_b64") or ""))
                    if len(raw_b) == vec_dim * 4:
                        chunks.append(
                            (int(ch.get("chunk_index", 0)), str(ch.get("chunk_text", "")), raw_b)
                        )
                if chunks:
                    svc.store.replace_chunk_vectors(
                        path=node.path,
                        model_id=vec_model,
                        dim=vec_dim,
                        content_hash=node.content_hash,
                        chunks=chunks,
                    )
                    vectors_restored += 1
            elif svc.config.vector_enabled and has_matching_active_vec:
                # Hash changed (e.g., rewritten file_path on import) — fall back to fresh embed
                svc._maybe_auto_embed(node)

    return {
        "imported": imported,
        "skipped": skipped,
        "skipped_conflict": skipped_conflict,
        "vectors_restored": vectors_restored,
    }


def _parse_jsonl_text(raw_text: str, source_label: str) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for lineno, raw_line in enumerate(raw_text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except ValueError as exc:
            raise ValidationError(
                f"Invalid JSON on line {lineno} of {source_label}: {exc}"
            ) from exc
        if not isinstance(obj, dict):
            raise ValidationError(f"Line {lineno} in {source_label} must be a JSON object.")
        records.append(obj)
    return records


def import_jsonl(
    svc: KnowledgeService,
    input_path: Path,
    skip_missing_files: bool = True,
    on_conflict: ConflictStrategy = "overwrite",
    import_vectors: bool = True,
) -> dict[str, int]:
    """Import nodes from a UTF-8 JSONL file while enforcing security & validation checks."""
    source = input_path.expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"Import file not found: {source}")
    records = _parse_jsonl_text(source.read_text(encoding="utf-8"), str(source))
    return _import_records(
        svc,
        records,
        skip_missing_files=skip_missing_files,
        on_conflict=on_conflict,
        import_vectors=import_vectors,
    )


def _resolve_contained_dest(dest_root: Path, rel_sub: str) -> Path:
    """Resolve rel_sub strictly inside dest_root while rejecting symlinks at any segment."""
    clean = rel_sub.replace("\\", "/").strip()
    if not clean or "\x00" in clean or clean.startswith("/") or re.match(r"^[A-Za-z]:", clean):
        raise ValidationError(f"Unsafe relative destination path: '{rel_sub}'.")
    parts = clean.split("/")
    if any(p in {"", ".", ".."} for p in parts):
        raise ValidationError(f"Unsafe relative destination path segments: '{rel_sub}'.")

    cur = dest_root
    if cur.is_symlink():
        raise ValidationError(f"Destination root must not be a symlink: '{cur}'.")
    for part in parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValidationError(f"Refusing to traverse or overwrite symlink: '{cur}'.")

    resolved_root = dest_root.resolve()
    resolved_dest = cur.resolve()
    if not resolved_dest.is_relative_to(resolved_root):
        raise ValidationError(f"Destination escapes target directory: '{rel_sub}'.")
    return resolved_dest


def import_bundle(
    svc: KnowledgeService,
    bundle_path: Path,
    files_dest_dir: Path | None = None,
    skip_missing_files: bool = True,
    on_conflict: ConflictStrategy = "overwrite",
    import_vectors: bool = True,
    max_members: int = DEFAULT_MAX_BUNDLE_MEMBERS,
    max_total_bytes: int = DEFAULT_MAX_BUNDLE_BYTES,
) -> dict[str, int]:
    """Import nodes and bundled local files safely from a portable .tar.gz archive."""
    archive = bundle_path.expanduser()
    if not archive.is_file():
        raise FileNotFoundError(f"Bundle archive not found: {archive}")

    target_files_root = (
        files_dest_dir.expanduser()
        if files_dest_dir is not None
        else (default_data_dir() / "imported_files")
    )
    if target_files_root.is_symlink():
        raise ValidationError(f"Target files directory must not be a symlink: '{target_files_root}'.")
    ensure_secure_dir(target_files_root)
    resolved_target_root = target_files_root.resolve()

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        resolved_tmp_root = tmp_root.resolve()
        total_bytes = 0
        with tarfile.open(archive, "r:gz") as tf:
            members = tf.getmembers()
            if len(members) > max_members:
                raise ValidationError(
                    f"Bundle archive exceeds maximum members limit ({len(members)} > {max_members})."
                )
            for member in members:
                _validate_tar_member(member, tmp_root)
                if member.size < 0 or member.size > max_total_bytes:
                    raise ValidationError(
                        f"Archive member '{member.name}' exceeds maximum extracted bytes limit ({max_total_bytes})."
                    )
            for member in members:
                dest_path = _validate_tar_member(member, tmp_root)
                if member.isdir():
                    dest_path.mkdir(parents=True, exist_ok=True)
                else:
                    dest_path.parent.mkdir(parents=True, exist_ok=True)
                    src_fh = tf.extractfile(member)
                    if src_fh is not None:
                        with src_fh, dest_path.open("wb") as out_fh:
                            while chunk := src_fh.read(65536):
                                total_bytes += len(chunk)
                                if total_bytes > max_total_bytes:
                                    raise ValidationError(
                                        f"Bundle archive exceeds maximum extracted bytes limit ({max_total_bytes})."
                                    )
                                out_fh.write(chunk)

        manifest = tmp_root / "nodes.jsonl"
        if not manifest.is_file():
            raise ValidationError(f"Bundle archive missing 'nodes.jsonl': {archive}")

        records = _parse_jsonl_text(manifest.read_text(encoding="utf-8"), str(archive))
        for rec in records:
            rel = rec.get("bundle_relpath")
            if isinstance(rel, str) and rel.strip():
                clean_rel = rel.replace("\\", "/").lstrip("/")
                if ".." in clean_rel.split("/") or not clean_rel.startswith("files/"):
                    raise ValidationError(f"Unsafe bundle_relpath in manifest: '{rel}'.")
                src_extracted = (tmp_root / clean_rel).resolve()
                if not src_extracted.is_relative_to(resolved_tmp_root):
                    raise ValidationError(f"Archive entry resolves outside staging directory: '{rel}'.")
                if src_extracted.is_file():
                    rel_sub = clean_rel.split("/", 1)[1]
                    final_dest = _resolve_contained_dest(target_files_root, rel_sub)
                    if not final_dest.is_relative_to(resolved_target_root):
                        raise ValidationError(f"Destination escapes target directory: '{rel_sub}'.")
                    ensure_secure_dir(final_dest.parent)
                    tmp_copy = final_dest.with_name(f".{final_dest.name}.tmp.{os.getpid()}")
                    shutil.copy2(src_extracted, tmp_copy)
                    os.replace(tmp_copy, final_dest)
                    ensure_secure_file(final_dest)
                    rec["file_path"] = str(final_dest)

    if os.name == "posix":
        ensure_secure_dir(target_files_root)

    return _import_records(
        svc,
        records,
        skip_missing_files=skip_missing_files,
        on_conflict=on_conflict,
        import_vectors=import_vectors,
    )
