from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from kmem.config import ensure_secure_dir, ensure_secure_file
from kmem.models import KnowledgeNode, NodeKind, SearchHit
from kmem.security import ValidationError, sanitize_fts_query, validate_virtual_path

_log = logging.getLogger(__name__)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _path_prefix_pattern(path: str) -> str:
    escaped = path.replace("!", "!!").replace("%", "!%").replace("_", "!_")
    return f"{escaped}/%"


def compute_content_hash(
    summary: str,
    content: str | None,
    tags: list[str],
    kind: str | None = None,
    file_path: str | None = None,
) -> str:
    canonical = json.dumps(
        {
            "kind": kind or "",
            "summary": summary,
            "content": content or "",
            "file_path": file_path or "",
            "tags": tags,
        },
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class KnowledgeStore:
    """SQLite WAL + FTS5 + per-model vector store for hierarchical knowledge nodes."""

    def __init__(self, db_path: Path, max_depth: int = 4) -> None:
        self.db_path = db_path
        self.max_depth = max_depth
        ensure_secure_dir(db_path.parent)
        self._conn = sqlite3.connect(str(db_path), timeout=5.0)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        ensure_secure_file(db_path)

    def _configure_journal_mode(self) -> str:
        requested = os.environ.get("KMEM_SQLITE_JOURNAL_MODE", "WAL").strip().upper()
        if requested not in {"WAL", "DELETE"}:
            requested = "WAL"
        if requested == "WAL":
            try:
                row = self._conn.execute("PRAGMA journal_mode=WAL;").fetchone()
                mode = str(row[0]).upper() if row else "WAL"
                if mode == "WAL":
                    return mode
                _log.warning("SQLite returned journal_mode=%s instead of WAL.", mode)
                return mode
            except sqlite3.OperationalError as exc:
                _log.warning(
                    "SQLite WAL mode failed (%s); falling back to DELETE mode.", exc
                )
        row = self._conn.execute("PRAGMA journal_mode=DELETE;").fetchone()
        return str(row[0]).upper() if row else "DELETE"

    def _init_schema(self) -> None:
        self.journal_mode = self._configure_journal_mode()
        try:
            self._conn.executescript(
                """
                PRAGMA synchronous=NORMAL;
                PRAGMA foreign_keys=ON;
                PRAGMA busy_timeout=5000;

                CREATE TABLE IF NOT EXISTS nodes (
                    path TEXT PRIMARY KEY,
                    root TEXT NOT NULL,
                    parent TEXT NOT NULL,
                    depth INTEGER NOT NULL,
                    kind TEXT NOT NULL CHECK(kind IN ('inline', 'file_ref', 'image_ref')),
                    summary TEXT NOT NULL,
                    content TEXT,
                    file_path TEXT,
                    tags_json TEXT NOT NULL DEFAULT '[]',
                    content_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_nodes_root ON nodes(root);
                CREATE INDEX IF NOT EXISTS idx_nodes_parent ON nodes(parent);

                CREATE VIRTUAL TABLE IF NOT EXISTS nodes_fts USING fts5(
                    path UNINDEXED,
                    summary,
                    content,
                    tags,
                    tokenize='unicode61'
                );

                CREATE TABLE IF NOT EXISTS node_vectors (
                    path TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    content_hash TEXT NOT NULL,
                    vector BLOB NOT NULL,
                    embedded_at TEXT NOT NULL,
                    PRIMARY KEY (path, model_id),
                    FOREIGN KEY (path) REFERENCES nodes(path) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_vectors_model ON node_vectors(model_id);
                """
            )
            self._conn.commit()
        except sqlite3.OperationalError as exc:
            if "fts5" in str(exc).lower():
                raise RuntimeError(
                    "SQLite FTS5 extension is required by kmem but not available in this Python/SQLite build."
                ) from exc
            raise

    def close(self) -> None:
        self._conn.close()

    def put(
        self,
        path: str,
        kind: NodeKind,
        summary: str,
        content: str | None = None,
        file_path: str | None = None,
        tags: list[str] | None = None,
    ) -> KnowledgeNode:
        norm_path = validate_virtual_path(path, max_depth=self.max_depth)
        clean_summary = summary.strip()
        if not clean_summary:
            raise ValidationError("Summary must not be empty.")

        if kind == "inline" and content is None:
            content = ""
        elif kind == "file_ref" and not file_path:
            raise ValidationError("file_ref requires file_path.")
        elif kind == "image_ref":
            if not file_path:
                raise ValidationError("image_ref requires file_path.")
            if content is not None:
                raise ValidationError(
                    "image_ref must store file_path + summary only, not inline content."
                )

        norm_tags = sorted({t.strip().lower() for t in (tags or []) if t.strip()})
        parts = norm_path.split("/")
        root = parts[0]
        parent = "/".join(parts[:-1])
        depth = len(parts)
        now = _utc_now()
        content_hash = compute_content_hash(
            clean_summary,
            content,
            norm_tags,
            kind=kind,
            file_path=file_path,
        )
        tags_json = json.dumps(norm_tags, ensure_ascii=False)
        tags_text = " ".join(norm_tags)

        with self._conn:
            existing = self._conn.execute(
                "SELECT created_at FROM nodes WHERE path = ?", (norm_path,)
            ).fetchone()
            created_at = existing["created_at"] if existing else now

            self._conn.execute(
                """
                INSERT INTO nodes(
                    path, root, parent, depth, kind, summary, content,
                    file_path, tags_json, content_hash, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(path) DO UPDATE SET
                    root=excluded.root,
                    parent=excluded.parent,
                    depth=excluded.depth,
                    kind=excluded.kind,
                    summary=excluded.summary,
                    content=excluded.content,
                    file_path=excluded.file_path,
                    tags_json=excluded.tags_json,
                    content_hash=excluded.content_hash,
                    updated_at=excluded.updated_at
                """,
                (
                    norm_path,
                    root,
                    parent,
                    depth,
                    kind,
                    clean_summary,
                    content,
                    file_path,
                    tags_json,
                    content_hash,
                    created_at,
                    now,
                ),
            )
            self._conn.execute("DELETE FROM nodes_fts WHERE path = ?", (norm_path,))
            self._conn.execute(
                "INSERT INTO nodes_fts(path, summary, content, tags) VALUES (?, ?, ?, ?)",
                (norm_path, clean_summary, content or "", tags_text),
            )

        return KnowledgeNode(
            path=norm_path,
            kind=kind,
            summary=clean_summary,
            content=content,
            file_path=file_path,
            tags=norm_tags,
            content_hash=content_hash,
            updated_at=now,
        )

    def _row_to_node(self, row: sqlite3.Row) -> KnowledgeNode:
        return KnowledgeNode(
            path=row["path"],
            kind=row["kind"],
            summary=row["summary"],
            content=row["content"],
            file_path=row["file_path"],
            tags=json.loads(row["tags_json"]),
            content_hash=row["content_hash"],
            updated_at=row["updated_at"],
        )

    def get(self, path: str) -> KnowledgeNode | None:
        norm_path = validate_virtual_path(path, max_depth=self.max_depth)
        row = self._conn.execute(
            "SELECT * FROM nodes WHERE path = ?", (norm_path,)
        ).fetchone()
        return self._row_to_node(row) if row else None

    def delete(self, path: str, recursive: bool = False) -> int:
        norm_path = validate_virtual_path(path, max_depth=self.max_depth)
        with self._conn:
            if recursive:
                cur = self._conn.execute(
                    "DELETE FROM nodes WHERE path = ? OR path LIKE ? ESCAPE '!'",
                    (norm_path, _path_prefix_pattern(norm_path)),
                )
                self._conn.execute(
                    "DELETE FROM nodes_fts WHERE path = ? OR path LIKE ? ESCAPE '!'",
                    (norm_path, _path_prefix_pattern(norm_path)),
                )
            else:
                cur = self._conn.execute("DELETE FROM nodes WHERE path = ?", (norm_path,))
                self._conn.execute("DELETE FROM nodes_fts WHERE path = ?", (norm_path,))
        return int(cur.rowcount)

    def list_children(
        self, prefix: str = "", depth: int = 1, collapse: bool = True
    ) -> list[dict[str, object]]:
        """List children below prefix, auto-collapsing single-branch chains."""
        clean = prefix.strip().strip("/")
        if clean:
            clean = validate_virtual_path(clean, max_depth=self.max_depth)
            rows = self._conn.execute(
                "SELECT path, kind, summary FROM nodes WHERE path = ? OR path LIKE ? ESCAPE '!' ORDER BY path",
                (clean, _path_prefix_pattern(clean)),
            ).fetchall()
            prefix_depth = len(clean.split("/"))
        else:
            rows = self._conn.execute(
                "SELECT path, kind, summary FROM nodes ORDER BY path"
            ).fetchall()
            prefix_depth = 0

        buckets: dict[str, dict[str, object]] = {}
        bucket_rows: dict[str, list[sqlite3.Row]] = {}
        for row in rows:
            parts = row["path"].split("/")
            if len(parts) <= prefix_depth:
                continue
            seg = parts[prefix_depth]
            child_path = f"{clean}/{seg}" if clean else seg
            entry = buckets.setdefault(
                seg,
                {
                    "name": seg,
                    "path": child_path,
                    "count": 0,
                    "is_leaf": False,
                    "summary": "",
                    "kind": "",
                },
            )
            entry["count"] = int(entry["count"]) + 1
            bucket_rows.setdefault(seg, []).append(row)
            if len(parts) == prefix_depth + 1:
                entry["is_leaf"] = True
                entry["summary"] = row["summary"]
                entry["kind"] = row["kind"]

        if collapse:
            for seg, entry in buckets.items():
                if entry["is_leaf"]:
                    continue
                sub_rows = bucket_rows[seg]
                split_paths = [r["path"].split("/") for r in sub_rows]
                min_len = min(len(p) for p in split_paths)
                common_len = prefix_depth + 1
                while common_len < min_len:
                    candidate = split_paths[0][common_len]
                    if all(p[common_len] == candidate for p in split_paths):
                        common_len += 1
                    else:
                        break
                if common_len > prefix_depth + 1:
                    collapsed_path = "/".join(split_paths[0][:common_len])
                    entry["path"] = collapsed_path
                    if len(sub_rows) == 1 and len(split_paths[0]) == common_len:
                        entry["is_leaf"] = True
                        entry["summary"] = sub_rows[0]["summary"]
                        entry["kind"] = sub_rows[0]["kind"]

        max_lvl = max(1, min(depth, self.max_depth))
        if max_lvl == 1:
            return list(buckets.values())

        expanded: list[dict[str, object]] = []
        for entry in buckets.values():
            expanded.append(entry)
            if not entry["is_leaf"] or int(entry["count"]) > 1:
                expanded.extend(
                    self.list_children(
                        str(entry["path"]), depth=max_lvl - 1, collapse=collapse
                    )
                )
        return expanded

    def fts_search(
        self, query: str, scope: str | None = None, limit: int = 5
    ) -> list[SearchHit]:
        safe_q = sanitize_fts_query(query)
        if not safe_q:
            return []

        params: list[object] = [safe_q]
        scope_sql = ""
        if scope:
            norm_scope = validate_virtual_path(scope, max_depth=self.max_depth)
            scope_sql = " AND (n.path = ? OR n.path LIKE ? ESCAPE '!')"
            params.extend([norm_scope, _path_prefix_pattern(norm_scope)])

        params.append(max(1, limit))

        sql = f"""
            SELECT
                n.path,
                n.kind,
                n.summary,
                n.content,
                n.file_path,
                bm25(nodes_fts) AS rank
            FROM nodes_fts
            JOIN nodes n ON n.path = nodes_fts.path
            WHERE nodes_fts MATCH ?{scope_sql}
            ORDER BY rank ASC
            LIMIT ?
        """
        rows = self._conn.execute(sql, params).fetchall()
        hits: list[SearchHit] = []
        for row in rows:
            raw_rank = float(row["rank"])
            # SQLite bm25() returns negative scores where more negative = better match.
            score = 1.0 / (1.0 + max(0.0, raw_rank)) if raw_rank >= 0 else min(1.0, abs(raw_rank) / (1.0 + abs(raw_rank)))
            snippet_src = row["content"] or row["file_path"] or row["summary"]
            snippet = " ".join(str(snippet_src).split())[:120]
            hits.append(
                SearchHit(
                    path=row["path"],
                    kind=row["kind"],
                    summary=row["summary"],
                    snippet=snippet,
                    score=round(score, 4),
                    source="fts",
                )
            )
        return hits

    def get_pending_for_model(
        self, model_id: str, scope: str | None = None, limit: int = 50
    ) -> list[KnowledgeNode]:
        params: list[object] = [model_id]
        scope_sql = ""
        if scope:
            norm_scope = validate_virtual_path(scope, max_depth=self.max_depth)
            scope_sql = " AND (n.path = ? OR n.path LIKE ? ESCAPE '!')"
            params.extend([norm_scope, _path_prefix_pattern(norm_scope)])
        params.append(max(1, limit))

        rows = self._conn.execute(
            f"""
            SELECT n.*
            FROM nodes n
            LEFT JOIN node_vectors v
                ON v.path = n.path AND v.model_id = ?
            WHERE (v.path IS NULL OR v.content_hash != n.content_hash){scope_sql}
            ORDER BY n.updated_at DESC
            LIMIT ?
            """,
            params,
        ).fetchall()
        return [self._row_to_node(r) for r in rows]

    def upsert_vector(
        self,
        path: str,
        model_id: str,
        dim: int,
        content_hash: str,
        vector_bytes: bytes,
    ) -> None:
        now = _utc_now()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO node_vectors(path, model_id, dim, content_hash, vector, embedded_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(path, model_id) DO UPDATE SET
                    dim=excluded.dim,
                    content_hash=excluded.content_hash,
                    vector=excluded.vector,
                    embedded_at=excluded.embedded_at
                """,
                (path, model_id, dim, content_hash, vector_bytes, now),
            )

    def get_vectors_for_model(
        self, model_id: str, scope: str | None = None
    ) -> list[tuple[KnowledgeNode, bytes]]:
        params: list[object] = [model_id]
        scope_sql = ""
        if scope:
            norm_scope = validate_virtual_path(scope, max_depth=self.max_depth)
            scope_sql = " AND (n.path = ? OR n.path LIKE ? ESCAPE '!')"
            params.extend([norm_scope, _path_prefix_pattern(norm_scope)])

        rows = self._conn.execute(
            f"""
            SELECT n.*, v.vector
            FROM node_vectors v
            JOIN nodes n ON n.path = v.path
            WHERE v.model_id = ? AND v.content_hash = n.content_hash{scope_sql}
            """,
            params,
        ).fetchall()
        return [(self._row_to_node(r), bytes(r["vector"])) for r in rows]

    def get_stats(self, model_id: str) -> dict[str, int]:
        row = self._conn.execute(
            """
            SELECT
                COUNT(n.path) AS total,
                SUM(CASE WHEN v.path IS NOT NULL AND v.content_hash = n.content_hash THEN 1 ELSE 0 END) AS embedded,
                SUM(CASE WHEN v.path IS NULL THEN 1 ELSE 0 END) AS pending,
                SUM(CASE WHEN v.path IS NOT NULL AND v.content_hash != n.content_hash THEN 1 ELSE 0 END) AS stale
            FROM nodes n
            LEFT JOIN node_vectors v
                ON v.path = n.path AND v.model_id = ?
            """,
            (model_id,),
        ).fetchone()
        return {
            "total": int(row["total"] or 0),
            "embedded": int(row["embedded"] or 0),
            "pending": int(row["pending"] or 0),
            "stale": int(row["stale"] or 0),
        }
