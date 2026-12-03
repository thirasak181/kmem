from __future__ import annotations

import logging
import re
import sqlite3
import struct
from typing import Protocol

from kmem.models import KnowledgeNode
from kmem.security import validate_virtual_path
from kmem.storage import KnowledgeStore, _path_prefix_pattern

_LOG = logging.getLogger(__name__)


class VectorIndex(Protocol):
    """Protocol for pluggable chunk-level vector similarity backends."""

    def has_vectors(self, model_id: str, scope: str | None = None) -> bool:
        ...

    def search(
        self,
        query_vec: list[float],
        model_id: str,
        scope: str | None = None,
        top_k: int = 15,
        min_score: float = 0.25,
    ) -> list[tuple[KnowledgeNode, float, str]]:
        ...


def _unpack_f32(raw: bytes) -> list[float]:
    cnt = len(raw) // 4
    return list(struct.unpack(f"<{cnt}f", raw))


def _cosine_sim_py(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b, strict=True))


def batch_cosine_sims(query_vec: list[float], candidate_vecs: list[bytes]) -> list[float]:
    if not candidate_vecs:
        return []
    expected_bytes = len(query_vec) * 4
    try:
        import numpy as np

        valid_indices: list[int] = []
        valid_arrays = []
        for idx, raw in enumerate(candidate_vecs):
            if len(raw) == expected_bytes:
                valid_indices.append(idx)
                valid_arrays.append(np.frombuffer(raw, dtype="<f4"))
        sims = [0.0] * len(candidate_vecs)
        if valid_arrays:
            mat = np.vstack(valid_arrays)
            q = np.asarray(query_vec, dtype=np.float32)
            scores = (mat @ q).tolist()
            for idx, score in zip(valid_indices, scores, strict=True):
                sims[idx] = float(score)
        return sims
    except ModuleNotFoundError:
        return [_cosine_sim_py(query_vec, _unpack_f32(raw)) for raw in candidate_vecs]


def sqlite_vec_status() -> tuple[bool, str]:
    """Check whether sqlite-vec can be loaded safely in this Python/SQLite runtime."""
    conn = sqlite3.connect(":memory:")
    try:
        if not hasattr(conn, "enable_load_extension"):
            return (
                False,
                "SQLite connection lacks enable_load_extension (on macOS use Homebrew Python)",
            )
        try:
            import sqlite_vec  # type: ignore[import-not-found]
        except ModuleNotFoundError:
            return (
                False,
                'not installed (install with: pip install "kmem[vector-ann]")',
            )
        try:
            conn.enable_load_extension(True)
            sqlite_vec.load(conn)
            row = conn.execute("SELECT vec_version()").fetchone()
            ver = str(row[0]) if row else "unknown"
            return True, f"OK (sqlite-vec={ver})"
        except (AttributeError, sqlite3.Error, OSError) as exc:
            return False, f"LOAD FAILED ({exc})"
        finally:
            try:
                conn.enable_load_extension(False)
            except sqlite3.Error:
                pass
    finally:
        conn.close()


class NumpyVectorIndex:
    """In-memory vectorized NumPy (with pure-Python fallback) cosine similarity index."""

    def __init__(self, store: KnowledgeStore) -> None:
        self.store = store

    def has_vectors(self, model_id: str, scope: str | None = None) -> bool:
        return bool(self.store.get_chunk_vectors_for_model(model_id, scope=scope))

    def search(
        self,
        query_vec: list[float],
        model_id: str,
        scope: str | None = None,
        top_k: int = 15,
        min_score: float = 0.25,
    ) -> list[tuple[KnowledgeNode, float, str]]:
        chunk_rows = self.store.get_chunk_vectors_for_model(model_id, scope=scope)
        if not chunk_rows:
            return []
        sims = batch_cosine_sims(query_vec, [row[3] for row in chunk_rows])
        best_per_path: dict[str, tuple[KnowledgeNode, float, str]] = {}
        for (node, _chunk_idx, chunk_text, _raw), sim in zip(chunk_rows, sims, strict=True):
            prev = best_per_path.get(node.path)
            if prev is None or sim > prev[1]:
                best_per_path[node.path] = (node, sim, chunk_text)
        filtered = [
            item for item in best_per_path.values() if item[1] >= min_score
        ]
        filtered.sort(key=lambda item: item[1], reverse=True)
        return filtered[:top_k]


class SqliteVecIndex:
    """Optional single-file SQLite ANN vector index via sqlite-vec (`vec0`), with NumPy fallback."""

    def __init__(self, store: KnowledgeStore) -> None:
        self.store = store
        self._fallback = NumpyVectorIndex(store)
        self._ensure_extension_loaded()

    def _ensure_extension_loaded(self) -> None:
        conn = self.store._conn
        if not hasattr(conn, "enable_load_extension"):
            raise AttributeError("SQLite connection does not support enable_load_extension")
        import sqlite_vec  # type: ignore[import-not-found]

        try:
            conn.enable_load_extension(True)
            sqlite_vec.load(conn)
        finally:
            try:
                conn.enable_load_extension(False)
            except sqlite3.Error:
                pass

    def has_vectors(self, model_id: str, scope: str | None = None) -> bool:
        return self._fallback.has_vectors(model_id, scope=scope)

    def _table_name(self, model_id: str, dim: int) -> str:
        safe = re.sub(r"[^a-zA-Z0-9_]", "_", model_id).strip("_") or "model"
        return f"vec_chunks_{safe}_{dim}"

    def search(
        self,
        query_vec: list[float],
        model_id: str,
        scope: str | None = None,
        top_k: int = 15,
        min_score: float = 0.25,
    ) -> list[tuple[KnowledgeNode, float, str]]:
        try:
            dim = len(query_vec)
            tbl = self._table_name(model_id, dim)
            conn = self.store._conn
            with conn:
                conn.execute(
                    f"CREATE VIRTUAL TABLE IF NOT EXISTS {tbl} USING vec0("
                    f"chunk_rowid INTEGER PRIMARY KEY, embedding float[{dim}] distance_metric=cosine)"
                )
                conn.execute(
                    f"DELETE FROM {tbl} WHERE chunk_rowid NOT IN ("
                    "SELECT cv.rowid FROM node_chunk_vectors cv JOIN nodes n ON n.path = cv.path "
                    "WHERE cv.model_id = ? AND cv.dim = ? AND cv.content_hash = n.content_hash)",
                    (model_id, dim),
                )
                missing = conn.execute(
                    f"SELECT cv.rowid, cv.vector FROM node_chunk_vectors cv "
                    "JOIN nodes n ON n.path = cv.path "
                    "WHERE cv.model_id = ? AND cv.dim = ? AND cv.content_hash = n.content_hash "
                    f"AND cv.rowid NOT IN (SELECT chunk_rowid FROM {tbl})",
                    (model_id, dim),
                ).fetchall()
                if missing:
                    conn.executemany(
                        f"INSERT INTO {tbl}(chunk_rowid, embedding) VALUES (?, ?)",
                        [(int(r["rowid"]), bytes(r["vector"])) for r in missing],
                    )

            q_blob = struct.pack(f"<{dim}f", *query_vec)
            ann_k = max(top_k * 6, 60) if scope else max(top_k * 3, 25)
            ann_rows = conn.execute(
                f"SELECT chunk_rowid, distance FROM {tbl} WHERE embedding MATCH ? AND k = ?",
                (q_blob, ann_k),
            ).fetchall()
            if not ann_rows:
                return self._fallback.search(query_vec, model_id, scope=scope, top_k=top_k, min_score=min_score)

            rowid_to_sim = {
                int(r["chunk_rowid"]): max(-1.0, 1.0 - float(r["distance"]))
                for r in ann_rows
            }
            placeholders = ",".join("?" for _ in rowid_to_sim)
            params: list[object] = [*rowid_to_sim.keys()]
            scope_sql = ""
            if scope:
                norm_scope = validate_virtual_path(scope, max_depth=self.store.max_depth)
                scope_sql = " AND (n.path = ? OR n.path LIKE ? ESCAPE '!')"
                params.extend([norm_scope, _path_prefix_pattern(norm_scope)])

            meta_rows = conn.execute(
                f"SELECT cv.rowid AS cid, cv.chunk_text, n.* FROM node_chunk_vectors cv "
                f"JOIN nodes n ON n.path = cv.path "
                f"WHERE cv.rowid IN ({placeholders}){scope_sql}",
                params,
            ).fetchall()

            best_per_path: dict[str, tuple[KnowledgeNode, float, str]] = {}
            for r in meta_rows:
                sim = rowid_to_sim.get(int(r["cid"]), 0.0)
                if sim < min_score:
                    continue
                node = self.store._row_to_node(r)
                prev = best_per_path.get(node.path)
                if prev is None or sim > prev[1]:
                    best_per_path[node.path] = (node, sim, str(r["chunk_text"]))
            results = sorted(best_per_path.values(), key=lambda item: item[1], reverse=True)
            return results[:top_k]
        except Exception as exc:
            _LOG.warning("sqlite-vec search failed (%s); falling back to NumPy index.", exc)
            return self._fallback.search(
                query_vec, model_id, scope=scope, top_k=top_k, min_score=min_score
            )


def create_vector_index(
    backend: str,
    store: KnowledgeStore,
    ann_threshold: int = 5000,
) -> VectorIndex:
    """Create the requested VectorIndex with safe fallback to NumpyVectorIndex."""
    key = (backend or "auto").strip().lower()
    if key == "numpy":
        return NumpyVectorIndex(store)
    if key == "sqlite_vec":
        try:
            return SqliteVecIndex(store)
        except (ImportError, AttributeError, sqlite3.Error, OSError) as exc:
            _LOG.warning("sqlite-vec unavailable (%s); falling back to NumPy index.", exc)
            return NumpyVectorIndex(store)

    # "auto": stay lean in-memory NumPy below ann_threshold chunks; escalate cleanly above
    try:
        row = store._conn.execute("SELECT COUNT(*) FROM node_chunk_vectors").fetchone()
        cnt = int(row[0]) if row else 0
        if cnt >= ann_threshold:
            return SqliteVecIndex(store)
    except Exception:
        pass
    return NumpyVectorIndex(store)
