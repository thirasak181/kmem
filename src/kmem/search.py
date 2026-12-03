from __future__ import annotations

import logging
import struct
from collections.abc import Callable

from kmem.config import KmemConfig
from kmem.embedder import Embedder, create_embedder
from kmem.models import KnowledgeNode, ModelSpec, NodeKind, SearchHit, SearchMode
from kmem.security import ValidationError, check_no_secrets, validate_local_file_path
from kmem.storage import KnowledgeStore

_LOGGER = logging.getLogger(__name__)


def _unpack_f32(raw: bytes) -> list[float]:
    count = len(raw) // 4
    return list(struct.unpack(f"<{count}f", raw))


def _cosine_sim(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b, strict=True))


def _node_to_embed_text(node: KnowledgeNode) -> str:
    parts = [node.summary]
    if node.tags:
        parts.append("tags: " + ", ".join(node.tags))
    if node.content:
        parts.append(node.content)
    elif node.file_path:
        parts.append(f"file: {node.file_path}")
    return "\n".join(parts)


def _chunk_text(
    text: str, chunk_chars: int = 900, overlap: int = 150
) -> list[str]:
    clean = text.strip()
    if not clean:
        return []
    if len(clean) <= chunk_chars:
        return [clean]

    safe_overlap = max(0, min(overlap, chunk_chars // 2))
    chunks: list[str] = []
    start = 0
    total = len(clean)
    while start < total:
        end = min(total, start + chunk_chars)
        if end < total:
            search_start = max(start + (chunk_chars // 2), end - 150)
            split_pos = -1
            for sep in ("\n", " "):
                pos = clean.rfind(sep, search_start, end)
                if pos > split_pos:
                    split_pos = pos
            if split_pos > start:
                end = split_pos
        piece = clean[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= total:
            break
        next_start = max(start + 1, end - safe_overlap)
        start = next_start
    return chunks


def _node_to_embed_chunks(
    node: KnowledgeNode, chunk_chars: int = 900, overlap: int = 150
) -> list[str]:
    full_text = _node_to_embed_text(node)
    if len(full_text) <= chunk_chars:
        return [full_text]

    raw_chunks = _chunk_text(full_text, chunk_chars=chunk_chars, overlap=overlap)
    if len(raw_chunks) <= 1:
        return raw_chunks or [full_text]
    out = [raw_chunks[0]]
    prefix = f"{node.summary}\n"
    for chunk in raw_chunks[1:]:
        out.append(chunk if chunk.startswith(prefix) else prefix + chunk)
    return out


def _batch_cosine_sims(
    query_vec: list[float], candidate_vecs: list[bytes]
) -> list[float]:
    if not candidate_vecs:
        return []
    dim = len(query_vec)
    expected_bytes = dim * 4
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
        return [_cosine_sim(query_vec, _unpack_f32(raw)) for raw in candidate_vecs]


class KnowledgeService:
    """High-level multi-layer RAG operations enforcing security, CPU-saving mode, and RRF."""

    def __init__(
        self,
        store: KnowledgeStore,
        config: KmemConfig,
        embedder_factory: Callable[[ModelSpec], Embedder] | None = None,
    ) -> None:
        self.store = store
        self.config = config
        self._embedder_factory = embedder_factory or create_embedder
        self._embedder_cache: dict[str, Embedder] = {}

    def _get_embedder(self, model_id: str | None = None) -> Embedder:
        target = model_id or self.config.active_model
        if target not in self._embedder_cache:
            if target not in self.config.models:
                raise ValueError(f"Unknown model '{target}' in configuration.")
            spec = self.config.models[target]
            if self._embedder_factory is create_embedder:
                self._embedder_cache[target] = create_embedder(
                    spec,
                    onnx_providers=self.config.onnx_providers,
                    onnx_threads=self.config.onnx_threads,
                )
            else:
                self._embedder_cache[target] = self._embedder_factory(spec)
        return self._embedder_cache[target]

    def ls(self, prefix: str = "", depth: int = 1) -> list[dict[str, object]]:
        return self.store.list_children(prefix, depth=depth)

    def get(self, path: str) -> KnowledgeNode | None:
        return self.store.get(path)

    def get_many(self, paths: list[str]) -> list[tuple[str, KnowledgeNode | None]]:
        return [(p, self.store.get(p)) for p in paths]

    def _maybe_auto_embed(self, node: KnowledgeNode) -> None:
        if not self.config.vector_enabled:
            return
        try:
            embedder = self._get_embedder(self.config.active_model)
            chunk_texts = _node_to_embed_chunks(node)
            vectors = embedder.embed_texts(chunk_texts, is_query=False)
            chunks_payload = [
                (idx, text, vec_bytes)
                for idx, (text, vec_bytes) in enumerate(
                    zip(chunk_texts, vectors, strict=True)
                )
            ]
            self.store.replace_chunk_vectors(
                path=node.path,
                model_id=embedder.model_id,
                dim=embedder.dim,
                content_hash=node.content_hash,
                chunks=chunks_payload,
            )
        except (FileNotFoundError, RuntimeError, ValueError, OSError) as exc:
            # Keep node safely stored in FTS5 as pending if weights/deps are unavailable.
            _LOGGER.warning(
                "vector embedding deferred for %s; node remains saved in FTS5 and pending: %s",
                node.path,
                exc,
            )

    def _validate_and_persist(
        self,
        path: str,
        kind: NodeKind,
        summary: str,
        content: str | None,
        file_path: str | None,
        tags: list[str] | None,
        validate_file: bool = True,
        auto_embed: bool = True,
    ) -> KnowledgeNode:
        if not self.config.allow_secrets:
            check_no_secrets(summary)
            if content:
                check_no_secrets(content)
            for tag in tags or []:
                check_no_secrets(tag)
            if file_path is not None:
                check_no_secrets(file_path)

        resolved_file = file_path
        if file_path is not None and validate_file:
            resolved_file = str(
                validate_local_file_path(
                    file_path, allowed_roots=self.config.allowed_file_roots or None
                )
            )

        node = self.store.put(
            path=path,
            kind=kind,
            summary=summary,
            content=content,
            file_path=resolved_file,
            tags=tags,
        )
        if auto_embed:
            self._maybe_auto_embed(node)
        return node

    def put(
        self,
        path: str,
        kind: NodeKind,
        summary: str,
        content: str | None = None,
        file_path: str | None = None,
        tags: list[str] | None = None,
        auto_embed: bool = True,
    ) -> KnowledgeNode:
        return self._validate_and_persist(
            path=path,
            kind=kind,
            summary=summary,
            content=content,
            file_path=file_path,
            tags=tags,
            validate_file=True,
            auto_embed=auto_embed,
        )

    def edit(
        self,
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
    ) -> KnowledgeNode:
        node = self.store.get(path)
        if node is None:
            raise FileNotFoundError(f"not found: {path}")

        if all(
            v is None
            for v in (summary, content, append, old_text, new_text, file_path, tags, add_tags, remove_tags)
        ):
            raise ValidationError("Specify at least one field to edit.")

        if (old_text is None) != (new_text is None):
            raise ValidationError("Both old_text and new_text are required for targeted replacement.")

        if content is not None and (append is not None or old_text is not None):
            raise ValidationError("Cannot combine full content replacement with append or old_text.")

        if node.kind == "image_ref" and any(v is not None for v in (content, append, old_text)):
            raise ValidationError("image_ref cannot have inline content.")

        next_summary = summary if summary is not None else node.summary
        if content is not None:
            next_content: str | None = content
        elif old_text is not None:
            existing_body = node.content or ""
            if not old_text or old_text not in existing_body:
                raise ValidationError("old_text not found in existing content.")
            next_content = existing_body.replace(old_text, new_text or "", 1)
        elif append is not None:
            existing_body = node.content or ""
            next_content = f"{existing_body}\n{append}" if existing_body else append
        else:
            next_content = node.content

        next_tags = list(tags) if tags is not None else list(node.tags)
        if add_tags:
            next_tags.extend(add_tags)
        if remove_tags:
            rm_set = {t.strip().lower() for t in remove_tags if t.strip()}
            next_tags = [t for t in next_tags if t.strip().lower() not in rm_set]

        return self._validate_and_persist(
            path=node.path,
            kind=node.kind,
            summary=next_summary,
            content=next_content,
            file_path=file_path if file_path is not None else node.file_path,
            tags=next_tags,
            validate_file=file_path is not None,
        )

    def rm(self, path: str, recursive: bool = False) -> int:
        return self.store.delete(path, recursive=recursive)

    def status(self, model_id: str | None = None) -> dict[str, int]:
        target = model_id or self.config.active_model
        return self.store.get_stats(target)

    def search(
        self,
        query: str,
        scope: str | None = None,
        mode: SearchMode = "auto",
        k: int = 5,
    ) -> list[SearchHit]:
        if not query or not query.strip():
            return []

        model_id = self.config.active_model
        if mode == "fts":
            return self.store.fts_search(query, scope=scope, limit=k)

        if mode == "auto" and not self.config.vector_enabled:
            return self.store.fts_search(query, scope=scope, limit=k)

        chunk_rows = self.store.get_chunk_vectors_for_model(model_id, scope=scope)
        if not chunk_rows:
            return [] if mode == "vector" else self.store.fts_search(query, scope=scope, limit=k)

        fts_hits = (
            []
            if mode == "vector"
            else self.store.fts_search(query, scope=scope, limit=max(k * 3, 15))
        )
        try:
            embedder = self._get_embedder(model_id)
            q_bytes = embedder.embed_texts([query], is_query=True)[0]
        except (FileNotFoundError, RuntimeError, ValueError, OSError) as exc:
            if mode == "vector":
                raise
            _LOGGER.warning(
                "vector runtime/model unavailable (%s); falling back to FTS5", exc
            )
            return fts_hits[:k]

        q_vec = _unpack_f32(q_bytes)
        sims = _batch_cosine_sims(q_vec, [row[3] for row in chunk_rows])

        best_per_path: dict[str, tuple[KnowledgeNode, float, str]] = {}
        for (node, _chunk_idx, chunk_text, _raw), sim in zip(
            chunk_rows, sims, strict=True
        ):
            prev = best_per_path.get(node.path)
            if prev is None or sim > prev[1]:
                best_per_path[node.path] = (node, sim, chunk_text)

        min_score = self.config.min_vector_score
        vec_scored = [
            (node, sim, chunk_text)
            for node, sim, chunk_text in best_per_path.values()
            if sim >= min_score
        ]
        vec_scored.sort(key=lambda item: item[1], reverse=True)

        if mode == "vector":
            return [
                SearchHit(
                    path=node.path,
                    kind=node.kind,
                    summary=node.summary,
                    snippet=" ".join(chunk_text.split())[:120]
                    if chunk_text
                    else (node.content or node.file_path or node.summary)[:120],
                    score=round(sim, 4),
                    source="vector",
                )
                for node, sim, chunk_text in vec_scored[:k]
            ]

        top_vec = vec_scored[: max(k * 3, 15)]

        rrf_scores: dict[str, float] = {}
        hit_meta: dict[str, SearchHit] = {}

        for rank, hit in enumerate(fts_hits, start=1):
            rrf_scores[hit.path] = rrf_scores.get(hit.path, 0.0) + 1.0 / (60 + rank)
            hit_meta[hit.path] = hit

        for rank, (node, _sim, chunk_text) in enumerate(top_vec, start=1):
            rrf_scores[node.path] = rrf_scores.get(node.path, 0.0) + 1.0 / (60 + rank)
            if node.path not in hit_meta:
                snippet_src = chunk_text or node.content or node.file_path or node.summary
                hit_meta[node.path] = SearchHit(
                    path=node.path,
                    kind=node.kind,
                    summary=node.summary,
                    snippet=" ".join(str(snippet_src).split())[:120],
                    score=0.0,
                    source="vector",
                )
            else:
                prev = hit_meta[node.path]
                hit_meta[node.path] = SearchHit(
                    path=prev.path,
                    kind=prev.kind,
                    summary=prev.summary,
                    snippet=prev.snippet,
                    score=0.0,
                    source="hybrid",
                )

        ordered = sorted(rrf_scores.items(), key=lambda kv: kv[1], reverse=True)[:k]
        results: list[SearchHit] = []
        for path, rrf_score in ordered:
            meta = hit_meta[path]
            results.append(
                SearchHit(
                    path=meta.path,
                    kind=meta.kind,
                    summary=meta.summary,
                    snippet=meta.snippet,
                    score=round(rrf_score, 4),
                    source=meta.source,
                )
            )
        return results

    def search_many(
        self,
        queries: list[str],
        scope: str | None = None,
        mode: SearchMode = "auto",
        k: int = 5,
    ) -> list[SearchHit]:
        clean_queries = [q.strip() for q in queries if q and q.strip()]
        if not clean_queries:
            return []
        if len(clean_queries) == 1:
            return self.search(clean_queries[0], scope=scope, mode=mode, k=k)

        combined_scores: dict[str, float] = {}
        best_meta: dict[str, SearchHit] = {}
        per_query_k = max(k * 2, 10)

        for q in clean_queries:
            hits = self.search(q, scope=scope, mode=mode, k=per_query_k)
            for rank, hit in enumerate(hits, start=1):
                combined_scores[hit.path] = combined_scores.get(hit.path, 0.0) + (
                    1.0 / (60 + rank)
                ) + (hit.score * 0.1)
                if hit.path not in best_meta or hit.score > best_meta[hit.path].score:
                    best_meta[hit.path] = hit

        ordered = sorted(combined_scores.items(), key=lambda kv: kv[1], reverse=True)[:k]
        return [
            SearchHit(
                path=best_meta[p].path,
                kind=best_meta[p].kind,
                summary=best_meta[p].summary,
                snippet=best_meta[p].snippet,
                score=round(score, 4),
                source=best_meta[p].source,
            )
            for p, score in ordered
        ]

    def embed_pending(
        self,
        scope: str | None = None,
        limit: int = 50,
        model_id: str | None = None,
        batch_size: int = 16,
    ) -> dict[str, object]:
        target = model_id or self.config.active_model
        pending = self.store.get_pending_for_model(
            target, scope=scope, limit=limit
        )
        if not pending:
            stats = self.store.get_stats(target)
            return {
                "model_id": target,
                "processed": 0,
                "remaining": stats["pending"] + stats["stale"],
            }

        embedder = self._get_embedder(target)
        processed = 0
        chunk_items: list[tuple[KnowledgeNode, int, str]] = []
        for node in pending:
            chunks = _node_to_embed_chunks(node)
            for idx, chunk_text in enumerate(chunks):
                chunk_items.append((node, idx, chunk_text))

        per_node_chunks: dict[str, tuple[KnowledgeNode, list[tuple[int, str, bytes]]]] = {}
        for i in range(0, len(chunk_items), batch_size):
            batch = chunk_items[i : i + batch_size]
            vectors = embedder.embed_texts([item[2] for item in batch], is_query=False)
            for (node, chunk_idx, chunk_text), vec_bytes in zip(
                batch, vectors, strict=True
            ):
                entry = per_node_chunks.setdefault(node.path, (node, []))
                entry[1].append((chunk_idx, chunk_text, vec_bytes))

        for node, node_chunks in per_node_chunks.values():
            self.store.replace_chunk_vectors(
                path=node.path,
                model_id=embedder.model_id,
                dim=embedder.dim,
                content_hash=node.content_hash,
                chunks=node_chunks,
            )
            processed += 1

        stats = self.store.get_stats(target)
        return {
            "model_id": target,
            "processed": processed,
            "remaining": stats["pending"] + stats["stale"],
        }
