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
            self._embedder_cache[target] = self._embedder_factory(
                self.config.models[target]
            )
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
            vec_bytes = embedder.embed_texts(
                [_node_to_embed_text(node)], is_query=False
            )[0]
            self.store.upsert_vector(
                path=node.path,
                model_id=embedder.model_id,
                dim=embedder.dim,
                content_hash=node.content_hash,
                vector_bytes=vec_bytes,
            )
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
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
    ) -> KnowledgeNode:
        return self._validate_and_persist(
            path=path,
            kind=kind,
            summary=summary,
            content=content,
            file_path=file_path,
            tags=tags,
            validate_file=True,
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

        vec_rows = self.store.get_vectors_for_model(model_id, scope=scope)
        if not vec_rows:
            return self.store.fts_search(query, scope=scope, limit=k)

        fts_hits = self.store.fts_search(query, scope=scope, limit=max(k * 3, 15))
        embedder = self._get_embedder(model_id)
        q_bytes = embedder.embed_texts([query], is_query=True)[0]
        q_vec = _unpack_f32(q_bytes)

        vec_scored: list[tuple[KnowledgeNode, float]] = []
        for node, raw_vec in vec_rows:
            sim = _cosine_sim(q_vec, _unpack_f32(raw_vec))
            vec_scored.append((node, sim))
        vec_scored.sort(key=lambda item: item[1], reverse=True)
        top_vec = vec_scored[: max(k * 3, 15)]

        rrf_scores: dict[str, float] = {}
        hit_meta: dict[str, SearchHit] = {}

        for rank, hit in enumerate(fts_hits, start=1):
            rrf_scores[hit.path] = rrf_scores.get(hit.path, 0.0) + 1.0 / (60 + rank)
            hit_meta[hit.path] = hit

        for rank, (node, _sim) in enumerate(top_vec, start=1):
            rrf_scores[node.path] = rrf_scores.get(node.path, 0.0) + 1.0 / (60 + rank)
            if node.path not in hit_meta:
                snippet_src = node.content or node.file_path or node.summary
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
        for i in range(0, len(pending), batch_size):
            batch = pending[i : i + batch_size]
            texts = [_node_to_embed_text(n) for n in batch]
            vectors = embedder.embed_texts(texts, is_query=False)
            for node, vec_bytes in zip(batch, vectors, strict=True):
                self.store.upsert_vector(
                    path=node.path,
                    model_id=embedder.model_id,
                    dim=embedder.dim,
                    content_hash=node.content_hash,
                    vector_bytes=vec_bytes,
                )
                processed += 1

        stats = self.store.get_stats(target)
        return {
            "model_id": target,
            "processed": processed,
            "remaining": stats["pending"] + stats["stale"],
        }
