# `kmem` — Local General-Knowledge Multi-Layer RAG Implementation Plan

**Goal:** Build a 100% local, token-efficient, multi-layer General-Knowledge RAG (`kmem`) in `/d/tools/kmem` with virtual filesystem addressing (max depth 4), Core + CLI + optional stdio MCP wrapper, toggleable FTS5-only vs Hybrid Vector search, pluggable ONNX models (`embeddinggemma-2-q4` text-only default), owner-only permissions (`0700`/`0600`), path/secret guards, and client-agnostic agent instructions.

**Architecture:**
- `models.py`: Data structures (`NodeKind`, `EmbedStatus`, `ModelSpec`, `KnowledgeNode`, `SearchHit`)
- `config.py`: XDG config/DB paths (`~/.config/kmem/config.toml`, `~/.local/share/kmem/knowledge.db`), env overrides, `0700`/`0600` permission helpers
- `security.py`: Virtual path validation (depth <= 4, no traversal), local file reference guard, FTS5 query sanitizer, secret pattern guard
- `storage.py`: SQLite WAL + FTS5 (`unicode61`) + `node_vectors` per `(path, model_id)` with automatic `pending`/`embedded`/`stale` status tracking
- `embedder.py`: Pluggable `Embedder` protocol + lazy-loaded `OnnxLocalEmbedder` (supports Gemma 2 text-only via empty `[0, 512]` multimodal feature inputs)
- `search.py`: `KnowledgeService` with progressive retrieval (`ls`, `get`), FTS5-only mode, Hybrid RRF (`1/(60+rank)`), and batch `embed_pending`
- `formatter.py`: Compact pipe-delimited output without UUIDs
- `cli.py`: `kmem` CLI (`init`, `ls`, `put`, `get`, `search`, `rm`, `status`, `embed`, `config`, `export-prompt`)
- `mcp_server.py`: Optional `kmem-mcp` stdio MCP wrapper
