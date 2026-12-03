# Local Knowledge Memory (`kmem`)

`kmem` is a 100% local, multi-layer General-Knowledge RAG (SQLite FTS5 + optional local ONNX vectors). It stores cross-session long-term memory as a virtual path tree (max depth 4, lowercase `a-z0-9_-`) with compact pipe-delimited output.

Prefer MCP tools (`kmem_ls`, `kmem_search`, `kmem_get`, `kmem_put`, `kmem_edit`, `kmem_rm`, `kmem_status`, `kmem_embed`, `kmem_model_list`, `kmem_doctor`) when available, or equivalent `kmem` CLI commands. Admin tasks (`export`/`import`, `model pull/test/detect`, `config set`, `mcp-config`) are CLI-only.

## Retrieval (Progressive, Token-Efficient)
1. Never load everything. Start with `kmem_ls("")` (or `depth=2`) or scoped `kmem_search(query, scope=...)`.
2. Drill down only as needed: `kmem_ls` -> `kmem_search` -> `kmem_get(path)` for full content or `file_path` (supports path lists).
3. Check `user/` first when personal preferences, rules, or environment matter.

## What to Store (Selective — Use Judgment)
Because this is a RAG, store **only durable, high-value knowledge**—never raw chat logs, noisy debug output, or duplicate copies of large files. Decide yourself what is worth keeping, where it belongs, and use `kmem_edit` to update/append existing paths instead of creating duplicates:
- `user/...`: cross-project personal context — `user/profile`, `user/prefs/communication`, `user/prefs/coding`, `user/rules/<topic>`, `user/env/<topic>`.
- `projects/<name>/...`: what the project is, key decisions/architecture, current progress/status, and non-obvious pitfalls (never nest under `user/`).
- Other domains (`finance/`, `learning/`, `health/`, etc.): create new root domains as durable topics arise.
- Kinds: `inline` (`content`) for concise notes; `file_ref` (`file_path`) for existing local docs; `image_ref` (`file_path` + `summary`, no `content`) for images.
- CPU-saving mode: never run `kmem_embed` automatically unless the user asks.
