---
name: kmem
description: >-
  Use for cross-session long-term memory and personal/project knowledge (SQLite FTS5 + optional local ONNX vectors). Activate at the start of new tasks to understand user/project context first via kmem_ls/kmem_get, when storing or updating durable knowledge, or when running kmem CLI admin commands (export/import, model pull/test/detect, config set, mcp-config).
---

# Local Knowledge Memory (`kmem`)

`kmem` is a local, multi-layer General-Knowledge RAG (SQLite FTS5 + optional local ONNX vectors). It stores cross-session long-term memory as a virtual path tree (max depth 4, lowercase `a-z0-9_-`) with compact pipe-delimited output.

Prefer MCP tools (`kmem_ls`, `kmem_search`, `kmem_get`, `kmem_put`, `kmem_edit`, `kmem_rm`, `kmem_status`, `kmem_embed`, `kmem_model_list`, `kmem_doctor`) when available, or equivalent `kmem` CLI commands. Admin tasks (`export`/`import`, `model pull/test/detect`, `config set`, `mcp-config`) are CLI-only.

## Session Start & Retrieval (Progressive, Token-Efficient)
1. **Understand the user first:** Start new sessions or tasks with `kmem_ls("", depth=2)` (never load everything) to map existing nodes, then fetch relevant `user/` and current project nodes in one batch call (`kmem_get([...])`) or narrow with scoped `kmem_search(query, scope=...)`.
2. **Task-aware soft guidance (not rigid facts):** Treat `user/` entries (working styles, tastes, habits, constraints, personal interests) as **baseline guidance, not strict rules**. Analyze what kind of task you are handling—preferences often differ across different types of work—apply only what fits, and always prioritize current user instructions and actual workspace/git state over stale memory (refresh with `kmem_edit` when facts change).
3. Drill down only as needed: `kmem_ls` -> `kmem_search` -> `kmem_get(path)` for full `content` or `file_path`.

## What to Store & How to Organize (Selective — Use Judgment)
Store **only durable, high-value knowledge**—never raw chat logs, noisy debug output, duplicate file copies, or **any secrets (API keys, tokens, passwords, `.env` values)**. Check `kmem_ls("<prefix>")` before `kmem_put` and prefer `kmem_edit` to update or refine existing paths rather than creating duplicates. **You decide** what is worth keeping and how to structure paths as patterns emerge:
- `user/...`: cross-project personal context, evolving styles/tastes, rules, environment, and interests; group or split sub-paths organically by theme or type of work rather than forcing fixed categories.
- `projects/<name>/...`: project overview, key decisions/architecture, current progress/status, and non-obvious pitfalls (never nest under `user/`).
- Other root domains: create new top-level domains whenever durable non-project topics arise.
- Kinds: `inline` (`content`) for concise notes; `file_ref` (`file_path`) for existing local docs; `image_ref` (`file_path` + `summary`, no `content`) for images.
- Diagnostics & CPU-saving: use `kmem_status` or `kmem_doctor(check_model=False)` to check search mode or runtime health when unsure; never run `kmem_embed` automatically unless the user asks.
