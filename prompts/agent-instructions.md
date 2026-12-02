# Local Knowledge Memory (`kmem`)

You have access to a 100% local, hierarchical knowledge base via `kmem` (or `kmem_*` MCP tools).

## Retrieval Rules (Token-Efficient)
1. **Never load everything.** Start with `kmem ls` (roots) or `kmem search "<query>"` scoped to a domain (`--scope user`, `--scope finance`, `--scope projects`).
2. **Drill down only when needed:** `kmem ls <domain>` -> `kmem search` -> `kmem get <path>` for full content or `file_path`.
3. **Read `user/` before guessing preferences:** Check `kmem ls user` or `kmem search "<topic>" --scope user` for user habits, rules, and coding style.

## Storage Rules (General Knowledge)
1. **Dynamic domains:** Use `user/...` for personal rules/preferences, `projects/<name>/...` for codebases, and create new roots (`finance/...`, `health/...`, `learning/...`) as topics arise. Max depth = 4, lowercase `a-z0-9_-`.
2. **Choose the right storage kind:**
   - Short notes/rules -> `--content "..."`
   - Existing files/docs/PDFs -> `--file /abs/path` (do not duplicate large files)
   - Images/screenshots -> `--image /abs/path --summary "caption"` (never inline binary)
3. **Respect CPU-saving mode:** Do not run `kmem embed` automatically during normal chat unless the user asks to index vectors.
