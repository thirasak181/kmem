"""Skill and agent instruction loading and installation helpers for kmem."""

from __future__ import annotations

import importlib.resources
from pathlib import Path

SKILL_NAME = "kmem"
POINTER_START = "<!-- kmem:start -->"
POINTER_END = "<!-- kmem:end -->"

POINTER_SNIPPET = (
    f"{POINTER_START}\n"
    "- **Long-term memory (`kmem`):** Activate the `kmem` skill at the start of new tasks to understand user/project context first (`kmem_ls(\"\", depth=2)`), and follow it for storing durable knowledge or running `kmem` CLI admin commands.\n"
    f"{POINTER_END}"
)

_FALLBACK_SKILL = """---
name: kmem
description: >-
  Use for cross-session long-term memory and personal/project knowledge (SQLite FTS5 + optional local ONNX vectors). Activate at the start of new tasks to understand user/project context first via kmem_ls/kmem_get, when storing or updating durable knowledge, or when running kmem CLI admin commands (export/import, model pull/test/detect, config set, mcp-config).
---

# Local Knowledge Memory (`kmem`)

`kmem` is a local, multi-layer General-Knowledge RAG (SQLite FTS5 + optional local ONNX vectors). It stores cross-session long-term memory as a virtual path tree (max depth 4, lowercase `a-z0-9_-`) with compact pipe-delimited output.

Prefer MCP tools (`kmem_ls`, `kmem_search`, `kmem_get`, `kmem_put`, `kmem_edit`, `kmem_rm`, `kmem_status`, `kmem_embed`, `kmem_model_list`, `kmem_doctor`) when available, or equivalent `kmem` CLI commands. Admin tasks (`export`/`import`, `model pull/test/detect`, `config set`, `mcp-config`) are CLI-only.

## Session Start & Retrieval (Progressive, Token-Efficient)
1. **Understand the user first:** Start new sessions or tasks with `kmem_ls("", depth=2)` (never load everything) to map existing nodes, then fetch relevant `user/` and current project nodes in one batch call (`kmem_get([...])`) or narrow with scoped `kmem_search(query, scope=...)`.
2. **Task-aware soft guidance (not rigid facts):** Treat `user/` entries as baseline guidance, not strict rules, and prioritize current user requests and real workspace/git state over stale memory (refresh with `kmem_edit`).
3. Drill down only as needed: `kmem_ls` -> `kmem_search` -> `kmem_get(path)` for full `content` or `file_path`.

## What to Store & How to Organize
- Check `kmem_ls("<prefix>")` before `kmem_put` and prefer `kmem_edit` to avoid duplicates.
- Use `user/...` for personal context, `projects/<name>/...` for codebases, and other root domains as needed. Never store secrets.
- Kinds: `inline` (`content`), `file_ref` (`file_path`), `image_ref` (`file_path` + `summary`, no `content`).
- Use `kmem_status` / `kmem_doctor(check_model=False)` when unsure; never call `kmem_embed` unless requested.
"""


def strip_frontmatter(text: str) -> str:
    """Remove leading YAML frontmatter (`--- ... ---`) and leading blank lines."""
    normalized = text.replace("\r\n", "\n")
    lines = normalized.split("\n")
    if lines and lines[0].strip() == "---":
        for idx in range(1, len(lines)):
            if lines[idx].strip() == "---":
                body = "\n".join(lines[idx + 1 :])
                return body.lstrip("\n")
    return normalized.lstrip("\n")


def load_skill_text() -> str:
    """Load the canonical kmem SKILL.md text (with YAML frontmatter)."""
    try:
        res = importlib.resources.files("kmem").joinpath("prompts/SKILL.md")
        if res.is_file():
            return res.read_text(encoding="utf-8")
    except (FileNotFoundError, ModuleNotFoundError):
        pass

    repo_skill = Path(__file__).resolve().parents[2] / "skills" / "kmem" / "SKILL.md"
    if repo_skill.is_file():
        return repo_skill.read_text(encoding="utf-8")

    return _FALLBACK_SKILL


def load_instructions_text() -> str:
    """Load the kmem instructions body (SKILL.md without YAML frontmatter)."""
    return strip_frontmatter(load_skill_text())


def skill_install_path(
    target: str,
    home: Path | None = None,
    cwd: Path | None = None,
) -> Path:
    """Return the destination path for installing kmem's SKILL.md for a target client."""
    base_home = home or Path.home()
    base_cwd = cwd or Path.cwd()
    if target == "antigravity":
        return base_home / ".gemini" / "config" / "skills" / SKILL_NAME / "SKILL.md"
    if target == "claude":
        return base_home / ".claude" / "skills" / SKILL_NAME / "SKILL.md"
    if target == "codex":
        return base_home / ".codex" / "skills" / SKILL_NAME / "SKILL.md"
    if target == "cursor":
        return base_cwd / ".cursor" / "skills" / SKILL_NAME / "SKILL.md"
    if target in ("project", "generic"):
        return base_cwd / ".agents" / "skills" / SKILL_NAME / "SKILL.md"
    raise ValueError(f"Unsupported target: {target}")


def pointer_install_path(
    target: str,
    home: Path | None = None,
    cwd: Path | None = None,
) -> Path:
    """Return the auto-loaded rule/instruction file path for a target client."""
    base_home = home or Path.home()
    base_cwd = cwd or Path.cwd()
    if target == "antigravity":
        return base_home / ".gemini" / "GEMINI.md"
    if target == "claude":
        return base_home / ".claude" / "CLAUDE.md"
    if target == "codex":
        return base_home / ".codex" / "AGENTS.md"
    if target == "cursor":
        return base_cwd / ".cursor" / "rules" / "kmem.mdc"
    if target in ("project", "generic"):
        return base_cwd / "AGENTS.md"
    raise ValueError(f"Unsupported target: {target}")


def install_skill(
    target: str,
    home: Path | None = None,
    cwd: Path | None = None,
) -> Path:
    """Write SKILL.md to the target client's skill directory and return its path."""
    dest = skill_install_path(target, home=home, cwd=cwd)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(load_skill_text(), encoding="utf-8")
    return dest


def install_pointer(
    target: str,
    home: Path | None = None,
    cwd: Path | None = None,
) -> Path:
    """Idempotently insert or update the kmem pointer block in the client's rule file."""
    dest = pointer_install_path(target, home=home, cwd=cwd)
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists():
        existing = dest.read_text(encoding="utf-8")
        start = existing.find(POINTER_START)
        end = existing.find(POINTER_END)
        if start != -1 and end != -1 and start < end:
            end_pos = end + len(POINTER_END)
            updated = existing[:start] + POINTER_SNIPPET + existing[end_pos:]
            if not updated.endswith("\n"):
                updated += "\n"
        elif not existing.strip():
            updated = POINTER_SNIPPET + "\n"
        else:
            updated = existing.rstrip("\r\n") + "\n\n" + POINTER_SNIPPET + "\n"
    else:
        updated = POINTER_SNIPPET + "\n"

    dest.write_text(updated, encoding="utf-8")
    return dest
