from __future__ import annotations

from pathlib import Path

import pytest

from kmem.cli import main
from kmem.instructions import (
    POINTER_END,
    POINTER_SNIPPET,
    POINTER_START,
    install_pointer,
    install_skill,
    load_instructions_text,
    load_skill_text,
    pointer_install_path,
    skill_install_path,
    strip_frontmatter,
)
from kmem.mcp_server import create_mcp_server


def test_skill_and_instructions_single_source_of_truth() -> None:
    skill_text = load_skill_text()
    assert skill_text.startswith("---")
    assert "name: kmem" in skill_text
    assert "description:" in skill_text

    body = load_instructions_text()
    assert not body.startswith("---")
    assert "kmem_ls" in body

    server = create_mcp_server()
    assert server.instructions == body


def test_strip_frontmatter_handles_crlf_and_plain_text() -> None:
    raw = "---\r\nname: kmem\r\ndescription: test\r\n---\r\n\r\n# Title\r\nBody"
    assert strip_frontmatter(raw) == "# Title\nBody"
    assert strip_frontmatter("\n\n# Plain") == "# Plain"


def test_install_skill_paths(tmp_path: Path) -> None:
    home = tmp_path / "home"
    cwd = tmp_path / "repo"
    expected = {
        "antigravity": home / ".gemini" / "config" / "skills" / "kmem" / "SKILL.md",
        "claude": home / ".claude" / "skills" / "kmem" / "SKILL.md",
        "codex": home / ".codex" / "skills" / "kmem" / "SKILL.md",
        "cursor": cwd / ".cursor" / "skills" / "kmem" / "SKILL.md",
        "project": cwd / ".agents" / "skills" / "kmem" / "SKILL.md",
    }
    for target, expected_path in expected.items():
        assert skill_install_path(target, home=home, cwd=cwd) == expected_path
        written = install_skill(target, home=home, cwd=cwd)
        assert written == expected_path
        assert written.is_file()
        assert written.read_text(encoding="utf-8") == load_skill_text()


def test_install_pointer_preserves_existing_and_is_idempotent(tmp_path: Path) -> None:
    home = tmp_path / "home"
    cwd = tmp_path / "repo"

    for target, filename in [
        ("antigravity", home / ".gemini" / "GEMINI.md"),
        ("claude", home / ".claude" / "CLAUDE.md"),
        ("codex", home / ".codex" / "AGENTS.md"),
        ("project", cwd / "AGENTS.md"),
    ]:
        assert pointer_install_path(target, home=home, cwd=cwd) == filename
        filename.parent.mkdir(parents=True, exist_ok=True)
        filename.write_text("# Existing Header\n\nKeep this intact.\n", encoding="utf-8")

        p1 = install_pointer(target, home=home, cwd=cwd)
        assert p1 == filename
        content1 = filename.read_text(encoding="utf-8")
        assert "# Existing Header" in content1
        assert "Keep this intact." in content1
        assert content1.count(POINTER_START) == 1
        assert content1.count(POINTER_END) == 1

        # Simulate stale content inside markers, then re-run install_pointer
        stale = content1.replace("Long-term memory (`kmem`)", "Old stale pointer text")
        filename.write_text(stale, encoding="utf-8")

        install_pointer(target, home=home, cwd=cwd)
        content2 = filename.read_text(encoding="utf-8")
        assert "# Existing Header" in content2
        assert "Keep this intact." in content2
        assert "Old stale pointer text" not in content2
        assert POINTER_SNIPPET in content2
        assert content2.count(POINTER_START) == 1
        assert content2.count(POINTER_END) == 1


def test_cli_export_prompt_formats_and_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: fake_home)

    assert main(["export-prompt", "--target", "generic"]) == 0
    out_inst = capsys.readouterr().out
    assert "kmem_ls" in out_inst
    assert not out_inst.lstrip().startswith("---")

    assert main(["export-prompt", "--format", "skill"]) == 0
    out_skill = capsys.readouterr().out
    assert out_skill.startswith("---")
    assert "name: kmem" in out_skill

    assert main(["export-prompt", "--format", "pointer"]) == 0
    out_ptr = capsys.readouterr().out
    assert POINTER_START in out_ptr
    assert POINTER_END in out_ptr

    gemini_md = fake_home / ".gemini" / "GEMINI.md"
    gemini_md.parent.mkdir(parents=True, exist_ok=True)
    gemini_md.write_text("# Existing Global Rules\n", encoding="utf-8")

    assert main(["export-prompt", "--target", "antigravity", "--install"]) == 0
    out_install = capsys.readouterr().out
    assert "installed skill:" in out_install
    assert "updated pointer:" in out_install

    skill_dest = fake_home / ".gemini" / "config" / "skills" / "kmem" / "SKILL.md"
    assert skill_dest.is_file()
    assert skill_dest.read_text(encoding="utf-8") == load_skill_text()

    gemini_text = gemini_md.read_text(encoding="utf-8")
    assert "# Existing Global Rules" in gemini_text
    assert gemini_text.count(POINTER_START) == 1
