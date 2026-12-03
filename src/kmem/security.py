from __future__ import annotations

import os
import re
from pathlib import Path


class ValidationError(ValueError):
    """Raised when user or agent input violates structural constraints."""


class SecurityError(ValueError):
    """Raised when an operation violates security or data-protection rules."""


_SEGMENT_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")

_SENSITIVE_SYSTEM_DIRS = (
    Path("/etc"),
    Path("/private/etc"),
    Path("/proc"),
    Path("/sys"),
    Path("/root"),
    Path("/var/root"),
    Path("/private/var/root"),
)

_SENSITIVE_HOME_REL = (
    ".ssh",
    ".gnupg",
    ".aws",
    ".kube",
    ".docker/config.json",
    ".netrc",
)

_SECRET_PATTERNS = (
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{35,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
)


def validate_virtual_path(path: str, max_depth: int = 4) -> str:
    """Normalize and validate a hierarchical virtual path within max_depth."""
    if not isinstance(path, str):
        raise ValidationError("Virtual path must be a string.")
    if "\x00" in path or any(ord(c) < 32 for c in path):
        raise ValidationError("Virtual path contains control characters.")

    cleaned = path.strip().strip("/")
    if not cleaned:
        raise ValidationError("Virtual path must not be empty.")

    parts = cleaned.split("/")
    if len(parts) > max_depth:
        raise ValidationError(
            f"Virtual path depth {len(parts)} exceeds max_depth={max_depth}: {cleaned}"
        )

    for seg in parts:
        if seg in {".", ".."} or not _SEGMENT_RE.match(seg):
            raise ValidationError(
                f"Invalid path segment '{seg}'. Use lowercase a-z, 0-9, '-', '_'."
            )

    return "/".join(parts)


def validate_local_file_path(
    raw_path: str, allowed_roots: list[Path] | None = None
) -> Path:
    """Resolve an existing local file and block sensitive credential/system targets."""
    if not raw_path or "\x00" in raw_path:
        raise ValidationError("File path must be a non-empty valid path.")

    resolved = Path(raw_path).expanduser().resolve()

    for sys_dir in _SENSITIVE_SYSTEM_DIRS:
        for candidate in (sys_dir, sys_dir.resolve()):
            if resolved == candidate or resolved.is_relative_to(candidate):
                raise SecurityError(f"Access to sensitive system path blocked: {resolved}")

    if os.name == "nt":
        windows_sensitive_roots: list[Path] = []
        if system_root := os.environ.get("SystemRoot"):
            windows_sensitive_roots.append(Path(system_root).expanduser())
        if appdata := os.environ.get("APPDATA"):
            windows_sensitive_roots.append(Path(appdata) / "Microsoft" / "Credentials")
        if local_appdata := os.environ.get("LOCALAPPDATA"):
            windows_sensitive_roots.append(
                Path(local_appdata) / "Microsoft" / "Credentials"
            )
        for win_dir in windows_sensitive_roots:
            blocked = win_dir.expanduser().resolve()
            if resolved == blocked or resolved.is_relative_to(blocked):
                raise SecurityError(
                    f"Access to sensitive Windows path blocked: {resolved}"
                )

    try:
        home = Path.home().resolve()
    except RuntimeError:
        home = None

    if home is not None:
        for rel in _SENSITIVE_HOME_REL:
            blocked = (home / rel).resolve()
            if resolved == blocked or resolved.is_relative_to(blocked):
                raise SecurityError(
                    f"Access to sensitive credential path blocked: {resolved}"
                )

    if allowed_roots:
        resolved_roots = [r.expanduser().resolve() for r in allowed_roots]
        if not any(
            resolved == root or resolved.is_relative_to(root)
            for root in resolved_roots
        ):
            raise SecurityError(
                f"File path {resolved} is outside allowed_file_roots."
            )

    if not resolved.is_file():
        raise ValidationError(
            f"File path must point to an existing regular file: {resolved}"
        )

    return resolved


def sanitize_fts_query(query: str) -> str:
    """Convert arbitrary text into safe quoted FTS5 terms without syntax errors."""
    if not query or not query.strip():
        return ""
    tokens = re.findall(r"[\w\u0E00-\u0E7F]+", query, flags=re.UNICODE)
    if not tokens:
        cleaned = query.replace('"', " ").strip()
        if not cleaned:
            return ""
        return '"' + cleaned.replace('"', '""') + '"'
    return " ".join(f'"{tok}"' for tok in tokens)


def check_no_secrets(text: str) -> None:
    """Reject text matching common private key or API token patterns."""
    if not text:
        return
    for pattern in _SECRET_PATTERNS:
        if pattern.search(text):
            raise SecurityError(
                "Refused to store potential secret/credential in knowledge base."
            )
