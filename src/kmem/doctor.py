from __future__ import annotations

import math
import os
import platform
import sqlite3
import struct
import sys
import time
from pathlib import Path

from kmem.config import KmemConfig, default_config_path, default_models_dir
from kmem.embedder import create_embedder
from kmem.model_manager import detect_local_models, list_models_status


def _check_fts5() -> tuple[bool, str]:
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("CREATE VIRTUAL TABLE _fts_check USING fts5(x)")
        return True, f"SQLite {sqlite3.sqlite_version} FTS5: OK"
    except sqlite3.OperationalError as exc:
        return False, f"SQLite {sqlite3.sqlite_version} FTS5: MISSING ({exc})"
    finally:
        conn.close()


def _check_writable_dir(target: Path) -> tuple[bool, str]:
    cur = target
    while not cur.exists() and cur.parent != cur:
        cur = cur.parent
    if not cur.exists():
        return False, f"unreachable ({target})"
    if not os.access(cur, os.W_OK):
        return False, f"not writable ({cur})"
    return True, f"writable ({target})"


def run_doctor(cfg: KmemConfig, check_model: bool = False) -> tuple[bool, str]:
    """Run platform, SQLite FTS5, writability, optional extras, and ONNX checks."""
    lines: list[str] = []
    core_ok = True

    py_ver = platform.python_version()
    py_ok = sys.version_info >= (3, 11)
    if not py_ok:
        core_ok = False
    arch = platform.architecture()[0]
    in_container = Path("/.dockerenv").exists() or bool(os.environ.get("KMEM_IN_CONTAINER"))
    lines.append(
        f"platform: {sys.platform} | machine: {platform.machine()} ({arch}) | container: {in_container}"
    )
    lines.append(
        f"Python: {py_ver} ({'OK' if py_ok else 'REQUIRES >=3.11'}) | stdout: {getattr(sys.stdout, 'encoding', 'unknown')}"
    )

    fts_ok, fts_msg = _check_fts5()
    if not fts_ok:
        core_ok = False
    journal_pref = os.environ.get("KMEM_SQLITE_JOURNAL_MODE", "WAL").upper()
    lines.append(f"{fts_msg} | journal_pref: {journal_pref}")

    cfg_path = default_config_path()
    db_ok, db_msg = _check_writable_dir(cfg.db_path.parent)
    if not db_ok:
        core_ok = False
    _, cfg_msg = _check_writable_dir(cfg_path.parent)
    lines.append(f"config: {cfg_path} [{cfg_msg}]")
    db_schema_info = ""
    if cfg.db_path.is_file():
        try:
            ro_conn = sqlite3.connect(f"file:{cfg.db_path}?mode=ro", uri=True)
            ver_row = ro_conn.execute("PRAGMA user_version;").fetchone()
            ro_conn.close()
            if ver_row is not None:
                db_schema_info = f" | schema: v{int(ver_row[0])}"
        except sqlite3.Error:
            pass
    lines.append(f"db: {cfg.db_path} [{db_msg}]{db_schema_info}")
    lines.append(f"models_dir: {default_models_dir()}")

    # Optional [vector] extra
    vec_status = "missing"
    try:
        import numpy as np
        import onnxruntime as ort
        import tokenizers

        providers = ort.get_available_providers()
        vec_status = (
            f"OK (ort={ort.__version__}, numpy={np.__version__}, "
            f"tokenizers={tokenizers.__version__}, providers={','.join(providers)})"
        )
    except ModuleNotFoundError as exc:
        vec_status = f'not installed ({exc.name}; install with: pip install "kmem[vector]")'
    except (ImportError, OSError) as exc:
        hint = (
            " — install Microsoft Visual C++ Redistributable (x64) and 64-bit Python"
            if sys.platform == "win32"
            else ""
        )
        vec_status = f"LOAD FAILED ({exc}){hint}"
    lines.append(f"[vector]: {vec_status}")

    # Optional [mcp] extra
    try:
        from mcp.server.fastmcp import FastMCP  # noqa: F401
        import pydantic  # noqa: F401

        mcp_status = f"OK (pydantic={pydantic.__version__})"
    except ModuleNotFoundError as exc:
        mcp_status = f'not installed ({exc.name}; install with: pip install "kmem[mcp]")'
    lines.append(f"[mcp]: {mcp_status}")

    from kmem.vector_index import sqlite_vec_status

    _ann_ok, ann_msg = sqlite_vec_status()
    lines.append(f"[vector-ann]: {ann_msg}")

    models = {str(m["model_id"]): m for m in list_models_status(cfg)}
    active = models.get(cfg.active_model)
    active_state = "installed" if (active and active["installed"]) else "missing"
    lines.append(
        f"active_model: {cfg.active_model} ({active_state}) | vector_enabled: {cfg.vector_enabled} "
        f"| min_vector_score: {cfg.min_vector_score} | providers: {cfg.onnx_providers} | threads: {cfg.onnx_threads} | vector_backend: {cfg.vector_backend}"
    )
    if active_state == "missing":
        installed_others = [mid for mid, m in models.items() if m["installed"]]
        if installed_others:
            lines.append(
                f"hint: installed model(s) found ({', '.join(installed_others)}) — switch with: kmem config set active_model {installed_others[0]}"
            )
        else:
            detected = [
                str(d["model_id"])
                for d in detect_local_models(cfg)
                if not bool(d["registered"])
            ]
            if detected:
                lines.append(
                    f"hint: unregistered local model(s) found ({', '.join(detected)}) — register with: kmem model detect --register"
                )
            else:
                lines.append(
                    "hint: FTS5 keyword/Thai search works with no model; to enable semantic vectors: kmem model pull e5-small-onnx --activate"
                )

    model_ok = True
    if check_model:
        try:
            spec = cfg.models[cfg.active_model]
            embedder = create_embedder(
                spec,
                onnx_providers=cfg.onnx_providers,
                onnx_threads=cfg.onnx_threads,
            )
            t0 = time.perf_counter()
            raw = embedder.embed_texts(["kmem doctor smoke test"], is_query=True)[0]
            dt_ms = (time.perf_counter() - t0) * 1000.0
            dim = len(raw) // 4
            vec = struct.unpack(f"<{dim}f", raw)
            norm = math.sqrt(sum(x * x for x in vec))
            lines.append(
                f"model check: OK (dim={dim}, norm={norm:.4f}, latency={dt_ms:.1f}ms)"
            )
        except Exception as exc:
            model_ok = False
            lines.append(f"model check: FAILED ({exc})")

    return core_ok and model_ok, "\n".join(lines)
