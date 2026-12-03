from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path

from kmem.config import KmemConfig, default_models_dir, ensure_secure_dir
from kmem.models import ModelSpec
from kmem.security import ValidationError

HF_ONNX_PRESETS: dict[str, dict[str, object]] = {
    "embeddinggemma-2-q4": {
        "repo": "onnx-community/embeddinggemma-2-ONNX",
        "onnx_file": "onnx/model_q4.onnx",
        "external_data_file": "onnx/model_q4.onnx_data",
        "dim": 768,
        "query_prefix": "task: search result | query: ",
        "passage_prefix": "title: none | text: ",
    },
    "embeddinggemma-300m-q4": {
        "repo": "onnx-community/embeddinggemma-300m-ONNX",
        "onnx_file": "onnx/model_q4.onnx",
        "external_data_file": "onnx/model_q4.onnx_data",
        "dim": 768,
        "query_prefix": "task: search result | query: ",
        "passage_prefix": "title: none | text: ",
    },
    "e5-small-onnx": {
        "repo": "intfloat/multilingual-e5-small",
        "onnx_file": "onnx/model.onnx",
        "tokenizer_file": "onnx/tokenizer.json",
        "dim": 384,
        "query_prefix": "query: ",
        "passage_prefix": "passage: ",
    },
}

_REPO_SEG_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_MODEL_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_REVISION_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

_ONNX_CANDIDATES = (
    "onnx/model_q4.onnx",
    "onnx/model_quantized.onnx",
    "onnx/model.onnx",
    "model_q4.onnx",
    "model.onnx",
)
_TOKENIZER_CANDIDATES = ("onnx/tokenizer.json", "tokenizer.json")


def list_presets() -> list[dict[str, object]]:
    """Return built-in Hugging Face ONNX model presets."""
    items: list[dict[str, object]] = []
    for preset_id, meta in HF_ONNX_PRESETS.items():
        items.append(
            {
                "preset": preset_id,
                "repo": str(meta["repo"]),
                "dim": int(meta["dim"]),
                "onnx_file": str(meta["onnx_file"]),
                "tokenizer_file": str(meta.get("tokenizer_file", "tokenizer.json")),
                "external_data_file": meta.get("external_data_file"),
            }
        )
    return items


def _infer_dim_from_config_json(model_dir: Path, fallback: int = 768) -> int:
    for rel in ("config.json", "onnx/config.json"):
        cfg_file = model_dir / rel
        if cfg_file.is_file():
            try:
                data = json.loads(cfg_file.read_text(encoding="utf-8"))
                if isinstance(data.get("hidden_size"), int):
                    return int(data["hidden_size"])
            except (OSError, ValueError):
                pass
    return fallback


def detect_local_models(
    cfg: KmemConfig,
    scan_dir: Path | None = None,
    register: bool = False,
) -> list[dict[str, object]]:
    """Scan local directories for usable ONNX + tokenizer bundles and optionally register them."""
    search_roots: list[Path] = []
    if scan_dir is not None:
        search_roots.append(scan_dir.expanduser())
    else:
        search_roots.append(default_models_dir())
        for spec in cfg.models.values():
            if spec.model_dir:
                search_roots.append(Path(spec.model_dir).expanduser().parent)

    seen_roots: set[Path] = set()
    candidates: list[Path] = []
    for root in search_roots:
        resolved_root = root.resolve() if root.exists() else root
        if resolved_root in seen_roots or not root.is_dir():
            continue
        seen_roots.add(resolved_root)
        for child in sorted(root.iterdir()):
            if child.is_dir():
                candidates.append(child)

    detected: list[dict[str, object]] = []
    seen_dirs: set[Path] = set()
    for candidate in candidates:
        resolved_dir = candidate.resolve()
        if resolved_dir in seen_dirs:
            continue

        dir_name = candidate.name.lower()
        existing = cfg.models.get(candidate.name) or cfg.models.get(dir_name)
        onnx_rel: str | None = None
        tok_rel: str | None = None

        if existing is not None:
            if (candidate / existing.onnx_file).is_file():
                onnx_rel = existing.onnx_file
            if (candidate / existing.tokenizer_file).is_file():
                tok_rel = existing.tokenizer_file

        if onnx_rel is None:
            for rel in _ONNX_CANDIDATES:
                if (candidate / rel).is_file():
                    onnx_rel = rel
                    break
        if tok_rel is None:
            for rel in _TOKENIZER_CANDIDATES:
                if (candidate / rel).is_file():
                    tok_rel = rel
                    break

        if onnx_rel is None or tok_rel is None:
            continue

        seen_dirs.add(resolved_dir)
        ext_rel = f"{onnx_rel}_data"
        has_ext = (candidate / ext_rel).is_file()
        model_id = _validate_model_id(existing.model_id if existing else dir_name)
        preset = HF_ONNX_PRESETS.get(model_id)
        fallback_dim = (
            existing.dim
            if existing is not None
            else (int(preset["dim"]) if preset else 768)
        )
        dim = _infer_dim_from_config_json(candidate, fallback=fallback_dim)

        already_registered = model_id in cfg.models
        if register and not already_registered:
            cfg.models[model_id] = ModelSpec(
                model_id=model_id,
                backend="onnx_local",
                model_dir=str(candidate),
                onnx_file=onnx_rel,
                external_data_file=ext_rel if has_ext else None,
                tokenizer_file=tok_rel,
                dim=dim,
                max_length=512,
                query_prefix=str(preset["query_prefix"]) if preset else "",
                passage_prefix=str(preset["passage_prefix"]) if preset else "",
            )
            already_registered = True

        detected.append(
            {
                "model_id": model_id,
                "model_dir": str(candidate),
                "onnx_file": onnx_rel,
                "tokenizer_file": tok_rel,
                "external_data_file": ext_rel if has_ext else None,
                "dim": dim,
                "registered": already_registered,
                "active": model_id == cfg.active_model,
            }
        )
    return detected


def parse_hf_source(source: str) -> tuple[str, str, dict[str, object] | None]:
    """Parse a preset name, owner/repo, or https://huggingface.co/... URL."""
    raw = source.strip()
    if not raw:
        raise ValidationError("Model source must not be empty.")

    if raw in HF_ONNX_PRESETS:
        preset = HF_ONNX_PRESETS[raw]
        return raw, str(preset["repo"]), preset

    if "://" in raw:
        parsed = urllib.parse.urlparse(raw)
        if parsed.scheme != "https" or parsed.netloc != "huggingface.co":
            raise ValidationError(
                "Only https://huggingface.co/<owner>/<repo> URLs are supported."
            )
        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) < 2:
            raise ValidationError(
                "Hugging Face URL must include <owner>/<repo>."
            )
        owner, repo = parts[0], parts[1]
    elif "/" in raw:
        parts = raw.split("/")
        if len(parts) != 2:
            raise ValidationError("Repo must be in '<owner>/<repo>' format.")
        owner, repo = parts[0], parts[1]
    else:
        raise ValidationError(
            f"Unknown preset '{raw}'. Pass a preset name, '<owner>/<repo>', or a Hugging Face URL."
        )

    for seg in (owner, repo):
        if seg in {".", ".."} or not _REPO_SEG_RE.match(seg):
            raise ValidationError(f"Invalid Hugging Face repo segment: '{seg}'.")

    slug = re.sub(r"[^a-z0-9._-]+", "-", repo.lower()).strip("-")
    return slug, f"{owner}/{repo}", None


def _validate_model_id(model_id: str) -> str:
    clean = model_id.strip().lower()
    if not _MODEL_ID_RE.match(clean):
        raise ValidationError(
            f"Invalid model name '{model_id}'. Use lowercase a-z, 0-9, '.', '_', '-'."
        )
    return clean


def _validate_rel_file(rel: str) -> str:
    clean = rel.strip()
    if not clean or "\x00" in clean:
        raise ValidationError("Relative model file path must not be empty.")
    if clean.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", clean):
        raise ValidationError(f"Model file path must be relative: '{rel}'.")
    clean = clean.replace("\\", "/")
    parts = clean.split("/")
    if any(p in {"", ".", ".."} or ":" in p for p in parts):
        raise ValidationError(f"Unsafe relative path: '{rel}'.")
    return "/".join(parts)


def list_models_status(cfg: KmemConfig) -> list[dict[str, object]]:
    """Return installation status for all configured local embedding models."""
    items: list[dict[str, object]] = []
    for model_id, spec in cfg.models.items():
        if spec.backend == "openai_http":
            items.append(
                {
                    "model_id": model_id,
                    "active": model_id == cfg.active_model,
                    "installed": bool(spec.api_base.strip()),
                    "dim": spec.dim,
                    "model_dir": spec.api_base or "(http)",
                    "onnx_file": "(openai_http)",
                    "external_data_file": None,
                }
            )
            continue
        base = Path(spec.model_dir).expanduser()
        onnx_ok = (base / spec.onnx_file).is_file()
        data_ok = (
            spec.external_data_file is None
            or (base / spec.external_data_file).is_file()
        )
        tok_ok = (base / spec.tokenizer_file).is_file()
        items.append(
            {
                "model_id": model_id,
                "active": model_id == cfg.active_model,
                "installed": onnx_ok and data_ok and tok_ok,
                "dim": spec.dim,
                "model_dir": str(base),
                "onnx_file": spec.onnx_file,
                "external_data_file": spec.external_data_file,
            }
        )
    return items


def _urllib_download(url: str, dest: Path) -> bool:
    ensure_secure_dir(dest.parent)
    tmp_dest = dest.with_name(dest.name + ".tmp")
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "kmem/0.1 (local-onnx-downloader)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            with tmp_dest.open("wb") as fh:
                while chunk := resp.read(65536):
                    fh.write(chunk)
        os.replace(tmp_dest, dest)
        return True
    except urllib.error.HTTPError as exc:
        if tmp_dest.exists():
            tmp_dest.unlink()
        if exc.code == 404:
            return False
        raise RuntimeError(f"Failed downloading {url}: HTTP {exc.code}") from exc
    except urllib.error.URLError as exc:
        if tmp_dest.exists():
            tmp_dest.unlink()
        raise RuntimeError(f"Network error downloading {url}: {exc.reason}") from exc


def pull_hf_onnx_model(
    source: str,
    cfg: KmemConfig,
    name: str | None = None,
    onnx_file: str | None = None,
    models_dir: Path | None = None,
    activate: bool = False,
    downloader: Callable[[str, Path], bool] | None = None,
    tokenizer_file: str | None = None,
    external_data_file: str | None = None,
    revision: str = "main",
    sha256: str | None = None,
) -> ModelSpec:
    """Download an ONNX embedding model + tokenizer from Hugging Face into the local models directory."""
    clean_rev = revision.strip()
    if not clean_rev or ".." in clean_rev or not _REVISION_RE.match(clean_rev):
        raise ValidationError(f"Invalid Hugging Face revision: '{revision}'.")

    expected_sha256: str | None = None
    if sha256 is not None and sha256.strip():
        candidate_sha = sha256.strip().lower()
        if candidate_sha.startswith("sha256:"):
            candidate_sha = candidate_sha.split(":", 1)[1].strip()
        if not _SHA256_RE.match(candidate_sha):
            raise ValidationError("sha256 must be a 64-character hexadecimal digest.")
        expected_sha256 = candidate_sha

    default_name, repo, preset = parse_hf_source(source)
    target_name = _validate_model_id(name or default_name)

    rel_onnx = _validate_rel_file(
        onnx_file
        or (str(preset["onnx_file"]) if preset else "onnx/model_q4.onnx")
    )
    rel_tokenizer = _validate_rel_file(
        tokenizer_file
        or (str(preset["tokenizer_file"]) if preset and "tokenizer_file" in preset else "tokenizer.json")
    )
    preset_external_data = (
        str(preset["external_data_file"])
        if preset and "external_data_file" in preset
        else None
    )
    rel_data = _validate_rel_file(
        external_data_file
        or preset_external_data
        or f"{rel_onnx}_data"
    )
    require_external_data = external_data_file is not None or preset_external_data is not None
    base_dir = (models_dir if models_dir is not None else default_models_dir()).expanduser()
    base_dir = base_dir.resolve()
    model_dir = base_dir / target_name
    ensure_secure_dir(model_dir)
    resolved_model_dir = model_dir.resolve()
    if not resolved_model_dir.is_relative_to(base_dir):
        raise ValidationError("Model directory resolves outside the configured models directory.")

    dl = downloader or _urllib_download
    base_url = f"https://huggingface.co/{repo}/resolve/{clean_rev}"

    def destination(rel_path: str) -> Path:
        dest = model_dir.joinpath(*rel_path.split("/"))
        if not dest.resolve().is_relative_to(resolved_model_dir):
            raise ValidationError("Model file path resolves outside the model directory.")
        return dest

    tok_dest = destination(rel_tokenizer)
    if not dl(f"{base_url}/{rel_tokenizer}", tok_dest):
        raise ValidationError(
            f"Required '{rel_tokenizer}' not found in '{repo}'."
        )

    onnx_dest = destination(rel_onnx)
    if not dl(f"{base_url}/{rel_onnx}", onnx_dest):
        raise ValidationError(
            f"ONNX model file '{rel_onnx}' not found in '{repo}'. "
            "kmem requires ONNX-format models (use --onnx-file if the file path differs)."
        )

    if expected_sha256 is not None:
        digest = hashlib.sha256(onnx_dest.read_bytes()).hexdigest().lower()
        if digest != expected_sha256:
            onnx_dest.unlink(missing_ok=True)
            raise ValidationError(
                f"SHA-256 mismatch for '{rel_onnx}': expected {expected_sha256}, got {digest}."
            )

    has_external_data = dl(
        f"{base_url}/{rel_data}", destination(rel_data)
    )
    if require_external_data and not has_external_data:
        raise ValidationError(
            f"Required external weights file '{rel_data}' not found in '{repo}'."
        )
    cfg_dest = model_dir / "config.json"
    has_cfg = dl(f"{base_url}/config.json", cfg_dest)
    pool_dest = model_dir / "1_Pooling" / "config.json"
    has_pool_cfg = dl(f"{base_url}/1_Pooling/config.json", pool_dest)

    dim = int(preset["dim"]) if preset else 768
    if not preset and has_cfg and cfg_dest.is_file():
        try:
            meta = json.loads(cfg_dest.read_text(encoding="utf-8"))
            if isinstance(meta.get("hidden_size"), int):
                dim = int(meta["hidden_size"])
        except (ValueError, OSError):
            pass

    pooling = "mean"
    if has_pool_cfg and pool_dest.is_file():
        try:
            p_meta = json.loads(pool_dest.read_text(encoding="utf-8"))
            if p_meta.get("pooling_mode_cls_token") and not p_meta.get("pooling_mode_mean_tokens"):
                pooling = "cls"
            elif p_meta.get("pooling_mode_lasttoken") and not p_meta.get("pooling_mode_mean_tokens"):
                pooling = "last_token"
        except (ValueError, OSError):
            pass

    spec = ModelSpec(
        model_id=target_name,
        backend="onnx_local",
        model_dir=str(model_dir),
        onnx_file=rel_onnx,
        external_data_file=rel_data if has_external_data else None,
        tokenizer_file=rel_tokenizer,
        dim=dim,
        max_length=512,
        query_prefix=str(preset["query_prefix"]) if preset else "",
        passage_prefix=str(preset["passage_prefix"]) if preset else "",
        pooling=pooling,  # type: ignore[arg-type]
    )
    cfg.models[target_name] = spec
    if activate:
        cfg.active_model = target_name
    return spec


def test_model_spec(
    spec: ModelSpec,
    onnx_providers: str = "cpu",
    onnx_threads: int = 0,
    embedder_override: object | None = None,
) -> dict[str, object]:
    """Run a 1-shot Thai + English embedding sanity test on a configured ModelSpec."""
    import math
    import struct
    import time

    from kmem.embedder import create_embedder

    embedder = embedder_override or create_embedder(
        spec, onnx_providers=onnx_providers, onnx_threads=onnx_threads
    )
    t0 = time.perf_counter()
    passages = embedder.embed_texts(  # type: ignore[attr-defined]
        [
            "คู่มือลดหย่อนภาษี SSF และ RMF ประจำปี",
            "สูตรผัดกะเพราหมูสับไข่ดาวกรอบ",
        ],
        is_query=False,
    )
    query = embedder.embed_texts(["ลดหย่อนภาษี tax deduction"], is_query=True)[0]  # type: ignore[attr-defined]
    dt_ms = (time.perf_counter() - t0) * 1000.0

    def _unpack(raw: bytes) -> list[float]:
        cnt = len(raw) // 4
        return list(struct.unpack(f"<{cnt}f", raw))

    vq = _unpack(query)
    v_rel = _unpack(passages[0])
    v_unrel = _unpack(passages[1])
    norm = math.sqrt(sum(x * x for x in vq))
    sim_rel = sum(a * b for a, b in zip(vq, v_rel, strict=True))
    sim_unrel = sum(a * b for a, b in zip(vq, v_unrel, strict=True))
    return {
        "model_id": spec.model_id,
        "dim": len(vq),
        "norm": round(norm, 4),
        "latency_ms": round(dt_ms, 1),
        "sim_related": round(sim_rel, 4),
        "sim_unrelated": round(sim_unrel, 4),
        "passed": sim_rel > sim_unrel and abs(norm - 1.0) < 0.05,
    }
