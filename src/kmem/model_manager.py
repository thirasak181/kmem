from __future__ import annotations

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
        "dim": 768,
        "query_prefix": "task: search result | query: ",
        "passage_prefix": "title: none | text: ",
    },
    "embeddinggemma-300m-q4": {
        "repo": "onnx-community/embeddinggemma-300m-ONNX",
        "onnx_file": "onnx/model_q4.onnx",
        "dim": 768,
        "query_prefix": "task: search result | query: ",
        "passage_prefix": "title: none | text: ",
    },
    "e5-small-onnx": {
        "repo": "intfloat/multilingual-e5-small",
        "onnx_file": "onnx/model_quantized.onnx",
        "dim": 384,
        "query_prefix": "query: ",
        "passage_prefix": "passage: ",
    },
}

_REPO_SEG_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_MODEL_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")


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
    clean = rel.strip().lstrip("/")
    if not clean or "\x00" in clean:
        raise ValidationError("Relative model file path must not be empty.")
    parts = clean.split("/")
    if any(p in {"", ".", ".."} for p in parts):
        raise ValidationError(f"Unsafe relative path: '{rel}'.")
    return "/".join(parts)


def list_models_status(cfg: KmemConfig) -> list[dict[str, object]]:
    """Return installation status for all configured local ONNX models."""
    items: list[dict[str, object]] = []
    for model_id, spec in cfg.models.items():
        base = Path(spec.model_dir).expanduser()
        onnx_ok = (base / spec.onnx_file).is_file()
        tok_ok = (base / spec.tokenizer_file).is_file()
        items.append(
            {
                "model_id": model_id,
                "active": model_id == cfg.active_model,
                "installed": onnx_ok and tok_ok,
                "dim": spec.dim,
                "model_dir": str(base),
                "onnx_file": spec.onnx_file,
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
) -> ModelSpec:
    """Download an ONNX embedding model + tokenizer from Hugging Face into the local models directory."""
    default_name, repo, preset = parse_hf_source(source)
    target_name = _validate_model_id(name or default_name)

    rel_onnx = _validate_rel_file(
        onnx_file
        or (str(preset["onnx_file"]) if preset else "onnx/model_q4.onnx")
    )
    base_dir = (models_dir if models_dir is not None else default_models_dir()).expanduser()
    model_dir = base_dir / target_name
    ensure_secure_dir(model_dir)

    dl = downloader or _urllib_download
    base_url = f"https://huggingface.co/{repo}/resolve/main"

    tok_dest = model_dir / "tokenizer.json"
    if not dl(f"{base_url}/tokenizer.json", tok_dest):
        raise ValidationError(
            f"Required 'tokenizer.json' not found in '{repo}'."
        )

    onnx_dest = model_dir / rel_onnx
    if not dl(f"{base_url}/{rel_onnx}", onnx_dest):
        raise ValidationError(
            f"ONNX model file '{rel_onnx}' not found in '{repo}'. "
            "kmem requires ONNX-format models (use --onnx-file if the file path differs)."
        )

    # Optional external weights data file and model config
    dl(f"{base_url}/{rel_onnx}_data", model_dir / f"{rel_onnx}_data")
    cfg_dest = model_dir / "config.json"
    has_cfg = dl(f"{base_url}/config.json", cfg_dest)

    dim = int(preset["dim"]) if preset else 768
    if not preset and has_cfg and cfg_dest.is_file():
        try:
            meta = json.loads(cfg_dest.read_text(encoding="utf-8"))
            if isinstance(meta.get("hidden_size"), int):
                dim = int(meta["hidden_size"])
        except (ValueError, OSError):
            pass

    spec = ModelSpec(
        model_id=target_name,
        backend="onnx_local",
        model_dir=str(model_dir),
        onnx_file=rel_onnx,
        tokenizer_file="tokenizer.json",
        dim=dim,
        max_length=512,
        query_prefix=str(preset["query_prefix"]) if preset else "",
        passage_prefix=str(preset["passage_prefix"]) if preset else "",
    )
    cfg.models[target_name] = spec
    if activate:
        cfg.active_model = target_name
    return spec
