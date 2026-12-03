from __future__ import annotations

import logging
import os
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from kmem.models import ModelSpec

_log = logging.getLogger(__name__)


def _require_home() -> Path:
    try:
        return Path.home()
    except RuntimeError as exc:
        raise RuntimeError(
            "Cannot determine home directory (container/unmapped UID). "
            "Set KMEM_CONFIG_PATH, KMEM_DB_PATH, and KMEM_MODELS_DIR (or XDG_CONFIG_HOME/XDG_DATA_HOME)."
        ) from exc


def default_config_dir() -> Path:
    if env_xdg := os.environ.get("XDG_CONFIG_HOME"):
        return Path(env_xdg).expanduser() / "kmem"
    if sys.platform == "win32":
        if appdata := os.environ.get("APPDATA"):
            return Path(appdata).expanduser() / "kmem"
        return _require_home() / "AppData" / "Roaming" / "kmem"
    if sys.platform == "darwin":
        return _require_home() / "Library" / "Application Support" / "kmem"
    return _require_home() / ".config" / "kmem"


def default_data_dir() -> Path:
    if env_xdg := os.environ.get("XDG_DATA_HOME"):
        return Path(env_xdg).expanduser() / "kmem"
    if sys.platform == "win32":
        if local_appdata := os.environ.get("LOCALAPPDATA"):
            return Path(local_appdata).expanduser() / "kmem"
        return _require_home() / "AppData" / "Local" / "kmem"
    if sys.platform == "darwin":
        return _require_home() / "Library" / "Application Support" / "kmem"
    return _require_home() / ".local" / "share" / "kmem"


def default_config_path() -> Path:
    if env_path := os.environ.get("KMEM_CONFIG_PATH"):
        return Path(env_path).expanduser()
    return default_config_dir() / "config.toml"


def default_db_path() -> Path:
    if env_path := os.environ.get("KMEM_DB_PATH"):
        return Path(env_path).expanduser()
    return default_data_dir() / "knowledge.db"


def default_models_dir() -> Path:
    if env_models := os.environ.get("KMEM_MODELS_DIR"):
        return Path(env_models).expanduser()
    return default_data_dir() / "models"


def default_models(models_dir: Path | None = None) -> dict[str, ModelSpec]:
    base = (models_dir if models_dir is not None else default_models_dir()).expanduser()
    return {
        "embeddinggemma-2-q4": ModelSpec(
            model_id="embeddinggemma-2-q4",
            backend="onnx_local",
            model_dir=str(base / "embeddinggemma-2-q4"),
            onnx_file="onnx/model_q4.onnx",
            external_data_file="onnx/model_q4.onnx_data",
            tokenizer_file="tokenizer.json",
            dim=768,
            max_length=512,
            query_prefix="task: search result | query: ",
            passage_prefix="title: none | text: ",
        ),
        "embeddinggemma-300m-q4": ModelSpec(
            model_id="embeddinggemma-300m-q4",
            backend="onnx_local",
            model_dir=str(base / "embeddinggemma-300m-q4"),
            onnx_file="onnx/model_q4.onnx",
            external_data_file="onnx/model_q4.onnx_data",
            tokenizer_file="tokenizer.json",
            dim=768,
            max_length=512,
            query_prefix="task: search result | query: ",
            passage_prefix="title: none | text: ",
        ),
        "e5-small-onnx": ModelSpec(
            model_id="e5-small-onnx",
            backend="onnx_local",
            model_dir=str(base / "e5-small-onnx"),
            onnx_file="onnx/model.onnx",
            tokenizer_file="onnx/tokenizer.json",
            dim=384,
            max_length=512,
            query_prefix="query: ",
            passage_prefix="passage: ",
        ),
    }


@dataclass(slots=True)
class KmemConfig:
    """Runtime configuration for kmem."""

    db_path: Path = field(default_factory=default_db_path)
    vector_enabled: bool = False
    max_depth: int = 4
    active_model: str = "embeddinggemma-2-q4"
    allow_secrets: bool = False
    min_vector_score: float = 0.25
    onnx_providers: str = "cpu"
    onnx_threads: int = 0
    vector_backend: str = "auto"
    allowed_file_roots: list[Path] = field(default_factory=list)
    models: dict[str, ModelSpec] = field(default_factory=default_models)


def ensure_secure_dir(path: Path) -> None:
    """Create missing directories and apply 0700 ONLY to directories kmem newly creates."""
    if path.exists():
        return
    missing: list[Path] = []
    cur = path
    while not cur.exists():
        missing.append(cur)
        if cur.parent == cur:
            break
        cur = cur.parent
    for directory in reversed(missing):
        directory.mkdir(exist_ok=True)
        if os.name == "posix":
            try:
                os.chmod(directory, 0o700)
            except OSError as exc:
                _log.warning("Could not chmod 0700 on %s: %s", directory, exc)


def ensure_secure_file(path: Path) -> None:
    """Enforce owner-only 0600 permissions on an existing file on POSIX."""
    if os.name == "posix" and path.exists():
        try:
            os.chmod(path, 0o600)
        except OSError as exc:
            _log.warning("Could not chmod 0600 on %s: %s", path, exc)


def _parse_bool(raw: str) -> bool:
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def load_config(config_path: Path | None = None) -> KmemConfig:
    """Load config from TOML if present, applying env overrides."""
    path = config_path if config_path is not None else default_config_path()
    cfg = KmemConfig()

    if path.exists():
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        core = data.get("core", {})
        if "db_path" in core:
            cfg.db_path = Path(str(core["db_path"])).expanduser()
        if "vector_enabled" in core:
            cfg.vector_enabled = bool(core["vector_enabled"])
        if "max_depth" in core:
            cfg.max_depth = int(core["max_depth"])
        if "active_model" in core:
            cfg.active_model = str(core["active_model"])
        if "allow_secrets" in core:
            cfg.allow_secrets = bool(core["allow_secrets"])
        if "min_vector_score" in core:
            cfg.min_vector_score = float(core["min_vector_score"])
        if "onnx_providers" in core:
            cfg.onnx_providers = str(core["onnx_providers"]).strip().lower()
        if "onnx_threads" in core:
            cfg.onnx_threads = int(core["onnx_threads"])
        if "vector_backend" in core:
            cfg.vector_backend = str(core["vector_backend"]).strip().lower()
        if "allowed_file_roots" in core:
            cfg.allowed_file_roots = [
                Path(str(p)).expanduser() for p in core["allowed_file_roots"]
            ]

        models_raw = data.get("models", {})
        for model_id, m in models_raw.items():
            default_spec = cfg.models.get(model_id)
            onnx_file = str(
                m.get(
                    "onnx_file",
                    default_spec.onnx_file if default_spec else "onnx/model_q4.onnx",
                )
            )
            tokenizer_file = str(
                m.get(
                    "tokenizer_file",
                    default_spec.tokenizer_file if default_spec else "tokenizer.json",
                )
            )
            if "external_data_file" in m:
                external_data_file = str(m["external_data_file"]) or None
            elif default_spec and onnx_file == default_spec.onnx_file:
                external_data_file = default_spec.external_data_file
            else:
                external_data_file = None
            if (
                model_id == "e5-small-onnx"
                and default_spec is not None
                and onnx_file == "onnx/model_quantized.onnx"
                and external_data_file
                in {None, "onnx/model_quantized.onnx_data"}
            ):
                onnx_file = default_spec.onnx_file
                external_data_file = default_spec.external_data_file
            cfg.models[model_id] = ModelSpec(
                model_id=model_id,
                backend=m.get("backend", "onnx_local"),
                model_dir=str(m.get("model_dir", "")),
                onnx_file=onnx_file,
                external_data_file=external_data_file,
                tokenizer_file=tokenizer_file,
                dim=int(m.get("dim", 768)),
                max_length=int(m.get("max_length", 512)),
                query_prefix=str(m.get("query_prefix", "")),
                passage_prefix=str(m.get("passage_prefix", "")),
                pooling=m.get("pooling", "mean"),
                api_base=str(m.get("api_base", "")),
                remote_model=str(m.get("remote_model", "")),
            )

    if env_db := os.environ.get("KMEM_DB_PATH"):
        cfg.db_path = Path(env_db).expanduser()
    if env_vec := os.environ.get("KMEM_VECTOR_ENABLED"):
        cfg.vector_enabled = _parse_bool(env_vec)
    if env_model := os.environ.get("KMEM_ACTIVE_MODEL"):
        cfg.active_model = env_model.strip()
    if env_min_score := os.environ.get("KMEM_MIN_VECTOR_SCORE"):
        cfg.min_vector_score = float(env_min_score.strip())
    if env_providers := os.environ.get("KMEM_ONNX_PROVIDERS"):
        cfg.onnx_providers = env_providers.strip().lower()
    if env_threads := os.environ.get("KMEM_ONNX_THREADS"):
        cfg.onnx_threads = int(env_threads.strip())
    if env_backend := os.environ.get("KMEM_VECTOR_BACKEND"):
        cfg.vector_backend = env_backend.strip().lower()

    return cfg


def _toml_str(val: str) -> str:
    escaped = val.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def save_config(cfg: KmemConfig, config_path: Path | None = None) -> Path:
    """Persist config as TOML with 0700 (newly created dirs) and 0600 file permissions."""
    path = config_path if config_path is not None else default_config_path()
    ensure_secure_dir(path.parent)

    lines: list[str] = [
        "[core]",
        f"db_path = {_toml_str(str(cfg.db_path))}",
        f"vector_enabled = {'true' if cfg.vector_enabled else 'false'}",
        f"max_depth = {cfg.max_depth}",
        f"active_model = {_toml_str(cfg.active_model)}",
        f"allow_secrets = {'true' if cfg.allow_secrets else 'false'}",
        f"min_vector_score = {cfg.min_vector_score}",
        f"onnx_providers = {_toml_str(cfg.onnx_providers)}",
        f"onnx_threads = {cfg.onnx_threads}",
        f"vector_backend = {_toml_str(cfg.vector_backend)}",
    ]
    if cfg.allowed_file_roots:
        roots = ", ".join(_toml_str(str(r)) for r in cfg.allowed_file_roots)
        lines.append(f"allowed_file_roots = [{roots}]")

    for model_id, spec in cfg.models.items():
        lines.extend(
            [
                "",
                f"[models.{_toml_str(model_id)}]",
                f"backend = {_toml_str(spec.backend)}",
                f"model_dir = {_toml_str(spec.model_dir)}",
                f"onnx_file = {_toml_str(spec.onnx_file)}",
                f"tokenizer_file = {_toml_str(spec.tokenizer_file)}",
                f"dim = {spec.dim}",
                f"max_length = {spec.max_length}",
                f"query_prefix = {_toml_str(spec.query_prefix)}",
                f"passage_prefix = {_toml_str(spec.passage_prefix)}",
                f"pooling = {_toml_str(spec.pooling)}",
            ]
        )
        if spec.external_data_file is not None:
            lines.append(
                f"external_data_file = {_toml_str(spec.external_data_file)}"
            )
        if spec.api_base:
            lines.append(f"api_base = {_toml_str(spec.api_base)}")
        if spec.remote_model:
            lines.append(f"remote_model = {_toml_str(spec.remote_model)}")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    ensure_secure_file(path)
    return path
