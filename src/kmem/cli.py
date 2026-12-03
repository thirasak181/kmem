from __future__ import annotations

import argparse
import importlib.resources
import sys
from pathlib import Path

from kmem.config import (
    KmemConfig,
    default_config_path,
    load_config,
    save_config,
)
from kmem.formatter import (
    format_detected_models,
    format_embed_result,
    format_ls,
    format_models,
    format_node,
    format_nodes,
    format_presets,
    format_search_hits,
    format_status,
)
from kmem.model_manager import (
    detect_local_models,
    list_models_status,
    list_presets,
    pull_hf_onnx_model,
    test_model_spec,
)
from kmem.models import ModelSpec, NodeKind, SearchMode
from kmem.search import KnowledgeService
from kmem.security import SecurityError, ValidationError
from kmem.storage import KnowledgeStore

_DEFAULT_INSTRUCTIONS = """# Local Knowledge Memory (`kmem`)

You have access to a 100% local, hierarchical knowledge base via `kmem` (or `kmem_*` MCP tools).

## Retrieval Rules (Token-Efficient)
1. Never load everything. Start with `kmem ls` or `kmem search "<query>"` scoped to a domain.
2. Drill down progressively: `kmem ls <domain>` -> `kmem search` -> `kmem get <path>`.
3. Check `user/` (`kmem ls user`) for user preferences, rules, and working style.

## Storage Rules
1. Use `user/...` for personal preferences/rules, `projects/<name>/...` for codebases, and create new roots (`finance/...`, `learning/...`) as needed (max depth 4, lowercase `a-z0-9_-`).
2. Short notes -> `--content`; large existing files -> `--file`; images -> `--image` (never inline binary).
3. Do not run `kmem embed` automatically unless asked (respect CPU-saving FTS5 mode).
"""


def _load_prompt_text() -> str:
    try:
        res = importlib.resources.files("kmem").joinpath("prompts/agent-instructions.md")
        if res.is_file():
            return res.read_text(encoding="utf-8")
    except (FileNotFoundError, ModuleNotFoundError):
        pass
    return _DEFAULT_INSTRUCTIONS


def _target_install_path(target: str) -> Path | None:
    if target == "antigravity":
        return Path.home() / ".gemini" / "config" / "rules" / "kmem.md"
    if target == "claude":
        return Path.home() / ".claude" / "CLAUDE.md"
    if target == "cursor":
        return Path.cwd() / ".cursor" / "rules" / "kmem.mdc"
    return None


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kmem",
        description="100% local, token-efficient, multi-layer general-knowledge RAG",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Initialize secure config and SQLite database")
    p_init.add_argument("--model-dir", default=None, help="Override path for active model directory")
    p_init.add_argument("--models-dir", default=None, help="Base directory containing model subdirectories")

    p_ls = sub.add_parser("ls", help="List layer nodes under prefix")
    p_ls.add_argument("prefix", nargs="?", default="")
    p_ls.add_argument("--depth", type=int, default=1, help="Layers to expand (1-4)")

    p_put = sub.add_parser("put", help="Create or update a knowledge node")
    p_put.add_argument("path", help="Virtual path (max depth 4, e.g. finance/tax/2026)")
    p_put.add_argument("--summary", required=True, help="Concise 1-line summary")
    p_put.add_argument("--content", default=None, help="Inline text content")
    p_put.add_argument("--file", dest="file_path", default=None, help="Local file reference path")
    p_put.add_argument("--image", dest="image_path", default=None, help="Local image reference path")
    p_put.add_argument("--tags", default="", help="Comma-separated tags")

    p_edit = sub.add_parser("edit", help="Partially update or append to an existing node")
    p_edit.add_argument("path", help="Existing virtual path")
    p_edit.add_argument("--summary", default=None, help="New 1-line summary")
    p_edit.add_argument("--content", default=None, help="Replace full inline content")
    p_edit.add_argument("--append", default=None, help="Append text to existing content")
    p_edit.add_argument("--old-text", default=None, help="Exact substring to replace")
    p_edit.add_argument("--new-text", default=None, help="Replacement text for --old-text")
    p_edit.add_argument("--file", dest="file_path", default=None, help="Update local file path")
    p_edit.add_argument("--tags", default=None, help="Replace tags (comma-separated)")
    p_edit.add_argument("--add-tags", default=None, help="Add tags (comma-separated)")
    p_edit.add_argument("--remove-tags", default=None, help="Remove tags (comma-separated)")

    p_get = sub.add_parser("get", help="Read full details for one or more virtual paths")
    p_get.add_argument("paths", nargs="+")

    p_search = sub.add_parser("search", help="Search knowledge base (FTS5 or Hybrid)")
    p_search.add_argument("queries", nargs="+", help="One or more search queries")
    p_search.add_argument("--scope", default=None, help="Restrict to virtual path prefix")
    p_search.add_argument("--mode", choices=["auto", "fts", "hybrid"], default="auto")
    p_search.add_argument("--k", type=int, default=5)

    p_rm = sub.add_parser("rm", help="Delete a knowledge node or subtree")
    p_rm.add_argument("path")
    p_rm.add_argument("-r", "--recursive", action="store_true", help="Delete path and all descendants")

    sub.add_parser("status", help="Show mode, active model, and embedding queue stats")

    p_embed = sub.add_parser("embed", help="Embed pending/stale nodes for active model")
    p_embed.add_argument("--scope", default=None)
    p_embed.add_argument("--limit", type=int, default=50)

    p_cfg = sub.add_parser("config", help="Get or set configuration options")
    cfg_sub = p_cfg.add_subparsers(dest="cfg_action", required=True)
    p_cfg_get = cfg_sub.add_parser("get")
    p_cfg_get.add_argument(
        "key",
        choices=[
            "vector_enabled",
            "active_model",
            "max_depth",
            "min_vector_score",
            "onnx_providers",
            "onnx_threads",
            "vector_backend",
            "db_path",
        ],
    )
    p_cfg_set = cfg_sub.add_parser("set")
    p_cfg_set.add_argument(
        "key",
        choices=[
            "vector_enabled",
            "active_model",
            "max_depth",
            "min_vector_score",
            "onnx_providers",
            "onnx_threads",
            "vector_backend",
        ],
    )
    p_cfg_set.add_argument("value")

    p_exp = sub.add_parser("export-prompt", help="Print or install client-agnostic agent instructions")
    p_exp.add_argument("--target", choices=["antigravity", "claude", "cursor", "generic"], default="generic")
    p_exp.add_argument("--install", action="store_true", help="Write prompt to target global/project rule file")

    p_model = sub.add_parser("model", help="List, detect, or pull local ONNX embedding models")
    model_sub = p_model.add_subparsers(dest="model_action", required=True)
    model_sub.add_parser("list", help="List configured ONNX models and installation status")
    model_sub.add_parser("presets", help="List built-in Hugging Face ONNX presets")
    p_mdetect = model_sub.add_parser("detect", help="Scan local folders for ONNX embedding bundles")
    p_mdetect.add_argument("--dir", dest="scan_dir", default=None, help="Directory to scan for model subfolders")
    p_mdetect.add_argument("--register", action="store_true", help="Register detected models into config")
    p_mpull = model_sub.add_parser("pull", help="Download an ONNX model from Hugging Face")
    p_mpull.add_argument("source", help="Preset name, <owner>/<repo>, or https://huggingface.co/<owner>/<repo>")
    p_mpull.add_argument("--name", default=None, help="Local model_id name in config")
    p_mpull.add_argument("--onnx-file", default=None, help="Relative path to .onnx inside repo (default: onnx/model_q4.onnx)")
    p_mpull.add_argument("--tokenizer-file", default=None, help="Relative path to tokenizer.json inside repo (default: tokenizer.json)")
    p_mpull.add_argument("--external-data-file", default=None, help="Relative path to ONNX external weights data file when required")
    p_mpull.add_argument("--revision", default="main", help="Hugging Face git ref or commit hash (default: main)")
    p_mpull.add_argument("--sha256", default=None, help="Optional expected SHA-256 hex digest of downloaded .onnx file")
    p_mpull.add_argument("--models-dir", default=None, help="Override base models directory")
    p_mpull.add_argument("--activate", action="store_true", help="Set as active_model after downloading")
    p_mtest = model_sub.add_parser("test", help="Run a semantic sanity check on an installed model")
    p_mtest.add_argument("model_id", nargs="?", default=None, help="Model ID to test (defaults to active_model)")
    p_mhttp = model_sub.add_parser(
        "add-http",
        help="Register a local OpenAI-compatible HTTP embedder (Ollama / llama.cpp)",
    )
    p_mhttp.add_argument("name", help="Local model_id name in config")
    p_mhttp.add_argument("--api-base", required=True, help="Local OpenAI base URL (e.g. http://127.0.0.1:11434/v1)")
    p_mhttp.add_argument("--dim", type=int, required=True, help="Embedding vector dimension")
    p_mhttp.add_argument("--remote-model", default="", help="Model name passed in HTTP payload")
    p_mhttp.add_argument("--query-prefix", default="", help="Optional prefix for query inputs")
    p_mhttp.add_argument("--passage-prefix", default="", help="Optional prefix for passage inputs")
    p_mhttp.add_argument("--activate", action="store_true", help="Set as active_model")

    p_doc = sub.add_parser("doctor", help="Verify environment, SQLite FTS5, ONNX runtime, and optional model inference")
    p_doc.add_argument("--check-model", action="store_true", help="Load active ONNX model and run 1 smoke inference")

    p_export = sub.add_parser("export", help="Export knowledge nodes to portable JSONL or .tar.gz bundle")
    p_export.add_argument("file", help="Output .jsonl or .tar.gz file path")
    p_export.add_argument("--scope", default=None, help="Optional virtual path prefix to export")
    p_export.add_argument(
        "--include-vectors",
        action="store_true",
        help="Include precomputed vectors for active_model in export",
    )
    p_export.add_argument(
        "--bundle-files",
        action="store_true",
        help="Package referenced local files into a portable .tar.gz bundle",
    )

    p_import = sub.add_parser("import", help="Import knowledge nodes from portable JSONL or .tar.gz bundle")
    p_import.add_argument("file", help="Input .jsonl or .tar.gz file path")
    p_import.add_argument(
        "--strict-files",
        action="store_true",
        help="Fail instead of skipping file_ref/image_ref entries whose local file is absent",
    )
    p_import.add_argument(
        "--on-conflict",
        choices=["overwrite", "skip", "newer"],
        default="overwrite",
        help="Conflict handling when virtual path already exists (default: overwrite)",
    )
    p_import.add_argument(
        "--no-vectors",
        action="store_true",
        help="Ignore exported vectors and re-embed only if needed",
    )
    p_import.add_argument(
        "--files-dir",
        default=None,
        help="Destination folder for extracted files when importing a .tar.gz bundle",
    )

    p_mcp_cfg = sub.add_parser(
        "mcp-config",
        help="Print copy-paste JSON config with absolute paths for MCP clients",
    )
    p_mcp_cfg.add_argument(
        "--client",
        choices=["claude", "cursor", "antigravity", "generic"],
        default="generic",
    )
    p_mcp_cfg.add_argument(
        "--mode",
        choices=["binary", "uvx", "docker"],
        default="binary",
    )
    p_mcp_cfg.add_argument("--image", default="kmem:full", help="Docker image name for --mode docker")
    p_mcp_cfg.add_argument("--volume", default="kmem-data", help="Docker named volume for --mode docker")

    return parser


def _configure_utf8_stdio() -> None:
    for stream, raw_stream in ((sys.stdout, sys.__stdout__), (sys.stderr, sys.__stderr__)):
        if stream is raw_stream and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def _open_service(cfg: KmemConfig) -> tuple[KnowledgeStore, KnowledgeService]:
    store = KnowledgeStore(cfg.db_path, max_depth=cfg.max_depth)
    return store, KnowledgeService(store, cfg)


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_stdio()
    parser = _build_parser()
    args = parser.parse_args(argv)
    cfg_path = default_config_path()

    try:
        if args.command == "init":
            cfg = load_config(cfg_path)
            if args.models_dir:
                base_models = Path(args.models_dir).expanduser()
                for model_id, spec in cfg.models.items():
                    spec.model_dir = str(base_models / model_id)
            if args.model_dir and cfg.active_model in cfg.models:
                cfg.models[cfg.active_model].model_dir = str(Path(args.model_dir).expanduser())
            saved = save_config(cfg, cfg_path)
            store = KnowledgeStore(cfg.db_path, max_depth=cfg.max_depth)
            store.close()
            print(f"initialized | config: {saved} | db: {cfg.db_path}")
            return 0

        if args.command == "export-prompt":
            text = _load_prompt_text()
            if args.install:
                dest = _target_install_path(args.target)
                if dest is None:
                    print(text)
                    return 0
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(text, encoding="utf-8")
                print(f"installed: {dest}")
            else:
                print(text)
            return 0

        if args.command == "mcp-config":
            from kmem.mcp_config import generate_mcp_config

            print(
                generate_mcp_config(
                    client=args.client,
                    mode=args.mode,
                    image=args.image,
                    volume=args.volume,
                )
            )
            return 0

        cfg = load_config(cfg_path)

        if args.command == "doctor":
            from kmem.doctor import run_doctor

            ok, report = run_doctor(cfg, check_model=args.check_model)
            print(report)
            return 0 if ok else 1

        if args.command == "model":
            if args.model_action == "list":
                print(format_models(list_models_status(cfg)))
                return 0
            if args.model_action == "presets":
                print(format_presets(list_presets()))
                return 0
            if args.model_action == "detect":
                detected = detect_local_models(
                    cfg,
                    scan_dir=Path(args.scan_dir).expanduser() if args.scan_dir else None,
                    register=args.register,
                )
                if args.register and detected:
                    save_config(cfg, cfg_path)
                print(format_detected_models(detected))
                return 0
            if args.model_action == "pull":
                spec = pull_hf_onnx_model(
                    source=args.source,
                    cfg=cfg,
                    name=args.name,
                    onnx_file=args.onnx_file,
                    tokenizer_file=args.tokenizer_file,
                    external_data_file=args.external_data_file,
                    models_dir=Path(args.models_dir).expanduser() if args.models_dir else None,
                    activate=args.activate,
                    revision=args.revision,
                    sha256=args.sha256,
                )
                save_config(cfg, cfg_path)
                print(
                    f"pulled: {spec.model_id} | dim: {spec.dim}d | active: {cfg.active_model == spec.model_id} | dir: {spec.model_dir}"
                )
                return 0
            if args.model_action == "test":
                target_id = args.model_id or cfg.active_model
                if target_id not in cfg.models:
                    raise ValidationError(f"Unknown model: {target_id}")
                res = test_model_spec(
                    cfg.models[target_id],
                    onnx_providers=cfg.onnx_providers,
                    onnx_threads=cfg.onnx_threads,
                )
                state = "OK" if res["passed"] else "WARN"
                print(
                    f"model test [{state}]: {res['model_id']} | dim={res['dim']} | norm={res['norm']} "
                    f"| related={res['sim_related']} > unrelated={res['sim_unrelated']} | latency={res['latency_ms']}ms"
                )
                return 0 if res["passed"] else 1
            if args.model_action == "add-http":
                from kmem.embedder import _validate_local_api_base
                from kmem.model_manager import _validate_model_id

                mid = _validate_model_id(args.name)
                clean_url = _validate_local_api_base(args.api_base)
                if args.dim <= 0:
                    raise ValidationError("--dim must be > 0.")
                cfg.models[mid] = ModelSpec(
                    model_id=mid,
                    backend="openai_http",
                    api_base=clean_url,
                    remote_model=args.remote_model.strip(),
                    dim=args.dim,
                    query_prefix=args.query_prefix,
                    passage_prefix=args.passage_prefix,
                )
                if args.activate:
                    cfg.active_model = mid
                save_config(cfg, cfg_path)
                print(
                    f"registered http model: {mid} | dim: {args.dim}d | active: {cfg.active_model == mid} | url: {clean_url}"
                )
                return 0

        if args.command == "config":
            if args.cfg_action == "get":
                print(getattr(cfg, args.key))
                return 0
            if args.key == "vector_enabled":
                val = args.value.strip().lower()
                if val not in {"true", "false", "1", "0"}:
                    raise ValidationError("vector_enabled must be true or false")
                cfg.vector_enabled = val in {"true", "1"}
            elif args.key == "active_model":
                if args.value not in cfg.models:
                    raise ValidationError(f"Unknown model: {args.value}")
                cfg.active_model = args.value
            elif args.key == "max_depth":
                depth = int(args.value)
                if not 1 <= depth <= 8:
                    raise ValidationError("max_depth must be between 1 and 8")
                cfg.max_depth = depth
            elif args.key == "min_vector_score":
                score = float(args.value)
                if not 0.0 <= score <= 1.0:
                    raise ValidationError("min_vector_score must be between 0.0 and 1.0")
                cfg.min_vector_score = score
            elif args.key == "onnx_providers":
                prov = args.value.strip().lower()
                if prov not in {"cpu", "auto", "cuda", "dml", "directml", "rocm", "coreml"}:
                    raise ValidationError("onnx_providers must be one of cpu, auto, cuda, dml, rocm, coreml")
                cfg.onnx_providers = prov
            elif args.key == "onnx_threads":
                threads = int(args.value)
                if threads < 0 or threads > 256:
                    raise ValidationError("onnx_threads must be between 0 and 256")
                cfg.onnx_threads = threads
            elif args.key == "vector_backend":
                vb = args.value.strip().lower()
                if vb not in {"auto", "numpy", "sqlite_vec"}:
                    raise ValidationError("vector_backend must be auto, numpy, or sqlite_vec")
                cfg.vector_backend = vb
            save_config(cfg, cfg_path)
            print(f"{args.key}={getattr(cfg, args.key)}")
            return 0

        store, svc = _open_service(cfg)
        try:
            if args.command == "ls":
                print(format_ls(svc.ls(args.prefix, depth=args.depth), args.prefix))
                return 0

            if args.command == "put":
                if args.image_path and args.file_path:
                    raise ValidationError("Specify only one of --file or --image.")
                if args.image_path:
                    kind: NodeKind = "image_ref"
                    fpath = args.image_path
                    if args.content is not None:
                        raise ValidationError("--image cannot be combined with --content.")
                elif args.file_path:
                    kind = "file_ref"
                    fpath = args.file_path
                else:
                    kind = "inline"
                    fpath = None
                tags = [t.strip() for t in args.tags.split(",") if t.strip()]
                node = svc.put(
                    path=args.path,
                    kind=kind,
                    summary=args.summary,
                    content=args.content,
                    file_path=fpath,
                    tags=tags,
                )
                print(f"saved: {node.path} ({node.kind})")
                return 0

            if args.command == "edit":
                tags = [t.strip() for t in args.tags.split(",") if t.strip()] if args.tags is not None else None
                add_tags = [t.strip() for t in args.add_tags.split(",") if t.strip()] if args.add_tags else None
                remove_tags = [t.strip() for t in args.remove_tags.split(",") if t.strip()] if args.remove_tags else None
                node = svc.edit(
                    path=args.path,
                    summary=args.summary,
                    content=args.content,
                    append=args.append,
                    old_text=args.old_text,
                    new_text=args.new_text,
                    file_path=args.file_path,
                    tags=tags,
                    add_tags=add_tags,
                    remove_tags=remove_tags,
                )
                print(f"updated: {node.path} ({node.kind})")
                return 0

            if args.command == "get":
                if len(args.paths) == 1:
                    node = svc.get(args.paths[0])
                    if node is None:
                        print(f"not found: {args.paths[0]}", file=sys.stderr)
                        return 1
                    print(format_node(node))
                    return 0
                items = svc.get_many(args.paths)
                print(format_nodes(items))
                return 0 if any(n is not None for _p, n in items) else 1

            if args.command == "search":
                mode: SearchMode = args.mode
                hits = svc.search_many(
                    args.queries, scope=args.scope, mode=mode, k=args.k
                )
                print(format_search_hits(hits))
                return 0

            if args.command == "rm":
                removed = svc.rm(args.path, recursive=args.recursive)
                if removed == 0:
                    print(f"not found: {args.path}")
                    return 1
                print(f"removed: {args.path} ({removed})")
                return 0

            if args.command == "status":
                stats = svc.status()
                print(format_status(stats, cfg.vector_enabled, cfg.active_model))
                return 0

            if args.command == "embed":
                res = svc.embed_pending(scope=args.scope, limit=args.limit)
                print(format_embed_result(res))
                return 0

            if args.command == "export":
                from kmem.transfer import export_bundle, export_jsonl

                out_path = Path(args.file)
                is_bundle = args.bundle_files or out_path.name.endswith((".tar.gz", ".tgz"))
                if is_bundle:
                    res = export_bundle(
                        store,
                        out_path,
                        scope=args.scope,
                        include_vectors=args.include_vectors,
                        model_id=cfg.active_model,
                    )
                    print(
                        f"exported bundle: {res['nodes']} nodes | {res['files']} files -> {out_path.expanduser()}"
                    )
                else:
                    count = export_jsonl(
                        store,
                        out_path,
                        scope=args.scope,
                        include_vectors=args.include_vectors,
                        model_id=cfg.active_model,
                    )
                    print(f"exported: {count} -> {out_path.expanduser()}")
                return 0

            if args.command == "import":
                from kmem.transfer import import_bundle, import_jsonl

                in_path = Path(args.file)
                if in_path.name.endswith((".tar.gz", ".tgz")):
                    stats = import_bundle(
                        svc,
                        in_path,
                        files_dest_dir=Path(args.files_dir).expanduser() if args.files_dir else None,
                        skip_missing_files=not args.strict_files,
                        on_conflict=args.on_conflict,
                        import_vectors=not args.no_vectors,
                    )
                else:
                    stats = import_jsonl(
                        svc,
                        in_path,
                        skip_missing_files=not args.strict_files,
                        on_conflict=args.on_conflict,
                        import_vectors=not args.no_vectors,
                    )
                print(
                    f"imported: {stats['imported']} | skipped_missing_files: {stats['skipped']} "
                    f"| skipped_conflict: {stats['skipped_conflict']} | vectors_restored: {stats['vectors_restored']}"
                )
                return 0
        finally:
            store.close()

    except (ValidationError, SecurityError, FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
