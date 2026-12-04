# `kmem` — Local Multi-Layer General-Knowledge RAG

`kmem` is a **100% local, token-efficient, multi-layer Retrieval-Augmented Generation (RAG)** tool and optional MCP server designed for AI coding agents and personal knowledge management.

It stores **general knowledge across any domain** (`user/`, `projects/`, `finance/`, `learning/`, etc.)—not just software projects—using a virtual filesystem hierarchy, SQLite FTS5 full-text search, and optional local ONNX vector embeddings with explicit `pending`/`embedded`/`stale` tracking so you never burn CPU running embedding models unnecessarily.

---

## Why `kmem`?

* **Multi-Layer Progressive Retrieval:** Agents browse `ls` (Layer 0/1) -> `search` (Layer 2) -> `get` (Layer 3) instead of stuffing your entire memory into every prompt.
* **Token-Efficient Addressing & Output:** Uses short human-readable paths (e.g., `finance/tax/2026`) instead of long UUIDs, and emits compact pipe-delimited output (`path | [source:score] | summary | snippet`).
* **CPU-Saving by Default:** Runs on **SQLite FTS5** with zero ML overhead (`vector_enabled = false`). When plugged in or ready, run `kmem embed` to vectorize only `pending` or `stale` items.
* **Pluggable Local Models:** Not locked to one model. Configure any local ONNX embedding model in `config.toml` (defaults to **EmbeddingGemma 2 Q4** in text-only mode without loading vision/audio encoders).
* **Flexible Storage:** Store short notes `inline`, point to large docs/PDFs via `file_ref`, and store images strictly as `image_ref` (`file_path` + caption/summary, never raw binary blobs in SQLite).
* **Client-Agnostic:** Works with **Antigravity, Claude Code, Cursor, Codex, OpenCode**, or straight from your terminal—either via CLI or stdio MCP (`kmem-mcp`).

---

## System Requirements & Dependencies

| Component | Requirement | Needed For |
| :--- | :--- | :--- |
| **OS** | Linux (`glibc >= 2.28`), macOS, Windows x64 (`python.org` 64-bit), WSL2 | Core |
| **Python** | `3.11` – `3.13` (64-bit; tested on Python 3.12) | Core & `[vector]` |
| **Windows Native Deps** | **Microsoft Visual C++ Redistributable (x64)**; add Python `Scripts\` to `PATH` | `[vector]` (`onnxruntime`) on Windows |
| **SQLite** | Built-in Python `sqlite3` compiled with **FTS5** | Core (`ls`, `put`, `get`, `search --mode fts`) |
| **Core Python Deps** | **None** (100% Python standard library) | Core CLI & FTS5 mode |
| **`[vector]` Extra** | `onnxruntime >= 1.19`, `tokenizers >= 0.20`, `numpy >= 1.26` *(mutually exclusive with `[vector-gpu]`/`[vector-dml]`/`[vector-rocm]`)* | Local CPU / macOS CoreML ONNX embeddings |
| **`[vector-gpu]` / `[vector-dml]` / `[vector-rocm]`** | `onnxruntime-gpu` (NVIDIA CUDA 12), `onnxruntime-directml` (Windows DX12), `onnxruntime-rocm` (Linux AMD) — **install ONLY ONE ORT variant per venv** | Optional GPU acceleration (automatic CPU fallback) |
| **`[vector-ann]` Extra** | `sqlite-vec >= 0.1.6` *(on macOS requires Homebrew Python with `enable_load_extension`)* | Single-file SQLite ANN vector index for `10k+` chunks |
| **`openai_http` Backend** | Zero extra packages — connects to local `ollama` / `llama.cpp` `/v1/embeddings` | Fallback when ONNX wheels are unavailable (Alpine, Windows ARM64, 32-bit) |
| **`[mcp]` Extra** | `mcp >= 1.2, < 2` | Optional `kmem-mcp` stdio MCP server |
| **Container** | Debian `python:3.12-slim` (glibc) + `libgomp1` for `[vector]` *(Alpine musl is NOT supported for ONNX)* | Docker (`core` / `full`) |
| **Local Model Weights** | ONNX embedding model + `tokenizer.json` and any required external weights file (e.g. `embeddinggemma-2-q4`, `embeddinggemma-300m-q4`, or `e5-small-onnx`) | `[vector]` mode only |

> **Platform Non-Guarantees:** Core FTS5 mode runs anywhere Python 3.11+ has SQLite FTS5. However, `[vector]` (`onnxruntime`) is **not supported** on 32-bit Python, Alpine Linux (`musl`), Linux older than `manylinux_2_28` (`glibc < 2.28`), or Windows ARM64. On Windows, **Microsoft Store Python** is discouraged because AppData virtualization can isolate DB paths across tools—use the official 64-bit `python.org` installer instead.

---

## Installation

### 1. Install `kmem`

**Zero-Clone Installation (Recommended for end users):**
```bash
# Once published to PyPI:
pip install "kmem[vector,mcp]"

# Or install directly from Git via uv tool / pip without cloning:
uv tool install "kmem[vector,mcp] @ git+https://github.com/<owner>/kmem.git"

# Or run directly via GHCR / Docker (see Docker section below):
docker pull ghcr.io/<owner>/kmem:full
```

**From Local Source Checkout:**
```bash
# Core only (zero third-party dependencies, FTS5 mode):
pip install -e .

# Full install (with local ONNX vector engine + MCP server):
pip install -e ".[vector,mcp]"
```

*(Using `uv`)*:
```bash
uv venv --python 3.12 --seed
.venv/bin/pip install -e ".[vector,mcp,dev]"
```

On Windows PowerShell, use:
```powershell
uv venv --python 3.12 --seed
.venv\Scripts\python -m pip install -e ".[vector,mcp,dev]"

# Verify environment, UTF-8 console, ONNX runtime, and MCP on Windows:
powershell -ExecutionPolicy Bypass -File scripts\verify_windows.ps1
```

### Verify Your Environment (`kmem doctor`)
Run `kmem doctor` on any machine (Linux, macOS, Windows, or container) to check Python architecture, SQLite FTS5, directory writability, `onnxruntime` providers, and `[mcp]`:
```bash
kmem doctor
kmem doctor --check-model   # Also loads active ONNX model and runs 1 smoke inference
```

### 2. Install Local ONNX Embedding Models (Optional — only for Vector Search)

`kmem` works immediately in **FTS5 mode** without any model files. To enable Vector / Hybrid search:

> **Important (ONNX Requirement):** `kmem` runs locally on **ONNX Runtime (`onnxruntime`)**. Any embedding model you use **MUST be in ONNX format** (containing an `.onnx` model file, `tokenizer.json`, and any external weights referenced by the ONNX graph — PyTorch `.safetensors`/`.pt` and GGUF weights are not supported). Model weights are never committed to Git.

Models are stored in a dedicated OS-standard `models/` folder (e.g. `~/.local/share/kmem/models/` on Linux, `~/Library/Application Support/kmem/models/` on macOS, `%LOCALAPPDATA%\kmem\models\` on Windows).

ONNX model files are portable data, but `onnxruntime` is an OS/CPU-architecture-specific Python package that must be installed separately on each device. kmem uses its CPU execution provider; models requiring unsupported operators may not run on every runtime/device. `kmem model list` reports a preset as missing unless its ONNX file, tokenizer, and required external weights are all present.

**Option A — Pull directly from Hugging Face (`kmem model pull`):**
```bash
# Inspect built-in ONNX presets and currently configured models
kmem model presets
kmem model list

# Pull a built-in ONNX preset (supports optional --revision & --sha256 verification)
kmem model pull embeddinggemma-2-q4 --activate
# Or pull the E5 preset (470 MB ONNX file plus tokenizer):
kmem model pull e5-small-onnx --activate --revision main

# Or pull any ONNX repo by Hugging Face URL (or owner/repo)
kmem model pull https://huggingface.co/onnx-community/embeddinggemma-300m-ONNX --activate
```

The E5 preset selects its repository's nested tokenizer at `onnx/tokenizer.json`. The built-in EmbeddingGemma presets also download their external weights sidecars; E5 uses the repository's self-contained `onnx/model.onnx` and does not have a sidecar. For other repositories with a non-root tokenizer, pass `--tokenizer-file <relative/path/to/tokenizer.json>`. For custom repositories, kmem checks `<onnx-file>_data` by default, or you can specify another path with `--external-data-file <relative/path>` when the ONNX graph references external data.

**Option B — Auto-detect existing local ONNX models on disk (`kmem model detect`):**
```bash
# Scan default models dir or a custom folder and register usable ONNX bundles automatically:
kmem model detect --dir /path/to/local_ai_models --register

# Or initialize pointing to an existing models directory:
kmem init --models-dir /path/to/local_ai_models
```

### Default Storage Locations by OS

`kmem` separates the repository location from user config and data directories:

| OS | Config (`config.toml`) | Data (`knowledge.db` & `models/`) |
| :--- | :--- | :--- |
| **Linux** | `~/.config/kmem/` *(or `$XDG_CONFIG_HOME/kmem`)* | `~/.local/share/kmem/` *(or `$XDG_DATA_HOME/kmem`)* |
| **macOS** | `~/Library/Application Support/kmem/` | `~/Library/Application Support/kmem/` |
| **Windows** | `%APPDATA%\kmem\` | `%LOCALAPPDATA%\kmem\` |

Override at any time via `KMEM_CONFIG_PATH`, `KMEM_DB_PATH`, and `KMEM_MODELS_DIR`.

Config/database/model locations are local to each installation. For another device, install `kmem[vector]`, pull the model there with `kmem model pull <preset> --activate`, and copy/import only the SQLite database if you want to migrate inline notes. Existing absolute file/image references only work if those files are also present at the same path on the destination device.

---

## Architecture & How It Works

```text
  Agent / Terminal
         │
         ├──► CLI (`kmem`)  ─────────────────────────┐
         └──► Optional stdio MCP (`kmem-mcp`) ───────┤
                                                     ▼
                                           KnowledgeService
                                    (Security & Path Validation)
                                                     │
                ┌────────────────────────────────────┴───────────────────────────────────┐
                ▼                                                                        ▼
      SQLite (WAL + FTS5)                                                    OnnxLocalEmbedder (Lazy)
  • nodes (virtual path, depth<=4)                                       • NOT imported on ls / fts
  • nodes_fts (unicode61 BM25)                                           • Text-only Gemma 2 support
  • node_vectors (path, model_id, content_hash)                          • Pluggable via config.toml
```

### Multi-Layer Virtual Path Hierarchy (Max Depth = 4)
* **Depth 1 (Root Domain):** `user`, `projects`, `finance`, `learning`, ... *(agents create new roots dynamically)*
* **Depth 2 (Topic):** `user/prefs`, `finance/tax`, `projects/kmem`
* **Depth 3 (Entity):** `finance/tax/2026`, `projects/kmem/schema`
* **Depth 4 (Sub-item):** `projects/kmem/schema/vectors`

Path segment rules: lowercase `a-z`, `0-9`, `-`, `_` only; maximum 4 segments.

### CPU-Saving & Embedding Queue Lifecycle
Every node tracks `content_hash = sha256(kind + summary + content + file_path + tags)` using canonical JSON fields.
Vectors are stored in `node_vectors` keyed by `(path, model_id)`:

* **`pending`**: Node has no vector for `active_model`.
* **`embedded`**: Vector exists and `node_vectors.content_hash == nodes.content_hash`.
* **`stale`**: Node was edited so hashes no longer match (or you switched `active_model`).

When `vector_enabled = false` (default), `kmem search` runs **SQLite FTS5** in milliseconds without importing `onnxruntime` or touching CPU/RAM. Whenever you are ready to vectorize:
```bash
kmem embed --limit 50
kmem config set vector_enabled true
```
`kmem search "<query>" --mode auto` will then combine **FTS5 + Cosine Similarity** using **Reciprocal Rank Fusion (RRF)**.

> **Scale Note:** Hybrid vector similarity is computed in memory over the active model/scope's vectors (`node_vectors`), which is fast and dependency-free for personal knowledge bases (hundreds to a few thousand nodes). For very large corpora, filter searches with `--scope <prefix>` or use FTS5-only mode.

---

## Usage Examples

```bash
# 1. Store personal preferences, general topics, file links, or image paths
kmem put user/prefs/style --summary "Concise Thai, modular Python" --content "Always separate modules cleanly." --tags style,python
kmem put finance/tax/2026 --summary "2026 SSF/RMF tax rules" --file ~/Documents/tax_2026.pdf --tags tax
kmem put finance/receipts/gpu --summary "Laptop receipt Dec 2026" --image ~/Pictures/receipt.png --tags receipt

# 2. Browse progressively (Layer 0 -> Layer 1)
kmem ls
kmem ls finance

# 3. Search (FTS5 by default, or hybrid when vector_enabled=true)
kmem search "tax deductions" --scope finance --k 5
kmem get finance/tax/2026

# 4. Check queue and run deferred batch embedding
kmem status
kmem embed --limit 25

# 5. Switch embedding model, tune providers/threads, or sanity-test a model
kmem config set active_model embeddinggemma-300m-q4
kmem config set min_vector_score 0.25
kmem config set onnx_providers auto   # cpu | auto | cuda | dml | rocm | coreml
kmem config set onnx_threads 4
kmem model test embeddinggemma-300m-q4

# 6. Register a local HTTP embedder (Ollama / llama.cpp) as zero-dep ONNX fallback
kmem model add-http ollama-nomic --api-base http://127.0.0.1:11434/v1 --dim 768 --remote-model nomic-embed-text --activate

# 7. Export and import portable backups (including vectors and bundled files)
kmem export backup.jsonl --include-vectors
kmem import backup.jsonl --on-conflict newer
kmem export portable.tar.gz --bundle-files --include-vectors
kmem import portable.tar.gz --files-dir ~/.local/share/kmem/imported_files
```

---

## Security & Data Protection

`kmem` is built for personal local workflows, with explicit boundaries:
1. **Zero Network Egress (Runtime):** Normal `kmem` operations (`init`, `put`, `ls`, `get`, `search`, `embed`, `kmem-mcp`) are 100% offline with zero telemetry or cloud calls. Network access occurs **only** when you explicitly run `kmem model pull` to download an ONNX model from `https://huggingface.co`.
2. **Owner-Only Permissions (POSIX):** Directories newly created by `kmem` receive `0700` and config/database files receive `0600` (existing parent directories such as `/tmp` or shared folders are never modified). Because local AI agents run under your OS user account, they share owner access without per-agent grants.
3. **Path Traversal Guard:** Virtual paths reject `..`, control characters, uppercase/whitespace, and depth > 4.
4. **File Reference Guard (Denylist + Optional Allowlist):** Requires `--file` and `--image` to point to an existing regular file on the local machine. Blocks references to `~/.ssh`, `~/.gnupg`, `~/.aws`, `~/.kube`, `/etc`, `/proc`, `/sys`, and `/root`. For strict sandboxing, configure `allowed_file_roots` in `config.toml` (remember `kmem` stores path references and does not enforce OS-level agent file sandboxing on its own).
5. **Secret Guard:** Scans `summary`, `content`, `tags`, and `file_path` before saving and blocks private keys, GitHub tokens, AWS keys, and API keys (`allow_secrets = false` by default).
6. **FTS5 Query Sanitization:** Safely quotes queries so symbols like `C++`, `foo:bar`, or unclosed quotes cannot trigger SQLite FTS syntax errors.
7. **Stdio-Only MCP:** `kmem-mcp` communicates exclusively over local `stdio` (never opens network ports).

**Storage portability:** Inline nodes store full text in SQLite. `file_ref` and `image_ref` store an absolute resolved path to an existing local file and do not copy or read file contents; moving that database to another machine will not carry the referenced files.

---

## Agent Integration (Client-Agnostic)

### For AI Agents: Installing `kmem`

Many MCP clients lazy-load or defer tool schemas and drop `InitializeResult.instructions` from the initial system prompt. Because of that, **registering `kmem-mcp` alone is not enough**: future sessions will not know to check `user/` context first or that `kmem` also provides a CLI for admin commands.

If you are an AI agent installing `kmem` for a user, complete **all three steps**:

1. **Install `kmem` & register `kmem-mcp`** in the client's MCP config using `kmem mcp-config --client <client> --mode binary` (or `uvx` / `docker`).
2. **Install the `kmem` skill (`skills/kmem/SKILL.md`)** into the client's standard skills directory (e.g. `~/.gemini/config/skills/kmem/SKILL.md` for Antigravity, `~/.claude/skills/kmem/SKILL.md` for Claude Code, `~/.codex/skills/kmem/SKILL.md` for Codex, `.cursor/skills/kmem/SKILL.md` for Cursor, or `.agents/skills/kmem/SKILL.md` for project scope).
3. **Add a short pointer (do NOT copy the full manual)** to the client's auto-loaded instruction file (`~/.gemini/GEMINI.md`, `~/.claude/CLAUDE.md`, `~/.codex/AGENTS.md`, or `AGENTS.md`) so every session activates the `kmem` skill at task start:

   ```markdown
   <!-- kmem:start -->
   - **Long-term memory (`kmem`):** Activate the `kmem` skill at the start of new tasks to understand user/project context first (`kmem_ls("", depth=2)`), and follow it for storing durable knowledge or running `kmem` CLI admin commands.
   <!-- kmem:end -->
   ```

You can perform steps 2 and 3 automatically with a single command (`kmem export-prompt --target <client> --install`).

### Option 1: Skill + Pointer Installation *(Recommended Across Clients)*
Install both `skills/kmem/SKILL.md` and the idempotent 2-line pointer block for your AI tool:

```bash
# Antigravity (~/.gemini/config/skills/kmem/SKILL.md + ~/.gemini/GEMINI.md)
kmem export-prompt --target antigravity --install

# Claude Code (~/.claude/skills/kmem/SKILL.md + ~/.claude/CLAUDE.md)
kmem export-prompt --target claude --install

# Codex (~/.codex/skills/kmem/SKILL.md + ~/.codex/AGENTS.md)
kmem export-prompt --target codex --install

# Cursor (.cursor/skills/kmem/SKILL.md + .cursor/rules/kmem.mdc)
kmem export-prompt --target cursor --install

# Generic / Repo-local (.agents/skills/kmem/SKILL.md + ./AGENTS.md)
kmem export-prompt --target project --install

# Inspect raw output without writing files (--format instructions | skill | pointer)
kmem export-prompt --format skill
kmem export-prompt --format pointer
```

### Option 2: Optional MCP Server (`kmem-mcp`)
GUI desktop clients (Claude Desktop, Cursor, Antigravity) often do not inherit your shell `PATH`. Generate an absolute-path MCP config automatically:
```bash
kmem mcp-config --client claude --mode binary   # or --mode uvx | --mode docker
```
Example output for `mcp_config.json` / `claude_desktop_config.json`:
```json
{
  "mcpServers": {
    "kmem": {
      "command": "/ABSOLUTE/PATH/TO/kmem-mcp",
      "args": []
    }
  }
}
```
* **CLI vs MCP Boundary:** MCP exposes only the **10 core runtime/diagnostic tools** to keep agent context lean and prevent untrusted prompt-injection access to bulk exports, model downloads, or config edits. Admin operations (`kmem export`/`import`, `kmem model pull/test/add-http/detect`, `kmem config set`, `kmem mcp-config`) stay strictly CLI-only.
* **Single Source of Truth (`instructions` & Skill):** `kmem-mcp` serves the exact body of [`skills/kmem/SKILL.md`](skills/kmem/SKILL.md) in the MCP `initialize` handshake (and exposes prompt `kmem_guide`) for eager MCP clients, while lazy/deferred MCP clients discover it automatically via the installed `kmem` skill and pointer block.
* **Exposed MCP Tools (10 tools):**
  * `kmem_ls(prefix="", depth=1)` — Browse one or more hierarchy layers (auto-collapses single-branch chains)
  * `kmem_get(path)` — Read full content or `file_path` for one path or a list of paths in 1 call
  * `kmem_put(path, summary, kind="inline", content=None, file_path=None, tags=None)` — Store `inline`, `file_ref`, or `image_ref`
  * `kmem_edit(path, summary=None, content=None, append=None, old_text=None, new_text=None, ...)` — Partially update, append, or patch an existing node
  * `kmem_search(query, scope=None, mode="auto", k=5)` — Search via FTS5 or Hybrid RRF (supports multi-query lists and auto-fallback)
  * `kmem_rm(path)` — Delete a node by path
  * `kmem_status()` — Check mode, active model, and pending/stale counts
  * `kmem_embed(scope=None, limit=50)` — Vectorize pending/stale nodes locally (chunked for long notes)
  * `kmem_model_list()` — List configured local ONNX models and installation status
  * `kmem_doctor(check_model=False)` — Run read-only environment, FTS5, ONNX runtime, and schema diagnostics

---

## Docker & Container Usage (CLI + MCP)

`kmem` provides a multi-stage `Dockerfile` (Debian `python:3.12-slim`, non-root UID `10001`, `/data` volume, arbitrary `--user` UID safe without `HOME`):
* **`core` target:** CLI + MCP + SQLite FTS5 (no ONNX runtime bloat)
* **`full` target:** CLI + MCP + ONNX Runtime (`[vector]`)

Model weights are **not** baked into the image—store them in a persistent named volume:
```bash
# Build locally (or pull from ghcr.io/<owner>/kmem:full)
docker build --target full -t kmem:full .

docker volume create kmem-data
docker run --rm -v kmem-data:/data kmem:full kmem init
docker run --rm -v kmem-data:/data kmem:full kmem model pull embeddinggemma-300m-q4 --activate
docker run --rm -v kmem-data:/data kmem:full kmem doctor --check-model
```

### Connecting MCP to the Container (`stdio`)
Use `docker run -i --rm` (**must pass `-i`, never pass `-t`**, because TTY corrupts JSON-RPC):
```json
{
  "mcpServers": {
    "kmem": {
      "command": "docker",
      "args": ["run", "-i", "--rm", "-v", "kmem-data:/data", "kmem:full", "kmem-mcp"]
    }
  }
}
```

> **Container Database Rules:**
> 1. **Never share a SQLite DB concurrently between host and container** via a bind mount on Docker Desktop (macOS/Windows)—WAL shared memory cannot cross VM boundaries safely. Keep the DB strictly in a named volume (`kmem-data:/data`) or on one side only.
> 2. If you must use a host bind mount or NFS volume, set `-e KMEM_SQLITE_JOURNAL_MODE=DELETE`.
> 3. **Consistent UID:** Because `config.toml` and `knowledge.db` are created with owner-only `0600` permissions, if you pass `--user UID:GID`, use the same `--user` across both CLI and `kmem-mcp` containers.
> 4. `file_ref` / `image_ref` paths stored inside the container refer to container paths (e.g. `/data/...`).

---

## Project Layout

```text
src/kmem/
├── models.py          # Data structures (KnowledgeNode, SearchHit, ModelSpec)
├── config.py          # OS-standard paths, TOML loader/writer, safe permissions
├── security.py        # Virtual path validator, file & secret guards, FTS sanitizer
├── storage.py         # SQLite WAL/DELETE, FTS5 index, per-model vector queue
├── embedder.py        # Pluggable Embedder protocol + lazy ONNX runtime adapter
├── model_manager.py   # Hugging Face ONNX model downloader & status checker
├── doctor.py          # Cross-platform environment & ONNX verifier (`kmem doctor`)
├── search.py          # Progressive retrieval, FTS5/Hybrid RRF, batch embedder
├── vector_index.py    # Pluggable NumpyVectorIndex + optional sqlite-vec ANN backend
├── mcp_config.py      # Absolute-path MCP client config generator (`kmem mcp-config`)
├── formatter.py       # Compact pipe-delimited output
├── instructions.py    # Skill/pointer loader & client installer helpers
├── cli.py             # Standalone CLI entrypoint (`kmem`)
├── mcp_server.py      # Optional stdio MCP wrapper (`kmem-mcp`)
└── transfer.py        # Portable JSONL / .tar.gz bundle export & conflict-aware import
skills/
└── kmem/
    └── SKILL.md       # Canonical skill & MCP instructions source of truth
scripts/
├── bench_vectors.py   # Vector scaling benchmark (NumPy vs sqlite-vec)
└── verify_windows.ps1 # Windows verification script (UTF-8, doctor, MCP)
Dockerfile             # Multi-stage non-root container (`core` and `full`)
```

## License

MIT
