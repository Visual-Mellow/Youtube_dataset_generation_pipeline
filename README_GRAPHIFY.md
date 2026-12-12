# Graphify setup — code graphs for any folder

Pass this file to Cursor (or follow it yourself) to install [Graphify](https://graphify.com) and add the same shell aliases: `codegraph`, `codegraph-update`, and `codegraph-label`.

---

## Cursor agent instructions

Copy everything below the line into a Cursor chat, or attach this file and say: **“Follow README_GRAPHIFY.md and set up Graphify + aliases on my machine.”**

---

### Agent task (do this exactly)

1. **Prerequisites**
   - Ensure `uv` is installed (`curl -LsSf https://astral.sh/uv/install.sh | sh` or `brew install uv`).
   - Ensure `~/.local/bin` is on `PATH` in the user’s shell config.
   - Optional (for local labeling): [Ollama](https://ollama.com) installed and at least one model pulled.

2. **Install Graphify CLI** (PyPI package name is intentionally `graphifyy`; the command is `graphify`):

   ```bash
   uv tool install "graphifyy[ollama]"
   ```

   Confirm: `which graphify` → should resolve under `~/.local/bin/graphify`.

3. **Append the alias block below** to the user’s shell rc (`~/.zshrc` on macOS/zsh, or `~/.bashrc` for bash). Skip if `codegraph()` is already defined.

4. **Reload**: tell the user to run `source ~/.zshrc` (or open a new terminal).

5. **Smoke test** (optional, if this repo is present):

   ```bash
   codegraph ./dataset_generating_pipepline
   ```

   Output must land at `../graphify-out/` relative to that folder (i.e. repo root `graphify-out/`), including `graph.html`.

6. Do **not** commit secrets. Optionally add `graphify-out/` to `.gitignore` if the user wants graphs local-only.

---

## What is Graphify?

**Graphify** turns a folder of source code into a **knowledge graph**:

| Concept | Meaning |
|---|---|
| **Nodes** | Files, classes, functions, symbols |
| **Edges** | Imports, calls, references (tagged EXTRACTED vs INFERRED) |
| **Communities** | Clusters of related code (Leiden / Louvain) |
| **HTML view** | Interactive `graph.html` — click, search, filter |

Code parsing uses **tree-sitter** on your machine. **No API key** is required for code-only graphs.

Optional **LLM labeling** (via Ollama locally, or cloud providers) renames `Community 0` → human names like “Pipeline config”, and refreshes the HTML/report.

Official docs: https://docs.graphify.com/open-source/overview  
Install package: `graphifyy` on PyPI · CLI command: `graphify`

### Output layout

Aliases always write here:

```text
<parent-of-your-folder>/graphify-out/
├── graph.html        ← open in a browser
├── graph.json        ← full graph (queryable)
├── GRAPH_REPORT.md   ← hubs, communities, suggested questions
├── manifest.json     ← file hashes for incremental updates
└── cache/            ← AST cache
```

Example for this repo:

```bash
codegraph ./dataset_generating_pipepline
# → Youtube_dataset_generation_pipeline/graphify-out/
```

---

## Commands (aliases)

| Alias | What it does |
|---|---|
| `codegraph <folder>` | Full extract + cluster; writes `graphify-out/` in the **parent** of `<folder>`; opens `graph.html` |
| `codegraph-update <folder>` | Re-extract after code changes; refreshes the same parent `graphify-out/` |
| `codegraph-label <folder> [model]` | Name communities with a **local Ollama** model; updates report + HTML |

### Examples

```bash
# Build graph for this pipeline (output in repo root graphify-out/)
codegraph ./dataset_generating_pipepline

# After editing code
codegraph-update ./dataset_generating_pipepline

# Label communities (default model: qwen3.5:9b, or $CODEGRAPH_LABEL_MODEL)
codegraph-label ./dataset_generating_pipepline
codegraph-label ./dataset_generating_pipepline qwen3.5:27b
codegraph-label ./dataset_generating_pipepline deepseek-coder:latest

# Any other project on your machine
codegraph ~/Projects/my-app/src
codegraph-update ~/Projects/my-app/src
codegraph-label ~/Projects/my-app/src llama3.1:8b
```

### Env vars

| Variable | Effect |
|---|---|
| `CODEGRAPH_LABEL_MODEL` | Default Ollama model for `codegraph-label` (fallback: `qwen3.5:9b`) |

---

## Alias block (paste into `~/.zshrc` or `~/.bashrc`)

```bash
# --- Graphify code graphs ---
# codegraph <path>         Build a code graph; graphify-out goes in the parent of <path>
# codegraph-update <path>  Refresh that graph after code changes
# codegraph-label <path> [model]  Name communities with local Ollama
# Opens graph.html when done (macOS `open`).

codegraph() {
  local src="${1:-.}"
  if [[ ! -d "$src" ]]; then
    echo "Usage: codegraph <folder>" >&2
    return 1
  fi
  src="$(cd "$src" && pwd)"
  local dest
  dest="$(dirname "$src")"
  echo "Graphify: $src"
  echo "Output:   $dest/graphify-out/"
  graphify extract "$src" --code-only --out "$dest" || return $?
  graphify cluster-only "$dest" --no-label --graph "$dest/graphify-out/graph.json" || return $?
  local html="$dest/graphify-out/graph.html"
  if [[ -f "$html" ]]; then
    echo "HTML: $html"
    command -v open >/dev/null && open "$html"
  else
    echo "Warning: graph.html not found; trying export..." >&2
    (cd "$dest" && graphify export html --graph graphify-out/graph.json)
    [[ -f "$html" ]] && command -v open >/dev/null && open "$html"
  fi
}

codegraph-update() {
  local src="${1:-.}"
  if [[ ! -d "$src" ]]; then
    echo "Usage: codegraph-update <folder>" >&2
    return 1
  fi
  src="$(cd "$src" && pwd)"
  local dest
  dest="$(dirname "$src")"
  local gout="$dest/graphify-out"
  if [[ ! -d "$gout" ]]; then
    echo "No graphify-out at $gout — running full codegraph first..." >&2
    codegraph "$src"
    return $?
  fi
  echo "Updating graph for: $src"
  echo "Output:             $gout/"
  graphify extract "$src" --code-only --out "$dest" || return $?
  graphify cluster-only "$dest" --no-label --graph "$gout/graph.json" || return $?
  local html="$gout/graph.html"
  echo "HTML: $html"
  [[ -f "$html" ]] && command -v open >/dev/null && open "$html"
}

# Default model: $CODEGRAPH_LABEL_MODEL or qwen3.5:9b
codegraph-label() {
  local src="${1:-.}"
  local model="${2:-${CODEGRAPH_LABEL_MODEL:-qwen3.5:9b}}"
  if [[ ! -d "$src" ]]; then
    echo "Usage: codegraph-label <folder> [ollama-model]" >&2
    echo "  Example: codegraph-label ./dataset_generating_pipepline qwen3.5:9b" >&2
    return 1
  fi
  if ! command -v ollama >/dev/null 2>&1; then
    echo "ollama not found — install from https://ollama.com" >&2
    return 1
  fi
  src="$(cd "$src" && pwd)"
  local dest
  dest="$(dirname "$src")"
  local gout="$dest/graphify-out"
  if [[ ! -f "$gout/graph.json" ]]; then
    echo "No graph at $gout/graph.json — run: codegraph $src" >&2
    return 1
  fi
  echo "Labeling: $gout"
  echo "Model:    ollama / $model"
  ollama list >/dev/null 2>&1 || { echo "Start Ollama first (open the app or: ollama serve)" >&2; return 1; }
  graphify label "$dest" --backend ollama --model "$model" --batch-size 40 || return $?
  local html="$gout/graph.html"
  echo "HTML: $html"
  [[ -f "$html" ]] && command -v open >/dev/null && open "$html"
}
```

Also ensure PATH includes uv tools (if missing):

```bash
export PATH="$HOME/.local/bin:$PATH"
```

---

## One-time install checklist

```bash
# 1. uv (if needed)
brew install uv   # or: curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Graphify (+ Ollama client extras for labeling)
uv tool install "graphifyy[ollama]"

# 3. Ollama (optional, for codegraph-label)
#    Install from https://ollama.com then:
ollama pull qwen3.5:9b

# 4. Paste the alias block into ~/.zshrc, then:
source ~/.zshrc

# 5. Build this repo’s graph
cd /path/to/Youtube_dataset_generation_pipeline
codegraph ./dataset_generating_pipepline

# 6. Optional: name communities locally
codegraph-label ./dataset_generating_pipepline qwen3.5:9b
```

---

## Useful raw `graphify` commands

```bash
graphify query "orchestrator" --graph graphify-out/graph.json
graphify path "load_pipeline_config()" "process_clip()" --graph graphify-out/graph.json
graphify explain "PipelineConfig" --graph graphify-out/graph.json
graphify god-nodes --graph graphify-out/graph.json
```

---

## Notes

- **Cursor Composer cannot be used as the Graphify labeling API.** Use Ollama (local) or a cloud key (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, etc.) with `graphify label . --backend …`.
- `codegraph` / `codegraph-update` are **code-only** (no docs/PDF semantic pass, no API key).
- Linux: `open` may be missing — aliases still print the HTML path; open it manually, or install `xdg-open` and swap `open` → `xdg-open` in the functions.
- Package name: **`graphifyy`** · Command: **`graphify`**.
