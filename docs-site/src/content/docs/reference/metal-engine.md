---
title: Setup & Metal Engine Guide
description: Step-by-step instructions for running DiffusionGemma locally on Apple Silicon Metal.
---

This guide covers setting up, running, and querying **[DiffusionGemma](https://gemma.ai/models/diffusiongemma/) 26B-A4B** locally on Apple Silicon (measured on an **Apple M5 with 32 GB unified memory, macOS 26.7.3**; 8 GB / 16 GB figures are projected from the 32 GB M5 `slots=16` footprint) using **`diffgemma`** (default Rust + Metal engine for 32 GB+ Macs), **`turbo-fieldfare`** (experimental Swift + Metal 4 SSD-streaming engine built on [`drumih/turbo-fieldfare`](https://github.com/drumih/turbo-fieldfare), Apache-2.0, via [`ghchinoy/turbo-fieldfare`](https://github.com/ghchinoy/turbo-fieldfare)), and **`dgem`** (the Go CLI, gateway, and MCP server).

---

## 1. Overview & Architectural Concepts

**[DiffusionGemma](https://gemma.ai/models/diffusiongemma/)** (developed by Google DeepMind) is a 26B-parameter Mixture-of-Experts (MoE) foundation model with 3.8B active parameters (8 active experts out of 128 total + 1 shared expert).

Unlike traditional autoregressive language models that generate text token-by-token from left to right, [DiffusionGemma](https://gemma.ai/models/diffusiongemma/) utilizes **discrete block diffusion**:
* **Canvas-based generation**: It operates on a 256-token canvas with bidirectional cross-attention.
* **Parallel denoising**: It iteratively denoises blocks of tokens in parallel, generating 15–20 tokens per forward pass.
* **Fast structured decisions ("System-1" Judgment)**: By seeding a canvas with a predefined JSON template and leaving answer slots as noise, the model evaluates classification, categorization, and scale choices in **a single forward pass** (~0.98–1.62 s with shared-prefix KV reuse on `turbo-fieldfare` `slots=128`, ~880 ms on a warm prefix-cached short prompt in `diffgemma`, or ~2.2–3.1 s on a warm unshared ~265-token prompt on Apple M5) without generating conversational filler.

### Moving Beyond "Noul": The Boolean Decision

In early structured-decision schemas, binary decisions were labeled with the neologism `"noul"`. In practical computing and schema design, this is simply a **boolean** (or binary predicate decision):
* You provide a question or proposition (e.g. *"Does this ticket require immediate escalation?"*).
* The model evaluates whether the proposition holds (`yes` vs. `no`, `true` vs. `false`), providing calibrated confidence, entropy, and error bars.
* The engine natively accepts `"boolean"` and `"bool"` interchangeably with `"noul"`.

---

## 2. Hardware & Memory Tiers (8 GB, 16 GB, and 32 GB Macs)

[DiffusionGemma](https://gemma.ai/models/diffusiongemma/)'s full-precision BF16 checkpoint is ~50 GB. On Apple Silicon, `Makefile` defaults to `LOCAL_ENGINE=auto` (`scripts/detect_local_engine.sh`), which selects **`turbo-fieldfare`** on macOS 26+ Apple Silicon once `TurboFieldfareDiffusionProbe` and a `.gturbo` pack are installed, and falls back to **`diffgemma`** on macOS 15 or fresh installs (override anytime with `LOCAL_ENGINE=diffgemma|turbo-fieldfare`). Measurements below were taken on **Apple M5, 32 GB unified memory, macOS 26.7.3**, single-sample `samples=1` structured reads; the 8 GB / 16 GB row is **projected** from the 32 GB M5 `slots=16` footprint, where the OS page cache can hold the `13.31 GiB` pack:

| Local Engine (`LOCAL_ENGINE`) | Weight Pack (On Disk) | Combined `phys_footprint` (`footprint -p`) | Unshared ~265-tok / Shared-Prefix p50 (M5 32 GB) | Minimum Mac RAM | Best Fit |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`turbo-fieldfare` — Tier A (`slots=16`)** | `.gturbo` (`13.31 GiB`) | **`~2.46 GiB`** (`1.96` probe + `0.50` adapter; `+0.00 GiB` with KV reuse) | `~3.07 s` unshared / **`~1.16–1.18 s`** warm burst (`schema_first`) | **8 GB** *(projected)* | **8 GB & 16 GB MacBooks** (impossible with resident 26B packs; structured text decisions only) |
| **`turbo-fieldfare` — Tier B (`slots=128`)** | `.gturbo` (`13.31 GiB`) | **`~11.46 GiB`** (`11.00` probe + `0.46` adapter) | **`~2.20 s`** unshared / **`~0.98–1.62 s`** shared-prefix (`schema_first`, `93%` reused) | **24 GB** (`>= 22 GiB` auto-select) | **24–32 GB Macs** (`~8–10 GiB` less RAM than `diffgemma`, 24–54% faster on shared-prefix calls) |
| **`diffgemma` (macOS 15 / fresh-install fallback)** | `.dgq` (`18.84 GiB`) | `~20.0–21.3 GiB` (at `--ctx 16384`–`32768`) | `~2.27 s` unshared / `~2.12 s` shared-prefix | **32 GB** | **32 GB+ Macs** on macOS 15, plain `dgem ask` chat, `:think`, or `32k` context |

### Unified Memory Budgeting (`diffgemma`, 32 GB+ Macs)

The canonical 4-bit `.dgq` pack (`mmastrac/diffgemma-26b-a4b-it-q4`) keeps precision-sensitive attention, norms, and embeddings in 16-bit while compressing MoE experts to 4-bit affine blocks (**18.84 GiB** resident). To prevent macOS swap thrashing on 32 GB Macs:

| Configuration | Model Weights | KV Cache (Working Set) | Total Memory | Safe for 32 GB Mac? |
| :--- | :--- | :--- | :--- | :--- |
| `--ctx 131072` (default 128k) | 18.84 GiB | ~12–14 GiB | ~31–33 GiB | ⚠️ Near boundary, may swap |
| **`--ctx 32768` (Recommended)** | **18.84 GiB** | **~2.5 GiB** | **~21.3 GiB** | **✅ Optimal (leaves ~10 GB for OS)** |
| `--ctx 16384` (Lightweight) | 18.84 GiB | ~1.2 GiB | ~20.0 GiB | **✅ Very safe** |

---

## 2a. SSD-Streaming Metal 4 Engine (`LOCAL_ENGINE=turbo-fieldfare`, Experimental)

`LOCAL_ENGINE=turbo-fieldfare` pairs `dgem`'s structured-readout HTTP adapter (`scripts/turbo_fieldfare_server.py`) with `TurboFieldfareDiffusionProbe` from [`ghchinoy/turbo-fieldfare`](https://github.com/ghchinoy/turbo-fieldfare) (branch `feat/diffusiongemma-probe`, built on [`drumih/turbo-fieldfare`](https://github.com/drumih/turbo-fieldfare), Apache-2.0; see [`NOTICE`](https://github.com/GoogleCloudPlatform/dgem/blob/main/NOTICE)). Instead of keeping all 128 MoE experts resident in unified memory, it streams inactive experts directly from Apple Silicon NVMe SSD while keeping active slots cached in Metal 4 memory.

### Capability Differences & Prefix KV Caching vs. `diffgemma`
* **Structured text decisions only:** `turbo-fieldfare` handles `dgem decide`, `POST /v1/chat/completions` (two-message structured schema + text state), and `POST /v1/systemone` (canonical `{"state", "questions"}`), and returns HTTP `4xx` on `dgem ask` plain chat, `think > 0`, `steps > 1`, or multimodal image/audio/video inputs.
* **Context & defaults:** Defaults to `4,096` max context tokens (configurable via `TURBO_FIELDFARE_MAX_CONTEXT`, vs. `32,768` in `diffgemma`), enforces DiffusionGemma's native 64-token diffusion block (`CANVAS_STEP=64`), and defaults omitted `seed_token` to `"fixed"` (overridable via `DEFAULT_SEED_TOKEN`).
* **Single-prefix KV caching (`reused_tokens`, zero extra KV RAM):** `TurboFieldfareDiffusionProbe` reuses the longest matching causal prompt prefix across consecutive requests via safe KV rewind (`0/40` fixed-seed flips, `+0.00 GiB` RAM, safe SWA ring-wrap fallback past `1,280` tokens).
  * Under **`layout="schema_first"`** (system/schema prompt before user state), repeated calls over the same policy reuse **`~93%`** of prompt tokens (`~1.62 s` steady p50 and **`~0.98 s`** warm burst at `slots=128`; **`~1.16–1.18 s`** warm burst at `slots=16`).
  * Under default **`layout="document_first"`** (user state before schema), consecutive calls with different inputs diverge near token 34, while multi-read requests (`isolate: "all"` / `samples > 1`) reuse the `[preamble + user_state]` prefix across passes within the same call. Use `--layout schema_first` (or `DEFAULT_LAYOUT=schema_first` on local loopback) when calling one policy repeatedly for lowest latency.

### Prerequisites (`turbo-fieldfare`)
* **macOS 26+** on Apple Silicon (Metal 4 support required).
* **Xcode / Swift 6.2+** (`swift --version`).
* **Python 3.10+** with the lightweight `tokenizers` wheel installed in an isolated virtual environment (`python3 -m venv .venv-tf && .venv-tf/bin/pip install tokenizers`, then set `TURBO_FIELDFARE_PYTHON=/path/to/.venv-tf/bin/python`). `scripts/turbo_fieldfare_server.py` automatically prefers `tokenizers` for local `.gturbo/tokenizer/tokenizer.json` packs (cutting adapter peak RSS by ~450 MiB vs. `transformers` and needing no `torch` or `transformers` at runtime), while still falling back to `transformers` if installed or when loading a remote Hugging Face repo ID (override with `TURBO_FIELDFARE_TOKENIZER_BACKEND=auto|tokenizers|transformers`). Only one-time local BF16-to-`.gturbo` repacking additionally needs `mlx`, `numpy`, `torch`, and `safetensors`.
* **Disk space:** `~13.3 GiB` for the `.gturbo` pack, plus **`~50 GB` temporary disk space** if downloading the official BF16 checkpoint for local shard-by-shard conversion.

### Model Download, Shard-by-Shard Repack & Operational Lessons
1. **Disable Xet for >5 GB Hugging Face downloads on macOS:** Set `HF_HUB_DISABLE_XET=1` when downloading large checkpoints on macOS to prevent signed `hf-xet` xorb URLs from expiring mid-transfer:
   ```bash
   HF_HUB_DISABLE_XET=1 hf download google/diffusiongemma-26B-A4B-it \
     --local-dir model/diffusiongemma-bf16
   ```
2. **Prefer official BF16 shard-by-shard repack over `.dgq` re-quantization:** Convert the official `google/diffusiongemma-26B-A4B-it` BF16 shards shard-by-shard into MLX 4-bit/8-bit `g64` weights and repack into `.gturbo` (`~5 GB` peak RAM, `~75 s`, zero double-quantization error) rather than re-quantizing an already 4-bit `.dgq` `q4_block` pack.
3. **Verify every `.gturbo` pack before serving:** Always build `TurboFieldfareRepack` and run its 37-file SHA-256 verifier (note `--verify-install --input-gturbo <path>`):
   ```bash
   swift build --package-path "$TURBO_FIELDFARE_SRC" -c release --product TurboFieldfareRepack
   "$TURBO_FIELDFARE_SRC/.build/release/TurboFieldfareRepack" \
     --verify-install --input-gturbo model/diffgemma.gturbo
   # Or via Makefile (warns NOT VERIFIED if TurboFieldfareRepack is not built):
   LOCAL_ENGINE=turbo-fieldfare TURBO_FIELDFARE_MODEL_DIR=model/diffgemma.gturbo make download
   ```
4. **Use bimodal cache slots (`16` or `128`) — avoid `32` and `64`:**
   * **`--expert-cache-slots 16`** (`~2.46 GiB` combined / `~1.96 GiB` probe): recommended for **8 GB and 16 GB Macs**.
   * **`--expert-cache-slots 128`** (`~11.46 GiB` combined / `~11.00 GiB` probe): recommended for **24 GB and 32 GB Macs**.
   * **Avoid `32` and `64`:** intermediate slot counts thrash on 256-token prefills without saving SSD reads. When `TURBO_FIELDFARE_SLOTS` is unset (`0`), `scripts/turbo_fieldfare_server.py` auto-selects `16` (`< 22 GiB` host RAM) or `128` (`>= 22 GiB` host RAM) and warns if `32` or `64` is passed.
5. **Keep `--prefill-chunk-tokens 256`:** Chunking prefill at 256 tokens (the script default) halves SSD expert reads per prompt compared to smaller chunks.
6. **Tokenizer & port-8080 checks:** `scripts/serve_turbo_fieldfare.sh` automatically resolves the `.gturbo` pack's bundled `<model>/tokenizer/` directory (including `chat_template.jinja`) and checks for existing listeners on `:8080` before launching. If `:8080` is occupied by another local service, override with `TURBO_FIELDFARE_ADDR=127.0.0.1:8081`, then pass `-u http://127.0.0.1:8081/v1` to `dgem decide` or set `DGEM_LOCAL_URL=http://127.0.0.1:8081/v1` for `dgem serve`.

### Launching with `LOCAL_ENGINE=turbo-fieldfare`

```bash
# 1. Clone the DiffusionGemma probe fork and build both probe + pack verifier
git clone -b feat/diffusiongemma-probe https://github.com/ghchinoy/turbo-fieldfare.git ../turbo-fieldfare-dgem
export TURBO_FIELDFARE_SRC="$(cd ../turbo-fieldfare-dgem && pwd)"
export TURBO_FIELDFARE_PYTHON=/path/to/venv/bin/python
LOCAL_ENGINE=turbo-fieldfare make setup
swift build --package-path "$TURBO_FIELDFARE_SRC" -c release --product TurboFieldfareRepack

# 2. Verify the .gturbo pack (37-file SHA-256)
export TURBO_FIELDFARE_MODEL_DIR=/path/to/diffgemma.gturbo
LOCAL_ENGINE=turbo-fieldfare make download

# 3. Start local engine (:8080) + dgem gateway & Studio (:8090)
LOCAL_ENGINE=turbo-fieldfare make local-up
LOCAL_ENGINE=turbo-fieldfare make local-status

# 4. Stop both services cleanly
LOCAL_ENGINE=turbo-fieldfare make local-down
```

---

## 3. Prerequisites (`diffgemma`)

Ensure you have the following installed on your Mac:
* **macOS 15+** with Apple Silicon (M1/M2/M3/M4/M5).
* **Xcode Command Line Tools**: `xcode-select --install`
* **Rust toolchain (1.85+)**: `curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh`
* **Go (1.22+)**: `brew install go`
* **cURL** and **jq**: standard on macOS.

---

## 4. Installation & Model Download

### Step 1: Install `diffgemma`
Compile and install the Metal-accelerated inference binary directly from upstream (or run `make setup`):

```bash
cargo install --git https://github.com/mmastrac/diffgemma diffgemma
```

Verify the binary is in your `$PATH`:
```bash
diffgemma
```

### Step 2: Download Model Weights
Run the built-in downloader to fetch the canonical 4-bit quantization pack from Hugging Face (`mmastrac/diffgemma-26b-a4b-it-q4`). Use `--jobs 8` to enable parallel chunk downloads (or run `make download`):

```bash
# In your project directory (or 'make download'):
diffgemma download --jobs 8
```

This downloads 76 chunks totaling **18.84 GiB** into `model/diffgemma-26b-a4b-it-q4/` and verifies the blob against internal SHA256 checksums.

### Step 3: Run a Sanity Check
Test generation directly from the command line:

```bash
diffgemma ask -m model/diffgemma-26b-a4b-it-q4 --ctx 16384 --max-new-tokens 128 \
  -p "Explain discrete text diffusion in two sentences."
```

*Note: On the first run, `diffgemma` compiles the Metal shaders for your specific GPU core configuration and saves the binary archive to `~/.cache/diffgemma/metal-pipelines/`. Subsequent runs load immediately in fractions of a second.*

---

## 5. Running the Local OpenAI-Compatible Server

`diffgemma serve` exposes an OpenAI-compatible HTTP server (`POST /v1/chat/completions`) capable of handling both standard conversational chat and structured decisions.

### Starting and Stopping Local Services

You can manage the standalone `diffgemma` engine or the full local stack (engine + Decision Studio Gateway) using `Makefile` targets:

```bash
# Full local stack: diffgemma engine (:8080) + dgem gateway & Web Studio (:8090)
make local-up      # Starts both services in background
make local-status  # Displays health and PID status of both services
make local-down    # Cleanly stops both services

# Standalone diffgemma engine (:8080 only)
make serve         # Starts diffgemma serve in background (writes diffgemma.pid and server.log)
make stop          # Stops the background diffgemma engine process

# Standalone dgem gateway (:8090 only, targets existing diffgemma)
make gateway-up    # Starts dgem serve gateway (:8090)
make gateway-down  # Stops the dgem gateway process
```

Or run directly:
```bash
diffgemma serve \
  -m model/diffgemma-26b-a4b-it-q4 \
  --ctx 32768 \
  --addr 127.0.0.1:8080 > server.log 2>&1 &
```

### Verifying Server Health
```bash
curl -s http://127.0.0.1:8080/v1/models | jq .
```
Expected response:
```json
{
  "data": [
    {"id": "diffgemma-26b-a4b-it-q4", "object": "model", "owned_by": "local"},
    {"id": "diffgemma-26b-a4b-it-q4:think", "object": "model", "owned_by": "local"},
    {"id": "diffgemma-26b-a4b-it-q4:think=false", "object": "model", "owned_by": "local"}
  ],
  "object": "list"
}
```

> **Cloud Deployment**: If you want to host [DiffusionGemma](https://gemma.ai/models/diffusiongemma/) on Google Cloud Run with an NVIDIA RTX Pro 6000 or L4 GPU instead of running locally, see the [Remote Endpoints & Cloud Deployment Guide](/dgem/deploy/remote-gpu/) or run `make cloudrun-deploy`.

---

## 6. Discrete Diffusion Slot Readout (Single-Pass Decisions)

A request containing a JSON question schema in the `system` role automatically triggers the discrete diffusion slot-readout pathway. The user message provides the target state or text.

### Supported Question Types

1. **`boolean` (or `bool` / `noul`)**:
   Binary proposition (`yes` / `no`). Returns `probabilities.yes`, `probabilities.no`, and confidence.
2. **`choice`**:
   Categorical selection from a list of named options (up to 26 single-token labels `A`, `B`, `C`...).
3. **`score`**:
   Ordered scalar evaluation (e.g. `["calm", "frustrated", "furious"]`). Returns the expected numerical level and the top level.

### Example cURL Request

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {
        "role": "system",
        "content": "{\"instructions\": \"Triage customer tickets\", \"questions\": [{\"id\": \"urgent\", \"type\": \"boolean\", \"instructions\": \"Immediate escalation required?\"}, {\"id\": \"team\", \"type\": \"choice\", \"instructions\": \"Owning team\", \"options\": [{\"name\": \"billing\"}, {\"name\": \"support\"}, {\"name\": \"engineering\"}]}, {\"id\": \"sentiment\", \"type\": \"score\", \"instructions\": \"Customer distress\", \"levels\": [\"calm\", \"frustrated\", \"furious\"]}]}"
      },
      {
        "role": "user",
        "content": "{\"ticket\": \"Our production database is returning 500 across all cluster nodes!\"}"
      }
    ]
  }' | jq .
```

### Understanding the Response Diagnostics
The response includes `answers` and a comprehensive `diagnostics` object:
* **`confidence`**: Mean probability of the winning choice.
* **`stderr`**: Standard error computed across noise draws.
* **`agreement`**: Proportion of noise draws that agreed on the winning label.
* **`timing.reused_tokens`**: Number of prompt tokens reused directly from the KV cache (zero-recomputation prefill). On multi-read requests (`isolate: "all"` or `samples > 1`), `scripts/turbo_fieldfare_server.py` reports the single-read `max` clamped to `[0, prompt_tokens]` so `reused_tokens / prompt_tokens` stays on the same single-read basis (`<= 100%`).
* **`samples.policy`**: When set to `"auto"`, the engine stops at 1 read if entropy is low (<0.10 nats), or automatically gathers up to 4 reads if ambiguity is detected.

---

## 7. Connecting to Opencode

To use your local `diffgemma` model directly within `opencode`:

```bash
OPENCODE_CONFIG_CONTENT='{
  "provider": {
    "diffgemma": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "diffgemma (local)",
      "options": { "baseURL": "http://127.0.0.1:8080/v1", "apiKey": "unused" },
      "models": { "diffgemma-26b-a4b-it-q4": { "name": "DiffGemma 26B-A4B q4" } }
    }
  }
}' opencode -m diffgemma/diffgemma-26b-a4b-it-q4
```

---

## 8. The `dgem` CLI Tool

`dgem` is the dedicated Go CLI for managing templates, running structured reads, and inspecting execution telemetry.

### Build and Install
```bash
make build
```

### Basic Usage
```bash
# Run a structured decision with detailed stats
./bin/dgem decide -t templates/support_triage.json.tmpl -v ticket="System is completely down" --stats

# Run a generative prompt
./bin/dgem ask "Explain the difference between autoregression and diffusion." --stats

# Render a template without executing
./bin/dgem template render -t templates/code_review.json.tmpl -v diff="added auth middleware"

# Run the comparative benchmark
./bin/dgem bench
# Or: make bench

# Deploy to Google Cloud Run with GPU
make cloudrun-deploy
```
