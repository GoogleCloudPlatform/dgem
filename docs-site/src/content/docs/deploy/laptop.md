---
title: "Step 1: Run on Your Laptop"
description: "Run DiffusionGemma locally on Apple Silicon (Metal) or a local NVIDIA GPU with Docker, build the dgem CLI, make a first decision, and open Decision Studio."
---

Get a first structured decision running on your own machine. This is the **crawl** stage of
[From Laptop to Production](/dgem/deploy/): ideal for writing policies, trying templates on private data, and
working offline.

## 1. Start an engine

Pick the option that matches your hardware.

### Option A: Mac with Apple Silicon (Metal), no Docker or cloud

Pick the local engine that matches your Mac's unified memory:

- **32 GB+ Macs (default — `LOCAL_ENGINE=diffgemma`):** resident 4-bit `.dgq` pack (`~18.8 GiB` weights / `~20–21 GiB` working set).
- **8 GB, 16 GB, or 32 GB Macs (`LOCAL_ENGINE=turbo-fieldfare`):** SSD-streaming Metal 4 engine built on [`drumih/turbo-fieldfare`](https://github.com/drumih/turbo-fieldfare) (Apache-2.0). Uses **`~2.5 GiB` RAM** combined (`~2.0 GiB` Swift probe + `~0.5 GiB` HTTP adapter) at `slots=16` (unlocking 8 GB and 16 GB Macs) or **`~11.5 GiB` RAM** combined at `slots=128` on 24–32 GB Macs (`~8–10 GiB` less RAM than `diffgemma`).

```bash
# Default (32 GB+ Mac, diffgemma)
make setup       # check prerequisites and install diffgemma
make download    # 4-bit model pack, ~18.8 GiB
make local-up    # local engine on :8080 + dgem gateway and Decision Studio on :8090
make local-status

# Or 8 / 16 / 32 GB Mac (SSD-streaming Metal 4 via turbo-fieldfare; requires macOS 26+ / Swift 6.2+)
LOCAL_ENGINE=turbo-fieldfare make setup
LOCAL_ENGINE=turbo-fieldfare make download
LOCAL_ENGINE=turbo-fieldfare make local-up   # auto-selects slots=16 (<=16 GB) or 128 (>=24 GB)
LOCAL_ENGINE=turbo-fieldfare make local-status
```

Both engines expose the same `http://127.0.0.1:8080/v1` decision contract, so `dgem decide`, `dgem serve`,
Decision Studio, and `dgem mcp --local` work identically. Memory budgeting, `.gturbo` shard-by-shard repack steps,
and troubleshooting are in the [Apple Silicon engine reference](/dgem/reference/metal-engine/). Stop everything with
`make local-down` (or `LOCAL_ENGINE=turbo-fieldfare make local-down`).

### Option B: Linux or Windows workstation with an NVIDIA GPU (Docker)

The serving image needs a GPU that can run the NVFP4 checkpoint (Blackwell, e.g. RTX PRO 6000, is what we test;
an L4 works but is slower; see [GPU requirements](/dgem/deploy/evaluate/#0-hardware)). There are no prebuilt images yet:
first [build the serving image](/dgem/deploy/public-images/) into your own Artifact Registry
(`GCP_PROJECT=<PROJECT> make cloudrun-build`), then run it:

```bash
gcloud auth configure-docker us-central1-docker.pkg.dev

# Lean image: downloads the public weights from Hugging Face on first boot (needs internet)
docker run --gpus all -p 8080:8080 \
  us-central1-docker.pkg.dev/<PROJECT>/dgem/dgemma:<tag>

# Or mount a local copy of the weights instead of downloading them
docker run --gpus all -p 8080:8080 -v /data/dgemma:/weights -e MODEL=/weights \
  us-central1-docker.pkg.dev/<PROJECT>/dgem/dgemma:<tag>
```

Wait until
`curl -s localhost:8080/health` shows `"vllm_ready": true` (and `"warmed": true` a few seconds later).

## 2. Install or build the CLI

From a local clone of the repository:

```bash
make build        # -> ./bin/dgem
```

Or download a prebuilt static release archive (`dgem_<tag>_<os>_<arch>.tar.gz`, which bundles `dgem`, Decision Studio, and `templates/` alongside `SHA256SUMS`) from [GitHub Releases](https://github.com/GoogleCloudPlatform/dgem/releases) (from `v0.4.1` onward), or install with Go (`go install github.com/GoogleCloudPlatform/dgem@latest`).

## 3. Make your first decision

```bash
./bin/dgem decide \
  -t templates/support_triage.json.tmpl \
  -v 'ticket=Urgent: production database connection pool exhausted after deploy' \
  --stats
```

Example output (illustrative, not a recorded run):

```text
SLOT             | TYPE       | VALUE                | PROB       | ENTROPY     | MARGIN
-----------------------------------------------------------------------------------------
sentiment        | score      | frustrated           | 99.8%      | 0.002 nats  | 1.00
team             | choice     | engineering          | 100.0%     | 0.000 nats  | 1.00
urgent           | boolean    | yes                  | 99.9%      | 0.001 nats  | 1.00
```

All three questions are answered in **one forward pass**, each with its own probabilities. `support_triage`
opts in to 4 samples (one parallel batch) so it can report agreement; most templates use one. How to read
probabilities and hesitation: [Your first decision policy](/dgem/policies/first-policy/).

## 4. Open Decision Studio

`make local-up` already started it; otherwise run `./bin/dgem serve --port 8090` and open
<http://localhost:8090>. Browse the built-in policies, run one on your own text or image, and inspect the
per-question probabilities and the trace waterfall.

## 5. Connect an AI assistant (MCP)

```json
{
  "mcpServers": {
    "dgem": { "command": "/path/to/dgem/bin/dgem", "args": ["mcp", "--local"] }
  }
}
```

`--local` targets the engine on your machine only (no cloud credentials or fallback), so start the engine first.
opencode setup, other MCP clients, and troubleshooting:
[Studio, MCP and HTTP API](/dgem/reference/studio-mcp-api/#3-model-context-protocol-mcp-server-dgem-mcp--post-mcp).

## Next

- Write your own policy: [Your first decision policy](/dgem/policies/first-policy/).
- Need more speed or a shared endpoint? [Use a remote GPU](/dgem/deploy/remote-gpu/) or
  [deploy your own on Cloud Run](/dgem/deploy/cloud-run/).
