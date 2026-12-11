---
title: "Build the Serving Image"
description: "How to build the dgem DiffusionGemma serving image (lean or with baked weights) into your own Artifact Registry with Cloud Build, run it on a GPU host, and configure it."
---

`dgem` does not publish prebuilt container images yet; prebuilt images may be published later. Until then you build
the serving image from this repository into an Artifact Registry repository in your own Google Cloud project. The
build runs on Cloud Build, so you don't need Docker or a GPU on your workstation.

There are two images, both defined in `deploy/cloudrun/`:

| Image | Dockerfile | Weights | Use it for |
| :--- | :--- | :--- | :--- |
| **Lean** (`dgemma`) | `deploy/cloudrun/Dockerfile` | Not in the image. At boot the container uses weights mounted at `MODEL`, stages them from a `gs://` URI (`DGEM_WEIGHTS_URI`, or `AIP_STORAGE_URI` on Vertex AI), or downloads the public NVFP4 checkpoint from Hugging Face (`MODEL_HF`) | Cloud Run GPU (recommended), Vertex AI, GCE VMs, local Docker |
| **Baked weights** | `deploy/cloudrun/Dockerfile.weights` | Parameterized `NVFP4`, `FP8`, or `BF16` weights baked into `/opt/dgemma/weights` at build time with `HF_HUB_OFFLINE=1` and `DGEM_AIRGAP=1` | Air-gapped / zero-egress Kubernetes and hosts without access to Cloud Storage or Hugging Face at boot. Larger image pulls |

The lean image is built on the official `vllm/vllm-openai` nightly image, pinned by commit and digest, and adds
`structured_server.py`, `entrypoint.sh` and a static `dgem` binary. A running container reports its build in
`/health` (`version`, `revision`, `vllm_commit`).

---

## 1. Prerequisites

* A Google Cloud project with billing, and the Cloud Build and Artifact Registry APIs enabled.
* `gcloud` authenticated against that project, and Go (the build script compiles a static Linux `dgem` binary
  into the build context first).
* Run the commands from the repository root.

## 2. Build the lean image

```bash
GCP_PROJECT=<PROJECT> make cloudrun-build
```

`make cloudrun-build` runs `scripts/build_cloudrun_image.sh`, which:

1. creates the Artifact Registry Docker repository if it does not exist;
2. builds a static `dgem` binary into `deploy/cloudrun/dgem` (removed again on exit);
3. submits `deploy/cloudrun/` to Cloud Build with `deploy/cloudrun/cloudbuild.yaml`, which bakes the version
   (`git describe`) and revision into the image labels and environment;
4. prints the image URI and the matching `make cloudrun-deploy` command.

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `GCP_PROJECT` | `gcloud config get-value project` | Project that hosts the build and the registry. |
| `GCP_REGION` | `us-central1` | Artifact Registry location. |
| `AR_REPOSITORY` | `dgem` | Artifact Registry repository name. |
| `IMAGE_NAME` | `dgemma` | Image name. |
| `IMAGE_TAG` | `git rev-parse --short HEAD` | Image tag. |

The result is `<REGION>-docker.pkg.dev/<PROJECT>/dgem/dgemma:<commit>`. The deploy scripts default to the `:latest`
tag of that image (`us-central1-docker.pkg.dev/<PROJECT>/dgem/dgemma:latest`), so either build with
`IMAGE_TAG=latest` or, better, pass the commit tag explicitly when you deploy (`CLOUDRUN_IMAGE=...` for Cloud Run,
`IMAGE_URI=...` for Vertex AI). Pin a tag or digest in production.

You can also submit the Cloud Build config directly (build the static binary into `deploy/cloudrun/dgem` first,
as the script does):

```bash
CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -o deploy/cloudrun/dgem .
gcloud builds submit deploy/cloudrun --project=<PROJECT> \
  --config=deploy/cloudrun/cloudbuild.yaml \
  --substitutions=_IMAGE=<REGION>-docker.pkg.dev/<PROJECT>/dgem/dgemma,_TAG=$(git rev-parse --short HEAD),_VERSION=$(git describe --tags --always)
rm deploy/cloudrun/dgem
```

## 3. Stage the weights in Cloud Storage

The lean image needs the weights at boot. For Cloud Run and Vertex AI, stage them once in a bucket in your project:

```bash
GCP_PROJECT=<PROJECT> make cloudrun-stage
```

`make cloudrun-stage` runs `scripts/stage_model_gcs.sh`, which creates `gs://dgem-weights-<PROJECT>` (override
with `GCS_BUCKET`, region with `GCP_REGION`) and copies `nvidia/diffusiongemma-26B-A4B-it-NVFP4` (override with
`MODEL_ID`) to `gs://dgem-weights-<PROJECT>/dgemma/` using Cloud Build, so nothing is downloaded to your
workstation. It uses `HF_TOKEN` from the environment or `.env` if set, and exits early if the weights are
already there. Never commit `.env`.

## 4. Deploy

```bash
GCP_PROJECT=<PROJECT> CLOUDRUN_IMAGE=<REGION>-docker.pkg.dev/<PROJECT>/dgem/dgemma:<tag> make cloudrun-deploy
```

`make cloudrun-deploy` runs `scripts/deploy_cloudrun_vllm.sh`; see [Deploy on Cloud Run](/dgem/deploy/cloud-run/) for its
options. For Vertex AI pass the same image as `IMAGE_URI` to `scripts/deploy_vertex_endpoint.sh`; see
[Production on Vertex AI](/dgem/deploy/vertex/).

## 5. Build the baked-weights image (optional)

`deploy/cloudrun/Dockerfile.weights` starts from a lean serving image (`BASE` build argument), bakes the selected
checkpoint into `/opt/dgemma/weights` with a provenance manifest (`.weights-manifest.json`), and sets
`WEIGHTS_SOURCE=baked`, `DGEM_AIRGAP=1`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `VLLM_DO_NOT_TRACK=1`, and
`DGEM_IMAGE_URLS=deny` so the container never makes outbound DNS or HTTP requests at startup or inference time.

| `--precision` / `_PRECISION` | Default Checkpoint (`WEIGHTS_REPO`) | Recommended GPU Architecture | Default Runtime Knobs |
| :--- | :--- | :--- | :--- |
| **`nvfp4`** *(default)* | `nvidia/diffusiongemma-26B-A4B-it-NVFP4` (~18 GiB) | Blackwell (`RTX PRO 6000`), Ada (`L4`) | `ENFORCE_EAGER=1` (fixed-seed reproducible) |
| **`fp8`** | `RedHatAI/diffusiongemma-26B-A4B-it-FP8-dynamic` (~29 GiB) | Hopper (`H100`), Blackwell | `ENFORCE_EAGER=0` (CUDA graphs, fixed-seed reproducible) |
| **`bf16`** | `google/diffusiongemma-26B-A4B-it` (~52 GiB) | Hopper (`H100`), Ampere (`A100`), Blackwell | `KV_CACHE_DTYPE=bfloat16` (required on A100 SM80) |
| **`custom`** | Explicit `WEIGHTS_REPO` (+ optional `WEIGHTS_REV`) | Any supported GPU | Caller-specified |

### Local OCI build (Docker / Podman) with optional offline bundle export

Use `scripts/build_airgap_images.sh` to build the lean serving image, precision-baked serving image, and non-root
air-gapped gateway image (`DGEM_GCP_AUTH=0`, `DGEM_AIRGAP=1`, UID `65532`), and optionally export `.tar` archives with
`SHA256SUMS` for transfer into an air-gapped private registry:

```bash
# Blackwell (NVFP4, eager deterministic):
./scripts/build_airgap_images.sh \
  --registry <REGISTRY>/dgem \
  --precision nvfp4 \
  --tag "$(git rev-parse --short HEAD)" \
  --save-dir ./airgap-bundle

# Hopper H100 (FP8 + CUDA graphs), pinning an exact checkpoint revision:
./scripts/build_airgap_images.sh \
  --registry <REGISTRY>/dgem \
  --precision fp8 \
  --weights-rev <COMMIT_SHA> \
  --tag "$(git rev-parse --short HEAD)"

# Pass a Hugging Face token via BuildKit secret (never baked into image layers):
./scripts/build_airgap_images.sh \
  --registry <REGISTRY>/dgem \
  --precision bf16 \
  --hf-token-file "$HOME/.cache/huggingface/token"
```

### Cloud Build

Build the lean image first (section 2), then build on top of it with `deploy/cloudrun/cloudbuild-weights.yaml` (or run
`./scripts/build_airgap_images.sh --cloud-build --project <PROJECT> --precision <nvfp4|fp8|bf16>`):

```bash
gcloud builds submit deploy/cloudrun --project=<PROJECT> \
  --config=deploy/cloudrun/cloudbuild-weights.yaml \
  --substitutions=_TAG=<tag of the lean image>,_PRECISION=nvfp4
```

### Air-gap verification (`--network=none`)

Verify OCI metadata, offline `entrypoint.sh` resolution, and zero-egress startup before pushing to an air-gapped
cluster:

```bash
# Verify baked serving image (metadata + --network=none entrypoint dry-run; add --gpu on a GPU host for live /ready):
./scripts/verify_airgap_image.sh --role serving --image <REGISTRY>/dgem/dgemma-weights-nvfp4:<tag> --precision nvfp4

# Verify lean serving image with a mounted host/PVC weights directory:
./scripts/verify_airgap_image.sh --role serving --image <REGISTRY>/dgem/dgemma:<tag> --weights-dir /path/to/weights

# Verify non-root air-gapped gateway image under --network=none (/health + /api/templates):
./scripts/verify_airgap_image.sh --role gateway --image <REGISTRY>/dgem/dgem-gateway-airgap:<tag>
```

On Cloud Run, prefer the lean image with weights staged in Cloud Storage: baked images are large, so fresh serverless
instances spend minutes pulling them and cold starts are not faster. In air-gapped Kubernetes clusters, choose between
baked OCI images (`WEIGHTS_SOURCE=baked`) or the lean serving image mounted to a `ReadOnlyMany` PVC
(`WEIGHTS_SOURCE=pvc`, `MODEL=/mnt/weights`); see [Deploy on Kubernetes (air-gapped)](/dgem/deploy/kubernetes/) for the Kustomize
overlays, zero-egress NetworkPolicies, and cluster smoke test.

---

## 6. Running on your own GPU host

**GPU requirements.** The image serves the 4-bit NVFP4 checkpoint (~18 GiB of weights):

| GPU | Status | Host RAM |
| :--- | :--- | :--- |
| **NVIDIA RTX PRO 6000 (Blackwell, ~96 GB)** | **Recommended; tested** (native FP4, vision tower on) | 80–180 GiB |
| NVIDIA H100 (Hopper, 80 GB) | Tested (slower than RTX PRO 6000; Marlin FP4 fallback or BF16/FP8) | 208 GB |
| NVIDIA A100 (Ampere SM80, 80 GB) | Tested (requires `EXTRA_ARGS="--kv-cache-dtype bfloat16"`) | 170 GB |
| NVIDIA L4 (Ada, 24 GB) | Tested (slower, text only; keep `ENFORCE_EAGER=1`) | 32 GiB with `DISABLE_MM=1`; 64 GB with vision on |
| Other NVIDIA GPUs (for example H200, B200) | Not tested | — |

See [Hardware and GPU sizing](/dgem/deploy/hardware/) for measured latency/throughput and required settings per GPU. On an untested
GPU, verify the install before relying on it: [Evaluate dgem on your own GPU](/dgem/deploy/evaluate/).

Pull the image you built (`gcloud auth configure-docker <REGION>-docker.pkg.dev` once), then run it.

### A. Standard mode (`ROLE=default`)

Serves `/v1/chat/completions` (OpenAI format), `/v1/systemone`, and `/health` on port `8080`:

```bash
docker run --gpus all -p 8080:8080 \
  <REGION>-docker.pkg.dev/<PROJECT>/dgem/dgemma:<tag>
```

With no weights mounted or staged, the container downloads them from Hugging Face at boot. To use a local copy,
mount it and set `MODEL`, for example `-v /data/dgemma:/weights -e MODEL=/weights`. On a Google Cloud VM you can
instead set `-e DGEM_WEIGHTS_URI=gs://dgem-weights-<PROJECT>/dgemma`; staging from Cloud Storage authenticates
through the VM's metadata server, so it only works on Google Cloud.

Then point the `dgem` CLI, Decision Studio, or MCP at `http://127.0.0.1:8080/v1`:

```bash
# Single decision via CLI
./bin/dgem decide -u http://127.0.0.1:8080/v1 \
  -t templates/support_triage.json.tmpl \
  -v 'ticket=Emergency database outage' --stats

# JevBench (public MIT benchmark) run against your server
./bin/dgem bench-jev -u http://127.0.0.1:8080/v1 --endpoint-kind gpu
```

### B. Decision-protocol adapter mode (`ROLE=decision-index`)

Starts `dgem systemone serve` on port `8080` (multi-slot canvas batching and two-stage bracket routing for large
option sets) in front of the internal `structured_server.py` on port `8081` and vLLM on port `8000`. Clients that
speak the `/v1/systemone` decision protocol send requests to `http://127.0.0.1:8080`:

```bash
docker run --gpus all -p 8080:8080 \
  -e ROLE=decision-index \
  -e TEMPERATURE=1.0 \
  <REGION>-docker.pkg.dev/<PROJECT>/dgem/dgemma:<tag>
```

---

## 7. Environment variables and runtime configuration

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| **`ROLE`** | `default` | `decision-index` (starts the `dgem systemone serve` adapter on `PORT`) or `default` (direct serving). |
| **`PORT`** | `8080` | External HTTP port to bind. |
| **`TEMPERATURE`** | `1.0` | Slot logit temperature used by the `decision-index` adapter ($1.0$ = unscaled). |
| **`API_KEY`** | `""` (open) | Optional secret key. When set, all incoming requests must supply `Authorization: Bearer <key>`. |
| **`DGEM_SERVER_KEY`** | `""` (off) | Service-to-service secret. When set, every `POST` needs header `X-DGem-Key` with one of the keys (comma-separated to rotate; callers send the first entry); `GET /health` stays open. Use it when the serving image is reachable by more than your own services, for example a Vertex dedicated endpoint: give it to services that call the server (your gateway, batch jobs, probes), not to people, and route people through an authenticated gateway so access is tracked. Callers send it when their own `DGEM_SERVER_KEY` is set (`dgem` CLI and gateway, `dgem systemone serve`, `scripts/matrix`, `scripts/probe.py`, `scripts/serving_speed.py`, `scripts/contract_diff.py`). Unlike `API_KEY` it works on Vertex and Cloud Run, where `Authorization` carries the Google token. The deploy scripts set it from the Secret Manager secret `dgem-server-key` when it exists ([Vertex](/dgem/deploy/vertex/#1-prerequisites)). |
| **`DGEM_IMAGE_URLS`** | `deny` | Whether the server lets vLLM fetch http(s) image URLs from requests. `deny` accepts images only as data: URIs or multipart uploads and answers 400 to a URL: the serving image has network egress, so a URL could be steered to the metadata server or internal hosts. The `dgem` CLI and gateway fetch URLs themselves and send data: URIs, so they work with `deny`. `allow` restores the old behaviour for trusted callers only. |
| **`CANVAS`** | `128` | Served diffusion canvas length in tokens. |
| **`MODEL`** | `/mnt/gcs/dgemma` | Weights path. Baked weights at `/opt/dgemma/weights` are used automatically; a mounted path is used if it has `config.json`; otherwise (when not air-gapped) weights are staged from `DGEM_WEIGHTS_URI` (a `gs://` URI) or downloaded from `MODEL_HF`. |
| **`WEIGHTS_SOURCE`** | `""` (auto) | `baked` (require `/opt/dgemma/weights` or explicit local `MODEL`) or `pvc` (require mounted `MODEL` with `config.json` and `*.safetensors`). Both enable air-gap mode and fail fast instead of downloading from the internet. |
| **`DGEM_AIRGAP`** | `0` (`1` in baked image) | `1` enforces zero-egress startup (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `VLLM_DO_NOT_TRACK=1`, `DGEM_IMAGE_URLS=deny`), skips `metadata.google.internal` lookups (in both serving and gateway), and refuses GCS/Hugging Face downloads. |
| **`MODEL_HF`** | `nvidia/diffusiongemma-26B-A4B-it-NVFP4` | Hugging Face repo downloaded when no weights are baked, mounted, or staged (disabled when `DGEM_AIRGAP=1`). |
| **`KV_CACHE_DTYPE`** | `""` (vLLM default) | Optional `--kv-cache-dtype` flag passed to `vllm serve` (set `bfloat16` on Ampere A100 SM80 GPUs). |
| **`TENSOR_PARALLEL_SIZE`** | `1` | Guarded at `1`: upstream vLLM `diffusion_constrained` requires `TP=1` (scale horizontally with replicas). |
| **`DEFAULT_SAMPLES`**, **`MAX_INFLIGHT`** | `1`, `8` | Samples for schemas without `samples`; decisions processed at once (the rest queue). |
| **`MAX_MODEL_LEN`** | `4096` (image); deploy scripts set `8192` on RTX PRO 6000 | Longest prompt plus answer, in tokens. Longer prompts are refused. |
| **`DEFAULT_ISOLATE`**, **`ISOLATE_AUTO_MAX`**, **`ISOLATE_MAX_QUESTIONS`** | `auto`, `3`, `8` | Which questions get a read of their own when a request doesn't say: `auto` (yes/no questions in text requests of 2–3 questions with at least 2 yes/no; from v0.3.0), `none` (one joint read, the behaviour before v0.3.0), `noul` (every yes/no question, requests of 2–8 questions) or `all`. A request can set `"isolate"`, and a question `"alone": true/false`. See [reading yes/no questions alone](/dgem/policies/prompt-layout/#yesno-questions-in-small-requests-are-read-alone). |
| **`HTTP_IDLE_TIMEOUT`** | `120` | Seconds before an idle keep-alive connection is closed (0 = never). |
| **`DEFAULT_LABELS`** | `az` | Labels for `choice` options in requests without `labels`: `az` (A–Z, at most 26 options), `az_aa` (A–Z then AA–AZ, at most 52) or `az_lower` (A–Z then a–z, at most 52, requests of up to 10 questions only). Experimental beyond `az`; keep the default unless you have measured otherwise. |
| **`DEFAULT_SEED_TOKEN`** | `random` | What sits at each answer position before the read, for requests without `seed_token`: `random` (a seeded random token, so reads vary with the seed) or `fixed` (the padding token; reads stop depending on the seed — reproducible across sequential repeats only in eager mode `ENFORCE_EAGER=1` with NVFP4). Experimental; keep `random` unless you have measured otherwise. |
| **`DEFAULT_LAYOUT`** | `document_first` | Prompt layout for requests without `layout`: `document_first` (the state, then the questions) or `schema_first` (the questions as the system prompt, the behaviour before v0.2.0). |
| **`DISABLE_MM`** | `0` | `1` disables the vision tower (required on an L4 with 32 GiB host RAM). |
| **`ENFORCE_EAGER`** | `1` | `1` = eager mode (shorter start-up, fixed-seed reproducible on NVFP4). `0` = CUDA graphs + `torch.compile` (~2.2× lower server latency and ~1.5× higher peak throughput on RTX PRO 6000, but adds ~1 min start-up and loses fixed-seed reproducibility on NVFP4; OOMs on L4 at `KV_CACHE_GB=2`). See [Eager vs CUDA graphs](/dgem/operate/latency-capacity/#eager-vs-cuda-graphs-enforce_eager). |
| **`EXTRA_ARGS`** | `""` | Additional flags passed to `vllm serve` (for example `--kv-cache-dtype bfloat16`, required on A100 SM80 GPUs). |

---

## 8. Container lineage

* **Base image**: official `vllm/vllm-openai:nightly`, pinned by commit and digest (`vllm-project/vllm:main` commit
  `a9eafde59cb`), which includes [DiffusionGemma](https://gemma.ai/models/diffusiongemma/) structured generation and constrained reads. Structured mode lets the server send
  its own seeded canvas and ask for a read-only denoise step with logprobs for chosen token ids (`logprob_token_ids`);
  constrained reads compute the output layer and sampler over those label ids only, which gives the same answer with
  about a quarter less GPU time per read. vLLM accepts at most 128 such ids per request.
* **Patches**: `structured_server.py` is vLLM's upstream example plus `deploy/cloudrun/server/dgem.patch`; the
  upstream revision is tracked in `deploy/cloudrun/server/UPSTREAM`.
* **Release notes**: [CHANGELOG](https://github.com/GoogleCloudPlatform/dgem/blob/main/CHANGELOG.md).
