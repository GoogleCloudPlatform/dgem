#!/usr/bin/env bash
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Build air-gapped OCI serving (lean + baked weights) and gateway images for
# zero-egress Kubernetes / GDC deployments.
#
# Examples:
#   # Local Docker/Podman build for Blackwell (NVFP4, eager deterministic):
#   ./scripts/build_airgap_images.sh --registry registry.internal/dgem --precision nvfp4 --tag v0.5.0
#
#   # Hopper H100 (FP8 + CUDA graphs) exported to .tar + SHA256SUMS for offline transfer:
#   ./scripts/build_airgap_images.sh --registry registry.internal/dgem --precision fp8 --save-dir ./airgap-bundle
#
#   # Ampere A100 (BF16 + --kv-cache-dtype bfloat16) via Google Cloud Build:
#   ./scripts/build_airgap_images.sh --cloud-build --project <PROJECT> --precision bf16

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

REGISTRY=""
PROJECT=""
REGION="${GCP_REGION:-us-central1}"
AR_REPO="${AR_REPOSITORY:-dgem}"
TAG=""
PRECISION="nvfp4"
WEIGHTS_REPO=""
WEIGHTS_REV=""
ENFORCE_EAGER=""
KV_CACHE_DTYPE=""
HF_TOKEN_FILE=""
COMPONENTS="all"
RUNTIME=""
CLOUD_BUILD=0
PUSH=0
SAVE_DIR=""
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: build_airgap_images.sh [options]

Options:
  --registry <prefix>       OCI registry/repository prefix (e.g. registry.internal/dgem)
  --project <gcp-project>   GCP project ID (required with --cloud-build if --registry unset)
  --region <gcp-region>     GCP Artifact Registry region (default: us-central1)
  --tag <tag>               Image tag (default: short git SHA)
  --precision <preset>      Weights precision preset: nvfp4 | fp8 | bf16 | custom (default: nvfp4)
  --weights-repo <org/repo> Override Hugging Face repo ID (required for --precision custom)
  --weights-rev <rev>       Pin Hugging Face revision / commit SHA
  --enforce-eager <0|1>     Override default ENFORCE_EAGER baked into image
  --kv-cache-dtype <dtype>  Override default KV_CACHE_DTYPE baked into image (e.g. bfloat16)
  --hf-token-file <path>    Pass HF token via BuildKit secret (never baked into image layers)
  --components <set>        Images to build: all | serving | weights | gateway (default: all)
  --runtime <docker|podman> Local OCI builder (default: auto-detect)
  --cloud-build             Submit serving + baked-weights builds to Google Cloud Build
  --push                    Push built images to --registry (local OCI runtime only)
  --save-dir <dir>          Export OCI .tar archives + SHA256SUMS for offline registry transfer
  --dry-run                 Print resolved config and commands without executing builds
  -h, --help                Show this help
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --registry) REGISTRY="$2"; shift 2 ;;
    --project) PROJECT="$2"; shift 2 ;;
    --region) REGION="$2"; shift 2 ;;
    --tag) TAG="$2"; shift 2 ;;
    --precision) PRECISION="$(echo "$2" | tr '[:upper:]' '[:lower:]')"; shift 2 ;;
    --weights-repo) WEIGHTS_REPO="$2"; shift 2 ;;
    --weights-rev) WEIGHTS_REV="$2"; shift 2 ;;
    --enforce-eager) ENFORCE_EAGER="$2"; shift 2 ;;
    --kv-cache-dtype) KV_CACHE_DTYPE="$2"; shift 2 ;;
    --hf-token-file) HF_TOKEN_FILE="$2"; shift 2 ;;
    --components) COMPONENTS="$2"; shift 2 ;;
    --runtime) RUNTIME="$2"; shift 2 ;;
    --cloud-build) CLOUD_BUILD=1; shift ;;
    --push) PUSH=1; shift ;;
    --save-dir) SAVE_DIR="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Error: unknown option '$1'" >&2; usage >&2; exit 2 ;;
  esac
done

case "$PRECISION" in
  nvfp4)
    DEFAULT_REPO="nvidia/diffusiongemma-26B-A4B-it-NVFP4"
    DEFAULT_EAGER="1"
    DEFAULT_KV=""
    ;;
  fp8)
    DEFAULT_REPO="RedHatAI/diffusiongemma-26B-A4B-it-FP8-dynamic"
    DEFAULT_EAGER="0"
    DEFAULT_KV=""
    ;;
  bf16)
    DEFAULT_REPO="google/diffusiongemma-26B-A4B-it"
    DEFAULT_EAGER="1"
    DEFAULT_KV="bfloat16"
    ;;
  custom)
    DEFAULT_REPO=""
    DEFAULT_EAGER="1"
    DEFAULT_KV=""
    if [ -z "$WEIGHTS_REPO" ]; then
      echo "Error: --precision custom requires --weights-repo <org/repo>." >&2
      exit 2
    fi
    ;;
  *)
    echo "Error: unsupported --precision '${PRECISION}'; expected nvfp4, fp8, bf16, or custom." >&2
    exit 2
    ;;
esac

case "$COMPONENTS" in
  all|serving|weights|gateway) ;;
  *) echo "Error: unsupported --components '${COMPONENTS}'; expected all, serving, weights, or gateway." >&2; exit 2 ;;
esac

WEIGHTS_REPO="${WEIGHTS_REPO:-$DEFAULT_REPO}"
ENFORCE_EAGER="${ENFORCE_EAGER:-$DEFAULT_EAGER}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-$DEFAULT_KV}"

if [ -n "$HF_TOKEN_FILE" ] && [ "$DRY_RUN" != "1" ] && [ ! -f "$HF_TOKEN_FILE" ]; then
  echo "Error: --hf-token-file '${HF_TOKEN_FILE}' does not exist." >&2
  exit 2
fi

GIT_SHA="$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo dev)"
VERSION_STR="$(git -C "$ROOT" describe --tags --match 'v*' --always --dirty 2>/dev/null || echo dev)"
TAG="${TAG:-$GIT_SHA}"

if [ "$CLOUD_BUILD" = "1" ]; then
  PROJECT="${PROJECT:-${GCP_PROJECT:-}}"
  if [ -z "$PROJECT" ] && [ "$DRY_RUN" != "1" ]; then
    PROJECT="$(gcloud config get-value project 2>/dev/null || true)"
  fi
  if [ -z "$PROJECT" ]; then
    echo "Error: --cloud-build requires --project <PROJECT> (or GCP_PROJECT)." >&2
    exit 2
  fi
  REGISTRY="${REGISTRY:-${REGION}-docker.pkg.dev/${PROJECT}/${AR_REPO}}"
else
  REGISTRY="${REGISTRY:-localhost/dgem}"
  if [ -z "$RUNTIME" ]; then
    if command -v docker >/dev/null 2>&1; then
      RUNTIME="docker"
    elif command -v podman >/dev/null 2>&1; then
      RUNTIME="podman"
    elif [ "$DRY_RUN" = "1" ]; then
      RUNTIME="docker"
    else
      echo "Error: neither docker nor podman found in PATH (pass --runtime or --cloud-build)." >&2
      exit 1
    fi
  fi
fi

REGISTRY="${REGISTRY%/}"
SERVING_IMG="${REGISTRY}/dgemma:${TAG}"
WEIGHTS_IMG="${REGISTRY}/dgemma-weights-${PRECISION}:${TAG}"
GATEWAY_IMG="${REGISTRY}/dgem-gateway-airgap:${TAG}"

run_cmd() {
  if [ "$DRY_RUN" = "1" ]; then
    printf '[dry-run]'
    printf ' %q' "$@"
    printf '\n'
    return 0
  fi
  "$@"
}

echo "==> Air-gapped OCI build plan"
echo "    version:        ${VERSION_STR} (${GIT_SHA})"
echo "    components:     ${COMPONENTS}"
echo "    precision:      ${PRECISION} (${WEIGHTS_REPO}${WEIGHTS_REV:+@${WEIGHTS_REV}})"
echo "    defaults:       ENFORCE_EAGER=${ENFORCE_EAGER} KV_CACHE_DTYPE=${KV_CACHE_DTYPE:-<default>}"
echo "    serving image:  ${SERVING_IMG}"
echo "    weights image:  ${WEIGHTS_IMG}"
echo "    gateway image:  ${GATEWAY_IMG}"

BUILT_IMAGES=()

build_static_dgem_for_serving() {
  run_cmd env CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go -C "$ROOT" build \
    -trimpath \
    -ldflags="-s -w -X github.com/GoogleCloudPlatform/dgem/cmd.Version=${VERSION_STR} -X github.com/GoogleCloudPlatform/dgem/cmd.Commit=${GIT_SHA}" \
    -o "$ROOT/deploy/cloudrun/dgem" .
}

if [ "$COMPONENTS" = "all" ] || [ "$COMPONENTS" = "serving" ]; then
  if [ "$DRY_RUN" != "1" ]; then
    trap 'rm -f "$ROOT/deploy/cloudrun/dgem"' EXIT
  fi
  build_static_dgem_for_serving
  if [ "$CLOUD_BUILD" = "1" ]; then
    run_cmd gcloud builds submit "$ROOT/deploy/cloudrun" \
      --project="$PROJECT" \
      --region="$REGION" \
      --config="$ROOT/deploy/cloudrun/cloudbuild.yaml" \
      --substitutions="_IMAGE=${SERVING_IMG%:*},_TAG=${TAG},_VERSION=${VERSION_STR}"
  else
    run_cmd env DOCKER_BUILDKIT=1 "$RUNTIME" build \
      --platform=linux/amd64 \
      --build-arg="DGEM_VERSION=${VERSION_STR}" \
      --build-arg="DGEM_REVISION=${GIT_SHA}" \
      -f "$ROOT/deploy/cloudrun/Dockerfile" \
      -t "$SERVING_IMG" \
      "$ROOT/deploy/cloudrun"
  fi
  BUILT_IMAGES+=("$SERVING_IMG")
fi

if [ "$COMPONENTS" = "all" ] || [ "$COMPONENTS" = "weights" ]; then
  if [ "$CLOUD_BUILD" = "1" ]; then
    run_cmd gcloud builds submit "$ROOT/deploy/cloudrun" \
      --project="$PROJECT" \
      --region="$REGION" \
      --config="$ROOT/deploy/cloudrun/cloudbuild-weights.yaml" \
      --substitutions="_REGISTRY=${REGISTRY},_BASE_IMAGE=dgemma,_IMAGE=dgemma-weights-${PRECISION},_TAG=${TAG},_PRECISION=${PRECISION},_WEIGHTS_REPO=${WEIGHTS_REPO},_WEIGHTS_REV=${WEIGHTS_REV},_ENFORCE_EAGER=${ENFORCE_EAGER},_KV_CACHE_DTYPE=${KV_CACHE_DTYPE}"
  else
    SECRET_ARGS=()
    if [ -n "$HF_TOKEN_FILE" ]; then
      SECRET_ARGS+=(--secret "id=hf_token,src=${HF_TOKEN_FILE}")
    fi
    run_cmd env DOCKER_BUILDKIT=1 "$RUNTIME" build \
      --platform=linux/amd64 \
      ${SECRET_ARGS[@]+"${SECRET_ARGS[@]}"} \
      --build-arg="BASE=${SERVING_IMG}" \
      --build-arg="WEIGHTS_PRECISION=${PRECISION}" \
      --build-arg="WEIGHTS_REPO=${WEIGHTS_REPO}" \
      --build-arg="WEIGHTS_REV=${WEIGHTS_REV}" \
      --build-arg="ENFORCE_EAGER_DEFAULT=${ENFORCE_EAGER}" \
      --build-arg="KV_CACHE_DTYPE_DEFAULT=${KV_CACHE_DTYPE}" \
      -f "$ROOT/deploy/cloudrun/Dockerfile.weights" \
      -t "$WEIGHTS_IMG" \
      "$ROOT/deploy/cloudrun"
  fi
  BUILT_IMAGES+=("$WEIGHTS_IMG")
fi

if [ "$COMPONENTS" = "all" ] || [ "$COMPONENTS" = "gateway" ]; then
  if [ "$CLOUD_BUILD" = "1" ]; then
    run_cmd gcloud builds submit "$ROOT" \
      --project="$PROJECT" \
      --region="$REGION" \
      --config="$ROOT/deploy/gateway/cloudbuild.yaml" \
      --substitutions="_IMAGE=${GATEWAY_IMG%:*},_TAG=${TAG},_VERSION=${VERSION_STR},_DGEM_GCP_AUTH=0,_DGEM_AIRGAP=1"
  else
    run_cmd env DOCKER_BUILDKIT=1 "$RUNTIME" build \
      --platform=linux/amd64 \
      --build-arg="DGEM_VERSION=${VERSION_STR}" \
      --build-arg="DGEM_REVISION=${GIT_SHA}" \
      --build-arg="DGEM_GCP_AUTH=0" \
      --build-arg="DGEM_AIRGAP=1" \
      -f "$ROOT/deploy/gateway/Dockerfile" \
      -t "$GATEWAY_IMG" \
      "$ROOT"
  fi
  BUILT_IMAGES+=("$GATEWAY_IMG")
fi

if [ "$PUSH" = "1" ] && [ "$CLOUD_BUILD" != "1" ]; then
  for img in "${BUILT_IMAGES[@]}"; do
    run_cmd "$RUNTIME" push "$img"
  done
fi

if [ -n "$SAVE_DIR" ]; then
  if [ "$CLOUD_BUILD" = "1" ]; then
    echo "Note: --save-dir exports local images; pull images first after --cloud-build." >&2
  else
    run_cmd mkdir -p "$SAVE_DIR"
    TAR_FILES=()
    for img in "${BUILT_IMAGES[@]}"; do
      safe_name="$(basename "$img" | tr ':/' '__').tar"
      out_tar="${SAVE_DIR%/}/${safe_name}"
      run_cmd "$RUNTIME" save -o "$out_tar" "$img"
      TAR_FILES+=("$safe_name")
    done
    if [ "$DRY_RUN" = "1" ]; then
      echo "[dry-run] (cd ${SAVE_DIR} && sha256sum ${TAR_FILES[*]} > SHA256SUMS)"
    else
      if command -v sha256sum >/dev/null 2>&1; then
        (cd "$SAVE_DIR" && sha256sum "${TAR_FILES[@]}" > SHA256SUMS)
      else
        (cd "$SAVE_DIR" && shasum -a 256 "${TAR_FILES[@]}" > SHA256SUMS)
      fi
      echo "==> Saved air-gap archives + SHA256SUMS to ${SAVE_DIR}"
    fi
  fi
fi

echo "✅ Air-gapped OCI build step complete."
