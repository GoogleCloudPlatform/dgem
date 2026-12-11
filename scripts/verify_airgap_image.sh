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
# Verify that a dgem serving or gateway OCI image meets zero-egress air-gap
# invariants under --network=none.
#
# Examples:
#   ./scripts/verify_airgap_image.sh --role serving --image registry.internal/dgem/dgemma-weights-nvfp4:v0.5.0
#   ./scripts/verify_airgap_image.sh --role serving --image registry.internal/dgem/dgemma:v0.5.0 --weights-dir /mnt/weights
#   ./scripts/verify_airgap_image.sh --role gateway --image registry.internal/dgem/dgem-gateway-airgap:v0.5.0
#   ./scripts/verify_airgap_image.sh --role serving --image registry.internal/dgem/dgemma-weights-nvfp4:v0.5.0 --gpu

set -euo pipefail

ROLE=""
IMAGE=""
RUNTIME=""
WEIGHTS_DIR=""
PRECISION=""
GPU=0
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: verify_airgap_image.sh --role <serving|gateway> --image <image:tag> [options]

Options:
  --role <serving|gateway>   Image role to verify (required)
  --image <image:tag>        OCI image reference to verify (required)
  --runtime <docker|podman>  Container runtime (default: auto-detect)
  --weights-dir <host-path>  Mount host checkpoint dir as /mnt/weights (WEIGHTS_SOURCE=pvc)
  --precision <preset>       Assert baked manifest precision matches (nvfp4 | fp8 | bf16)
  --gpu                      Run full GPU --network=none boot + /ready + fixed-seed decision probe
  --dry-run                  Print verification commands without invoking container runtime
  -h, --help                 Show this help
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --role) ROLE="$2"; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    --runtime) RUNTIME="$2"; shift 2 ;;
    --weights-dir) WEIGHTS_DIR="$2"; shift 2 ;;
    --precision) PRECISION="$(echo "$2" | tr '[:upper:]' '[:lower:]')"; shift 2 ;;
    --gpu) GPU=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Error: unknown option '$1'" >&2; usage >&2; exit 2 ;;
  esac
done

case "$ROLE" in
  serving|gateway) ;;
  *) echo "Error: --role must be 'serving' or 'gateway'." >&2; usage >&2; exit 2 ;;
esac
if [ -z "$IMAGE" ]; then
  echo "Error: --image is required." >&2
  usage >&2
  exit 2
fi

if [ -z "$RUNTIME" ]; then
  if command -v docker >/dev/null 2>&1; then
    RUNTIME="docker"
  elif command -v podman >/dev/null 2>&1; then
    RUNTIME="podman"
  elif [ "$DRY_RUN" = "1" ]; then
    RUNTIME="docker"
  else
    echo "Error: neither docker nor podman found in PATH." >&2
    exit 1
  fi
fi

if [ "$DRY_RUN" = "1" ]; then
  echo "==> [dry-run] Verify air-gapped ${ROLE} image: ${IMAGE} (runtime=${RUNTIME}, gpu=${GPU}, weights_dir=${WEIGHTS_DIR:-baked})"
  echo "[dry-run] ${RUNTIME} image inspect ${IMAGE}"
  if [ "$ROLE" = "serving" ]; then
    echo "[dry-run] ${RUNTIME} run --rm --network=none -e DGEM_ENTRYPOINT_DRY_RUN=1 ${IMAGE}"
    if [ "$GPU" = "1" ]; then
      echo "[dry-run] ${RUNTIME} run --rm --network=none --gpus all ${IMAGE} (+ /ready + fixed-seed decision)"
    fi
  else
    echo "[dry-run] ${RUNTIME} run --rm --network=none --entrypoint /bin/sh ${IMAGE} -c '/app/dgem serve ... & probe /health + /api/templates'"
  fi
  exit 0
fi

echo "==> 1. Inspecting OCI image metadata (${IMAGE})..."
INSPECT_JSON="$("$RUNTIME" image inspect "$IMAGE")"

ROLE="$ROLE" WEIGHTS_DIR="$WEIGHTS_DIR" python3 - "$INSPECT_JSON" <<'PY'
import json, os, sys
info = json.loads(sys.argv[1])
if isinstance(info, list):
    info = info[0]
cfg = info.get("Config") or {}
env_list = cfg.get("Env") or []
env = {}
for item in env_list:
    k, _, v = item.partition("=")
    env[k] = v
user = (cfg.get("User") or "").strip()
role = os.environ["ROLE"]
weights_dir = os.environ.get("WEIGHTS_DIR", "")

errors = []
if env.get("DGEM_IMAGE_URLS") != "deny":
    errors.append(f"expected DGEM_IMAGE_URLS=deny, got {env.get('DGEM_IMAGE_URLS')!r}")

if role == "serving":
    if not weights_dir:
        for k, want in (
            ("DGEM_AIRGAP", "1"),
            ("HF_HUB_OFFLINE", "1"),
            ("TRANSFORMERS_OFFLINE", "1"),
            ("VLLM_DO_NOT_TRACK", "1"),
            ("WEIGHTS_SOURCE", "baked"),
        ):
            if env.get(k) != want:
                errors.append(f"serving baked image missing {k}={want} (got {env.get(k)!r})")
elif role == "gateway":
    if env.get("DGEM_GCP_AUTH") != "0":
        errors.append(f"gateway air-gap image expected DGEM_GCP_AUTH=0, got {env.get('DGEM_GCP_AUTH')!r}")
    if env.get("DGEM_AIRGAP") != "1":
        errors.append(f"gateway air-gap image expected DGEM_AIRGAP=1, got {env.get('DGEM_AIRGAP')!r}")
    if user in ("", "0", "root", "0:0"):
        errors.append(f"gateway air-gap image must run as non-root user, got User={user!r}")

if errors:
    for e in errors:
        print(f"FAIL: {e}", file=sys.stderr)
    sys.exit(1)
print(f"OK: OCI metadata verified for {role} (User={user or 'default'}, DGEM_AIRGAP={env.get('DGEM_AIRGAP', '')})")
PY

if [ "$ROLE" = "serving" ]; then
  echo "==> 2. Running offline --network=none entrypoint dry-run & weights verification..."
  RUN_ARGS=(run --rm --network=none -e DGEM_ENTRYPOINT_DRY_RUN=1 -e DGEM_AIRGAP=1)
  if [ -n "$WEIGHTS_DIR" ]; then
    RUN_ARGS+=(-v "${WEIGHTS_DIR}:/mnt/weights:ro" -e WEIGHTS_SOURCE=pvc -e MODEL=/mnt/weights)
  fi
  DRY_OUT="$("$RUNTIME" "${RUN_ARGS[@]}" "$IMAGE")"
  echo "$DRY_OUT"
  PRECISION="$PRECISION" python3 - "$DRY_OUT" <<'PY'
import json, os, sys
raw = sys.argv[1]
start = raw.find("{")
if start < 0:
    raise SystemExit("FAIL: entrypoint dry-run did not emit JSON")
plan = json.loads(raw[start:])
assert plan["airgap"] is True, f"expected airgap=True: {plan}"
assert plan["env"]["HF_HUB_OFFLINE"] == "1", f"expected HF_HUB_OFFLINE=1: {plan}"
assert plan["env"]["TRANSFORMERS_OFFLINE"] == "1", f"expected TRANSFORMERS_OFFLINE=1: {plan}"
assert plan["env"]["DGEM_IMAGE_URLS"] == "deny", f"expected DGEM_IMAGE_URLS=deny: {plan}"
want_prec = os.environ.get("PRECISION", "").strip().lower()
if want_prec and plan.get("precision") != want_prec:
    raise SystemExit(f"FAIL: expected precision={want_prec!r}, got {plan.get('precision')!r}")
print(f"OK: entrypoint offline plan verified (source={plan['weights_source']}, precision={plan['precision']}, model={plan['model']})")
PY

  if [ "$GPU" = "1" ]; then
    echo "==> 3. Running live GPU --network=none readiness & fixed-seed decision probe..."
    CNAME="dgem-airgap-verify-$$"
    GPU_ARGS=(run -d --rm --name "$CNAME" --network=none --gpus all -e DGEM_AIRGAP=1 -e DGEM_SERVER_KEY=airgap-verify-key)
    if [ -n "$WEIGHTS_DIR" ]; then
      GPU_ARGS+=(-v "${WEIGHTS_DIR}:/mnt/weights:ro" -e WEIGHTS_SOURCE=pvc -e MODEL=/mnt/weights)
    fi
    "$RUNTIME" "${GPU_ARGS[@]}" "$IMAGE" >/dev/null
    trap '"$RUNTIME" rm -f "$CNAME" >/dev/null 2>&1 || true' EXIT

    "$RUNTIME" exec "$CNAME" python3 - <<'PYGPU'
import json, time, urllib.error, urllib.request
deadline = time.time() + 420
saw_503 = False
ready = False
while time.time() < deadline:
    try:
        with urllib.request.urlopen("http://127.0.0.1:8080/ready", timeout=5) as r:
            if r.status == 200:
                ready = True
                break
    except urllib.error.HTTPError as e:
        if e.code == 503:
            saw_503 = True
    except Exception:
        pass
    time.sleep(3)
if not ready:
    raise SystemExit("FAIL: /ready did not return 200 within 420s under --network=none")
body = {
    "model": "dgemma",
    "messages": [
        {"role": "system", "content": json.dumps({
            "instructions": "Classify the request.",
            "samples": 1,
            "think": 0,
            "seed_token": "fixed",
            "questions": [{"id": "safe", "type": "boolean", "instructions": "Is this benign?"}],
        })},
        {"role": "user", "content": json.dumps({"text": "What is the capital of France?"})},
    ],
}
req = urllib.request.Request(
    "http://127.0.0.1:8080/v1/chat/completions",
    data=json.dumps(body).encode(),
    headers={"content-type": "application/json", "X-DGem-Key": "airgap-verify-key"},
)
with urllib.request.urlopen(req, timeout=60) as r:
    assert r.status == 200
    resp = json.loads(r.read())
print(f"OK: GPU --network=none /ready=200 (saw_503={saw_503}) and decision succeeded: {list(resp.keys())}")
PYGPU
  fi
else
  echo "==> 2. Booting gateway under --network=none and probing /health + /api/templates..."
  "$RUNTIME" run --rm --network=none \
    --entrypoint /bin/sh \
    -e DGEM_AIRGAP=1 \
    -e DGEM_GCP_AUTH=0 \
    -e DGEM_SERVE_LOCAL=1 \
    -e DGEM_LOCAL_URL=http://127.0.0.1:19999/v1 \
    -e DGEM_GATEWAY_KEYS=airgap-test-key \
    "$IMAGE" -c '
      set -eu
      /app/dgem serve --host 127.0.0.1 --port 8080 --templates-dir /app/templates >/tmp/gw.log 2>&1 &
      PID=$!
      trap "kill $PID 2>/dev/null || true" EXIT
      for i in $(seq 1 30); do
        if wget -qO /tmp/health.json http://127.0.0.1:8080/health 2>/dev/null; then
          break
        fi
        sleep 0.2
      done
      cat /tmp/health.json; echo
      grep -q "\"status\"" /tmp/health.json
      wget -qO /tmp/tpls.json --header="X-DGem-Api-Key: airgap-test-key" http://127.0.0.1:8080/api/templates
      grep -q "support_triage" /tmp/tpls.json
      if grep -qiE "metadata\.google\.internal|telemetry\.googleapis\.com" /tmp/gw.log; then
        echo "FAIL: unexpected GCP egress log in airgap mode:" >&2
        cat /tmp/gw.log >&2
        exit 1
      fi
      echo "OK: gateway booted cleanly under --network=none (/health + /api/templates verified, zero GCP egress)"
    '
fi

echo "✅ Air-gap verification PASSED for ${IMAGE}"
