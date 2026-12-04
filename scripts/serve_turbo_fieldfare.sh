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
# Launches dgem's local HTTP adapter over TurboFieldfareDiffusionProbe, built on
# drumih/turbo-fieldfare (https://github.com/drumih/turbo-fieldfare, Apache-2.0).

set -euo pipefail

ADDR="${TURBO_FIELDFARE_ADDR:-${DIFFGEMMA_ADDR:-127.0.0.1:8080}}"
PORT="${ADDR##*:}"
PID_FILE="turbo-fieldfare.pid"
LOG_FILE="turbo-fieldfare.log"
PYTHON_BIN="${TURBO_FIELDFARE_PYTHON:-python3}"
CHUNK_TOKENS="${TURBO_FIELDFARE_CHUNK_TOKENS:-256}"
MAX_CONTEXT="${TURBO_FIELDFARE_MAX_CONTEXT:-4096}"
SLOTS="${TURBO_FIELDFARE_SLOTS:-${LOCAL_SLOTS:-0}}"

# Auto-detect TurboFieldfareDiffusionProbe binary if not explicitly set.
SRC_DIR="${TURBO_FIELDFARE_SRC:-../turbo-fieldfare-dgem}"
PROBE_BIN="${TURBO_FIELDFARE_BIN:-}"
if [[ -z "$PROBE_BIN" ]]; then
  if command -v TurboFieldfareDiffusionProbe >/dev/null 2>&1; then
    PROBE_BIN="$(command -v TurboFieldfareDiffusionProbe)"
  elif [[ -x "$SRC_DIR/.build/release/TurboFieldfareDiffusionProbe" ]]; then
    PROBE_BIN="$SRC_DIR/.build/release/TurboFieldfareDiffusionProbe"
  fi
fi

if [[ -z "$PROBE_BIN" || ! -x "$PROBE_BIN" ]]; then
  echo "Error: TurboFieldfareDiffusionProbe binary not found."
  echo "Set TURBO_FIELDFARE_BIN=/path/to/TurboFieldfareDiffusionProbe or run:"
  echo "  LOCAL_ENGINE=turbo-fieldfare make setup"
  exit 1
fi

MODEL_DIR="${TURBO_FIELDFARE_MODEL_DIR:-}"
if [[ -z "$MODEL_DIR" ]]; then
  if [[ -d "model/diffgemma.gturbo" ]]; then
    MODEL_DIR="model/diffgemma.gturbo"
  elif [[ -d "$SRC_DIR/scratch/diffgemma.gturbo" ]]; then
    MODEL_DIR="$SRC_DIR/scratch/diffgemma.gturbo"
  fi
fi

if [[ -z "$MODEL_DIR" || ! -d "$MODEL_DIR" ]]; then
  echo "Error: .gturbo model directory not found."
  echo "Set TURBO_FIELDFARE_MODEL_DIR=/path/to/diffgemma.gturbo or run:"
  echo "  LOCAL_ENGINE=turbo-fieldfare make download"
  exit 1
fi

TOKENIZER_DIR="${TURBO_FIELDFARE_TOKENIZER:-}"
if [[ -z "$TOKENIZER_DIR" ]]; then
  if [[ -f "$MODEL_DIR/tokenizer/tokenizer.json" ]]; then
    TOKENIZER_DIR="$MODEL_DIR/tokenizer"
  elif [[ -f "$MODEL_DIR/tokenizer.json" ]]; then
    TOKENIZER_DIR="$MODEL_DIR"
  elif [[ -d "${DIFFGEMMA_MODEL_DIR:-model/diffgemma-26b-a4b-it-q4}" ]]; then
    TOKENIZER_DIR="${DIFFGEMMA_MODEL_DIR:-model/diffgemma-26b-a4b-it-q4}"
  else
    TOKENIZER_DIR="google/diffusiongemma-26B-A4B-it"
  fi
fi

if [[ "$SLOTS" == "32" || "$SLOTS" == "64" ]]; then
  echo "Warning: TURBO_FIELDFARE_SLOTS=$SLOTS falls in the cache-thrashing band."
  echo "         Prefer 16 (8/16 GB Macs, ~2.5 GiB combined / ~2.0 GiB probe) or 128 (24/32 GB Macs, ~11.5 GiB combined / ~11.0 GiB probe)."
fi

# Check port conflicts before launching.
if lsof -i ":$PORT" >/dev/null 2>&1; then
  if curl -sf -m 1 "http://$ADDR/health" 2>/dev/null | grep -q '"turbo-fieldfare"'; then
    echo "==> turbo-fieldfare server is already running on http://$ADDR."
    curl -s "http://$ADDR/health" || true
    echo ""
    exit 0
  fi
  echo "Error: port $PORT is already in use by another process (PID(s): $(lsof -t -i ":$PORT" | tr '\n' ' '))."
  echo "Stop the conflicting service or set TURBO_FIELDFARE_ADDR=127.0.0.1:<free-port>."
  exit 1
fi

echo "==> Launching turbo-fieldfare local engine in background..."
echo "    Probe:     $PROBE_BIN"
echo "    Model:     $MODEL_DIR"
echo "    Tokenizer: $TOKENIZER_DIR"
echo "    Slots:     ${SLOTS} (0=auto: 16 on <=16GB, 128 on >=24GB)"
echo "    Chunk:     $CHUNK_TOKENS tokens"
echo "    Context:   $MAX_CONTEXT tokens"
echo "    Address:   $ADDR"
echo "    Logs:      $LOG_FILE"

nohup "$PYTHON_BIN" scripts/turbo_fieldfare_server.py \
  --probe-bin "$PROBE_BIN" \
  --model "$MODEL_DIR" \
  --tokenizer "$TOKENIZER_DIR" \
  --addr "$ADDR" \
  --expert-cache-slots "$SLOTS" \
  --prefill-chunk-tokens "$CHUNK_TOKENS" \
  --max-context "$MAX_CONTEXT" > "$LOG_FILE" 2>&1 &

SERVER_PID=$!
echo "$SERVER_PID" > "$PID_FILE"
echo "==> Process started with PID $SERVER_PID"

echo -n "==> Waiting for turbo-fieldfare /ready (SHA-256 verification + Metal warmup)..."
for i in {1..60}; do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo " exited!"
    echo "Error: turbo-fieldfare server exited early. Last 20 lines of $LOG_FILE:"
    tail -n 20 "$LOG_FILE" || true
    rm -f "$PID_FILE"
    exit 1
  fi
  if curl -sf -m 1 "http://$ADDR/ready" >/dev/null 2>&1; then
    echo " ready!"
    echo "==> Server listening on http://$ADDR"
    curl -s "http://$ADDR/health" || true
    echo ""
    exit 0
  fi
  sleep 1
  echo -n "."
done

echo ""
echo "Error: turbo-fieldfare started (PID $SERVER_PID) but did not report /ready within 60 seconds." >&2
echo "Check $LOG_FILE for details." >&2
tail -n 20 "$LOG_FILE" >&2 || true
exit 1
