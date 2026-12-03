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
# Model verification & download helper for .gturbo packs used by TurboFieldfare
# (based on drumih/turbo-fieldfare, https://github.com/drumih/turbo-fieldfare, Apache-2.0).

set -euo pipefail

SRC_DIR="${TURBO_FIELDFARE_SRC:-../turbo-fieldfare-dgem}"
MODEL_DIR="${TURBO_FIELDFARE_MODEL_DIR:-model/diffgemma.gturbo}"
REPACK_BIN="${TURBO_FIELDFARE_REPACK_BIN:-}"

if [[ -z "$REPACK_BIN" ]]; then
  if command -v TurboFieldfareRepack >/dev/null 2>&1; then
    REPACK_BIN="$(command -v TurboFieldfareRepack)"
  elif [[ -x "$SRC_DIR/.build/release/TurboFieldfareRepack" ]]; then
    REPACK_BIN="$SRC_DIR/.build/release/TurboFieldfareRepack"
  fi
fi

if [[ -d "$MODEL_DIR" && -f "$MODEL_DIR/manifest.json" ]]; then
  echo "==> Found .gturbo model pack at $MODEL_DIR"
  if [[ -n "$REPACK_BIN" && -x "$REPACK_BIN" ]]; then
    echo "==> Verifying SHA-256 manifest via $REPACK_BIN --verify-install --input-gturbo $MODEL_DIR..."
    "$REPACK_BIN" --verify-install --input-gturbo "$MODEL_DIR"
  else
    echo "Warning: NOT VERIFIED: TurboFieldfareRepack not found; skipped SHA-256 manifest check." >&2
    echo "         Build TurboFieldfareRepack or set TURBO_FIELDFARE_REPACK_BIN to verify all digests." >&2
  fi
  exit 0
fi

echo "No .gturbo pack found at $MODEL_DIR."
echo ""
echo "To prepare a DiffusionGemma 26B-A4B .gturbo pack (~13.3 GiB on disk):"
echo "  1. Download official google/diffusiongemma-26B-A4B-it weights with Xet disabled on macOS (~50 GB temp disk):"
echo "     HF_HUB_DISABLE_XET=1 hf download google/diffusiongemma-26B-A4B-it --local-dir model/diffusiongemma-bf16"
echo "  2. Convert shard-by-shard to MLX 4-bit/8-bit g64 and repack to .gturbo into $MODEL_DIR."
echo "  3. Verify with: TurboFieldfareRepack --verify-install --input-gturbo $MODEL_DIR"
echo "  4. Start locally with: LOCAL_ENGINE=turbo-fieldfare TURBO_FIELDFARE_MODEL_DIR=$MODEL_DIR make local-up"
exit 1
