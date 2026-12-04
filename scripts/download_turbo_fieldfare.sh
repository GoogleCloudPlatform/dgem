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
# Unified model verification & resumable .gturbo download/repack helper for
# TurboFieldfare (based on drumih/turbo-fieldfare, Apache-2.0).
#
# Supported flags (forwarded to scripts/local_installer.py, or passed via DOWNLOAD_ARGS):
#   --verify-install     Verify all SHA-256 digests in manifest.json (+ TurboFieldfareRepack if built)
#   --resume             Run or resume shard-by-shard BF16 -> .gturbo repack via <out>.partial
#   --discard-partial    Cleanly delete <out>.partial without touching a verified pack
#   --download-hf        Download official HF BF16 snapshot with HF_HUB_DISABLE_XET=1
#   --from-dgq <dir>     Inspect an existing diffgemma .dgq pack and show non-destructive migration steps
#   --profile            Show detected macOS/RAM profile, recommended engine, and cache slots

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${TURBO_FIELDFARE_PYTHON:-python3}"
SRC_DIR="${TURBO_FIELDFARE_SRC:-../turbo-fieldfare-dgem}"
MODEL_DIR="${TURBO_FIELDFARE_MODEL_DIR:-}"

if [[ -z "$MODEL_DIR" ]]; then
  if [[ -f "model/diffgemma.gturbo/manifest.json" ]]; then
    MODEL_DIR="model/diffgemma.gturbo"
  elif [[ -f "$SRC_DIR/scratch/diffgemma.gturbo/manifest.json" ]]; then
    MODEL_DIR="$SRC_DIR/scratch/diffgemma.gturbo"
  else
    MODEL_DIR="model/diffgemma.gturbo"
  fi
fi

# Forward explicit installer flags directly to scripts/local_installer.py.
if [[ $# -gt 0 ]]; then
  exec "$PYTHON_BIN" "$SCRIPT_DIR/local_installer.py" "$@"
fi

# Default behavior with no args: verify existing .gturbo pack (built-in SHA-256 + TurboFieldfareRepack).
if [[ -d "$MODEL_DIR" && -f "$MODEL_DIR/manifest.json" ]]; then
  echo "==> Found .gturbo model pack at $MODEL_DIR"
  exec "$PYTHON_BIN" "$SCRIPT_DIR/local_installer.py" --verify-install --output "$MODEL_DIR"
fi

echo "No .gturbo pack found at $MODEL_DIR."
echo ""
"$PYTHON_BIN" "$SCRIPT_DIR/local_installer.py" --profile || true
echo ""
echo "To prepare a DiffusionGemma 26B-A4B .gturbo pack (~13.3 GiB on disk, ~5 GB peak RAM):"
echo "  1. Download official BF16 weights with Xet disabled on macOS (~50 GB temp disk):"
echo "     HF_HUB_DISABLE_XET=1 hf download google/diffusiongemma-26B-A4B-it --revision cd40195554d3cfcb56f34b9adfb66efc790ed5b6 --local-dir model/diffusiongemma-bf16"
echo "  2. Run resumable shard-by-shard repack (atomic .partial + SHA-256 verification):"
echo "     LOCAL_ENGINE=turbo-fieldfare DOWNLOAD_ARGS='--resume --hf-dir model/diffusiongemma-bf16 --template-gturbo <gemma4.gturbo> --output $MODEL_DIR' make download"
echo "  3. Or inspect migration from an existing diffgemma .dgq pack:"
echo "     $PYTHON_BIN scripts/local_installer.py --from-dgq model/diffgemma-26b-a4b-it-q4 --output $MODEL_DIR"
echo "  4. Clean up an interrupted staging directory at any time:"
echo "     LOCAL_ENGINE=turbo-fieldfare DOWNLOAD_ARGS='--discard-partial --output $MODEL_DIR' make download"
echo "  5. Start locally with: make local-up"
exit 1
