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
# Prerequisite check and build helper for the TurboFieldfare Apple Silicon local engine
# (based on drumih/turbo-fieldfare, https://github.com/drumih/turbo-fieldfare, Apache-2.0).

set -euo pipefail

echo "==> Checking prerequisites for TurboFieldfare local engine (Apple Silicon SSD-streaming Metal 4)..."

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "Error: turbo-fieldfare requires macOS 26+ on Apple Silicon."
  exit 1
fi

if [[ "$(uname -m)" != "arm64" ]]; then
  echo "Error: Apple Silicon (arm64) is required for Metal 4 acceleration."
  exit 1
fi

if ! command -v swift >/dev/null 2>&1; then
  echo "Error: swift toolchain not found. Install Xcode / Swift 6.2+ on macOS 26+."
  exit 1
fi
echo "  ✓ Swift: $(swift --version | head -n 1)"

PYTHON_BIN="${TURBO_FIELDFARE_PYTHON:-python3}"
if ! "$PYTHON_BIN" -c "import transformers" >/dev/null 2>&1; then
  echo "  ! Python ($PYTHON_BIN) does not have 'transformers' installed."
  echo "    Install transformers into an isolated venv and set TURBO_FIELDFARE_PYTHON=/path/to/venv/bin/python"
else
  echo "  ✓ Python tokenizer runtime: $PYTHON_BIN"
fi

SRC_DIR="${TURBO_FIELDFARE_SRC:-../turbo-fieldfare-dgem}"
if [[ -f "$SRC_DIR/Package.swift" ]]; then
  echo "==> Building TurboFieldfareDiffusionProbe (release) in $SRC_DIR..."
  swift build --package-path "$SRC_DIR" -c release --product TurboFieldfareDiffusionProbe
  echo "==> Built: $SRC_DIR/.build/release/TurboFieldfareDiffusionProbe"
else
  echo ""
  echo "TurboFieldfareDiffusionProbe source checkout not found at $SRC_DIR."
  echo "Clone or build the DiffusionGemma-enabled fork of drumih/turbo-fieldfare"
  echo "(https://github.com/drumih/turbo-fieldfare, Apache-2.0), then set:"
  echo "  export TURBO_FIELDFARE_SRC=/path/to/turbo-fieldfare-dgem"
  echo "  export TURBO_FIELDFARE_BIN=\$TURBO_FIELDFARE_SRC/.build/release/TurboFieldfareDiffusionProbe"
  exit 1
fi
