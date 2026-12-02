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
# Resolves LOCAL_ENGINE (auto|turbo-fieldfare|diffgemma):
#   - Explicit "turbo-fieldfare" or "diffgemma" is honored verbatim.
#   - "auto" (or empty) selects "turbo-fieldfare" on macOS 26+ Apple Silicon (Metal 4)
#     ONLY when TurboFieldfareDiffusionProbe and a .gturbo pack are already present locally;
#     otherwise falls back safely to "diffgemma" so fresh quickstarts and existing diffgemma
#     installs continue to work seamlessly.

set -euo pipefail

REQ="${LOCAL_ENGINE:-auto}"

_turbo_fieldfare_installed() {
  if [[ -n "${DGEM_TURBO_READY_OVERRIDE:-}" ]]; then
    [[ "${DGEM_TURBO_READY_OVERRIDE}" == "1" ]]
    return
  fi

  local src_dir="${TURBO_FIELDFARE_SRC:-../turbo-fieldfare-dgem}"
  local probe_bin="${TURBO_FIELDFARE_BIN:-}"
  if [[ -z "$probe_bin" ]]; then
    if command -v TurboFieldfareDiffusionProbe >/dev/null 2>&1; then
      probe_bin="$(command -v TurboFieldfareDiffusionProbe)"
    elif [[ -x "$src_dir/.build/release/TurboFieldfareDiffusionProbe" ]]; then
      probe_bin="$src_dir/.build/release/TurboFieldfareDiffusionProbe"
    fi
  fi
  [[ -n "$probe_bin" && -x "$probe_bin" ]] || return 1

  local model_dir="${TURBO_FIELDFARE_MODEL_DIR:-}"
  if [[ -z "$model_dir" ]]; then
    if [[ -f "model/diffgemma.gturbo/manifest.json" ]]; then
      model_dir="model/diffgemma.gturbo"
    elif [[ -f "$src_dir/scratch/diffgemma.gturbo/manifest.json" ]]; then
      model_dir="$src_dir/scratch/diffgemma.gturbo"
    fi
  fi
  [[ -n "$model_dir" && -f "$model_dir/manifest.json" ]]
}

_is_apple_silicon() {
  local arch="${DGEM_ARCH_OVERRIDE:-$(uname -m)}"
  if [[ "$arch" == "arm64" ]]; then
    return 0
  fi
  # Under Rosetta 2, uname -m reports x86_64 while hw.optional.arm64 reports 1.
  if [[ -z "${DGEM_ARCH_OVERRIDE:-}" ]]; then
    local opt_arm64
    opt_arm64="$(sysctl -n hw.optional.arm64 2>/dev/null || echo 0)"
    [[ "$opt_arm64" == "1" ]] && return 0
  fi
  return 1
}

case "$REQ" in
  turbo-fieldfare|diffgemma)
    echo "$REQ"
    exit 0
    ;;
  auto|"")
    OS_NAME="${DGEM_OS_OVERRIDE:-$(uname -s)}"
    if [[ "$OS_NAME" == "Darwin" ]] && _is_apple_silicon; then
      MACOS_VER="${DGEM_MACOS_VERSION_OVERRIDE:-$(SYSTEM_VERSION_COMPAT=0 sw_vers -productVersion 2>/dev/null || echo 0)}"
      MAJOR="${MACOS_VER%%.*}"
      if [[ "$MAJOR" =~ ^[0-9]+$ ]] && (( 10#$MAJOR >= 26 )) && _turbo_fieldfare_installed; then
        echo "turbo-fieldfare"
        exit 0
      fi
    fi
    echo "diffgemma"
    exit 0
    ;;
  *)
    echo "Error: unsupported LOCAL_ENGINE='$REQ' (expected auto, turbo-fieldfare, or diffgemma)" >&2
    exit 2
    ;;
esac
