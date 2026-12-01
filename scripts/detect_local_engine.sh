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
#   - "auto" (or empty) selects "turbo-fieldfare" on macOS 26+ Apple Silicon (arm64, Metal 4)
#     and falls back to "diffgemma" on macOS 15 or non-Darwin hosts.

set -euo pipefail

REQ="${LOCAL_ENGINE:-auto}"

case "$REQ" in
  turbo-fieldfare|diffgemma)
    echo "$REQ"
    exit 0
    ;;
  auto|"")
    OS_NAME="${DGEM_OS_OVERRIDE:-$(uname -s)}"
    ARCH_NAME="${DGEM_ARCH_OVERRIDE:-$(uname -m)}"
    if [[ "$OS_NAME" == "Darwin" && "$ARCH_NAME" == "arm64" ]]; then
      MACOS_VER="${DGEM_MACOS_VERSION_OVERRIDE:-$(sw_vers -productVersion 2>/dev/null || echo 0)}"
      MAJOR="${MACOS_VER%%.*}"
      if [[ "$MAJOR" =~ ^[0-9]+$ ]] && (( MAJOR >= 26 )); then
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
