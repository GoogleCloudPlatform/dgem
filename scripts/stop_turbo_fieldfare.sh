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

set -euo pipefail

PID_FILE="turbo-fieldfare.pid"

if [[ -f "$PID_FILE" ]]; then
  PID="$(tr -d '[:space:]' < "$PID_FILE")"
  if [[ "$PID" =~ ^[0-9]+$ ]] && kill -0 "$PID" 2>/dev/null; then
    CMDLINE="$(ps -o command= -p "$PID" 2>/dev/null || true)"
    if [[ "$CMDLINE" == *"turbo_fieldfare_server.py"* ]]; then
      echo "==> Stopping turbo-fieldfare server (PID $PID)..."
      kill "$PID" || true
      sleep 1
      if kill -0 "$PID" 2>/dev/null; then
        echo "==> Force stopping PID $PID..."
        kill -9 "$PID" || true
      fi
    else
      echo "Warning: PID $PID in $PID_FILE does not look like turbo_fieldfare_server.py ($CMDLINE); skipping signal." >&2
    fi
  fi
  rm -f "$PID_FILE"
fi

if pgrep -f "python[0-9.]*[[:space:]].*scripts/turbo_fieldfare_server\.py([[:space:]]|$)" >/dev/null 2>&1; then
  echo "==> Killing remaining turbo_fieldfare_server.py instances..."
  pkill -f "python[0-9.]*[[:space:]].*scripts/turbo_fieldfare_server\.py([[:space:]]|$)" || true
fi

if pgrep -f "/TurboFieldfareDiffusionProbe([[:space:]]|$)" >/dev/null 2>&1; then
  echo "==> Killing remaining TurboFieldfareDiffusionProbe processes..."
  pkill -f "/TurboFieldfareDiffusionProbe([[:space:]]|$)" || true
fi

echo "==> turbo-fieldfare server stopped."
