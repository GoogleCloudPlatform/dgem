#!/usr/bin/env python3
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
"""Unit tests for scripts/detect_local_engine.sh and Makefile LOCAL_ENGINE error propagation."""

from __future__ import annotations

import os
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = Path(__file__).resolve().parent / "detect_local_engine.sh"


class TestDetectLocalEngine(unittest.TestCase):
    def _run(self, **env_overrides: str) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        for key in (
            "LOCAL_ENGINE",
            "DGEM_OS_OVERRIDE",
            "DGEM_ARCH_OVERRIDE",
            "DGEM_MACOS_VERSION_OVERRIDE",
            "DGEM_TURBO_READY_OVERRIDE",
            "TURBO_FIELDFARE_SRC",
            "TURBO_FIELDFARE_BIN",
            "TURBO_FIELDFARE_MODEL_DIR",
        ):
            env.pop(key, None)
        env.update(env_overrides)
        return subprocess.run(
            ["bash", str(SCRIPT)],
            env=env,
            capture_output=True,
            text=True,
        )

    def test_auto_selects_turbo_fieldfare_on_macos_26_arm64_when_installed(self) -> None:
        for ver in ("26.0", "26.7.3", "27.1", "026.0"):
            proc = self._run(
                LOCAL_ENGINE="auto",
                DGEM_OS_OVERRIDE="Darwin",
                DGEM_ARCH_OVERRIDE="arm64",
                DGEM_MACOS_VERSION_OVERRIDE=ver,
                DGEM_TURBO_READY_OVERRIDE="1",
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(proc.stdout.strip(), "turbo-fieldfare")

    def test_auto_falls_back_to_diffgemma_when_turbo_not_installed(self) -> None:
        proc = self._run(
            LOCAL_ENGINE="auto",
            DGEM_OS_OVERRIDE="Darwin",
            DGEM_ARCH_OVERRIDE="arm64",
            DGEM_MACOS_VERSION_OVERRIDE="26.7.3",
            DGEM_TURBO_READY_OVERRIDE="0",
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), "diffgemma")

    def test_auto_falls_back_to_diffgemma_on_macos_15_octal_intel_or_linux(self) -> None:
        cases = [
            {"DGEM_OS_OVERRIDE": "Darwin", "DGEM_ARCH_OVERRIDE": "arm64", "DGEM_MACOS_VERSION_OVERRIDE": "15.6"},
            {"DGEM_OS_OVERRIDE": "Darwin", "DGEM_ARCH_OVERRIDE": "arm64", "DGEM_MACOS_VERSION_OVERRIDE": "08.0"},
            {"DGEM_OS_OVERRIDE": "Darwin", "DGEM_ARCH_OVERRIDE": "x86_64", "DGEM_MACOS_VERSION_OVERRIDE": "26.7.3"},
            {"DGEM_OS_OVERRIDE": "Linux", "DGEM_ARCH_OVERRIDE": "arm64", "DGEM_MACOS_VERSION_OVERRIDE": "26.7.3"},
        ]
        for overrides in cases:
            proc = self._run(
                LOCAL_ENGINE="auto",
                DGEM_TURBO_READY_OVERRIDE="1",
                **overrides,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(proc.stdout.strip(), "diffgemma")

    def test_explicit_overrides_always_win(self) -> None:
        proc = self._run(
            LOCAL_ENGINE="diffgemma",
            DGEM_OS_OVERRIDE="Darwin",
            DGEM_ARCH_OVERRIDE="arm64",
            DGEM_MACOS_VERSION_OVERRIDE="26.7.3",
            DGEM_TURBO_READY_OVERRIDE="1",
        )
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(proc.stdout.strip(), "diffgemma")

        proc2 = self._run(
            LOCAL_ENGINE="turbo-fieldfare",
            DGEM_OS_OVERRIDE="Darwin",
            DGEM_ARCH_OVERRIDE="arm64",
            DGEM_MACOS_VERSION_OVERRIDE="15.6",
            DGEM_TURBO_READY_OVERRIDE="0",
        )
        self.assertEqual(proc2.returncode, 0)
        self.assertEqual(proc2.stdout.strip(), "turbo-fieldfare")

    def test_invalid_engine_exits_2(self) -> None:
        proc = self._run(LOCAL_ENGINE="unknown-engine")
        self.assertEqual(proc.returncode, 2)
        self.assertIn("unsupported LOCAL_ENGINE", proc.stderr)

    def test_makefile_rejects_invalid_local_engine_with_nonzero_exit(self) -> None:
        proc = subprocess.run(
            ["make", "LOCAL_ENGINE=unknown-engine", "local-status"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("unsupported LOCAL_ENGINE", proc.stderr)

    def test_auto_real_path_detection_without_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src_dir = Path(tmp) / "tf-src"
            bin_dir = src_dir / ".build" / "release"
            model_dir = src_dir / "scratch" / "diffgemma.gturbo"
            bin_dir.mkdir(parents=True)
            model_dir.mkdir(parents=True)

            base_env = {
                "LOCAL_ENGINE": "auto",
                "DGEM_OS_OVERRIDE": "Darwin",
                "DGEM_ARCH_OVERRIDE": "arm64",
                "DGEM_MACOS_VERSION_OVERRIDE": "26.7.3",
                "TURBO_FIELDFARE_SRC": str(src_dir),
                "PATH": "/usr/bin:/bin",
            }
            # Neither probe binary nor manifest.json present -> diffgemma
            p_none = subprocess.run(
                ["bash", str(SCRIPT)],
                cwd=tmp,
                env=base_env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(p_none.returncode, 0, p_none.stderr)
            self.assertEqual(p_none.stdout.strip(), "diffgemma")

            # Probe binary present, manifest.json still missing -> diffgemma
            probe = bin_dir / "TurboFieldfareDiffusionProbe"
            probe.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            probe.chmod(probe.stat().st_mode | stat.S_IXUSR)
            p_bin_only = subprocess.run(
                ["bash", str(SCRIPT)],
                cwd=tmp,
                env=base_env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(p_bin_only.returncode, 0, p_bin_only.stderr)
            self.assertEqual(p_bin_only.stdout.strip(), "diffgemma")

            # Both probe binary and manifest.json present -> turbo-fieldfare
            (model_dir / "manifest.json").write_text("{}", encoding="utf-8")
            p_both = subprocess.run(
                ["bash", str(SCRIPT)],
                cwd=tmp,
                env=base_env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(p_both.returncode, 0, p_both.stderr)
            self.assertEqual(p_both.stdout.strip(), "turbo-fieldfare")


if __name__ == "__main__":
    unittest.main()
