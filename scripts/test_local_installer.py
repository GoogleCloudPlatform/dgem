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
"""CPU-only unit tests for scripts/local_installer.py (profile, verify, resume, discard, from-dgq)."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import local_installer as li  # noqa: E402


def _make_valid_gturbo(root: Path) -> Path:
    (root / "packed_experts").mkdir(parents=True, exist_ok=True)
    f1 = root / "model_weights.bin"
    f2 = root / "packed_experts" / "layer_00.bin"
    f1.write_bytes(b"resident-weights-payload")
    f2.write_bytes(b"expert-layer-00-payload")
    manifest = {
        "modelID": li.DEFAULT_HF_REPO,
        "files": {
            "model_weights.bin": {
                "size": f1.stat().st_size,
                "sha256": hashlib.sha256(f1.read_bytes()).hexdigest(),
            },
            "packed_experts/layer_00.bin": {
                "size": f2.stat().st_size,
                "sha256": hashlib.sha256(f2.read_bytes()).hexdigest(),
            },
        },
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


class TestLocalInstaller(unittest.TestCase):
    def test_detect_profile_bimodal_slots_and_macos_versions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "tf-src"
            probe = src / ".build" / "release" / "TurboFieldfareDiffusionProbe"
            probe.parent.mkdir(parents=True)
            probe.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            probe.chmod(probe.stat().st_mode | stat.S_IXUSR)
            gturbo = _make_valid_gturbo(src / "scratch" / "diffgemma.gturbo")

            env_16gb = {
                "DGEM_OS_OVERRIDE": "Darwin",
                "DGEM_ARCH_OVERRIDE": "arm64",
                "DGEM_MACOS_VERSION_OVERRIDE": "26.7.3",
                "DGEM_RAM_GB_OVERRIDE": "16",
                "TURBO_FIELDFARE_SRC": str(src),
                "TURBO_FIELDFARE_MODEL_DIR": str(gturbo),
                "LOCAL_ENGINE": "auto",
            }
            with mock.patch.dict(os.environ, env_16gb, clear=True):
                prof16 = li.detect_profile()
            self.assertEqual(prof16["active_engine"], "turbo-fieldfare")
            self.assertEqual(prof16["slots"], 16)
            self.assertIsNone(prof16["slots_warning"])
            self.assertEqual(prof16["gturbo_manifest_files"], 2)

            env_32gb = dict(env_16gb, DGEM_RAM_GB_OVERRIDE="32")
            with mock.patch.dict(os.environ, env_32gb, clear=True):
                prof32 = li.detect_profile()
            self.assertEqual(prof32["active_engine"], "turbo-fieldfare")
            self.assertEqual(prof32["slots"], 128)

            # macOS 15 falls back to diffgemma cleanly.
            env_15 = dict(env_32gb, DGEM_MACOS_VERSION_OVERRIDE="15.6")
            with mock.patch.dict(os.environ, env_15, clear=True):
                prof15 = li.detect_profile()
            self.assertEqual(prof15["active_engine"], "diffgemma")
            self.assertEqual(prof15["recommended_engine"], "diffgemma")

            # LOCAL_SLOTS=64 emits thrashing warning.
            env_warn = dict(env_32gb, LOCAL_SLOTS="64")
            with mock.patch.dict(os.environ, env_warn, clear=True):
                prof_warn = li.detect_profile()
            self.assertEqual(prof_warn["slots"], 64)
            self.assertIsNotNone(prof_warn["slots_warning"])

    def test_verify_gturbo_manifest_pass_corrupt_empty_and_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gturbo = _make_valid_gturbo(Path(tmp) / "diffgemma.gturbo")
            ok, errs, count = li.verify_gturbo_manifest(gturbo)
            self.assertTrue(ok, errs)
            self.assertEqual(count, 2)

            # Corrupt one byte -> must fail SHA-256 verification.
            (gturbo / "model_weights.bin").write_bytes(b"resident-weights-CORRUPT")
            ok_bad, errs_bad, _ = li.verify_gturbo_manifest(gturbo)
            self.assertFalse(ok_bad)
            self.assertTrue(any("sha256 mismatch" in e for e in errs_bad))

            # Empty manifest.json -> must fail (never silently pass).
            empty_dir = Path(tmp) / "empty.gturbo"
            empty_dir.mkdir()
            (empty_dir / "manifest.json").write_text("{}", encoding="utf-8")
            ok_empty, errs_empty, _ = li.verify_gturbo_manifest(empty_dir)
            self.assertFalse(ok_empty)
            self.assertTrue(any("empty or missing" in e for e in errs_empty))

            # Path traversal entry -> rejected.
            trav_dir = Path(tmp) / "trav.gturbo"
            trav_dir.mkdir()
            (trav_dir / "manifest.json").write_text(
                json.dumps({"files": {"../escape.bin": {"size": 1, "sha256": "0" * 64}}}),
                encoding="utf-8",
            )
            ok_trav, errs_trav, _ = li.verify_gturbo_manifest(trav_dir)
            self.assertFalse(ok_trav)
            self.assertTrue(any("path traversal" in e for e in errs_trav))

    def test_discard_partial_preserves_verified_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = _make_valid_gturbo(Path(tmp) / "diffgemma.gturbo")
            pdir = li.partial_dir_for(out_dir)
            pdir.mkdir()
            li._save_partial_state(pdir, {"resident_done": True, "layers_done": [0, 1]})
            self.assertTrue(pdir.exists())

            rc = li.discard_partial(out_dir)
            self.assertEqual(rc, 0)
            self.assertFalse(pdir.exists())
            # Verified output directory remains completely untouched.
            ok, _, count = li.verify_gturbo_manifest(out_dir)
            self.assertTrue(ok)
            self.assertEqual(count, 2)

    def test_hf_download_enforces_disable_xet(self) -> None:
        cmd, env = li.build_hf_download_command(Path("/tmp/bf16"))
        self.assertEqual(env["HF_HUB_DISABLE_XET"], "1")
        self.assertIn(li.DEFAULT_HF_REPO, cmd)
        self.assertIn("--revision", cmd)
        self.assertIn(li.DEFAULT_HF_REVISION, cmd)

    def test_from_dgq_migration_helper(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dgq = Path(tmp) / "dgq"
            dgq.mkdir()
            # Missing model.dgq.bin -> error 1
            self.assertEqual(li.inspect_from_dgq(dgq, Path(tmp) / "out.gturbo"), 1)

            (dgq / "model.dgq.bin").write_bytes(b"dgq-stub")
            (dgq / "tokenizer.json").write_text("{}", encoding="utf-8")
            self.assertEqual(li.inspect_from_dgq(dgq, Path(tmp) / "out.gturbo"), 0)
            # Original .dgq file stays untouched.
            self.assertTrue((dgq / "model.dgq.bin").is_file())

    def test_verify_rejects_non_hex_sha_and_repack_preflight(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "badhex.gturbo"
            bad.mkdir()
            (bad / "model_weights.bin").write_bytes(b"abc")
            (bad / "manifest.json").write_text(
                json.dumps({"files": {"model_weights.bin": {"size": 3, "sha256": "z" * 64}}}),
                encoding="utf-8",
            )
            ok, errs, _ = li.verify_gturbo_manifest(bad)
            self.assertFalse(ok)
            self.assertTrue(any("missing/invalid sha256" in e for e in errs))

            # Pre-flight check rejects missing HF/template inputs cleanly before MLX import.
            out_dir = Path(tmp) / "out.gturbo"
            rc = li.repack_bf16_resumable(
                hf_dir=Path(tmp) / "missing-hf",
                template_gturbo=Path(tmp) / "missing-tpl",
                output_dir=out_dir,
                resume=True,
            )
            self.assertEqual(rc, 1)

            # Existing .partial without resume=True must fail safely instead of clobbering.
            li.partial_dir_for(out_dir).mkdir()
            rc_partial = li.repack_bf16_resumable(
                hf_dir=Path(tmp) / "missing-hf",
                template_gturbo=Path(tmp) / "missing-tpl",
                output_dir=out_dir,
                resume=False,
            )
            self.assertEqual(rc_partial, 1)

    def test_cli_verify_install_and_profile_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gturbo = _make_valid_gturbo(Path(tmp) / "diffgemma.gturbo")
            with mock.patch.dict(os.environ, {"TURBO_FIELDFARE_SRC": tmp}, clear=False), \
                 mock.patch.object(li, "find_repack_binary", return_value=None):
                rc = li.main(["--verify-install", "--output", str(gturbo)])
                self.assertEqual(rc, 0)

                rc_prof = li.main(["--profile", "--json", "--output", str(gturbo)])
                self.assertEqual(rc_prof, 0)


if __name__ == "__main__":
    unittest.main()
