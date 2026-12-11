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
"""Offline tests for air-gapped OCI serving & gateway images, entrypoint.sh, and build scripts.

  python3 -m unittest deploy/cloudrun/test_airgap_oci.py
"""

import json
import os
import re
import subprocess
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
ENTRYPOINT = os.path.join(HERE, "entrypoint.sh")
BUILD_SCRIPT = os.path.join(REPO_ROOT, "scripts", "build_airgap_images.sh")
VERIFY_SCRIPT = os.path.join(REPO_ROOT, "scripts", "verify_airgap_image.sh")


def _make_fake_weights(root, precision=None, include_shard=True):
    with open(os.path.join(root, "config.json"), "w") as f:
        json.dump({"model_type": "gemma4"}, f)
    if include_shard:
        with open(os.path.join(root, "model-00001-of-00001.safetensors"), "wb") as f:
            f.write(b"\x00" * 1024)
    if precision:
        with open(os.path.join(root, ".weights-manifest.json"), "w") as f:
            json.dump({"precision": precision, "total_gib": 18.2}, f)


def _run_entrypoint_dry_run(extra_env):
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": os.environ.get("HOME", "/tmp"),
        "DGEM_ENTRYPOINT_DRY_RUN": "1",
    }
    env.update(extra_env)
    return subprocess.run(
        ["bash", ENTRYPOINT],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )


def _parse_dry_run_json(stdout):
    idx = stdout.find("{")
    if idx < 0:
        raise AssertionError(f"Expected JSON object in stdout, got: {stdout!r}")
    return json.loads(stdout[idx:])


class EntrypointAirgapTest(unittest.TestCase):
    def test_baked_nvfp4_airgap_dry_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            _make_fake_weights(tmp, precision="nvfp4")
            res = _run_entrypoint_dry_run({
                "WEIGHTS_SOURCE": "baked",
                "MODEL": tmp,
                "ENFORCE_EAGER": "1",
            })
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            plan = _parse_dry_run_json(res.stdout)
            self.assertTrue(plan["airgap"])
            self.assertEqual(plan["weights_source"], "baked")
            self.assertEqual(plan["precision"], "nvfp4")
            self.assertEqual(plan["model"], tmp)
            self.assertEqual(plan["env"]["HF_HUB_OFFLINE"], "1")
            self.assertEqual(plan["env"]["TRANSFORMERS_OFFLINE"], "1")
            self.assertEqual(plan["env"]["VLLM_DO_NOT_TRACK"], "1")
            self.assertEqual(plan["env"]["DGEM_IMAGE_URLS"], "deny")
            self.assertIn("--enforce-eager", plan["vllm_cmd"])
            self.assertIn("--safetensors-load-strategy", plan["vllm_cmd"])

    def test_pvc_fp8_hopper_cuda_graphs(self):
        with tempfile.TemporaryDirectory() as tmp:
            _make_fake_weights(tmp, precision="fp8")
            res = _run_entrypoint_dry_run({
                "WEIGHTS_SOURCE": "pvc",
                "MODEL": tmp,
                "ENFORCE_EAGER": "0",
                "MAX_MODEL_LEN": "8192",
            })
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            plan = _parse_dry_run_json(res.stdout)
            self.assertTrue(plan["airgap"])
            self.assertEqual(plan["weights_source"], "pvc")
            self.assertEqual(plan["precision"], "fp8")
            self.assertFalse(plan["enforce_eager"])
            self.assertNotIn("--enforce-eager", plan["vllm_cmd"])
            self.assertIn("8192", plan["vllm_cmd"])

    def test_pvc_bf16_ampere_kv_cache_dtype(self):
        with tempfile.TemporaryDirectory() as tmp:
            _make_fake_weights(tmp, precision="bf16")
            res = _run_entrypoint_dry_run({
                "WEIGHTS_SOURCE": "pvc",
                "MODEL": tmp,
                "KV_CACHE_DTYPE": "bfloat16",
                "DTYPE": "bfloat16",
                "DISABLE_MM": "1",
            })
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            plan = _parse_dry_run_json(res.stdout)
            cmd = plan["vllm_cmd"]
            self.assertIn("--kv-cache-dtype", cmd)
            self.assertEqual(cmd[cmd.index("--kv-cache-dtype") + 1], "bfloat16")
            self.assertIn("--dtype", cmd)
            self.assertEqual(cmd[cmd.index("--dtype") + 1], "bfloat16")
            self.assertIn("--language-model-only", cmd)

    def test_pvc_missing_weights_fails_fast_without_download(self):
        with tempfile.TemporaryDirectory() as empty_dir:
            res = _run_entrypoint_dry_run({
                "WEIGHTS_SOURCE": "pvc",
                "MODEL": empty_dir,
            })
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("refusing outbound download", res.stderr)

    def test_pvc_missing_safetensors_shards_fails_fast(self):
        with tempfile.TemporaryDirectory() as tmp:
            _make_fake_weights(tmp, include_shard=False)
            res = _run_entrypoint_dry_run({
                "WEIGHTS_SOURCE": "pvc",
                "MODEL": tmp,
            })
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("WEIGHTS_SOURCE=pvc", res.stderr)

    def test_airgap_refuses_gcs_or_hf_fallback(self):
        with tempfile.TemporaryDirectory() as empty_dir:
            res = _run_entrypoint_dry_run({
                "DGEM_AIRGAP": "1",
                "MODEL": os.path.join(empty_dir, "nonexistent"),
                "DGEM_WEIGHTS_URI": "gs://example-bucket/dgemma",
            })
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("refusing outbound", res.stderr)

    def test_tensor_parallel_gt_1_fails_fast(self):
        with tempfile.TemporaryDirectory() as tmp:
            _make_fake_weights(tmp, precision="nvfp4")
            res = _run_entrypoint_dry_run({
                "WEIGHTS_SOURCE": "pvc",
                "MODEL": tmp,
                "TENSOR_PARALLEL_SIZE": "2",
            })
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("requires TP=1", res.stderr)

    def test_decision_index_role_port_routing(self):
        with tempfile.TemporaryDirectory() as tmp:
            _make_fake_weights(tmp, precision="nvfp4")
            res = _run_entrypoint_dry_run({
                "WEIGHTS_SOURCE": "pvc",
                "MODEL": tmp,
                "ROLE": "decision-index",
                "PORT": "8080",
            })
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            plan = _parse_dry_run_json(res.stdout)
            self.assertEqual(plan["role"], "decision-index")
            self.assertEqual(plan["port"], 8080)
            self.assertEqual(plan["ss_port"], 8081)


class DockerfileContractTest(unittest.TestCase):
    def _read(self, rel):
        with open(os.path.join(REPO_ROOT, rel)) as f:
            return f.read()

    def test_vllm_base_digest_pinned_and_aligned(self):
        lean = self._read("deploy/cloudrun/Dockerfile")
        raw = self._read("deploy/cloudrun/Dockerfile.vllm")
        m_lean = re.search(r"ARG BASE=([^\s]+@sha256:[0-9a-f]{64})", lean)
        m_raw = re.search(r"ARG BASE=([^\s]+@sha256:[0-9a-f]{64})", raw)
        self.assertIsNotNone(m_lean, "deploy/cloudrun/Dockerfile must pin BASE by sha256 digest")
        self.assertIsNotNone(m_raw, "deploy/cloudrun/Dockerfile.vllm must pin BASE by sha256 digest")
        self.assertEqual(m_lean.group(1), m_raw.group(1), "Dockerfile and Dockerfile.vllm must share pinned BASE digest")
        self.assertNotIn("vllm-openai:latest", raw)

    def test_dockerfile_weights_parameterized_and_offline(self):
        df = self._read("deploy/cloudrun/Dockerfile.weights")
        for token in (
            "ARG WEIGHTS_PRECISION=nvfp4",
            'ARG WEIGHTS_REPO=""',
            'ARG WEIGHTS_REV=""',
            "nvidia/diffusiongemma-26B-A4B-it-NVFP4",
            "RedHatAI/diffusiongemma-26B-A4B-it-FP8-dynamic",
            "google/diffusiongemma-26B-A4B-it",
            "--mount=type=secret,id=hf_token,required=false",
            "HF_HUB_OFFLINE=1",
            "TRANSFORMERS_OFFLINE=1",
            "VLLM_DO_NOT_TRACK=1",
            "DGEM_AIRGAP=1",
            "DGEM_IMAGE_URLS=deny",
            ".weights-manifest.json",
            "/ready",
        ):
            self.assertIn(token, df, f"Dockerfile.weights missing {token!r}")

    def test_cloudbuild_weights_supports_precision_substitutions(self):
        cb = self._read("deploy/cloudrun/cloudbuild-weights.yaml")
        for token in (
            "_PRECISION: nvfp4",
            "_WEIGHTS_REPO:",
            "_WEIGHTS_REV:",
            "WEIGHTS_PRECISION=${_PRECISION}",
            "diskSizeGb: 300",
        ):
            self.assertIn(token, cb)

    def test_gateway_dockerfile_nonroot_and_airgap_arg(self):
        gw = self._read("deploy/gateway/Dockerfile")
        for token in (
            "ARG DGEM_GCP_AUTH=1",
            "ARG DGEM_AIRGAP=0",
            "USER 65532:65532",
            "DGEM_IMAGE_URLS=deny",
            "HEALTHCHECK",
            "/health",
        ):
            self.assertIn(token, gw, f"deploy/gateway/Dockerfile missing {token!r}")


class AirgapScriptsDryRunTest(unittest.TestCase):
    def test_build_script_dry_run_presets(self):
        cases = [
            ("nvfp4", "nvidia/diffusiongemma-26B-A4B-it-NVFP4", "ENFORCE_EAGER_DEFAULT=1", ""),
            ("fp8", "RedHatAI/diffusiongemma-26B-A4B-it-FP8-dynamic", "ENFORCE_EAGER_DEFAULT=0", ""),
            ("bf16", "google/diffusiongemma-26B-A4B-it", "ENFORCE_EAGER_DEFAULT=1", "KV_CACHE_DTYPE_DEFAULT=bfloat16"),
        ]
        for prec, repo, eager_arg, kv_arg in cases:
            res = subprocess.run(
                [
                    "bash", BUILD_SCRIPT,
                    "--registry", "registry.example/dgem",
                    "--precision", prec,
                    "--tag", "v0.5.0",
                    "--save-dir", "/tmp/airgap-out",
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            self.assertIn(f"WEIGHTS_REPO={repo}", res.stdout)
            self.assertIn(eager_arg, res.stdout)
            if kv_arg:
                self.assertIn(kv_arg, res.stdout)
            self.assertIn("DGEM_GCP_AUTH=0", res.stdout)
            self.assertIn("DGEM_AIRGAP=1", res.stdout)
            self.assertIn("SHA256SUMS", res.stdout)

    def test_build_script_cloud_build_dry_run(self):
        res = subprocess.run(
            [
                "bash", BUILD_SCRIPT,
                "--cloud-build",
                "--project", "example-project",
                "--precision", "fp8",
                "--tag", "v0.5.0",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertIn("cloudbuild-weights.yaml", res.stdout)
        self.assertIn("_PRECISION=fp8", res.stdout)
        self.assertIn("deploy/gateway/cloudbuild.yaml", res.stdout)
        self.assertIn("_DGEM_GCP_AUTH=0", res.stdout)
        self.assertIn("_DGEM_AIRGAP=1", res.stdout)

    def test_build_script_rejects_invalid_precision(self):
        res = subprocess.run(
            ["bash", BUILD_SCRIPT, "--precision", "int2", "--dry-run"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("unsupported --precision", res.stderr)

    def test_verify_script_dry_run(self):
        for role in ("serving", "gateway"):
            res = subprocess.run(
                [
                    "bash", VERIFY_SCRIPT,
                    "--role", role,
                    "--image", f"registry.example/dgem/{role}:v0.5.0",
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            self.assertIn("--network=none", res.stdout)


if __name__ == "__main__":
    unittest.main()
