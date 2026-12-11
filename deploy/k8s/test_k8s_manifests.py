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

"""Hermetic structural, security, and overlay checks for deploy/k8s."""

import pathlib
import re
import subprocess
import unittest

try:
  import yaml  # type: ignore
except ImportError:  # pragma: no cover - CI test-matrix uses stdlib only
  yaml = None

K8S_DIR = pathlib.Path(__file__).resolve().parent
BASE_DIR = K8S_DIR / "base"
OVERLAYS_DIR = K8S_DIR / "overlays"
EXAMPLES_DIR = K8S_DIR / "examples"
SMOKE_SCRIPT = K8S_DIR / "smoke_test.sh"


def _split_yaml_docs(raw: str) -> list[str]:
  """Split a multi-document YAML stream on top-level `---` separators."""
  docs: list[str] = []
  current: list[str] = []
  for line in raw.splitlines():
    if line.strip() == "---":
      text = "\n".join(current).strip()
      if text:
        docs.append(text)
      current = []
      continue
    current.append(line)
  tail = "\n".join(current).strip()
  if tail:
    docs.append(tail)
  return docs


def _parse_kustomize_list(raw: str, section: str) -> list[str]:
  """Extract simple scalar/path entries under a top-level Kustomize list key."""
  lines = raw.splitlines()
  items: list[str] = []
  in_section = False
  for line in lines:
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
      continue
    if not line.startswith(" ") and not line.startswith("\t"):
      in_section = stripped == f"{section}:"
      continue
    if not in_section:
      continue
    match = re.match(r"^\s*-\s+(?:path:\s*)?([^\s#]+)\s*$", line)
    if match:
      items.append(match.group(1).strip("'\""))
  return items


class KubernetesManifestsValidationTest(unittest.TestCase):
  """Validate deploy/k8s Kustomize layout, security controls, and scripts."""

  def setUp(self) -> None:
    self.all_yaml_files = sorted(K8S_DIR.rglob("*.yaml"))
    self.assertGreaterEqual(len(self.all_yaml_files), 20)

  def test_all_yaml_files_have_valid_structure_and_no_tabs(self) -> None:
    for path in self.all_yaml_files:
      raw = path.read_text(encoding="utf-8")
      self.assertNotIn("\t", raw, f"YAML indentation uses tabs in {path}")
      docs = _split_yaml_docs(raw)
      self.assertGreaterEqual(len(docs), 1, f"empty YAML file: {path}")
      for idx, doc in enumerate(docs):
        self.assertRegex(
            doc,
            r"(?m)^apiVersion:\s+\S+",
            f"missing apiVersion in {path} doc #{idx}",
        )
        self.assertRegex(
            doc,
            r"(?m)^kind:\s+\S+",
            f"missing kind in {path} doc #{idx}",
        )
      if yaml is not None:
        parsed = list(yaml.safe_load_all(raw))
        self.assertTrue(
            all(isinstance(d, dict) for d in parsed if d is not None),
            f"PyYAML failed to parse mapping docs in {path}",
        )

  def test_kustomization_references_resolve_and_exclude_placeholder_secrets(
      self,
  ) -> None:
    base_kust = (BASE_DIR / "kustomization.yaml").read_text(encoding="utf-8")
    base_resources = _parse_kustomize_list(base_kust, "resources")
    self.assertGreaterEqual(len(base_resources), 10)
    self.assertNotIn(
        "secrets-example.yaml",
        base_resources,
        "placeholder secrets must not be applied automatically by base",
    )
    for rel in base_resources:
      target = (BASE_DIR / rel).resolve()
      self.assertTrue(
          target.is_file(), f"base kustomization references missing file: {rel}"
      )

    expected_overlays = {
        "baked-blackwell-nvfp4",
        "baked-hopper-fp8",
        "baked-ampere-bf16",
        "pvc-shared-weights",
    }
    found_overlays = {p.name for p in OVERLAYS_DIR.iterdir() if p.is_dir()}
    self.assertEqual(found_overlays, expected_overlays)

    for overlay_name in sorted(expected_overlays):
      overlay_dir = OVERLAYS_DIR / overlay_name
      kust_path = overlay_dir / "kustomization.yaml"
      self.assertTrue(kust_path.is_file(), f"missing {kust_path}")
      kust_raw = kust_path.read_text(encoding="utf-8")
      resources = _parse_kustomize_list(kust_raw, "resources")
      patches = _parse_kustomize_list(kust_raw, "patches")
      self.assertIn("../../base", resources, f"{overlay_name} must include base")
      self.assertGreaterEqual(
          len(patches), 2, f"{overlay_name} should patch ConfigMap & Deployment"
      )
      for rel in resources:
        self.assertTrue(
            (overlay_dir / rel).exists(),
            f"{overlay_name} references missing resource {rel}",
        )
      for rel in patches:
        patch_file = overlay_dir / rel
        self.assertTrue(
            patch_file.is_file(),
            f"{overlay_name} references missing patch {rel}",
        )
        # Keep each patch file single-document for universal Kustomize support.
        self.assertEqual(
            len(_split_yaml_docs(patch_file.read_text(encoding="utf-8"))),
            1,
            f"patch file must be single-document: {patch_file}",
        )

  def test_serving_deployment_probes_gpu_tp1_and_key_isolation(self) -> None:
    serving_dep = (BASE_DIR / "serving-deployment.yaml").read_text(
        encoding="utf-8"
    )
    serving_cm = (BASE_DIR / "configmap-serving.yaml").read_text(
        encoding="utf-8"
    )
    serving_svc = (BASE_DIR / "serving-service.yaml").read_text(
        encoding="utf-8"
    )

    self.assertIn('nvidia.com/gpu: "1"', serving_dep)
    self.assertIn('TENSOR_PARALLEL_SIZE: "1"', serving_cm)
    self.assertIn('DGEM_AIRGAP: "1"', serving_cm)
    self.assertIn('HF_HUB_OFFLINE: "1"', serving_cm)
    self.assertIn('TRANSFORMERS_OFFLINE: "1"', serving_cm)
    self.assertIn('VLLM_DO_NOT_TRACK: "1"', serving_cm)
    self.assertIn('DGEM_IMAGE_URLS: "deny"', serving_cm)
    self.assertIn("automountServiceAccountToken: false", serving_dep)
    self.assertIn("mountPath: /dev/shm", serving_dep)
    self.assertIn("medium: Memory", serving_dep)

    # Startup & readiness probes must hit /ready; liveness hits /health.
    self.assertRegex(
        serving_dep, r"startupProbe:\s*\n\s*httpGet:\s*\n\s*path: /ready"
    )
    self.assertRegex(
        serving_dep, r"readinessProbe:\s*\n\s*httpGet:\s*\n\s*path: /ready"
    )
    self.assertRegex(
        serving_dep, r"livenessProbe:\s*\n\s*httpGet:\s*\n\s*path: /health"
    )

    # Serving receives only DGEM_SERVER_KEY (never DGEM_GATEWAY_KEYS) on ClusterIP.
    self.assertIn("name: DGEM_SERVER_KEY", serving_dep)
    self.assertNotIn("DGEM_GATEWAY_KEYS", serving_dep)
    self.assertIn("type: ClusterIP", serving_svc)
    self.assertNotIn("containerPort: 8000", serving_dep)

  def test_gateway_deployment_restricted_pss_and_airgap_routing(self) -> None:
    gw_dep = (BASE_DIR / "gateway-deployment.yaml").read_text(encoding="utf-8")
    gw_cm = (BASE_DIR / "configmap-gateway.yaml").read_text(encoding="utf-8")

    # Kubernetes Restricted Pod Security Standard invariants.
    self.assertIn("automountServiceAccountToken: false", gw_dep)
    self.assertIn("runAsNonRoot: true", gw_dep)
    self.assertIn("runAsUser: 65532", gw_dep)
    self.assertIn("runAsGroup: 65532", gw_dep)
    self.assertIn("readOnlyRootFilesystem: true", gw_dep)
    self.assertIn("allowPrivilegeEscalation: false", gw_dep)
    self.assertIn("type: RuntimeDefault", gw_dep)
    self.assertIn("- ALL", gw_dep)
    self.assertIn("mountPath: /tmp", gw_dep)

    # Gateway routes strictly to in-cluster serving with cloud auth disabled.
    self.assertIn(
        'UPSTREAM_DGEMMA_URL: "http://dgem-serving.dgem.svc.cluster.local:8080/v1"',
        gw_cm,
    )
    self.assertIn('DGEM_DEFAULT_BACKEND: "cloudrun"', gw_cm)
    self.assertIn('DGEM_BACKENDS: "cloudrun"', gw_cm)
    self.assertIn('DGEM_GCP_AUTH: "0"', gw_cm)
    self.assertIn('DGEM_AIRGAP: "1"', gw_cm)
    self.assertIn('DGEM_IMAGE_URLS: "deny"', gw_cm)

    # Gateway references both isolated secrets (never hardcoded literals).
    self.assertIn("name: dgem-server-key", gw_dep)
    self.assertIn("name: dgem-gateway-keys", gw_dep)

  def test_zero_egress_network_policies_and_ha_resources(self) -> None:
    netpol = (BASE_DIR / "networkpolicy.yaml").read_text(encoding="utf-8")
    pdb = (BASE_DIR / "pdb.yaml").read_text(encoding="utf-8")
    hpa = (BASE_DIR / "hpa.yaml").read_text(encoding="utf-8")

    self.assertIn("name: dgem-default-deny", netpol)
    self.assertIn("name: dgem-serving-netpol", netpol)
    self.assertIn("name: dgem-gateway-netpol", netpol)
    # Serving pod must enforce strict zero-egress.
    self.assertIn("egress: []", netpol)
    # Gateway egress permits only serving:8080, DNS:53, and monitoring OTLP.
    self.assertIn("port: 8080", netpol)
    self.assertIn("port: 53", netpol)
    self.assertIn("port: 4317", netpol)

    self.assertIn("kind: PodDisruptionBudget", pdb)
    self.assertIn("name: dgem-gateway", pdb)
    self.assertIn("name: dgem-serving", pdb)
    self.assertIn("kind: HorizontalPodAutoscaler", hpa)
    self.assertIn("name: dgem-gateway", hpa)

  def test_gpu_and_pvc_overlay_contracts(self) -> None:
    bw_cm = (
        OVERLAYS_DIR / "baked-blackwell-nvfp4" / "patch-configmap.yaml"
    ).read_text(encoding="utf-8")
    bw_dep = (
        OVERLAYS_DIR / "baked-blackwell-nvfp4" / "patch-serving.yaml"
    ).read_text(encoding="utf-8")
    self.assertIn('ENFORCE_EAGER: "1"', bw_cm)
    self.assertIn("dgemma-weights-nvfp4:<TAG>", bw_dep)

    hopper_cm = (
        OVERLAYS_DIR / "baked-hopper-fp8" / "patch-configmap.yaml"
    ).read_text(encoding="utf-8")
    hopper_dep = (
        OVERLAYS_DIR / "baked-hopper-fp8" / "patch-serving.yaml"
    ).read_text(encoding="utf-8")
    self.assertIn('ENFORCE_EAGER: "0"', hopper_cm)
    self.assertIn("dgemma-weights-fp8:<TAG>", hopper_dep)
    self.assertIn("failureThreshold: 90", hopper_dep)

    ampere_cm = (
        OVERLAYS_DIR / "baked-ampere-bf16" / "patch-configmap.yaml"
    ).read_text(encoding="utf-8")
    ampere_dep = (
        OVERLAYS_DIR / "baked-ampere-bf16" / "patch-serving.yaml"
    ).read_text(encoding="utf-8")
    self.assertIn('KV_CACHE_DTYPE: "bfloat16"', ampere_cm)
    self.assertIn("dgemma-weights-bf16:<TAG>", ampere_dep)

    pvc_res = (OVERLAYS_DIR / "pvc-shared-weights" / "pvc.yaml").read_text(
        encoding="utf-8"
    )
    pvc_cm = (
        OVERLAYS_DIR / "pvc-shared-weights" / "patch-configmap.yaml"
    ).read_text(encoding="utf-8")
    pvc_dep = (
        OVERLAYS_DIR / "pvc-shared-weights" / "patch-serving.yaml"
    ).read_text(encoding="utf-8")
    self.assertIn("- ReadOnlyMany", pvc_res)
    self.assertIn('WEIGHTS_SOURCE: "pvc"', pvc_cm)
    self.assertIn('MODEL: "/mnt/weights"', pvc_cm)
    self.assertIn("dgemma:<TAG>", pvc_dep)
    self.assertIn("claimName: dgem-weights-pvc", pvc_dep)
    self.assertIn("readOnly: true", pvc_dep)

  def test_examples_and_placeholder_hygiene(self) -> None:
    envoy_ex = (EXAMPLES_DIR / "envoy-ext-authz-filter.yaml").read_text(
        encoding="utf-8"
    )
    obs_ex = (EXAMPLES_DIR / "prometheus-otel-observability.yaml").read_text(
        encoding="utf-8"
    )
    self.assertIn("failure_mode_allow: false", envoy_ex)
    self.assertIn("/api/decide/rai/prompt_safety_guardrail", envoy_ex)
    self.assertIn("X-DGem-Api-Key", envoy_ex)
    self.assertIn("kind: PrometheusRule", obs_ex)
    self.assertIn("spanmetrics", obs_ex)

    # Confirm placeholders (no leaked registries or hardcoded secrets).
    for path in self.all_yaml_files:
      raw = path.read_text(encoding="utf-8")
      self.assertNotIn("gcr.io/", raw, f"hardcoded registry in {path}")
      self.assertNotIn("pkg.dev/", raw, f"hardcoded registry in {path}")
      self.assertNotIn("hf_", raw, f"possible HF token literal in {path}")

  def test_smoke_script_syntax_and_dry_run(self) -> None:
    self.assertTrue(SMOKE_SCRIPT.is_file())
    syntax = subprocess.run(
        ["bash", "-n", str(SMOKE_SCRIPT)],
        capture_output=True,
        text=True,
        check=False,
    )
    self.assertEqual(syntax.returncode, 0, syntax.stderr)

    dry = subprocess.run(
        [
            "bash",
            str(SMOKE_SCRIPT),
            "--dry-run",
            "--namespace",
            "dgem-test",
            "--check-egress",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    self.assertEqual(dry.returncode, 0, dry.stderr)
    self.assertIn("DRY-RUN plan for namespace=dgem-test", dry.stdout)
    self.assertIn("/api/decide/rai/prompt_safety_guardrail", dry.stdout)
    self.assertIn("/v1/systemone", dry.stdout)
    self.assertIn("--check-egress=1", dry.stdout)


if __name__ == "__main__":
  unittest.main()
