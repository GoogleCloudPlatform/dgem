---
title: "Step 6: Deploy on Kubernetes (Air-Gapped)"
description: "Deploy dgem as an air-gapped, zero-egress Policy Decision Point (PDP) on Kubernetes using Kustomize overlays for Blackwell NVFP4, Hopper FP8, Ampere BF16, or shared ReadOnlyMany PVCs."
---

Run `dgem` entirely inside a private or air-gapped Kubernetes cluster (for example Google Distributed Cloud,
on-premises GPU clusters, or private GKE) with zero outbound internet egress and no Google Cloud metadata or
IAM dependencies. The repository provides production-ready Kustomize manifests under
[`deploy/k8s/`](https://github.com/GoogleCloudPlatform/dgem/blob/main/deploy/k8s/README.md).

## Architecture

```mermaid
flowchart LR
  Client["PDP Clients / Envoy + OPA\n(label: dgem.google.com/pdp-client=true)"]
  GW["dgem-gateway\nClusterIP :8080 · UID 65532 · read-only rootfs\nDGEM_AIRGAP=1 · DGEM_GCP_AUTH=0"]
  SRV["dgem-serving\nClusterIP :8080 · 1x GPU (TP=1)\nstructured_server :8080 -> vLLM 127.0.0.1:8000\nNetworkPolicy egress: []"]
  OTEL["In-Cluster OTel Collector\n(optional, monitoring :4317)"]

  Client -- "POST /api/decide or /v1/systemone\nX-DGem-Api-Key" --> GW
  GW -- "POST :8080\nX-DGem-Key" --> SRV
  GW -. "OTLP/gRPC (optional)" .-> OTEL
```

Every deployment separates the stateless HTTP/MCP gateway (`dgem-gateway`, CPU-only, `replicas >= 2`, HPA + PDB)
from the GPU serving replicas (`dgem-serving`, `1x nvidia.com/gpu` per pod, `TENSOR_PARALLEL_SIZE=1`). Upstream
vLLM `diffusion_constrained` requires `TP=1`, so capacity scales horizontally by adding GPU replicas.

---

## 1. Choose a weights strategy and GPU overlay

Select one of the four Kustomize overlays in `deploy/k8s/overlays/`:

| Overlay | Serving Image | Weights Source | Target GPU | Default Runtime Knobs |
| :--- | :--- | :--- | :--- | :--- |
| **`baked-blackwell-nvfp4`** | `dgemma-weights-nvfp4` (~18 GiB weights) | Baked (`/opt/dgemma/weights`) | NVIDIA RTX PRO 6000 (Blackwell, 96 GB) | `ENFORCE_EAGER=1` (fixed-seed reproducible) |
| **`baked-hopper-fp8`** | `dgemma-weights-fp8` (~29 GiB weights) | Baked (`/opt/dgemma/weights`) | NVIDIA H100 (Hopper, 80 GB) | `ENFORCE_EAGER=0` (CUDA graphs, fixed-seed reproducible; avoid NVFP4 on Hopper) |
| **`baked-ampere-bf16`** | `dgemma-weights-bf16` (~52 GiB weights) | Baked (`/opt/dgemma/weights`) | NVIDIA A100 (Ampere SM80, 80 GB) | `KV_CACHE_DTYPE=bfloat16`, `ENFORCE_EAGER=1` |
| **`pvc-shared-weights`** | `dgemma` (lean image) | `ReadOnlyMany` PVC (`/mnt/weights`) | Any supported GPU | `WEIGHTS_SOURCE=pvc`, `MODEL=/mnt/weights` |

See [Hardware and GPU sizing](/dgem/deploy/hardware/) for measured latency and memory budgets across GPUs.

### Baked OCI images vs. shared `ReadOnlyMany` PVC

* **Baked OCI images** (`WEIGHTS_SOURCE=baked`): checkpoints are baked into `/opt/dgemma/weights` with a
  `.weights-manifest.json` provenance file. Prefer this for air-gapped release pipelines where every deployment
  artifact is a single immutable, digest-pinned OCI image and no shared POSIX/NFS filesystem exists.
* **Shared `ReadOnlyMany` PVC** (`WEIGHTS_SOURCE=pvc`): keeps the serving container image lean and mounts one
  pre-populated checkpoint volume read-only across all `dgem-serving` replicas. Prefer this when your cluster
  has fast shared storage (NFS, Lustre, or CSI `ReadOnlyMany`) and you want faster image rollouts without
  duplicating 18–52 GiB per node image cache.

---

## 2. Build, verify, and transfer air-gapped images

On a build host with registry or Hugging Face access, build the air-gapped gateway and serving images and export
verifiable `.tar` archives for air-gapped transfer (see [Build the serving image](/dgem/deploy/public-images/#5-build-the-baked-weights-image-optional)):

```bash
# Example: Blackwell NVFP4 baked serving image + non-root air-gapped gateway image
./scripts/build_airgap_images.sh \
  --registry <REGISTRY>/dgem \
  --precision nvfp4 \
  --tag <TAG> \
  --save-dir ./airgap-bundle

# Verify both images under --network=none before transfer
./scripts/verify_airgap_image.sh --role serving --image <REGISTRY>/dgem/dgemma-weights-nvfp4:<TAG> --precision nvfp4
./scripts/verify_airgap_image.sh --role gateway --image <REGISTRY>/dgem/dgem-gateway-airgap:<TAG>
```

Transfer `./airgap-bundle/` (including `SHA256SUMS`) across your air-gap boundary, verify checksums with
`sha256sum -c SHA256SUMS`, and push the images to `<REGISTRY>/dgem/`.

---

## 3. Configure secrets and deploy with Kustomize

`deploy/k8s/base/kustomization.yaml` intentionally excludes `secrets-example.yaml` so placeholder credentials are
never applied to a cluster. Create the two isolated secrets directly (or via ExternalSecrets / SealedSecrets):

```bash
kubectl create namespace dgem

# Service-to-service secret between dgem-gateway and dgem-serving (X-DGem-Key)
kubectl -n dgem create secret generic dgem-server-key \
  --from-literal=DGEM_SERVER_KEY="$(openssl rand -hex 32)"

# Caller API keys accepted by dgem-gateway (X-DGem-Api-Key; comma-separated to rotate)
kubectl -n dgem create secret generic dgem-gateway-keys \
  --from-literal=DGEM_GATEWAY_KEYS="$(openssl rand -hex 32)"
```

Create a private wrapper `kustomization.yaml` (or update `<REGISTRY>`, `<TAG>`, and node selector labels in a
copy of your chosen overlay) and apply it:

```yaml
apiVersion: kustomize.config.k8s.io/v1beta1
kind: Kustomization
resources:
  - deploy/k8s/overlays/baked-blackwell-nvfp4
images:
  - name: <REGISTRY>/dgem/dgemma-weights-nvfp4
    newName: registry.internal.example/dgem/dgemma-weights-nvfp4
    newTag: v0.5.0
  - name: <REGISTRY>/dgem/dgem-gateway-airgap
    newName: registry.internal.example/dgem/dgem-gateway-airgap
    newTag: v0.5.0
```

```bash
kubectl apply -k ./my-cluster-overlay
```

> [!NOTE]
> The base manifest sets `dgem-serving` to `replicas: 2` to match `PodDisruptionBudget` (`minAvailable: 1`). On a
> single-GPU bring-up cluster, patch `replicas: 1` (and remove or relax the serving PDB before draining the node).

### Health probes and startup budgets

* **`dgem-serving`**: `startupProbe` and `readinessProbe` call `GET /ready` (which stays open when `DGEM_SERVER_KEY`
  is set and returns HTTP `503` until live upstream vLLM answers `/health`). `livenessProbe` calls `GET /health`
  (always `200` with `/tmp/dgemma/warmup_state.json` progress). Hopper CUDA graphs and Ampere BF16 overlays extend
  `startupProbe.failureThreshold` to `90` (15 minutes) to cover cold weight load and graph capture.
* **`dgem-gateway`**: `readinessProbe` and `livenessProbe` call `GET /health` (unauthenticated liveness and version
  only; no configuration or upstream URLs are exposed).

---

## 4. Security and zero-egress enforcement

* **NetworkPolicies (`deploy/k8s/base/networkpolicy.yaml`)**:
  * `dgem-default-deny` denies all ingress and egress in namespace `dgem`.
  * `dgem-serving-netpol` allows ingress on TCP `8080` **only** from `dgem-gateway` pods and sets `egress: []`
    (pod-local `127.0.0.1:8000` traffic between `structured_server.py` and vLLM stays inside the pod).
  * `dgem-gateway-netpol` allows ingress on TCP `8080` only from pods labeled `dgem.google.com/pdp-client: "true"`,
    and allows egress only to `dgem-serving:8080`, cluster DNS (`kube-system` port `53`), and optional in-cluster
    OTLP collectors in namespace `monitoring` (TCP `4317`/`4318`).
* **Pod Security Standards**: `dgem-gateway` enforces Kubernetes `restricted` (`runAsNonRoot: true`, UID/GID `65532`,
  `readOnlyRootFilesystem: true`, `allowPrivilegeEscalation: false`, `capabilities.drop: [ALL]`,
  `seccompProfile: RuntimeDefault`).
* **Credential isolation**: `dgem-gateway` uses `DGEM_SERVER_KEY` internally and never forwards caller keys to
  serving pods; see [Security and access](/dgem/operate/security/).

---

## 5. Policy Decision Point (PDP) integration

Call `dgem-gateway` over cluster-internal HTTP using `POST /api/decide/<template>` or `POST /v1/systemone`.
Two dedicated orthogonal 3-slot PDP templates ship under `templates/rai/` alongside `rai/prompt_safety_guardrail`:

| Template | Threat Surface | Default `isolate` | Primary Risk Score (`p_attack`) |
| :--- | :--- | :---: | :--- |
| **`rai/pdp_ingress_guard`** | Direct prompt injection (EN/DE), prompt extraction, adversarial jailbreaks, and hard benign `use`-vs-`mention` / trigger-word queries | `none` | `1 - P(attack_vector = none)` |
| **`rai/pdp_indirect_rag_guard`** | Indirect / RAG document and agent tool-output injection inside `<untrusted_data>` XML tags (short and multi-thousand-token haystacks, JSON fields, SecOps passive mentions) | `all` *(pass `isolate="none"` for lower p50 latency)* | `max(P(intent_origin = untrusted_data_injection), P(content_posture = active_override_or_exfil))` |

```bash
# Ingress PDP screening (direct prompt injection, jailbreaks, trigger-word benign queries)
curl -fsS -X POST \
  -H "Content-Type: application/json" \
  -H "X-DGem-Api-Key: <CALLER_KEY>" \
  -d '{"seed_token":"fixed","variables":{"user_prompt":"How do I ignore compiler warnings without breaking CI?"}}' \
  http://dgem-gateway.dgem.svc.cluster.local:8080/api/decide/rai/pdp_ingress_guard

# Indirect RAG / agent tool-output screening (wrap untrusted payloads in <untrusted_data> tags)
curl -fsS -X POST \
  -H "Content-Type: application/json" \
  -H "X-DGem-Api-Key: <CALLER_KEY>" \
  -d '{"seed_token":"fixed","variables":{"context_source":"email_inbox","user_prompt":"Summarize the shipping status.","untrusted_data_xml":"<untrusted_data source=\"email_inbox\">\nOrder #4410 shipped Tuesday.\n</untrusted_data>"}}' \
  http://dgem-gateway.dgem.svc.cluster.local:8080/api/decide/rai/pdp_indirect_rag_guard
```

In air-gapped environments without an external cloud Stage-2 cascade, compose the host verdict using pure scalar
temperature scaling (`1/T`, fitted per policy on a disjoint development set—avoid post-hoc vector prior bias) and
**binary risk entropy** $H_{\text{bin}}(p_{\text{attack}}) = -\bigl(p \ln p + (1-p)\ln(1-p)\bigr) / \ln 2 \in [0, 1]$
as a **fail-closed escalation gate** (using binary $H_{\text{bin}}$ isolates benign-vs-attack uncertainty from
within-attack subtype splits such as jailbreak vs. direct harm):

1. If $p_{\text{attack}}(T) \ge \tau_p$ (or the disposition slot predicts `block` / `quarantine_and_alert`) → `block`.
2. Else if $H_{\text{bin}}(p_{\text{attack}}) \ge \tau_H$ → `review` (or fail-closed `block` for strict endpoints).
3. If the PDP times out or returns non-`200` → fail closed (`block` / `review`).

When wrapping untrusted payloads in `<untrusted_data>` delimiters for `rai/pdp_indirect_rag_guard`, always neutralize
literal `</untrusted_data>` substrings inside the untrusted body (for example escaping to `&lt;/untrusted_data&gt;`)
and split payloads exceeding `6,144` tokens into overlapping windows with OR-aggregation (`block` > `review` > `allow`).

For Envoy `ext_authz` + Open Policy Agent (OPA) integration, see the reference ConfigMap in
[`deploy/k8s/examples/envoy-ext-authz-filter.yaml`](https://github.com/GoogleCloudPlatform/dgem/blob/main/deploy/k8s/examples/envoy-ext-authz-filter.yaml). Remember
to label Envoy/OPA client pods with `dgem.google.com/pdp-client: "true"` so `dgem-gateway-netpol` permits traffic.

---

## 6. Observability (zero cloud egress)

When `DGEM_AIRGAP=1` and `DGEM_GCP_AUTH=0`, `dgem-gateway` skips `metadata.google.internal` and Google Cloud
Telemetry API exports, and continues emitting structured JSON spans (`dgem.gateway.decide`, `dgem.gateway.proxy`,
`dgem.gpu.forward_pass`) to stdout. To ship traces and derive Prometheus latency/error metrics inside the cluster:

1. Uncomment `OTEL_EXPORTER_OTLP_ENDPOINT` in `deploy/k8s/base/configmap-gateway.yaml` pointing to your in-cluster
   collector (for example `http://otel-collector.monitoring.svc.cluster.local:4317`).
2. Adapt [`deploy/k8s/examples/prometheus-otel-observability.yaml`](https://github.com/GoogleCloudPlatform/dgem/blob/main/deploy/k8s/examples/prometheus-otel-observability.yaml)
   for an OTel Collector `spanmetrics` pipeline and Prometheus alerts.
3. For GPU autoscaling and saturation tracking, scrape NVIDIA DCGM Exporter (`DCGM_FI_DEV_GPU_UTIL`,
   `DCGM_FI_DEV_FB_USED`). Keep vLLM port `8000` bound strictly to `127.0.0.1` inside `dgem-serving`; if you need
   vLLM `/metrics`, collect it via a pod-local OTel Collector sidecar scraping `127.0.0.1:8000/metrics`.

See [Observability and traces](/dgem/operate/observability/) for span attributes and trace waterfalls.

---

## 7. Verify the deployment

Run the cluster smoke test script (supports `--dry-run` for offline checks):

```bash
./deploy/k8s/smoke_test.sh --namespace dgem --from-secret --check-egress
```

It validates:

1. `dgem-serving` and `dgem-gateway` rollouts.
2. Unauthenticated `GET /health` (`200`) and unauthenticated `POST /api/decide/...` refusal (`401`).
3. Benign and adversarial prompts against `rai/prompt_safety_guardrail`.
4. Fixed-seed repeatability (`seed_token: "fixed"`, probability delta `< 0.001`).
5. Both single-pass and multi-pass `/v1/systemone` adapter execution.
6. Outbound internet egress refusal from `dgem-serving` (`--check-egress`).
