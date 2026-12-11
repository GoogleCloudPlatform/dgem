# Air-Gapped Kubernetes Deployment (`deploy/k8s`)

Kustomize deployment package for running `dgem` (`dgem-serving` GPU backend + non-root `dgem-gateway`) in
air-gapped or zero-egress Kubernetes clusters (including Google Distributed Cloud, on-prem GPU clusters, and
private GKE clusters) as an inline Policy Decision Point (PDP).

For the full end-to-end walkthrough (building offline OCI bundles, importing into a private registry, and
configuring Envoy/OPA), see [`docs/deploy/kubernetes.md`](../../docs/deploy/kubernetes.md).

## Architecture

```text
  PDP Clients / Envoy + OPA (label: dgem.google.com/pdp-client=true)
          │  HTTP POST /api/decide/<template> or /v1/systemone
          │  Header: X-DGem-Api-Key (Secret: dgem-gateway-keys)
          ▼
  ┌──────────────────────────────────────────────────────────┐
  │  dgem-gateway (ClusterIP :8080, replicas >= 2, HPA, PDB) │
  │  UID 65532 · read-only rootfs · DGEM_AIRGAP=1            │
  │  DGEM_GCP_AUTH=0 · DGEM_IMAGE_URLS=deny                  │
  └──────────────────────────┬───────────────────────────────┘
                             │  HTTP :8080 (ClusterIP only)
                             │  Header: X-DGem-Key (Secret: dgem-server-key)
                             ▼
  ┌──────────────────────────────────────────────────────────┐
  │  dgem-serving (ClusterIP :8080, 1x GPU / TP=1 per pod)   │
  │  structured_server (:8080) -> vLLM (127.0.0.1:8000 only) │
  │  NetworkPolicy egress: [] (strict zero-egress)           │
  └──────────────────────────────────────────────────────────┘
```

## Choose an overlay

| Overlay | Serving Image | Weights Source | Target GPU | Key Serving Settings |
| :--- | :--- | :--- | :--- | :--- |
| [`overlays/baked-blackwell-nvfp4`](overlays/baked-blackwell-nvfp4) | `dgemma-weights-nvfp4` (~18 GiB weights) | Baked (`/opt/dgemma/weights`) | Blackwell (`RTX PRO 6000`) | `ENFORCE_EAGER=1` (fixed-seed reproducible) |
| [`overlays/baked-hopper-fp8`](overlays/baked-hopper-fp8) | `dgemma-weights-fp8` (~29 GiB weights) | Baked (`/opt/dgemma/weights`) | Hopper (`H100 80GB`) | `ENFORCE_EAGER=0` (CUDA graphs, fixed-seed reproducible) |
| [`overlays/baked-ampere-bf16`](overlays/baked-ampere-bf16) | `dgemma-weights-bf16` (~52 GiB weights) | Baked (`/opt/dgemma/weights`) | Ampere (`A100 80GB`) | `KV_CACHE_DTYPE=bfloat16`, `ENFORCE_EAGER=1` |
| [`overlays/pvc-shared-weights`](overlays/pvc-shared-weights) | `dgemma` (lean image) | `ReadOnlyMany` PVC (`/mnt/weights`) | Any supported GPU | `WEIGHTS_SOURCE=pvc`, `MODEL=/mnt/weights` |

### Baked OCI images vs. shared `ReadOnlyMany` PVC

* **Baked OCI images** (`WEIGHTS_SOURCE=baked`): self-contained immutable artifacts with `.weights-manifest.json`
  provenance and zero shared-storage dependencies. Prefer for immutable air-gapped release pipelines where nodes
  have fast registry pulls or pre-warmed containerd image caches.
* **Shared `ReadOnlyMany` PVC** (`WEIGHTS_SOURCE=pvc`): keeps serving container images lean and lets multiple
  `TP=1` replicas share one pre-staged checkpoint volume without duplicating 18–52 GiB across node disks. Prefer
  when your cluster provides fast NFS/Lustre/CSI `ReadOnlyMany` storage and rapid image rollouts matter.

## Quick start

1. **Build and transfer air-gapped OCI images** into your private registry using
   [`scripts/build_airgap_images.sh`](../../scripts/build_airgap_images.sh) and verify under `--network=none` with
   [`scripts/verify_airgap_image.sh`](../../scripts/verify_airgap_image.sh).
2. **Replace `<REGISTRY>` and `<TAG>`** (and `<RWX_OR_ROX_STORAGE_CLASS>` for the PVC overlay) in your chosen
   overlay or via a private wrapper `kustomization.yaml`.
3. **Create the namespace and secrets** (never commit real keys):

   ```bash
   kubectl create namespace dgem
   kubectl -n dgem create secret generic dgem-server-key \
     --from-literal=DGEM_SERVER_KEY="$(openssl rand -hex 32)"
   kubectl -n dgem create secret generic dgem-gateway-keys \
     --from-literal=DGEM_GATEWAY_KEYS="$(openssl rand -hex 32)"
   ```

4. **Apply the overlay:**

   ```bash
   kubectl apply -k deploy/k8s/overlays/baked-blackwell-nvfp4
   ```

5. **Run the cluster smoke test:**

   ```bash
   ./deploy/k8s/smoke_test.sh --namespace dgem --from-secret --check-egress
   ```

## Security & PDP guardrails

* **Separate credentials:** `dgem-server-key` (`X-DGem-Key`) authenticates gateway-to-serving traffic only;
  `dgem-gateway-keys` (`X-DGem-Api-Key`) authenticates external PDP callers to the gateway only. The gateway never
  forwards caller keys to serving pods.
* **Zero-egress NetworkPolicies:** `dgem-serving` has `egress: []` (pod-local `127.0.0.1` traffic to vLLM port
  `8000` stays inside the pod). `dgem-gateway` allows egress only to `dgem-serving:8080`, cluster DNS (`53`), and
  optional in-cluster OTLP (`monitoring` namespace TCP `4317`/`4318`).
* **Pod Security Standards:** `dgem-gateway` enforces the Kubernetes `restricted` standard (`runAsNonRoot: true`,
  UID/GID `65532`, `readOnlyRootFilesystem: true`, `allowPrivilegeEscalation: false`, `capabilities.drop: [ALL]`,
  `seccompProfile: RuntimeDefault`).
* **Fail-closed PDP integration:** See [`examples/envoy-ext-authz-filter.yaml`](examples/envoy-ext-authz-filter.yaml)
  for Envoy `ext_authz` + OPA Rego wiring that routes uncertain prompts ($H_{\text{norm}} \ge \tau_H$) or PDP
  errors to `review`/`block`.
* **Observability:** See [`examples/prometheus-otel-observability.yaml`](examples/prometheus-otel-observability.yaml)
  for an in-cluster OpenTelemetry Collector (`spanmetrics` -> Prometheus) and alert rules with zero cloud egress.

## Validation

Run the hermetic offline manifest & script tests locally (also executed in CI):

```bash
python3 -m unittest -v deploy/k8s/test_k8s_manifests.py
bash -n deploy/k8s/smoke_test.sh
```
