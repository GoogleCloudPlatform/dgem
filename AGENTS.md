# dgem contributor and agent guidelines

Guidance for people and coding agents changing this repository. User documentation is in `docs/`
(published at https://googlecloudplatform.github.io/dgem/).

## Source of truth
This repository (module `github.com/GoogleCloudPlatform/dgem`) is where dgem is developed, released and built.
Earlier development happened in a previous repository, which is frozen and will be archived. Open issues and pull
requests here. Changes from the previous repository are brought over as rewritten ports (module path
`github.com/GoogleCloudPlatform/dgem`); nothing is ported back. Don't port its move notice (README callout, docs
banner, issue-template redirect, `go.mod` `Deprecated` line).

## Layout
- `cmd/`: CLI, HTTP gateway (`dgem serve`), MCP server (`dgem mcp`), Stage 2 cascade, bench harnesses.
- `pkg/client`: client for the serving backends (Vertex AI `/invoke/*`, Cloud Run / vLLM, local Metal `diffgemma`).
- `pkg/template`, `templates/`: `.json.tmpl` decision policies (Policy-as-Template).
- `pkg/decisionindex`: `/v1/systemone` adapter engine. `pkg/permutation`: option-order tools.
- `studio/`: Decision Studio (Lit + Vite), embedded into the binary from `studio/dist` via `go:embed`.
- `examples/`: runnable Go integration examples (Genkit Go v1.14.0 tool-approval interrupts and bulk policy evaluation).
- `deploy/cloudrun/`: serving image (`Dockerfile`, `entrypoint.sh`, `server/structured_server.py`).
- `deploy/k8s/`: air-gapped Kubernetes Kustomize base, GPU/PVC overlays, NetworkPolicies, Envoy/OPA & OTel examples, `smoke_test.sh`, and manifest tests.
- `scripts/`: deploy, build, staging, monitoring and evaluation scripts; `scripts/bench_matrix.py` + `scripts/matrix/`.
- `docs/` (source) and `docs-site/` (Astro Starlight mirror).

## Build and test
```bash
make build                              # ./bin/dgem
go vet ./... && go test -p 2 -race ./... # unset DGEM_VERTEX_URL first if it is set in your shell
go -C examples vet ./... && go -C examples test ./...
python3 -m unittest scripts/matrix/test_matrix.py
python3 -m unittest deploy/cloudrun/server/test_server_key.py deploy/cloudrun/server/test_media_fields.py \
  deploy/cloudrun/server/test_upstream_errors.py deploy/cloudrun/server/test_upstream_keepalive_and_logprobs.py \
  deploy/cloudrun/server/test_predict_route.py deploy/cloudrun/server/test_ready_route.py \
  deploy/cloudrun/server/test_label_sets.py
python3 -m unittest deploy/k8s/test_k8s_manifests.py deploy/cloudrun/test_airgap_oci.py
bash -n deploy/k8s/smoke_test.sh
```
CI's `test-matrix` job runs **Python 3.12** with only `scripts/requirements-matrix.txt` (`pyarrow`), so offline deployment and manifest tests (`deploy/k8s/`, `deploy/cloudrun/test_airgap_oci.py`) must remain pure stdlib (with optional `yaml` fallback when PyYAML is available locally). On macOS, run Python serving tests with Python 3.12 rather than system Python 3.9.
After changing `studio/src/*`: `npm --prefix studio run build && go build -o bin/dgem .`, then
`rm -rf studio/dist/* && touch studio/dist/.gitkeep` before committing (build output is not tracked).

## Invariants
- **Four-surface parity.** A new decision option or post-processing pass in `dgem decide` (`cmd/decide.go`) is also
  exposed in `GatewayDecideRequest` / `GatewayDecideResponse` (`cmd/serve.go`), the MCP tool inputs (`cmd/mcp.go`),
  and the Studio (`studio/src/dgem-studio.ts`).
- **Tracing and upstream proxy.** Anything that triggers another model pass or a Stage 2 call runs in its own
  OpenTelemetry child span under `dgem.gateway.decide` (for example `dgem.cascade.gemini`, `dgem.taxonomy.expand`).
  `v1ProxyHandler` (`POST /v1/systemone` and `/v1/chat/completions`) emits sequential child spans under
  `dgem.gateway.proxy` (`dgem.gateway.read_body`, `dgem.gateway.resolve_backend`, `dgem.gateway.prepare_body`,
  `dgem.gateway.auth_token`, `dgem.gpu.proxy_forward`, `dgem.gateway.write_response`), shares the pooled
  `proxyHTTPClient` transport (never allocating per-request `http.Client`s), and keeps `inspectVertexEndpointState`
  refreshes non-blocking within its stale-while-revalidate grace window (probing fast data-plane `{"health": true}` on
  `:rawPredict` before falling back to `endpoints.get`). When verifying a gateway revision with Cloud Trace OTLP
  export enabled, confirm the gateway service account holds `roles/telemetry.tracesWriter` and check revision logs for
  zero OTLP exporter errors before shifting traffic.
- **Gateway callers and logs.** `callerAuthHandler` (`cmd/caller_auth.go`) is the only source of the caller identity
  (`dgem.user`); identity headers sent by clients are discarded. Gateway logs carry status, reason, caller and request
  shape, never request content: content goes only to the opt-in, time-limited body log (`cmd/body_log.go`), with
  media redacted. A new route or failure path records its status and reason with `failSpan`.
- **Unauthenticated replies reveal no configuration.** The gateway's 401 body is the same whatever is configured, and
  the open `GET /health` (on `dgem serve` and `dgem systemone serve`) reports liveness and version only (plus
  `body_logging.enabled` on the gateway). Authentication methods, the IAP audience, backends, upstream URLs and
  body-logging settings go to the startup log or to authenticated routes (`/api/backend-config`, `/api/status`).
- **Each credential goes only to its own service.** `X-DGem-Key` (`DGEM_SERVER_KEY`) goes to the serving image, and
  `X-DGem-Api-Key` (`DGEM_GATEWAY_KEY`) only to the gateway in `DGEM_GATEWAY_URL` (`client.GatewayKeyFor`) or to the
  `dgem mcp --remote` URL (`client.GatewayKeyForRemote`). HTTP clients that send either strip credentials on
  cross-origin redirects (`client.StripKeysOnCrossOriginRedirect` in Go, `_RedirectHandler` in `scripts/matrix/net.py`
  and `scripts/serving_speed.py`), and the gateway never forwards a caller's key.
- **Images reach the serving image as data: URIs.** The gateway and the CLI fetch http(s) image URLs themselves with
  the guarded client (public addresses only, checked on every connection and redirect); the serving image refuses
  URLs by default (`DGEM_IMAGE_URLS=deny`). Requests the model server refuses are 4xx (`decisionindex.ErrorStatus`),
  never 500/502.
- **Stage 2 models.** Only generally available Gemini models: `gemini-3.8-flash` (default) and
  `gemini-3.5-flash-lite`. `SanitizeCascadeModel` maps older or pre-GA names to these.
- **Backend telemetry stays separate.** Use `RecordVertexReadoutLatency` for Vertex AI, `RecordLocalReadoutLatency`
  for local `diffgemma`, and `MarkGPUWarm` only for Cloud Run, so backend status reports stay accurate.
- **MCP output schemas.** `StructuredDecisionResponse.UnmarshalJSON` initialises `Answers`,
  `Diagnostics.Questions` and `QuestionAnswer.Probabilities` to empty maps so MCP output validation never sees `null`.
- **Remote MCP proxy.** `runRemoteMCPProxy` handles each stdin request in its own goroutine with a mutex-guarded
  stdout writer, so long-lived streams never block other requests.
- **Choice limits.** The serving image maps `choice` options to letters `A`–`Z` by default (at most 26 options per
  question), or up to 52 options when an opt-in `labels` set (`az_aa` or `az_lower`) is requested. Use a slice,
  wide-option shortlist routing (`--shortlist-topk`), or two-stage routing for larger taxonomies (`pkg/decisionindex`
  brackets or shortlists them automatically).
- **`depends_on` / `ask_if`** split questions into two sequential reads; boolean answers are `"yes"`/`"no"`, so
  `ask_if` uses `["yes"]`. Leave them out when one read matters.
- **Samples.** Templates default to `samples: 1`; use `4` only where agreement matters, via
  `{{ default 1 .samples | toJson }}` so callers can override.
- **Question ids are part of the prompt.** Use neutral, descriptive ids; never ids that hint the answer should
  differ (`mirror`, `reverse`, `opposite`, `alt`). Avoid shared option letters across questions.
- **Uncertainty in the UI** is shown as Hesitation % (normalized entropy; <16% clear, 16–50% somewhat unsure,
  >50% very unsure) via `studio/src/hesitation.ts`. `cascade_threshold` is raw nats. Raw restricted-softmax
  probabilities are an uncertainty signal; call probabilities "calibrated" only when fitted per policy on held-out data.
  For multi-class guardrails where multiple positive/attack subtypes map to a single binary enforcement disposition
  (`block`/`quarantine`), host escalation should compute binary risk entropy `H_bin(p_attack)` over the aggregated
  positive-class probability rather than raw multi-class `H_norm_max` so within-attack subtype ambiguity does not
  degrade escalation AUROC. Label simulated numbers as illustrative.
- **Concurrent test handlers under `-race`.** Guard any shared slices or maps mutated inside `httptest.NewServer`
  handlers (`pkg/decisionindex`, `cmd`) with a `sync.Mutex`, since wide-option tournament brackets and multi-batch
  passes invoke upstream handlers concurrently under `go test -race`.

## Serving image
- `deploy/cloudrun/server/structured_server.py` is vLLM's upstream example (`structured_server.upstream.py`, kept
  byte-identical) plus `dgem.patch`. Edit `structured_server.py`, then run `scripts/regen_serving_patch.sh`: it
  regenerates the patch in GNU `diff -u` form and checks that it re-applies to the upstream file, as CI does (plain
  `diff -u` on macOS produces different hunks).
- Keep in the patch: `/health` merging `/tmp/dgemma/warmup_state.json`, `/ready` (`GET`/`POST` and `/predict`
  `{"ready": true}`, `503` until live upstream `/health` answers `200`), HTTP/1.1 keep-alive with listen backlog 256,
  `MAX_INFLIGHT`, `DEFAULT_SAMPLES`, `DEFAULT_LAYOUT` (default `document_first`), `DEFAULT_ISOLATE` (default `auto`),
  the `/predict` / `/rawPredict` aliases, the `X-DGem-Key` check, model-server 4xx answered as 422 (400 on the chat
  route), the audio/video refusal (400), and `DGEM_IMAGE_URLS` (default `deny`). Note that `/v1/chat/completions`
  parses user message content with `json.loads()`; any single-pass `pkg/decisionindex` formatting path targeting it
  must emit valid JSON (never raw plain text), and gateway smoke checks should exercise both single-pass and
  multi-pass `/v1/systemone` alongside `/api/decide` and `/mcp`.
- **Service key.** With `DGEM_SERVER_KEY` set (comma-separated to rotate), the serving image refuses every `POST`
  without a matching `X-DGem-Key` header; `GET /health` and `GET /ready` stay open. Callers send the first entry of their own
  `DGEM_SERVER_KEY`: `pkg/client`, the gateway proxy in `cmd/serve.go` (which never forwards a caller's header),
  `scripts/matrix/net.py` and `scripts/serving_speed.py` (also used by `probe.py` and `contract_diff.py`). A new
  caller of the serving image sends it too. The key is for services, never for people, and is never committed.
- **Air-gapped & Kubernetes invariants.** `vllm serve` binds strictly to pod-local `127.0.0.1:8000` — never expose port `8000` on Kubernetes Services or container ports so callers cannot bypass `X-DGem-Key` (scrape vLLM `/metrics` only via a pod-local sidecar). Non-loopback in-cluster gateways route via `UPSTREAM_DGEMMA_URL` with `DGEM_DEFAULT_BACKEND=cloudrun`, `DGEM_BACKENDS=cloudrun`, `DGEM_GCP_AUTH=0`, and `DGEM_AIRGAP=1` (`DGEM_LOCAL_URL` is restricted to loopback by `validateLocalBackendURL`). Keep `entrypoint.sh`'s `PYSTATE` heredoc signature (`2` argv + `DGEM_WARMUP_STATE_FILE`) compatible with `test_server_key.py`, and keep shell scripts macOS `/bin/bash` 3.2 safe (`${ARR[@]+"${ARR[@]}"}` for empty arrays under `set -u`).
- Validate a serving change by running the new image next to the current one and comparing them with
  `scripts/bench_matrix.py run --tier T1 --target current=<url> --target new=<url> --baseline current`
  (T2 with `--confirm` for vLLM upgrades). Results are judged against the noise measured in the same session.
- Build images into your own Artifact Registry (`make cloudrun-build`). No images are published from this repo yet.

## Docs
- Edit `docs/`, then copy to the site with `python3 scripts/docs_sync_page.py <page>`; check with
  `make docs-sync-check`, `python3 scripts/docs_link_check.py` and `pnpm --dir docs-site run build`.
- When moving a page, add a redirect in `docs-site/astro.config.mjs`; when adding a new page, register it in the
  `docs-site/astro.config.mjs` sidebar. Avoid renaming existing headings referenced by other pages
  (`docs_link_check.py` enforces anchor integrity).
- How-to pages use placeholders only: `<PROJECT>`, `<PROJECT_NUMBER>`, `<REGION>`, `<ENDPOINT_ID>`,
  `<CLOUD_RUN_URL>`, `<your-dgem-gateway>`. Never commit project IDs, endpoint IDs or internal hostnames.
- Keep the Studio glossary (`studio/src/components/dgem-concept-visualizer.ts`, `dgem-about-modal.ts`),
  `docs-site/public/visualizer.html` and `docs/glossary.md` consistent.
- Standalone Astro pages (`docs-site/src/pages/*.astro`) must never contain hardcoded `data-astro-cid-*` attributes
  from compiled output, must define every referenced CSS custom property in their loaded stylesheets, and must sync
  theme state with `localStorage['starlight-theme']`. Every `.json.tmpl` snippet in docs or interactive scripts must
  use `"id"` on `schema.questions` objects (matching `structured_server.py`) and exact CLI subcommands/flags
  (`dgem systemone serve`, `dgem decide -d`, `dgem locate --target --gemini-model`).

## Datasets
Record the source and licence of every evaluation dataset in `benchmarks/README.md`. Any committed dataset derived from
third-party material must live in `third_party/<dataset>/` alongside its `LICENSE` file. Prefer a pinned fetch script
(with SHA-256 verification) over committing third-party data.

## Hygiene
- Never commit `.env` files, tokens, keys, `*.log` files or receipts containing endpoint URLs
  (`scripts/redact_receipt.py` can redact them).
- Keep `README.md` and `docs/index.md` focused on product architecture and usage; rely on GitHub's native Contributors
  graph and `.github/CODEOWNERS` (referencing only existing paths on `main`) rather than manual contributor/role tables
  in prose.
- `make check-public` scans tracked files against a pattern file you provide (`DGEM_LEAK_PATTERNS_FILE`).
- Before running `make release VERSION=vX.Y.Z`, ensure your tracking upstream (`@{u}`) matches `main`, sign the
  annotated tag (`tag.gpgSign=true`, verified with `git tag -v vX.Y.Z`), and push `refs/tags/vX.Y.Z` to
  `GoogleCloudPlatform/dgem` (which triggers `.github/workflows/release.yml` to build Decision Studio and attach static
  CLI archives + `SHA256SUMS` to a draft GitHub Release).
- Tear down GPU resources you create for testing (`make gce-teardown`, `make vertex-teardown`,
  `make cloudrun-teardown`).
