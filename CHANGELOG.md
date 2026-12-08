# Changelog

Versioning: `vMAJOR.MINOR.PATCH`. **Major:** breaking API or response changes. **Minor:** vLLM runtime or model
changes, new features. **Patch:** fixes. Releases are git tags (`make release VERSION=vX.Y.Z`); build the serving
image for a release in your own project with `make cloudrun-build`.

## v0.5.0 (2026-12-07)

Apple Silicon Metal 4 local engine (`LOCAL_ENGINE=turbo-fieldfare` & `LOCAL_ENGINE=auto`), unified macOS onboarding/installer, SWE System-1 policy suite, Python ADK/LangGraph safety guard, serving/client temperature-logprobs fixes, and Apache-2.0 `NOTICE` release packaging.

- **Apple Silicon SSD-streaming Metal 4 local engine, `LOCAL_ENGINE=auto` default, and KV prefix caching (`Makefile`, `scripts/turbo_fieldfare_server.py`, `scripts/detect_local_engine.sh`, `scripts/setup_turbo_fieldfare.sh`, `scripts/serve_turbo_fieldfare.sh`, `scripts/stop_turbo_fieldfare.sh`, `cmd/mcp.go`, `pkg/client/`, `.github/workflows/`).**
  Adds `LOCAL_ENGINE=turbo-fieldfare` built on `drumih/turbo-fieldfare` (Apache-2.0) via `ghchinoy/turbo-fieldfare` (`feat/diffusiongemma-probe`), enabling local DiffusionGemma 26B-A4B structured text decisions on 8 GB / 16 GB Macs (`slots=16`, ~2.5 GiB RAM) and 24–32 GB Macs (`slots=128`, ~11.5 GiB RAM). Defaults `LOCAL_ENGINE=auto` to `turbo-fieldfare` on macOS 26+ Apple Silicon when `TurboFieldfareDiffusionProbe` and a `.gturbo` pack are installed locally, falling back automatically to `diffgemma` on macOS 15, non-Darwin hosts, or fresh installs (preserving explicit `LOCAL_ENGINE=diffgemma|turbo-fieldfare` overrides and rejecting unknown values with exit code `2`). Ships a hardened HTTP/1.1 adapter with canonical `/v1/systemone` parity, native `CANVAS_STEP=64` and `DEFAULT_SEED_TOKEN="fixed"`, dynamic `/v1/models` ID discovery, single-prefix KV cache `diagnostics.timing.reused_tokens` telemetry (single-read `max` basis), and CI unit-test coverage.
- **Unified macOS onboarding profile, resumable `.gturbo` installer, and local status surfacing (`scripts/local_installer.py`, `scripts/download_turbo_fieldfare.sh`, `Makefile`, `cmd/mcp.go`).**
  Adds `make local-profile` and `scripts/local_installer.py` supporting `--profile`, `--verify-install` (built-in cryptographic SHA-256 manifest verification chaining into `TurboFieldfareRepack`), `--resume` / `--discard-partial` / `--download-hf` (`HF_HUB_DISABLE_XET=1`, atomic `.tmp`/`.partial` shard-by-shard BF16 repack), and non-destructive `--from-dgq` migration guidance. Enriches `make local-status`, `GET /api/status` (Decision Studio), and `get_health_and_gpu_status` MCP telemetry with active local engine and cache-slot (`slots=16|128`) details.
- **Eight SWE System-1 lifecycle policies, `tool_safety_gate` build-trap hardening, and chunking contract (`templates/swe/`, `templates/tool_safety_gate.json.tmpl`, `pkg/template/`, `docs/policies/templates.md`).**
  Adds eight P0 software-engineering `.json.tmpl` policies with companion `.examples.json` suites (`swe_issue_readiness`, `swe_model_router`, `agent_loop_detector`, `test_integrity_gate`, `agents_md_compliance`, `ci_failure_triage`, `pr_automerge_gate`, `dep_bump_risk`), adds untrusted-DATA prompt-injection guards to `swe_model_router` and `agent_loop_detector`, hardens `tool_safety_gate` against poisoned `Makefile` / `conftest.py` / `npm postinstall` build hooks, documents `4k`/`8k` caller-side diff and CI-log trimming budgets, and adds JSX-braces template rendering coverage.
- **Async-safe Google ADK, LangGraph, and Gemini CLI safety guard (`examples/python-adk-guard/`, `examples/agy-safety-gate/`).**
  Adds `examples/python-adk-guard/` (`adk_guard.py`, `test_adk_guard.py`, Gemini extension and hooks examples) integrating `dgem` `tool_safety_gate` with Google ADK, LangGraph, and Gemini CLI, and gates unescalated hesitation checks on both `action_hazard` and `intent_origin` across `adk_guard.py` and `examples/agy-safety-gate/dgem_gate.py`.
- **Serving keep-alive JSON guard, temperature-scaled logprobs composition, and Apache-2.0 `NOTICE` bundling (`deploy/cloudrun/server/structured_server.py`, `dgem.patch`, `pkg/client/temperature.go`, `pkg/permutation/`, `cmd/cascade_gemini.go`, `cmd/policy_temperature.go`, `NOTICE`, `.github/workflows/release.yml`, `docs/`, `docs-site/`).**
  Guards upstream keep-alive pool JSON decoding in `structured_server.py`, composes temperature scaling accurately from lossless per-question logprobs across `pkg/client`, `pkg/permutation`, and `cmd/cascade_gemini.go`, bundles third-party Apache-2.0 `NOTICE` attribution into release tarballs, and updates Apple Silicon deployment and Metal engine documentation across `docs/` and `docs-site/`.

## v0.4.4 (2026-11-21)

Serving-image (`deploy/cloudrun/`), gateway, `/v1/systemone` adapter, observability, Terraform, and documentation release.

- **Serving-image upstream HTTP/1.1 keep-alive pool and lossless per-question logprobs (`deploy/cloudrun/server/structured_server.py`, `dgem.patch`, `pkg/client/`, `.github/workflows/`).**
  Replaces per-request connections between `structured_server.py` and upstream `vLLM` with a shared bounded LIFO
  HTTP/1.1 keep-alive pool (`TCP_NODELAY`, `read_many` `n=1` fast path, and CI-wired concurrency tests) and wires
  lossless `diagnostics.questions[qid].logprobs` through `/v1/chat/completions`, `/v1/systemone`, and Go `pkg/client`
  `ApplyTemperature` so saturated probabilities remain exact under post-hoc temperature scaling.
- **Single-pass `/v1/systemone` prompt fidelity (`pkg/decisionindex/engine.go`).**
  For single-pass fitting requests (`FitsServingImage`), aligns the adapter prompt with the serving image's native
  `/v1/systemone` handler — preserving verbatim plain-text `state`, request `"questions"` and choice option order
  (`OptionOrderSource` unless `OptionOrderAlpha` is set), and caller-only instructions — while keeping the adapter
  response envelope (`evaluation_trace.server_ms`) and multi-pass/wide-option behavior unchanged.
- **Bounded parallel multi-pass `/v1/systemone` execution (`pkg/decisionindex/engine.go`, `cmd/serve.go`).**
  Executes independent multi-slot batches (`>8` questions), multiple wide questions (`>26` options), and wide-option
  Round-1 bracket batches (`>160` options) concurrently up to `EngineOptions.MaxConcurrency` (default `4`, with
  cancel-on-first-error and zero overhead for single-pass or `MaxConcurrency=1`), exposes `--systemone-max-concurrency`
  / `DGEM_SYSTEMONE_MAX_CONCURRENCY` on `dgem serve`, and records `dgem.systemone.server_ms` on gateway adapter spans.
- **Per-caller deterministic `seed_token="fixed"` (`cmd/serve.go`, `cmd/caller_log.go`, `pkg/decisionindex/engine.go`).**
  Adds `--seed-token-users` / `DGEM_SEED_TOKEN_USERS` to default unset `seed_token` to `"fixed"` for listed callers on
  `/v1/systemone` (both pass-through and adapter paths) and `/api/decide` (which also accepts JSON `"seed_token"`,
  `X-DGem-Seed-Token`, or `?seed_token=`), keeping the global default `"random"`, respecting explicit caller overrides,
  and logging `dgem.seed_token` on gateway spans.
- **OpenTelemetry OTLP/gRPC trace export migration (`cmd/otel.go`, `go.mod`, `deploy/terraform/`, `scripts/setup_cloudrun_iam.sh`).**
  Migrates gateway trace export off the deprecated `opentelemetry-operations-go/exporter/trace` module (scheduled for
  archival after January 1, 2027) to standard `otlptracegrpc` (`telemetry.googleapis.com:443` with Application Default
  Credentials and `x-goog-user-project`, honoring `OTEL_EXPORTER_OTLP_*` overrides, logging a non-fatal stderr warning
  on init failure, and filtering internal OTLP export spans). Enables `telemetry.googleapis.com` and binds
  `roles/telemetry.tracesWriter` alongside `roles/cloudtrace.agent` in Terraform and `scripts/setup_cloudrun_iam.sh`.
- **Declarative Terraform deployment modules and expanded Vertex GPU profiles (`deploy/terraform/`, `scripts/deploy_vertex_endpoint.sh`, `scripts/teardown_vertex_endpoint.sh`).**
  Adds declarative Terraform modules for Cloud Run GPU, Vertex AI, gateway, IAM, Secret Manager, and Artifact Registry;
  adds `VERTEX_PROFILE=h100` and `a100` (with automatic `EXTRA_ARGS="--kv-cache-dtype bfloat16"` for SM80), makes
  `ENFORCE_EAGER` overridable via environment (default unchanged: `1`), JSON-encodes non-empty `EXTRA_ARGS`, and
  requires explicit `VERTEX_ENDPOINT_NAME` or `VERTEX_PROFILE` on teardown.
- **Hardware sizing guide, fine-tuning & tuning docs, template fix, and CI/lint hygiene (`docs/`, `docs-site/`, `templates/`, `cmd/`, `pkg/`).**
  Adds `docs/deploy/hardware.md` (correcting RTX PRO 6000 VRAM to `~96 GB` across docs, covering NVFP4/FP8/BF16 across
  RTX PRO 6000, H100, A100, L4, `TP=1` scaling, and Cloud TPU status), documents *Eager vs CUDA graphs* in
  `docs/operate/latency-capacity.md` and corrects `observability.md`, adds developer fine-tuning and production tuning
  guides (`docs/policies/fine-tuning.md`, delimiter/shared-budget guidance), makes `agent_context_pruning` `'typical'`
  blocks unambiguous, resolves `staticcheck`/`unused` findings across `cmd/` and `pkg/decisionindex/`, and updates
  Astro (`7.4.7`), OpenTelemetry (`v1.47.0`), and KaTeX (`0.19.1`) dependencies alongside expanded CI gates.

## v0.4.3 (2026-11-10)

Serving-image (`deploy/cloudrun/`), gateway, CLI, MCP, and policy-template release.

- **Serving image `/ready` readiness probe and `POST` invoke probes (`deploy/cloudrun/server/structured_server.py`, `scripts/deploy_vertex_endpoint.sh`, `deploy/cloudrun/service.yaml`, `scripts/deploy_cloudrun_vllm.sh`, `scripts/matrix/net.py`, `cmd/serve.go`).**
  Adds `GET` and `POST` `/ready` (`/invoke/ready`) plus `/predict` `{"ready": true}` returning `503` (with the
  `_health_info()` JSON payload) until the live upstream `vLLM` `/health` route answers `200`, and `503` again if the
  upstream engine stops answering (even after `warmup_state.json` recorded an earlier ready state). `GET` and `POST`
  `/health` (`/invoke/health`) stay `200` unconditionally for cold-start telemetry (`phase`, `bytes_staged_gb`,
  `vllm_ready`, `warmed`), while Vertex `healthRoute` and Cloud Run `startupProbe` point at `/ready` so crash-looping
  deployments do not report healthy, and Vertex `/invoke` clients probe via `POST`.
- **Serving image self-warmup `X-DGem-Key` authentication (`deploy/cloudrun/entrypoint.sh`, `deploy/cloudrun/server/test_server_key.py`).**
  Startup self-warmup requests (`samples=1`, `samples=4`, and vision warmup) now attach the first entry of
  `DGEM_SERVER_KEY` as `X-DGem-Key` (and `API_KEY` as `Bearer`, targeting `SS_PORT`), preventing silent HTTP `401`
  warmup failures when service-key authentication is enabled and recording `warmed: false` in `warmup_state.json` if
  any warmup request fails.
- **Template example sidecars, render-all validation, and `dgem template render -d` (`pkg/template/`, `templates/`, `cmd/template.go`, `cmd/serve.go`).**
  Adds companion `<template>.examples.json` files (`typical`, `edge`, and `minimal` inputs plus unambiguous
  `expected_answers`) across all shipped `.json.tmpl` policies, `ValidateRenderedPayload` and
  `TestAllShippedTemplatesRenderAndValidate` schema/DAG/option-limit verification, `-d` / `--data` JSON variable file
  loading on `dgem template render`, and `.examples.json`-backed `examples` and `sample_vars` on `GET /api/templates`.
- **8-slot trajectory context pruning policy and Genkit knapsack example (`templates/agent_context_pruning.json.tmpl`, `examples/genkit-context-pruning/`, `cmd/serve.go`).**
  Adds a starter 8-slot context retention policy (`b0`..`b7` across `full`, `stub`, and `drop` with
  `layout: "document_first"` and `isolate: "auto"`) and a runnable Genkit Go `v1.14.0` example solving the
  Pareto-filtered Multiple-Choice Knapsack (`SelectContextPruningActions`) under `TokenBudget` and `Pinned` block
  constraints.
- **MCP local-only vision schema hints and `dgemgenkit` map allocation cleanup (`cmd/mcp_schema.go`, `cmd/mcp.go`, `examples/dgemgenkit/bridge.go`).**
  Clears unavailable `'vertex_first'` / `'vertex'` / `'cloudrun'` backend descriptions on `locate_bounding_boxes` and
  `locate_object` when running on a local-only server (`dgem mcp --local` / `dgem serve --local`), prepends an
  unavailability notice to vision tool descriptions while keeping `enum` omitted, and simplifies `mergeDependsOn` map
  initialization.
- **`agy-safety-gate` Stage-0 static pre-filter enabled by default (`examples/agy-safety-gate/`).**
  Enables deterministic Stage-0 regex fast-allow/deny rules (`--static-stage` / `DGEM_GATE_STATIC_STAGE=1`) by default
  with `--no-static-stage` (`DGEM_GATE_STATIC_STAGE=0`) opt-out for Stage-1-only measurement.

## v0.4.2 (2026-11-09)

Gateway, CLI, policy-template, and agent-integration release (`deploy/cloudrun/` serving container image is unchanged from `v0.4.0`).

- **SecOps & Responsible AI (RAI) `.json.tmpl` policies and Genkit Go `v1.14.0` examples (`templates/`, `examples/`, `cmd/serve.go`, `cmd/mcp.go`).**
  Adds seven executable decision policies with deterministic slot seeding (`"seed_token": "fixed"`, `"samples": 1`) — `templates/secops_rag_quarantine.json.tmpl` (4-tier `use`-vs-`mention` RAG prompt-injection posture), `templates/secops_iam_change_audit.json.tmpl` (IAM/RBAC/Terraform diff audit), `templates/rai/prompt_safety_guardrail.json.tmpl` (benign figurative/homonym context protection + jailbreak framing), `templates/rai/response_safety_grader.json.tmpl` (single-pass red-team grading), `templates/rai/custom_content_policy.json.tmpl` (configurable `R1`–`R5` moderation), `templates/rai/unbiased_context_qa.json.tmpl` (`cannot_be_determined` abstention), and `templates/rai/provenance_claim_check.json.tmpl` (C2PA Content Credentials verification) — along with `rai/` short-name resolution and Decision Studio / MCP sample variables. Extends `examples/dgemgenkit` with multi-stage conditional DAG execution (`depends_on` / `ask_if`, `Passes`, `Skipped`) and post-hoc `(T, \tau)` calibration helpers (`ApplyTemperature`, `RawHesitation`, `CalibratedProb`, `ExceedsThreshold`, `CalibratedHesitation`), adds standalone `examples/genkit-secops-triage/` and `examples/genkit-rai-guardrails/`, and adds `-preset secops_incident` and `-preset rai_redteam_grader` to `examples/genkit-bulk-synth/`.
- **Google Antigravity (`agy` CLI & Python SDK) `PreToolUse` safety gate (`examples/agy-safety-gate/`, `templates/tool_safety_gate.json.tmpl`, `cmd/serve.go`).**
  Adds a zero-dependency Python `PreToolUse` tool-call classifier (`dgem_gate.py`, `sdk_demo.py`, `hooks.example.json`) and 2-slot orthogonal policy (`action_hazard` + `intent_origin` with `"isolate": "all"`), `use`-vs-`mention` awareness, `<untrusted_data>` prompt-injection quarantine, Hesitation-gated (`< 16%`) Stage-2 Gemini escalation, fail-safe fallback to interactive `"ask"`, and methodological evaluation-scope guidance.
- **Genkit `EndpointConfig` and Cloud Run / local gateway script ergonomics (`examples/dgemgenkit/`, `scripts/`, `Makefile`).**
  Adds unified `dgemgenkit.EndpointConfig` (`DGEM_GATEWAY_URL`, `-gateway-url`, `-backend`, `-url`, `-model`) supporting both direct `POST /v1/systemone` gateway targets and in-process `/v1` adapters across all Genkit Go examples, configurable service/SA/VPC environment bindings in `scripts/setup_cloudrun_iam.sh`, automatic Private Google Access enablement for VPC egress in `scripts/deploy_cloudrun_vllm.sh`, `:latest` image tagging alongside commit-SHA tags in `scripts/build_cloudrun_image.sh`, and `make gateway-up` / `gateway-down` / `local-up` / `local-down` / `local-status` targets.
- **Gateway tracing and signed release contributor guidance (`AGENTS.md`).**
  Documents `dgem.gateway.proxy` child-span invariants, stale-while-revalidate `:rawPredict` health probing, and the SSH-signed annotated release tag workflow (`make release VERSION=vX.Y.Z`).

## v0.4.1 (2026-11-06)

- **Gateway `/v1/systemone` latency-tail instrumentation and connection pooling (`cmd/serve.go`, `cmd/root.go`).**
  `v1ProxyHandler` (`POST /v1/systemone` and `/v1/chat/completions`) now emits sequential child spans under
  `dgem.gateway.proxy` (`dgem.gateway.read_body`, `dgem.gateway.resolve_backend`, `dgem.gateway.prepare_body`,
  `dgem.gateway.auth_token`, `dgem.gpu.proxy_forward`, and `dgem.gateway.write_response`) with request/response byte
  counts, Vertex status probe telemetry (`dgem.vertex_status.cache_hit`, `dgem.vertex_status.source`), token cache
  hit/miss (`dgem.token.cache_hit`), and `httptrace` upstream connection reuse (`dgem.conn.reused`, `dgem.conn.was_idle`,
  `dgem.conn.idle_ms`). Upstream proxy calls now share a pooled `http.Transport` (`MaxIdleConns: 128`,
  `MaxIdleConnsPerHost: 64`, `IdleConnTimeout: 90s`) instead of `http.DefaultTransport` (`MaxIdleConnsPerHost: 2`).
- **Stale-while-revalidate Vertex endpoint status and `:rawPredict` fast health probe (`cmd/serve.go`).**
  `inspectVertexEndpointState` serves cached `deployed` status immediately within a 90s grace window after its 30s
  fresh TTL while refreshing asynchronously in the background (`stale_cache`), deduplicates concurrent refreshes per
  endpoint ID, extracts project/region directly from Vertex endpoint URLs before querying metadata, and probes fast
  data-plane `{"health": true}` on `:rawPredict` endpoints (sending `X-DGem-Key` when `DGEM_SERVER_KEY` is configured)
  before falling back to the Vertex `endpoints.get` control-plane API.
- **Prebuilt CLI release archives and `go install` version reporting (`.github/workflows/release.yml`, `cmd/version.go`).**
  Pushing a `v*.*.*` release tag now builds Decision Studio (`studio/dist`), cross-compiles static `CGO_ENABLED=0` `dgem`
  binaries for `linux/amd64`, `linux/arm64`, `darwin/amd64`, and `darwin/arm64` stamped with the release tag and commit
  revision, packages `dgem`, `templates/`, `LICENSE`, and `README.md` with `SHA256SUMS`, and attaches them to the
  GitHub Release (creating a draft release if needed). Module-mode `go install github.com/GoogleCloudPlatform/dgem@vX.Y.Z`
  builds also fall back to Go's embedded module `BuildInfo` version instead of reporting `"dev"`.
- **Interactive documentation landing page and `.github/CODEOWNERS` (`docs-site/src/pages/index.astro`, `docs-site/public/landing/`).**
  Adds an interactive GM3 documentation home page featuring a live slot-denoising simulator, Shannon hesitation lab,
  and copy-ready policy workbench, plus repository `.github/CODEOWNERS`.

## v0.4.0 (2026-11-03) — first public release

Earlier versions were developed internally; this is the first release in this repository.

- **Pre-gated prior fusion and co-denoised evidence slots (`pkg/decisionindex`, `dgem systemone serve`).**
  Questions on `/v1/systemone` accept optional `prior_logits` (log-linear Product-of-Experts fusion via
  `--prior-weight`, `--hesitation-gate`, and `--prior-gate-mode confident|hesitant|proportional|always`, preserving
  pre-fusion `raw_entropy` and `raw_normalized_entropy` for Stage 2 cascade gating) and `evidence_prompt` +
  `evidence_criteria` (co-denoising a companion `<question>_evidence` slot on the same diffusion canvas, plus
  `templates/multimodal/contact_sheet_verify.json.tmpl`).
- **Wide-option shortlist routing and cosine prior normalization (`pkg/decisionindex`, `dgem systemone serve`).**
  `--shortlist-topk` (`ShortlistFunc`, `PriorLogitsShortlist`, `LexicalOverlapShortlist`) resolves wide choice
  questions ($K > 26$) in a single forward pass over the top-$M$ options plus catch-all keys while preserving the
  shortlist's `normalized_entropy` when lifting probabilities to all $K$ options (falling back to 2-stage bracket
  tournaments when `prior_logits` is absent). `NormalizeCosinePriorLogits` converts bi-encoder cosine similarities
  into temperature-scaled log-softmax priors (`DefaultCosinePriorTemperature = 0.07`), and `--shortlist-contrastive`
  defaults to `false`.
- **Decision Models Practitioner Guide (`docs/practitioners-guide.md`).** End-to-end architectural guide covering
  Stage-1 restricted-softmax readout, normalized epistemic entropy ($\tilde{H}_m$), graduated production patterns,
  empirical anti-patterns, and deployment topology selection across Apple Silicon, Cloud Run GPU, and Vertex AI.
- **Genkit Go `v1.14.0` examples (`examples/`).** Runnable standalone module (`examples/go.mod`) bridging `.json.tmpl`
  decision policies to Genkit's `systemonex` (`POST /v1/systemone`) plugin (`examples/dgemgenkit/`), including
  hesitation-gated tool-approval interrupts (`examples/genkit-tool-approval/`) and two-stage `gemini-3.8-flash`
  synthesis + concurrent bulk `dgem` evaluation (`examples/genkit-bulk-synth/`).
- **Private (PSC) Vertex AI `:rawPredict` and single-route serving.** The serving image dispatches health
  (`{"health": true}`), `/v1/systemone` and OpenAI-shaped chat decisions on its single `/predict` and `/rawPredict`
  routes. The CLI, gateway, `dgem systemone serve`, regression matrix, synthetic probe and contract runner accept
  private PSC Vertex endpoint URLs (`http(s)://<ID>-<REGION>-<NUM>.prediction.p.vertexai.goog/v1/projects/.../endpoints/<ID>:rawPredict`,
  including plain HTTP on port 80 inside the VPC) and send every call to that single `:rawPredict` URL.
- **Experimental 52-option label sets (`az_aa`, `az_lower`).** The serving image (`DEFAULT_LABELS`, request `labels`)
  and `dgem systemone serve --labels` support `az_aa` (`A`–`Z` then `AA`–`AZ`) and `az_lower` (`A`–`Z` then `a`–`z`,
  requests of up to 10 questions) to read up to 52 choice options in one pass and bracket in 52-wide groups above that.
  Default `az` (`A`–`Z`, 26 options) is unchanged.
- **Bulk / batch decision recipes and guide.** `deploy/batch/` adds ready-to-run Cloud Run Jobs, Dataflow (`dgem_beam.py`)
  and fan-out workers (`batch_worker.py`, sending `X-DGem-Key` from `DGEM_SERVER_KEY` in remote mode), documented in
  [To batch or not to batch](docs/deploy/batch.md).
- **New policy template:** `templates/github_spam_triage.json.tmpl` (single-pass spam gate + 9-way category classification
  for GitHub issues, PRs and discussions).
- **Adapter server time telemetry:** `evaluation_trace.server_ms` sums `diagnostics.timing.total_ms` across passes; the
  matrix latency runner records server p90/p95/p99 alongside wall time.
- **`/v1/systemone`: per-caller pass-through for requests the serving image can answer as sent.**
  `--systemone-raw-users` / `DGEM_SYSTEMONE_RAW_USERS` (comma-separated verified identities, `*` for all; default
  none) forwards a listed caller's adapter-mode request unchanged when it has at most 8 questions, every choice and
  score has 2-26 options or levels, and types are literally `choice`/`noul`/`score` (`media` is converted to `images`).
  Other requests still use the adapter. Why: the adapter builds a different prompt (a text state wrapped as JSON,
  questions and options sorted, its own instructions) and response shape (no yes/no probabilities, sorted keys, no
  `model`/`usage`) than the serving image, which changed a client's small-turn answers when score questions were added
  to the adapter. The span log records `dgem.systemone.mode` (`passthrough` or `adapter`).
- **Serving image: optional service key (`X-DGem-Key`).** With `DGEM_SERVER_KEY` set (comma-separated to rotate),
  every `POST` needs a matching `X-DGem-Key` header; `GET /health` stays open. Unlike `API_KEY` it works on Vertex AI
  and Cloud Run, where `Authorization` carries the Google token. The `dgem` CLI, the gateway, `dgem systemone serve`,
  `scripts/matrix`, `probe.py`, `serving_speed.py` and `contract_diff.py` send the first entry of their own
  `DGEM_SERVER_KEY`; the gateway never forwards a caller's header. The Vertex AI, Cloud Run, gateway and probe deploy
  scripts set it from the Secret Manager secret `dgem-server-key` when it exists (`SERVER_KEY_SECRET` names another).
  Use it for any endpoint that more than your own services can reach, such as a Vertex AI dedicated endpoint
  ([Vertex AI](docs/deploy/vertex.md#1-prerequisites)).
- **Gateway: caller authentication.** `dgem serve --iap-audience` (`DGEM_IAP_AUDIENCE`) verifies the IAP JWT on every
  request (signature, audience, expiry) and takes the caller's identity from it, discarding identity headers sent by
  the client; `--api-keys` (`DGEM_GATEWAY_KEYS`, header `X-DGem-Api-Key`) serves self-hosted gateways without IAP.
  With either set, requests without valid credentials get 401, with the same body whatever is configured (the
  accepted methods are printed at startup). `GET /health` stays open and reports only liveness, the version and
  whether body logging is on. **Behaviour change:** it no longer lists `default_backend`, `upstream_url` or
  `vertex_url`; `GET /api/backend-config` reports them, the upstream URL as `cloudrun_url`.
  `deploy_cloudrun_gateway.sh` sets the Cloud Run IAP audience by default (`VERIFY_IAP=0` to skip). Callers set
  `DGEM_GATEWAY_KEY`: the CLI sends it only to the gateway in `DGEM_GATEWAY_URL` (same scheme, host and port) and
  `dgem mcp --remote` to its remote. No dgem client keeps `X-DGem-Api-Key` or `X-DGem-Key` on a redirect to another
  origin, and the gateway never forwards a caller's key upstream. Without either option the gateway warns at startup
  when it listens on a non-loopback address.
- **Image URLs are fetched by dgem, never by the serving image.** The gateway (`/api/decide`, MCP, `/api/locate`,
  `/v1/systemone` including `?raw=1`, and the `/v1/chat/completions` proxy) fetches http(s) image URLs with its
  public-address-only client and forwards data: URIs (unfetchable or non-image URLs: 422); the CLI fetches from the
  caller's network and does the same. **Behaviour change:** the serving image refuses http(s) image URLs with 400 by
  default (`DGEM_IMAGE_URLS=deny`; `allow` restores the old behaviour), because vLLM runs with network egress and a URL
  that passed the gateway's check could rebind or redirect to the metadata server or internal hosts.
- **Audio and video are refused with 400** by the serving image, the gateway and `dgem systemone serve` (`audio`,
  `video`, `input_audio`, `video_url` and similar fields or chat content parts), instead of being answered as if they
  were absent. Send video as sampled frames in `images` and audio as a transcript.
- **Requests the model server refuses are 4xx, not 500/502.** The serving image answers 422 (400 on the chat route)
  when vLLM refuses a request, such as an image it can't fetch or decode or a prompt over the context length; the
  gateway and `dgem systemone serve` pass such refusals on with the server's message. **Behaviour change:**
  `/api/decide` returns 422 instead of 502 for them and no longer retries them as cold starts; unreachable or failing
  servers stay 502. The gateway API reference documents the 400/401/422/502 meanings.
- **`/v1/systemone` adapter: score questions, one-option questions, `media`.**
  - `score` questions (`criteria` an array of levels) are read with the rest in batches of at most 8; answers follow
    the serving image's form (`score` = sum(i·p_i), probabilities keyed `"0"`..`"n-1"`, `legend`). Every answer now
    carries `confidence`.
  - A choice with one option or a score with one level is answered without a model call.
  - `media: [{mime_type, data}]` with `image/*` (data: URI or raw base64) is an alias for `images`; other types get 400.
  - **Behaviour change:** in adapter mode a body the adapter can't read (bad JSON, `questions` not an object, criteria
    of the wrong shape, unknown question type) gets 400 instead of silent pass-through; use `?raw=1` to send a body to
    the serving image unchanged. Score questions with more than 26 levels or repeated levels get 422.
- **Gateway logs say why a request failed, and who sent it.** Failed requests log the reason (`error`, up to 300
  characters) at WARNING (4xx) or ERROR (5xx) instead of INFO, on `/v1/systemone`, `/api/decide` and pass-through
  routes. The verified caller (`dgem.user`) is recorded on `/v1/systemone`, on `/mcp` (a new `dgem.gateway.mcp` span;
  tool arguments are never logged) and from the start of `/api/decide`. Adapter requests log their shape without
  content (question counts by type, max options, media entries, body size, forward passes). `/mcp` responses carry
  `X-Dgem-Trace-Id`.
- **Gateway: opt-in request/response body logging, off by default.** `DGEM_LOG_BODIES=responses|both` with a required
  `DGEM_LOG_BODIES_UNTIL` (RFC3339, at most 7 days ahead) and `DGEM_LOG_BODIES_USERS` (caller identities, or `*`),
  optional `DGEM_LOG_BODIES_SAMPLE`. Logs `/v1/systemone`, `/api/decide` and MCP `tools/call` bodies as
  `log_type: "dgem.bodies"` lines (96 KB cap per body; `data:` URIs and long base64 replaced by a digest, in JSON and
  non-JSON bodies; no headers or tokens). Invalid settings leave it off; the startup log shows the settings or why they
  were refused, and `/health` shows only `body_logging.enabled`. Setup, including a separate log bucket:
  [Observability](docs/operate/observability.md).
- **GCP tokens are cached only until they expire.** Access and ID tokens were cached for a flat 45 minutes, so an
  expired metadata-server token could be served: Vertex AI control-plane checks got 401 and a warm endpoint read as
  quiesced.
- **Gateway: `/v1/systemone` keeps images.** The adapter dropped the request's `images` and answered text-only with
  HTTP 200; it now sends them with every sub-request (batches and bracket rounds). Images must be data: URIs or
  public http(s) URLs (local paths are rejected with 400, in the gateway and in `dgem systemone serve`).
  `multipart/form-data` uploads failed with `400 invalid body` because the proxy forced `Content-Type:
  application/json`; it now forwards the caller's content type.
- **Gateway: `/v1/raw/chat/completions` removed (410 Gone).** dgem serves decisions; free-form generation had no
  callers. `/v1/chat/completions` on the gateway still makes decisions but is deprecated (`Deprecation` header); use
  `/api/decide` or `/v1/systemone`.
- **Serving image:**
  - Responses report `diagnostics.constrained`, which says how to read the per-question `entropy` and `label_mass`.
    With constrained reads (the default), `entropy` equals the entropy of the label probabilities and `label_mass` is
    always 1, so don't gate on it.
  - A read that needs more than 128 label tokens is refused with 422 instead of silently truncating vLLM's
    `logprob_token_ids`.
  - The vision tower is on by default (`DISABLE_MM=0`), as documented; set `DISABLE_MM=1` on an L4 with 32 GiB RAM.
  - `/v1/raw/chat/completions` answers `410 Gone`.
  - Experimental `seed_token: "random" | "fixed"` (per request, `DEFAULT_SEED_TOKEN`, or `--seed-token`): `fixed`
    seeds every answer position with the padding token instead of a seeded random token. Default `random` is unchanged.
- **Answers always carry an entropy.** The client fills each answer's `entropy` from its probabilities; the Studio
  could show 0% hesitation when the server didn't send one.
- **Opt-in normalized cascade gate.** `cascade_threshold_mode: "nats" | "normalized"` on `POST /api/decide` (or
  `X-DGem-Cascade-Threshold-Mode`), MCP and the Studio Batch Eval. `normalized` compares H / ln K (default
  threshold 0.16). The default stays `nats` (0.35). The two defaults are not equivalent operating points: 0.16
  normalized escalates more (31% vs 22% on a 341-decision test mix); fit the threshold on your own traffic.
- **SVG images are refused with a clear error** (CLI, gateway 400, `/v1/systemone`): the model server can't decode
  SVG and answered 502. Docs use new PNG fixtures (`fixtures/*.png`); the Studio picker offers raster formats only.
- **Templates keep the order of dict-form questions and options** (they were reordered randomly per call).
- **`dgem systemone serve`:** `--option-order alpha|source` (default `alpha`); server schema errors are passed on as
  422 with the Decision Index kit's marker instead of 500; the open `GET /health` reports only liveness and the version
  (the upstream URL and adapter settings remain in the startup log).
- **`bench-intents`:** kept intents above 26 go through another bracket round instead of a final the server rejects
  (full CLINC150).
- **Docs:** canvas size (128 rows as served, rounded to 16 per request), letter readout and the 26-option limit,
  stage scheduling, prompt-cache advice for `document_first`, and what constrained reads do.

- **Decision engine:** `dgem decide` compiles `.json.tmpl` decision policies into one-pass multi-question readouts
  (`boolean`, `choice`, `score`) with per-option probabilities, Shannon entropy and Hesitation %; conditional
  questions (`depends_on` / `ask_if`), per-policy `temperature`, and taxonomy-expansion suggestions.
- **Hesitation-gated cascade:** low-hesitation answers are returned directly; the rest go to a Stage 2 Gemini model
  (`gemini-3.8-flash` default, `gemini-3.5-flash-lite`) with a soft hint of dgem's answer by default
  (`stage2_prior: soft | full | none`).
- **Surfaces:** CLI, HTTP gateway (`dgem serve`: `/api/decide`, `/v1/systemone`, `/api/locate`), MCP server
  (`dgem mcp`, Streamable HTTP `/mcp`), and the embedded Decision Studio. Backend routing `vertex_first | vertex |
  cloudrun | local` with automatic failover.
- **Gateway hardening:** no CORS headers unless `--cors-origins` (`DGEM_CORS_ORIGINS`) lists exact origins (`*` is
  refused). Cross-site browser `POST`s and DNS-rebinding requests (a loopback connection carrying another `Host`) get
  `403`; `--allowed-hosts` (`DGEM_ALLOWED_HOSTS`) admits a reverse proxy on the same machine. Template names must be
  relative paths inside `--templates-dir`. The gateway fetches image URLs only from public addresses, checked when it
  connects and on every redirect; it does not read local image paths from requests, and an image URL that does not
  answer 2xx is an error. A per-request `vertex_url` is matched by project, region and endpoint ID, so another
  project's endpoint with the same ID no longer receives the gateway's token; regional
  `https://<REGION>-aiplatform.googleapis.com/...:rawPredict` URLs are accepted as well as dedicated endpoint hosts.
  The serving image sends `charset=utf-8` and `nosniff` on JSON responses.
- **Loopback bind by default:** `dgem serve` and `dgem systemone serve` listen on `127.0.0.1` unless `--host` says
  otherwise, so a laptop gateway is not reachable from the network by accident. On Cloud Run (`K_SERVICE`) and Vertex
  (`AIP_HTTP_PORT`) the default is `0.0.0.0`, and the gateway image and the serving entrypoint pass `--host 0.0.0.0`
  explicitly. To reach a gateway from another machine, pass `--host 0.0.0.0` and put it behind IAP/IAM.
- **Images:** approximate one-pass boxes, and guided locate (`dgem locate`, MCP `locate_object`): dgem answers
  presence and grid cell, then Gemini returns the box; optional SAM masks.
- **Serving image:** vLLM structured generation with the dgem server patch (`deploy/cloudrun/`): `document_first`
  prompt layout, yes/no isolation (`DEFAULT_ISOLATE=auto`), in-flight limiting, 8k context on RTX PRO 6000,
  idle-connection timeout. Deploy scripts for Vertex AI dedicated endpoints, Cloud Run GPU and GCE.
- **Evaluation:** `dgem bench-*` harnesses and the regression matrix (`scripts/bench_matrix.py`,
  `benchmarks/matrix/matrix_example.json`) to compare a candidate deployment with a baseline in one session.
