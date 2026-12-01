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
#
# Local Apple Silicon HTTP adapter for TurboFieldfareDiffusionProbe, built on
# drumih/turbo-fieldfare (https://github.com/drumih/turbo-fieldfare, Apache-2.0).
"""Local HTTP server bridging dgem's :8080 structured-readout contract to TurboFieldfareDiffusionProbe.

Reuses prompt construction, canvas layout, isolation, DAG scheduling, and lossless
slot-logprob math directly from deploy/cloudrun/server/structured_server.py so
local Apple Silicon SSD-streaming decisions stay schema-identical to Cloud Run/Vertex.

Routes:
  GET  /health               Liveness + engine/slots metadata (no secrets)
  GET  /ready                200 when probe is warm, 503 while loading
  GET  /v1/models            OpenAI-compatible model listing (probed by dgem serve)
  POST /v1/chat/completions  dgem structured-readout chat route (answers + diagnostics)
  POST /v1/systemone         Direct {"schema": ..., "state": ...} structured-readout route
"""

from __future__ import annotations

import argparse
import base64
import hmac
import importlib.util
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
STRUCTURED_SERVER_PATH = REPO_ROOT / "deploy" / "cloudrun" / "server" / "structured_server.py"
DEFAULT_MODEL_ID = "turbo-fieldfare/diffusiongemma-26b-a4b-it"


def load_structured_server():
    """Import deploy/cloudrun/server/structured_server.py without modifying it."""
    sys.modules.setdefault("pybase64", base64)
    if "transformers" not in sys.modules:
        try:
            __import__("transformers")
        except ImportError:
            stub = types.ModuleType("transformers")
            stub.AutoTokenizer = None  # type: ignore[attr-defined]
            sys.modules["transformers"] = stub
    spec = importlib.util.spec_from_file_location(
        "dgem_structured_server", str(STRUCTURED_SERVER_PATH)
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {STRUCTURED_SERVER_PATH}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def recommend_expert_cache_slots(total_ram_bytes: int | None = None) -> int:
    """Select optimal bimodal expert-cache slot count for Apple Silicon RAM tier.

    Use slots=16 (~2.08 GiB) on 8-16 GiB Macs and slots=128 (~9.57 GiB) on >=24 GiB Macs.
    Intermediate values (32, 64) thrash on 256-token prefills without saving SSD reads.
    """
    if total_ram_bytes is None:
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
            total_ram_bytes = int(out)
        except Exception:  # noqa: BLE001
            return 16
    gib = total_ram_bytes / (1024 ** 3)
    return 128 if gib >= 22.0 else 16


def validate_slots_warning(slots: int) -> str | None:
    """Return an advisory warning if slots is in the thrashing middle band (32 or 64)."""
    if slots in (32, 64):
        return (
            f"Warning: --expert-cache-slots={slots} falls in the thrashing band; "
            "prefer 16 (8/16 GB Macs, ~2.1 GiB) or 128 (24/32 GB Macs, ~9.6 GiB)."
        )
    return None


class ProbeUnavailableError(RuntimeError):
    """Raised when TurboFieldfareDiffusionProbe is not yet warm or exited."""


class TurboFieldfareWorker:
    """Thread-safe manager for a persistent TurboFieldfareDiffusionProbe subprocess."""

    def __init__(
        self,
        probe_bin: str,
        model_dir: str,
        slots: int,
        chunk_tokens: int,
        max_context: int,
    ) -> None:
        self.probe_bin = probe_bin
        self.model_dir = model_dir
        self.slots = slots
        self.chunk_tokens = chunk_tokens
        self.max_context = max_context
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._ready = False
        self._req_seq = 0
        self._start_error: str | None = None

    @property
    def ready(self) -> bool:
        return self._ready and self._proc is not None and self._proc.poll() is None

    @property
    def start_error(self) -> str | None:
        return self._start_error

    def start(self) -> None:
        cmd = [
            self.probe_bin,
            "--model",
            self.model_dir,
            "--expert-cache-slots",
            str(self.slots),
            "--prefill-chunk-tokens",
            str(self.chunk_tokens),
            "--max-context",
            str(self.max_context),
        ]
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
        except OSError as exc:
            self._start_error = f"failed to launch {self.probe_bin}: {exc}"
            raise ProbeUnavailableError(self._start_error) from exc

        assert proc.stderr is not None
        banner_lines: list[str] = []
        while True:
            line = proc.stderr.readline()
            if not line:
                rc = proc.poll()
                self._start_error = (
                    f"probe exited before ready (rc={rc}): {''.join(banner_lines).strip()}"
                )
                raise ProbeUnavailableError(self._start_error)
            banner_lines.append(line)
            if "ready" in line.lower():
                break

        self._proc = proc
        self._ready = True

        # Drain any further stderr lines asynchronously so the probe pipe never blocks.
        def _drain_stderr() -> None:
            assert proc.stderr is not None
            for err_line in proc.stderr:
                sys.stderr.write(f"[turbo-fieldfare] {err_line}")
                sys.stderr.flush()

        threading.Thread(target=_drain_stderr, daemon=True).start()

    def read_canvas(
        self,
        prompt_tokens: list[int],
        canvas_tokens: list[int],
        mask_rows: list[int],
        candidate_token_ids: list[list[int]],
        top_k: int = 8,
    ) -> dict[str, Any]:
        with self._lock:
            if not self.ready or self._proc is None:
                raise ProbeUnavailableError(
                    self._start_error or "TurboFieldfareDiffusionProbe is not ready"
                )
            assert self._proc.stdin is not None and self._proc.stdout is not None
            self._req_seq += 1
            payload = {
                "id": f"req-{self._req_seq}",
                "prompt_tokens": prompt_tokens,
                "canvas_tokens": canvas_tokens,
                "mask_rows": mask_rows,
                "candidate_token_ids": candidate_token_ids,
                "top_k": top_k,
            }
            try:
                self._proc.stdin.write(json.dumps(payload) + "\n")
                self._proc.stdin.flush()
                line = self._proc.stdout.readline()
            except OSError as exc:
                self._ready = False
                raise ProbeUnavailableError(f"probe I/O failed: {exc}") from exc
            if not line:
                self._ready = False
                raise ProbeUnavailableError(
                    f"probe exited unexpectedly (rc={self._proc.poll()})"
                )
            resp = json.loads(line)
            return resp["readout"]

    def close(self) -> None:
        with self._lock:
            self._ready = False
            proc = self._proc
            self._proc = None
            if proc is not None and proc.poll() is None:
                try:
                    if proc.stdin is not None:
                        proc.stdin.close()
                except OSError:
                    pass
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)


def readout_slot_to_top_logprobs(
    slot_readout: dict[str, Any], label_ids: list[int]
) -> dict[int, float]:
    """Build structured_server.slot_distribution's `top` map from a DiffusionSlotReadout."""
    top: dict[int, float] = {}
    for item in slot_readout.get("topTokens") or []:
        tid = int(item["tokenID"])
        prob = float(item.get("prob", 0.0))
        lp = float(item["logprob"]) if "logprob" in item else math.log(max(prob, 1e-38))
        top[tid] = lp
    cand_ids = slot_readout.get("candidateTokenIDs") or label_ids
    cand_lps = slot_readout.get("candidateLogprobs") or []
    for tid, lp in zip(cand_ids, cand_lps):
        top[int(tid)] = float(lp)
    return top


class TurboFieldfareEngine:
    """Bridges structured_server.py decision orchestration onto a TurboFieldfareWorker."""

    def __init__(
        self,
        ss: Any,
        tokenizer: Any,
        worker: Any,
        model_id: str = DEFAULT_MODEL_ID,
        slots: int = 16,
        chunk_tokens: int = 256,
        top_k: int = 8,
    ) -> None:
        self.ss = ss
        self.tokenizer = tokenizer
        self.worker = worker
        self.model_id = model_id
        self.slots = slots
        self.chunk_tokens = chunk_tokens
        self.top_k = top_k
        self._decide_lock = threading.Lock()
        self._tls = threading.local()

        ss.ARGS = types.SimpleNamespace(model=model_id, constrained=False)
        # Match DiffusionGemma's native 64-token diffusion block (structured_server.py defaults
        # to CANVAS_STEP=16, which causes causal +1 shift collapse without vLLM self_conditioning)
        # and default omitted seed_token to "fixed" (PAD=0) for deterministic slot reads.
        ss.CANVAS_STEP = 64
        ss.DEFAULT_SEED_TOKEN = "fixed"
        ss.init_tokenizer(tokenizer)
        ss.one_read = self._one_read
        ss.one_read_continuation = self._one_read_continuation

    def _run_probe_read(
        self,
        schema: dict[str, Any],
        template: list[int],
        slots: list[dict[str, Any]],
        prompt_tokens: list[int],
        seed: int,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        canvas_tokens = self.ss.build_canvas(
            template, slots, seed, schema.get("seed_token", "fixed")
        )
        mask_rows = [int(s["pos"]) for s in slots]
        candidate_ids = [[int(x) for x in s["label_ids"]] for s in slots]
        readout = self.worker.read_canvas(
            prompt_tokens=prompt_tokens,
            canvas_tokens=canvas_tokens,
            mask_rows=mask_rows,
            candidate_token_ids=candidate_ids,
            top_k=self.top_k,
        )
        slot_readouts = readout.get("slots") or []
        if len(slot_readouts) != len(slots):
            raise RuntimeError(
                f"probe returned {len(slot_readouts)} slots, expected {len(slots)}"
            )
        out = []
        for s, ro in zip(slots, slot_readouts):
            top = readout_slot_to_top_logprobs(ro, s["label_ids"])
            out.append(self.ss.slot_distribution(top, s["label_ids"]))

        acc = getattr(self._tls, "timing_acc", None)
        if acc is not None:
            acc["prefill_ms"] += float(readout.get("prefillMs", 0.0))
            acc["denoise_ms"] += float(readout.get("denoiseMs", 0.0))
            acc["head_ms"] += float(readout.get("headMs", 0.0))
        return out, {"prompt_tokens": len(prompt_tokens)}

    def _one_read(
        self,
        schema: dict[str, Any],
        template: list[int],
        slots: list[dict[str, Any]],
        sys_text: str,
        state_content: Any,
        seed: int,
        prefix: list[int] | None = None,
        thinking: bool = False,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        if prefix is not None:
            return self._one_read_continuation(schema, template, slots, prefix, seed)
        if not isinstance(state_content, str):
            raise self.ss.SchemaError(
                "turbo-fieldfare local engine is text-only and does not accept image/audio/video state parts"
            )
        prompt_tokens = self.ss.chat_prompt_ids(sys_text, state_content, thinking=thinking)
        return self._run_probe_read(schema, template, slots, prompt_tokens, seed)

    def _one_read_continuation(
        self,
        schema: dict[str, Any],
        template: list[int],
        slots: list[dict[str, Any]],
        prompt_ids: list[int],
        seed: int,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        return self._run_probe_read(schema, template, slots, [int(t) for t in prompt_ids], seed)

    def decide(
        self, raw_schema: Any, state_content: Any, seed: int
    ) -> tuple[dict[str, Any], int]:
        if not isinstance(state_content, str):
            if isinstance(state_content, dict):
                state_content = json.dumps(state_content)
            else:
                raise self.ss.SchemaError(
                    "turbo-fieldfare local engine is text-only and does not support multimodal state arrays"
                )
        schema = self.ss.parse_schema(raw_schema)
        if schema.get("think", 0):
            raise self.ss.SchemaError(
                "turbo-fieldfare local engine does not support think > 0 (set think: 0)"
            )
        # Serialize around structured_server module globals and single probe process.
        with self._decide_lock:
            self._tls.timing_acc = {"prefill_ms": 0.0, "denoise_ms": 0.0, "head_ms": 0.0}
            try:
                body, rows = self.ss.decide(schema, state_content, seed)
            finally:
                acc = self._tls.timing_acc
                self._tls.timing_acc = None
        diag = body.setdefault("diagnostics", {})
        diag["engine"] = "turbo-fieldfare"
        timing = diag.setdefault("timing", {})
        timing["prefill_ms"] = round(acc["prefill_ms"], 3)
        timing["denoise_ms"] = round(acc["denoise_ms"], 3)
        timing["head_ms"] = round(acc["head_ms"], 3)
        timing["reused_tokens"] = 0
        if diag.get("prompt_tokens") is not None:
            timing["prompt_tokens"] = diag["prompt_tokens"]
        return body, rows


def _extract_chat_schema_and_state(req_body: dict[str, Any]) -> tuple[Any, Any, int]:
    """Extract (schema, state, seed) from an OpenAI /v1/chat/completions dgem payload."""
    msgs = req_body.get("messages")
    if not isinstance(msgs, list) or not msgs:
        raise ValueError("messages must be a non-empty list")
    sys_raw = None
    user_parts: list[Any] = []
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        content = m.get("content")
        if role == "system":
            sys_raw = content
        elif role == "user":
            user_parts.append(content)
    if sys_raw is None:
        raise ValueError("missing system message containing decision schema JSON")
    if isinstance(sys_raw, str):
        raw_schema = json.loads(sys_raw)
    elif isinstance(sys_raw, dict):
        raw_schema = sys_raw
    else:
        raise ValueError("system message must be a JSON schema string or object")
    if not user_parts:
        state_content: Any = ""
    elif len(user_parts) == 1:
        state_content = user_parts[0]
    else:
        if all(isinstance(p, str) for p in user_parts):
            state_content = "\n\n".join(user_parts)
        else:
            state_content = user_parts
    seed = int(req_body.get("seed") or 42)
    return raw_schema, state_content, seed


def make_handler(engine: TurboFieldfareEngine):
    """Create an HTTP request handler bound to `engine`."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[turbo-fieldfare-http] {self.address_string()} - {fmt % args}\n")
            sys.stderr.flush()

        def _send_json(self, status: int, obj: Any) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _check_server_key(self) -> bool:
            raw_keys = os.environ.get("DGEM_SERVER_KEY", "")
            keys = [k.strip() for k in raw_keys.split(",") if k.strip()]
            if not keys:
                return True
            got = (self.headers.get("X-DGem-Key") or "").strip()
            if got and any(hmac.compare_digest(got, k) for k in keys):
                return True
            self._send_json(401, {"error": "unauthorized: invalid or missing X-DGem-Key"})
            return False

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "engine": "turbo-fieldfare",
                        "model": engine.model_id,
                        "slots": engine.slots,
                        "prefill_chunk_tokens": engine.chunk_tokens,
                        "ready": bool(engine.worker.ready),
                    },
                )
                return
            if path == "/ready":
                if engine.worker.ready:
                    self._send_json(200, {"ready": True, "engine": "turbo-fieldfare"})
                else:
                    self._send_json(503, {"ready": False, "engine": "turbo-fieldfare"})
                return
            if path in ("/v1/models", "/models"):
                if not engine.worker.ready:
                    self._send_json(503, {"error": "turbo-fieldfare probe is still loading"})
                    return
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": engine.model_id,
                                "object": "model",
                                "owned_by": "turbo-fieldfare",
                            }
                        ],
                    },
                )
                return
            self._send_json(404, {"error": f"unknown route: {path}"})

        def do_POST(self) -> None:  # noqa: N802
            if not self._check_server_key():
                return
            path = self.path.split("?", 1)[0]
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": "invalid Content-Length"})
                return
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req_body = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": f"invalid JSON body: {exc}"})
                return
            if not isinstance(req_body, dict):
                self._send_json(400, {"error": "request body must be a JSON object"})
                return

            if path == "/ready":
                if engine.worker.ready:
                    self._send_json(200, {"ready": True, "engine": "turbo-fieldfare"})
                else:
                    self._send_json(503, {"ready": False, "engine": "turbo-fieldfare"})
                return

            if path in ("/v1/chat/completions", "/chat/completions"):
                try:
                    raw_schema, state_content, seed = _extract_chat_schema_and_state(req_body)
                    body, rows = engine.decide(raw_schema, state_content, seed)
                except (ValueError, engine.ss.SchemaError) as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                except ProbeUnavailableError as exc:
                    self._send_json(503, {"error": str(exc)})
                    return
                except Exception as exc:  # noqa: BLE001
                    self._send_json(500, {"error": f"turbo-fieldfare error: {exc}"})
                    return
                prompt_tokens = body.get("diagnostics", {}).get("prompt_tokens") or 0
                resp = {
                    "id": f"chatcmpl-tf-{int(time.time() * 1000)}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": engine.model_id,
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(body),
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": rows,
                        "total_tokens": prompt_tokens + rows,
                    },
                }
                self._send_json(200, resp)
                return

            if path in ("/v1/systemone", "/systemone"):
                if "schema" not in req_body or "state" not in req_body:
                    self._send_json(422, {"error": "systemone request requires 'schema' and 'state'"})
                    return
                seed = int(req_body.get("seed") or 42)
                try:
                    body, _ = engine.decide(req_body["schema"], req_body["state"], seed)
                except (ValueError, engine.ss.SchemaError) as exc:
                    self._send_json(422, {"error": str(exc)})
                    return
                except ProbeUnavailableError as exc:
                    self._send_json(503, {"error": str(exc)})
                    return
                except Exception as exc:  # noqa: BLE001
                    self._send_json(500, {"error": f"turbo-fieldfare error: {exc}"})
                    return
                self._send_json(200, body)
                return

            self._send_json(404, {"error": f"unknown route: {path}"})

    return Handler


def parse_addr(addr: str) -> tuple[str, int]:
    host, _, port_str = addr.rpartition(":")
    if not host or not port_str:
        raise ValueError(f"invalid --addr {addr!r}; expected host:port (e.g. 127.0.0.1:8080)")
    return host, int(port_str)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Local HTTP adapter exposing TurboFieldfareDiffusionProbe on dgem's :8080 API."
    )
    ap.add_argument("--probe-bin", required=True, help="Path to TurboFieldfareDiffusionProbe binary")
    ap.add_argument("--model", required=True, help="Path to converted .gturbo model directory")
    ap.add_argument(
        "--tokenizer",
        default="",
        help="Path or HF repo for DiffusionGemma tokenizer (defaults to <model>/tokenizer if present)",
    )
    ap.add_argument("--addr", default="127.0.0.1:8080", help="Listen host:port (default 127.0.0.1:8080)")
    ap.add_argument(
        "--expert-cache-slots",
        type=int,
        default=0,
        help="Expert cache slots (0 = auto: 16 on <=16 GB Macs, 128 on >=24 GB Macs)",
    )
    ap.add_argument(
        "--prefill-chunk-tokens",
        type=int,
        default=256,
        help="Prefill chunk tokens (default 256)",
    )
    ap.add_argument(
        "--max-context",
        type=int,
        default=4096,
        help="Maximum prompt + canvas context tokens (default 4096)",
    )
    ap.add_argument(
        "--model-id",
        default=DEFAULT_MODEL_ID,
        help=f"Model ID reported in /v1/models and responses (default {DEFAULT_MODEL_ID})",
    )
    args = ap.parse_args(argv)

    slots = args.expert_cache_slots or recommend_expert_cache_slots()
    warn = validate_slots_warning(slots)
    if warn:
        sys.stderr.write(warn + "\n")
        sys.stderr.flush()

    from transformers import AutoTokenizer

    tok_path = args.tokenizer
    if not tok_path:
        bundled = Path(args.model) / "tokenizer"
        tok_path = str(bundled) if (bundled / "tokenizer.json").is_file() else args.model
    elif (Path(tok_path) / "tokenizer" / "tokenizer.json").is_file() and not (
        Path(tok_path) / "tokenizer.json"
    ).is_file():
        tok_path = str(Path(tok_path) / "tokenizer")

    ss = load_structured_server()
    tokenizer = AutoTokenizer.from_pretrained(tok_path)
    if not getattr(tokenizer, "chat_template", None):
        jinja_path = Path(tok_path) / "chat_template.jinja"
        if jinja_path.is_file():
            tokenizer.chat_template = jinja_path.read_text(encoding="utf-8")
    worker = TurboFieldfareWorker(
        probe_bin=args.probe_bin,
        model_dir=args.model,
        slots=slots,
        chunk_tokens=args.prefill_chunk_tokens,
        max_context=args.max_context,
    )
    engine = TurboFieldfareEngine(
        ss=ss,
        tokenizer=tokenizer,
        worker=worker,
        model_id=args.model_id,
        slots=slots,
        chunk_tokens=args.prefill_chunk_tokens,
    )

    host, port = parse_addr(args.addr)
    ThreadingHTTPServer.allow_reuse_address = True
    httpd = ThreadingHTTPServer((host, port), make_handler(engine))

    # Start the probe in the background so /health and /ready (503) answer immediately while loading.
    def _boot_worker() -> None:
        try:
            worker.start()
            sys.stderr.write(
                f"[turbo-fieldfare-http] probe ready (slots={slots}, chunk={args.prefill_chunk_tokens}, "
                f"max_context={args.max_context})\n"
            )
            sys.stderr.flush()
        except Exception as exc:  # noqa: BLE001
            sys.stderr.write(f"[turbo-fieldfare-http] FATAL probe start error: {exc}\n")
            sys.stderr.flush()

    threading.Thread(target=_boot_worker, daemon=True).start()

    def _shutdown(_signum: int, _frame: Any) -> None:
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    sys.stderr.write(
        f"[turbo-fieldfare-http] listening on http://{host}:{port} (model={args.model_id}, slots={slots})\n"
    )
    sys.stderr.flush()
    try:
        httpd.serve_forever()
    finally:
        worker.close()
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
