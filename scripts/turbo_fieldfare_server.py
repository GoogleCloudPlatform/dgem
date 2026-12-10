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

Reuses prompt construction, canvas layout, isolation, DAG scheduling, JEV
/v1/systemone formatting, and lossless slot-logprob math directly from
deploy/cloudrun/server/structured_server.py.

Differences from Cloud Run/Vertex defaults:
  - Text-only (images, audio, and video inputs return HTTP 400).
  - Supports think == 0 and steps == 1 only (higher values return HTTP 4xx).
  - Sets CANVAS_STEP = 64 (native DiffusionGemma block) and defaults omitted
    seed_token to "fixed" unless DEFAULT_SEED_TOKEN is set in the environment.

Routes:
  GET  /health               Liveness + engine/slots metadata (no secrets)
  GET  /ready                200 when probe is warm, 503 while loading
  GET  /v1/models            OpenAI-compatible model listing (probed by dgem serve)
  POST /v1/chat/completions  dgem structured-readout chat route (answers + diagnostics)
  POST /v1/systemone         Canonical JEV {"state", "questions"} structured-readout route

Probe JSONL wire schema (TurboFieldfareDiffusionProbe, ghchinoy/turbo-fieldfare):
  Request:  {"id": str, "prompt_tokens": [int], "canvas_tokens": [int],
             "mask_rows": [int], "candidate_token_ids": [[int]], "top_k": int}
  Response: {"id": str, "readout": {"prefillMs": float, "denoiseMs": float,
             "headMs": float, "promptTokens": int, "reusedTokens": int,
             "canvasTokens": int, "slots": [{"row": int, "candidateTokenIDs": [int],
             "candidateLogprobs": [float], "topTokens": [{"tokenID": int, "prob": float}]}]}}
"""

from __future__ import annotations

import argparse
import base64
import hmac
import importlib
import importlib.util
import ipaddress
import json
import math
import os
import queue
import re
import signal
import socket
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
DEFAULT_TOKENIZER_BACKEND = "auto"
VALID_TOKENIZER_BACKENDS = ("auto", "tokenizers", "transformers")
DEFAULT_MAX_BODY_BYTES = 16 << 20
DEFAULT_HTTP_IDLE_TIMEOUT_S = 120.0
DEFAULT_MAX_INFLIGHT = 8
DEFAULT_INFLIGHT_WAIT_S = 30.0
DEFAULT_PROBE_READ_TIMEOUT_S = 120.0
DEFAULT_PROBE_START_TIMEOUT_S = 120.0
DEFAULT_RESTART_BACKOFF_S = 1.0
_DISCARD_CHUNK_BYTES = 1 << 16
_MISSING = object()

_READY_NEGATION_RE = re.compile(r"\b(?:not|never|before|until)[ \t]+ready\b|\bunready\b")
_READY_WORD_RE = re.compile(r"\bready\b")


def is_ready_line(line: str) -> bool:
    """Return True when a probe stderr line signals startup readiness."""
    normalized = line.strip().lower()
    if not normalized:
        return False
    if _READY_NEGATION_RE.search(normalized):
        return False
    return _READY_WORD_RE.search(normalized) is not None


def _parse_float_env(name: str, default: float) -> float:
    raw_value = os.environ.get(name)
    if raw_value is None or not raw_value.strip():
        return default
    try:
        parsed = float(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw_value!r}") from exc
    if not math.isfinite(parsed) or parsed < 0:
        raise ValueError(f"{name} must be finite and >= 0, got {raw_value!r}")
    return parsed


def _parse_int_env(name: str, default: int) -> int:
    raw_value = os.environ.get(name)
    if raw_value is None or not raw_value.strip():
        return default
    try:
        parsed = int(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw_value!r}") from exc
    if parsed < 0:
        raise ValueError(f"{name} must be >= 0, got {raw_value!r}")
    return parsed


def configured_server_keys() -> list[str]:
    """Return configured non-empty X-DGem-Key values from DGEM_SERVER_KEY."""
    raw_keys = os.environ.get("DGEM_SERVER_KEY", "")
    return [key.strip() for key in raw_keys.split(",") if key.strip()]


def is_loopback_host(host: str) -> bool:
    """Return True when host names a loopback interface."""
    normalized = host.strip().lower()
    if normalized == "localhost":
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


def validate_listen_addr(host: str) -> None:
    """Refuse non-loopback binds unless DGEM_SERVER_KEY is configured."""
    if not is_loopback_host(host) and not configured_server_keys():
        raise ValueError(
            f"refusing to bind non-loopback address {host!r} without DGEM_SERVER_KEY set"
        )


def parse_seed(request_body: dict[str, Any]) -> int:
    """Extract an integer seed, preserving 0 and defaulting missing/null to 42."""
    if "seed" not in request_body or request_body["seed"] is None:
        return 42
    raw_seed = request_body["seed"]
    if isinstance(raw_seed, bool):
        raise ValueError("seed must be an integer, not a boolean")
    if isinstance(raw_seed, int):
        return raw_seed
    if isinstance(raw_seed, str):
        try:
            return int(raw_seed.strip())
        except ValueError as exc:
            raise ValueError(f"seed must be an integer, got {raw_seed!r}") from exc
    raise ValueError(f"seed must be an integer, got {type(raw_seed).__name__}")


def load_structured_server():
    """Import deploy/cloudrun/server/structured_server.py without importing transformers or leaking stubs.

    structured_server.py only references AutoTokenizer inside its ``__main__`` block; stubbing
    ``transformers`` when it is not already loaded avoids pulling ~450 MiB of transformers/numpy
    modules into memory when the lightweight ``tokenizers`` backend is active.
    """
    previous_pybase64 = sys.modules.get("pybase64", _MISSING)
    previous_transformers = sys.modules.get("transformers", _MISSING)
    installed_pybase64 = False
    installed_transformers_stub = False

    if previous_pybase64 is _MISSING:
        sys.modules["pybase64"] = base64
        installed_pybase64 = True
    if previous_transformers is _MISSING:
        stub = types.ModuleType("transformers")
        stub.AutoTokenizer = None  # type: ignore[attr-defined]
        sys.modules["transformers"] = stub
        installed_transformers_stub = True

    try:
        spec = importlib.util.spec_from_file_location(
            "dgem_structured_server", str(STRUCTURED_SERVER_PATH)
        )
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not load {STRUCTURED_SERVER_PATH}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        if installed_pybase64:
            sys.modules.pop("pybase64", None)
        if installed_transformers_stub:
            sys.modules.pop("transformers", None)


def _strip_thinking_channels(text: str) -> str:
    """Match DiffusionGemma chat_template.jinja strip_thinking macro on model turns."""
    out: list[str] = []
    for part in text.split("<channel|>"):
        if "<|channel>" in part:
            out.append(part.split("<|channel>", 1)[0])
        else:
            out.append(part)
    return "".join(out).strip()


def _render_message_content(content: Any, *, is_system: bool, is_model: bool) -> str:
    if isinstance(content, str):
        return _strip_thinking_channels(content) if is_model else content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if not isinstance(item, dict):
                continue
            if is_system:
                parts.append(str(item.get("text", "")).strip() + " ")
            elif item.get("type") == "text":
                raw = str(item.get("text", ""))
                parts.append(_strip_thinking_channels(raw) if is_model else raw.strip())
        return "".join(parts)
    return ""


def render_gemma4_chat_prompt(
    messages: list[dict[str, Any]],
    *,
    bos_token: str = "<bos>",
    add_generation_prompt: bool = True,
    enable_thinking: bool = False,
) -> str:
    """Render DiffusionGemma text-only chat turns matching chat_template.jinja without jinja2."""
    out: list[str] = [bos_token]
    loop_messages = list(messages)
    if enable_thinking or (
        loop_messages and loop_messages[0].get("role") in ("system", "developer")
    ):
        out.append("<|turn>system\n")
        if enable_thinking:
            out.append("<|think|>\n")
        if loop_messages and loop_messages[0].get("role") in ("system", "developer"):
            out.append(
                _render_message_content(
                    loop_messages[0].get("content", ""), is_system=True, is_model=False
                )
            )
            loop_messages = loop_messages[1:]
        out.append("<turn|>\n")

    prev_non_tool_role: str | None = None
    for idx, message in enumerate(loop_messages):
        raw_role = message.get("role")
        if raw_role == "tool":
            continue
        role = "model" if raw_role == "assistant" else str(raw_role or "")
        continue_same = role == "model" and prev_non_tool_role == "assistant"
        if not continue_same:
            out.append(f"<|turn>{role}\n")
        out.append(
            _render_message_content(
                message.get("content", ""), is_system=False, is_model=(role == "model")
            )
        )
        next_non_tool_role: str | None = None
        for nxt in loop_messages[idx + 1 :]:
            if nxt.get("role") != "tool":
                next_non_tool_role = nxt.get("role")
                break
        if not (role == "model" and next_non_tool_role == "assistant"):
            out.append("<turn|>\n")
        prev_non_tool_role = str(raw_role) if raw_role is not None else None

    if add_generation_prompt:
        out.append("<|turn>model\n")
    return "".join(out)


def _extract_token_str(raw: Any, default: str) -> str:
    if isinstance(raw, str) and raw:
        return raw
    if isinstance(raw, dict):
        content = raw.get("content")
        if isinstance(content, str) and content:
            return content
    return default


class LiteTokenizer:
    """Lightweight structured_server tokenizer adapter backed directly by Hugging Face ``tokenizers``."""

    def __init__(
        self,
        tokenizer: Any,
        *,
        bos_token: str = "<bos>",
        eos_token: str = "<eos>",
        chat_template: str | None = None,
        jinja_template: Any | None = None,
    ) -> None:
        self._tok = tokenizer
        self.bos_token = bos_token
        self.eos_token = eos_token
        self.chat_template = chat_template
        self._jinja_template = jinja_template

    @classmethod
    def from_dir(cls, tok_path: str | Path, tokenizers_mod: Any | None = None) -> LiteTokenizer:
        path = Path(tok_path)
        if path.is_file():
            tok_json = path
            base_dir = path.parent
        else:
            tok_json = path / "tokenizer.json"
            base_dir = path
        if not tok_json.is_file():
            raise FileNotFoundError(f"tokenizer.json not found at {tok_json}")

        mod = importlib.import_module("tokenizers") if tokenizers_mod is None else tokenizers_mod
        raw_tok = mod.Tokenizer.from_file(str(tok_json))

        bos_token = "<bos>"
        eos_token = "<eos>"
        chat_template: str | None = None
        cfg_path = base_dir / "tokenizer_config.json"
        if cfg_path.is_file():
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                cfg = {}
            if isinstance(cfg, dict):
                bos_token = _extract_token_str(cfg.get("bos_token"), bos_token)
                eos_token = _extract_token_str(cfg.get("eos_token"), eos_token)
                raw_tpl = cfg.get("chat_template")
                if isinstance(raw_tpl, str) and raw_tpl:
                    chat_template = raw_tpl

        if not chat_template:
            jinja_path = base_dir / "chat_template.jinja"
            if jinja_path.is_file():
                chat_template = jinja_path.read_text(encoding="utf-8")

        jinja_template = None
        if chat_template:
            try:
                jinja_sandbox = importlib.import_module("jinja2.sandbox")
                env = jinja_sandbox.ImmutableSandboxedEnvironment(
                    trim_blocks=False, lstrip_blocks=False
                )
                jinja_template = env.from_string(chat_template)
            except ImportError:
                jinja_template = None

        return cls(
            raw_tok,
            bos_token=bos_token,
            eos_token=eos_token,
            chat_template=chat_template,
            jinja_template=jinja_template,
        )

    def get_vocab(self) -> dict[str, int]:
        return dict(self._tok.get_vocab())

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        encoded = self._tok.encode(text, add_special_tokens=add_special_tokens)
        ids = encoded.ids if hasattr(encoded, "ids") else encoded
        return [int(t) for t in ids]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return str(self._tok.decode([int(t) for t in ids], skip_special_tokens=skip_special_tokens))

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        tokenize: bool = True,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> list[int] | str:
        if self._jinja_template is not None:
            rendered = self._jinja_template.render(
                messages=messages,
                bos_token=self.bos_token,
                eos_token=self.eos_token,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=enable_thinking,
                tools=None,
            )
        else:
            rendered = render_gemma4_chat_prompt(
                messages,
                bos_token=self.bos_token,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=enable_thinking,
            )
        if not tokenize:
            return rendered
        return self.encode(rendered, add_special_tokens=False)


def resolve_tokenizer_path(model_path: str, tokenizer_arg: str) -> str:
    """Resolve the tokenizer directory or HF repo from CLI args."""
    if not tokenizer_arg:
        bundled = Path(model_path) / "tokenizer"
        return str(bundled) if (bundled / "tokenizer.json").is_file() else model_path
    arg_path = Path(tokenizer_arg)
    if (arg_path / "tokenizer" / "tokenizer.json").is_file() and not (
        arg_path / "tokenizer.json"
    ).is_file():
        return str(arg_path / "tokenizer")
    return tokenizer_arg


def load_tokenizer(tok_path: str, backend: str | None = None) -> tuple[Any, str]:
    """Load the DiffusionGemma tokenizer, preferring lightweight ``tokenizers`` when local.

    Returns ``(tokenizer, backend_name)`` where ``backend_name`` is ``"tokenizers"`` or
    ``"transformers"``.
    """
    resolved_backend = (
        os.environ.get("TURBO_FIELDFARE_TOKENIZER_BACKEND", DEFAULT_TOKENIZER_BACKEND)
        if backend is None
        else backend
    )
    resolved_backend = resolved_backend.strip().lower() or DEFAULT_TOKENIZER_BACKEND
    if resolved_backend not in VALID_TOKENIZER_BACKENDS:
        raise ValueError(
            f"tokenizer backend must be one of {list(VALID_TOKENIZER_BACKENDS)}, "
            f"got {resolved_backend!r}"
        )

    path = Path(tok_path)
    has_local_tokenizer_json = path.is_file() or (path / "tokenizer.json").is_file()

    if resolved_backend in ("auto", "tokenizers") and has_local_tokenizer_json:
        try:
            tokenizers_mod = importlib.import_module("tokenizers")
        except ImportError as exc:
            if resolved_backend == "tokenizers":
                raise RuntimeError(
                    "tokenizer backend 'tokenizers' requested, but 'tokenizers' is not installed "
                    "(install with: pip install tokenizers)"
                ) from exc
        else:
            return LiteTokenizer.from_dir(tok_path, tokenizers_mod=tokenizers_mod), "tokenizers"
    elif resolved_backend == "tokenizers":
        raise RuntimeError(
            f"tokenizer backend 'tokenizers' requires a local tokenizer.json under {tok_path!r}; "
            "point --tokenizer at <model>/tokenizer or use --tokenizer-backend=auto|transformers"
        )

    try:
        transformers_mod = importlib.import_module("transformers")
    except ImportError as exc:
        raise RuntimeError(
            "No tokenizer backend installed. Install the lightweight 'tokenizers' wheel "
            "(pip install tokenizers; recommended, avoids ~450 MiB transformers overhead) "
            "or 'transformers', and set TURBO_FIELDFARE_PYTHON=/path/to/venv/bin/python."
        ) from exc

    tokenizer = transformers_mod.AutoTokenizer.from_pretrained(tok_path)
    if not getattr(tokenizer, "chat_template", None):
        jinja_path = Path(tok_path) / "chat_template.jinja"
        if jinja_path.is_file():
            tokenizer.chat_template = jinja_path.read_text(encoding="utf-8")
    return tokenizer, "transformers"


def recommend_expert_cache_slots(total_ram_bytes: int | None = None) -> int:
    """Select optimal bimodal expert-cache slot count for Apple Silicon RAM tier.

    Use slots=16 (~2.46 GiB combined / ~1.96 GiB probe) on 8-16 GiB Macs and
    slots=128 (~11.46 GiB combined / ~11.00 GiB probe) on >=24 GiB Macs.
    Intermediate values (32, 64) thrash on 256-token prefills without saving SSD reads.
    """
    if total_ram_bytes is None:
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
            total_ram_bytes = int(out)
        except (OSError, subprocess.SubprocessError, ValueError):
            return 16
    gib = total_ram_bytes / (1024 ** 3)
    return 128 if gib >= 22.0 else 16


def validate_slots_warning(slots: int) -> str | None:
    """Return an advisory warning if slots is in the thrashing middle band (32 or 64)."""
    if slots in (32, 64):
        return (
            f"Warning: --expert-cache-slots={slots} falls in the thrashing band; "
            "prefer 16 (8/16 GB Macs, ~2.5 GiB combined / ~2.0 GiB probe) or "
            "128 (24/32 GB Macs, ~11.5 GiB combined / ~11.0 GiB probe)."
        )
    return None


class ProbeUnavailableError(RuntimeError):
    """Raised when TurboFieldfareDiffusionProbe is not yet warm, timed out, or exited."""


class ProbeRequestError(ValueError):
    """Raised when TurboFieldfareDiffusionProbe rejects a request (maps to HTTP 4xx)."""


class OverloadedError(RuntimeError):
    """Raised when MAX_INFLIGHT concurrent decisions are already waiting or running."""


def _terminate_process(proc: subprocess.Popen[str] | None) -> None:
    if proc is None:
        return
    if proc.stdin is not None:
        try:
            proc.stdin.close()
        except OSError:
            pass
    if proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        except OSError:
            pass
    else:
        try:
            proc.wait(timeout=1)
        except (OSError, subprocess.TimeoutExpired):
            pass
    for stream in (proc.stdout, proc.stderr):
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass


def _extract_probe_error_message(error_value: Any) -> str:
    if isinstance(error_value, dict):
        message = error_value.get("message")
        if message:
            return str(message)
    return str(error_value)


class TurboFieldfareWorker:
    """Thread-safe manager for a persistent TurboFieldfareDiffusionProbe subprocess."""

    def __init__(
        self,
        probe_bin: str,
        model_dir: str,
        slots: int,
        chunk_tokens: int,
        max_context: int,
        read_timeout_s: float | None = None,
        start_timeout_s: float | None = None,
        restart_backoff_s: float = DEFAULT_RESTART_BACKOFF_S,
    ) -> None:
        self.probe_bin = probe_bin
        self.model_dir = model_dir
        self.slots = slots
        self.chunk_tokens = chunk_tokens
        self.max_context = max_context
        self.read_timeout_s = (
            _parse_float_env("PROBE_READ_TIMEOUT_S", DEFAULT_PROBE_READ_TIMEOUT_S)
            if read_timeout_s is None
            else read_timeout_s
        )
        self.start_timeout_s = (
            _parse_float_env("PROBE_START_TIMEOUT_S", DEFAULT_PROBE_START_TIMEOUT_S)
            if start_timeout_s is None
            else start_timeout_s
        )
        self.restart_backoff_s = restart_backoff_s
        self._io_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._stdout_queue: queue.Queue[str | None] | None = None
        self._ready = False
        self._closed = False
        self._ever_started = False
        self._req_seq = 0
        self._start_error: str | None = None
        self._last_restart_attempt = 0.0

    @property
    def ready(self) -> bool:
        with self._state_lock:
            return self._ready and self._proc is not None and self._proc.poll() is None

    @property
    def start_error(self) -> str | None:
        with self._state_lock:
            return self._start_error

    def _invalidate_process(
        self,
        expected_proc: subprocess.Popen[str],
        error_message: str,
        terminate: bool,
    ) -> None:
        proc_to_stop: subprocess.Popen[str] | None = None
        with self._state_lock:
            self._start_error = error_message
            if self._proc is expected_proc:
                self._ready = False
                self._proc = None
                self._stdout_queue = None
                proc_to_stop = expected_proc
        if proc_to_stop is not None:
            if terminate:
                _terminate_process(proc_to_stop)
            else:
                try:
                    proc_to_stop.wait(timeout=5)
                except (OSError, subprocess.TimeoutExpired):
                    _terminate_process(proc_to_stop)
                for stream in (proc_to_stop.stdin, proc_to_stop.stdout, proc_to_stop.stderr):
                    if stream is not None:
                        try:
                            stream.close()
                        except OSError:
                            pass

    def start(self) -> None:
        """Spawn the probe subprocess and wait until its stderr reports readiness."""
        with self._state_lock:
            if self._closed:
                raise ProbeUnavailableError("TurboFieldfareDiffusionProbe worker is closed")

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
                start_new_session=True,
            )
        except OSError as exc:
            error_message = f"failed to launch {self.probe_bin}: {exc}"
            with self._state_lock:
                self._start_error = error_message
            raise ProbeUnavailableError(error_message) from exc

        assert proc.stderr is not None and proc.stdout is not None
        stderr_queue: queue.Queue[str | None] = queue.Queue()
        ready_event = threading.Event()

        def _pump_stderr() -> None:
            assert proc.stderr is not None
            try:
                for err_line in proc.stderr:
                    if ready_event.is_set():
                        sys.stderr.write(f"[turbo-fieldfare] {err_line}")
                        sys.stderr.flush()
                    else:
                        stderr_queue.put(err_line)
            except ValueError:
                pass
            finally:
                if not ready_event.is_set():
                    stderr_queue.put(None)

        threading.Thread(target=_pump_stderr, daemon=True).start()

        banner_lines: list[str] = []
        deadline = (
            time.monotonic() + self.start_timeout_s if self.start_timeout_s > 0 else None
        )
        while True:
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            try:
                line = stderr_queue.get(timeout=remaining)
            except queue.Empty as exc:
                _terminate_process(proc)
                error_message = (
                    f"probe did not report ready within {self.start_timeout_s:.1f}s"
                )
                with self._state_lock:
                    self._start_error = error_message
                raise ProbeUnavailableError(error_message) from exc
            if line is None:
                return_code = proc.poll()
                _terminate_process(proc)
                error_message = (
                    f"probe exited before ready (rc={return_code}): "
                    f"{''.join(banner_lines).strip()}"
                )
                with self._state_lock:
                    self._start_error = error_message
                raise ProbeUnavailableError(error_message)
            banner_lines.append(line)
            if is_ready_line(line):
                ready_event.set()
                break

        # Forward any stderr lines queued right before ready_event was flipped.
        while not stderr_queue.empty():
            trailing = stderr_queue.get_nowait()
            if trailing is not None:
                sys.stderr.write(f"[turbo-fieldfare] {trailing}")
                sys.stderr.flush()

        stdout_queue: queue.Queue[str | None] = queue.Queue()

        def _pump_stdout() -> None:
            assert proc.stdout is not None
            try:
                for out_line in proc.stdout:
                    stdout_queue.put(out_line)
            except ValueError:
                pass
            finally:
                stdout_queue.put(None)

        threading.Thread(target=_pump_stdout, daemon=True).start()

        with self._state_lock:
            if self._closed:
                _terminate_process(proc)
                raise ProbeUnavailableError("TurboFieldfareDiffusionProbe worker is closed")
            self._proc = proc
            self._stdout_queue = stdout_queue
            self._ready = True
            self._ever_started = True
            self._start_error = None

    def _ensure_ready_locked(self) -> tuple[subprocess.Popen[str], queue.Queue[str | None]]:
        with self._state_lock:
            if self._closed:
                raise ProbeUnavailableError("TurboFieldfareDiffusionProbe worker is closed")
            if (
                self._ready
                and self._proc is not None
                and self._stdout_queue is not None
                and self._proc.poll() is None
            ):
                return self._proc, self._stdout_queue
            can_restart = self._ever_started
            last_attempt = self._last_restart_attempt
            start_error = self._start_error

        if not can_restart:
            raise ProbeUnavailableError(
                start_error or "TurboFieldfareDiffusionProbe is not ready"
            )

        now = time.monotonic()
        if self.restart_backoff_s > 0 and (now - last_attempt) < self.restart_backoff_s:
            raise ProbeUnavailableError(
                start_error or "TurboFieldfareDiffusionProbe is restarting (backoff active)"
            )

        with self._state_lock:
            self._last_restart_attempt = now
        self.start()
        with self._state_lock:
            if (
                not self._ready
                or self._proc is None
                or self._stdout_queue is None
                or self._proc.poll() is not None
            ):
                raise ProbeUnavailableError(
                    self._start_error or "TurboFieldfareDiffusionProbe failed to restart"
                )
            return self._proc, self._stdout_queue

    def read_canvas(
        self,
        prompt_tokens: list[int],
        canvas_tokens: list[int],
        mask_rows: list[int],
        candidate_token_ids: list[list[int]],
        top_k: int = 8,
    ) -> dict[str, Any]:
        """Send one diffusion readout request to the probe and validate the reply."""
        total_tokens = len(prompt_tokens) + len(canvas_tokens)
        if self.max_context > 0 and total_tokens > self.max_context:
            raise ProbeRequestError(
                f"prompt ({len(prompt_tokens)}) + canvas ({len(canvas_tokens)}) = "
                f"{total_tokens} tokens exceeds max_context ({self.max_context})"
            )

        with self._io_lock:
            proc, stdout_queue = self._ensure_ready_locked()
            assert proc.stdin is not None
            with self._state_lock:
                self._req_seq += 1
                request_id = f"req-{self._req_seq}"
            payload = {
                "id": request_id,
                "prompt_tokens": prompt_tokens,
                "canvas_tokens": canvas_tokens,
                "mask_rows": mask_rows,
                "candidate_token_ids": candidate_token_ids,
                "top_k": top_k,
            }
            try:
                proc.stdin.write(json.dumps(payload) + "\n")
                proc.stdin.flush()
            except OSError as exc:
                self._invalidate_process(proc, f"probe I/O failed: {exc}", terminate=True)
                raise ProbeUnavailableError(f"probe I/O failed: {exc}") from exc

            timeout = self.read_timeout_s if self.read_timeout_s > 0 else None
            try:
                line = stdout_queue.get(timeout=timeout)
            except queue.Empty as exc:
                error_message = f"probe timed out after {self.read_timeout_s:.1f}s"
                self._invalidate_process(proc, error_message, terminate=True)
                raise ProbeUnavailableError(error_message) from exc

            if line is None:
                return_code = proc.poll()
                error_message = f"probe exited unexpectedly (rc={return_code})"
                self._invalidate_process(proc, error_message, terminate=False)
                raise ProbeUnavailableError(error_message)

            try:
                response = json.loads(line)
            except json.JSONDecodeError as exc:
                error_message = f"probe returned malformed JSON: {exc}"
                self._invalidate_process(proc, error_message, terminate=True)
                raise ProbeUnavailableError(error_message) from exc

            if not isinstance(response, dict):
                error_message = "probe returned non-object JSON response"
                self._invalidate_process(proc, error_message, terminate=True)
                raise ProbeUnavailableError(error_message)

            got_id = response.get("id")
            if got_id != request_id:
                error_message = (
                    f"probe response id mismatch: got {got_id!r}, expected {request_id!r}"
                )
                self._invalidate_process(proc, error_message, terminate=True)
                raise ProbeUnavailableError(error_message)

            if response.get("error") is not None:
                raise ProbeRequestError(_extract_probe_error_message(response["error"]))

            readout = response.get("readout")
            if not isinstance(readout, dict):
                error_message = "probe response missing 'readout' object"
                self._invalidate_process(proc, error_message, terminate=True)
                raise ProbeUnavailableError(error_message)
            return readout

    def close(self) -> None:
        """Stop the probe subprocess without deadlocking on an in-flight read."""
        with self._state_lock:
            self._closed = True
            self._ready = False
            proc = self._proc
            stdout_queue = self._stdout_queue
            self._proc = None
            self._stdout_queue = None
        _terminate_process(proc)
        if stdout_queue is not None:
            stdout_queue.put(None)


def readout_slot_to_top_logprobs(
    slot_readout: dict[str, Any], label_ids: list[int]
) -> dict[int, float]:
    """Build structured_server.slot_distribution's `top` map from a DiffusionSlotReadout."""
    top: dict[int, float] = {}
    for item in slot_readout.get("topTokens") or []:
        token_id = int(item["tokenID"])
        prob = float(item.get("prob", 0.0))
        logprob = float(item["logprob"]) if "logprob" in item else math.log(max(prob, 1e-38))
        top[token_id] = logprob
    cand_ids = slot_readout.get("candidateTokenIDs") or label_ids
    cand_lps = slot_readout.get("candidateLogprobs") or []
    for token_id, logprob in zip(cand_ids, cand_lps):
        top[int(token_id)] = float(logprob)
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
        max_inflight: int | None = None,
        inflight_wait_s: float | None = None,
        tokenizer_backend: str = "custom",
    ) -> None:
        self.ss = ss
        self.tokenizer = tokenizer
        self.worker = worker
        self.model_id = model_id
        self.slots = slots
        self.chunk_tokens = chunk_tokens
        self.top_k = top_k
        self.tokenizer_backend = tokenizer_backend
        self.max_inflight = (
            _parse_int_env("MAX_INFLIGHT", DEFAULT_MAX_INFLIGHT)
            if max_inflight is None
            else max_inflight
        )
        self.inflight_wait_s = (
            _parse_float_env("INFLIGHT_WAIT_S", DEFAULT_INFLIGHT_WAIT_S)
            if inflight_wait_s is None
            else inflight_wait_s
        )
        self._inflight = (
            threading.BoundedSemaphore(self.max_inflight) if self.max_inflight > 0 else None
        )
        self._decide_lock = threading.Lock()
        self._timing_lock = threading.Lock()
        self._timing_acc: dict[str, float] | None = None

        default_seed_token = os.environ.get("DEFAULT_SEED_TOKEN", "fixed").strip().lower()
        if not default_seed_token:
            default_seed_token = "fixed"
        valid_seed_tokens = getattr(ss, "SEED_TOKENS", ("random", "fixed"))
        if default_seed_token not in valid_seed_tokens:
            raise ValueError(
                f"DEFAULT_SEED_TOKEN must be one of {sorted(valid_seed_tokens)}, "
                f"got {default_seed_token!r}"
            )

        ss.ARGS = types.SimpleNamespace(model=model_id, constrained=False)
        # Match DiffusionGemma's native 64-token diffusion block (structured_server.py defaults
        # to CANVAS_STEP=16, which causes causal +1 shift collapse without vLLM self_conditioning)
        # and default omitted seed_token to "fixed" (PAD=0) unless overridden via env var.
        ss.CANVAS_STEP = 64
        ss.DEFAULT_SEED_TOKEN = default_seed_token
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
            template, slots, seed, schema.get("seed_token", self.ss.DEFAULT_SEED_TOKEN)
        )
        worker_max_context = getattr(self.worker, "max_context", None)
        total_tokens = len(prompt_tokens) + len(canvas_tokens)
        if (
            isinstance(worker_max_context, int)
            and worker_max_context > 0
            and total_tokens > worker_max_context
        ):
            raise self.ss.SchemaError(
                f"prompt ({len(prompt_tokens)}) + canvas ({len(canvas_tokens)}) = "
                f"{total_tokens} tokens exceeds max_context ({worker_max_context})"
            )

        mask_rows = [int(slot["pos"]) for slot in slots]
        candidate_ids = [[int(cid) for cid in slot["label_ids"]] for slot in slots]
        try:
            readout = self.worker.read_canvas(
                prompt_tokens=prompt_tokens,
                canvas_tokens=canvas_tokens,
                mask_rows=mask_rows,
                candidate_token_ids=candidate_ids,
                top_k=self.top_k,
            )
        except ProbeRequestError as exc:
            raise self.ss.SchemaError(str(exc)) from exc

        slot_readouts = readout.get("slots") or []
        if len(slot_readouts) != len(slots):
            raise RuntimeError(
                f"probe returned {len(slot_readouts)} slots, expected {len(slots)}"
            )
        out = []
        for slot, slot_readout in zip(slots, slot_readouts):
            top = readout_slot_to_top_logprobs(slot_readout, slot["label_ids"])
            out.append(self.ss.slot_distribution(top, slot["label_ids"]))

        # Accumulate into the instance-level dict (decide() is serialized by _decide_lock)
        # so worker threads spawned by read_many() and ThreadPoolExecutor are not dropped.
        # Keep reused_tokens on the same single-read basis as structured_server.py's
        # diagnostics.prompt_tokens = max(...) so reused_tokens / prompt_tokens stays in [0, 1].
        reused = min(len(prompt_tokens), max(0, int(readout.get("reusedTokens") or 0)))
        with self._timing_lock:
            if self._timing_acc is not None:
                self._timing_acc["prefill_ms"] += float(readout.get("prefillMs") or 0.0)
                self._timing_acc["denoise_ms"] += float(readout.get("denoiseMs") or 0.0)
                self._timing_acc["head_ms"] += float(readout.get("headMs") or 0.0)
                if reused > self._timing_acc["reused_tokens"]:
                    self._timing_acc["reused_tokens"] = reused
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
            raise self.ss.UnsupportedMediaError(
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

    def decide_parsed(
        self, schema: dict[str, Any], state_content: Any, seed: int
    ) -> tuple[dict[str, Any], int]:
        """Run a decision for an already-parsed structured_server schema."""
        if not isinstance(state_content, str):
            if isinstance(state_content, dict):
                state_content = json.dumps(state_content, ensure_ascii=False)
            else:
                raise self.ss.UnsupportedMediaError(
                    "turbo-fieldfare local engine is text-only and does not support multimodal state arrays"
                )
        if schema.get("think", 0):
            raise self.ss.SchemaError(
                "turbo-fieldfare local engine does not support think > 0 (set think: 0)"
            )
        if int(schema.get("steps", 1)) > 1:
            raise self.ss.SchemaError(
                "turbo-fieldfare local engine only supports steps == 1"
            )

        if self._inflight is not None and not self._inflight.acquire(
            timeout=self.inflight_wait_s
        ):
            raise OverloadedError(
                f"server busy: {self.max_inflight} decisions in flight"
            )
        try:
            # Serialize around structured_server module globals and single probe process.
            with self._decide_lock:
                timing_accumulator = {
                    "prefill_ms": 0.0,
                    "denoise_ms": 0.0,
                    "head_ms": 0.0,
                    "reused_tokens": 0.0,
                }
                with self._timing_lock:
                    self._timing_acc = timing_accumulator
                try:
                    body, rows = self.ss.decide(schema, state_content, seed)
                finally:
                    with self._timing_lock:
                        self._timing_acc = None
        finally:
            if self._inflight is not None:
                self._inflight.release()

        diag = body.setdefault("diagnostics", {})
        diag["engine"] = "turbo-fieldfare"
        timing = diag.setdefault("timing", {})
        timing["prefill_ms"] = round(timing_accumulator["prefill_ms"], 3)
        timing["denoise_ms"] = round(timing_accumulator["denoise_ms"], 3)
        timing["head_ms"] = round(timing_accumulator["head_ms"], 3)
        timing["reused_tokens"] = int(timing_accumulator["reused_tokens"])
        if diag.get("prompt_tokens") is not None:
            timing["prompt_tokens"] = diag["prompt_tokens"]
        return body, rows

    def decide(
        self, raw_schema: Any, state_content: Any, seed: int
    ) -> tuple[dict[str, Any], int]:
        """Parse raw_schema and execute a structured decision."""
        if not isinstance(state_content, str):
            if isinstance(state_content, dict):
                state_content = json.dumps(state_content, ensure_ascii=False)
            else:
                raise self.ss.UnsupportedMediaError(
                    "turbo-fieldfare local engine is text-only and does not support multimodal state arrays"
                )
        schema = self.ss.parse_schema(raw_schema)
        return self.decide_parsed(schema, state_content, seed)


def _extract_text_only_parts(message: dict[str, Any], ss: Any) -> str:
    """Validate an OpenAI content-part list contains only text parts and concatenate them."""
    content = message.get("content")
    assert isinstance(content, list)
    for part in content:
        if not isinstance(part, dict):
            raise ValueError("content part list entries must be JSON objects")
    ss.check_content_parts(content)
    for part in content:
        if part.get("type") in ("image_url", "image"):
            raise ss.UnsupportedMediaError(
                "turbo-fieldfare local engine is text-only and does not accept image/audio/video state parts"
            )
    return ss.message_text(message)


def _extract_chat_schema_and_state(
    request_body: dict[str, Any], ss: Any
) -> tuple[Any, str, int]:
    """Extract (schema, state, seed) from a two-message /v1/chat/completions dgem payload."""
    messages = request_body.get("messages")
    if (
        not isinstance(messages, list)
        or len(messages) != 2
        or not isinstance(messages[0], dict)
        or not isinstance(messages[1], dict)
        or messages[0].get("role") not in ("system", "developer")
        or messages[1].get("role") != "user"
    ):
        raise ValueError(
            "a structured request is exactly two messages: the schema (system or developer) "
            "and the state (user)"
        )

    sys_content = messages[0].get("content")
    if isinstance(sys_content, dict):
        raw_schema = sys_content
    elif isinstance(sys_content, str):
        raw_schema = json.loads(sys_content)
    elif isinstance(sys_content, list):
        raw_schema = json.loads(_extract_text_only_parts(messages[0], ss))
    else:
        raise ValueError("system message must be a JSON schema string, object, or text part list")

    user_content = messages[1].get("content")
    if user_content is None:
        state_content = ""
    elif isinstance(user_content, str):
        state_content = user_content
    elif isinstance(user_content, dict):
        state_content = json.dumps(user_content, ensure_ascii=False)
    elif isinstance(user_content, list):
        state_content = _extract_text_only_parts(messages[1], ss)
    else:
        raise ValueError("user message content must be a string, JSON object, or text part list")

    seed = parse_seed(request_body)
    return raw_schema, state_content, seed


def _resolve_http_idle_timeout() -> float | None:
    timeout_s = _parse_float_env("HTTP_IDLE_TIMEOUT", DEFAULT_HTTP_IDLE_TIMEOUT_S)
    return timeout_s or None


def make_handler(
    engine: TurboFieldfareEngine,
    max_body_bytes: int | None = None,
    idle_timeout_s: float | None = None,
):
    """Create an HTTP/1.1 request handler bound to `engine`."""
    body_limit = (
        getattr(engine.ss, "REFUSED_BODY_LIMIT", DEFAULT_MAX_BODY_BYTES)
        if max_body_bytes is None
        else max_body_bytes
    )
    resolved_timeout = _resolve_http_idle_timeout() if idle_timeout_s is None else (idle_timeout_s or None)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = resolved_timeout

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[turbo-fieldfare-http] {self.address_string()} - {fmt % args}\n")
            sys.stderr.flush()

        def _send_json(
            self,
            status: int,
            obj: Any,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            if self.close_connection:
                self.send_header("Connection", "close")
            if extra_headers:
                for header_name, header_value in extra_headers.items():
                    self.send_header(header_name, header_value)
            self.end_headers()
            self.wfile.write(raw)

        def _send_error(self, status: int, message: str, error_type: str) -> None:
            self._send_json(status, {"error": {"message": message, "type": error_type}})

        def _discard_body(self) -> None:
            """Drain a refused request body up to body_limit, or close the connection."""
            try:
                remaining = int(self.headers.get("Content-Length", "0") or 0)
            except ValueError:
                remaining = -1
            if self.headers.get("Transfer-Encoding") or not 0 <= remaining <= body_limit:
                self.close_connection = True
                return
            while remaining > 0:
                chunk = self.rfile.read(min(remaining, _DISCARD_CHUNK_BYTES))
                if not chunk:
                    self.close_connection = True
                    return
                remaining -= len(chunk)

        def _read_exact_body(self, length: int) -> bytes | None:
            chunks: list[bytes] = []
            remaining = length
            while remaining > 0:
                chunk = self.rfile.read(min(remaining, _DISCARD_CHUNK_BYTES))
                if not chunk:
                    self.close_connection = True
                    return None
                chunks.append(chunk)
                remaining -= len(chunk)
            return b"".join(chunks)

        def _check_server_key(self) -> bool:
            keys = configured_server_keys()
            if not keys:
                return True
            got = (self.headers.get("X-DGem-Key") or "").strip()
            if got and any(hmac.compare_digest(got, key) for key in keys):
                return True
            self._discard_body()
            self._send_error(
                401,
                "unauthorized: invalid or missing X-DGem-Key",
                "authentication_error",
            )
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
                        "tokenizer_backend": engine.tokenizer_backend,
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
                    self._send_error(
                        503, "turbo-fieldfare probe is still loading", "server_error"
                    )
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
            self._send_error(404, f"unknown route: {path}", "invalid_request_error")

        def do_POST(self) -> None:  # noqa: N802
            if not self._check_server_key():
                return
            path = self.path.split("?", 1)[0]
            if self.headers.get("Transfer-Encoding"):
                self.close_connection = True
                self._send_error(
                    400,
                    "Transfer-Encoding is not supported; send Content-Length",
                    "invalid_request_error",
                )
                return
            raw_length = self.headers.get("Content-Length")
            if raw_length is None:
                content_length = 0
            else:
                try:
                    content_length = int(raw_length)
                except ValueError:
                    self.close_connection = True
                    self._send_error(400, "invalid Content-Length", "invalid_request_error")
                    return
            if content_length < 0:
                self.close_connection = True
                self._send_error(
                    400, "Content-Length must be non-negative", "invalid_request_error"
                )
                return
            if content_length > body_limit:
                self.close_connection = True
                self._send_error(
                    413,
                    f"request body exceeds limit ({body_limit} bytes)",
                    "invalid_request_error",
                )
                return

            if path != "/ready" or content_length > 0:
                media_type = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
                if media_type != "application/json":
                    self._discard_body()
                    self._send_error(
                        415,
                        "Content-Type must be application/json",
                        "invalid_request_error",
                    )
                    return

            if content_length > 0:
                raw = self._read_exact_body(content_length)
                if raw is None:
                    self._send_error(400, "incomplete request body", "invalid_request_error")
                    return
            else:
                raw = b"{}"

            try:
                request_body = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_error(400, f"invalid JSON body: {exc}", "invalid_request_error")
                return
            if not isinstance(request_body, dict):
                self._send_error(
                    400, "request body must be a JSON object", "invalid_request_error"
                )
                return

            if path == "/ready":
                if engine.worker.ready:
                    self._send_json(200, {"ready": True, "engine": "turbo-fieldfare"})
                else:
                    self._send_json(503, {"ready": False, "engine": "turbo-fieldfare"})
                return

            if path in ("/v1/chat/completions", "/chat/completions"):
                try:
                    raw_schema, state_content, seed = _extract_chat_schema_and_state(
                        request_body, engine.ss
                    )
                    body, rows = engine.decide(raw_schema, state_content, seed)
                except (
                    ValueError,
                    json.JSONDecodeError,
                    engine.ss.SchemaError,
                ) as exc:
                    self._send_error(400, str(exc), "invalid_request_error")
                    return
                except OverloadedError as exc:
                    self._send_error(503, str(exc), "overloaded")
                    return
                except ProbeUnavailableError as exc:
                    self._send_error(503, str(exc), "server_error")
                    return
                except Exception as exc:  # noqa: BLE001
                    self._send_error(500, f"turbo-fieldfare error: {exc}", "server_error")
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
                self._send_json(200, resp, engine.ss._timing_headers(body))
                return

            if path in ("/v1/systemone", "/systemone"):
                try:
                    seed = parse_seed(request_body)
                    engine.ss.check_media_keys(request_body)
                    raw_images = request_body.get("images")
                    if raw_images:
                        raise engine.ss.UnsupportedMediaError(
                            "turbo-fieldfare local engine is text-only and does not accept images"
                        )
                    schema = engine.ss.jev_schema(request_body)
                    state_text = engine.ss.jev_state(request_body, [])
                    body, completion_tokens = engine.decide_parsed(schema, state_text, seed)
                except engine.ss.UnsupportedMediaError as exc:
                    self._send_error(400, str(exc), "invalid_request_error")
                    return
                except (ValueError, engine.ss.SchemaError) as exc:
                    self._send_error(422, str(exc), "validation_error")
                    return
                except OverloadedError as exc:
                    self._send_error(503, str(exc), "overloaded")
                    return
                except ProbeUnavailableError as exc:
                    self._send_error(503, str(exc), "server_error")
                    return
                except Exception as exc:  # noqa: BLE001
                    self._send_error(500, f"turbo-fieldfare error: {exc}", "server_error")
                    return

                answers = {
                    question["id"]: engine.ss.jev_answer(
                        question, body["answers"][question["id"]]
                    )
                    for question in schema["questions"]
                }
                input_tokens = body.get("diagnostics", {}).get("prompt_tokens") or len(
                    engine.ss.chat_prompt_ids(engine.ss.system_text(schema), state_text)
                )
                self._send_json(
                    200,
                    {
                        "model": engine.model_id,
                        "answers": answers,
                        "usage": {
                            "input_tokens": input_tokens,
                            "output_tokens": completion_tokens,
                        },
                        "diagnostics": body["diagnostics"],
                    },
                    engine.ss._timing_headers(body),
                )
                return

            self._send_error(404, f"unknown route: {path}", "invalid_request_error")

    return Handler


def parse_addr(addr: str) -> tuple[str, int]:
    """Parse host:port or [ipv6]:port into (host, port)."""
    stripped = addr.strip()
    if stripped.startswith("["):
        close_idx = stripped.find("]")
        if close_idx == -1 or close_idx + 1 >= len(stripped) or stripped[close_idx + 1] != ":":
            raise ValueError(
                f"invalid --addr {addr!r}; expected [ipv6]:port (e.g. [::1]:8080)"
            )
        host = stripped[1:close_idx]
        port_str = stripped[close_idx + 2 :]
    else:
        host, sep, port_str = stripped.rpartition(":")
        if not sep or ":" in host:
            raise ValueError(
                f"invalid --addr {addr!r}; expected host:port or [ipv6]:port (e.g. 127.0.0.1:8080)"
            )
    if not host or not port_str:
        raise ValueError(f"invalid --addr {addr!r}; expected host:port (e.g. 127.0.0.1:8080)")
    port = int(port_str)
    if not 0 <= port <= 65535:
        raise ValueError(f"invalid port in --addr {addr!r}; expected 0..65535")
    return host, port


def create_http_server(
    host: str, port: int, handler_cls: type[BaseHTTPRequestHandler]
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer supporting IPv4 or IPv6 with reuse and backlog."""
    family = socket.AF_INET
    try:
        if ipaddress.ip_address(host).version == 6:
            family = socket.AF_INET6
    except ValueError:
        pass

    class _Server(ThreadingHTTPServer):
        allow_reuse_address = True
        request_queue_size = 256
        address_family = family

    return _Server((host, port), handler_cls)


def format_display_host(host: str) -> str:
    """Bracket IPv6 literals when formatting URLs for logs."""
    return f"[{host}]" if ":" in host else host


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for the local turbo-fieldfare HTTP adapter."""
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
    ap.add_argument(
        "--tokenizer-backend",
        default=None,
        choices=list(VALID_TOKENIZER_BACKENDS),
        help=(
            "Tokenizer loader backend: auto (prefer lightweight 'tokenizers' for local "
            "tokenizer.json, fall back to 'transformers'), tokenizers, or transformers "
            "(default: TURBO_FIELDFARE_TOKENIZER_BACKEND or auto)"
        ),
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

    host, port = parse_addr(args.addr)
    validate_listen_addr(host)

    slots = args.expert_cache_slots or recommend_expert_cache_slots()
    warn = validate_slots_warning(slots)
    if warn:
        sys.stderr.write(warn + "\n")
        sys.stderr.flush()

    tok_path = resolve_tokenizer_path(args.model, args.tokenizer)
    ss = load_structured_server()
    tokenizer, tokenizer_backend = load_tokenizer(tok_path, backend=args.tokenizer_backend)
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
        tokenizer_backend=tokenizer_backend,
    )

    httpd = create_http_server(host, port, make_handler(engine))
    startup_failed = threading.Event()

    # Start the probe in the background so /health and /ready (503) answer immediately while loading.
    # Shut down the HTTP server on fatal startup error so launcher scripts fail fast instead of hanging.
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
            startup_failed.set()
            httpd.shutdown()

    threading.Thread(target=_boot_worker, daemon=True).start()

    def _shutdown(_signum: int, _frame: Any) -> None:
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    sys.stderr.write(
        f"[turbo-fieldfare-http] listening on http://{format_display_host(host)}:{port} "
        f"(model={args.model_id}, slots={slots}, tokenizer={tokenizer_backend})\n"
    )
    sys.stderr.flush()
    try:
        httpd.serve_forever()
    finally:
        worker.close()
        httpd.server_close()
    return 1 if startup_failed.is_set() else 0


if __name__ == "__main__":
    raise SystemExit(main())
