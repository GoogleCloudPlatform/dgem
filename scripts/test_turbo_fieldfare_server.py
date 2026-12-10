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
"""Unit tests for scripts/turbo_fieldfare_server.py (runs without Swift binary, weights, or GPU)."""

from __future__ import annotations

import json
import math
import os
import re
import socket
import stat
import sys
import tempfile
import threading
import time
import types
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import turbo_fieldfare_server as tfs  # noqa: E402


class _FakeTokenizer:
    """Minimal deterministic tokenizer satisfying structured_server.init_tokenizer()."""

    _TOKEN_RE = re.compile(
        r"<\|channel>thought\n|<channel\|>| yes| no| [A-Z]| [0-9]|yes|no|[A-Za-z0-9_]+|."
    )

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {
            "<pad>": 0,
            "<|channel>thought\n": 1,
            "<channel|>": 2,
        }
        self._rev: dict[int, str] = {v: k for k, v in self._vocab.items()}
        self.last_messages: list[dict[str, Any]] = []
        for tok in (
            ["yes", "no", " yes", " no", "\n", ":", " "]
            + [chr(c) for c in range(ord("A"), ord("Z") + 1)]
            + [f" {chr(c)}" for c in range(ord("A"), ord("Z") + 1)]
            + [str(i) for i in range(10)]
            + [f" {i}" for i in range(10)]
        ):
            self._intern(tok)

    def _intern(self, tok: str) -> int:
        if tok not in self._vocab:
            token_id = len(self._vocab)
            self._vocab[tok] = token_id
            self._rev[token_id] = tok
        return self._vocab[tok]

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self._vocab:
            return [self._vocab[text]]
        return [self._intern(match) for match in self._TOKEN_RE.findall(text)]

    def decode(self, ids: list[int]) -> str:
        return "".join(self._rev.get(int(token_id), "?") for token_id in ids)

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        tokenize: bool = True,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> list[int] | str:
        self.last_messages = list(messages)
        joined = "\n".join(f"{msg['role']}:{msg['content']}" for msg in messages)
        if not tokenize:
            return joined
        return self.encode(joined)


class _MockWorker:
    """In-memory mock of TurboFieldfareWorker with optional artificial latency and caps."""

    def __init__(
        self,
        ready: bool = True,
        delay_s: float = 0.0,
        max_context: int = 4096,
        null_timings: bool = False,
        probe_error: str | None = None,
        reused_tokens: int = 0,
        reused_tokens_seq: list[int] | None = None,
    ) -> None:
        self.ready = ready
        self.delay_s = delay_s
        self.max_context = max_context
        self.null_timings = null_timings
        self.probe_error = probe_error
        self.reused_tokens = reused_tokens
        self.reused_tokens_seq = list(reused_tokens_seq) if reused_tokens_seq is not None else None
        self._reused_seq_idx = 0
        self.calls: list[dict[str, Any]] = []
        self._calls_lock = threading.Lock()

    def read_canvas(
        self,
        prompt_tokens: list[int],
        canvas_tokens: list[int],
        mask_rows: list[int],
        candidate_token_ids: list[list[int]],
        top_k: int = 8,
    ) -> dict[str, Any]:
        if not self.ready:
            raise tfs.ProbeUnavailableError("loading")
        if self.probe_error is not None:
            raise tfs.ProbeRequestError(self.probe_error)
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        with self._calls_lock:
            self.calls.append(
                {
                    "prompt_len": len(prompt_tokens),
                    "canvas_len": len(canvas_tokens),
                    "canvas_tokens": list(canvas_tokens),
                    "mask_rows": list(mask_rows),
                    "candidate_token_ids": [list(c) for c in candidate_token_ids],
                }
            )
            if self.reused_tokens_seq:
                reused_val = self.reused_tokens_seq[self._reused_seq_idx % len(self.reused_tokens_seq)]
                self._reused_seq_idx += 1
            else:
                reused_val = self.reused_tokens
        slots = []
        for row, cids in zip(mask_rows, candidate_token_ids):
            raw_lps = [-0.1 if i == 0 else -2.3 - 0.5 * i for i in range(len(cids))]
            full_probs = [math.exp(lp) for lp in raw_lps]
            label_mass = sum(full_probs)
            norm = [p / label_mass for p in full_probs]
            slots.append(
                {
                    "row": row,
                    "candidateTokenIDs": cids,
                    "candidateLogits": [lp + 10.0 for lp in raw_lps],
                    "candidateLogprobs": raw_lps,
                    "candidateFullProbs": full_probs,
                    "candidateNormalizedProbs": norm,
                    "labelMass": label_mass,
                    "topTokens": [
                        {"tokenID": cid, "logit": lp + 10.0, "prob": prob}
                        for cid, lp, prob in zip(
                            cids[:top_k], raw_lps[:top_k], full_probs[:top_k]
                        )
                    ],
                }
            )
        return {
            "prefillMs": None if self.null_timings else 1420.5,
            "denoiseMs": None if self.null_timings else 369.2,
            "headMs": None if self.null_timings else 10.3,
            "promptTokens": len(prompt_tokens),
            "reusedTokens": None if self.null_timings else reused_val,
            "canvasTokens": len(canvas_tokens),
            "slots": slots,
        }


def _write_fake_probe(directory: str, body: str) -> str:
    probe_path = Path(directory) / "fake_probe.py"
    probe_path.write_text("#!/usr/bin/env python3\n" + body, encoding="utf-8")
    probe_path.chmod(probe_path.stat().st_mode | stat.S_IXUSR)
    return str(probe_path)


class TestTurboFieldfareHelpers(unittest.TestCase):
    def test_load_structured_server_never_imports_transformers_and_does_not_leak_stubs(self) -> None:
        real_import = tfs.importlib.import_module
        saved_pybase64 = sys.modules.pop("pybase64", None)
        saved_transformers = sys.modules.pop("transformers", None)
        imported_names: list[str] = []

        def _spy_import(name: str, package: str | None = None):
            imported_names.append(name)
            return real_import(name, package)

        try:
            with mock.patch.object(tfs.importlib, "import_module", side_effect=_spy_import):
                loaded = tfs.load_structured_server()
            self.assertTrue(hasattr(loaded, "decide"))
            self.assertNotIn("transformers", imported_names)
            self.assertNotIn("pybase64", sys.modules)
            self.assertNotIn("transformers", sys.modules)
        finally:
            if saved_pybase64 is not None:
                sys.modules["pybase64"] = saved_pybase64
            if saved_transformers is not None:
                sys.modules["transformers"] = saved_transformers

    def test_render_gemma4_chat_prompt_matches_diffusiongemma_template(self) -> None:
        # document_first: single user message (no system turn)
        doc_first = tfs.render_gemma4_chat_prompt(
            [{"role": "user", "content": "  <user_text>\nhello\n</user_text>  "}],
            bos_token="<bos>",
            add_generation_prompt=True,
            enable_thinking=False,
        )
        self.assertEqual(
            doc_first,
            "<bos><|turn>user\n<user_text>\nhello\n</user_text><turn|>\n<|turn>model\n",
        )

        # schema_first: system + user turns
        schema_first = tfs.render_gemma4_chat_prompt(
            [
                {"role": "system", "content": "  Answer q1  "},
                {"role": "user", "content": "  state text  "},
            ],
            bos_token="<bos>",
            add_generation_prompt=True,
            enable_thinking=False,
        )
        self.assertEqual(
            schema_first,
            "<bos><|turn>system\nAnswer q1<turn|>\n<|turn>user\nstate text<turn|>\n<|turn>model\n",
        )

        # developer role maps to system turn; enable_thinking injects <|think|>\n
        dev_think = tfs.render_gemma4_chat_prompt(
            [
                {"role": "developer", "content": "Policy"},
                {"role": "user", "content": "Check"},
            ],
            enable_thinking=True,
        )
        self.assertEqual(
            dev_think,
            "<bos><|turn>system\n<|think|>\nPolicy<turn|>\n<|turn>user\nCheck<turn|>\n<|turn>model\n",
        )

        # assistant turns strip thinking channel blocks and map role -> model
        multi = tfs.render_gemma4_chat_prompt(
            [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "<|channel>thought\nsecret<channel|>Visible"},
                {"role": "user", "content": "Next"},
            ],
            add_generation_prompt=False,
        )
        self.assertEqual(
            multi,
            "<bos><|turn>user\nHi<turn|>\n<|turn>model\nVisible<turn|>\n<|turn>user\nNext<turn|>\n",
        )

    def test_lite_tokenizer_and_load_tokenizer_backend_selection(self) -> None:
        fake_delegate = _FakeTokenizer()

        class _FakeEncoding:
            def __init__(self, ids: list[int]) -> None:
                self.ids = ids

        class _FakeRustTokenizer:
            def __init__(self, path: str) -> None:
                self.loaded_path = path

            @classmethod
            def from_file(cls, path: str) -> "_FakeRustTokenizer":
                return cls(path)

            def encode(self, text: str, add_special_tokens: bool = False) -> _FakeEncoding:
                return _FakeEncoding(fake_delegate.encode(text, add_special_tokens=add_special_tokens))

            def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
                return fake_delegate.decode(ids)

            def get_vocab(self) -> dict[str, int]:
                return fake_delegate.get_vocab()

        fake_tokenizers_mod = types.ModuleType("tokenizers")
        fake_tokenizers_mod.Tokenizer = _FakeRustTokenizer  # type: ignore[attr-defined]

        transformers_calls: list[str] = []

        class _FakeAutoTokenizer:
            @staticmethod
            def from_pretrained(path: str):
                transformers_calls.append(path)
                return _FakeTokenizer()

        fake_transformers_mod = types.ModuleType("transformers")
        fake_transformers_mod.AutoTokenizer = _FakeAutoTokenizer  # type: ignore[attr-defined]

        with tempfile.TemporaryDirectory() as tmpdir:
            tok_dir = Path(tmpdir) / "tokenizer"
            tok_dir.mkdir()
            (tok_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
            (tok_dir / "tokenizer_config.json").write_text(
                json.dumps({"bos_token": {"content": "<bos>"}, "eos_token": "<eos>"}),
                encoding="utf-8",
            )

            # resolve_tokenizer_path finds bundled <model>/tokenizer
            self.assertEqual(tfs.resolve_tokenizer_path(tmpdir, ""), str(tok_dir))
            self.assertEqual(tfs.resolve_tokenizer_path("/unused", tmpdir), str(tok_dir))

            # auto prefers lightweight tokenizers when tokenizer.json exists (never calls transformers)
            with mock.patch.dict(
                sys.modules,
                {"tokenizers": fake_tokenizers_mod, "transformers": fake_transformers_mod},
            ):
                tok, backend = tfs.load_tokenizer(str(tok_dir), backend="auto")
            self.assertEqual(backend, "tokenizers")
            self.assertIsInstance(tok, tfs.LiteTokenizer)
            self.assertEqual(transformers_calls, [])

            # Works end-to-end with structured_server.init_tokenizer and apply_chat_template
            rendered = tok.apply_chat_template(
                [{"role": "user", "content": "ping"}], tokenize=False, add_generation_prompt=True
            )
            self.assertEqual(rendered, "<bos><|turn>user\nping<turn|>\n<|turn>model\n")
            ids = tok.apply_chat_template(
                [{"role": "user", "content": "ping"}], tokenize=True, add_generation_prompt=True
            )
            self.assertEqual(ids, fake_delegate.encode(rendered, add_special_tokens=False))
            self.assertEqual(tok.decode(ids), fake_delegate.decode(ids))
            ss = tfs.load_structured_server()
            ss.init_tokenizer(tok)
            self.assertEqual(ss.THOUGHT_OPEN + ss.THOUGHT_CLOSE, ss.SCAFFOLD)

            # Custom chat_template.jinja is honored when jinja2.sandbox is available
            (tok_dir / "chat_template.jinja").write_text("CUSTOM:{{ messages[0]['content'] }}", encoding="utf-8")
            fake_jinja_sandbox = types.ModuleType("jinja2.sandbox")

            class _FakeEnv:
                def __init__(self, **_kwargs: Any) -> None:
                    pass

                def from_string(self, template_str: str):
                    class _FakeTemplate:
                        def render(self, **ctx: Any) -> str:
                            return f"CUSTOM:{ctx['messages'][0]['content']}"

                    return _FakeTemplate()

            fake_jinja_sandbox.ImmutableSandboxedEnvironment = _FakeEnv  # type: ignore[attr-defined]
            with mock.patch.dict(
                sys.modules,
                {"tokenizers": fake_tokenizers_mod, "jinja2.sandbox": fake_jinja_sandbox},
            ):
                tok_jinja, _ = tfs.load_tokenizer(str(tok_dir), backend="tokenizers")
            self.assertEqual(
                tok_jinja.apply_chat_template([{"role": "user", "content": "ok"}], tokenize=False),
                "CUSTOM:ok",
            )

            # Explicit backend="transformers" forces AutoTokenizer
            with mock.patch.dict(
                sys.modules,
                {"tokenizers": fake_tokenizers_mod, "transformers": fake_transformers_mod},
            ):
                _tok_tf, backend_tf = tfs.load_tokenizer(str(tok_dir), backend="transformers")
            self.assertEqual(backend_tf, "transformers")
            self.assertEqual(transformers_calls, [str(tok_dir)])

            # auto falls back to transformers when tokenizer.json is absent (e.g. HF repo ID)
            with mock.patch.dict(
                sys.modules,
                {"tokenizers": fake_tokenizers_mod, "transformers": fake_transformers_mod},
            ):
                _tok_hf, backend_hf = tfs.load_tokenizer(
                    "google/diffusiongemma-26B-A4B-it", backend="auto"
                )
            self.assertEqual(backend_hf, "transformers")

            # Explicit backend="tokenizers" fails fast when tokenizer.json is missing
            with self.assertRaises(RuntimeError):
                tfs.load_tokenizer("google/diffusiongemma-26B-A4B-it", backend="tokenizers")

            # Invalid backend name fails fast with ValueError
            with self.assertRaises(ValueError):
                tfs.load_tokenizer(str(tok_dir), backend="bogus")

            # Missing both backends produces actionable error mentioning tokenizers
            real_import = tfs.importlib.import_module

            def _missing_both(name: str, package: str | None = None):
                if name in ("tokenizers", "transformers"):
                    raise ImportError(f"no {name}")
                return real_import(name, package)

            with mock.patch.object(tfs.importlib, "import_module", side_effect=_missing_both):
                with self.assertRaises(RuntimeError) as err_ctx:
                    tfs.load_tokenizer(str(tok_dir), backend="auto")
            self.assertIn("pip install tokenizers", str(err_ctx.exception))

    def test_parse_addr_ipv4_ipv6_and_validation(self) -> None:
        self.assertEqual(tfs.parse_addr("127.0.0.1:8080"), ("127.0.0.1", 8080))
        self.assertEqual(tfs.parse_addr("localhost:9000"), ("localhost", 9000))
        self.assertEqual(tfs.parse_addr("[::1]:8080"), ("::1", 8080))
        self.assertEqual(tfs.parse_addr("[::]:8080"), ("::", 8080))
        for bad in ("127.0.0.1", "::1:8080", "[::1:8080", "[::1]", ":8080", "127.0.0.1:70000"):
            with self.assertRaises(ValueError, msg=f"expected failure for {bad!r}"):
                tfs.parse_addr(bad)

    def test_validate_listen_addr_requires_key_for_non_loopback(self) -> None:
        old_key = os.environ.pop("DGEM_SERVER_KEY", None)
        try:
            tfs.validate_listen_addr("127.0.0.1")
            tfs.validate_listen_addr("::1")
            tfs.validate_listen_addr("localhost")
            with self.assertRaises(ValueError):
                tfs.validate_listen_addr("0.0.0.0")
            with self.assertRaises(ValueError):
                tfs.validate_listen_addr("::")
            os.environ["DGEM_SERVER_KEY"] = "secret-token"
            tfs.validate_listen_addr("0.0.0.0")
        finally:
            if old_key is not None:
                os.environ["DGEM_SERVER_KEY"] = old_key
            else:
                os.environ.pop("DGEM_SERVER_KEY", None)

    def test_is_ready_line_rejects_already_and_not_ready(self) -> None:
        self.assertFalse(tfs.is_ready_line(""))
        self.assertFalse(tfs.is_ready_line("weights already cached"))
        self.assertFalse(tfs.is_ready_line("probe is not ready yet"))
        self.assertFalse(tfs.is_ready_line("model unready"))
        self.assertFalse(tfs.is_ready_line("waiting until ready"))
        self.assertFalse(tfs.is_ready_line("readying Metal kernels"))
        self.assertTrue(tfs.is_ready_line("READY"))
        self.assertTrue(tfs.is_ready_line("[turbo-fieldfare] probe ready (slots=16)"))

    def test_parse_seed_preserves_zero_and_rejects_bad_types(self) -> None:
        self.assertEqual(tfs.parse_seed({}), 42)
        self.assertEqual(tfs.parse_seed({"seed": None}), 42)
        self.assertEqual(tfs.parse_seed({"seed": 0}), 0)
        self.assertEqual(tfs.parse_seed({"seed": "0"}), 0)
        self.assertEqual(tfs.parse_seed({"seed": 7}), 7)
        for bad in (True, False, "abc", {}, [], 1.5):
            with self.assertRaises(ValueError, msg=f"expected failure for seed={bad!r}"):
                tfs.parse_seed({"seed": bad})

    def test_main_exits_nonzero_when_probe_fails_to_start(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_probe = _write_fake_probe(
                tmpdir,
                "import sys\nsys.stderr.write('boom: model corrupt\\n')\nsys.exit(3)\n",
            )
            fake_transformers = types.ModuleType("transformers")

            class _FakeAutoTokenizer:
                @staticmethod
                def from_pretrained(_path: str):
                    return _FakeTokenizer()

            fake_transformers.AutoTokenizer = _FakeAutoTokenizer  # type: ignore[attr-defined]
            with mock.patch.dict(sys.modules, {"transformers": fake_transformers}):
                started = time.monotonic()
                exit_code = tfs.main(
                    [
                        "--probe-bin",
                        bad_probe,
                        "--model",
                        tmpdir,
                        "--addr",
                        "127.0.0.1:0",
                    ]
                )
            elapsed = time.monotonic() - started
            self.assertEqual(exit_code, 1)
            self.assertLess(elapsed, 5.0)


class TestTurboFieldfareWorkerLifecycle(unittest.TestCase):
    def test_read_canvas_enforces_max_context_timeout_id_error_and_restart(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            marker = Path(tmpdir) / "starts.txt"
            probe_script = _write_fake_probe(
                tmpdir,
                f"""
import json, sys, time
from pathlib import Path
marker = Path({str(marker)!r})
count = int(marker.read_text()) + 1 if marker.exists() else 1
marker.write_text(str(count))
sys.stderr.write("cache already warm\\n")
sys.stderr.write("not ready yet\\n")
sys.stderr.flush()
sys.stderr.write("probe ready\\n")
sys.stderr.flush()
for raw in sys.stdin:
    req = json.loads(raw)
    tag = req["prompt_tokens"][0]
    if tag == 99:
        print(json.dumps({{"id": req["id"], "error": "context rejected"}}), flush=True)
    elif tag == 98:
        print(json.dumps({{"id": "wrong-id", "readout": {{"slots": []}}}}), flush=True)
    elif tag == 97:
        print("not-json", flush=True)
    elif tag == 96:
        time.sleep(5)
    elif tag == 95:
        sys.exit(2)
    else:
        print(json.dumps({{"id": req["id"], "readout": {{"slots": [], "starts": count}}}}), flush=True)
""",
            )
            worker = tfs.TurboFieldfareWorker(
                probe_bin=probe_script,
                model_dir=tmpdir,
                slots=16,
                chunk_tokens=256,
                max_context=10,
                read_timeout_s=0.3,
                start_timeout_s=5.0,
                restart_backoff_s=0.0,
            )
            try:
                worker.start()
                self.assertTrue(worker.ready)

                # Over max_context is rejected locally as ProbeRequestError (4xx) without killing probe.
                with self.assertRaises(tfs.ProbeRequestError):
                    worker.read_canvas([1] * 8, [0] * 4, [], [])
                self.assertTrue(worker.ready)

                # Probe error JSON raises ProbeRequestError (4xx) and keeps worker alive.
                with self.assertRaises(tfs.ProbeRequestError) as err_ctx:
                    worker.read_canvas([99], [0], [], [])
                self.assertIn("context rejected", str(err_ctx.exception))
                self.assertTrue(worker.ready)

                # Response id mismatch invalidates worker; next call auto-restarts it.
                with self.assertRaises(tfs.ProbeUnavailableError):
                    worker.read_canvas([98], [0], [], [])
                self.assertFalse(worker.ready)
                restarted = worker.read_canvas([1], [0], [], [])
                self.assertEqual(restarted["starts"], 2)

                # Malformed JSON invalidates worker; next call auto-restarts it.
                with self.assertRaises(tfs.ProbeUnavailableError):
                    worker.read_canvas([97], [0], [], [])
                restarted = worker.read_canvas([1], [0], [], [])
                self.assertEqual(restarted["starts"], 3)

                # Timeout invalidates hung worker without deadlocking; next call restarts.
                with self.assertRaises(tfs.ProbeUnavailableError):
                    worker.read_canvas([96], [0], [], [])
                self.assertFalse(worker.ready)
                restarted = worker.read_canvas([1], [0], [], [])
                self.assertEqual(restarted["starts"], 4)

                # Unexpected exit invalidates worker; next call restarts.
                with self.assertRaises(tfs.ProbeUnavailableError):
                    worker.read_canvas([95], [0], [], [])
                restarted = worker.read_canvas([1], [0], [], [])
                self.assertEqual(restarted["starts"], 5)
            finally:
                worker.close()
                self.assertFalse(worker.ready)


class TestTurboFieldfareServer(unittest.TestCase):
    def setUp(self) -> None:
        self._old_key = os.environ.pop("DGEM_SERVER_KEY", None)
        self._old_seed_token = os.environ.pop("DEFAULT_SEED_TOKEN", None)
        self.ss = tfs.load_structured_server()
        self.tok = _FakeTokenizer()
        self.worker = _MockWorker(ready=True)
        self.engine = tfs.TurboFieldfareEngine(
            ss=self.ss,
            tokenizer=self.tok,
            worker=self.worker,
            model_id="turbo-fieldfare/test-model",
            slots=16,
            chunk_tokens=256,
        )
        self.handler_cls = tfs.make_handler(self.engine, max_body_bytes=4096)
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), self.handler_cls)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)
        if self._old_key is not None:
            os.environ["DGEM_SERVER_KEY"] = self._old_key
        else:
            os.environ.pop("DGEM_SERVER_KEY", None)
        if self._old_seed_token is not None:
            os.environ["DEFAULT_SEED_TOKEN"] = self._old_seed_token
        else:
            os.environ.pop("DEFAULT_SEED_TOKEN", None)

    def _req(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        hdrs = {"Content-Type": "application/json"}
        if headers:
            hdrs.update(headers)
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}", data=data, headers=hdrs, method=method
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def _raw_http(self, payload: bytes) -> bytes:
        with socket.create_connection(("127.0.0.1", self.port), timeout=5) as sock:
            sock.settimeout(1.0)
            sock.sendall(payload)
            chunks: list[bytes] = []
            while True:
                try:
                    data = sock.recv(4096)
                except socket.timeout:
                    break
                if not data:
                    break
                chunks.append(data)
            return b"".join(chunks)

    def test_slot_recommendation_and_thrash_warning(self) -> None:
        self.assertEqual(tfs.recommend_expert_cache_slots(8 * 1024**3), 16)
        self.assertEqual(tfs.recommend_expert_cache_slots(16 * 1024**3), 16)
        self.assertEqual(tfs.recommend_expert_cache_slots(24 * 1024**3), 128)
        self.assertEqual(tfs.recommend_expert_cache_slots(32 * 1024**3), 128)
        self.assertIsNone(tfs.validate_slots_warning(16))
        self.assertIsNone(tfs.validate_slots_warning(128))
        self.assertIsNotNone(tfs.validate_slots_warning(32))
        self.assertIsNotNone(tfs.validate_slots_warning(64))

    def test_handler_sets_http_idle_timeout(self) -> None:
        self.assertEqual(self.handler_cls.protocol_version, "HTTP/1.1")
        self.assertEqual(self.handler_cls.timeout, 120.0)

    def test_health_ready_and_models_lifecycle(self) -> None:
        self.worker.ready = False
        code, ready_body = self._req("GET", "/ready")
        self.assertEqual(code, 503)
        self.assertFalse(ready_body["ready"])
        code, models_err = self._req("GET", "/v1/models")
        self.assertEqual(code, 503)
        self.assertIsInstance(models_err["error"], dict)
        code, health = self._req("GET", "/health")
        self.assertEqual(code, 200)
        self.assertEqual(health["engine"], "turbo-fieldfare")
        self.assertEqual(health["tokenizer_backend"], "custom")
        self.assertFalse(health["ready"])

        self.worker.ready = True
        code, ready_body = self._req("GET", "/ready")
        self.assertEqual(code, 200)
        self.assertTrue(ready_body["ready"])
        code, models = self._req("GET", "/v1/models")
        self.assertEqual(code, 200)
        self.assertEqual(models["data"][0]["id"], "turbo-fieldfare/test-model")

    def test_chat_completions_returns_lossless_logprobs_and_timing(self) -> None:
        schema = {
            "instructions": "Triage a support ticket.",
            "questions": [
                {"id": "urgent", "type": "boolean", "instructions": "Same-day urgent?"},
                {
                    "id": "team",
                    "type": "choice",
                    "instructions": "Owning team?",
                    "options": [
                        {"name": "billing", "description": "Invoices"},
                        {"name": "support", "description": "General"},
                        {"name": "engineering", "description": "Outages"},
                    ],
                },
            ],
            "samples": 1,
            "seed_token": "fixed",
        }
        code, resp = self._req(
            "POST",
            "/v1/chat/completions",
            {
                "model": "turbo-fieldfare/test-model",
                "messages": [
                    {"role": "system", "content": json.dumps(schema)},
                    {"role": "user", "content": "Double charged on invoice #42"},
                ],
            },
        )
        self.assertEqual(code, 200)
        parsed = json.loads(resp["choices"][0]["message"]["content"])
        self.assertEqual(parsed["answers"]["urgent"]["label"], "yes")
        self.assertEqual(parsed["answers"]["team"]["choice"], "billing")
        diag = parsed["diagnostics"]
        self.assertEqual(diag["engine"], "turbo-fieldfare")
        self.assertFalse(diag["constrained"])
        self.assertIn("yes", diag["questions"]["urgent"]["logprobs"])
        self.assertIn("billing", diag["questions"]["team"]["logprobs"])
        self.assertIn("engineering", diag["questions"]["team"]["logprobs"])
        self.assertAlmostEqual(diag["timing"]["prefill_ms"], 1420.5, places=1)
        self.assertAlmostEqual(diag["timing"]["denoise_ms"], 369.2, places=1)
        self.assertAlmostEqual(diag["timing"]["head_ms"], 10.3, places=1)
        self.assertEqual(diag["timing"]["reused_tokens"], 0)

    def test_chat_parity_developer_role_text_parts_and_non_ascii(self) -> None:
        schema = {
            "instructions": "Check.",
            "questions": [{"id": "ok", "type": "boolean", "instructions": "OK?"}],
        }
        # Accepts developer role and text-only content part list.
        code, _ = self._req(
            "POST",
            "/v1/chat/completions",
            {
                "messages": [
                    {"role": "developer", "content": json.dumps(schema)},
                    {"role": "user", "content": [{"type": "text", "text": "двойное списание"}]},
                ]
            },
        )
        self.assertEqual(code, 200)
        self.assertIn("двойное списание", self.tok.last_messages[-1]["content"])

        # Dict state preserves non-Latin characters (no \uXXXX escaping).
        code, _ = self._req(
            "POST",
            "/v1/chat/completions",
            {
                "messages": [
                    {"role": "system", "content": json.dumps(schema)},
                    {"role": "user", "content": {"msg": "двойное списание"}},
                ]
            },
        )
        self.assertEqual(code, 200)
        self.assertIn("двойное списание", self.tok.last_messages[-1]["content"])
        self.assertNotIn("\\u0434", self.tok.last_messages[-1]["content"])

        # Rejects != 2 messages.
        code, err = self._req(
            "POST",
            "/v1/chat/completions",
            {
                "messages": [
                    {"role": "system", "content": json.dumps(schema)},
                    {"role": "user", "content": "first"},
                    {"role": "user", "content": "second"},
                ]
            },
        )
        self.assertEqual(code, 400)
        self.assertEqual(err["error"]["type"], "invalid_request_error")

    def test_systemone_canonical_jev_contract_and_media_refusal(self) -> None:
        code, parsed = self._req(
            "POST",
            "/v1/systemone",
            {
                "instructions": "Check safety.",
                "state": {"command": "ls -la", "note": "проверка"},
                "questions": {
                    "safe": {
                        "type": "noul",
                        "instructions": "Safe?",
                        "criteria": {"true": "read-only", "false": "destructive"},
                    }
                },
                "samples": 1,
                "seed_token": "fixed",
            },
        )
        self.assertEqual(code, 200)
        self.assertEqual(parsed["model"], "turbo-fieldfare/test-model")
        self.assertIn("noul", parsed["answers"]["safe"])
        self.assertIn("input_tokens", parsed["usage"])
        self.assertIn("output_tokens", parsed["usage"])
        self.assertEqual(parsed["diagnostics"]["engine"], "turbo-fieldfare")
        self.assertIn("проверка", self.tok.last_messages[-1]["content"])

        # Legacy bespoke {schema, state} body is rejected with 422.
        code, err = self._req(
            "POST",
            "/v1/systemone",
            {
                "schema": {"questions": [{"id": "safe", "type": "boolean", "instructions": "Safe?"}]},
                "state": "ls -la",
            },
        )
        self.assertEqual(code, 422)
        self.assertEqual(err["error"]["type"], "validation_error")

        # Images and audio/video keys are rejected with 400 on /v1/systemone.
        code, err = self._req(
            "POST",
            "/v1/systemone",
            {
                "state": "inspect",
                "images": ["data:image/png;base64,AA=="],
                "questions": {"safe": {"type": "noul", "instructions": "Safe?"}},
            },
        )
        self.assertEqual(code, 400)
        self.assertIn("text-only", err["error"]["message"])

        code, err = self._req(
            "POST",
            "/v1/systemone",
            {
                "state": "listen",
                "audio": ["data:audio/wav;base64,AA=="],
                "questions": {"safe": {"type": "noul", "instructions": "Safe?"}},
            },
        )
        self.assertEqual(code, 400)
        self.assertEqual(err["error"]["type"], "invalid_request_error")

    def test_server_key_enforced_and_keepalive_body_drained(self) -> None:
        os.environ["DGEM_SERVER_KEY"] = "old-key,new-key"
        code, _ = self._req("GET", "/health")
        self.assertEqual(code, 200)
        code, _ = self._req("GET", "/v1/models")
        self.assertEqual(code, 200)
        code, err = self._req(
            "POST",
            "/v1/systemone",
            {"state": "test", "questions": {"ok": {"type": "noul", "instructions": "OK?"}}},
        )
        self.assertEqual(code, 401)
        self.assertEqual(err["error"]["type"], "authentication_error")

        # Smuggled request inside the body of a 401 POST must be drained, yielding only 1 response.
        smuggled = b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
        raw_req = (
            b"POST /v1/systemone HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Content-Type: application/json\r\n"
            + f"Content-Length: {len(smuggled)}\r\n".encode("ascii")
            + b"\r\n"
            + smuggled
        )
        raw_resp = self._raw_http(raw_req)
        self.assertEqual(raw_resp.count(b"HTTP/1.1 "), 1, raw_resp)
        self.assertTrue(raw_resp.startswith(b"HTTP/1.1 401 "))

        code, _ = self._req(
            "POST",
            "/v1/systemone",
            {"state": "test", "questions": {"ok": {"type": "noul", "instructions": "OK?"}}},
            headers={"X-DGem-Key": "new-key"},
        )
        self.assertEqual(code, 200)

    def test_http_input_guards_content_length_type_and_transfer_encoding(self) -> None:
        # text/plain cross-origin POST is rejected with 415.
        code, err = self._req(
            "POST",
            "/v1/systemone",
            {"state": "x", "questions": {"ok": {"type": "noul", "instructions": "OK?"}}},
            headers={"Content-Type": "text/plain"},
        )
        self.assertEqual(code, 415)
        self.assertEqual(err["error"]["type"], "invalid_request_error")

        # Negative Content-Length -> 400 + Connection: close.
        raw_neg = self._raw_http(
            b"POST /v1/systemone HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            b"Content-Type: application/json\r\nContent-Length: -5\r\n\r\n"
        )
        self.assertTrue(raw_neg.startswith(b"HTTP/1.1 400 "), raw_neg)
        self.assertIn(b"Connection: close", raw_neg)

        # Oversized Content-Length -> 413 + Connection: close.
        raw_big = self._raw_http(
            b"POST /v1/systemone HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            b"Content-Type: application/json\r\nContent-Length: 99999\r\n\r\n"
        )
        self.assertTrue(raw_big.startswith(b"HTTP/1.1 413 "), raw_big)
        self.assertIn(b"Connection: close", raw_big)

        # Transfer-Encoding -> 400 + Connection: close.
        raw_te = self._raw_http(
            b"POST /v1/systemone HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            b"Content-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n"
        )
        self.assertTrue(raw_te.startswith(b"HTTP/1.1 400 "), raw_te)
        self.assertIn(b"Connection: close", raw_te)

        # Empty POST /ready works without Content-Type.
        raw_ready = self._raw_http(
            b"POST /ready HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        )
        self.assertTrue(raw_ready.startswith(b"HTTP/1.1 200 "), raw_ready)

    def test_refuses_multimodal_think_steps_and_bad_seed_with_4xx(self) -> None:
        schema = {
            "instructions": "Check image.",
            "questions": [{"id": "ok", "type": "boolean", "instructions": "OK?"}],
        }
        code, body = self._req(
            "POST",
            "/v1/chat/completions",
            {
                "messages": [
                    {"role": "system", "content": json.dumps(schema)},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "inspect"},
                            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                        ],
                    },
                ]
            },
        )
        self.assertEqual(code, 400)
        self.assertIn("text-only", body["error"]["message"])

        # think > 0 -> 422 on /v1/systemone.
        code, body = self._req(
            "POST",
            "/v1/systemone",
            {
                "think": 32,
                "state": "hello",
                "questions": {"ok": {"type": "noul", "instructions": "OK?"}},
            },
        )
        self.assertEqual(code, 422)
        self.assertIn("think", body["error"]["message"])

        # steps > 1 -> 422 on /v1/systemone, 400 on /v1/chat/completions.
        code, body = self._req(
            "POST",
            "/v1/systemone",
            {
                "steps": 4,
                "state": "hello",
                "questions": {"ok": {"type": "noul", "instructions": "OK?"}},
            },
        )
        self.assertEqual(code, 422)
        self.assertIn("steps", body["error"]["message"])

        schema_steps = dict(schema, steps=4)
        code, body = self._req(
            "POST",
            "/v1/chat/completions",
            {
                "messages": [
                    {"role": "system", "content": json.dumps(schema_steps)},
                    {"role": "user", "content": "hello"},
                ]
            },
        )
        self.assertEqual(code, 400)
        self.assertIn("steps", body["error"]["message"])

        # Non-integer / non-scalar seed -> 422 on /v1/systemone, 400 on chat (never unhandled/500).
        code, body = self._req(
            "POST",
            "/v1/systemone",
            {
                "seed": "not-an-int",
                "state": "hello",
                "questions": {"ok": {"type": "noul", "instructions": "OK?"}},
            },
        )
        self.assertEqual(code, 422)
        self.assertIn("seed", body["error"]["message"])

        code, body = self._req(
            "POST",
            "/v1/chat/completions",
            {
                "seed": {"nested": 1},
                "messages": [
                    {"role": "system", "content": json.dumps(schema)},
                    {"role": "user", "content": "hello"},
                ],
            },
        )
        self.assertEqual(code, 400)
        self.assertIn("seed", body["error"]["message"])

        # Over max_context and probe error JSON map to 422 (never 500).
        self.worker.max_context = 5
        code, body = self._req(
            "POST",
            "/v1/systemone",
            {"state": "hello world", "questions": {"ok": {"type": "noul", "instructions": "OK?"}}},
        )
        self.assertEqual(code, 422)
        self.assertIn("max_context", body["error"]["message"])
        self.worker.max_context = 4096

        self.worker.probe_error = "bad canvas width"
        code, body = self._req(
            "POST",
            "/v1/systemone",
            {"state": "hello", "questions": {"ok": {"type": "noul", "instructions": "OK?"}}},
        )
        self.assertEqual(code, 422)
        self.assertIn("bad canvas width", body["error"]["message"])

    def test_timing_accumulates_across_worker_threads_and_handles_nulls(self) -> None:
        # samples=2 spawns read_many() child threads.
        code, parsed = self._req(
            "POST",
            "/v1/systemone",
            {
                "state": "ls -la",
                "samples": 2,
                "questions": {"safe": {"type": "noul", "instructions": "Safe?"}},
            },
        )
        self.assertEqual(code, 200)
        timing = parsed["diagnostics"]["timing"]
        self.assertAlmostEqual(timing["prefill_ms"], 2841.0, places=1)
        self.assertAlmostEqual(timing["denoise_ms"], 738.4, places=1)
        self.assertAlmostEqual(timing["head_ms"], 20.6, places=1)

        # isolate="all" with 2 questions spawns ThreadPoolExecutor workers.
        code, parsed_iso = self._req(
            "POST",
            "/v1/systemone",
            {
                "state": "ls -la",
                "samples": 1,
                "isolate": "all",
                "questions": {
                    "safe": {"type": "noul", "instructions": "Safe?"},
                    "auth": {"type": "noul", "instructions": "Authorized?"},
                },
            },
        )
        self.assertEqual(code, 200)
        iso_timing = parsed_iso["diagnostics"]["timing"]
        self.assertAlmostEqual(iso_timing["prefill_ms"], 2841.0, places=1)
        self.assertAlmostEqual(iso_timing["denoise_ms"], 738.4, places=1)
        self.assertAlmostEqual(iso_timing["head_ms"], 20.6, places=1)

        # Explicit null timing values do not raise TypeError / HTTP 500.
        self.worker.null_timings = True
        code, parsed_null = self._req(
            "POST",
            "/v1/systemone",
            {
                "state": "ls -la",
                "samples": 1,
                "questions": {"safe": {"type": "noul", "instructions": "Safe?"}},
            },
        )
        self.assertEqual(code, 200)
        self.assertEqual(parsed_null["diagnostics"]["timing"]["prefill_ms"], 0.0)

    def test_inflight_limit_returns_503_overloaded(self) -> None:
        limited_worker = _MockWorker(ready=True, delay_s=0.35)
        limited_engine = tfs.TurboFieldfareEngine(
            ss=self.ss,
            tokenizer=self.tok,
            worker=limited_worker,
            model_id="turbo-fieldfare/test-model",
            max_inflight=1,
            inflight_wait_s=0.05,
        )
        limited_server = ThreadingHTTPServer(("127.0.0.1", 0), tfs.make_handler(limited_engine))
        port = limited_server.server_address[1]
        server_thread = threading.Thread(target=limited_server.serve_forever, daemon=True)
        server_thread.start()
        try:
            payload = json.dumps(
                {"state": "work", "questions": {"ok": {"type": "noul", "instructions": "OK?"}}}
            ).encode("utf-8")

            def _call() -> tuple[int, dict[str, Any]]:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/systemone",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=10) as resp:
                        return resp.status, json.loads(resp.read().decode("utf-8"))
                except urllib.error.HTTPError as err:
                    return err.code, json.loads(err.read().decode("utf-8"))

            results: list[tuple[int, dict[str, Any]]] = []
            first = threading.Thread(target=lambda: results.append(_call()))
            first.start()
            time.sleep(0.05)
            second_code, second_body = _call()
            first.join(timeout=5)
            self.assertEqual(second_code, 503)
            self.assertEqual(second_body["error"]["type"], "overloaded")
            self.assertEqual(results[0][0], 200)
        finally:
            limited_server.shutdown()
            limited_server.server_close()
            server_thread.join(timeout=5)

    def test_models_probe_nonblocking_during_inference(self) -> None:
        self.worker.delay_s = 0.4
        done = threading.Event()
        infer_result: dict[str, Any] = {}

        def _run_infer() -> None:
            code, body = self._req(
                "POST",
                "/v1/systemone",
                {
                    "state": "work",
                    "questions": {"ok": {"type": "noul", "instructions": "OK?"}},
                },
            )
            infer_result["code"] = code
            infer_result["body"] = body
            done.set()

        worker_thread = threading.Thread(target=_run_infer)
        worker_thread.start()
        time.sleep(0.05)
        started = time.monotonic()
        code, _ = self._req("GET", "/v1/models")
        probe_ms = (time.monotonic() - started) * 1000.0
        self.assertEqual(code, 200)
        self.assertLess(probe_ms, 250.0, f"/v1/models blocked behind inference ({probe_ms:.1f}ms)")
        worker_thread.join(timeout=5)
        self.assertTrue(done.is_set())
        self.assertEqual(infer_result["code"], 200)

    def test_canvas_step_64_fixed_default_random_tokens_and_env_override(self) -> None:
        code, parsed = self._req(
            "POST",
            "/v1/systemone",
            {
                "state": "ls -la",
                "samples": 1,
                "questions": {"safe": {"type": "noul", "instructions": "Safe?"}},
            },
        )
        self.assertEqual(code, 200)
        self.assertEqual(parsed["diagnostics"]["seed_token"], "fixed")
        first_call = self.worker.calls[0]
        self.assertEqual(first_call["canvas_len"], 64)
        for row in first_call["mask_rows"]:
            self.assertEqual(first_call["canvas_tokens"][row], self.ss.PAD)

        # Explicit seed_token="random" honors distinct seeds (including seed=0 vs seed=7).
        code_zero, parsed_zero = self._req(
            "POST",
            "/v1/systemone",
            {
                "state": "ls -la",
                "samples": 1,
                "seed": 0,
                "seed_token": "random",
                "questions": {"safe": {"type": "noul", "instructions": "Safe?"}},
            },
        )
        code_seven, _ = self._req(
            "POST",
            "/v1/systemone",
            {
                "state": "ls -la",
                "samples": 1,
                "seed": 7,
                "seed_token": "random",
                "questions": {"safe": {"type": "noul", "instructions": "Safe?"}},
            },
        )
        code_42, _ = self._req(
            "POST",
            "/v1/systemone",
            {
                "state": "ls -la",
                "samples": 1,
                "seed": 42,
                "seed_token": "random",
                "questions": {"safe": {"type": "noul", "instructions": "Safe?"}},
            },
        )
        self.assertEqual(code_zero, 200)
        self.assertEqual(code_seven, 200)
        self.assertEqual(code_42, 200)
        self.assertEqual(parsed_zero["diagnostics"]["seed_token"], "random")
        call_zero, call_seven, call_42 = self.worker.calls[-3:]
        row_idx = call_zero["mask_rows"][0]
        # seed=0 must not be coerced to 42, and random seed tokens must not stay pinned to PAD.
        self.assertNotEqual(call_zero["canvas_tokens"][row_idx], call_42["canvas_tokens"][row_idx])
        self.assertNotEqual(
            {
                call_zero["canvas_tokens"][row_idx],
                call_seven["canvas_tokens"][row_idx],
                call_42["canvas_tokens"][row_idx],
            },
            {self.ss.PAD},
        )

        # Operator DEFAULT_SEED_TOKEN env var is respected when set.
        os.environ["DEFAULT_SEED_TOKEN"] = "random"
        tfs.TurboFieldfareEngine(ss=self.ss, tokenizer=self.tok, worker=self.worker)
        self.assertEqual(self.ss.DEFAULT_SEED_TOKEN, "random")

        os.environ["DEFAULT_SEED_TOKEN"] = "bogus"
        with self.assertRaises(ValueError):
            tfs.TurboFieldfareEngine(ss=self.ss, tokenizer=self.tok, worker=self.worker)

    def test_reused_tokens_accumulates_across_isolated_and_multi_sample_reads(self) -> None:
        # Vary reusedTokens across the 4 worker reads ([12, 32, 8, 24]) so a plain
        # assignment instead of max() would fail (returning 24 instead of 32).
        self.worker.reused_tokens_seq = [12, 32, 8, 24]
        self.worker._reused_seq_idx = 0
        code, parsed = self._req(
            "POST",
            "/v1/systemone",
            {
                "state": "ls -la",
                "isolate": "all",
                "samples": 2,
                "questions": {
                    "safe": {"type": "noul", "instructions": "Safe?"},
                    "clean": {"type": "noul", "instructions": "Clean?"},
                },
            },
        )
        self.assertEqual(code, 200)
        timing = parsed["diagnostics"]["timing"]
        # 2 isolated questions * 2 samples run on worker threads; reused_tokens tracks the
        # max per-read prefix hit on the same single-read basis as prompt_tokens (never >100%).
        self.assertEqual(timing["reused_tokens"], 32)
        self.assertLessEqual(timing["reused_tokens"], timing["prompt_tokens"])

        # Oversized reusedTokens from a probe is clamped to prompt_tokens (<= 100% hit rate).
        self.worker.reused_tokens_seq = None
        self.worker.reused_tokens = 99999
        code_clamp, parsed_clamp = self._req(
            "POST",
            "/v1/systemone",
            {
                "state": "ls -la",
                "samples": 1,
                "questions": {"safe": {"type": "noul", "instructions": "Safe?"}},
            },
        )
        self.assertEqual(code_clamp, 200)
        self.assertEqual(
            parsed_clamp["diagnostics"]["timing"]["reused_tokens"],
            parsed_clamp["diagnostics"]["timing"]["prompt_tokens"],
        )

        # Explicit JSON null for reusedTokens produces 0 cleanly without HTTP 500.
        self.worker.null_timings = True
        code_null, parsed_null = self._req(
            "POST",
            "/v1/systemone",
            {
                "state": "ls -la",
                "samples": 1,
                "questions": {"safe": {"type": "noul", "instructions": "Safe?"}},
            },
        )
        self.assertEqual(code_null, 200)
        self.assertEqual(parsed_null["diagnostics"]["timing"]["reused_tokens"], 0)


if __name__ == "__main__":
    unittest.main()
