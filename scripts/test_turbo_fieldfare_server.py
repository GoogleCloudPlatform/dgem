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
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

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
            tid = len(self._vocab)
            self._vocab[tok] = tid
            self._rev[tid] = tok
        return self._vocab[tok]

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self._vocab:
            return [self._vocab[text]]
        return [self._intern(m) for m in self._TOKEN_RE.findall(text)]

    def decode(self, ids: list[int]) -> str:
        return "".join(self._rev.get(int(i), "?") for i in ids)

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        tokenize: bool = True,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> list[int] | str:
        joined = "\n".join(f"{m['role']}:{m['content']}" for m in messages)
        if not tokenize:
            return joined
        return self.encode(joined)


class _MockWorker:
    """In-memory mock of TurboFieldfareWorker with optional artificial latency."""

    def __init__(self, ready: bool = True, delay_s: float = 0.0) -> None:
        self.ready = ready
        self.delay_s = delay_s
        self.calls: list[dict[str, Any]] = []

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
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        self.calls.append(
            {
                "prompt_len": len(prompt_tokens),
                "canvas_len": len(canvas_tokens),
                "canvas_tokens": list(canvas_tokens),
                "mask_rows": list(mask_rows),
                "candidate_token_ids": [list(c) for c in candidate_token_ids],
            }
        )
        slots = []
        for row, cids in zip(mask_rows, candidate_token_ids):
            # Assign deterministic decreasing logprobs favoring candidate 0 (e.g. -0.1, -2.3, -3.5, ...)
            raw_lps = [-0.1 if i == 0 else -2.3 - 0.5 * i for i in range(len(cids))]
            full_probs = [math.exp(lp) for lp in raw_lps]
            lm = sum(full_probs)
            norm = [p / lm for p in full_probs]
            slots.append(
                {
                    "row": row,
                    "candidateTokenIDs": cids,
                    "candidateLogits": [lp + 10.0 for lp in raw_lps],
                    "candidateLogprobs": raw_lps,
                    "candidateFullProbs": full_probs,
                    "candidateNormalizedProbs": norm,
                    "labelMass": lm,
                    "topTokens": [
                        {"tokenID": cid, "logit": lp + 10.0, "prob": p}
                        for cid, lp, p in zip(cids[:top_k], raw_lps[:top_k], full_probs[:top_k])
                    ],
                }
            )
        return {
            "prefillMs": 1420.5,
            "denoiseMs": 369.2,
            "headMs": 10.3,
            "promptTokens": len(prompt_tokens),
            "canvasTokens": len(canvas_tokens),
            "slots": slots,
        }


class TestTurboFieldfareServer(unittest.TestCase):
    def setUp(self) -> None:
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
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), tfs.make_handler(self.engine))
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self._old_key = os.environ.pop("DGEM_SERVER_KEY", None)

    def tearDown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)
        if self._old_key is not None:
            os.environ["DGEM_SERVER_KEY"] = self._old_key
        else:
            os.environ.pop("DGEM_SERVER_KEY", None)

    def _req(
        self,
        method: str,
        path: str,
        body: dict | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict]:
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

    def test_slot_recommendation_and_thrash_warning(self) -> None:
        self.assertEqual(tfs.recommend_expert_cache_slots(8 * 1024**3), 16)
        self.assertEqual(tfs.recommend_expert_cache_slots(16 * 1024**3), 16)
        self.assertEqual(tfs.recommend_expert_cache_slots(24 * 1024**3), 128)
        self.assertEqual(tfs.recommend_expert_cache_slots(32 * 1024**3), 128)
        self.assertIsNone(tfs.validate_slots_warning(16))
        self.assertIsNone(tfs.validate_slots_warning(128))
        self.assertIsNotNone(tfs.validate_slots_warning(32))
        self.assertIsNotNone(tfs.validate_slots_warning(64))

    def test_health_ready_and_models_lifecycle(self) -> None:
        self.worker.ready = False
        code, ready_body = self._req("GET", "/ready")
        self.assertEqual(code, 503)
        self.assertFalse(ready_body["ready"])
        code, _ = self._req("GET", "/v1/models")
        self.assertEqual(code, 503)
        code, health = self._req("GET", "/health")
        self.assertEqual(code, 200)
        self.assertEqual(health["engine"], "turbo-fieldfare")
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
        # Lossless diagnostic logprobs preserved for post-hoc temperature scaling
        self.assertIn("yes", diag["questions"]["urgent"]["logprobs"])
        self.assertIn("billing", diag["questions"]["team"]["logprobs"])
        self.assertIn("engineering", diag["questions"]["team"]["logprobs"])
        self.assertAlmostEqual(diag["timing"]["prefill_ms"], 1420.5, places=1)
        self.assertAlmostEqual(diag["timing"]["denoise_ms"], 369.2, places=1)
        self.assertAlmostEqual(diag["timing"]["head_ms"], 10.3, places=1)
        self.assertEqual(diag["timing"]["reused_tokens"], 0)

    def test_systemone_direct_route(self) -> None:
        code, parsed = self._req(
            "POST",
            "/v1/systemone",
            {
                "schema": {
                    "instructions": "Check safety.",
                    "questions": [{"id": "safe", "type": "boolean", "instructions": "Safe?"}],
                    "samples": 1,
                    "seed_token": "fixed",
                },
                "state": {"command": "ls -la"},
            },
        )
        self.assertEqual(code, 200)
        self.assertEqual(parsed["answers"]["safe"]["label"], "yes")
        self.assertEqual(parsed["diagnostics"]["engine"], "turbo-fieldfare")

    def test_server_key_enforced_on_post_only(self) -> None:
        os.environ["DGEM_SERVER_KEY"] = "old-key,new-key"
        code, _ = self._req("GET", "/health")
        self.assertEqual(code, 200)
        code, _ = self._req("GET", "/v1/models")
        self.assertEqual(code, 200)
        code, _ = self._req("POST", "/v1/systemone", {"schema": {}, "state": ""})
        self.assertEqual(code, 401)
        code, _ = self._req(
            "POST",
            "/v1/systemone",
            {
                "schema": {
                    "instructions": "Check.",
                    "questions": [{"id": "ok", "type": "boolean", "instructions": "OK?"}],
                },
                "state": "test",
            },
            headers={"X-DGem-Key": "new-key"},
        )
        self.assertEqual(code, 200)

    def test_refuses_multimodal_and_think_with_4xx(self) -> None:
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
        self.assertIn("text-only", body["error"])

        code, body = self._req(
            "POST",
            "/v1/systemone",
            {
                "schema": {
                    "instructions": "Think.",
                    "think": 32,
                    "questions": [{"id": "ok", "type": "boolean", "instructions": "OK?"}],
                },
                "state": "hello",
            },
        )
        self.assertEqual(code, 422)
        self.assertIn("think", body["error"])

    def test_models_probe_nonblocking_during_inference(self) -> None:
        self.worker.delay_s = 0.4
        done = threading.Event()
        infer_result: dict[str, Any] = {}

        def _run_infer() -> None:
            code, body = self._req(
                "POST",
                "/v1/systemone",
                {
                    "schema": {
                        "instructions": "Slow.",
                        "questions": [{"id": "ok", "type": "boolean", "instructions": "OK?"}],
                    },
                    "state": "work",
                },
            )
            infer_result["code"] = code
            infer_result["body"] = body
            done.set()

        t = threading.Thread(target=_run_infer)
        t.start()
        time.sleep(0.05)
        t0 = time.monotonic()
        code, _ = self._req("GET", "/v1/models")
        probe_ms = (time.monotonic() - t0) * 1000.0
        self.assertEqual(code, 200)
        self.assertLess(probe_ms, 250.0, f"/v1/models blocked behind inference ({probe_ms:.1f}ms)")
        t.join(timeout=5)
        self.assertTrue(done.is_set())
        self.assertEqual(infer_result["code"], 200)

    def test_canvas_step_64_and_fixed_seed_token_defaults(self) -> None:
        # Schema intentionally omits seed_token and has only 1 short boolean question.
        code, parsed = self._req(
            "POST",
            "/v1/systemone",
            {
                "schema": {
                    "instructions": "Check safety.",
                    "questions": [{"id": "safe", "type": "boolean", "instructions": "Safe?"}],
                    "samples": 1,
                },
                "state": "ls -la",
            },
        )
        self.assertEqual(code, 200)
        self.assertEqual(parsed["diagnostics"]["seed_token"], "fixed")
        self.assertEqual(len(self.worker.calls), 1)
        call = self.worker.calls[0]
        self.assertEqual(call["canvas_len"], 64)
        for row in call["mask_rows"]:
            self.assertEqual(call["canvas_tokens"][row], self.ss.PAD)

        # Explicit seed_token="random" is still honored when requested by the caller.
        code, parsed_rand = self._req(
            "POST",
            "/v1/systemone",
            {
                "schema": {
                    "instructions": "Check safety.",
                    "seed_token": "random",
                    "questions": [{"id": "safe", "type": "boolean", "instructions": "Safe?"}],
                    "samples": 1,
                },
                "state": "ls -la",
            },
        )
        self.assertEqual(code, 200)
        self.assertEqual(parsed_rand["diagnostics"]["seed_token"], "random")
        self.assertEqual(self.worker.calls[-1]["canvas_len"], 64)


if __name__ == "__main__":
    unittest.main()
