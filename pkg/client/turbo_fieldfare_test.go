// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package client

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"math"
	"net/http"
	"net/http/httptest"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestTurboFieldfareClientDecideAndLosslessLogprobs(t *testing.T) {
	t.Setenv("DGEM_SERVER_KEY", "tf-local-key")

	var gotServerKey string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotServerKey = r.Header.Get(ServerKeyHeader)
		if r.URL.Path != "/v1/chat/completions" {
			http.NotFound(w, r)
			return
		}
		// Simulate turbo_fieldfare_server.py returning lossless deep-tail diagnostic logprobs
		// alongside SSD-streaming timing breakdown (prefill_ms, denoise_ms, head_ms).
		decisionPayload := map[string]any{
			"answers": map[string]any{
				"urgent": map[string]any{
					"type":       "noul",
					"label":      "yes",
					"confidence": 0.999999,
					"noul":       0.999999,
					"probabilities": map[string]float64{
						"yes": 1.0,
						"no":  0.0, // underflowed in rounded probabilities; exact value lives in diagnostics.questions.urgent.logprobs
					},
				},
				"team": map[string]any{
					"type":       "choice",
					"label":      "A",
					"choice":     "billing",
					"confidence": 0.90,
					"probabilities": map[string]float64{
						"billing":     0.90,
						"support":     0.08,
						"engineering": 0.02,
					},
				},
			},
			"diagnostics": map[string]any{
				"steps":       1,
				"layout":      "document_first",
				"engine":      "turbo-fieldfare",
				"constrained": false,
				"timing": map[string]any{
					"total_ms":      1980.0,
					"reads":         1,
					"prefill_ms":    1600.5,
					"denoise_ms":    369.2,
					"head_ms":       10.3,
					"prompt_tokens": 258,
					"reused_tokens": 0,
				},
				"questions": map[string]any{
					"urgent": map[string]any{
						"entropy":         0.0001,
						"label_mass":      0.62,
						"argmax_is_label": true,
						"logprobs": map[string]float64{
							"yes": 0.0,
							"no":  -20.0,
						},
					},
					"team": map[string]any{
						"entropy":         0.38,
						"label_mass":      0.58,
						"argmax_is_label": true,
						"logprobs": map[string]float64{
							"billing":     0.0,
							"support":     math.Log(0.08 / 0.90),
							"engineering": math.Log(0.02 / 0.90),
						},
					},
				},
			},
		}
		contentBytes, _ := json.Marshal(decisionPayload)
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id":      "chatcmpl-tf-1",
			"object":  "chat.completion",
			"model":   "turbo-fieldfare/diffusiongemma-26b-a4b-it",
			"choices": []map[string]any{{"index": 0, "message": map[string]string{"role": "assistant", "content": string(contentBytes)}}},
		})
	}))
	defer srv.Close()

	// Verify default timeout accommodates SSD-streaming multi-read latency (>= 60s).
	c := NewClient(srv.URL+"/v1", "", 0)
	if c.HTTPClient.Timeout < 60*time.Second {
		t.Fatalf("default client timeout %v is too short for SSD-streaming local reads (want >= 60s)", c.HTTPClient.Timeout)
	}

	resp, stats, err := c.Decide(context.Background(), `{"questions":[{"id":"urgent","type":"boolean","instructions":"Urgent?"}]}`, "Double charged")
	if err != nil {
		t.Fatalf("Decide failed: %v", err)
	}
	if gotServerKey != "tf-local-key" {
		t.Errorf("X-DGem-Key = %q, want %q", gotServerKey, "tf-local-key")
	}
	if stats == nil || stats.WallTime < 0 {
		t.Fatalf("expected non-nil RequestStats, got %+v", stats)
	}
	if resp.Answers["urgent"].Label != "yes" {
		t.Errorf("urgent label = %q, want yes", resp.Answers["urgent"].Label)
	}
	if resp.Answers["team"].Choice != "billing" {
		t.Errorf("team choice = %q, want billing", resp.Answers["team"].Choice)
	}
	if resp.Diagnostics.Timing.PrefillMs < 1500 || resp.Diagnostics.Timing.DenoiseMs < 300 {
		t.Errorf("unexpected timing breakdown: %+v", resp.Diagnostics.Timing)
	}

	// Verify lossless diagnostic logprobs drive ApplyTemperature cleanly (without probability clamping artifacts).
	resp.ApplyTemperature(Temperature{All: 2.0})
	// With logprobs {yes: 0, no: -20} and T=2.0, scaled P(no) = exp(-10) / (1 + exp(-10)) ~= 4.54e-5.
	wantNo := math.Exp(-10.0) / (1.0 + math.Exp(-10.0))
	gotNo := resp.Answers["urgent"].Probabilities["no"]
	if math.Abs(gotNo-wantNo) > 1e-6 {
		t.Errorf("post-temperature P(no) = %.8f, want %.8f (lossless logprobs not used)", gotNo, wantNo)
	}
}

func TestTurboFieldfareClientSurfaces400OnTextOnlyRefusal(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		_ = json.NewEncoder(w).Encode(map[string]any{
			"error": map[string]string{
				"message": "turbo-fieldfare local engine is text-only and does not accept image/audio/video state parts",
				"type":    "invalid_request_error",
			},
		})
	}))
	defer srv.Close()

	c := NewClient(srv.URL+"/v1", "", 10*time.Second)
	_, _, err := c.Decide(context.Background(), `{"questions":[{"id":"ok","type":"boolean","instructions":"OK?"}]}`, "check", "data:image/png;base64,iVBORw0KGgo=")
	if err == nil {
		t.Fatal("expected HTTP 400 error from text-only engine refusal, got nil")
	}
	var he *HTTPError
	if !errors.As(err, &he) || he.StatusCode != http.StatusBadRequest {
		t.Fatalf("expected *HTTPError with 400, got %T: %v", err, err)
	}
}

func TestTurboFieldfarePythonAdapterContract(t *testing.T) {
	pyBin, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("python3 not installed")
	}
	if err := exec.Command(pyBin, "-c", "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)").Run(); err != nil {
		t.Skip("python3 >= 3.10 required for turbo_fieldfare_server.py")
	}
	scriptsDir, err := filepath.Abs(filepath.Join("..", "..", "scripts"))
	if err != nil {
		t.Fatalf("resolve scripts dir: %v", err)
	}
	harness := `
import sys
from http.server import ThreadingHTTPServer
sys.path.insert(0, sys.argv[1])
import turbo_fieldfare_server as tfs
import test_turbo_fieldfare_server as ttfs
ss = tfs.load_structured_server()
eng = tfs.TurboFieldfareEngine(ss, ttfs._FakeTokenizer(), ttfs._MockWorker(ready=True), model_id="turbo-fieldfare/contract-test")
srv = ThreadingHTTPServer(("127.0.0.1", 0), tfs.make_handler(eng))
print(f"http://127.0.0.1:{srv.server_address[1]}/v1", flush=True)
srv.serve_forever()
`
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, pyBin, "-c", harness, scriptsDir)
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		t.Fatalf("stdout pipe: %v", err)
	}
	if err := cmd.Start(); err != nil {
		t.Fatalf("start python adapter harness: %v", err)
	}
	defer func() {
		cancel()
		_ = cmd.Wait()
	}()

	line, err := bufio.NewReader(stdout).ReadString('\n')
	if err != nil {
		t.Fatalf("read adapter URL: %v", err)
	}
	baseURL := strings.TrimSpace(line)

	c := NewClient(baseURL, "", 10*time.Second)
	schema := `{"instructions":"Triage.","samples":2,"questions":[{"id":"urgent","type":"boolean","instructions":"Urgent?"}]}`
	resp, _, err := c.Decide(ctx, schema, "Double charged")
	if err != nil {
		t.Fatalf("client.Decide against real turbo_fieldfare_server.py failed: %v", err)
	}
	if resp.Answers["urgent"].Label != "yes" {
		t.Errorf("urgent label = %q, want yes", resp.Answers["urgent"].Label)
	}
	if resp.Diagnostics.Timing.PrefillMs < 2800 {
		t.Errorf("expected summed multi-sample prefill_ms >= 2800, got %v", resp.Diagnostics.Timing.PrefillMs)
	}
	if _, ok := resp.Diagnostics.Questions["urgent"].Logprobs["yes"]; !ok {
		t.Errorf("missing lossless logprob for urgent.yes: %+v", resp.Diagnostics.Questions["urgent"].Logprobs)
	}
}
