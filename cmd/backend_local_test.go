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

package cmd

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/spf13/viper"
)

func TestIsLoopbackURL(t *testing.T) {
	loopbacks := []string{
		"http://127.0.0.1:8080/v1",
		"http://localhost:8090/api/decide",
		"http://[::1]:8080",
		"http://0.0.0.0:8080",
		"127.0.0.1:8080",
	}
	for _, u := range loopbacks {
		if !isLoopbackURL(u) {
			t.Errorf("expected %q to be recognized as loopback URL", u)
		}
	}

	nonLoopbacks := []string{
		"https://dgemma-example-uc.a.run.app/v1",
		"https://gateway.example.com/v1",
		"https://us-central1-aiplatform.googleapis.com/v1/projects/foo/locations/us-central1/endpoints/123:rawPredict",
	}
	for _, u := range nonLoopbacks {
		if isLoopbackURL(u) {
			t.Errorf("expected %q NOT to be recognized as loopback URL", u)
		}
	}
}

func TestResolveBackendTargetLocal(t *testing.T) {
	backendConfigMu.Lock()
	origDefB := serveDefaultBackend
	origLocURL := serveLocalURL
	serveDefaultBackend = "vertex_first"
	serveLocalURL = "http://127.0.0.1:8080/v1"
	backendConfigMu.Unlock()
	defer func() {
		backendConfigMu.Lock()
		serveDefaultBackend = origDefB
		serveLocalURL = origLocURL
		backendConfigMu.Unlock()
	}()

	ctx := context.Background()

	// 1. Explicit "local" request
	target, targetURL, err := resolveBackendTargetFromParams(ctx, "local", "")
	if err != nil {
		t.Fatalf("unexpected error resolving local backend: %v", err)
	}
	if target != "local" {
		t.Errorf("expected target 'local', got %q", target)
	}
	if targetURL != "http://127.0.0.1:8080/v1" {
		t.Errorf("expected targetURL 'http://127.0.0.1:8080/v1', got %q", targetURL)
	}

	// 2. Default backend set to "local"
	backendConfigMu.Lock()
	serveDefaultBackend = "local"
	backendConfigMu.Unlock()

	target, targetURL, err = resolveBackendTargetFromParams(ctx, "", "")
	if err != nil {
		t.Fatalf("unexpected error resolving empty backend with local default: %v", err)
	}
	if target != "local" {
		t.Errorf("expected target 'local' from default, got %q", target)
	}
	if targetURL != "http://127.0.0.1:8080/v1" {
		t.Errorf("expected targetURL 'http://127.0.0.1:8080/v1', got %q", targetURL)
	}

	// 3. Fallback to Cloud Run when unknown requested mode and default is cloudrun
	backendConfigMu.Lock()
	serveDefaultBackend = "cloudrun"
	backendConfigMu.Unlock()
	viper.Set("url", "https://dgemma-test.run.app/v1")

	target, targetURL, err = resolveBackendTargetFromParams(ctx, "cloudrun", "")
	if err != nil {
		t.Fatalf("unexpected error resolving cloudrun: %v", err)
	}
	if target != "cloudrun" {
		t.Errorf("expected target 'cloudrun', got %q", target)
	}
	if targetURL != "https://dgemma-test.run.app/v1" {
		t.Errorf("expected cloudrun targetURL, got %q", targetURL)
	}
}

func TestCheckHealthAndGPUStatusForBackendLocal(t *testing.T) {
	// Start mock local diffgemma server
	mockServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" || r.URL.Path == "/models" {
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]interface{}{
				"data": []map[string]string{{"id": "diffgemma-26b-a4b-it-q4"}},
			})
			return
		}
		w.WriteHeader(http.StatusNotFound)
	}))
	defer mockServer.Close()

	backendConfigMu.Lock()
	origDefB := serveDefaultBackend
	origLocURL := serveLocalURL
	serveDefaultBackend = "local"
	serveLocalURL = mockServer.URL + "/v1"
	backendConfigMu.Unlock()
	defer func() {
		backendConfigMu.Lock()
		serveDefaultBackend = origDefB
		serveLocalURL = origLocURL
		backendConfigMu.Unlock()
	}()

	gpuStateMu.Lock()
	initialWarm := lastWarmTimestamp
	gpuStateMu.Unlock()

	out := CheckHealthAndGPUStatusForBackend(context.Background(), "user@example.com", "local")

	if !out.GPUAvailable {
		t.Errorf("expected GPUAvailable true, got false")
	}
	if out.GPUState != "warm_and_ready" {
		t.Errorf("expected GPUState 'warm_and_ready', got %q", out.GPUState)
	}
	if out.ActiveBackend != "local" {
		t.Errorf("expected ActiveBackend 'local', got %q", out.ActiveBackend)
	}
	if out.GPUTier != "Apple Silicon Metal (Unified Memory)" {
		t.Errorf("expected Apple Silicon Metal tier, got %q", out.GPUTier)
	}

	// Verify Cloud Run warm timestamp was NOT modified by checking local backend
	gpuStateMu.Lock()
	afterWarm := lastWarmTimestamp
	gpuStateMu.Unlock()
	if !afterWarm.Equal(initialWarm) {
		t.Errorf("expected Cloud Run lastWarmTimestamp to remain %v, but was mutated to %v", initialWarm, afterWarm)
	}
}

func TestRecordLocalReadoutLatency(t *testing.T) {
	RecordLocalReadoutLatency(678)
	gpuStateMu.RLock()
	val := lastLocalReadoutLatencyMs
	gpuStateMu.RUnlock()
	if val != 678 {
		t.Errorf("expected lastLocalReadoutLatencyMs 678, got %d", val)
	}

	// Negative or zero shouldn't overwrite
	RecordLocalReadoutLatency(0)
	gpuStateMu.RLock()
	val2 := lastLocalReadoutLatencyMs
	gpuStateMu.RUnlock()
	if val2 != 678 {
		t.Errorf("expected lastLocalReadoutLatencyMs to stay 678, got %d", val2)
	}
}

func TestDeriveAvailableBackends(t *testing.T) {
	// 1. Local-only mode
	b1 := deriveAvailableBackends("https://endpoint.prediction.vertexai.goog/v1", "https://dgemma.run.app/v1", "", true)
	if len(b1) != 1 || b1[0] != "local" {
		t.Errorf("expected [local] when locMode=true, got %v", b1)
	}

	// 2. No vertex, loopback Cloud Run URL -> local only
	b2 := deriveAvailableBackends("", "http://127.0.0.1:8080/v1", "", false)
	if len(b2) != 1 || b2[0] != "local" {
		t.Errorf("expected [local] when unconfigured, got %v", b2)
	}

	// 3. Remote Cloud Run only
	b3 := deriveAvailableBackends("", "https://dgemma-test-uc.a.run.app/v1", "", false)
	if len(b3) != 1 || b3[0] != "cloudrun" {
		t.Errorf("expected [cloudrun] when Cloud Run configured, got %v", b3)
	}

	// 4. Vertex and remote Cloud Run
	b4 := deriveAvailableBackends("https://endpoint.prediction.vertexai.goog/v1", "https://dgemma-test-uc.a.run.app/v1", "", false)
	if len(b4) != 3 || b4[0] != "vertex_first" || b4[1] != "vertex" || b4[2] != "cloudrun" {
		t.Errorf("expected [vertex_first, vertex, cloudrun], got %v", b4)
	}

	// 5. Remote Cloud Run and local Metal
	b5 := deriveAvailableBackends("", "https://dgemma-test-uc.a.run.app/v1", "http://127.0.0.1:8080/v1", false)
	if len(b5) != 2 || b5[0] != "cloudrun" || b5[1] != "local" {
		t.Errorf("expected [cloudrun, local], got %v", b5)
	}
}

func TestServePortDefault(t *testing.T) {
	flag := serveCmd.Flags().Lookup("port")
	if flag == nil {
		t.Fatalf("serve flag --port not found")
	}
	if flag.DefValue != "8090" {
		t.Errorf("expected default serve port '8090', got %q", flag.DefValue)
	}
}

func TestValidateLocalBackendURL(t *testing.T) {
	valid := map[string]string{
		"":                          "",
		"http://127.0.0.1:8080/v1":  "http://127.0.0.1:8080/v1",
		"http://localhost:8080/v1/": "http://localhost:8080/v1",
		"http://[::1]:8080":         "http://[::1]:8080",
		"https://127.0.0.1:8443/v1": "https://127.0.0.1:8443/v1",
	}
	for in, want := range valid {
		got, err := validateLocalBackendURL(in)
		if err != nil || got != want {
			t.Errorf("validateLocalBackendURL(%q) = (%q, %v), want (%q, nil)", in, got, err, want)
		}
	}
	invalid := []string{
		"http://169.254.169.254/computeMetadata/v1/",
		"https://evil.example:8080/v1",
		"http://127.0.0.1/v1",
		"http://127.0.0.1:8080/other",
		"ftp://127.0.0.1:8080/v1",
	}
	for _, in := range invalid {
		if got, err := validateLocalBackendURL(in); err == nil {
			t.Errorf("validateLocalBackendURL(%q) = %q, expected error", in, got)
		}
	}
}

func TestTurboFieldfareLocalBackendAndProxyCompatibility(t *testing.T) {
	// 1. Gateway proxy timeout must accommodate SSD-streaming multi-read latency (>= 60s).
	if proxyHTTPClient.Timeout < 60*time.Second {
		t.Fatalf("proxyHTTPClient.Timeout = %v, want >= 60s for local SSD-streaming reads", proxyHTTPClient.Timeout)
	}

	// 2. Simulated local turbo-fieldfare HTTP server exposing /health, /v1/models, and /v1/chat/completions.
	mockTF := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/health":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"status": "ok",
				"engine": "turbo-fieldfare",
				"model":  "turbo-fieldfare/diffusiongemma-26b-a4b-it",
				"slots":  128,
				"ready":  true,
			})
		case "/v1/models", "/models":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"object": "list",
				"data": []map[string]string{
					{"id": "turbo-fieldfare/diffusiongemma-26b-a4b-it", "object": "model", "owned_by": "turbo-fieldfare"},
				},
			})
		case "/v1/chat/completions":
			contentBytes, _ := json.Marshal(map[string]any{
				"answers": map[string]any{
					"safe": map[string]any{
						"type":          "noul",
						"label":         "yes",
						"confidence":    0.9999,
						"probabilities": map[string]float64{"yes": 0.9999, "no": 0.0001},
					},
				},
				"diagnostics": map[string]any{
					"engine":      "turbo-fieldfare",
					"constrained": false,
					"timing":      map[string]any{"total_ms": 1950.0, "prefill_ms": 1570.0, "denoise_ms": 369.0, "head_ms": 11.0, "reads": 1},
					"questions": map[string]any{
						"safe": map[string]any{
							"entropy":         0.001,
							"label_mass":      0.64,
							"argmax_is_label": true,
							"logprobs":        map[string]float64{"yes": 0.0, "no": -9.21034},
						},
					},
				},
			})
			_ = json.NewEncoder(w).Encode(map[string]any{
				"id":      "chatcmpl-tf-1",
				"object":  "chat.completion",
				"model":   "turbo-fieldfare/diffusiongemma-26b-a4b-it",
				"choices": []map[string]any{{"index": 0, "message": map[string]string{"role": "assistant", "content": string(contentBytes)}}},
			})
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer mockTF.Close()

	backendConfigMu.Lock()
	origDefB := serveDefaultBackend
	origLocURL := serveLocalURL
	origLocMode := serveLocalMode
	origExplicit := serveExplicitBackends
	serveDefaultBackend = "local"
	serveLocalURL = mockTF.URL + "/v1"
	serveLocalMode = true
	serveExplicitBackends = nil
	backendConfigMu.Unlock()
	defer func() {
		backendConfigMu.Lock()
		serveDefaultBackend = origDefB
		serveLocalURL = origLocURL
		serveLocalMode = origLocMode
		serveExplicitBackends = origExplicit
		backendConfigMu.Unlock()
	}()

	// Verify backend allow-list accepts "local" for turbo-fieldfare without cloud URLs.
	avail := configuredBackends()
	if err := checkRequestedBackend("local", avail); err != nil {
		t.Fatalf("checkRequestedBackend(local) failed: %v", err)
	}

	gpuStateMu.Lock()
	initialCloudRunWarm := lastWarmTimestamp
	gpuStateMu.Unlock()

	st := CheckHealthAndGPUStatusForBackend(context.Background(), "tester@example.com", "local")
	if !st.GPUAvailable || st.GPUState != "warm_and_ready" || st.ActiveBackend != "local" {
		t.Fatalf("unexpected local status for turbo-fieldfare: %+v", st)
	}
	if st.Model != "turbo-fieldfare/diffusiongemma-26b-a4b-it" {
		t.Errorf("local status model = %q, want turbo-fieldfare/diffusiongemma-26b-a4b-it", st.Model)
	}
	if !strings.Contains(st.GPUTier, "turbo-fieldfare") || !strings.Contains(st.GPUTier, "slots=128") {
		t.Errorf("local status gpu_tier = %q, want turbo-fieldfare and slots=128", st.GPUTier)
	}
	if !strings.Contains(st.Detail, "slots=128") {
		t.Errorf("local status detail = %q, want slots=128", st.Detail)
	}

	// 3. Concurrent proxy calls under -race to verify lossless logprobs pass through and Cloud Run state stays untouched.
	var wg sync.WaitGroup
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			body := []byte(`{"model":"turbo-fieldfare/diffusiongemma-26b-a4b-it","messages":[{"role":"system","content":"{\"questions\":[{\"id\":\"safe\",\"type\":\"boolean\",\"instructions\":\"Safe?\"}]}"},{"role":"user","content":"ls"}]}`)
			req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(body))
			req.Header.Set("Content-Type", "application/json")
			req.Header.Set("X-DGem-Backend", "local")
			rec := httptest.NewRecorder()
			v1ProxyHandler(rec, req)
			if rec.Code != http.StatusOK {
				t.Errorf("v1ProxyHandler status = %d, want 200; body=%s", rec.Code, rec.Body.String())
				return
			}
			var chatResp struct {
				Choices []struct {
					Message struct {
						Content string `json:"content"`
					} `json:"message"`
				} `json:"choices"`
			}
			if err := json.Unmarshal(rec.Body.Bytes(), &chatResp); err != nil || len(chatResp.Choices) == 0 {
				t.Errorf("invalid chat completion response: err=%v body=%s", err, rec.Body.String())
				return
			}
			var parsed map[string]any
			if err := json.Unmarshal([]byte(chatResp.Choices[0].Message.Content), &parsed); err != nil {
				t.Errorf("invalid JSON content: %v", err)
				return
			}
			diag, _ := parsed["diagnostics"].(map[string]any)
			if diag["engine"] != "turbo-fieldfare" {
				t.Errorf("diagnostics.engine = %v, want turbo-fieldfare", diag["engine"])
			}
			qs, _ := diag["questions"].(map[string]any)
			safeQ, _ := qs["safe"].(map[string]any)
			lps, _ := safeQ["logprobs"].(map[string]any)
			if _, ok := lps["no"]; !ok {
				t.Errorf("expected lossless diagnostics.questions.safe.logprobs.no to pass through, got %+v", lps)
			}
		}()
	}
	wg.Wait()

	gpuStateMu.Lock()
	afterCloudRunWarm := lastWarmTimestamp
	gpuStateMu.Unlock()
	if !afterCloudRunWarm.Equal(initialCloudRunWarm) {
		t.Errorf("local turbo-fieldfare proxy mutated Cloud Run lastWarmTimestamp: %v -> %v", initialCloudRunWarm, afterCloudRunWarm)
	}
}

func TestLocalBackendStatusPreservesExplicitModel(t *testing.T) {
	mockServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{
				"object": "list",
				"data":   []map[string]string{{"id": "turbo-fieldfare/from-endpoint"}},
			})
			return
		}
		w.WriteHeader(http.StatusNotFound)
	}))
	defer mockServer.Close()

	backendConfigMu.Lock()
	origDefB := serveDefaultBackend
	origLocURL := serveLocalURL
	serveDefaultBackend = "local"
	serveLocalURL = mockServer.URL + "/v1"
	backendConfigMu.Unlock()
	origModel := viper.GetString("model")
	viper.Set("model", "custom/pinned-model")
	defer func() {
		viper.Set("model", origModel)
		backendConfigMu.Lock()
		serveDefaultBackend = origDefB
		serveLocalURL = origLocURL
		backendConfigMu.Unlock()
	}()

	out := CheckHealthAndGPUStatusForBackend(context.Background(), "user@example.com", "local")
	if !out.GPUAvailable || out.GPUState != "warm_and_ready" {
		t.Fatalf("expected warm_and_ready local status, got %+v", out)
	}
	if out.Model != "custom/pinned-model" {
		t.Errorf("expected explicit configured model %q to be preserved, got %q", "custom/pinned-model", out.Model)
	}
}
