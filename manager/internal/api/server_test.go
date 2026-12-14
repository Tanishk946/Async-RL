package api

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/Tanishk946/Async-RL/manager/internal/rollout"
	"github.com/Tanishk946/Async-RL/manager/internal/types"
	"github.com/Tanishk946/Async-RL/manager/internal/vllm"
)

func testServer(t *testing.T) (*httptest.Server, *rollout.Manager) {
	t.Helper()
	mgr := rollout.New(vllm.MockCompleter{}, "v0", rollout.DefaultConfig())
	t.Cleanup(mgr.Close)
	s := New(mgr)
	srv := httptest.NewServer(s.Mux())
	t.Cleanup(srv.Close)
	return srv, mgr
}

func TestHealthAndPolicy(t *testing.T) {
	srv, mgr := testServer(t)

	resp, err := http.Get(srv.URL + "/healthz")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		t.Fatalf("health %d", resp.StatusCode)
	}
	var health rollout.Health
	if err := json.NewDecoder(resp.Body).Decode(&health); err != nil {
		t.Fatal(err)
	}
	if health.Status != "ok" {
		t.Fatalf("status %s", health.Status)
	}
	if health.WorkerAlive < 1 {
		t.Fatalf("worker_alive=%d", health.WorkerAlive)
	}
	if health.PolicyVersion != mgr.PolicyVersion() {
		t.Fatalf("policy mismatch %s vs %s", health.PolicyVersion, mgr.PolicyVersion())
	}

	body, _ := json.Marshal(types.PolicyUpdate{PolicyVersion: "v1"})
	resp, err = http.Post(srv.URL+"/v1/policy", "application/json", bytes.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != 200 {
		t.Fatalf("policy %d", resp.StatusCode)
	}
}

func TestRolloutHTTP(t *testing.T) {
	srv, _ := testServer(t)

	req := types.RolloutRequest{
		PolicyVersion: "v0",
		GroupSize:     2,
		Prompts:       []types.Prompt{{ID: "p0", Text: "Compute 3 + 4."}},
		Sampling:      types.SamplingParams{MaxTokens: 16, Temperature: 0.8, TopP: 1},
	}
	raw, _ := json.Marshal(req)
	resp, err := http.Post(srv.URL+"/v1/rollout", "application/json", bytes.NewReader(raw))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		t.Fatalf("status %d", resp.StatusCode)
	}
	var out types.RolloutResponse
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		t.Fatal(err)
	}
	if len(out.Trajectories) != 2 {
		t.Fatalf("got %d", len(out.Trajectories))
	}
	for _, tr := range out.Trajectories {
		if tr.TrajectoryID == "" || tr.WorkerID == "" {
			t.Fatalf("missing identity fields: %+v", tr)
		}
	}
}

func TestPolicyLagHTTPConflict(t *testing.T) {
	srv, mgr := testServer(t)
	mgr.SetPolicy("v5")

	req := types.RolloutRequest{
		PolicyVersion: "v1",
		GroupSize:     1,
		Prompts:       []types.Prompt{{ID: "p0", Text: "Compute 1 + 1."}},
		Sampling:      types.SamplingParams{MaxTokens: 8},
	}
	raw, _ := json.Marshal(req)
	resp, err := http.Post(srv.URL+"/v1/rollout", "application/json", bytes.NewReader(raw))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusConflict {
		t.Fatalf("want 409, got %d", resp.StatusCode)
	}
}
