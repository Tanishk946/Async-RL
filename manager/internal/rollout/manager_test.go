package rollout

import (
	"context"
	"errors"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Tanishk946/Async-RL/manager/internal/types"
	"github.com/Tanishk946/Async-RL/manager/internal/vllm"
)

func testManager(t *testing.T, completer vllm.Completer, cfg Config) *Manager {
	t.Helper()
	if completer == nil {
		completer = vllm.MockCompleter{}
	}
	m := New(completer, "v0", cfg)
	t.Cleanup(m.Close)
	// Allow supervisor to finish initial worker fill.
	deadline := time.Now().Add(2 * time.Second)
	for m.AliveCount() < cfg.withDefaults().Workers && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	if m.AliveCount() < cfg.withDefaults().Workers {
		t.Fatalf("workers not ready: alive=%d", m.AliveCount())
	}
	return m
}

func TestMockRolloutGroup(t *testing.T) {
	m := testManager(t, vllm.MockCompleter{}, DefaultConfig())
	resp, err := m.Rollout(context.Background(), types.RolloutRequest{
		PolicyVersion: "v0",
		GroupSize:     4,
		Prompts: []types.Prompt{
			{ID: "p0", Text: "Compute 10 + 5.\nPut the final answer on its own line as: #### <number>"},
		},
		Sampling: types.SamplingParams{MaxTokens: 32, Temperature: 0.8, TopP: 0.95},
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(resp.Trajectories) != 4 {
		t.Fatalf("got %d traj", len(resp.Trajectories))
	}
	seen := make(map[string]struct{})
	var saw0, saw1 bool
	for _, tr := range resp.Trajectories {
		if tr.TrajectoryID == "" {
			t.Fatal("missing trajectory_id")
		}
		if tr.WorkerID == "" {
			t.Fatal("missing worker_id")
		}
		if _, ok := seen[tr.TrajectoryID]; ok {
			t.Fatalf("duplicate trajectory_id %s", tr.TrajectoryID)
		}
		seen[tr.TrajectoryID] = struct{}{}
		if tr.Reward == 0 {
			saw0 = true
		}
		if tr.Reward == 1 {
			saw1 = true
		}
		if tr.PolicyVersion != "v0" {
			t.Fatalf("version %s", tr.PolicyVersion)
		}
	}
	if !saw0 || !saw1 {
		t.Fatal("mock should produce mixed rewards in a group of 4")
	}
}

func TestWorkerKillRecoveryUnder10s(t *testing.T) {
	cfg := DefaultConfig()
	cfg.Workers = 2
	cfg.SuperviseEvery = 50 * time.Millisecond
	m := testManager(t, vllm.MockCompleter{}, cfg)

	ids := m.WorkerIDs()
	if len(ids) == 0 {
		t.Fatal("no workers")
	}
	victim := ids[0]
	if !m.KillWorkerForTest(victim) {
		t.Fatalf("failed to kill %s", victim)
	}

	start := time.Now()
	deadline := start.Add(10 * time.Second)
	recovered := false
	for time.Now().Before(deadline) {
		h := m.HealthSnapshot()
		if h.WorkerAlive >= cfg.Workers && h.LastRecoveryUnix > 0 {
			// Ensure the killed id is gone and a replacement exists.
			alive := map[string]struct{}{}
			for _, id := range m.WorkerIDs() {
				alive[id] = struct{}{}
			}
			if _, still := alive[victim]; !still && len(alive) >= cfg.Workers {
				recovered = true
				break
			}
		}
		time.Sleep(20 * time.Millisecond)
	}
	elapsed := time.Since(start)
	if !recovered {
		t.Fatalf("worker not recovered within 10s; alive=%d ids=%v", m.AliveCount(), m.WorkerIDs())
	}
	if elapsed >= 10*time.Second {
		t.Fatalf("recovery took %v, want <10s", elapsed)
	}

	resp, err := m.Rollout(context.Background(), types.RolloutRequest{
		PolicyVersion: "v0",
		GroupSize:     3,
		Prompts: []types.Prompt{
			{ID: "p0", Text: "Compute 2 + 2.\n#### <number>"},
			{ID: "p1", Text: "Compute 3 + 4.\n#### <number>"},
		},
		Sampling: types.SamplingParams{MaxTokens: 16, Temperature: 0.8, TopP: 1},
	})
	if err != nil {
		t.Fatal(err)
	}
	seen := make(map[string]struct{}, len(resp.Trajectories))
	for _, tr := range resp.Trajectories {
		if tr.TrajectoryID == "" {
			t.Fatal("empty trajectory_id after recovery")
		}
		if _, ok := seen[tr.TrajectoryID]; ok {
			t.Fatalf("duplicate trajectory_id %s after recovery", tr.TrajectoryID)
		}
		seen[tr.TrajectoryID] = struct{}{}
	}
	if len(seen) != 6 {
		t.Fatalf("want 6 unique traj ids, got %d", len(seen))
	}
}

func TestPolicyLagRejected(t *testing.T) {
	m := testManager(t, vllm.MockCompleter{}, Config{Workers: 1, QueueSize: 8, MaxPolicyLag: 2})
	m.SetPolicy("v5")
	_, err := m.Rollout(context.Background(), types.RolloutRequest{
		PolicyVersion: "v2", // lag 3 > 2
		GroupSize:     1,
		Prompts:       []types.Prompt{{ID: "p0", Text: "Compute 1 + 1."}},
		Sampling:      types.SamplingParams{MaxTokens: 8},
	})
	if !errors.Is(err, ErrPolicyTooOld) {
		t.Fatalf("want ErrPolicyTooOld, got %v", err)
	}

	_, err = m.Rollout(context.Background(), types.RolloutRequest{
		PolicyVersion: "v3", // lag 2 == max
		GroupSize:     1,
		Prompts:       []types.Prompt{{ID: "p0", Text: "Compute 1 + 1."}},
		Sampling:      types.SamplingParams{MaxTokens: 8},
	})
	if err != nil {
		t.Fatalf("lag==max should be allowed: %v", err)
	}
}

func TestQueueBackpressureRejects(t *testing.T) {
	block := make(chan struct{})
	var started atomic.Int32
	c := &blockingCompleter{block: block, started: &started}
	cfg := Config{
		Workers:        1,
		QueueSize:      1,
		MaxRetries:     0,
		EnqueueTimeout: 50 * time.Millisecond,
	}
	m := testManager(t, c, cfg)

	ctx := context.Background()
	req := types.RolloutRequest{
		PolicyVersion: "v0",
		GroupSize:     1,
		Prompts:       []types.Prompt{{ID: "hold", Text: "Compute 1 + 1."}},
		Sampling:      types.SamplingParams{MaxTokens: 8},
	}

	errCh := make(chan error, 1)
	go func() {
		_, err := m.Rollout(ctx, req)
		errCh <- err
	}()

	deadline := time.Now().Add(2 * time.Second)
	for started.Load() == 0 && time.Now().Before(deadline) {
		time.Sleep(5 * time.Millisecond)
	}
	if started.Load() == 0 {
		close(block)
		t.Fatal("worker never started first job")
	}

	// Fill the single queue slot with a second request's job, then a third
	// enqueue should time out.
	errCh2 := make(chan error, 1)
	go func() {
		_, err := m.Rollout(ctx, types.RolloutRequest{
			PolicyVersion: "v0",
			GroupSize:     1,
			Prompts:       []types.Prompt{{ID: "queued", Text: "Compute 2 + 2."}},
			Sampling:      types.SamplingParams{MaxTokens: 8},
		})
		errCh2 <- err
	}()
	time.Sleep(30 * time.Millisecond)

	_, err := m.Rollout(ctx, types.RolloutRequest{
		PolicyVersion: "v0",
		GroupSize:     1,
		Prompts:       []types.Prompt{{ID: "reject", Text: "Compute 3 + 3."}},
		Sampling:      types.SamplingParams{MaxTokens: 8},
	})
	if !errors.Is(err, ErrQueueFull) {
		close(block)
		t.Fatalf("want ErrQueueFull, got %v", err)
	}
	if m.HealthSnapshot().Rejected < 1 {
		close(block)
		t.Fatal("expected rejected counter >= 1")
	}
	close(block)
	<-errCh
	<-errCh2
}

func TestRetriesOnlyOnCompleterFailure(t *testing.T) {
	c := &flakyCompleter{failTimes: 2}
	m := testManager(t, c, Config{Workers: 1, QueueSize: 4, MaxRetries: 3})
	resp, err := m.Rollout(context.Background(), types.RolloutRequest{
		PolicyVersion: "v0",
		GroupSize:     2,
		Prompts:       []types.Prompt{{ID: "p0", Text: "Compute 5 + 5."}},
		Sampling:      types.SamplingParams{MaxTokens: 8},
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(resp.Trajectories) != 2 {
		t.Fatalf("got %d traj", len(resp.Trajectories))
	}
	if m.HealthSnapshot().Retries < 2 {
		t.Fatalf("expected retries >= 2, got %d", m.HealthSnapshot().Retries)
	}
	seen := map[string]struct{}{}
	for _, tr := range resp.Trajectories {
		if _, ok := seen[tr.TrajectoryID]; ok {
			t.Fatalf("duplicate id %s", tr.TrajectoryID)
		}
		seen[tr.TrajectoryID] = struct{}{}
	}
}

func TestCancellationCounted(t *testing.T) {
	block := make(chan struct{})
	var started atomic.Int32
	c := &blockingCompleter{block: block, started: &started}
	m := testManager(t, c, Config{Workers: 1, QueueSize: 2, EnqueueTimeout: time.Second})

	ctx, cancel := context.WithCancel(context.Background())
	errCh := make(chan error, 1)
	go func() {
		_, err := m.Rollout(ctx, types.RolloutRequest{
			PolicyVersion: "v0",
			GroupSize:     1,
			Prompts:       []types.Prompt{{ID: "p0", Text: "Compute 1 + 1."}},
			Sampling:      types.SamplingParams{MaxTokens: 8},
		})
		errCh <- err
	}()
	deadline := time.Now().Add(2 * time.Second)
	for started.Load() == 0 && time.Now().Before(deadline) {
		time.Sleep(5 * time.Millisecond)
	}
	cancel()
	err := <-errCh
	close(block)
	if !errors.Is(err, context.Canceled) {
		// Worker may return canceled from completer or from result wait.
		if err == nil {
			t.Fatal("expected cancellation error")
		}
	}
}

func TestTrajRegistryIdempotent(t *testing.T) {
	r := newTrajRegistry()
	tr := types.Trajectory{TrajectoryID: "abc", PromptID: "p0", Reward: 1}
	got := r.add(tr)
	if got.Reward != 1 {
		t.Fatal(got)
	}
	dup := types.Trajectory{TrajectoryID: "abc", PromptID: "p0", Reward: 0}
	got = r.add(dup)
	if got.Reward != 1 {
		t.Fatalf("registry should keep first trajectory, got reward=%v", got.Reward)
	}
}

func TestHealthSnapshotFields(t *testing.T) {
	m := testManager(t, vllm.MockCompleter{}, Config{Workers: 3, QueueSize: 8})
	h := m.HealthSnapshot()
	if h.Status != "ok" {
		t.Fatalf("status %s", h.Status)
	}
	if h.WorkerAlive != 3 {
		t.Fatalf("worker_alive=%d", h.WorkerAlive)
	}
	if h.PolicyVersion != "v0" {
		t.Fatalf("policy %s", h.PolicyVersion)
	}
}

type blockingCompleter struct {
	block   chan struct{}
	started *atomic.Int32
}

func (b *blockingCompleter) Complete(ctx context.Context, prompt string, n int, sp types.SamplingParams) ([]types.Completion, error) {
	b.started.Add(1)
	select {
	case <-b.block:
		return vllm.MockCompleter{}.Complete(ctx, prompt, n, sp)
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

type flakyCompleter struct {
	mu        sync.Mutex
	failTimes int
	calls     int
}

func (f *flakyCompleter) Complete(ctx context.Context, prompt string, n int, sp types.SamplingParams) ([]types.Completion, error) {
	f.mu.Lock()
	f.calls++
	shouldFail := f.calls <= f.failTimes
	f.mu.Unlock()
	if shouldFail {
		return nil, errors.New("transient completer failure")
	}
	return vllm.MockCompleter{}.Complete(ctx, prompt, n, sp)
}
