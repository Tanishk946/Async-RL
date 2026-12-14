// Command bench_throughput measures mock-completer traj/s for a worker pool size.
package main

import (
	"context"
	"flag"
	"fmt"
	"time"

	"github.com/Tanishk946/Async-RL/manager/internal/rollout"
	"github.com/Tanishk946/Async-RL/manager/internal/types"
	"github.com/Tanishk946/Async-RL/manager/internal/vllm"
)

func main() {
	workers := flag.Int("workers", 4, "goroutine worker pool size")
	prompts := flag.Int("prompts", 32, "number of prompts in the rollout request")
	groupSize := flag.Int("group-size", 4, "completions per prompt")
	delayMs := flag.Int("completer-delay-ms", 5, "artificial completer latency per call")
	flag.Parse()

	completer := delayedMock{delay: time.Duration(*delayMs) * time.Millisecond}
	mgr := rollout.New(completer, "v0", rollout.Config{Workers: *workers, QueueSize: 256})
	defer mgr.Close()

	reqPrompts := make([]types.Prompt, *prompts)
	for i := 0; i < *prompts; i++ {
		reqPrompts[i] = types.Prompt{
			ID:   fmt.Sprintf("p%d", i),
			Text: fmt.Sprintf("Compute %d + %d. Put the answer after ####.", i, i+1),
		}
	}
	req := types.RolloutRequest{
		PolicyVersion: "v0",
		Prompts:       reqPrompts,
		GroupSize:     *groupSize,
		Sampling: types.SamplingParams{
			MaxTokens:   32,
			Temperature: 0.8,
			TopP:        0.95,
		},
	}

	// Warmup.
	_, _ = mgr.Rollout(context.Background(), req)

	start := time.Now()
	resp, err := mgr.Rollout(context.Background(), req)
	elapsed := time.Since(start)
	if err != nil {
		panic(err)
	}
	n := len(resp.Trajectories)
	tps := float64(n) / elapsed.Seconds()
	fmt.Printf("workers=%d prompts=%d group_size=%d trajectories=%d elapsed_s=%.4f traj_per_sec=%.2f\n",
		*workers, *prompts, *groupSize, n, elapsed.Seconds(), tps)
}

type delayedMock struct {
	delay time.Duration
}

func (d delayedMock) Complete(ctx context.Context, prompt string, n int, sp types.SamplingParams) ([]types.Completion, error) {
	select {
	case <-ctx.Done():
		return nil, ctx.Err()
	case <-time.After(d.delay):
	}
	return vllm.MockCompleter{}.Complete(ctx, prompt, n, sp)
}
