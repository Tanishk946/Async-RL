package rollout

import "github.com/Tanishk946/Async-RL/manager/internal/env"

// RewardFunc scores a (prompt, completion) pair. Phase 1 uses addition env
// scoring; coding-env agents can inject a different scorer later.
type RewardFunc func(prompt, completion string) float64

// DefaultReward is the Phase 1 addition-environment scorer.
func DefaultReward(prompt, completion string) float64 {
	return env.Reward(prompt, completion)
}
