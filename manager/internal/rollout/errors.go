package rollout

import "errors"

var (
	// ErrQueueFull is returned when the bounded job queue cannot accept work
	// before the enqueue deadline.
	ErrQueueFull = errors.New("rollout queue full")
	// ErrPolicyTooOld is returned when the requested policy_version lags the
	// manager's current version by more than max_policy_lag.
	ErrPolicyTooOld = errors.New("policy_version too far behind")
	// ErrShutdown is returned when the manager is closed.
	ErrShutdown = errors.New("rollout manager shut down")
)
