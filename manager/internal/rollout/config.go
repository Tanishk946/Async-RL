package rollout

import "time"

// Config controls the bounded async rollout scheduler.
type Config struct {
	// Workers is the size of the goroutine worker pool (default 4).
	Workers int
	// QueueSize is the bounded job queue capacity (default 64).
	QueueSize int
	// MaxRetries is how many times to retry a completer call that failed
	// without producing a trajectory (default 2).
	MaxRetries int
	// MaxPolicyLag is the maximum allowed (current - requested) policy
	// ordinal before rollouts are rejected (default 2).
	MaxPolicyLag int
	// EnqueueTimeout bounds how long Rollout waits to place a job on the
	// queue before returning a rejection error (default 5s).
	EnqueueTimeout time.Duration
	// SuperviseEvery is how often the supervisor reconciles dead workers
	// (default 100ms so recovery stays well under 10s).
	SuperviseEvery time.Duration
}

// DefaultConfig returns production defaults for the async scheduler.
func DefaultConfig() Config {
	return Config{
		Workers:        4,
		QueueSize:      64,
		MaxRetries:     2,
		MaxPolicyLag:   2,
		EnqueueTimeout: 5 * time.Second,
		SuperviseEvery: 100 * time.Millisecond,
	}
}

func (c Config) withDefaults() Config {
	d := DefaultConfig()
	if c.Workers <= 0 {
		c.Workers = d.Workers
	}
	if c.QueueSize <= 0 {
		c.QueueSize = d.QueueSize
	}
	if c.MaxRetries < 0 {
		c.MaxRetries = d.MaxRetries
	}
	if c.MaxPolicyLag < 0 {
		c.MaxPolicyLag = d.MaxPolicyLag
	}
	if c.EnqueueTimeout <= 0 {
		c.EnqueueTimeout = d.EnqueueTimeout
	}
	if c.SuperviseEvery <= 0 {
		c.SuperviseEvery = d.SuperviseEvery
	}
	return c
}
