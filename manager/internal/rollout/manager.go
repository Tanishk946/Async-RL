package rollout

import (
	"context"
	"crypto/rand"
	"fmt"
	"sync"
	"sync/atomic"
	"time"

	"github.com/Tanishk946/Async-RL/manager/internal/types"
	"github.com/Tanishk946/Async-RL/manager/internal/vllm"
)

// Manager runs a bounded worker-pool async rollout scheduler.
//
// Ownership: the Manager owns the job queue and worker goroutines. Each job
// owns its result channel. Trajectories are built append-only per job and are
// never mutated after being sent on the result channel.
type Manager struct {
	completer vllm.Completer
	cfg       Config

	scoreMu sync.RWMutex
	score   RewardFunc

	policyMu      sync.RWMutex
	policyVersion string

	jobs   chan *job
	stopCh chan struct{}

	workersMu sync.Mutex
	workers   map[string]*workerState
	workerSeq atomic.Uint64

	inFlight atomic.Int64

	throughput    atomic.Int64
	rejected      atomic.Int64
	retries       atomic.Int64
	cancellations atomic.Int64

	lastRecoveryUnix atomic.Int64

	wg        sync.WaitGroup
	closeOnce sync.Once
}

type workerState struct {
	id    string
	alive atomic.Bool
	kill  chan struct{}
}

type job struct {
	ctx           context.Context
	prompt        types.Prompt
	groupSize     int
	sampling      types.SamplingParams
	policyVersion string
	trajIDs       []string
	result        chan jobResult
}

type jobResult struct {
	trajs []types.Trajectory
	err   error
}

// Health is the GET /healthz payload for the async scheduler.
type Health struct {
	Status            string `json:"status"`
	WorkerAlive       int    `json:"worker_alive"`
	QueueDepth        int    `json:"queue_depth"`
	InFlight          int    `json:"in_flight"`
	PolicyVersion     string `json:"policy_version"`
	LastRecoveryUnix  int64  `json:"last_recovery_unix"`
	RolloutThroughput int64  `json:"rollout_throughput"`
	Rejected          int64  `json:"rejected"`
	Retries           int64  `json:"retries"`
	Cancellations     int64  `json:"cancellations"`
}

// New starts a bounded worker pool and supervisor. Call Close when done.
func New(completer vllm.Completer, policyVersion string, cfg Config) *Manager {
	cfg = cfg.withDefaults()
	m := &Manager{
		completer:     completer,
		cfg:           cfg,
		score:         DefaultReward,
		policyVersion: policyVersion,
		jobs:          make(chan *job, cfg.QueueSize),
		stopCh:        make(chan struct{}),
		workers:       make(map[string]*workerState),
	}
	m.wg.Add(1)
	go m.supervise()
	m.reconcileWorkers()
	return m
}

// SetRewardFunc replaces the Phase 1 addition scorer (coding-env hook).
func (m *Manager) SetRewardFunc(fn RewardFunc) {
	if fn == nil {
		fn = DefaultReward
	}
	m.scoreMu.Lock()
	m.score = fn
	m.scoreMu.Unlock()
}

func (m *Manager) reward(prompt, completion string) float64 {
	m.scoreMu.RLock()
	fn := m.score
	m.scoreMu.RUnlock()
	return fn(prompt, completion)
}

// Close stops the supervisor and workers. It is safe to call once.
func (m *Manager) Close() {
	m.closeOnce.Do(func() {
		close(m.stopCh)
		m.wg.Wait()
	})
}

func (m *Manager) PolicyVersion() string {
	m.policyMu.RLock()
	defer m.policyMu.RUnlock()
	return m.policyVersion
}

func (m *Manager) SetPolicy(version string) {
	m.policyMu.Lock()
	defer m.policyMu.Unlock()
	m.policyVersion = version
}

// HealthSnapshot returns scheduler liveness and observability counters.
func (m *Manager) HealthSnapshot() Health {
	return Health{
		Status:            "ok",
		WorkerAlive:       m.AliveCount(),
		QueueDepth:        len(m.jobs),
		InFlight:          int(m.inFlight.Load()),
		PolicyVersion:     m.PolicyVersion(),
		LastRecoveryUnix:  m.lastRecoveryUnix.Load(),
		RolloutThroughput: m.throughput.Load(),
		Rejected:          m.rejected.Load(),
		Retries:           m.retries.Load(),
		Cancellations:     m.cancellations.Load(),
	}
}

// AliveCount returns how many workers currently report alive.
func (m *Manager) AliveCount() int {
	m.workersMu.Lock()
	defer m.workersMu.Unlock()
	n := 0
	for _, w := range m.workers {
		if w.alive.Load() {
			n++
		}
	}
	return n
}

// WorkerIDs returns current worker identities (including recently dead slots
// still in the map until the supervisor reaps them).
func (m *Manager) WorkerIDs() []string {
	m.workersMu.Lock()
	defer m.workersMu.Unlock()
	ids := make([]string, 0, len(m.workers))
	for id, w := range m.workers {
		if w.alive.Load() {
			ids = append(ids, id)
		}
	}
	return ids
}

// KillWorkerForTest marks a worker dead so the supervisor must restart it.
// Returns false if the id is unknown or already dead.
func (m *Manager) KillWorkerForTest(id string) bool {
	m.workersMu.Lock()
	w, ok := m.workers[id]
	m.workersMu.Unlock()
	if !ok || !w.alive.Load() {
		return false
	}
	select {
	case <-w.kill:
		// already closed
	default:
		close(w.kill)
	}
	return true
}

// Rollout schedules prompts onto the bounded worker pool with backpressure,
// safe retries, trajectory ID idempotency, and policy-lag checks.
func (m *Manager) Rollout(ctx context.Context, req types.RolloutRequest) (*types.RolloutResponse, error) {
	if req.GroupSize < 1 {
		return nil, fmt.Errorf("group_size must be >= 1")
	}
	if len(req.Prompts) == 0 {
		return nil, fmt.Errorf("prompts required")
	}

	current := m.PolicyVersion()
	if err := checkPolicyLag(req.PolicyVersion, current, m.cfg.MaxPolicyLag); err != nil {
		return nil, err
	}
	version := req.PolicyVersion
	if version == "" {
		version = current
	}

	registry := newTrajRegistry()
	jobs := make([]*job, 0, len(req.Prompts))
	for _, p := range req.Prompts {
		ids := make([]string, req.GroupSize)
		for i := range ids {
			ids[i] = newTrajectoryID()
		}
		j := &job{
			ctx:           ctx,
			prompt:        p,
			groupSize:     req.GroupSize,
			sampling:      req.Sampling,
			policyVersion: version,
			trajIDs:       ids,
			result:        make(chan jobResult, 1),
		}
		if err := m.enqueue(ctx, j); err != nil {
			return nil, err
		}
		jobs = append(jobs, j)
	}

	out := make([]types.Trajectory, 0, len(req.Prompts)*req.GroupSize)
	for _, j := range jobs {
		select {
		case <-ctx.Done():
			m.cancellations.Add(1)
			return nil, ctx.Err()
		case r := <-j.result:
			if r.err != nil {
				return nil, r.err
			}
			for _, tr := range r.trajs {
				out = append(out, registry.add(tr))
			}
		}
	}
	return &types.RolloutResponse{PolicyVersion: version, Trajectories: out}, nil
}

func (m *Manager) enqueue(ctx context.Context, j *job) error {
	timer := time.NewTimer(m.cfg.EnqueueTimeout)
	defer timer.Stop()
	select {
	case m.jobs <- j:
		return nil
	case <-ctx.Done():
		m.cancellations.Add(1)
		return ctx.Err()
	case <-timer.C:
		m.rejected.Add(1)
		return fmt.Errorf("%w: depth=%d capacity=%d", ErrQueueFull, len(m.jobs), m.cfg.QueueSize)
	case <-m.stopCh:
		m.rejected.Add(1)
		return ErrShutdown
	}
}

func (m *Manager) supervise() {
	defer m.wg.Done()
	t := time.NewTicker(m.cfg.SuperviseEvery)
	defer t.Stop()
	for {
		select {
		case <-m.stopCh:
			return
		case <-t.C:
			m.reconcileWorkers()
		}
	}
}

func (m *Manager) reconcileWorkers() {
	m.workersMu.Lock()
	defer m.workersMu.Unlock()

	alive := 0
	for id, w := range m.workers {
		if w.alive.Load() {
			alive++
			continue
		}
		delete(m.workers, id)
	}
	for alive < m.cfg.Workers {
		recovered := m.startWorkerLocked()
		alive++
		if recovered {
			m.lastRecoveryUnix.Store(time.Now().Unix())
		}
	}
}

// startWorkerLocked creates a worker. Returns true when replacing a worker
// after the initial cohort (seq > Workers), which counts as a recovery.
func (m *Manager) startWorkerLocked() bool {
	seq := m.workerSeq.Add(1)
	recovering := seq > uint64(m.cfg.Workers)

	id := fmt.Sprintf("worker-%d", seq)
	w := &workerState{
		id:   id,
		kill: make(chan struct{}),
	}
	w.alive.Store(true)
	m.workers[id] = w
	m.wg.Add(1)
	go m.workerLoop(w)
	return recovering
}

func (m *Manager) workerLoop(w *workerState) {
	var current *job
	defer func() {
		if r := recover(); r != nil {
			if current != nil {
				select {
				case current.result <- jobResult{err: fmt.Errorf("worker %s crashed: %v", w.id, r)}:
				default:
				}
			}
		}
		w.alive.Store(false)
		m.wg.Done()
	}()

	for {
		current = nil
		select {
		case <-m.stopCh:
			return
		case <-w.kill:
			return
		case j := <-m.jobs:
			current = j
			m.inFlight.Add(1)
			res := m.runJob(w.id, j)
			m.inFlight.Add(-1)
			current = nil
			select {
			case j.result <- res:
			case <-j.ctx.Done():
				m.cancellations.Add(1)
			case <-m.stopCh:
				return
			}
		}
	}
}

// runJob retries only completer failures that produced no trajectory.
func (m *Manager) runJob(workerID string, j *job) jobResult {
	var lastErr error
	attempts := m.cfg.MaxRetries + 1
	for attempt := 0; attempt < attempts; attempt++ {
		if attempt > 0 {
			m.retries.Add(1)
		}
		if err := j.ctx.Err(); err != nil {
			m.cancellations.Add(1)
			return jobResult{err: err}
		}
		comps, err := m.completer.Complete(j.ctx, j.prompt.Text, j.groupSize, j.sampling)
		if err != nil {
			if j.ctx.Err() != nil {
				m.cancellations.Add(1)
				return jobResult{err: j.ctx.Err()}
			}
			// Safe to retry: no trajectory was produced.
			lastErr = err
			continue
		}
		if len(comps) != len(j.trajIDs) {
			lastErr = fmt.Errorf("prompt %s: completer returned %d completions, want %d", j.prompt.ID, len(comps), len(j.trajIDs))
			continue
		}
		trajs := make([]types.Trajectory, 0, len(comps))
		for i, c := range comps {
			trajs = append(trajs, types.Trajectory{
				TrajectoryID:  j.trajIDs[i],
				WorkerID:      workerID,
				PromptID:      j.prompt.ID,
				PolicyVersion: j.policyVersion,
				PromptText:    j.prompt.Text,
				Completion:    c.Text,
				TokenIDs:      c.TokenIDs,
				Logprobs:      c.Logprobs,
				Reward:        m.reward(j.prompt.Text, c.Text),
				FinishReason:  c.FinishReason,
			})
		}
		m.throughput.Add(int64(len(trajs)))
		return jobResult{trajs: trajs}
	}
	return jobResult{err: fmt.Errorf("prompt %s: %w", j.prompt.ID, lastErr)}
}

type trajRegistry struct {
	mu sync.Mutex
	m  map[string]types.Trajectory
}

func newTrajRegistry() *trajRegistry {
	return &trajRegistry{m: make(map[string]types.Trajectory)}
}

// add records a trajectory by ID. If the ID was already completed within this
// request, the original trajectory is returned (idempotent; no duplicates).
func (r *trajRegistry) add(t types.Trajectory) types.Trajectory {
	r.mu.Lock()
	defer r.mu.Unlock()
	if existing, ok := r.m[t.TrajectoryID]; ok {
		return existing
	}
	r.m[t.TrajectoryID] = t
	return t
}

func newTrajectoryID() string {
	var b [16]byte
	_, _ = rand.Read(b[:])
	b[6] = (b[6] & 0x0f) | 0x40
	b[8] = (b[8] & 0x3f) | 0x80
	return fmt.Sprintf("%08x-%04x-%04x-%04x-%012x",
		uint32(b[0])<<24|uint32(b[1])<<16|uint32(b[2])<<8|uint32(b[3]),
		uint16(b[4])<<8|uint16(b[5]),
		uint16(b[6])<<8|uint16(b[7]),
		uint16(b[8])<<8|uint16(b[9]),
		uint64(b[10])<<40|uint64(b[11])<<32|uint64(b[12])<<24|uint64(b[13])<<16|uint64(b[14])<<8|uint64(b[15]),
	)
}
