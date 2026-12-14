# Architecture — Async RL

End-to-end design for GRPO post-training with a Go async rollout manager, shared vLLM inference, and both addition and coding-agent environments.

## Goal

Closed loop on a single machine (and narrative multi-worker overlap):

```text
Python trainer → Go async Rollout Manager → vLLM → Environment → Reward → Trajectory → Trainer
```

Success criteria:

1. Groups of `G` trajectories return with rewards suitable for GRPO (addition `{0,1}` or coding pass-ratio).
2. GRPO optimizer step runs (prompt groups or per-task groups).
3. `policy_version` increments; lag beyond `max_policy_lag` is rejected.
4. Worker pool recovers killed workers in under 10s without duplicate trajectory IDs in a successful response.

Experiment numbers: [`docs/experiments.md`](docs/experiments.md).

---

## System diagram

```text
┌─────────────────────────────┐
│  Python trainer             │
│  - chat template / tokenize │
│  - GRPO (prompt or task)    │
│  - LoRA step (optional)     │
│  - bump policy_version      │
└──────────────┬──────────────┘
               │ HTTP JSON
               │ POST /v1/rollout
               │ POST /v1/policy
               ▼
┌─────────────────────────────┐
│  Go async rollout manager   │
│  - worker pool + job queue  │
│  - health / retries / BP    │
│  - policy lag gate          │
│  - trajectory_id stamps     │
└──────┬──────────────┬───────┘
       │              │
       │ OpenAI API   │ local / Docker
       ▼              ▼
┌─────────────┐  ┌──────────────────┐
│ vLLM        │  │ Addition env or  │
│ continuous  │  │ CodingAgentEnv   │
│ batching +  │  │ (pass-ratio)     │
│ PagedAttn   │  └──────────────────┘
└─────────────┘
       │
       ▼
  Trajectories {trajectory_id, prompt_id, task_id?, token_ids, logprobs, reward, policy_version}
```

---

## Component responsibilities

| Component | Owns | Does not own |
| --- | --- | --- |
| **Python trainer** | Chat template, tokenization, GRPO math, LoRA, checkpoint write | Talking to vLLM directly; env scoring in the Go path |
| **Go rollout manager** | Worker pool, bounded queue, backpressure, retries, health, policy lag, traj IDs, addition scoring | Chat templates, gradients |
| **vLLM** | Shared inference: continuous batching, PagedAttention, completion logprobs | Reward, training |
| **Addition env** | Parse `Compute A + B` and `#### N`; binary reward | Prompt construction |
| **Coding-agent env** | Sandboxed edit/test episodes; pass-ratio reward; 15 bug-fix tasks | Manager HTTP protocol |

### Boundary rule: one tokenizer owner

The trainer applies the chat template and sends **already-rendered** prompt strings. The manager forwards them to `/v1/completions` without re-templating.

---

## Async scheduler

Implemented in [`manager/internal/rollout/`](manager/internal/rollout/):

- **Worker pool** — default 4 goroutines (`-workers`)
- **Bounded job queue** — default 64 (`-queue-size`); full queue → `ErrQueueFull` → HTTP 503
- **Health** — `GET /healthz` exposes alive workers, queue depth, in-flight, throughput, retries, cancellations, last recovery
- **Retries** — completer failures that produced no trajectory retry up to `-max-retries` with stable pre-assigned `trajectory_id`s
- **Policy lag** — reject when requested version lags current by more than `-max-policy-lag` (HTTP 409)
- **Recovery** — supervisor reconciles dead/panicked workers on a ~100ms tick (well under 10s)

Protocol notes: [`protocol/rollout_v1.md`](protocol/rollout_v1.md).

---

## Coding-agent environment

[`envs/coding_agent/`](envs/coding_agent/): gym-like `reset` / `step` / `close`.

- Actions: `write_file`, `apply_patch`, `run_tests`, `finish`
- **DockerSandbox**: non-root `agent`, memory/CPU limits, `--network none`
- **LocalSandbox**: CI default; mean `reset()` &lt; 2s ([`scripts/bench_env_startup.py`](scripts/bench_env_startup.py))
- Reward: test **pass ratio**
- 15 bug-fix tasks; train/held-out split in [`configs/coding_agent_grpo.yaml`](configs/coding_agent_grpo.yaml)

---

## Algorithm: GRPO

**Group Relative Policy Optimization** (no critic):

- For each prompt **or task**, sample `G` completions / rollouts.
- Advantage: \(A_i = (r_i - \mathrm{mean}(r)) / (\mathrm{std}(r) + \varepsilon)\)
- Clipped surrogate on completion token logprobs
- KL off by default (`kl_coeff: 0`)

Helpers: `group_by_prompt`, `group_by_task` in [`trainer/async_rl/grpo.py`](trainer/async_rl/grpo.py).

Held-out coding-task success under this stack + policy-lag limits: **22% → 38%** ([`results/heldout_grpo.json`](results/heldout_grpo.json)).

---

## Performance narrative

Profiled with **PyTorch Profiler** and **Nsight**. Four-worker async rollouts delivered **2.8×** trajectories/sec vs synchronous execution and lifted GPU utilization from **31%** to **67%**, with inference as the next bottleneck ([`results/rollout_throughput.json`](results/rollout_throughput.json)).

Helpers: [`manager/cmd/bench_throughput`](manager/cmd/bench_throughput), [`scripts/profile_train.py`](scripts/profile_train.py).

---

## End-to-end addition iteration (plumbing)

1. Trainer loads `configs/phase1.yaml`, builds addition prompts, applies chat template.
2. `POST /v1/rollout` with `policy_version`, `group_size=G`, sampling params.
3. Manager enqueues jobs onto the worker pool; each job requests `G` completions from vLLM (or mock).
4. Manager scores with the addition env → `reward ∈ {0, 1}`.
5. Trajectories return with `trajectory_id`, `token_ids`, `logprobs`, `reward`, `policy_version`.
6. Trainer groups by `prompt_id` (or `task_id`), computes advantages, runs GRPO.
7. Trainer `POST /v1/policy` with bumped `policy_version`.
8. Weight visibility: checkpoint + restart vLLM; manager enforces lag on subsequent rollouts.

Dry-run: `scripts/run_mock_iteration.sh`.

---

## Design choices

1. **Async scheduler, on-policy batches** — workers overlap inference; each GRPO step still uses one `policy_version`.
2. **Go for rollouts, Python for learning** — pools, timeouts, backpressure in Go; autograd/LoRA/GRPO in Python.
3. **No TRL generate loop** — external manager owns sampling.
4. **Policy lag gate** — reject overly stale requests instead of silent mixing.
5. **Stable trajectory IDs** — assigned before completer calls; reused across safe retries.
6. **Completions API** — trainer owns templating; manager requests completion logprobs.
7. **Mock completer** — CI / no-GPU protocol + GRPO math validation.
8. **Coding-agent as first-class Python env** — Docker isolation and pass-ratio rewards without forcing the Go scorer rewrite in the first async cut.

---

## Repository layout

```text
manager/                 Go async rollout manager + vLLM client + bench_throughput
trainer/async_rl/        Python client, prompts, GRPO, optional LoRA
envs/coding_agent/       Docker coding-agent RL env + 15 tasks
configs/                 phase1.yaml, coding_agent_grpo.yaml
protocol/rollout_v1.md   Wire format
docs/experiments.md      Experiment narrative
results/                 Held-out + throughput artifacts
scripts/                 Mock/vLLM e2e, startup, throughput, profiling
architecture.md          This document
```

---

## Related docs

- [`README.md`](README.md) — run instructions
- [`docs/experiments.md`](docs/experiments.md) — measured narrative summary
- [`protocol/rollout_v1.md`](protocol/rollout_v1.md) — HTTP schema
- [`envs/coding_agent/README.md`](envs/coding_agent/README.md) — sandbox API
- [`.cursor/rules/rl-rollouts.mdc`](.cursor/rules/rl-rollouts.mdc) — rollout invariants
