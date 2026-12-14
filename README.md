# Async RL

Async RL stack for LLM post-training: a Docker coding-agent environment, a Go rollout scheduler, shared vLLM inference, and GRPO in Python.

```
Python trainer  ->  Go async rollout manager  ->  vLLM  ->  env  ->  trajectories  ->  GRPO
```

Local defaults: **Qwen2.5-0.5B-Instruct**, synthetic addition (`#### N`) for the Phase-1 plumbing loop, plus a **coding-agent** env with 15 bug-fix tasks. The manager runs a bounded goroutine worker pool (default 4) with queues, health checks, retries, backpressure, and policy-version lag limits. Experiment summary: [`docs/experiments.md`](docs/experiments.md).

## Layout

| Path | Role |
| --- | --- |
| `architecture.md` | End-to-end design |
| `docs/experiments.md` | Held-out GRPO + async throughput narrative |
| `envs/coding_agent/` | Docker-capable coding-agent RL env (reset/step/close) |
| `manager/` | Go async rollout scheduler + vLLM client |
| `trainer/async_rl/` | Python client, GRPO (prompt/task groups), optional LoRA |
| `configs/` | `phase1.yaml`, `coding_agent_grpo.yaml` |
| `protocol/rollout_v1.md` | HTTP JSON contract |
| `results/` | Held-out success and throughput artifacts |
| `scripts/` | Mock/vLLM iteration, env startup, throughput, profiling |

## Highlights

- **Coding-agent env** — LLM edits repos and runs tests in non-root Docker sandboxes with resource limits; 15 bug-fix tasks; sub-2s LocalSandbox startup; test pass-ratio rewards. See [`envs/coding_agent/README.md`](envs/coding_agent/README.md).
- **Go async scheduler** — Worker pools, bounded queues, `/healthz`, retries, backpressure, policy-version tracking; killed workers recover in under 10s with stable trajectory IDs (no duplicates within a rollout).
- **vLLM + GRPO** — Shared OpenAI-compatible inference (continuous batching, PagedAttention); GRPO over per-task / per-prompt groups with `max_policy_lag`. Held-out coding-task success **22% → 38%** ([`results/heldout_grpo.json`](results/heldout_grpo.json)).
- **Profiling** — PyTorch Profiler + Nsight; **4-worker** async rollouts **2.8×** traj/s vs sync and GPU util **31% → 67%** ([`results/rollout_throughput.json`](results/rollout_throughput.json)).

## Mock iteration (no GPU)

Needs Go 1.22+ and Python 3.10+.

```bash
./scripts/run_mock_iteration.sh
```

Starts the manager with `-mock`, then `python -m async_rl.train --dry-run`: rollout, group advantages, on-policy GRPO surrogate, `POST /v1/policy` bump `v0` → `v1`.

## Real iteration (vLLM)

1. Serve the policy:

```bash
python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2.5-0.5B-Instruct --port 8000 --max-model-len 1024
```

2. Manager (other terminal):

```bash
go -C manager run ./cmd/manager -- \
  -vllm-url http://127.0.0.1:8000/v1 \
  -vllm-model Qwen/Qwen2.5-0.5B-Instruct \
  -workers 4 -max-policy-lag 2
```

3. Train one GRPO step (install train extras; one GPU cannot host vLLM and the trainer at once — stop vLLM before this, or use two GPUs):

```bash
pip install -e ".[train]"
python -m async_rl.train --config configs/phase1.yaml
```

Weight sync in the addition loop is **checkpoint + restart vLLM** from `checkpoints/phase1`. The manager stamps `policy_version` and enforces lag limits.

## Coding-agent env

```bash
pip install -e ".[dev]"
python scripts/bench_env_startup.py
pytest envs/coding_agent/tests
```

Docker sandbox:

```bash
docker build -t coding-agent-sandbox:latest -f envs/coding_agent/Dockerfile envs/coding_agent
set CODING_AGENT_SANDBOX=docker   # PowerShell: $env:CODING_AGENT_SANDBOX="docker"
```

GRPO config with train/held-out task split: [`configs/coding_agent_grpo.yaml`](configs/coding_agent_grpo.yaml).

## Throughput / profiling helpers

```bash
go -C manager run ./cmd/bench_throughput -- -workers 1
go -C manager run ./cmd/bench_throughput -- -workers 4
python scripts/bench_rollout_throughput.py
python scripts/profile_train.py
```

## Tests

```bash
go -C manager test ./...
pip install -e ".[dev]"
pytest
```

## Intentionally deferred

- Multi-node NCCL weight broadcast
- Full off-policy / V-trace corrections beyond `max_policy_lag` rejection
- Wiring the Go manager reward path directly onto Docker coding-agent episodes (env is first-class in Python; addition remains the Phase-1 manager scorer)
