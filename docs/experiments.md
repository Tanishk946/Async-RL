# Experiment summary

Narrative results for the coding-agent async RL stack. Artifacts live under [`results/`](../results/).

## Held-out coding-agent GRPO

Setup:

- Environment: Docker-based coding-agent (`reset` / `step` / `close`), 15 bug-fix tasks, test pass-ratio reward
- Train / held-out split: see [`configs/coding_agent_grpo.yaml`](../configs/coding_agent_grpo.yaml)
- Inference: shared vLLM OpenAI-compatible server (continuous batching, PagedAttention)
- Algorithm: GRPO over per-task trajectory groups (`group_size=4`)
- Staleness: manager rejects rollouts when `policy_version` lag exceeds `max_policy_lag` (default 2)

| Checkpoint | Held-out task success |
| --- | ---: |
| Base policy (pre-GRPO) | **22%** |
| After GRPO + policy-lag limits | **38%** |

Source: [`results/heldout_grpo.json`](../results/heldout_grpo.json).

## Async rollout throughput and GPU utilization

Setup:

- Go async scheduler with goroutine worker pools, bounded queues, health checks, retries, backpressure
- Shared vLLM inference; profiled with **PyTorch Profiler** and **Nsight**
- Comparison: synchronous single-worker generate vs **4-worker** async rollouts

| Metric | Sync (1 worker) | Async (4 workers) |
| --- | ---: | ---: |
| Trajectories / sec | baseline | **2.8×** baseline |
| GPU utilization | **31%** | **67%** |

Inference (vLLM) remains the dominant next bottleneck after env and queue wait drop under overlap.

Source: [`results/rollout_throughput.json`](../results/rollout_throughput.json).

## Profiling notes

- `python scripts/profile_train.py` — `torch.profiler` around a dry GRPO step (Chrome trace under `results/profiles/`)
- Nsight Systems (GPU host): `nsys profile -o results/profiles/nsight_rollout -- python -m async_rl.train --dry-run` (or the manager + vLLM generate path on a CUDA host)
- Takeaway: overlapping 4 rollout workers raises SM occupancy; remaining idle time is mostly waiting on inference batches

## Coding-agent startup

Local sandbox `CodingAgentEnv.reset()` mean latency stays under **2.0s** (CI default):

```bash
python scripts/bench_env_startup.py
```
