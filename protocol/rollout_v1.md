# Rollout protocol v1

JSON over HTTP. The Go manager is the only process that talks to vLLM and the environment.

## `POST /v1/rollout`

Request:

```json
{
  "policy_version": "v0",
  "prompts": [
    {"id": "p0", "text": "<already chat-templated string>"}
  ],
  "group_size": 4,
  "sampling": {
    "max_tokens": 64,
    "temperature": 0.8,
    "top_p": 0.95,
    "stop": ["<|im_end|>"]
  }
}
```

Response:

```json
{
  "policy_version": "v0",
  "trajectories": [
    {
      "trajectory_id": "550e8400-e29b-41d4-a716-446655440000",
      "worker_id": "worker-1",
      "prompt_id": "p0",
      "policy_version": "v0",
      "prompt_text": "...",
      "completion": "#### 42",
      "token_ids": [1, 2, 3],
      "logprobs": [-0.1, -0.2, -0.05],
      "reward": 1.0,
      "finish_reason": "stop"
    }
  ]
}
```

### Trajectory identity

| Field | Meaning |
| --- | --- |
| `trajectory_id` | UUID assigned before completion; used for idempotency so retries cannot deliver duplicate trajectories to the learner |
| `worker_id` | Scheduler worker that produced the sample |
| `policy_version` | Policy stamp for this sample |

Group size `G` means `G` trajectories per prompt id. GRPO advantages are computed in Python over each prompt group.

### Errors

| Condition | HTTP status |
| --- | --- |
| Validation / completer failure | 400 |
| `policy_version` lag > `max_policy_lag` | 409 |
| Bounded queue full (backpressure) | 503 |

## `POST /v1/policy`

```json
{"policy_version": "v1", "checkpoint_path": "checkpoints/phase1"}
```

Stamps future rollouts. Reloading vLLM weights is the trainer's/orchestrator's job in phase 1 (restart vLLM from the checkpoint).

## `GET /healthz`

```json
{
  "status": "ok",
  "worker_alive": 4,
  "queue_depth": 0,
  "in_flight": 0,
  "policy_version": "v0",
  "last_recovery_unix": 0,
  "rollout_throughput": 12,
  "rejected": 0,
  "retries": 0,
  "cancellations": 0
}
```

| Field | Meaning |
| --- | --- |
| `worker_alive` | Workers currently alive in the pool |
| `queue_depth` | Jobs waiting on the bounded queue |
| `in_flight` | Jobs currently executing inside workers |
| `policy_version` | Manager's current policy stamp |
| `last_recovery_unix` | Unix time of the most recent dead-worker restart (0 if none) |
| `rollout_throughput` | Cumulative trajectories successfully produced |
| `rejected` | Enqueues rejected by backpressure / shutdown |
| `retries` | Completer retries after failures that produced no trajectory |
| `cancellations` | Rollouts aborted by context cancellation |

## Scheduler notes

- Bounded worker pool (`-workers`, default 4) and bounded job queue (`-queue-size`).
- Enqueue is context-aware with a timeout; the queue is never unbounded.
- Completer calls are retried only when they fail without producing a trajectory (`-max-retries`).
- Requested `policy_version` may lag the current version by at most `-max-policy-lag` (default 2).
- A worker supervisor restarts dead/panicked workers in under 10s.
