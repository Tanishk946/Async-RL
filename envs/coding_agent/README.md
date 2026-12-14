# Coding-agent RL environment

Docker-capable RL env where an LLM edits a tiny Python repo and runs tests in a sandbox.

## API

```python
from coding_agent import CodingAgentEnv, create_sandbox

env = CodingAgentEnv(task_id="task_01")  # LocalSandbox by default
obs = env.reset()
result = env.step({"type": "write_file", "path": "src/foo.py", "content": "..."})
result = env.step({"type": "run_tests"})
result = env.step({"type": "finish"})
env.close()
```

Lifecycle: **`reset` → `step`\* → `close`**.

Actions: `write_file`, `apply_patch`, `run_tests`, `finish` (see `actions.py`).

## Sandbox

| Mode | When | Isolation |
| --- | --- | --- |
| `LocalSandbox` | Default / CI (`CODING_AGENT_SANDBOX=local`) | Tempdir + subprocess pytest |
| `DockerSandbox` | `CODING_AGENT_SANDBOX=docker` or `prefer_docker=True` | Non-root `agent` user, `--memory`, `--cpus`, `--network none` |

Build the image once:

```bash
docker build -t coding-agent-sandbox:latest -f envs/coding_agent/Dockerfile envs/coding_agent
```

## Tasks and reward

- **15** bug-fix tasks under `tasks/task_01` … `task_15`
- Reward = **test pass ratio** (`passed / total`) after the latest `run_tests`

## Startup

Mean `reset()` with `LocalSandbox` targets **&lt; 2s**:

```bash
python scripts/bench_env_startup.py
```
