"""Gym-like coding-agent environment: reset / step / close."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from coding_agent.actions import (
    Action,
    ActionParseError,
    ApplyPatchAction,
    FinishAction,
    RunTestsAction,
    WriteFileAction,
    parse_action,
)
from coding_agent.rewards import SuiteResult, pass_ratio
from coding_agent.sandbox import Sandbox, create_sandbox
from coding_agent.tasks import TaskSpec, list_tasks, load_task


@dataclass
class StepResult:
    observation: dict[str, Any]
    reward: float
    terminated: bool
    truncated: bool
    info: dict[str, Any] = field(default_factory=dict)


class CodingAgentEnv:
    """RL environment where an agent edits a tiny Python repo and runs tests.

    Reward is the test pass ratio (passed/total). The episode ends on a
    ``finish`` action or when ``max_steps`` is reached.
    """

    def __init__(
        self,
        *,
        task_id: str | None = None,
        max_steps: int = 20,
        sandbox: Sandbox | None = None,
        test_timeout_s: float = 30.0,
        tasks_root: Path | None = None,
    ) -> None:
        self.max_steps = max_steps
        self.test_timeout_s = test_timeout_s
        self._tasks_root = tasks_root
        self._requested_task_id = task_id
        self._sandbox = sandbox if sandbox is not None else create_sandbox()
        self._owns_sandbox = sandbox is None

        self._task: TaskSpec | None = None
        self._step_count = 0
        self._last_tests: SuiteResult | None = None
        self._closed = False

    @property
    def task(self) -> TaskSpec:
        if self._task is None:
            raise RuntimeError("env not reset")
        return self._task

    @property
    def sandbox(self) -> Sandbox:
        return self._sandbox

    def reset(
        self,
        *,
        seed: int | None = None,
        task_id: str | None = None,
    ) -> dict[str, Any]:
        """Start a new episode. Returns the initial observation."""
        if self._closed:
            raise RuntimeError("env is closed")

        chosen = task_id or self._requested_task_id
        if chosen is None:
            tasks = list_tasks(self._tasks_root)
            if not tasks:
                raise RuntimeError("no tasks available")
            idx = 0 if seed is None else seed % len(tasks)
            self._task = tasks[idx]
        else:
            self._task = load_task(chosen, self._tasks_root)

        workspace = self._sandbox.setup(self._task.path)
        self._step_count = 0
        self._last_tests = None

        return {
            "task_id": self._task.task_id,
            "description": self._task.description,
            "workspace": str(workspace),
            "instruction": (
                "Fix the bug so that tests pass. "
                "Actions: apply_patch, write_file, run_tests, finish."
            ),
            "step": 0,
            "max_steps": self.max_steps,
        }

    def step(self, action: Mapping[str, Any] | str | Action) -> StepResult:
        """Apply one action. Returns observation, reward, terminated, truncated, info."""
        if self._closed:
            raise RuntimeError("env is closed")
        if self._task is None:
            raise RuntimeError("call reset() before step()")

        self._step_count += 1
        info: dict[str, Any] = {"step": self._step_count}

        try:
            parsed = action if _is_action(action) else parse_action(action)  # type: ignore[arg-type]
        except ActionParseError as exc:
            obs = self._observation(message=str(exc), ok=False)
            reward = self._current_reward()
            truncated = self._step_count >= self.max_steps
            return StepResult(obs, reward, terminated=False, truncated=truncated, info={**info, "error": str(exc)})

        message = ""
        ok = True
        try:
            if isinstance(parsed, WriteFileAction):
                self._sandbox.write_file(parsed.path, parsed.content)
                message = f"wrote {parsed.path}"
            elif isinstance(parsed, ApplyPatchAction):
                self._sandbox.apply_patch(parsed.patch)
                message = "patch applied"
            elif isinstance(parsed, RunTestsAction):
                self._last_tests = self._sandbox.run_tests(timeout_s=self.test_timeout_s)
                message = (
                    f"tests: {self._last_tests.passed}/{self._last_tests.total} passed"
                )
                info["test_result"] = {
                    "passed": self._last_tests.passed,
                    "total": self._last_tests.total,
                }
            elif isinstance(parsed, FinishAction):
                if self._last_tests is None:
                    self._last_tests = self._sandbox.run_tests(timeout_s=self.test_timeout_s)
                message = "finished"
            else:
                ok = False
                message = f"unhandled action: {parsed}"
        except Exception as exc:  # noqa: BLE001 — surface to agent as observation
            ok = False
            message = f"action failed: {exc}"
            info["error"] = str(exc)

        terminated = isinstance(parsed, FinishAction) and ok
        truncated = (not terminated) and self._step_count >= self.max_steps
        reward = self._current_reward()
        obs = self._observation(message=message, ok=ok)
        return StepResult(obs, reward, terminated=terminated, truncated=truncated, info=info)

    def close(self) -> None:
        """Release sandbox resources."""
        if self._closed:
            return
        self._sandbox.close()
        self._closed = True

    def _current_reward(self) -> float:
        if self._last_tests is None:
            return 0.0
        return pass_ratio(self._last_tests.passed, self._last_tests.total)

    def _observation(self, *, message: str, ok: bool) -> dict[str, Any]:
        assert self._task is not None
        obs: dict[str, Any] = {
            "task_id": self._task.task_id,
            "step": self._step_count,
            "max_steps": self.max_steps,
            "message": message,
            "ok": ok,
            "reward": self._current_reward(),
        }
        if self._last_tests is not None:
            obs["tests"] = {
                "passed": self._last_tests.passed,
                "total": self._last_tests.total,
                "pass_ratio": self._last_tests.pass_ratio,
            }
        return obs


def _is_action(obj: object) -> bool:
    return isinstance(
        obj, (ApplyPatchAction, WriteFileAction, RunTestsAction, FinishAction)
    )
