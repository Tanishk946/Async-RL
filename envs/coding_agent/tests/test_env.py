from pathlib import Path

import pytest

from coding_agent.actions import parse_action
from coding_agent.env import CodingAgentEnv
from coding_agent.sandbox import LocalSandbox


@pytest.fixture
def env():
    e = CodingAgentEnv(task_id="task_03", max_steps=5, sandbox=LocalSandbox())
    yield e
    e.close()


def test_reset_step_close_lifecycle(env: CodingAgentEnv):
    obs = env.reset()
    assert obs["task_id"] == "task_03"
    assert obs["step"] == 0

    result = env.step({"type": "run_tests"})
    assert result.reward == 0.0  # missing return -> tests fail / error
    assert result.terminated is False
    assert "tests" in result.observation or result.observation["ok"] is True

    env.close()
    with pytest.raises(RuntimeError):
        env.reset()


def test_write_file_fix_and_finish_reward(env: CodingAgentEnv):
    env.reset()
    fixed = '''def find_max(values: list[int]) -> int:
    if not values:
        raise ValueError('empty')
    best = values[0]
    for v in values[1:]:
        if v > best:
            best = v
    return best
'''
    env.step({"type": "write_file", "path": "src/find_max.py", "content": fixed})
    mid = env.step({"type": "run_tests"})
    assert mid.info["test_result"]["passed"] == mid.info["test_result"]["total"]
    assert mid.reward == 1.0

    done = env.step({"type": "finish"})
    assert done.terminated is True
    assert done.truncated is False
    assert done.reward == 1.0


def test_max_steps_truncates(env: CodingAgentEnv):
    env.reset()
    last = None
    for _ in range(5):
        last = env.step({"type": "run_tests"})
    assert last is not None
    assert last.truncated is True
    assert last.terminated is False


def test_parse_actions():
    assert parse_action('{"type": "finish"}').type == "finish"
    assert parse_action({"type": "run_tests"}).type == "run_tests"
    wf = parse_action({"type": "write_file", "path": "a.py", "content": "x"})
    assert wf.path == "a.py"
    ap = parse_action({"type": "apply_patch", "patch": "--- a\n+++ b\n"})
    assert "+++" in ap.patch


def test_buggy_task_has_zero_reward_until_fixed():
    env = CodingAgentEnv(task_id="task_08", sandbox=LocalSandbox())
    try:
        env.reset()
        result = env.step({"type": "run_tests"})
        assert result.reward == 0.0
        assert result.info["test_result"]["passed"] == 0
    finally:
        env.close()


def test_workspace_contains_task_files(tmp_path: Path):
    env = CodingAgentEnv(task_id="task_01", sandbox=LocalSandbox())
    try:
        obs = env.reset()
        ws = Path(obs["workspace"])
        assert (ws / "src" / "sum_range.py").exists()
        assert (ws / "tests").is_dir()
    finally:
        env.close()
