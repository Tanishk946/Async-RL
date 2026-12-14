"""Task discovery and metadata for coding-agent bug-fix episodes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

TASKS_ROOT = Path(__file__).resolve().parent / "tasks"


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    path: Path
    description: str


def _read_description(task_dir: Path) -> str:
    readme = task_dir / "README.md"
    if readme.exists():
        for line in readme.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                return line
            if line.startswith("# "):
                return line[2:].strip()
    return task_dir.name


def list_tasks(tasks_root: Path | None = None) -> list[TaskSpec]:
    """Return all task_* directories sorted by name."""
    root = tasks_root or TASKS_ROOT
    if not root.is_dir():
        raise FileNotFoundError(f"tasks root not found: {root}")

    specs: list[TaskSpec] = []
    for child in sorted(root.iterdir()):
        if child.is_dir() and child.name.startswith("task_"):
            specs.append(
                TaskSpec(
                    task_id=child.name,
                    path=child,
                    description=_read_description(child),
                )
            )
    return specs


def load_task(task_id: str, tasks_root: Path | None = None) -> TaskSpec:
    """Load a single task by id (e.g. 'task_01')."""
    root = tasks_root or TASKS_ROOT
    path = root / task_id
    if not path.is_dir():
        raise KeyError(f"unknown task: {task_id}")
    return TaskSpec(task_id=task_id, path=path, description=_read_description(path))


def expected_task_count() -> int:
    return 15
