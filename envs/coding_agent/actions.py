"""Structured actions an LLM emits for the coding-agent environment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Union

ACTION_TYPES = frozenset({"apply_patch", "write_file", "run_tests", "finish"})


@dataclass(frozen=True)
class ApplyPatchAction:
    patch: str
    type: str = "apply_patch"


@dataclass(frozen=True)
class WriteFileAction:
    path: str
    content: str
    type: str = "write_file"


@dataclass(frozen=True)
class RunTestsAction:
    type: str = "run_tests"


@dataclass(frozen=True)
class FinishAction:
    type: str = "finish"


Action = Union[ApplyPatchAction, WriteFileAction, RunTestsAction, FinishAction]


class ActionParseError(ValueError):
    """Raised when an action payload is missing fields or has an unknown type."""


def parse_action(raw: Mapping[str, Any] | str) -> Action:
    """Parse a JSON-like mapping (or JSON string) into a typed action."""
    import json

    if isinstance(raw, str):
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ActionParseError(f"invalid JSON action: {exc}") from exc
    else:
        data = dict(raw)

    if not isinstance(data, dict):
        raise ActionParseError("action must be a JSON object")

    action_type = data.get("type")
    if action_type not in ACTION_TYPES:
        raise ActionParseError(
            f"unknown action type {action_type!r}; expected one of {sorted(ACTION_TYPES)}"
        )

    if action_type == "apply_patch":
        patch = data.get("patch")
        if not isinstance(patch, str):
            raise ActionParseError("apply_patch requires string field 'patch'")
        return ApplyPatchAction(patch=patch)

    if action_type == "write_file":
        path = data.get("path")
        content = data.get("content")
        if not isinstance(path, str) or not path:
            raise ActionParseError("write_file requires non-empty string field 'path'")
        if not isinstance(content, str):
            raise ActionParseError("write_file requires string field 'content'")
        return WriteFileAction(path=path, content=content)

    if action_type == "run_tests":
        return RunTestsAction()

    return FinishAction()
