"""Reward helpers for coding-agent episodes."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SuiteResult:
    """Outcome of a pytest run inside the sandbox."""

    passed: int
    total: int
    output: str = ""

    @property
    def pass_ratio(self) -> float:
        if self.total <= 0:
            return 0.0
        return self.passed / self.total


def pass_ratio(passed: int, total: int) -> float:
    """Reward signal: fraction of tests that passed."""
    if total <= 0:
        return 0.0
    if passed < 0 or passed > total:
        raise ValueError(f"passed={passed} out of range for total={total}")
    return passed / total
