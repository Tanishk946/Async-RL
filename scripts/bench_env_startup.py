#!/usr/bin/env python3
"""Benchmark CodingAgentEnv.reset() startup latency for the local sandbox.

Reports mean/min/max over several trials and asserts mean < 2.0 seconds
when using LocalSandbox (the CI default).
"""

from __future__ import annotations

import argparse
import statistics
import time

from coding_agent.env import CodingAgentEnv
from coding_agent.sandbox import LocalSandbox


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--task-id", default="task_01")
    parser.add_argument("--threshold-s", type=float, default=2.0)
    args = parser.parse_args()

    times: list[float] = []
    for _ in range(args.trials):
        env = CodingAgentEnv(task_id=args.task_id, sandbox=LocalSandbox())
        t0 = time.perf_counter()
        env.reset()
        elapsed = time.perf_counter() - t0
        times.append(elapsed)
        env.close()

    mean = statistics.mean(times)
    print(f"sandbox=LocalSandbox task={args.task_id} trials={args.trials}")
    print(f"reset_s mean={mean:.4f} min={min(times):.4f} max={max(times):.4f}")
    print(f"threshold_s={args.threshold_s:.2f}")

    if mean >= args.threshold_s:
        print("FAIL: mean reset() latency exceeds threshold")
        return 1
    print("PASS: mean reset() latency under threshold")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
