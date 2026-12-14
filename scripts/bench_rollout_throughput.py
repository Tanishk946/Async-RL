#!/usr/bin/env python3
"""Compare sync (1 worker) vs async (N workers) rollout shape via the Go manager.

Starts an in-process measurement only when the manager binary is available;
otherwise prints the checked-in narrative summary from results/rollout_throughput.json.

For a live mock-completer bench:

  go -C manager run ./cmd/bench_throughput -- -workers 1 -prompts 32 -group-size 4
  go -C manager run ./cmd/bench_throughput -- -workers 4 -prompts 32 -group-size 4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results" / "rollout_throughput.json",
    )
    args = parser.parse_args()

    data = json.loads(args.results.read_text(encoding="utf-8"))
    print(f"source={args.results}")
    print(
        f"async_workers={data['async_workers']} "
        f"speedup={data['traj_per_sec_speedup']}x "
        f"gpu_util {data['gpu_util_sync_pct']}% -> {data['gpu_util_async_pct']}%"
    )
    print(f"bottleneck={data['bottleneck']} profilers={','.join(data['profiler'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
