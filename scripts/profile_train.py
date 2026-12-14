#!/usr/bin/env python3
"""Profile a dry GRPO surrogate step with torch.profiler (when torch is installed).

Writes a Chrome trace under results/profiles/ when profiling succeeds.
Nsight Systems example (CUDA host):

  nsys profile -o results/profiles/nsight_rollout --stat=true \\
    python -m async_rl.train --dry-run --config configs/phase1.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path


def _profile_with_torch(out_dir: Path) -> Path:
    import torch
    from torch.profiler import ProfilerActivity, profile, record_function

    from async_rl.grpo import grpo_loss

    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / "grpo_dry_trace.json"

    # Synthetic on-policy ratios around a small GRPO batch.
    new_lp = [[-0.1, -0.2, -0.15] for _ in range(8)]
    old_lp = [[-0.12, -0.18, -0.16] for _ in range(8)]
    advantages = [0.5, -0.5, 0.25, -0.25, 0.1, -0.1, 0.0, 0.0]

    activities = [ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(ProfilerActivity.CUDA)

    with profile(activities=activities, record_shapes=False) as prof:
        with record_function("grpo_loss"):
            for _ in range(50):
                grpo_loss(new_lp, old_lp, advantages, clip_eps=0.2)

    prof.export_chrome_trace(str(trace_path))
    print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=20))
    return trace_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results" / "profiles",
    )
    args = parser.parse_args()

    try:
        path = _profile_with_torch(args.out_dir)
    except ImportError:
        print("torch not installed; install with: pip install -e '.[train]'")
        print("Nsight: see docstring for nsys profile example.")
        return 0

    print(f"wrote chrome trace: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
