"""Thin, explicitly-scoped worker-count heuristic (Tier-3 item, see
docs/innovation_scoring.md — deliberately NOT a general auto-scheduler).

Motivated directly by the measured finding in docs/hpc_analysis.md section 4: on
memory-constrained student hardware, available RAM — not CPU count — is frequently the
binding constraint on how many workers are safe to launch. This function encodes that
finding as a simple, auditable rule, not a black box.
"""
from __future__ import annotations

import os
import psutil


def recommend_workers(n_files: int, avg_file_mb: float, cpu_count: int | None = None, mem_headroom_gb: float | None = None) -> dict:
    """Recommend a worker count for Kernel-1-style (per-file) aggregation tasks.

    Rule (documented, not learned):
      1. Never exceed physical CPU count for CPU-bound aggregation (Kernel 1 is measured
         to regress beyond 2 physical cores on the build machine — see hpc_analysis.md).
      2. Never launch more workers than the available memory can safely support, using
         the MEASURED per-worker footprint from benchmarks/results/kernel1_aggregation.csv
         as a rough per-worker budget (~250MB baseline + ~1x the average file size).
      3. Never exceed the number of files (no benefit to more workers than shards).
    """
    cpu_count = cpu_count or os.cpu_count() or 2
    if mem_headroom_gb is None:
        mem_headroom_gb = psutil.virtual_memory().available / 1e9

    per_worker_budget_mb = 250 + avg_file_mb  # empirically-motivated constant, see kernel1_memory.png
    mem_limited_workers = max(1, int((mem_headroom_gb * 1000) / per_worker_budget_mb))

    recommended = max(1, min(cpu_count, mem_limited_workers, n_files))
    return {
        "recommended_workers": recommended,
        "cpu_limited_to": cpu_count,
        "memory_limited_to": mem_limited_workers,
        "file_limited_to": n_files,
        "reasoning": (
            f"min(cpu_count={cpu_count}, memory_budget={mem_limited_workers}, "
            f"n_files={n_files}) = {recommended}"
        ),
    }


if __name__ == "__main__":
    print(recommend_workers(n_files=24, avg_file_mb=82.4))
    print(recommend_workers(n_files=1, avg_file_mb=82.4))
    print(recommend_workers(n_files=24, avg_file_mb=82.4, mem_headroom_gb=1.0))
