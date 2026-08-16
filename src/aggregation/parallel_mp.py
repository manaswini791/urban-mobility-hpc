"""Multiprocessing (shared-memory, single-machine) parallel implementation of Kernel 1.

Scatter: assign each file to a worker process. Local compute: each worker independently
loads/cleans/aggregates its file (identical code path to sequential.py, via
aggregate_one_file). Reduce: sum all partials in the parent process. No shared mutable
state and no communication during the compute phase — only file paths are sent to workers
(never large in-memory objects), and each worker reads its own file from disk.
"""
from __future__ import annotations

import sys
import os
import multiprocessing as mp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.aggregation.core import aggregate_one_file, reduce_partials  # noqa: E402


def _worker(args):
    path, bin_minutes = args
    return aggregate_one_file(path, bin_minutes)


def run_parallel(files: list[str], bin_minutes: int = 30, n_workers: int = 4):
    tasks = [(f, bin_minutes) for f in files]
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=n_workers) as pool:
        partials = pool.map(_worker, tasks)
    return reduce_partials(partials)


if __name__ == "__main__":
    import argparse
    import time
    import glob

    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/raw/synthetic")
    ap.add_argument("--n-months", type=int, default=1)
    ap.add_argument("--bin-minutes", type=int, default=30)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.data_dir, "*.parquet")))[: args.n_months]
    t0 = time.time()
    result = run_parallel(files, args.bin_minutes, args.workers)
    dt = time.time() - t0
    print(f"files={len(files)} workers={args.workers} rows_out={len(result)} time={dt:.3f}s")
