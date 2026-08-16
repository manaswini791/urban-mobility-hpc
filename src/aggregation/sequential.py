"""Sequential (single-process) baseline for Kernel 1 — the aggregation benchmark reference."""
from __future__ import annotations

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.aggregation.core import aggregate_one_file, reduce_partials  # noqa: E402


def run_sequential(files: list[str], bin_minutes: int = 30):
    partials = [aggregate_one_file(f, bin_minutes) for f in files]
    return reduce_partials(partials)


if __name__ == "__main__":
    import argparse
    import time
    import glob

    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/raw/synthetic")
    ap.add_argument("--n-months", type=int, default=1)
    ap.add_argument("--bin-minutes", type=int, default=30)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.data_dir, "*.parquet")))[: args.n_months]
    t0 = time.time()
    result = run_sequential(files, args.bin_minutes)
    dt = time.time() - t0
    print(f"files={len(files)} rows_out={len(result)} time={dt:.3f}s")
