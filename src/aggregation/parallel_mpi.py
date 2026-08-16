"""Explicit message-passing (mpi4py) implementation of Kernel 1.

Run with: mpirun --allow-run-as-root -n <P> python3 src/aggregation/parallel_mpi.py ...

Pattern: rank 0 partitions the file list into P near-equal shards and scatters them
(comm.scatter). Each rank independently loads/cleans/aggregates its shard (local reduce,
zero inter-rank communication during compute). Ranks then send their local partial result
back to rank 0 (comm.gather), which performs the final reduction. Communication time is
measured explicitly (time spent in scatter+gather) versus local compute time, so the
benchmark can report communication overhead as a percentage of total wall-clock time —
see docs/limitations.md and benchmarks/results for what was actually measured.
"""
from __future__ import annotations

import sys
import os
import time
import glob
import argparse
import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.aggregation.core import aggregate_one_file, reduce_partials  # noqa: E402

from mpi4py import MPI  # noqa: E402


def chunk_list(lst, n):
    """Split lst into n near-equal contiguous chunks (possibly empty if n > len(lst))."""
    k, m = divmod(len(lst), n)
    return [lst[i * k + min(i, m):(i + 1) * k + min(i + 1, m)] for i in range(n)]


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/raw/synthetic")
    ap.add_argument("--n-months", type=int, default=1)
    ap.add_argument("--bin-minutes", type=int, default=30)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    t_start = MPI.Wtime()

    if rank == 0:
        files = sorted(glob.glob(os.path.join(args.data_dir, "*.parquet")))[: args.n_months]
        shards = chunk_list(files, size)
    else:
        shards = None

    t_scatter0 = MPI.Wtime()
    my_files = comm.scatter(shards, root=0)
    t_scatter1 = MPI.Wtime()

    t_compute0 = MPI.Wtime()
    local_partials = [aggregate_one_file(f, args.bin_minutes) for f in my_files]
    local_result = reduce_partials(local_partials)
    t_compute1 = MPI.Wtime()

    t_gather0 = MPI.Wtime()
    all_results = comm.gather(local_result, root=0)
    t_gather1 = MPI.Wtime()

    comm_time = (t_scatter1 - t_scatter0) + (t_gather1 - t_gather0)
    compute_time = t_compute1 - t_compute0

    if rank == 0:
        final = reduce_partials(all_results)
        t_end = MPI.Wtime()
        total = t_end - t_start
        summary = {
            "mpi_ranks": size,
            "n_files": len(shards[0]) * 0 + sum(len(s) for s in shards),
            "total_time_s": total,
            "rank0_compute_time_s": compute_time,
            "rank0_comm_time_s": comm_time,
            "rows_out": len(final),
        }
        print(json.dumps(summary))
        if args.out_json:
            with open(args.out_json, "w") as fh:
                json.dump(summary, fh, indent=2)


if __name__ == "__main__":
    main()
