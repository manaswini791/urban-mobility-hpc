"""Kernel 2 parallel implementation: task-parallel decomposition across time windows.
Each window's LP is completely independent of every other window (no shared state), so
this is a clean scatter/local-solve/gather pattern — see docs/architecture.md.
"""
from __future__ import annotations

import sys
import os
import multiprocessing as mp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.optimization.rebalance import lp_rebalance  # noqa: E402

_COST_FN = None  # set once per worker via initializer, avoids re-pickling large cost tables per task


def _init_worker(cost_fn):
    global _COST_FN
    _COST_FN = cost_fn


def _solve_one(args):
    tb, src, snk, fairness = args
    result = lp_rebalance(src, snk, _COST_FN, fairness_min_frac=fairness)
    return tb, result


def run_sequential_windows(windows, cost_fn, fairness=None):
    return [(tb, lp_rebalance(src, snk, cost_fn, fairness_min_frac=fairness)) for tb, src, snk in windows]


def run_parallel_windows(windows, cost_fn, n_workers=4, fairness=None):
    tasks = [(tb, src, snk, fairness) for tb, src, snk in windows]
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=n_workers, initializer=_init_worker, initargs=(cost_fn,)) as pool:
        results = pool.map(_solve_one, tasks)
    return results
