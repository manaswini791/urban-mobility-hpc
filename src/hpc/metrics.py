"""HPC benchmark metrics: timing, memory, CPU sampling, and the standard speedup/efficiency
formulas. Used by every kernel's benchmark driver so results are computed the same way
everywhere.
"""
from __future__ import annotations

import os
import time
import threading
from dataclasses import dataclass, field

import psutil


@dataclass
class RunStats:
    wall_time_s: float
    peak_rss_mb: float
    mean_cpu_percent: float
    n_workers: int
    extra: dict = field(default_factory=dict)


class ResourceSampler:
    """Background thread sampling this process tree's RSS and CPU% at a fixed interval."""

    def __init__(self, interval_s: float = 0.1):
        self.interval_s = interval_s
        self._proc = psutil.Process(os.getpid())
        self._samples_rss = []
        self._samples_cpu = []
        self._stop = threading.Event()
        self._thread = None

    def _run(self):
        self._proc.cpu_percent(None)  # prime
        while not self._stop.is_set():
            try:
                children = self._proc.children(recursive=True)
                rss = self._proc.memory_info().rss
                cpu = self._proc.cpu_percent(None)
                for c in children:
                    try:
                        rss += c.memory_info().rss
                        cpu += c.cpu_percent(None)
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
                self._samples_rss.append(rss / 1e6)
                self._samples_cpu.append(cpu)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            self._stop.wait(self.interval_s)

    def __enter__(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    @property
    def peak_rss_mb(self) -> float:
        return max(self._samples_rss) if self._samples_rss else 0.0

    @property
    def mean_cpu_percent(self) -> float:
        return sum(self._samples_cpu) / len(self._samples_cpu) if self._samples_cpu else 0.0


def timed_run(fn, *args, n_workers: int = 1, **kwargs) -> RunStats:
    with ResourceSampler(interval_s=0.1) as sampler:
        t0 = time.time()
        result = fn(*args, **kwargs)
        dt = time.time() - t0
    return RunStats(
        wall_time_s=dt,
        peak_rss_mb=sampler.peak_rss_mb,
        mean_cpu_percent=sampler.mean_cpu_percent,
        n_workers=n_workers,
        extra={"result_len": len(result) if hasattr(result, "__len__") else None},
    )


def speedup(t1: float, tp: float) -> float:
    return t1 / tp if tp > 0 else float("nan")


def efficiency(s_p: float, p: int) -> float:
    return s_p / p if p > 0 else float("nan")
