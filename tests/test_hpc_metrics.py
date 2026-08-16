import time
from src.hpc.metrics import timed_run, speedup, efficiency


def _dummy_work(n):
    return list(range(n))


def test_timed_run_basic():
    stats = timed_run(_dummy_work, 1000, n_workers=1)
    assert stats.wall_time_s >= 0
    assert stats.n_workers == 1
    assert stats.extra["result_len"] == 1000


def test_speedup_and_efficiency():
    assert speedup(10.0, 5.0) == 2.0
    assert efficiency(2.0, 2) == 1.0
    assert efficiency(4.0, 8) == 0.5


def test_speedup_zero_time_guard():
    import math
    assert math.isnan(speedup(10.0, 0.0))
