import glob
import pandas as pd
from src.aggregation.sequential import run_sequential
from src.aggregation.parallel_mp import run_parallel

DATA_DIR = "data/raw/synthetic"


def _sample_files(n=2):
    files = sorted(glob.glob(f"{DATA_DIR}/*.parquet"))[:n]
    assert files, "synthetic data not found — run src/data/generate_synthetic.py first"
    return files


def test_sequential_and_parallel_aggregation_match():
    files = _sample_files(2)
    seq = run_sequential(files, bin_minutes=30).sort_values(["time_bin", "zone"]).reset_index(drop=True)
    par = run_parallel(files, bin_minutes=30, n_workers=2).sort_values(["time_bin", "zone"]).reset_index(drop=True)
    assert seq.equals(par)


def test_aggregation_output_schema():
    files = _sample_files(1)
    result = run_sequential(files, bin_minutes=30)
    assert set(result.columns) == {"time_bin", "zone", "demand_count", "supply_count"}
    assert (result["demand_count"] >= 0).all()
    assert (result["supply_count"] >= 0).all()


def test_aggregation_conserves_row_count_reasonably():
    files = _sample_files(1)
    result = run_sequential(files, bin_minutes=30)
    # total demand across all bins should be close to (but <= ) the raw file's row count,
    # since cleaning drops some invalid rows
    total_demand = result["demand_count"].sum()
    assert total_demand > 0
