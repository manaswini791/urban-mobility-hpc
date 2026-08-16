# Architecture

```
L1  Data Layer
    data/reference/taxi_zone_lookup.csv (REAL)  +  data/raw/real_sample_march2019.csv (REAL)
    +  data/raw/synthetic/*.parquet (SYNTHETIC, calibrated — see docs/limitations.md)
    +  src/data/download_data.py (real TLC download, for a machine with normal internet)
        │
L2  Ingestion & Cleaning        src/data/ingest.py
    column-pruned Parquet read (PyArrow) -> schema normalization -> documented filters
        │
L3  Spatio-Temporal Aggregation  src/aggregation/{core,sequential,parallel_mp,parallel_mpi}.py
    KERNEL 1 — data-parallel, map-reduce over files. Sequential / multiprocessing / MPI,
    all provably identical (tests/test_aggregation.py, byte-equal outputs).
        │
L4  Forecasting & Uncertainty    src/forecasting/{features,train,drift_monitor}.py
    lag + calendar + OD-flow-neighbor features -> HistGradientBoostingRegressor (point)
    + quantile (0.1/0.9) models for uncertainty; evaluated against a seasonal-naive
    baseline; lightweight rolling-error drift monitor (Tier 3).
        │
L5  Supply-Demand Imbalance      src/imbalance/imbalance_index.py
    confidence-weighted imbalance = point-forecast discounted by uncertainty, minus the
    DERIVED supply proxy (recent drop-offs — never a real idle-vehicle count); rate-of-
    change surge/hotspot detection.
        │
L6  Optimization / Rebalancing   src/optimization/{cost_matrix,rebalance,windows,parallel_windows}.py
    KERNEL 2 — task-parallel across time windows. Greedy baseline, exact min-cost LP
    (scipy HiGHS), fairness-constrained LP variant. Empirical zone-pair cost matrix from
    observed trip distances (no shapefile dependency).
        │
L7  Scenario Simulation          src/simulation/{scenarios,engine,run_kernel3_benchmark}.py
    KERNEL 3 — embarrassingly parallel across (scenario x policy) combinations.
    Reallocation-intensity scenarios, disruption/surge scenarios (labeled synthetic),
    policy counterfactual comparison (no-rebalancing / greedy / LP / LP+fairness).
        │
L8  HPC Execution & Benchmarking  src/hpc/{metrics,run_kernel1_benchmark,workload_adaptation}.py
    Shared timing/memory/CPU instrumentation; the sequential-vs-parallel comparison is
    wrapped around Kernels 1–3 specifically (not a generic "everything parallel" claim).
        │
L9  Evaluation & Visualization    src/viz/plot_benchmarks.py, src/dashboard/app.py
    Static plots from measured CSVs; a Streamlit dashboard that reads ONLY precomputed
    results (no expensive computation on page load).
```

## Why this decomposition (and not something else)

Three kernels were chosen deliberately, each demonstrating a **different** parallel
pattern, rather than parallelizing everything indiscriminately (see
`docs/innovation_scoring.md` for the rejected alternatives):

- **Kernel 1 (data-parallel)**: the natural unit of decomposition is the raw Parquet file
  (one per month, matching how TLC actually publishes data). Zero shared state during
  compute; one cheap reduction at the end.
- **Kernel 2 (task-parallel)**: the natural unit is the time window — each window's
  rebalancing LP is mathematically independent of every other window's. This kernel is
  deliberately kept fine-grained (one LP per task) specifically so its benchmark can
  demonstrate the **cost of parallelism** honestly (see `docs/hpc_analysis.md`) rather
  than being tuned to look good.
- **Kernel 3 (embarrassingly parallel)**: the natural unit is the (scenario, policy)
  combination — a full, independent pipeline re-run. This is the cleanest, highest-payoff
  parallel pattern in the project, and it is used to answer the operational "what if"
  questions, not just to produce a good benchmark number.

## Why `multiprocessing` + `mpi4py`, not Spark/Dask/CUDA (as the graded artifact)

See `docs/innovation_scoring.md` and `docs/hpc_analysis.md` §5 for the full argument and
the measured MPI-vs-multiprocessing contrast. In short: Spark/Dask would parallelize
Kernel 1 "for free," which is convenient but would hide the student's own parallel
algorithm behind a framework — undermining exactly the question a professor is most
likely to ask ("did you write this parallel code, or did the framework?"). CUDA was not
used because none of the three kernels are naturally GPU-shaped workloads at this scale.

## Division of responsibility (AI vs. Optimization vs. Simulation vs. HPC)

- **AI/ML** (`src/forecasting`): demand forecasting, pattern learning, uncertainty
  estimation. Nothing here makes a fleet decision.
- **Optimization** (`src/optimization`): fleet allocation, constraint handling
  (capacity, fairness), multi-objective trade-offs. Consumes AI output; does not produce
  it.
- **Simulation** (`src/simulation`): policy evaluation, disruption testing, what-if
  analysis. Orchestrates Optimization under varied inputs; does not itself optimize.
- **HPC** (`src/hpc`, plus the parallel variants inside each kernel's own module):
  accelerates Kernels 1–3, measures scalability, and (Tier-3) recommends worker counts
  under a documented, auditable rule — not a black-box scheduler.
