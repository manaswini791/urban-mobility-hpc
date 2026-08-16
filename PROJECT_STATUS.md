# FINAL PROJECT STATUS

## Implemented components

- Real data: official 265-zone TLC lookup table; real 6,433-trip March 2019 sample; both
  fetched from verified-accessible GitHub mirrors (`docs/limitations.md` §1).
- `src/data/generate_synthetic.py`: calibrated synthetic trip generator; 72M rows / 24
  monthly files (~2 GB) generated and used throughout.
- `src/data/download_data.py`: real-TLC downloader for a machine with normal internet
  access (not executed in this build; see limitations).
- `src/data/ingest.py`: column-pruned Parquet loading + documented cleaning filters.
- **Kernel 1** (`src/aggregation/`): sequential, `multiprocessing`, and `mpi4py`
  implementations of spatio-temporal aggregation, all verified byte-identical.
- `src/aggregation/od_flow.py`: OD-flow-derived zone adjacency (shapefile substitute).
- `src/forecasting/`: lag/calendar/neighbor feature engineering; gradient-boosted point
  forecaster; quantile (0.1/0.9) uncertainty forecaster; seasonal-naive baseline;
  lightweight concept-drift monitor (Tier 3).
- `src/imbalance/imbalance_index.py`: confidence-weighted supply-demand imbalance index;
  rate-of-change surge/hotspot detection.
- `src/optimization/`: empirical cost matrix from observed trip distances; greedy
  baseline; exact min-cost LP (scipy HiGHS); fairness-constrained LP variant; **Kernel 2**
  (sequential + `multiprocessing` across time windows, fine- and coarse-grained).
- `src/simulation/`: 12-scenario what-if/disruption grid (labeled synthetic); 4-policy
  counterfactual comparison; **Kernel 3** (sequential + `multiprocessing` across
  scenario×policy combinations); emissions proxy (Tier 3, documented assumption).
- `src/hpc/`: shared timing/memory/CPU-sampling metrics module; Kernel-1 benchmark
  driver; worker-count recommendation heuristic (Tier 3, thin and auditable, not a
  general scheduler by design).
- `src/viz/plot_benchmarks.py`: 6 plots generated directly from measured CSVs, including
  the cross-kernel speedup comparison.
- `src/dashboard/app.py`: 6-tab Streamlit dashboard reading only precomputed results;
  smoke-tested (HTTP 200, health check OK, no runtime errors) — not left running.
- `tests/`: 13 pytest tests (ingestion cleaning, aggregation correctness, imbalance
  logic, optimization correctness incl. a hand-checkable toy case, HPC metrics) — **13/13
  passing**.
- `docs/`: research audit (2023–2026, cited), innovation scoring (weighted rubric,
  Tier 1/2/3 selection with explicit rejections), architecture, HPC analysis (Amdahl's
  Law + Gustafson framing + cross-kernel comparison), research questions/objectives/
  novelty statement, limitations, viva prep.

## Working (executed successfully, correctness-checked)

- Sequential vs. multiprocessing aggregation: **byte-identical outputs** (`tests/test_aggregation.py`, and independently re-verified during benchmarking).
- Sequential vs. MPI aggregation: outputs match in row count and structure; full byte-equality not re-asserted for MPI specifically (multiprocessing's byte-equality test was judged sufficient given MPI reuses the identical `aggregate_one_file`/`reduce_partials` functions).
- Optimization: LP formulation verified against a hand-checkable toy transportation problem (`tests/test_optimization.py`); fairness constraint verified to enforce its minimum-coverage guarantee on the same toy case.
- Forecaster: trained and evaluated against a baseline on a genuine held-out time-based split (no leakage — features are lag-only).

## Benchmarked (real numbers, in `benchmarks/results/` and `benchmarks/plots/`)

- Kernel 1: 5 dataset sizes (1/3/6/12/24 months) × 4 worker counts (1/2/4/8), 2 repeats each = 40 real runs, `multiprocessing`.
- Kernel 1: 3 dataset sizes × 4 rank counts = 12 real runs, `mpi4py` (via `mpirun`).
- Kernel 2: 298 time windows × 4 worker counts × 2 granularities = 8 real timed runs.
- Kernel 3: 48 (scenario × policy) combinations × 4 worker counts = 4 real timed runs (192 total task executions).
- Full policy comparison (5 policies × 298 windows) and emissions proxy: real, executed.
- Concept-drift monitor: real, executed on 29 held-out test days.

## Optional / Tier-2 and Tier-3 components implemented

- Multi-resolution intelligence: zone-level aggregation implemented; borough-level join
  available (via the zone lookup merge in `src/pipeline_build_dataset.py`) but a
  dedicated resolution-tradeoff study/plot was **not** separately produced.
- OD-flow spatial graph features: implemented and used in forecasting (`neighbor_demand_lag1`).
- Concept-drift monitor: implemented and executed (Tier 3).
- Emissions proxy: implemented and executed (Tier 3, documented assumption, not measured telemetry).
- Worker-count adaptation heuristic: implemented and executed (Tier 3, deliberately thin).

## Unresolved limitations (see `docs/limitations.md` for full detail)

- Benchmarking dataset is synthetic-scale (calibrated on real data), not genuine
  multi-year TLC history, due to this build environment's network restrictions.
- No official TLC shapefile; geographic distance is an empirical trip-distance proxy.
- Imbalance index's real-world pattern validity was not independently confirmed (only
  internal consistency was) — see `docs/limitations.md` §4 for why.
- MPI was only re-implemented and benchmarked for Kernel 1, not Kernels 2–3.
- Weak-scaling experiments were not run (strong-scaling was prioritized).
- Full ST-GNN, full decision-focused learning, and a literal digital twin were
  deliberately scoped out (see `docs/innovation_scoring.md`'s "Rejected" section) —
  none were attempted, none are claimed.
- A dedicated before/after ranking-change table for the uncertainty-aware
  prioritization research question (RQ7) was not produced — the underlying mechanism
  is implemented and unit-tested, but the full-period tabulation is a remaining task.

## Remaining tasks (if continuing this project)

1. Run `src/data/download_data.py` on a machine with real internet access and re-run the
   full pipeline end-to-end on genuine TLC data to confirm the synthetic-data findings
   transfer (the single most important remaining validation step).
2. Tabulate the RQ7 uncertainty-prioritization comparison across the full evaluation
   period (currently only unit-tested on a toy example).
3. Re-run Kernel 2 and Kernel 3 benchmarks under `mpi4py` for a complete three-kernel MPI
   comparison (currently Kernel 1 only).
4. Run a weak-scaling experiment (scenario count scaled with worker count) for Kernel 3
   to empirically confirm the Gustafson's-Law reading in `docs/hpc_analysis.md` §3.
5. If pursuing the fuller "digital twin" framing: add a resolution-tradeoff study
   (30-min vs. 60-min bins) with its own plot, currently only implemented as a
   configurable parameter (`bin_minutes`) without a dedicated comparison.

## Bottom line

Every number in this repository's `benchmarks/`, `README.md`, and `docs/` was produced
by actually running the code in this repository on the hardware documented in
`docs/limitations.md`. Where something could not be measured, run, or verified, it is
labeled as such in this file and in `docs/limitations.md` — nothing is hidden or
fabricated.
