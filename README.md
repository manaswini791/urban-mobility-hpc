# Large-Scale Spatio-Temporal Mobility Intelligence: A Parallel Computing Framework for Urban Taxi Demand-Supply Imbalance and Fleet Rebalancing

A B.Tech AI & Data Science final-semester HPC project prototype. Historical NYC taxi
mobility data → parallel spatio-temporal aggregation → demand forecasting with
uncertainty → supply-demand imbalance → optimization-based, fairness-aware fleet
rebalancing → parallel what-if / disruption scenario simulation → rigorous
sequential-vs-parallel HPC benchmarking → a decision-support dashboard.

**Read `docs/limitations.md` first.** This build ran inside a network-restricted cloud
sandbox that could not reach the official TLC data host; the benchmarking dataset is
therefore a **72M-row synthetic dataset calibrated on real data** (real 265-zone lookup
table + a real 6,433-trip sample), not genuine multi-year TLC history. Every result in
this repository is real and was actually executed — nothing is fabricated — but the
input data's *provenance* needs to be understood before quoting any number from this
project. `src/data/download_data.py` reproduces everything on real data from a machine
with normal internet access.

## What this is (and isn't)

This is a research-style HPC prototype, not a real-time dispatch system and not a
polished product. See `docs/viva_prep.md` for direct answers to "why is this HPC," "what's
the actual innovation," and five other questions a strict reviewer will ask.

## Quick start

```bash
pip install -r requirements.txt
# OpenMPI system package also required for the MPI kernel — see requirements.txt

# 1. Regenerate the synthetic benchmarking dataset (~2 GB, ~3 minutes, 72M rows / 24 months)
python src/data/generate_synthetic.py --start-year 2023 --start-month 1 --n-months 24 --rows-per-month 3000000

# 2. Build the processed 6-month working dataset (aggregation + OD-flow graph)
python src/pipeline_build_dataset.py --n-months 6

# 3. Train the forecaster (point + quantile uncertainty)
python src/forecasting/train.py

# 4. Compute imbalance, cost matrix, and run the policy comparison
python -c "
import pandas as pd
from src.imbalance.imbalance_index import compute_imbalance
test = pd.read_parquet('data/processed/forecast_test_predictions.parquet')
compute_imbalance(test).to_parquet('data/processed/imbalance_test.parquet', index=False)
"
python src/optimization/run_policies.py

# 5. Run the HPC benchmarks (real numbers; will take several minutes)
python src/hpc/run_kernel1_benchmark.py --sizes 1 3 6 12 24
python src/optimization/chunked_benchmark.py
python src/simulation/run_kernel3_benchmark.py

# 6. Plots + dashboard
python src/viz/plot_benchmarks.py
streamlit run src/dashboard/app.py

# 7. Tests
pytest tests/ -v
```

Every step above was actually run during development; `benchmarks/results/*.csv` and
`benchmarks/plots/*.png` in this repository are the real output.

## Repository layout

```
src/data/          ingestion, cleaning, real-download script, synthetic generator
src/aggregation/    Kernel 1 — spatio-temporal aggregation (sequential / multiprocessing / MPI)
src/forecasting/    feature engineering, GBM point + quantile forecaster, drift monitor
src/imbalance/      supply-demand imbalance index, surge/hotspot detection
src/optimization/   Kernel 2 — cost matrix, greedy/LP/fairness rebalancing, parallel windows
src/simulation/     Kernel 3 — scenario grid, policy engine, parallel benchmark, emissions proxy
src/hpc/            timing/memory/CPU metrics, Kernel-1 benchmark driver, worker-count heuristic
src/viz/            benchmark plotting
src/dashboard/      Streamlit decision-support dashboard (reads precomputed results only)
tests/              pytest suite (13 tests, all passing — correctness + toy-case optimality)
docs/               research audit, innovation scoring, architecture, HPC analysis,
                    research questions, limitations, viva prep
benchmarks/         results/*.csv and plots/*.png — real, measured, reproducible
PROJECT_STATUS.md   what's implemented / working / benchmarked / not measured
```

## Headline measured results

**Kernel 1 (aggregation), 24 months / 6.88M rows:**

| Workers | Time (s) | Speedup | Efficiency |
|---:|---:|---:|---:|
| 1 (sequential) | 37.12 | 1.00 | 1.00 |
| 2 | 24.98 | 1.49 | 0.74 |
| 4 (oversubscribed, 2 physical cores) | 30.80 | 1.21 | 0.30 |
| 8 (oversubscribed) | 42.41 | 0.87 | 0.11 |

**Kernel 3 (48 scenario x policy simulations):**

| Workers | Time (s) | Speedup | Efficiency |
|---:|---:|---:|---:|
| 1 | 123.68 | 1.00 | 1.00 |
| 2 | 73.69 | 1.68 | 0.84 |
| 4 (oversubscribed) | 68.42 | 1.81 | 0.45 |
| 8 (oversubscribed) | 80.43 | 1.54 | 0.19 |

**Kernel 2 (298 optimization windows, fine-grained):** parallel is **slower than
sequential at every worker count tested** (0.51x at 2 workers, degrading further) — a
genuine, measured demonstration that process-based parallelism has a real cost that can
exceed its benefit at fine task granularity. See `docs/hpc_analysis.md` for the full
Amdahl's-Law reading of all three kernels and why this is not a bug.

**Forecasting:** gradient-boosted point forecast MAE 2.276 vs. seasonal-naive baseline
MAE 3.289 (31% improvement); 80%-nominal quantile interval achieved 89.4% empirical
coverage.

**Fleet rebalancing:** LP-optimal beats greedy at equal coverage (789.86 vs. 795.41 total
repositioning cost over the evaluation period); a 50%/80% minimum-coverage fairness
constraint raises cost to 742.10 while lowering aggregate coverage from 92.0% to 89.0%
— see `benchmarks/results/policy_comparison.csv` for the full table including the
service-disparity (coefficient of variation) metric.

## Documentation map

- `docs/research_audit.md` — 2023–2026 literature audit and what it did/didn't justify keeping
- `docs/innovation_scoring.md` — weighted scoring of 11 candidate innovations, Tier 1/2/3 selection
- `docs/architecture.md` — full layer-by-layer design and why
- `docs/hpc_analysis.md` — Amdahl's Law, cost-of-parallelism, cross-kernel comparison (the core HPC argument)
- `docs/research_questions.md` — research questions, measurable objectives, novelty statement
- `docs/limitations.md` — **read this before quoting any number from this project**
- `docs/viva_prep.md` — direct answers to the 8 hard questions a reviewer will ask
- `PROJECT_STATUS.md` — implemented / working / benchmarked / not measured, in one place

## References

- [NYC TLC Trip Record Data (official)](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)
- [Taxi zone lookup table (real data used in this project)](https://raw.githubusercontent.com/fivethirtyeight/uber-tlc-foil-response/master/uber-trip-data/taxi-zone-lookup.csv)
- [seaborn `taxis` sample dataset (real data used in this project)](https://raw.githubusercontent.com/mwaskom/seaborn-data/master/taxis.csv)
- Full literature list: `docs/research_audit.md`
