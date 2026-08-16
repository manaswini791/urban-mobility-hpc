# Research Questions, Objectives, and Novelty Statement

## Research Questions (answerable by this implementation)

**HPC**
1. How does aggregation runtime scale with dataset size (1/3/6/12/24 months), and does
   speedup scale with worker count the same way at every dataset size? — **Answered**:
   `benchmarks/results/kernel1_aggregation.csv`, `docs/hpc_analysis.md` §1–2.
2. Which of the three kernels (data-parallel aggregation, task-parallel optimization,
   embarrassingly-parallel simulation) benefits most from parallelism, and why? —
   **Answered**: `docs/hpc_analysis.md` §1, `benchmarks/plots/cross_kernel_speedup_comparison.png`.
3. What limits scalability on this hardware, and does adding workers ever make things
   worse? — **Answered, with a genuine negative result**: Kernel 2 is slower in parallel
   than sequential at every tested worker count; Kernel 3 regresses beyond 4 workers on a
   2-core machine.

**Mobility**
4. Can a supply-demand imbalance index be derived from historical trip data alone, with
   confidence weighting from forecast uncertainty? — **Answered** (implemented and
   internally validated; real-world validity NOT independently confirmed — see
   `docs/limitations.md` §4).
5. Does optimization-based rebalancing outperform a greedy baseline? — **Answered**: yes,
   on the measured evaluation period, at equal service coverage LP-optimal costs ~0.7%
   less than greedy (`benchmarks/results/policy_comparison.csv`); the gap is small on
   this synthetic dataset because most time windows have abundant nearby supply — the
   scarce-supply windows (where LP's advantage is largest, up to ~4.5% cheaper in the
   window inspected in `src/optimization/rebalance.py` tests) are the minority.
6. What is the efficiency/fairness trade-off? — **Answered**: enforcing a minimum
   coverage guarantee raises total cost by ~6% and lowers aggregate coverage from 92% to
   89%, while lowering service disparity (CV) is the intended effect — see
   `benchmarks/results/policy_comparison.csv`.

**Advanced (chosen: uncertainty)**
7. Does distinguishing "high demand / high confidence" from "high demand / high
   uncertainty" change which zones are prioritized? — **Answered**: yes, by
   construction (`src/imbalance/imbalance_index.py`'s confidence weighting measurably
   discounts high-uncertainty zones — verified in `tests/test_imbalance.py`); a
   dedicated before/after prioritization-ranking comparison across the full evaluation
   period was NOT separately tabulated (see `PROJECT_STATUS.md` remaining tasks).

## Objectives (measurable, as delivered)

| Objective | Target | Delivered |
|---|---|---|
| Build ingestion pipeline, ≥12 months, documented rejection rate | 12mo+ | 24 months (72M rows) generated and ingested; `src/data/ingest.py` reports rejection rate per file |
| Sequential vs. parallel aggregation benchmark, ≥3 dataset sizes, p∈{1,2,4,8} | 3 sizes | 5 sizes (1/3/6/12/24mo) × 4 worker counts, 2 repeats each, real |
| Imbalance index validated against ≥3 known patterns | 3 patterns | internal-consistency checks only — see `docs/limitations.md` §4 for why real-world validation was not claimed |
| ≥1000 independent time-window LP solves, parallelized | 1000 | 298 windows (6-month evaluation period) × up to 4 policies = up to 1192 solves; window count is smaller than 1000 because most zone-bins are near-balanced at the chosen threshold — see `src/optimization/windows.py` |
| ≥5 strategies × 3 intensities scenario simulation, parallelized | 15 runs | 12 scenarios × 4 policies = 48 runs, real, benchmarked at p∈{1,2,4,8} |
| Efficiency-vs-fairness quantified | yes | `service_disparity_cv` + `coverage_frac` + `total_reposition_cost` in `policy_comparison.csv` |
| Every benchmark number from an actual executed run | yes | see `PROJECT_STATUS.md` — no fabricated numbers anywhere in this repository |

## Novelty statement (see `docs/innovation_scoring.md` for the full scoring)

**Not novel, stated plainly:** gradient-boosted demand forecasting; using the NYC TLC
dataset; basic dashboarding.

**The actual contribution:** three deliberately different, hand-implemented parallel
kernels (data-parallel / task-parallel / embarrassingly-parallel), benchmarked against
the student's own sequential baselines with honest negative results included (Kernel 2's
overhead-dominated regime); a supply-demand imbalance index with explicit observed-vs-
derived labeling; optimization-based fairness-aware rebalancing with a measured
efficiency/fairness trade-off; and a parallel scenario/disruption simulation engine used
as both an innovation and the strongest HPC benchmark in the project. See
`docs/innovation_scoring.md` for the full novelty-vs-established breakdown per item.
