# Viva Preparation — Direct Answers to the Hard Questions

**"Why is this an HPC project?"**
Because three structurally different, genuinely large computational kernels are
implemented and independently benchmarked: large-scale file-parallel aggregation
(Kernel 1), many-independent-LP task-parallel optimization (Kernel 2), and
embarrassingly-parallel scenario simulation (Kernel 3) — each hand-written by the
student in both sequential and parallel form (`multiprocessing`, and for Kernel 1 also
`mpi4py`), not delegated to a framework's internal parallelism.

**"Why can't you just run it normally?"**
Kernel 1 on the 24-month synthetic dataset takes 37.1s sequential vs. 25.0s at 2 workers
— a real, measured 1.49x speedup. Kernel 3's 48-scenario sweep takes 123.7s sequential
vs. 68.4s at 4 workers (1.81x). At the "recommended" and "stress" dataset tiers this
project defines (see the original design doc), running sequentially is minutes, not
seconds — long enough that a working researcher genuinely wants it faster, and long
enough that the sequential-vs-parallel comparison is not symbolic.

**"What is your actual innovation?"**
See `docs/research_questions.md`'s novelty statement and `docs/innovation_scoring.md`'s
full scoring table. Short version: the HPC pipeline itself (three kernels, honestly
benchmarked including a negative result) + the confidence-weighted imbalance index +
optimization-based fairness-aware rebalancing + the parallel scenario/disruption engine.
Demand forecasting via gradient boosting is explicitly NOT claimed as novel.

**"Why did you choose this algorithm?"**
Forecasting: HistGradientBoostingRegressor over ST-GNN/LSTM because it needs no GPU,
trains in seconds, and keeps the HPC budget on the three kernels rather than on model
training (see `docs/architecture.md`'s Part-J-equivalent comparison in the original
design doc). Optimization: exact min-cost LP (scipy HiGHS) over a greedy heuristic
because it provides a provable optimum and decomposes cleanly by time window for
Kernel 2's parallelism — verified against greedy in `tests/test_optimization.py` on a
hand-checkable toy case. Parallelism: `multiprocessing` as the primary artifact (see
"why not Spark/Dask" below) with `mpi4py` as a secondary explicit-communication
demonstration for Kernel 1.

**"Where did you get the data?"**
`data/reference/taxi_zone_lookup.csv` and `data/raw/real_sample_march2019.csv` are real
(see `docs/limitations.md` §1 for exact provenance and verification commands). The 72M
synthetic rows used for benchmarking are calibrated on that real sample because this
build environment's network could not reach the official TLC archive — verified with
`curl`, not assumed. `src/data/download_data.py` downloads the real archive on request
from any machine with normal internet access, and every downstream module is agnostic to
which source produced its input Parquet files.

**"How do you prove that your parallel implementation is better?"**
Both the sequential and parallel code paths for every kernel call the SAME underlying
function (`aggregate_one_file`, `lp_rebalance`, the scenario `run_one`) — see
`src/aggregation/core.py`, `src/optimization/rebalance.py`, `src/simulation/engine.py`.
`tests/test_aggregation.py` asserts the sequential and multiprocessing outputs are
byte-identical. Benchmarks then compare wall-clock time of the SAME computation via the
SAME code, differing only in orchestration — never two different implementations being
unfairly compared.

**"What happens when the dataset becomes 10x larger?"**
Kernel 1 was measured at 1/3/6/12/24 months — the runtime-vs-size curve
(`benchmarks/plots/kernel1_aggregation_scaling.png`) is close to linear in dataset size
at every worker count, so a 10x-larger dataset (240 months / ~720M rows) would be
expected to take roughly 10x as long sequentially, based on the measured trend — this
is an extrapolation from real measurements, not a new measurement, and is stated as
such. Memory would very likely become the binding constraint before compute time does
on this machine (see `docs/hpc_analysis.md` §4) — `src/hpc/workload_adaptation.py`'s
`recommend_workers()` exists specifically to reason about that trade-off.

**"What are the limitations of your system?"**
`docs/limitations.md`, in full, unhedged. The short list: synthetic-scale benchmarking
data (network-restricted build environment, not a research choice); a derived (not
observed) supply proxy; an empirical (not road-network) distance proxy; benchmarks run
on a 2-core sandbox rather than a real multi-core workstation; MPI only re-implemented
for Kernel 1, not Kernels 2–3; and the imbalance index's real-world validity was not
independently confirmed (only its internal consistency was).
