# Research Audit (2023–2026) and Upgrade Rationale

This audit updates the original project design with a critical look at where current
(2023–2026) research is heading, what is already routine, what is genuinely hard, and
— most importantly — what is actually buildable by a B.Tech student on open NYC TLC
data with student-scale compute. It is intentionally short: the goal is a decision
document, not a literature review.

## 1. What is already common (established, not novel if we did it alone)

- **Single-resolution demand forecasting** (ARIMA/Holt-Winters, gradient-boosted trees,
  or a single LSTM) over a fixed zone/grid. Textbook-level, still the default in most
  student projects.
- **Spatio-temporal graph neural networks (ST-GNN)** for traffic/demand forecasting are
  now a mature, heavily published sub-field (surveys as recent as 2025 catalogue dozens
  of GCN+temporal-attention variants) — see the ScienceDirect 2025 survey below. ST-GNNs
  are common in *research*, but still uncommon (and GPU-heavy) in student projects, so
  they remain a legitimate but *optional/advanced* differentiator, not a Tier-1 must-have.
- **Big-data engine benchmarking on this exact dataset.** NYC TLC trip data is a
  recognized standard benchmark for comparing Pandas/Dask/Spark/Polars/Bodo — this
  confirms the dataset's legitimacy as a large-data workload, but also means using
  Spark/Dask as *the graded parallel artifact* is not novel and (per the original design
  doc) risks hiding the student's own parallel algorithm inside a framework.

## 2. What is currently considered advanced (2023–2026)

- **Decision-focused / predict-then-optimize learning.** Rather than training a
  forecaster purely to minimize MAE/RMSE and then feeding it into a separate optimizer,
  recent transportation-science work (e.g. *"Decision-focused learning for optimal
  subsidy allocation in ride-hailing services,"* ScienceDirect 2025) trains or selects
  models with the downstream *decision cost* in the loop, not just prediction error.
  Full decision-focused learning requires differentiating through an optimization layer
  (cvxpylayers-style), which is genuinely hard to implement correctly in a short
  deadline. A **simplified, defensible stand-in** — comparing a MAE-optimized model
  against a model *selected* by realized downstream rebalancing cost on a validation
  split — captures the research question without requiring differentiable optimization.
- **Uncertainty-aware / probabilistic demand prediction.** A 2025 ScienceDirect paper on
  *"Uncertainty-aware probabilistic travel demand prediction for mobility-on-demand
  services"* confirms this is an active, current direction, not a settled one — quantile
  or interval forecasting feeding a confidence-weighted downstream decision is a
  legitimate, currently-relevant contribution at student scale.
- **Anticipatory / regret-aware fleet repositioning.** Work such as *"Regime-Calibrated
  Fleet Repositioning with a Spatial Queue-Regret Decomposition"* (arXiv, 2026) and
  *"Anticipatory rebalancing of RoboTaxi systems"* (ScienceDirect, 2023) frames
  repositioning as a constrained decision problem under queueing/regret considerations,
  reinforcing that **optimization-based, not greedy, rebalancing is the current
  standard for anything claiming rigor.**
- **Disruption-aware / resilient mobility and digital twins.** 2024–2025 work (e.g. a
  digital-twin-based risk-aware analytics paper, arXiv 2407.15025; ITS-community studies
  of ridesourcing response to unplanned rail disruptions) shows growing interest in
  *how mobility systems respond to shocks*, and in lightweight "digital twin" framings
  for policy testing rather than literal 3D city simulation. This validates a
  **scenario/counterfactual simulation engine** (not a literal 3D twin) as a current,
  legitimate framing.
- **Concept drift monitoring for forecasting in dynamic environments.** Recent surveys
  (MDPI 2024, Frontiers in AI 2024) and applied work (PELT-driven drift detection,
  ScienceDirect 2025) confirm that treating a forecaster as static is increasingly seen
  as a weakness — a small, honest drift-detection experiment is timely and cheap.

## 3. What is still difficult (and correctly out of scope here)

- Full decision-focused learning with differentiable optimization layers.
- Deep reinforcement learning repositioning policies trained on real driver telemetry.
- Literal 3D/geospatial digital twins with live GPS ingestion.
- ST-GNN training at a competitive research scale (multi-day, multi-GPU).
- True real-time dispatch — historical TLC data cannot support this; any "future state"
  in this project is a **labeled simulation**, never a live feed.

## 4. Ideas requiring data we do not have

- Real-time vehicle GPS / actual idle-vehicle counts — not in TLC data, ever. Supply is
  and remains a **derived proxy** throughout this project.
- Actual unmet demand (passengers who could not get a taxi) — not recorded.
  Surge/disruption scenarios are therefore **simulated, parameterized shocks**, not
  observed events, and are labeled as such everywhere they appear.
- True road-network shortest-path distances and zone polygon geometry — the official
  TLC shapefile lives on `nyc.gov`, which (see `docs/limitations.md`) is not reachable
  from this build environment's network allowlist. We substitute an **empirical
  zone-pair distance proxy derived from observed average trip distances** between zone
  pairs in the trip data itself — a real, data-derived quantity, just not literal
  road-network geometry.

## 5. Ideas suitable for HPC vs. not

**Suitable (kept, and expanded into a 3-level parallel hierarchy):**
large-scale aggregation (data-parallel), per-time-window constrained optimization
(task-parallel), and multi-scenario/multi-policy simulation (embarrassingly parallel) —
plus, new in this revision, an explicit **hybrid MPI+multiprocessing** experiment and a
**cost-of-parallelism / oversubscription** experiment, both requested in the upgrade
brief and both cheap to run once the three kernels exist.

**Not suitable / rejected for the HPC storyline:** ST-GNN training (GPU-bound, not
CPU-cluster-shaped), full decision-focused learning (dominated by autodiff cost, not
parallel-friendly at this scale), literal digital-twin rendering (a UI/engineering cost,
not a computational one).

## 6. Sources consulted for this revision

- [Spatio-temporal prediction using graph neural networks: A survey (ScienceDirect, 2025)](https://www.sciencedirect.com/science/article/abs/pii/S0925231225010720)
- [Anticipatory rebalancing of RoboTaxi systems (ScienceDirect, 2023)](https://www.sciencedirect.com/science/article/abs/pii/S0968090X23001857)
- [Regime-Calibrated Fleet Repositioning with a Spatial Queue-Regret Decomposition (arXiv, 2026)](https://arxiv.org/html/2604.03883v2)
- [Decision-focused learning for optimal subsidy allocation in ride-hailing services (ScienceDirect, 2025)](https://www.sciencedirect.com/science/article/abs/pii/S0968090X25003055)
- [Uncertainty-aware probabilistic travel demand prediction for mobility-on-demand services (ScienceDirect, 2025)](https://www.sciencedirect.com/science/article/pii/S0968090X25003870)
- [Digital Twin-based Driver Risk-Aware Intelligent Mobility Analytics for Urban Transportation Management (arXiv 2407.15025)](https://arxiv.org/abs/2407.15025)
- [Digital Twin for mobility: simulation integrated approach for demand matrices calibration (ScienceDirect, 2025)](https://www.sciencedirect.com/science/article/pii/S2352146525003126)
- [Enhancing forecasting accuracy in dynamic environments via PELT-driven drift detection (ScienceDirect, 2025)](https://www.sciencedirect.com/science/article/pii/S2949821X2500225X)
- [Evolving Strategies in Machine Learning: A Systematic Review of Concept Drift Detection (MDPI, 2024)](https://www.mdpi.com/2078-2489/15/12/786)
- [Bodo: Python data processing engine comparison with NYC Taxi trips](https://www.bodo.ai/blog/python-data-processing-engine-comparison-with-nyc-taxi-trips-bodo-vs-spark-dask-ray)

*(Full URLs also carried in the top-level README references section.)*
