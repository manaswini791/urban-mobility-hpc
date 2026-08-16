# Innovation Scoring and Tier Selection

Eleven candidate upgrades (from the master upgrade brief) were scored against the
weighted rubric supplied: Real-world value 20%, HPC relevance 20%, Research novelty 15%,
Data feasibility 15%, Implementation feasibility 15%, Evaluation clarity 10%, Viva
defensibility 5%. Scores are the author's (this project's) qualitative judgment on a
0–10 scale per criterion — they are a planning artifact, not a measured experimental
result, and are labeled as such.

| # | Candidate | Real-world 20% | HPC 20% | Novelty 15% | Data feas. 15% | Impl. feas. 15% | Eval. clarity 10% | Viva 5% | **Weighted score** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| L | HPC as experimental research object (strong/weak scaling, Amdahl/Gustafson, cost-of-parallelism) | 7 | 10 | 7 | 10 | 8 | 9 | 10 | **8.55** |
| E/O | Scenario simulation + counterfactual policy engine ("lightweight digital twin") | 8 | 9 | 6 | 9 | 8 | 8 | 9 | **8.10** |
| K | Hierarchical parallel architecture (data + task + scenario, hybrid MPI+multiprocessing) | 6 | 10 | 6 | 10 | 7 | 8 | 9 | **7.90** |
| C | Multi-objective constrained optimization (efficiency / cost / fairness trade-off) | 8 | 7 | 7 | 9 | 7 | 8 | 8 | **7.65** |
| J | Fairness / service-accessibility metric + constraint | 8 | 5 | 6 | 9 | 8 | 9 | 8 | **7.35** |
| B | Uncertainty-aware, confidence-weighted rebalancing | 8 | 5 | 8 | 8 | 7 | 7 | 8 | **7.15** |
| D | Disruption / resilience scenario testing | 7 | 7 | 6 | 8 | 7 | 7 | 7 | **7.00** |
| F | Multi-resolution intelligence + resolution trade-off study | 6 | 6 | 5 | 9 | 8 | 7 | 6 | **6.70** |
| A | Simplified decision-focused (predict-then-optimize) comparison | 7 | 4 | 9 | 7 | 5 | 6 | 7 | **6.30** |
| M | Automatic workload/worker-count adaptation | 4 | 6 | 5 | 10 | 6 | 5 | 5 | **5.90** |
| G | Spatial graph features (adjacency / OD-flow, no full GNN) | 6 | 4 | 5 | 7 | 7 | 6 | 6 | **5.75** |
| I | Carbon/energy-aware objective (emissions proxy) | 6 | 3 | 6 | 6 | 8 | 6 | 6 | **5.70** |
| H | Lightweight concept-drift monitoring | 5 | 3 | 6 | 7 | 6 | 6 | 5 | **5.30** |

*(K and L overlap heavily in implementation — both are "the HPC contribution" — so they
are merged into a single Tier-1 pillar below. E/O similarly merge into one pillar: the
scenario engine and the policy-counterfactual engine are the same code path evaluated
two ways.)*

## Tier 1 — MUST HAVE (the project is complete without anything else)

1. **Multi-level parallel HPC architecture with rigorous scaling analysis** (L + K
   merged) — data-parallel aggregation, task-parallel optimization, embarrassingly
   parallel simulation; sequential vs. multiprocessing vs. MPI; strong scaling,
   cost-of-parallelism/oversubscription, Amdahl's-law discussion.
2. **Scenario simulation + counterfactual policy comparison engine** (E + O merged) —
   No-rebalancing / Greedy / Optimization / Optimization+Fairness / Optimization+
   Uncertainty / Optimization+Disruption policies, compared on common metrics.
3. **Multi-objective, fairness-constrained optimization** (C + J merged) — efficiency
   (repositioning cost, residual imbalance) vs. minimum-coverage fairness, via an
   epsilon-constraint formulation with a reported trade-off curve.
4. **Uncertainty-aware, confidence-weighted imbalance and rebalancing** (B) — quantile
   forecasts distinguish "high demand / high confidence" from "high demand / high
   uncertainty" and this discount is applied before optimization.
5. **Disruption/resilience scenario testing** (D) — folds into pillar 2 as a labeled
   scenario family (subway-interruption-like, airport-surge-like, borough-level fleet
   reduction), each explicitly a **synthetic, parameterized shock**, never claimed as
   observed.

## Tier 2 — HIGH VALUE (implemented because the core stayed stable)

6. **Multi-resolution intelligence** (F) — zone-level and borough-level, at 30-minute
   and 60-minute bins, with an explicit resolution-tradeoff note (not a full adaptive
   resolution scheduler — that step was judged not worth its implementation cost).
7. **Spatial graph features from OD-flow** (G) — zone-adjacency substitute built from
   observed origin-destination flow correlations (since the official geographic
   shapefile is unreachable from this build environment — see limitations), used as
   engineered neighbor-demand features. Explicitly **not** a GNN.

## Tier 3 — ADVANCED (only implemented if time/resources allowed; each independently droppable)

8. **Simplified decision-focused comparison** (A) — compare a MAE-selected model
   against a rebalancing-cost-selected model on the same validation split; a
   defensible stand-in for full decision-focused learning.
9. **Lightweight concept-drift monitor** (H) — rolling forecast-error tracking with a
   drift flag, not a full online-learning system.
10. **Carbon/energy-aware objective term** (I) — an explicit, clearly-labeled emissions
    *proxy* (distance × documented constant) added as an optional cost term.

## Rejected (explicitly out of scope, with reasons)

- **Full ST-GNN forecaster** — GPU-bound, not CPU-cluster-HPC-shaped, high implementation
  risk against a short deadline; noted as a credible future-work direction only.
- **Deep reinforcement learning repositioning** — needs simulation-grade training
  infrastructure and reward shaping well beyond a semester's HPC-course scope.
- **Literal 3D/GIS digital twin** — an engineering/rendering cost, not a computational
  one; the project instead uses the term "policy simulator" and avoids the "digital
  twin" label to prevent over-claiming.
- **Automatic workload/worker-count adaptation (M)** (score 5.90, borderline) — real but
  modest value; implemented only as a **thin, clearly-labeled heuristic**
  (`recommend_workers(data_size, cpu_count)`), not a general scheduler, to avoid
  spending Tier-1 time on a Tier-3 idea.
- **Full real-time dispatch / live GPS ingestion** — historical TLC data structurally
  cannot support this; explicitly and repeatedly disclaimed throughout the project.
- **Spark/Dask/CUDA as the graded HPC artifact** — would hide the student's own
  parallel algorithm behind a framework or require GPU infrastructure not available in
  this build environment; kept out of the core benchmark by design (see
  `docs/architecture.md`).
