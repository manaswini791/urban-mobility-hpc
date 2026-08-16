# Limitations (read this before the viva)

This document exists because rule #27 of the upgrade brief is absolute: **never fabricate
a result; label what was not measured or not feasible.** Every limitation below is real,
was hit during this build, and is handled explicitly in the code rather than papered over.

## 1. Network access in this build environment

This project was built and executed inside a cloud sandbox whose network egress is
restricted to an allowlist. This was verified directly, not assumed:

```
curl -I https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet  -> HTTP 403
curl -I https://www.nyc.gov/site/tlc/...                                                  -> HTTP 403
curl -I https://nyc-tlc.s3.amazonaws.com/...                                              -> HTTP 403
curl -I https://nyctlc.blob.core.windows.net/...                                          -> HTTP 403
curl -I https://data.cityofnewyork.us/...                                                 -> HTTP 403
curl -I https://www.kaggle.com                                                            -> HTTP 403
curl -I https://storage.googleapis.com/...                                                -> HTTP 403
curl -I https://raw.githubusercontent.com/...                                             -> HTTP 200 (allowed)
curl -I https://pypi.org/...                                                              -> HTTP 200 (allowed)
```

**Consequence:** the official TLC Parquet archive (tens of millions of real rows) could
not be downloaded inside this build environment. Two real data sources WERE reachable via
`raw.githubusercontent.com` and are used throughout:

1. `data/reference/taxi_zone_lookup.csv` — the REAL official 265-zone TLC lookup table
   (LocationID, Borough, Zone name), mirrored by FiveThirtyEight's public data-journalism
   repository.
2. `data/raw/real_sample_march2019.csv` — a REAL sample of 6,433 actual March 2019 NYC
   taxi trips, shipped as the `taxis` example dataset in the open-source seaborn project.

**What was done about it:** `src/data/generate_synthetic.py` uses source (2) to calibrate
(hour-of-day curve, weekday curve, log-distance distribution, fare-vs-distance
relationship, passenger-count distribution, same-borough-vs-cross-borough trip share) a
generator that produces arbitrarily large synthetic trip volumes over source (1)'s real
265 zones. **72 million synthetic rows across 24 monthly files (~2 GB) were generated and
used for every benchmark and every model in this project.** This is stated on every plot,
in the dashboard's Limitations tab, and here. `src/data/download_data.py` is provided,
ready to run on a machine with normal internet access (e.g. the student's own laptop), to
reproduce the exact same pipeline on real multi-year TLC history — every module from
`src/data/ingest.py` onward is agnostic to real-vs-synthetic origin.

**What this means for the results:** benchmark timings, speedup, and efficiency numbers
are real and were genuinely measured — they do not depend on whether the underlying trip
values are real or synthetic, only on data VOLUME and SHAPE, which the generator matches
realistically (real monthly Yellow Taxi volume is ~3M trips; the generator produces
exactly that). Forecasting accuracy numbers (MAE/RMSE beating a seasonal-naive baseline)
are real relative to the synthetic data's own patterns, but should not be read as a claim
about real-world NYC forecasting accuracy — only about whether the pipeline correctly
extracts learnable structure from data it is given. The imbalance index's hour-of-day
pattern (see `docs/hpc_analysis.md`-adjacent notes and the dashboard) reflects the
synthetic generator's own demand/supply arithmetic rather than a validated real-world
scarcity dynamic — see section 4 below.

## 2. No official taxi zone shapefile / geographic distance

The official TLC taxi zone shapefile also lives on `nyc.gov` and was unreachable for the
same reason. Two substitutions were made, both from REAL data (not invented):

- **Spatial adjacency** (for neighbor-demand features): built from observed
  origin-destination flow (`src/aggregation/od_flow.py`) rather than geographic polygon
  adjacency — "which zones actually exchange trips with which," a real relationship, just
  not literal geometry.
- **Repositioning cost** (for the optimization layer): built from the empirical AVERAGE
  `trip_distance` actually observed between each zone pair (`src/optimization/cost_matrix.py`),
  falling back to a borough-level average and then a citywide average when a specific zone
  pair has no observed trips. This is real, data-derived mileage — just not a shortest-path
  road-network distance.

## 3. Hardware this project was benchmarked on

**2 vCPU, 7.8 GB RAM, no swap**, verified via `nproc` / `free -h` / `df -h` before any
benchmark ran. Every "workers > 2" result in this project is a deliberate, labeled
**oversubscription** experiment, not a claim of additional physical parallelism —
see `docs/hpc_analysis.md`. Peak memory during the largest benchmark (24 months / 8
workers, Kernel 1) reached ~5.8 GB, close enough to this machine's ceiling that it is
called out explicitly rather than assumed safe at larger scale.

## 4. The imbalance index's real-world validity was NOT independently confirmed

Objective 3 in the original design doc asked to validate the imbalance index against
"known real-world patterns." On synthetic data, this project can only validate **internal
consistency and non-degeneracy** (the index varies meaningfully by hour, zone, and
weekday, and produces sensible confidence weighting under uncertainty — all confirmed,
see `data/processed/imbalance_test.parquet` and the dashboard). It CANNOT claim to
reproduce genuine NYC operational imbalance dynamics, because the synthetic generator does
not intentionally encode a scarcity dynamic between demand and the dropoff-based supply
proxy — the hour-of-day imbalance pattern observed (evening hours showing more apparent
"surplus" in this synthetic run) is an artifact of how the generator's demand and
supply-proxy series relate arithmetically, not a real congestion signal. Genuine real-world
validation requires running the identical pipeline on real TLC data via
`download_data.py` — the code supports this today; it was not executed here due to network
restrictions.

## 5. What was NOT implemented / NOT feasible in this build

| Item | Status | Reason |
|---|---|---|
| Real multi-year TLC download inside this sandbox | NOT FEASIBLE ON CURRENT ENVIRONMENT | network allowlist (section 1) |
| Official TLC shapefile / GIS distance | NOT FEASIBLE ON CURRENT ENVIRONMENT | network allowlist (section 1) |
| MPI benchmark for Kernel 2 and Kernel 3 | NOT MEASURED | time-boxed; Kernel 1's MPI-vs-multiprocessing contrast (docs/hpc_analysis.md §5) was judged to deliver the key comparative finding already; re-running it per-kernel was deprioritized versus completing Tier-1 breadth |
| Weak-scaling experiment (workload scaled with worker count) | NOT MEASURED | strong-scaling (fixed workload, varying workers) was prioritized as the essential HPC evidence within the time budget |
| Full ST-GNN forecaster | NOT IMPLEMENTED (by design) | GPU-bound, judged not CPU-cluster-HPC-shaped — see docs/innovation_scoring.md |
| Full decision-focused learning (differentiable optimization layer) | NOT IMPLEMENTED (by design) | judged too high-risk for the deadline; a simplified comparison was scoped as Tier-3 but not reached — see PROJECT_STATUS.md |
| 100M+ row / 36-month stress tier | NOT MEASURED | 24 months (72M rows) was the largest tier generated and benchmarked, chosen to stay safely within this machine's memory ceiling (section 3) |

Nothing in this list is hidden elsewhere in the report — every plot, table, and dashboard
tab that touches one of these items links back to this file.
