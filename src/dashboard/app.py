"""Decision-support dashboard — reads ONLY precomputed results (benchmarks/results/*.csv,
data/processed/*.parquet). No expensive computation runs on page load; every figure here
is backed by a file written by an earlier pipeline stage. Run with:

    streamlit run src/dashboard/app.py
"""
from __future__ import annotations

import os
import sys
import json

import pandas as pd
import numpy as np
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

st.set_page_config(page_title="Urban Mobility HPC — Decision Support", layout="wide")

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA = os.path.join(BASE_DIR, "data", "processed")
RESULTS = os.path.join(BASE_DIR, "benchmarks", "results")


def load_csv(name):
    path = os.path.join(RESULTS, name)
    return pd.read_csv(path) if os.path.exists(path) else None


def load_parquet(name):
    path = os.path.join(DATA, name)
    return pd.read_parquet(path) if os.path.exists(path) else None


st.title("Large-Scale Spatio-Temporal Mobility Intelligence — Decision Support")
st.caption(
    "Historical mobility data → large-scale parallel processing → spatio-temporal demand "
    "intelligence → supply-demand imbalance → fleet rebalancing → scenario simulation → "
    "HPC performance. This is a **research prototype**, not a real-time dispatch system — "
    "see the Limitations tab."
)

tabs = st.tabs(
    ["Overview", "Demand & Imbalance", "Fleet Rebalancing", "Scenarios & Policy", "HPC Performance", "Limitations"]
)

# ---------------- Overview ----------------
with tabs[0]:
    agg = load_parquet("zone_timebin_demand_supply.parquet")
    if agg is not None:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Trips aggregated (6mo synthetic)", f"{int(agg['demand_count'].sum()):,}")
        c2.metric("Zones", f"{agg['zone'].nunique()}")
        c3.metric("Time bins", f"{agg['time_bin'].nunique():,}")
        c4.metric("Mean demand / zone-bin", f"{agg['demand_count'].mean():.2f}")
    else:
        st.info("Run `python src/pipeline_build_dataset.py` first to populate this tab.")

    st.subheader("Project story")
    st.markdown(
        """
        1. **Millions of taxi trips** (real zone data + calibrated synthetic volume — see Limitations)
        2. **Spatio-temporal intelligence**: parallel aggregation into a zone x time-bin demand/supply tensor
        3. **Where will demand appear?**: gradient-boosted forecaster + quantile uncertainty
        4. **Where is supply deficient?**: confidence-weighted imbalance index
        5. **What should the fleet do?**: constrained optimization (greedy / LP / LP+fairness)
        6. **What if conditions change?**: parallel scenario & disruption simulation
        7. **How fast can HPC compute it?**: sequential vs. multiprocessing vs. MPI, measured
        """
    )

# ---------------- Demand & Imbalance ----------------
with tabs[1]:
    imb = load_parquet("imbalance_test.parquet")
    if imb is not None:
        st.subheader("Mean confidence-weighted imbalance by hour of day")
        imb2 = imb.copy()
        imb2["hour"] = pd.to_datetime(imb2["time_bin"]).dt.hour
        by_hour = imb2.groupby("hour")["imbalance_confidence_weighted"].mean()
        st.bar_chart(by_hour)

        st.subheader("Forecast accuracy (test period)")
        metrics_path = os.path.join(DATA, "models", "forecast_metrics.json")
        if os.path.exists(metrics_path):
            metrics = json.load(open(metrics_path))
            df_m = pd.DataFrame(metrics["results"])
            st.dataframe(df_m, use_container_width=True)
            st.caption(
                f"80% quantile interval empirical coverage: {metrics['quantile_interval_coverage_pct']:.1f}% "
                f"(mean width {metrics['quantile_interval_mean_width']:.2f})"
            )
    else:
        st.info("Run `python src/forecasting/train.py` first to populate this tab.")

    surge = load_parquet("surge_flags.parquet")
    if surge is not None:
        st.subheader("Surge / hotspot detection")
        st.metric("Flagged surge (zone, time-bin) pairs", f"{int(surge['is_surge'].sum()):,} / {len(surge):,}")

# ---------------- Fleet Rebalancing ----------------
with tabs[2]:
    policy = load_csv("policy_comparison.csv")
    if policy is not None:
        st.subheader("Policy comparison — full evaluation period")
        st.dataframe(policy, use_container_width=True)
        st.bar_chart(policy.set_index("policy")["total_reposition_cost"])
        st.caption("Lower cost + higher coverage_frac is better. `service_disparity_cv` = coefficient of variation of per-zone coverage (lower = fairer).")
    else:
        st.info("Run `python src/optimization/run_policies.py` first to populate this tab.")

    emissions = load_csv("policy_comparison_with_emissions.csv")
    if emissions is not None:
        st.subheader("Estimated repositioning CO2 (proxy, NOT measured — see Limitations)")
        st.bar_chart(emissions.set_index("policy")["estimated_reposition_co2_kg"])

# ---------------- Scenarios & Policy ----------------
with tabs[3]:
    scen = load_csv("kernel3_scenario_outcomes.csv")
    if scen is not None:
        st.subheader("What-if scenario x policy outcomes")
        pivot = scen.pivot_table(index="scenario", columns="policy", values="total_reposition_cost")
        st.dataframe(pivot, use_container_width=True)
        chosen_policy = st.selectbox("Policy", sorted(scen["policy"].unique()), index=0)
        sub = scen[scen["policy"] == chosen_policy].set_index("scenario")
        st.bar_chart(sub["coverage_frac"])
    else:
        st.info("Run `python src/simulation/run_kernel3_benchmark.py` first to populate this tab.")

# ---------------- HPC Performance ----------------
with tabs[4]:
    k1 = load_csv("kernel1_aggregation.csv")
    k3 = load_csv("kernel3_benchmark.csv")
    if k1 is not None:
        st.subheader("Kernel 1 (Aggregation): measured speedup")
        pv = k1.pivot_table(index="workers", columns="n_months", values="speedup")
        st.line_chart(pv)
    if k3 is not None:
        st.subheader("Kernel 3 (Scenario Simulation): measured speedup")
        st.line_chart(k3.set_index("workers")["speedup"])
    st.image("benchmarks/plots/cross_kernel_speedup_comparison.png", caption="Which kernel benefits most from parallelism? (measured)")
    st.caption("All figures on this tab are read directly from benchmarks/results/*.csv — nothing here is simulated or assumed.")

# ---------------- Limitations ----------------
with tabs[5]:
    st.subheader("What this project is honest about")
    st.markdown(
        """
        - **Synthetic-scale data**: this build environment's network is restricted and could not reach
          the official TLC/CloudFront/S3/Kaggle hosts (verified directly — see `docs/limitations.md`).
          The 72M-row dataset used for HPC benchmarking is **synthetic, calibrated on a real 6,433-trip
          sample and the real 265-zone lookup table** — not genuine multi-year TLC history. Run
          `src/data/download_data.py` on a machine with normal internet access to reproduce with real data.
        - **Supply is a derived proxy** (recent drop-offs), never a real idle-vehicle count — TLC data
          contains no such signal, ever.
        - **Disruption scenarios are synthetic, parameterized shocks**, never claimed as observed events.
        - **Zone-pair "distance" is an empirical trip-distance proxy**, not literal road-network geometry
          (the official shapefile lives on nyc.gov, unreachable from this build environment).
        - **This is not a real-time dispatch system.** It is a historical, batch, decision-support
          research prototype.
        """
    )
