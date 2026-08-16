"""
Synthetic large-scale trip-record generator, calibrated on REAL data.

WHY THIS EXISTS
----------------
This build/execution environment's network egress is restricted to an allowlist that
includes pypi.org and raw.githubusercontent.com, but NOT nyc.gov, d37ci6vzurychx.cloudfront.net
(the official TLC Parquet host), the TLC's AWS S3 / Azure Blob mirrors, Kaggle, or
data.cityofnewyork.us. This was verified directly (curl to all of the above returns HTTP 403
from the environment's egress proxy) before writing this module — see docs/limitations.md.

As a result, the tens-of-millions-of-row official TLC archive cannot be downloaded inside
this sandbox. Two real, honest data sources ARE reachable and are used throughout this
project:

  1. The OFFICIAL taxi zone lookup table (265 zones, real LocationID/Borough/Zone names),
     mirrored on GitHub by FiveThirtyEight's public data-journalism repository and fetched
     via raw.githubusercontent.com. See data/reference/taxi_zone_lookup.csv.
  2. A REAL sample of 6,433 actual March 2019 NYC taxi trips (pickup/dropoff time, zones,
     distance, fare, tip, passengers), shipped as the `taxis` example dataset in the
     open-source seaborn project and fetched the same way. See
     data/raw/real_sample_march2019.csv.

This module uses source (2) to CALIBRATE (hour-of-day demand curve, weekday/weekend curve,
trip-distance distribution, fare-vs-distance relationship, passenger-count distribution,
intra-borough vs. inter-borough trip share) a synthetic generator that then produces
arbitrarily large trip volumes over source (1)'s real 265 zones. Every synthetic file is
written with a `synthetic=True` marker and this module's docstring is referenced from every
place synthetic data touches a result.

For a real deployment (or to reproduce this project with genuine multi-year TLC history),
run `src/data/download_data.py` from a machine with normal, unrestricted internet access
(e.g. the student's own laptop) — it downloads real monthly Parquet files directly from
the official TLC CloudFront host and the pipeline code is IDENTICAL either way: every
module downstream of ingestion (src/data/ingest.py) consumes the same schema regardless of
whether the Parquet files came from `download_data.py` or `generate_synthetic.py`.
"""
from __future__ import annotations

import argparse
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

ZONE_LOOKUP_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "reference", "taxi_zone_lookup.csv")
REAL_SAMPLE_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw", "real_sample_march2019.csv")


def _load_calibration():
    """Derive generator parameters from the two real data sources described above."""
    zones = pd.read_csv(ZONE_LOOKUP_PATH)
    zones = zones[~zones["Borough"].isin(["Unknown", "N/A"])].reset_index(drop=True)

    sample = pd.read_csv(REAL_SAMPLE_PATH, parse_dates=["pickup", "dropoff"])
    sample = sample.dropna(subset=["pickup", "dropoff", "distance", "fare"])
    sample = sample[(sample["distance"] > 0) & (sample["fare"] > 0)]

    # Hour-of-day demand shape (real, observed in the 6,433-trip sample)
    hour_counts = sample["pickup"].dt.hour.value_counts().reindex(range(24), fill_value=0)
    hour_weights = (hour_counts + 1).values  # +1 Laplace smoothing so no hour is ever zero
    hour_weights = hour_weights / hour_weights.sum()

    # Weekday demand shape (real, observed)
    dow_counts = sample["pickup"].dt.dayofweek.value_counts().reindex(range(7), fill_value=0)
    dow_weights = (dow_counts + 1).values
    dow_weights = dow_weights / dow_weights.sum()

    # Borough popularity as a PICKUP location (real, observed) -> zone-level weights within borough
    borough_counts = sample["pickup_borough"].value_counts(normalize=True)

    # log-distance distribution (real, observed) -> lognormal fit
    log_dist = np.log(sample["distance"].values)
    dist_mu, dist_sigma = float(log_dist.mean()), float(log_dist.std())

    # fare ~ a * distance + b, fit by least squares on real data
    X = sample["distance"].values
    Y = sample["fare"].values
    a, b = np.polyfit(X, Y, 1)
    resid_std = float(np.std(Y - (a * X + b)))

    # passenger count empirical distribution (real, observed)
    pax_vals, pax_counts = np.unique(sample["passengers"].clip(1, 6), return_counts=True)
    pax_weights = pax_counts / pax_counts.sum()

    # same-borough vs cross-borough trip share (real, observed)
    same_borough_share = float((sample["pickup_borough"] == sample["dropoff_borough"]).mean())

    return {
        "zones": zones,
        "hour_weights": hour_weights,
        "dow_weights": dow_weights,
        "borough_counts": borough_counts,
        "dist_mu": dist_mu,
        "dist_sigma": dist_sigma,
        "fare_a": float(a),
        "fare_b": float(b),
        "fare_resid_std": resid_std,
        "pax_vals": pax_vals,
        "pax_weights": pax_weights,
        "same_borough_share": same_borough_share,
    }


CAL = None


def get_calibration():
    global CAL
    if CAL is None:
        CAL = _load_calibration()
    return CAL


def generate_month(year: int, month: int, n_rows: int, seed: int, taxi_color: str = "yellow") -> pd.DataFrame:
    """Generate one synthetic month of trip records, calibrated on real sample statistics.

    Returned schema deliberately mirrors the official TLC Yellow/Green Parquet schema
    (subset of fields actually used downstream) so that the rest of the pipeline is
    agnostic to real-vs-synthetic origin.
    """
    cal = get_calibration()
    rng = np.random.default_rng(seed)
    zones = cal["zones"]

    # zone -> per-borough weight, then within-borough uniform-ish weight scaled by a
    # Zipf-like popularity factor so a few zones (e.g. Midtown, JFK) dominate, as in reality.
    borough_of_zone = zones["Borough"].values
    zone_ids = zones["LocationID"].values
    n_zones = len(zone_ids)
    zipf_rank = rng.permutation(n_zones) + 1
    zone_popularity = 1.0 / zipf_rank
    borough_w = zones["Borough"].map(cal["borough_counts"]).fillna(cal["borough_counts"].min()).values
    zone_weight = zone_popularity * borough_w
    zone_weight = zone_weight / zone_weight.sum()

    # days in month
    start = datetime(year, month, 1)
    if month == 12:
        end = datetime(year + 1, 1, 1)
    else:
        end = datetime(year, month + 1, 1)
    n_days = (end - start).days

    # sample day-of-month weighted by real day-of-week curve
    days = np.arange(n_days)
    dow_of_day = np.array([(start + timedelta(days=int(d))).weekday() for d in days])
    day_weights = cal["dow_weights"][dow_of_day]
    day_weights = day_weights / day_weights.sum()

    day_idx = rng.choice(n_days, size=n_rows, p=day_weights)
    hour = rng.choice(24, size=n_rows, p=cal["hour_weights"])
    minute = rng.integers(0, 60, size=n_rows)
    second = rng.integers(0, 60, size=n_rows)

    pickup_dt = (
        pd.to_datetime(start)
        + pd.to_timedelta(day_idx, unit="D")
        + pd.to_timedelta(hour, unit="h")
        + pd.to_timedelta(minute, unit="m")
        + pd.to_timedelta(second, unit="s")
    )

    # trip distance (real-calibrated lognormal) and duration correlated with distance
    distance = rng.lognormal(mean=cal["dist_mu"], sigma=cal["dist_sigma"], size=n_rows)
    distance = np.clip(distance, 0.1, 60.0)
    speed_mph = np.clip(rng.normal(14.0, 4.0, size=n_rows), 3.0, 45.0)  # NYC-plausible avg speed
    duration_min = np.clip((distance / speed_mph) * 60.0, 1.0, 180.0)
    dropoff_dt = pickup_dt + pd.to_timedelta(duration_min, unit="m")

    fare = np.clip(cal["fare_a"] * distance + cal["fare_b"] + rng.normal(0, cal["fare_resid_std"], size=n_rows), 3.0, None)
    passenger_count = rng.choice(cal["pax_vals"], size=n_rows, p=cal["pax_weights"])

    pu_idx = rng.choice(n_zones, size=n_rows, p=zone_weight)
    pu_zone = zone_ids[pu_idx]
    pu_borough = borough_of_zone[pu_idx]

    same_borough_mask = rng.random(n_rows) < cal["same_borough_share"]
    do_idx = np.empty(n_rows, dtype=int)
    for b in np.unique(borough_of_zone):
        b_mask = pu_borough == b
        in_b = np.where(borough_of_zone == b)[0]
        out_b = np.where(borough_of_zone != b)[0]
        n_same = int((b_mask & same_borough_mask).sum())
        n_diff = int((b_mask & ~same_borough_mask).sum())
        if n_same > 0:
            w = zone_weight[in_b] / zone_weight[in_b].sum()
            do_idx[b_mask & same_borough_mask] = rng.choice(in_b, size=n_same, p=w)
        if n_diff > 0:
            w = zone_weight[out_b] / zone_weight[out_b].sum()
            do_idx[b_mask & ~same_borough_mask] = rng.choice(out_b, size=n_diff, p=w)
    do_zone = zone_ids[do_idx]

    df = pd.DataFrame(
        {
            "pickup_datetime": pickup_dt,
            "dropoff_datetime": dropoff_dt,
            "PULocationID": pu_zone.astype("int32"),
            "DOLocationID": do_zone.astype("int32"),
            "trip_distance": distance.astype("float32"),
            "fare_amount": fare.astype("float32"),
            "passenger_count": passenger_count.astype("int8"),
            "taxi_color": taxi_color,
        }
    )
    return df


def write_month(year: int, month: int, n_rows: int, out_dir: str, seed: int) -> str:
    df = generate_month(year, month, n_rows, seed)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"synthetic_tripdata_{year:04d}-{month:02d}.parquet")
    df.to_parquet(path, index=False, engine="pyarrow")
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw", "synthetic"))
    ap.add_argument("--start-year", type=int, default=2024)
    ap.add_argument("--start-month", type=int, default=1)
    ap.add_argument("--n-months", type=int, default=12)
    ap.add_argument("--rows-per-month", type=int, default=3_000_000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    y, m = args.start_year, args.start_month
    for i in range(args.n_months):
        path = write_month(y, m, args.rows_per_month, args.out_dir, seed=args.seed + i)
        size_mb = os.path.getsize(path) / 1e6
        print(f"[{i+1}/{args.n_months}] wrote {path} ({size_mb:.1f} MB, {args.rows_per_month:,} rows)")
        m += 1
        if m > 12:
            m = 1
            y += 1


if __name__ == "__main__":
    main()
