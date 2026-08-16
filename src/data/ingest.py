"""Ingestion + cleaning for one trip-record Parquet file (real or synthetic).

This is the single point where raw trip data is validated. Every filtering rule below is
applied identically regardless of whether the file came from the official TLC archive
(`download_data.py`) or the calibrated synthetic generator (`generate_synthetic.py`),
because both produce the same normalized column set.
"""
from __future__ import annotations

import pandas as pd
import pyarrow.parquet as pq

REQUIRED_COLUMNS = [
    "pickup_datetime",
    "dropoff_datetime",
    "PULocationID",
    "DOLocationID",
    "trip_distance",
    "fare_amount",
    "passenger_count",
]

# Real TLC Yellow/Green Parquet files use tpep_*/lpep_* prefixes; normalize to the
# generic names used throughout this project so real and synthetic data are interchangeable.
COLUMN_ALIASES = {
    "tpep_pickup_datetime": "pickup_datetime",
    "tpep_dropoff_datetime": "dropoff_datetime",
    "lpep_pickup_datetime": "pickup_datetime",
    "lpep_dropoff_datetime": "dropoff_datetime",
}

VALID_ZONE_MIN, VALID_ZONE_MAX = 1, 263  # 264/265 are "Unknown" placeholder zones, excluded


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns={k: v for k, v in COLUMN_ALIASES.items() if k in df.columns})


def load_raw(path: str, columns: list[str] | None = None) -> pd.DataFrame:
    """Column-pruned Parquet read (PyArrow) — only requested columns hit memory."""
    if columns is None:
        # discover which of the required/aliased columns actually exist in this file
        schema_names = set(pq.read_schema(path).names)
        alias_hits = [c for c in COLUMN_ALIASES if c in schema_names]
        direct_hits = [c for c in REQUIRED_COLUMNS if c in schema_names]
        columns = sorted(set(alias_hits) | set(direct_hits))
    table = pq.read_table(path, columns=columns)
    df = table.to_pandas()
    return normalize_columns(df)


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Apply documented data-quality filters. Returns (clean_df, rejection_report)."""
    n0 = len(df)
    report = {"input_rows": n0}

    if n0 == 0:
        report.update({"dropped_null_key_fields": 0, "dropped_out_of_range": 0, "output_rows": 0, "reject_rate": 0.0})
        return df, report

    df = df.dropna(subset=["pickup_datetime", "dropoff_datetime", "PULocationID", "DOLocationID"])
    report["dropped_null_key_fields"] = n0 - len(df)
    n1 = len(df)

    df["duration_min"] = (df["dropoff_datetime"] - df["pickup_datetime"]).dt.total_seconds() / 60.0
    valid = (
        (df["duration_min"] > 0)
        & (df["duration_min"] < 24 * 60)  # trips over 24h are data errors, not real trips
        & (df["trip_distance"] >= 0)
        & (df["trip_distance"] < 200)  # NYC-scale sanity bound
        & (df["fare_amount"] > 0)
        & (df["fare_amount"] < 1000)
        & (df["PULocationID"].between(VALID_ZONE_MIN, VALID_ZONE_MAX))
        & (df["DOLocationID"].between(VALID_ZONE_MIN, VALID_ZONE_MAX))
    )
    report["dropped_out_of_range"] = n1 - int(valid.sum())
    df = df[valid].copy()

    if "passenger_count" in df.columns:
        df["passenger_count"] = df["passenger_count"].fillna(1).clip(1, 6)

    report["output_rows"] = len(df)
    report["reject_rate"] = 1.0 - (len(df) / n0 if n0 else 0.0)
    return df, report


def load_and_clean(path: str) -> tuple[pd.DataFrame, dict]:
    df = load_raw(path)
    return clean(df)
