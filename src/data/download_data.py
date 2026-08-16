"""
Run this on a machine with NORMAL internet access (e.g. your own laptop) — the cloud
build environment used to develop this project has a network allowlist that blocks
nyc.gov / cloudfront.net (see docs/limitations.md), so real TLC downloads could not be
executed there. This script downloads genuine official TLC Parquet files; every
downstream module (ingest.py onward) accepts files from either this script or
generate_synthetic.py interchangeably, since both write the same normalized schema
after src/data/ingest.py's load step.

Usage:
    python src/data/download_data.py --taxi-type yellow --start 2024-01 --end 2024-12 \
        --out-dir data/raw/real

Official source (see docs/README references):
    https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
Files live at:
    https://d37ci6vzurychx.cloudfront.net/trip-data/{yellow|green}_tripdata_{YYYY-MM}.parquet
"""
from __future__ import annotations

import argparse
import os
import sys
import urllib.request
from datetime import date

BASE_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/{taxi_type}_tripdata_{ym}.parquet"


def month_range(start: str, end: str):
    sy, sm = map(int, start.split("-"))
    ey, em = map(int, end.split("-"))
    y, m = sy, sm
    while (y, m) <= (ey, em):
        yield f"{y:04d}-{m:02d}"
        m += 1
        if m > 12:
            m = 1
            y += 1


def download_one(taxi_type: str, ym: str, out_dir: str) -> str:
    url = BASE_URL.format(taxi_type=taxi_type, ym=ym)
    os.makedirs(out_dir, exist_ok=True)
    dest = os.path.join(out_dir, f"{taxi_type}_tripdata_{ym}.parquet")
    if os.path.exists(dest):
        print(f"[skip] {dest} already exists")
        return dest
    print(f"[downloading] {url}")
    urllib.request.urlretrieve(url, dest)
    print(f"[done] {dest} ({os.path.getsize(dest)/1e6:.1f} MB)")
    return dest


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--taxi-type", choices=["yellow", "green"], default="yellow")
    ap.add_argument("--start", default="2024-01", help="YYYY-MM")
    ap.add_argument("--end", default="2024-12", help="YYYY-MM")
    ap.add_argument("--out-dir", default="data/raw/real")
    args = ap.parse_args()

    ok, failed = [], []
    for ym in month_range(args.start, args.end):
        try:
            ok.append(download_one(args.taxi_type, ym, args.out_dir))
        except Exception as e:  # noqa: BLE001
            print(f"[FAILED] {ym}: {e}", file=sys.stderr)
            failed.append(ym)

    print(f"\nDownloaded {len(ok)} file(s); {len(failed)} failed: {failed}")
    print("\nAlso fetch the reference files once:")
    print("  taxi_zone_lookup.csv : https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv")
    print("  taxi_zones shapefile : https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page (Taxi Zone Shapefile link)")


if __name__ == "__main__":
    main()
