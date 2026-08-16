"""Zone-adjacency substitute built from observed origin-destination (OD) flow, used in
place of the official TLC geographic shapefile (unreachable from this build environment's
network allowlist — see docs/limitations.md). This is a REAL, data-derived relationship
(which zones actually exchange trips with which other zones), just not literal road-network
geometry. Documented explicitly wherever it is used (Tier-2 innovation #7, see
docs/innovation_scoring.md).
"""
from __future__ import annotations

import sys
import os
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.data.ingest import load_and_clean  # noqa: E402


def od_flow_for_file(path: str) -> pd.DataFrame:
    df, _ = load_and_clean(path)
    if len(df) == 0:
        return pd.DataFrame(columns=["PULocationID", "DOLocationID", "flow"])
    flow = (
        df.groupby(["PULocationID", "DOLocationID"], observed=True)
        .size()
        .rename("flow")
        .reset_index()
    )
    return flow


def build_od_flow(files: list[str]) -> pd.DataFrame:
    parts = [od_flow_for_file(f) for f in files]
    allp = pd.concat(parts, ignore_index=True)
    return allp.groupby(["PULocationID", "DOLocationID"], as_index=False)["flow"].sum()


def top_k_neighbors(od_flow: pd.DataFrame, k: int = 5) -> dict[int, list[int]]:
    """For each zone, its top-k neighbors by combined inbound+outbound observed flow
    (excluding self-loops), used as the neighbor-demand feature's adjacency set."""
    sym = pd.concat(
        [
            od_flow.rename(columns={"PULocationID": "a", "DOLocationID": "b"}),
            od_flow.rename(columns={"DOLocationID": "a", "PULocationID": "b"}),
        ]
    )
    sym = sym[sym["a"] != sym["b"]]
    agg = sym.groupby(["a", "b"], as_index=False)["flow"].sum()
    neighbors: dict[int, list[int]] = {}
    for zone, sub in agg.groupby("a"):
        top = sub.sort_values("flow", ascending=False).head(k)["b"].tolist()
        neighbors[int(zone)] = [int(z) for z in top]
    return neighbors
