import pandas as pd
from src.imbalance.imbalance_index import compute_imbalance, surge_flags


def test_compute_imbalance_basic():
    df = pd.DataFrame(
        {
            "time_bin": pd.to_datetime(["2024-01-01 10:00"] * 3),
            "zone": [1, 2, 3],
            "pred_demand": [100.0, 50.0, 10.0],
            "pred_uncertainty_width": [5.0, 5.0, 50.0],  # zone 3 highly uncertain
            "supply_count": [20.0, 50.0, 10.0],
        }
    )
    out = compute_imbalance(df)
    assert "imbalance_confidence_weighted" in out.columns
    # zone 1: big deficit (demand >> supply), should be flagged deficit
    assert out.loc[out.zone == 1, "imbalance_flag"].iloc[0] == "deficit"
    # zone 3's high uncertainty should discount its confidence-weighted demand
    # below its raw predicted demand
    z3 = out[out.zone == 3].iloc[0]
    assert z3["confidence_weighted_demand"] < z3["pred_demand"]


def test_surge_flags_runs():
    agg = pd.DataFrame(
        {
            "time_bin": pd.date_range("2024-01-01", periods=10, freq="30min").tolist() * 2,
            "zone": [1] * 10 + [2] * 10,
            "demand_count": [1, 1, 1, 1, 1, 1, 1, 1, 1, 50] + [5] * 10,
            "supply_count": [1] * 20,
        }
    )
    out = surge_flags(agg, bin_minutes=30)
    assert "is_surge" in out.columns
    # the big jump to 50 in zone 1's last bin should be flagged as a surge
    assert out[(out.zone == 1)]["is_surge"].any()
