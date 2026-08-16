import pandas as pd
from src.data.ingest import clean


def test_clean_drops_invalid_rows():
    df = pd.DataFrame(
        {
            "pickup_datetime": pd.to_datetime(["2024-01-01 10:00", "2024-01-01 10:05", None, "2024-01-01 10:10"]),
            "dropoff_datetime": pd.to_datetime(["2024-01-01 10:10", "2024-01-01 10:00", "2024-01-01 10:20", "2024-01-01 10:20"]),
            "PULocationID": [10, 10, 10, 500],  # last one invalid zone
            "DOLocationID": [20, 20, 20, 20],
            "trip_distance": [1.5, 2.0, 1.0, 1.0],
            "fare_amount": [10.0, -5.0, 8.0, 8.0],  # row 2 invalid fare
            "passenger_count": [1, 1, 1, 1],
        }
    )
    out, report = clean(df)
    # row0 valid; row1 negative fare + dropoff before pickup -> invalid; row2 null pickup -> dropped; row3 invalid zone -> dropped
    assert len(out) == 1
    assert report["input_rows"] == 4
    assert report["output_rows"] == 1


def test_clean_empty_input():
    df = pd.DataFrame(columns=["pickup_datetime", "dropoff_datetime", "PULocationID", "DOLocationID", "trip_distance", "fare_amount", "passenger_count"])
    out, report = clean(df)
    assert len(out) == 0
    assert report["input_rows"] == 0
