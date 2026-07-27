import pandas as pd
import numpy as np
import pytest
from pathlib import Path

from src.features.cleaner import DataCleaner
from src.features.engineer import FeatureEngineer, FEATURE_COLUMNS
from src.features.main import run_feature_pipeline


def test_data_cleaner_filtering():
    """Test DataCleaner pit lap and TrackStatus filtering rules."""
    raw_data = pd.DataFrame({
        "Season": [2023, 2023, 2023, 2023],
        "RoundNumber": [1, 1, 1, 1],
        "EventName": ["Bahrain GP"] * 4,
        "Driver": ["VER"] * 4,
        "LapNumber": [1, 2, 3, 4],
        "LapTimeSeconds": [95.0, 94.5, 120.0, 94.2],
        "IsPitLap": [False, False, True, False],
        "TrackStatus": ["1", "4", "1", "1"],  # '4' is SC lap
    })

    cleaner = DataCleaner(filter_pit_laps=True, filter_sc_laps=True)
    cleaned = cleaner.clean(raw_data)

    assert len(cleaned) == 2
    assert list(cleaned["LapNumber"].values) == [1, 4]


def test_data_cleaner_empty_df():
    cleaner = DataCleaner()
    res = cleaner.clean(pd.DataFrame())
    assert res.empty


def test_data_cleaner_outliers():
    raw_data = pd.DataFrame({
        "Season": [2023] * 10,
        "RoundNumber": [1] * 10,
        "EventName": ["Bahrain GP"] * 10,
        "Driver": ["VER"] * 10,
        "LapNumber": list(range(1, 11)),
        "LapTimeSeconds": [95.0, 95.1, 95.2, 95.0, 95.3, 95.1, 95.2, 95.0, 95.1, 200.0],  # 200.0 is outlier
        "IsPitLap": [False] * 10,
        "TrackStatus": ["1"] * 10,
    })
    cleaner = DataCleaner()
    cleaned = cleaner.clean(raw_data)
    assert len(cleaned) == 9
    assert 200.0 not in cleaned["LapTimeSeconds"].values


def test_advanced_feature_engineer_metrics():
    """Test FeatureEngineer mathematical derivations and new features."""
    cleaned_df = pd.DataFrame({
        "Season": [2023] * 5,
        "RoundNumber": [1] * 5,
        "EventName": ["Bahrain GP"] * 5,
        "Driver": ["VER"] * 5,
        "LapNumber": [1, 2, 3, 4, 5],
        "Position": [1, 1, 1, 1, 1],
        "LapTimeSeconds": [95.0, 94.0, 93.0, 92.0, 91.0],
        "Sector1TimeSeconds": [30.0, 29.5, 29.0, 28.5, 28.0],
        "Sector2TimeSeconds": [35.0, 34.5, 34.0, 33.5, 33.0],
        "Sector3TimeSeconds": [30.0, 30.0, 30.0, 30.0, 30.0],
        "Stint": [1] * 5,
        "Compound": ["SOFT"] * 5,
        "TyreLife": [1.0, 2.0, 3.0, 4.0, 5.0],
        "FreshTyre": [True] * 5,
        "AirTemp": [25.0] * 5,
        "TrackTemp": [35.0] * 5,
        "Humidity": [50.0] * 5,
        "TrackStatus": ["1", "1", "1", "1", "1"],
    })

    engineer = FeatureEngineer()
    ml_df = engineer.transform(cleaned_df)

    for col in FEATURE_COLUMNS:
        assert col in ml_df.columns, f"Missing engineered feature column: {col}"

    assert (ml_df["CompoundHardness"] == 3).all()
    assert ml_df.loc[ml_df["LapNumber"] == 5, "RemainingTyreLifeEstimate"].values[0] == 13.0
    assert ml_df.loc[ml_df["LapNumber"] == 5, "RollingAvgLapTime_5"].values[0] == pytest.approx(93.0)
    assert (ml_df["DriverConsistencyScore"] > 0).all()


def test_feature_engineer_empty():
    engineer = FeatureEngineer()
    res = engineer.transform(pd.DataFrame())
    assert res.empty


def test_feature_pipeline_integration(tmp_path):
    """Test end-to-end feature pipeline execution."""
    sample_raw = Path("data/raw/f1_sample_2023_bahrain.parquet")
    if not sample_raw.exists():
        pytest.skip("Sample raw dataset not present. Skipping integration test.")

    out_ml_path = tmp_path / "f1_ml_test.parquet"
    ml_df = run_feature_pipeline(input_path=str(sample_raw), output_path=str(out_ml_path))

    assert out_ml_path.exists()
    assert not ml_df.empty
    assert "LapTimeSeconds" in ml_df.columns
    assert "RollingAvgLapTime_5" in ml_df.columns
    assert "DriverConsistencyScore" in ml_df.columns
