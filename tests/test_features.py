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

    # Lap 2 (SC) and Lap 3 (Pit lap) should be removed
    assert len(cleaned) == 2
    assert list(cleaned["LapNumber"].values) == [1, 4]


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
        "TrackStatus": ["1", "1", "1", "1", "1"],
    })

    engineer = FeatureEngineer()
    ml_df = engineer.transform(cleaned_df)

    # Check that all features in FEATURE_COLUMNS are present in output
    for col in FEATURE_COLUMNS:
        assert col in ml_df.columns, f"Missing engineered feature column: {col}"

    # CompoundHardness for SOFT should be 3
    assert (ml_df["CompoundHardness"] == 3).all()

    # RemainingTyreLifeEstimate for SOFT (max optimal 18) at TyreAge 5 should be 13
    assert ml_df.loc[ml_df["LapNumber"] == 5, "RemainingTyreLifeEstimate"].values[0] == 13.0

    # RollingAvgLapTime_5 on lap 5 should be mean of 95,94,93,92,91 -> 93.0
    assert ml_df.loc[ml_df["LapNumber"] == 5, "RollingAvgLapTime_5"].values[0] == pytest.approx(93.0)

    # DriverConsistencyScore should be between 0 and 1
    assert (ml_df["DriverConsistencyScore"] > 0).all()
    assert (ml_df["DriverConsistencyScore"] <= 1.0).all()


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
    assert ml_df["LapTimeSeconds"].isnull().sum() == 0
