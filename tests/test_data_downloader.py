import os
from pathlib import Path
import pandas as pd
import pytest

from src.data.downloader import FastF1Downloader
from src.data.extractor import SessionExtractor
from src.data.main import run_pipeline


def test_downloader_cache_init(tmp_path):
    """Test FastF1Downloader cache directory creation."""
    cache_dir = tmp_path / "fastf1_cache"
    downloader = FastF1Downloader(cache_dir=str(cache_dir))
    assert cache_dir.exists()
    assert cache_dir.is_dir()


def test_sample_session_extraction():
    """Test downloading and extracting 2023 Bahrain GP session data."""
    downloader = FastF1Downloader()
    session = downloader.load_session(year=2023, gp="Bahrain", session_type="R")
    
    assert session is not None
    assert session.event["EventName"] == "Bahrain Grand Prix"
    
    df = SessionExtractor.extract_session_laps(session)
    assert not df.empty
    assert len(df) > 500  # Full race has over 1000 total driver laps
    
    # Check essential schema columns
    expected_cols = [
        "Season", "RoundNumber", "EventName", "Driver", "DriverNumber",
        "Team", "LapNumber", "LapTimeSeconds", "Sector1TimeSeconds",
        "Compound", "TyreLife", "Position", "TrackStatus",
        "IsPitLap", "AirTemp", "TrackTemp", "Humidity"
    ]
    for col in expected_cols:
        assert col in df.columns, f"Missing expected column: {col}"

    assert (df["Season"] == 2023).all()
    assert df["Driver"].nunique() >= 18


def test_sample_parquet_pipeline(tmp_path):
    """Test full pipeline run saving to Parquet."""
    out_parquet = tmp_path / "test_sample.parquet"
    df = run_pipeline(seasons=[2023], output_path=str(out_parquet), sample_only=True)
    
    assert out_parquet.exists()
    assert not df.empty
    
    # Verify Parquet file can be read back cleanly
    read_df = pd.read_parquet(out_parquet)
    assert len(read_df) == len(df)
    assert "LapTimeSeconds" in read_df.columns
