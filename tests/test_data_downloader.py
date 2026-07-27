import pytest
import pandas as pd
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.data.downloader import FastF1Downloader
from src.data.extractor import SessionExtractor
from src.data.main import run_pipeline, main as data_main
from src.utils.exceptions import F1DataIngestionError


class MockEvent(dict):
    @property
    def year(self):
        return 2023


def test_downloader_init_and_cache(tmp_path):
    cache_dir = tmp_path / "f1_cache"
    downloader = FastF1Downloader(cache_dir=str(cache_dir))
    assert downloader.cache_dir == cache_dir
    assert cache_dir.exists()


@patch("fastf1.get_event_schedule")
def test_downloader_get_season_schedule(mock_schedule):
    mock_schedule.return_value = pd.DataFrame({
        "EventFormat": ["conventional", "testing"],
        "EventName": ["Bahrain GP", "Testing"]
    })
    downloader = FastF1Downloader()
    sched = downloader.get_season_schedule(2023)
    assert len(sched) == 1
    assert sched["EventName"].iloc[0] == "Bahrain GP"


@patch("fastf1.get_session")
def test_downloader_load_session_success(mock_get_session, tmp_path):
    mock_session = MagicMock()
    mock_session.event = MockEvent({"EventName": "Bahrain GP"})
    mock_get_session.return_value = mock_session
    
    downloader = FastF1Downloader(cache_dir=str(tmp_path))
    session = downloader.load_session(2023, 1, "R")
    
    assert session == mock_session
    mock_get_session.assert_called_once_with(2023, 1, "R")
    mock_session.load.assert_called_once()


@patch("fastf1.get_session", side_effect=Exception("API Error"))
def test_downloader_load_session_failure(mock_get_session, tmp_path):
    downloader = FastF1Downloader(cache_dir=str(tmp_path))
    session = downloader.load_session(2023, 1, "R")
    assert session is None


def test_session_extractor():
    mock_session = MagicMock()
    
    # Mock Lap Data
    laps_df = pd.DataFrame({
        "Time": [pd.Timedelta(seconds=100), pd.Timedelta(seconds=200)],
        "LapNumber": [1, 2],
        "LapTime": [pd.Timedelta(seconds=95), pd.Timedelta(seconds=94)],
        "Driver": ["VER", "VER"],
        "Compound": ["SOFT", "SOFT"],
        "TyreLife": [1.0, 2.0],
        "FreshTyre": [True, True],
        "Stint": [1, 1],
        "TrackStatus": ["1", "1"],
        "Position": [1, 1],
        "Sector1Time": [pd.Timedelta(seconds=30), pd.Timedelta(seconds=29)],
        "Sector2Time": [pd.Timedelta(seconds=35), pd.Timedelta(seconds=35)],
        "Sector3Time": [pd.Timedelta(seconds=30), pd.Timedelta(seconds=30)],
        "PitOutTime": [pd.NaT, pd.NaT],
        "PitInTime": [pd.NaT, pd.NaT],
    })
    
    # Mock Event Metadata
    mock_session.event = MockEvent({
        "RoundNumber": 1,
        "EventName": "Bahrain GP",
        "Country": "Bahrain",
        "Location": "Sakhir"
    })

    # Mock Weather Data
    weather_df = pd.DataFrame({
        "Time": [pd.Timedelta(seconds=100), pd.Timedelta(seconds=200)],
        "AirTemp": [25.0, 25.0],
        "TrackTemp": [35.0, 35.0],
        "Humidity": [50.0, 50.0],
        "Pressure": [1013.0, 1013.0],
        "Rainfall": [False, False],
        "WindDirection": [180, 180],
        "WindSpeed": [5.0, 5.0]
    })

    mock_session.laps = laps_df
    mock_session.weather_data = weather_df

    extracted_df = SessionExtractor.extract_session_laps(mock_session)

    assert not extracted_df.empty
    assert len(extracted_df) == 2
    assert "LapTimeSeconds" in extracted_df.columns
    assert extracted_df["Season"].iloc[0] == 2023


def test_session_extractor_empty():
    assert SessionExtractor.extract_session_laps(None).empty


@patch("src.data.main.FastF1Downloader")
@patch("src.data.main.SessionExtractor")
def test_run_data_pipeline(mock_extractor_cls, mock_downloader_cls, tmp_path):
    mock_downloader = MagicMock()
    mock_downloader_cls.return_value = mock_downloader
    
    mock_downloader.get_season_schedule.return_value = pd.DataFrame({
        "EventName": ["Bahrain GP"],
        "RoundNumber": [1],
        "EventFormat": ["conventional"]
    })

    mock_extractor_cls.extract_session_laps.return_value = pd.DataFrame({
        "Season": [2023], "RoundNumber": [1], "EventName": ["Bahrain GP"], "Driver": ["VER"], "LapTimeSeconds": [95.0]
    })

    out_file = tmp_path / "raw_test.parquet"
    res_df = run_pipeline(seasons=[2023], output_path=str(out_file), sample_only=False)

    assert not res_df.empty
    assert out_file.exists()
