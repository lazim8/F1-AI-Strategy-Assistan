import pandas as pd
import pytest
from pathlib import Path
import matplotlib.pyplot as plt

from src.visualization.plots import (
    plot_driver_pace_comparison,
    plot_tyre_degradation,
    plot_lap_distribution,
    plot_weather_effects,
    plot_pit_stop_analysis,
)
from src.visualization.main import generate_all_eda_plots


@pytest.fixture
def sample_df():
    """Returns sample dataset for visualization tests."""
    return pd.DataFrame({
        "Season": [2023] * 10,
        "RoundNumber": [1] * 10,
        "EventName": ["Bahrain GP"] * 10,
        "Driver": ["VER", "VER", "VER", "HAM", "HAM", "HAM", "LEC", "LEC", "LEC", "LEC"],
        "LapNumber": list(range(1, 11)),
        "LapTimeSeconds": [95.0, 94.5, 94.2, 95.8, 95.2, 94.9, 95.1, 94.8, 94.6, 94.4],
        "TyreAge": [1, 2, 3, 1, 2, 3, 1, 2, 3, 4],
        "Compound": ["SOFT", "SOFT", "SOFT", "MEDIUM", "MEDIUM", "MEDIUM", "HARD", "HARD", "HARD", "HARD"],
        "StintNumber": [1] * 10,
        "TrackTemp": [35.0] * 10,
        "AirTemp": [25.0] * 10,
    })


def test_plot_driver_pace_comparison(sample_df, tmp_path):
    out_img = tmp_path / "pace.png"
    fig = plot_driver_pace_comparison(sample_df, output_path=str(out_img))
    assert isinstance(fig, plt.Figure)
    assert out_img.exists()
    plt.close(fig)


def test_plot_tyre_degradation(sample_df, tmp_path):
    out_img = tmp_path / "tyre.png"
    fig = plot_tyre_degradation(sample_df, output_path=str(out_img))
    assert isinstance(fig, plt.Figure)
    assert out_img.exists()
    plt.close(fig)


def test_plot_lap_distribution(sample_df, tmp_path):
    out_img = tmp_path / "dist.png"
    fig = plot_lap_distribution(sample_df, output_path=str(out_img))
    assert isinstance(fig, plt.Figure)
    assert out_img.exists()
    plt.close(fig)


def test_generate_all_eda_plots_pipeline(sample_df, tmp_path):
    data_path = tmp_path / "sample.parquet"
    sample_df.to_parquet(data_path, index=False)
    
    out_dir = tmp_path / "figures"
    generate_all_eda_plots(input_path=str(data_path), output_dir=str(out_dir))
    
    expected_files = [
        "driver_pace_comparison.png",
        "tyre_degradation.png",
        "lap_distribution.png",
        "weather_effects.png",
        "pit_stop_analysis.png",
    ]
    for filename in expected_files:
        assert (out_dir / filename).exists(), f"Missing figure file: {filename}"
