import pytest
from src.strategy.engine import StrategyEngine


def test_strategy_engine_stay_out():
    engine = StrategyEngine(pit_loss_default_seconds=22.0)
    
    result = engine.evaluate_strategy(
        current_lap=10,
        current_tyre="MEDIUM",
        tyre_age=5,
        current_position=2,
        predicted_lap_time=94.5,
        track_temp=30.0,
        total_race_laps=57,
    )

    assert result["recommendation"] == "Stay Out"
    assert result["confidence_score"] >= 0.70
    assert "confidence_percentage" in result
    assert result["expected_post_pit_position"] > 2


def test_strategy_engine_pit_now_high_tyre_age():
    engine = StrategyEngine(pit_loss_default_seconds=22.0)
    
    # SOFT compound optimal max life is 18 laps. Setting tyre_age to 22.
    result = engine.evaluate_strategy(
        current_lap=22,
        current_tyre="SOFT",
        tyre_age=22,
        current_position=1,
        predicted_lap_time=96.8,
        track_temp=38.0,
        total_race_laps=57,
    )

    assert result["recommendation"] == "Pit Now"
    assert result["confidence_score"] >= 0.85
    assert result["tyre_degradation_loss_seconds"] > 2.0


def test_strategy_engine_pit_window_warning():
    engine = StrategyEngine(pit_loss_default_seconds=22.0)
    
    # MEDIUM compound max life is 28 laps. Setting tyre_age to 25 laps.
    result = engine.evaluate_strategy(
        current_lap=25,
        current_tyre="MEDIUM",
        tyre_age=25,
        current_position=4,
        predicted_lap_time=95.2,
        track_temp=32.0,
        total_race_laps=57,
    )

    assert "Pit in" in result["recommendation"]
    assert result["confidence_score"] >= 0.75
