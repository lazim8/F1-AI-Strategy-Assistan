import pytest
from src.strategy.engine import StrategyEngine


def test_strategy_engine_stay_out():
    engine = StrategyEngine(pit_loss_default_seconds=22.0)
    
    result = engine.evaluate_strategy(
        predicted_lap_time=94.5,
        tyre_degradation_trend=0.06,
        current_stint=1,
        current_tyre="MEDIUM",
        tyre_age=5,
        weather={"TrackTemp": 30.0, "AirTemp": 25.0, "Rainfall": 0.0},
        track_status="1",
        current_position=2,
        gap_to_car_ahead=2.5,
        gap_to_car_behind=4.0,
        current_lap=10,
        total_race_laps=57,
    )

    assert result["recommendation"] == "Stay Out"
    assert result["confidence_score"] >= 0.70
    assert "confidence_percentage" in result
    assert "reasoning" in result
    assert "alternative_strategy" in result
    assert result["expected_time_loss_seconds"] == 22.0
    assert result["expected_post_pit_position"] > 2


def test_strategy_engine_safety_car_opportunity():
    engine = StrategyEngine(pit_loss_default_seconds=22.0)
    
    # TrackStatus '4' indicates Safety Car
    result = engine.evaluate_strategy(
        predicted_lap_time=96.0,
        tyre_degradation_trend=0.08,
        current_stint=1,
        current_tyre="MEDIUM",
        tyre_age=16,
        weather={"TrackTemp": 35.0, "AirTemp": 25.0, "Rainfall": 0.0},
        track_status="4",
        current_position=2,
        gap_to_car_ahead=1.5,
        gap_to_car_behind=5.0,
        current_lap=22,
        total_race_laps=57,
    )

    assert "Pit Now under Safety Car" in result["recommendation"]
    assert result["expected_time_loss_seconds"] == 10.5  # SC time savings
    assert result["confidence_score"] >= 0.90
    assert "Safety Car" in result["reasoning"]
    assert "alternative_strategy" in result


def test_strategy_engine_rain_crossover():
    engine = StrategyEngine(pit_loss_default_seconds=22.0)
    
    # Rainfall = 2.5mm on slick tyres
    result = engine.evaluate_strategy(
        predicted_lap_time=102.0,
        tyre_degradation_trend=0.15,
        current_stint=1,
        current_tyre="MEDIUM",
        tyre_age=10,
        weather={"TrackTemp": 24.0, "AirTemp": 20.0, "Rainfall": 2.5},
        track_status="1",
        current_position=3,
        gap_to_car_ahead=2.0,
        gap_to_car_behind=6.0,
        current_lap=18,
        total_race_laps=57,
    )

    assert "Pit Now for Intermediates" in result["recommendation"]
    assert result["confidence_score"] >= 0.90
    assert "Rainfall" in result["reasoning"]
