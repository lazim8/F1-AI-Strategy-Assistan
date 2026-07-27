import pytest
import pandas as pd
from pathlib import Path

from src.features.cleaner import DataCleaner
from src.features.engineer import FeatureEngineer
from src.models.trainer import ModelTrainer
from src.strategy.engine import StrategyEngine
from src.visualization.main import generate_all_eda_plots


def test_end_to_end_prediction_and_strategy_pipeline(tmp_path):
    """End-to-End integration test covering cleaner -> engineer -> trainer -> strategy."""
    raw_df = pd.DataFrame({
        "Season": [2023] * 20,
        "RoundNumber": [1] * 20,
        "EventName": ["Bahrain GP"] * 20,
        "Driver": ["VER"] * 20,
        "LapNumber": list(range(1, 21)),
        "Position": [1] * 20,
        "LapTimeSeconds": [95.0 - i * 0.05 for i in range(20)],
        "Sector1TimeSeconds": [30.0] * 20,
        "Sector2TimeSeconds": [35.0] * 20,
        "Sector3TimeSeconds": [30.0] * 20,
        "Stint": [1] * 20,
        "Compound": ["MEDIUM"] * 20,
        "TyreLife": list(range(1, 21)),
        "FreshTyre": [True] * 20,
        "AirTemp": [25.0] * 20,
        "TrackTemp": [35.0] * 20,
        "Humidity": [50.0] * 20,
        "TrackStatus": ["1"] * 20,
        "IsPitLap": [False] * 20,
    })

    # 1. Clean Data
    cleaner = DataCleaner()
    cleaned_df = cleaner.clean(raw_df)
    assert not cleaned_df.empty

    # 2. Engineer Features
    engineer = FeatureEngineer()
    ml_df = engineer.transform(cleaned_df)
    assert not ml_df.empty
    assert "RollingAvgLapTime_5" in ml_df.columns

    # 3. Train Model
    db_path = tmp_path / "test_pipeline_exp.db"
    trainer = ModelTrainer(random_state=42, db_path=str(db_path))
    X_train, X_test, y_train, y_test = trainer.temporal_train_test_split(
        ml_df, train_seasons=[2023], test_seasons=[2024], test_ratio_fallback=0.2
    )
    
    _, results, best_name, best_model = trainer.train_models(X_train, X_test, y_train, y_test)
    assert best_model is not None

    # 4. Model Prediction
    sample_row = X_test.iloc[[0]]
    pred_pace = float(best_model.predict(sample_row)[0])
    assert pred_pace > 80.0 and pred_pace < 120.0

    # 5. Evaluate Strategy Engine
    strategy_engine = StrategyEngine()
    strat_res = strategy_engine.evaluate_strategy(
        predicted_lap_time=pred_pace,
        tyre_age=15,
        current_lap=20,
    )
    assert "recommendation" in strat_res
    assert "confidence_score" in strat_res

    # 6. Generate EDA Plots Pipeline Test
    in_parquet = tmp_path / "ml_df.parquet"
    ml_df.to_parquet(in_parquet)
    
    eda_dir = tmp_path / "eda"
    generate_all_eda_plots(input_path=str(in_parquet), output_dir=str(eda_dir))
    assert (eda_dir / "tyre_degradation.png").exists()
