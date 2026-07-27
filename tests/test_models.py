import pandas as pd
import numpy as np
import pytest
from pathlib import Path

from src.models.evaluator import ModelEvaluator
from src.models.trainer import ModelTrainer
from src.models.explainer import SHAPExplainer


@pytest.fixture
def sample_ml_df():
    """Returns sample dataset for model testing."""
    np.random.seed(42)
    n = 100
    return pd.DataFrame({
        "Season": [2023] * 50 + [2024] * 50,
        "RoundNumber": [1] * 100,
        "TyreAge": np.random.randint(1, 30, size=n),
        "StintNumber": np.random.randint(1, 4, size=n),
        "CompoundHardness": np.random.randint(1, 6, size=n),
        "FreshTyre_Flag": np.random.randint(0, 2, size=n),
        "FuelWeightProxy": np.random.uniform(0, 1, size=n),
        "RaceProgressRatio": np.random.uniform(0, 1, size=n),
        "RollingAvgLapTime_3": np.random.uniform(90, 100, size=n),
        "RollingAvgLapTime_5": np.random.uniform(90, 100, size=n),
        "RollingStdLapTime_3": np.random.uniform(0, 2, size=n),
        "DriverConsistencyScore": np.random.uniform(0.5, 1, size=n),
        "PaceDeltaToSessionMedian": np.random.uniform(-2, 2, size=n),
        "PaceDeltaToDriverBest": np.random.uniform(0, 3, size=n),
        "TrackTempDelta": np.random.uniform(5, 15, size=n),
        "AirTemp": [25.0] * n,
        "TrackTemp": [35.0] * n,
        "Humidity": [50.0] * n,
        "Compound_SOFT": [1] * n,
        "Compound_MEDIUM": [0] * n,
        "Compound_HARD": [0] * n,
        "Compound_INTERMEDIATE": [0] * n,
        "Compound_WET": [0] * n,
        "LapTimeSeconds": np.random.uniform(90, 100, size=n),
    })


def test_evaluator_metrics():
    y_true = np.array([90.0, 95.0, 100.0])
    y_pred = np.array([91.0, 94.0, 100.0])
    
    metrics = ModelEvaluator.evaluate_predictions(y_true, y_pred)
    assert "MAE" in metrics
    assert "RMSE" in metrics
    assert "R2" in metrics
    assert metrics["MAE"] == pytest.approx(0.6667, abs=1e-3)


def test_temporal_trainer_pipeline(sample_ml_df, tmp_path):
    trainer = ModelTrainer(random_state=42)
    X_train, X_test, y_train, y_test = trainer.temporal_train_test_split(
        sample_ml_df, train_seasons=[2023], test_seasons=[2024]
    )
    
    assert len(X_train) == 50
    assert len(X_test) == 50

    cv_results = trainer.cross_validate_time_series(X_train, y_train, n_splits=3)
    assert "Mean_TSCV_MAE" in cv_results

    trained_models, results, best_name, best_model = trainer.train_models(
        X_train, X_test, y_train, y_test
    )
    
    assert "RandomForest" in results
    assert len(results) >= 2
    assert best_model is not None

    model_path = tmp_path / "test_model.joblib"
    trainer.save_model(best_model, str(model_path))
    assert model_path.exists()
    
    loaded_model = trainer.load_model(str(model_path))
    assert loaded_model is not None


def test_shap_explainer_full(sample_ml_df, tmp_path):
    trainer = ModelTrainer(random_state=42)
    X_train, X_test, y_train, y_test = trainer.temporal_train_test_split(
        sample_ml_df, train_seasons=[2023], test_seasons=[2024]
    )
    
    _, _, _, best_model = trainer.train_models(X_train, X_test, y_train, y_test)
    
    explainer = SHAPExplainer(best_model)
    shap_vals = explainer.explain(X_test, output_dir=str(tmp_path))
    
    assert shap_vals is not None
    assert (tmp_path / "shap_summary_plot.png").exists()
    assert (tmp_path / "feature_importance.png").exists()

    # Single prediction breakdown test
    single_diag = explainer.explain_single_prediction(X_test.iloc[[0]])
    assert "base_value" in single_diag
    assert "prediction_value" in single_diag
    assert "contributions" in single_diag
