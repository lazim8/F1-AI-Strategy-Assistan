import pandas as pd
import numpy as np
import pytest
from pathlib import Path

from src.models.evaluator import ModelEvaluator
from src.models.trainer import ModelTrainer
from src.models.explainer import SHAPExplainer
from src.models.main import run_model_pipeline
from src.utils.exceptions import F1ModelError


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


def test_evaluator_metrics_and_saving(tmp_path):
    y_true = np.array([90.0, 95.0, 100.0])
    y_pred = np.array([91.0, 94.0, 100.0])
    
    metrics = ModelEvaluator.evaluate_predictions(y_true, y_pred)
    assert "MAE" in metrics
    assert "RMSE" in metrics
    assert "R2" in metrics
    assert metrics["MAE"] == pytest.approx(0.6667, abs=1e-3)

    bench_df = ModelEvaluator.create_benchmark_table({"TestModel": metrics})
    assert not bench_df.empty

    csv_path = tmp_path / "test_bench.csv"
    report_path = tmp_path / "test_report.md"
    ModelEvaluator.save_evaluation_results(bench_df, str(csv_path), str(report_path), "TestModel")

    assert csv_path.exists()
    assert report_path.exists()


def test_temporal_trainer_pipeline(sample_ml_df, tmp_path):
    trainer = ModelTrainer(random_state=42, db_path=str(tmp_path / "exp.db"))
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


def test_trainer_empty_df_raises():
    trainer = ModelTrainer()
    with pytest.raises(F1ModelError):
        trainer.temporal_train_test_split(pd.DataFrame())

    with pytest.raises(F1ModelError):
        trainer.load_model("non_existent_file.joblib")


def test_shap_explainer_full(sample_ml_df, tmp_path):
    trainer = ModelTrainer(random_state=42, db_path=str(tmp_path / "exp.db"))
    X_train, X_test, y_train, y_test = trainer.temporal_train_test_split(
        sample_ml_df, train_seasons=[2023], test_seasons=[2024]
    )
    
    _, _, _, best_model = trainer.train_models(X_train, X_test, y_train, y_test)
    
    explainer = SHAPExplainer(best_model)
    shap_vals = explainer.explain(X_test, output_dir=str(tmp_path))
    
    assert shap_vals is not None
    assert (tmp_path / "shap_summary_plot.png").exists()
    assert (tmp_path / "feature_importance.png").exists()

    single_diag = explainer.explain_single_prediction(X_test.iloc[[0]])
    assert "base_value" in single_diag
    assert "prediction_value" in single_diag
    assert "contributions" in single_diag


def test_run_model_pipeline(sample_ml_df, tmp_path):
    in_parquet = tmp_path / "input.parquet"
    sample_ml_df.to_parquet(in_parquet)

    model_out = tmp_path / "model.joblib"
    fig_dir = tmp_path / "figures"
    csv_out = tmp_path / "bench.csv"
    report_out = tmp_path / "report.md"

    run_model_pipeline(
        input_path=str(in_parquet),
        model_output_path=str(model_out),
        figures_dir=str(fig_dir),
        csv_out=str(csv_out),
        report_out=str(report_out),
    )

    assert model_out.exists()
    assert csv_out.exists()
    assert report_out.exists()
