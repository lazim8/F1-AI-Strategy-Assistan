import pytest
import pandas as pd
from pathlib import Path
from src.models.tracker import ExperimentTracker


def test_experiment_tracker_crud(tmp_path):
    db_file = tmp_path / "test_experiments.db"
    tracker = ExperimentTracker(db_path=str(db_file))

    assert db_file.exists()

    exp_id = tracker.log_experiment(
        model_name="TestRandomForest",
        hyperparameters={"n_estimators": 100, "max_depth": 5},
        dataset_version="v1_test",
        mae=0.0150,
        rmse=0.0250,
        r2=0.9850,
        cv_score=0.0500,
        training_time_seconds=1.23,
        prediction_time_seconds=0.04,
        artifact_path="models/test.joblib",
    )

    assert exp_id == 1

    df_all = tracker.get_all_experiments()
    assert not df_all.empty
    assert len(df_all) == 1
    assert df_all.iloc[0]["model_name"] == "TestRandomForest"
    assert df_all.iloc[0]["mae"] == 0.0150

    best = tracker.get_best_experiment(metric="mae")
    assert best["model_name"] == "TestRandomForest"
