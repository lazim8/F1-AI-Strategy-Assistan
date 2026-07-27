import sqlite3
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger("F1-AI.ExperimentTracker")


class ExperimentTracker:
    """
    Manages persistent logging and retrieval of machine learning model training experiments
    using an SQLite database.
    """

    def __init__(self, db_path: str = "models/experiments.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        """Returns SQLite database connection."""
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        """Initializes SQLite experiments table schema if not present."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS experiments (
                    experiment_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_name TEXT NOT NULL,
                    hyperparameters TEXT NOT NULL,
                    training_date TEXT NOT NULL,
                    dataset_version TEXT NOT NULL,
                    mae REAL NOT NULL,
                    rmse REAL NOT NULL,
                    r2 REAL NOT NULL,
                    cv_score REAL NOT NULL,
                    training_time_seconds REAL NOT NULL,
                    prediction_time_seconds REAL NOT NULL,
                    artifact_path TEXT
                )
            """)
            conn.commit()
        logger.info(f"Initialized SQLite Experiment Tracking database at {self.db_path.resolve()}")

    def log_experiment(
        self,
        model_name: str,
        hyperparameters: Dict[str, Any],
        dataset_version: str,
        mae: float,
        rmse: float,
        r2: float,
        cv_score: float,
        training_time_seconds: float,
        prediction_time_seconds: float,
        artifact_path: Optional[str] = None,
    ) -> int:
        """
        Logs a completed training experiment into the SQLite database.

        Returns:
            Inserted experiment_id primary key.
        """
        training_date = datetime.now().isoformat()
        params_json = json.dumps(hyperparameters)

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO experiments (
                    model_name, hyperparameters, training_date, dataset_version,
                    mae, rmse, r2, cv_score, training_time_seconds,
                    prediction_time_seconds, artifact_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    model_name,
                    params_json,
                    training_date,
                    dataset_version,
                    round(mae, 4),
                    round(rmse, 4),
                    round(r2, 4),
                    round(cv_score, 4),
                    round(training_time_seconds, 4),
                    round(prediction_time_seconds, 4),
                    artifact_path,
                ),
            )
            conn.commit()
            exp_id = cursor.lastrowid

        logger.info(f"Logged experiment #{exp_id} for model '{model_name}' (MAE: {mae:.4f}s) to SQLite.")
        return exp_id

    def get_all_experiments(self) -> pd.DataFrame:
        """
        Retrieves all logged experiments as a pandas DataFrame.
        """
        with self._get_connection() as conn:
            df = pd.read_sql_query("SELECT * FROM experiments ORDER BY experiment_id DESC", conn)
        return df

    def get_best_experiment(self, metric: str = "mae") -> Dict[str, Any]:
        """
        Returns the top performing experiment dictionary based on metric.
        """
        df = self.get_all_experiments()
        if df.empty:
            return {}
        sorted_df = df.sort_values(metric.lower(), ascending=True)
        return sorted_df.iloc[0].to_dict()
