from typing import Dict, Any
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.utils.logger import get_logger

logger = get_logger("F1-AI.Evaluator")


class ModelEvaluator:
    """
    Evaluates regression model predictions using MAE, RMSE, and R2 metrics.
    """

    @staticmethod
    def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """
        Calculates MAE, RMSE, and R2 for model predictions.

        Args:
            y_true: Array of ground truth target values.
            y_pred: Array of predicted target values.

        Returns:
            Dictionary containing MAE, RMSE, and R2 scores.
        """
        mae = float(mean_absolute_error(y_true, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        r2 = float(r2_score(y_true, y_pred))

        metrics = {
            "MAE": round(mae, 4),
            "RMSE": round(rmse, 4),
            "R2": round(r2, 4),
        }
        return metrics

    @staticmethod
    def create_benchmark_table(results: Dict[str, Dict[str, float]]) -> pd.DataFrame:
        """
        Converts a dictionary of model metrics into a formatted comparison table.

        Args:
            results: Dictionary mapping model names to their metric dicts.

        Returns:
            DataFrame summary of model performances.
        """
        df_bench = pd.DataFrame.from_dict(results, orient="index")
        df_bench.index.name = "Model"
        return df_bench.sort_values(by="MAE", ascending=True)
