from pathlib import Path
from typing import Dict, Any
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.utils.logger import get_logger

logger = get_logger("F1-AI.Evaluator")


class ModelEvaluator:
    """
    Evaluates regression model predictions using MAE, RMSE, and R2 metrics
    and exports formatted comparison tables automatically.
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

    @staticmethod
    def save_evaluation_results(benchmark_df: pd.DataFrame, csv_path: str, report_md_path: str, best_name: str) -> None:
        """
        Automatically exports evaluation benchmark tables to CSV and Markdown.
        """
        # Save CSV
        c_path = Path(csv_path)
        c_path.parent.mkdir(parents=True, exist_ok=True)
        benchmark_df.to_csv(c_path)
        logger.info(f"Saved evaluation benchmark CSV to: {c_path.resolve()}")

        # Save Markdown Report
        m_path = Path(report_md_path)
        m_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(m_path, "w", encoding="utf-8") as f:
            f.write("# Temporal Validation Model Performance Report\n\n")
            f.write("## 📌 Why Temporal Validation is Superior for Formula 1\n\n")
            f.write(
                "In Formula 1 prediction, random train-test splitting causes severe **data leakage** because laps "
                "from the exact same race session appear in both training and test sets, artificially inflating $R^2$ scores. "
                "Temporal validation (training on 2022–2023, testing on 2024 / future chronological rounds) strictly "
                "simulates live race engineering conditions: predicting upcoming races using strictly historical data.\n\n"
            )
            f.write("## 🏆 Benchmark Summary (Temporal Split)\n\n")
            f.write(benchmark_df.to_markdown() + "\n\n")
            f.write(f"**Best Temporal Model:** `{best_name}` with **MAE = {benchmark_df.loc[best_name, 'MAE']} seconds**.\n\n")
            f.write("## 🔍 SHAP Feature Importance Highlights\n\n")
            f.write("![SHAP Summary Plot](figures/shap_summary_plot.png)\n")
            f.write("![Feature Importance Bar Chart](figures/feature_importance.png)\n")

        logger.info(f"Saved Markdown report to: {m_path.resolve()}")
