from pathlib import Path
from typing import Optional, Any
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.utils.logger import get_logger

logger = get_logger("F1-AI.SHAPExplainer")


class SHAPExplainer:
    """
    Computes SHAP (Shapley Additive exPlanations) feature importances and exports
    summary visualization plots for tree-based models.
    """

    def __init__(self, model: Any) -> None:
        self.model = model
        try:
            self.explainer = shap.TreeExplainer(model)
        except Exception as e:
            logger.warning(f"TreeExplainer fallback to generic Explainer: {e}")
            self.explainer = shap.Explainer(model)

    def explain(self, X: pd.DataFrame, output_dir: Optional[str] = "reports/figures") -> np.ndarray:
        """
        Computes SHAP values and exports visualization summary plots.

        Args:
            X: Input feature DataFrame.
            output_dir: Directory path to save output figure images.

        Returns:
            Calculated SHAP values array.
        """
        logger.info("Computing SHAP values for tree-based model...")
        shap_values = self.explainer(X)
        
        if output_dir:
            out_path = Path(output_dir)
            out_path.mkdir(parents=True, exist_ok=True)

            # Extract raw values array if SHAP Explanation object is returned
            raw_shap = shap_values.values if hasattr(shap_values, "values") else shap_values

            # 1. SHAP Summary Plot (Beeswarm)
            fig, ax = plt.subplots(figsize=(10, 6))
            shap.summary_plot(raw_shap, X, show=False)
            plt.title("SHAP Feature Importance & Impact (Lap Time Prediction)", fontsize=13, fontweight="bold", pad=12)
            plt.tight_layout()
            summary_path = out_path / "shap_summary_plot.png"
            plt.savefig(summary_path, dpi=300, bbox_inches="tight")
            plt.close()
            logger.info(f"Saved SHAP summary plot to {summary_path.resolve()}")

            # 2. Mean SHAP Feature Importance Bar Plot
            fig, ax = plt.subplots(figsize=(10, 6))
            if isinstance(raw_shap, list):
                vals = np.abs(raw_shap[0]).mean(axis=0)
            else:
                vals = np.abs(raw_shap).mean(axis=0)

            feature_importance = pd.DataFrame(
                list(zip(X.columns, vals)), columns=["Feature", "Importance"]
            ).sort_values("Importance", ascending=False)

            ax.barh(feature_importance["Feature"][:15], feature_importance["Importance"][:15], color="#3399FF")
            ax.invert_yaxis()
            ax.set_title("Top Feature Importances (Mean |SHAP Value|)", fontsize=13, fontweight="bold", pad=12)
            ax.set_xlabel("Mean Absolute SHAP Value (Seconds)", fontsize=11)
            plt.tight_layout()
            bar_path = out_path / "feature_importance.png"
            plt.savefig(bar_path, dpi=300, bbox_inches="tight")
            plt.close()
            logger.info(f"Saved feature importance bar chart to {bar_path.resolve()}")

        return raw_shap
