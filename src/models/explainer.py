from pathlib import Path
from typing import Optional, Any, Dict, Tuple
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.utils.logger import get_logger

logger = get_logger("F1-AI.SHAPExplainer")


class SHAPExplainer:
    """
    Computes SHAP (Shapley Additive exPlanations) feature importances and exports
    publication-quality visual plots (Summary, Feature Importance, Waterfall,
    Force, Decision, Dependence) for tree-based models.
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
        Computes SHAP values and exports 6 publication-quality visualization plots.

        Args:
            X: Input feature DataFrame.
            output_dir: Directory path to save output figure images.

        Returns:
            Calculated SHAP values array.
        """
        logger.info("Computing SHAP values for tree-based model...")
        shap_values = self.explainer(X)
        raw_shap = shap_values.values if hasattr(shap_values, "values") else shap_values

        if output_dir:
            out_path = Path(output_dir)
            out_path.mkdir(parents=True, exist_ok=True)

            base_val = self.explainer.expected_value
            if isinstance(base_val, (list, np.ndarray)):
                base_val = base_val[0]

            # 1. SHAP Summary Plot (Beeswarm)
            fig, ax = plt.subplots(figsize=(11, 7))
            shap.summary_plot(raw_shap, X, show=False)
            plt.title("Global SHAP Summary Plot (Feature Impact on Lap Time)", fontsize=13, fontweight="bold", pad=12)
            plt.tight_layout()
            plt.savefig(out_path / "shap_summary_plot.png", dpi=300, bbox_inches="tight")
            plt.close()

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
            ax.set_title("Top 15 Feature Importances (Mean |SHAP Value| in Seconds)", fontsize=13, fontweight="bold", pad=12)
            ax.set_xlabel("Mean Absolute SHAP Value (Seconds)", fontsize=11)
            plt.tight_layout()
            plt.savefig(out_path / "feature_importance.png", dpi=300, bbox_inches="tight")
            plt.close()

            # 3. Waterfall Plot (Single Sample Instance)
            try:
                fig, ax = plt.subplots(figsize=(10, 6))
                exp_single = shap.Explanation(
                    values=raw_shap[0],
                    base_values=base_val,
                    data=X.iloc[0].values,
                    feature_names=X.columns.tolist()
                )
                shap.plots.waterfall(exp_single, show=False)
                plt.title("SHAP Waterfall Plot (Local Sample Prediction)", fontsize=13, fontweight="bold", pad=12)
                plt.tight_layout()
                plt.savefig(out_path / "shap_waterfall.png", dpi=300, bbox_inches="tight")
                plt.close()
            except Exception as e:
                logger.warning(f"Waterfall plot rendering fallback: {e}")

            # 4. Force Plot (Single Sample Instance)
            try:
                shap.force_plot(
                    base_val,
                    raw_shap[0],
                    X.iloc[0],
                    matplotlib=True,
                    show=False
                )
                plt.title("SHAP Force Plot (Sample Instance)", fontsize=12, fontweight="bold", pad=10)
                plt.savefig(out_path / "shap_force_plot.png", dpi=300, bbox_inches="tight")
                plt.close()
            except Exception as e:
                logger.warning(f"Force plot rendering fallback: {e}")

            # 5. Decision Plot
            try:
                fig, ax = plt.subplots(figsize=(10, 6))
                shap.decision_plot(
                    base_val,
                    raw_shap[:20],
                    X.iloc[:20],
                    show=False
                )
                plt.title("SHAP Decision Plot (Model Decision Trajectory)", fontsize=13, fontweight="bold", pad=12)
                plt.tight_layout()
                plt.savefig(out_path / "shap_decision_plot.png", dpi=300, bbox_inches="tight")
                plt.close()
            except Exception as e:
                logger.warning(f"Decision plot rendering fallback: {e}")

            # 6. Dependence Plot for Top Feature (TyreAge)
            try:
                dep_feat = "TyreAge" if "TyreAge" in X.columns else X.columns[0]
                fig, ax = plt.subplots(figsize=(10, 6))
                shap.dependence_plot(dep_feat, raw_shap, X, show=False)
                plt.title(f"SHAP Dependence Plot: {dep_feat} vs. SHAP Value", fontsize=13, fontweight="bold", pad=12)
                plt.tight_layout()
                plt.savefig(out_path / "shap_dependence_plot.png", dpi=300, bbox_inches="tight")
                plt.close()
            except Exception as e:
                logger.warning(f"Dependence plot rendering fallback: {e}")

            logger.info(f"Saved all 6 publication-quality SHAP plots to {out_path.resolve()}")

        return raw_shap

    def explain_single_prediction(self, X_single: pd.DataFrame) -> Dict[str, Any]:
        """
        Computes local SHAP explanation for a single prediction instance.

        Args:
            X_single: Single-row DataFrame containing feature vector.

        Returns:
            Dictionary containing base value, prediction value, feature contribution dataframe,
            and rendered matplotlib figures (Waterfall and Force plots).
        """
        shap_vals = self.explainer(X_single)
        raw_vals = shap_vals.values[0] if hasattr(shap_vals, "values") else shap_vals[0]
        
        base_val = self.explainer.expected_value
        if isinstance(base_val, (list, np.ndarray)):
            base_val = base_val[0]

        pred_val = float(base_val + np.sum(raw_vals))

        # Create contribution table
        df_contrib = pd.DataFrame({
            "Feature": X_single.columns,
            "Feature Value": X_single.values[0],
            "SHAP Contribution (sec)": raw_vals
        }).sort_values("SHAP Contribution (sec)", key=abs, ascending=False)

        # Render Waterfall Figure
        fig_waterfall, ax = plt.subplots(figsize=(10, 5))
        try:
            exp_obj = shap.Explanation(
                values=raw_vals,
                base_values=base_val,
                data=X_single.values[0],
                feature_names=X_single.columns.tolist()
            )
            shap.plots.waterfall(exp_obj, show=False)
            plt.tight_layout()
        except Exception as e:
            logger.warning(f"Single waterfall plot fallback: {e}")

        return {
            "base_value": round(float(base_val), 3),
            "prediction_value": round(pred_val, 3),
            "contributions": df_contrib,
            "waterfall_fig": fig_waterfall
        }
