import argparse
from pathlib import Path
import pandas as pd

from src.utils.logger import get_logger
from src.utils.config import get_config
from src.models.trainer import ModelTrainer
from src.models.evaluator import ModelEvaluator
from src.models.explainer import SHAPExplainer

logger = get_logger("F1-AI.ModelPipeline")


def run_model_pipeline(input_path: str, model_output_path: str, figures_dir: str) -> None:
    """
    Executes full ML model training, benchmark evaluation, SHAP explainability,
    and model serialization.
    """
    in_path = Path(input_path)
    if not in_path.exists():
        logger.error(f"Input processed dataset missing at {in_path.resolve()}")
        raise FileNotFoundError(f"Input dataset not found at {in_path}")

    logger.info(f"Loading ML dataset from {in_path.resolve()}...")
    df = pd.read_parquet(in_path)

    config = get_config()
    trainer = ModelTrainer(random_state=config.random_state)
    X_train, X_test, y_train, y_test = trainer.prepare_data(df)

    # Train Random Forest, XGBoost, and LightGBM models
    trained_models, results, best_name, best_model = trainer.train_models(X_train, X_test, y_train, y_test)

    # Display & Export Performance Summary Table
    benchmark_df = ModelEvaluator.create_benchmark_table(results)
    logger.info("\n=== MODEL BENCHMARK RESULTS ===\n" + str(benchmark_df))

    # Save Best Model Checkpoint
    trainer.save_model(best_model, model_output_path)

    # Generate SHAP Explanations
    try:
        explainer = SHAPExplainer(best_model)
        explainer.explain(X_test, output_dir=figures_dir)
    except Exception as e:
        logger.warning(f"SHAP explanation generation encountered non-fatal error: {e}")

    # Generate Performance Report
    report_path = Path("reports/model_performance_report.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Model Performance Benchmark Report\n\n")
        f.write("## 🏆 Benchmark Summary\n\n")
        f.write(benchmark_df.to_markdown() + "\n\n")
        f.write(f"**Best Performing Model:** `{best_name}` with **MAE = {results[best_name]['MAE']} seconds**.\n\n")
        f.write("## 🔍 SHAP Feature Importance Highlights\n\n")
        f.write("![SHAP Summary Plot](figures/shap_summary_plot.png)\n")
        f.write("![Feature Importance Bar Chart](figures/feature_importance.png)\n")

    logger.info(f"Model performance report generated cleanly at: {report_path.resolve()}")


def main():
    parser = argparse.ArgumentParser(description="F1-AI Machine Learning Model Pipeline")
    parser.add_argument(
        "--input",
        type=str,
        default="data/processed/f1_ml_dataset.parquet",
        help="Path to processed ML Parquet dataset",
    )
    parser.add_argument(
        "--model-out",
        type=str,
        default="models/best_lap_time_model.joblib",
        help="Target path for best model checkpoint",
    )
    parser.add_argument(
        "--figures-dir",
        type=str,
        default="reports/figures",
        help="Directory to save SHAP figures",
    )

    args = parser.parse_args()
    run_model_pipeline(
        input_path=args.input,
        model_output_path=args.model_out,
        figures_dir=args.figures_dir,
    )


if __name__ == "__main__":
    main()
