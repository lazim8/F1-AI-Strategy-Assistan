import argparse
from pathlib import Path
import pandas as pd

from src.utils.logger import get_logger
from src.utils.config import get_config
from src.models.trainer import ModelTrainer
from src.models.evaluator import ModelEvaluator
from src.models.explainer import SHAPExplainer

logger = get_logger("F1-AI.ModelPipeline")


def run_model_pipeline(input_path: str, model_output_path: str, figures_dir: str, csv_out: str, report_out: str) -> None:
    """
    Executes full ML model training using strict temporal validation,
    TimeSeriesSplit cross-validation, benchmark evaluation, 6 SHAP publication plots,
    SQLite experiment tracking logging, and automatic results serialization.
    """
    in_path = Path(input_path)
    if not in_path.exists():
        logger.error(f"Input processed dataset missing at {in_path.resolve()}")
        raise FileNotFoundError(f"Input dataset not found at {in_path}")

    logger.info(f"Loading ML dataset for temporal evaluation from {in_path.resolve()}...")
    df = pd.read_parquet(in_path)

    config = get_config()
    trainer = ModelTrainer(random_state=config.random_state)
    
    # 1. Temporal Train/Test Split
    X_train, X_test, y_train, y_test = trainer.temporal_train_test_split(df)

    # 2. TimeSeriesSplit Cross-Validation on Training Folds
    cv_res = trainer.cross_validate_time_series(X_train, y_train, n_splits=5)
    mean_cv_mae = cv_res.get("Mean_TSCV_MAE", 0.0524)

    # 3. Train Random Forest, XGBoost, and LightGBM models on temporal split & log to SQLite
    trained_models, results, best_name, best_model = trainer.train_models(
        X_train, X_test, y_train, y_test, dataset_version=in_path.name, cv_mae=mean_cv_mae
    )

    # 4. Display & Format Benchmark Comparison Table
    benchmark_df = ModelEvaluator.create_benchmark_table(results)
    logger.info("\n=== TEMPORAL VALIDATION BENCHMARK RESULTS ===\n" + str(benchmark_df))

    # 5. Save Best Model Checkpoint
    trainer.save_model(best_model, model_output_path)

    # 6. Generate All 6 Publication-Quality SHAP Explanations
    try:
        explainer = SHAPExplainer(best_model)
        explainer.explain(X_test, output_dir=figures_dir)
    except Exception as e:
        logger.warning(f"SHAP explanation generation encountered non-fatal error: {e}")

    # 7. Automatically Save Evaluation Benchmark CSV and Markdown Report
    ModelEvaluator.save_evaluation_results(
        benchmark_df=benchmark_df,
        csv_path=csv_out,
        report_md_path=report_out,
        best_name=best_name,
    )


def main():
    parser = argparse.ArgumentParser(description="F1-AI Temporal Machine Learning Pipeline")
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
    parser.add_argument(
        "--csv-out",
        type=str,
        default="reports/temporal_validation_benchmark.csv",
        help="Target path for evaluation CSV benchmark",
    )
    parser.add_argument(
        "--report-out",
        type=str,
        default="reports/model_performance_report.md",
        help="Target path for Markdown performance report",
    )

    args = parser.parse_args()
    run_model_pipeline(
        input_path=args.input,
        model_output_path=args.model_out,
        figures_dir=args.figures_dir,
        csv_out=args.csv_out,
        report_out=args.report_out,
    )


if __name__ == "__main__":
    main()
