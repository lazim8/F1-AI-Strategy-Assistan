import argparse
from pathlib import Path
import pandas as pd

from src.utils.logger import get_logger
from src.visualization.plots import (
    plot_driver_pace_comparison,
    plot_tyre_degradation,
    plot_lap_distribution,
    plot_weather_effects,
    plot_pit_stop_analysis,
)

logger = get_logger("F1-AI.VisualizationPipeline")


def generate_all_eda_plots(input_path: str, output_dir: str) -> None:
    """
    Loads processed race data and generates all standard EDA figures.
    """
    in_path = Path(input_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not in_path.exists():
        logger.error(f"Dataset not found at {in_path.resolve()}")
        raise FileNotFoundError(f"Input dataset missing at {in_path}")

    logger.info(f"Loading dataset for EDA plotting: {in_path.resolve()}")
    df = pd.read_parquet(in_path)

    logger.info("Generating EDA figures...")
    plot_driver_pace_comparison(df, output_path=str(out_dir / "driver_pace_comparison.png"))
    plot_tyre_degradation(df, output_path=str(out_dir / "tyre_degradation.png"))
    plot_lap_distribution(df, output_path=str(out_dir / "lap_distribution.png"))
    plot_weather_effects(df, output_path=str(out_dir / "weather_effects.png"))
    plot_pit_stop_analysis(df, output_path=str(out_dir / "pit_stop_analysis.png"))

    logger.info(f"All 5 EDA figures saved successfully to: {out_dir.resolve()}")


def main():
    parser = argparse.ArgumentParser(description="F1-AI EDA Visualization Pipeline")
    parser.add_argument(
        "--input",
        type=str,
        default="data/processed/f1_ml_dataset.parquet",
        help="Input processed Parquet dataset",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="reports/figures",
        help="Target output directory for PNG figures",
    )

    args = parser.parse_args()
    generate_all_eda_plots(input_path=args.input, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
