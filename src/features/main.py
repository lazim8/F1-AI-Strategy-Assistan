import argparse
from pathlib import Path
import pandas as pd

from src.utils.logger import get_logger
from src.utils.config import get_config
from src.features.cleaner import DataCleaner
from src.features.engineer import FeatureEngineer

logger = get_logger("F1-AI.FeaturePipeline")


def run_feature_pipeline(input_path: str, output_path: str) -> pd.DataFrame:
    """
    Loads raw Parquet race data, cleans outliers/invalid laps, calculates
    engineered ML features, and saves the final processed dataset to Parquet.

    Args:
        input_path: Filepath to raw input Parquet.
        output_path: Filepath to target processed Parquet.

    Returns:
        Cleaned and engineered ML DataFrame.
    """
    in_file = Path(input_path)
    if not in_file.exists():
        logger.error(f"Input file not found: {in_file.resolve()}")
        raise FileNotFoundError(f"Input raw dataset missing at {in_file}")

    logger.info(f"Loading raw race data from {in_file.resolve()}...")
    raw_df = pd.read_parquet(in_file)
    logger.info(f"Loaded raw dataset shape: {raw_df.shape}")

    # Step 1: Clean Raw Data
    cleaner = DataCleaner(filter_pit_laps=True, filter_sc_laps=True)
    cleaned_df = cleaner.clean(raw_df)

    # Step 2: Engineer Features
    engineer = FeatureEngineer()
    ml_df = engineer.transform(cleaned_df)

    # Step 3: Save Processed Dataset
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    ml_df.to_parquet(out_file, engine="pyarrow", index=False)
    
    logger.info(f"Machine-learning dataset saved successfully to: {out_file.resolve()}")
    logger.info(f"Processed ML Dataset Shape: {ml_df.shape}")
    logger.info(f"File Size: {out_file.stat().st_size / 1e6:.2f} MB")
    return ml_df


def main():
    config = get_config()
    parser = argparse.ArgumentParser(description="F1-AI Data Cleaning & Feature Engineering Pipeline")
    parser.add_argument(
        "--input",
        type=str,
        default="data/raw/f1_sample_2023_bahrain.parquet",
        help="Path to input raw Parquet dataset",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/processed/f1_ml_dataset.parquet",
        help="Path to output processed ML Parquet dataset",
    )

    args = parser.parse_args()
    run_feature_pipeline(input_path=args.input, output_path=args.output)


if __name__ == "__main__":
    main()
