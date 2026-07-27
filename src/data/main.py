import argparse
import sys
from pathlib import Path
from typing import List
import pandas as pd

from src.utils.logger import get_logger
from src.utils.config import get_config
from src.data.downloader import FastF1Downloader
from src.data.extractor import SessionExtractor

logger = get_logger("F1-AI.DataPipeline")


def run_pipeline(seasons: List[int], output_path: str, sample_only: bool = False) -> pd.DataFrame:
    """
    Downloads and extracts Formula 1 race sessions for the specified seasons,
    merges all lap/weather data, and exports to a Parquet file.

    Args:
        seasons: List of years to download (e.g. [2022, 2023, 2024]).
        output_path: Target path for the output Parquet file.
        sample_only: If True, only downloads 1 race (Bahrain GP 2023) for testing.

    Returns:
        DataFrame containing consolidated race dataset.
    """
    downloader = FastF1Downloader()
    all_laps: List[pd.DataFrame] = []

    if sample_only:
        logger.info("Executing sample pipeline run (2023 Bahrain Grand Prix)...")
        session = downloader.load_session(year=2023, gp="Bahrain", session_type="R")
        if session:
            df = SessionExtractor.extract_session_laps(session)
            if not df.empty:
                all_laps.append(df)
    else:
        logger.info(f"Starting full data download pipeline for seasons: {seasons}")
        for year in seasons:
            try:
                schedule = downloader.get_season_schedule(year)
            except Exception as e:
                logger.error(f"Skipping season {year} due to schedule retrieval error: {e}")
                continue

            for _, event in schedule.iterrows():
                gp_name = event["EventName"]
                round_num = event["RoundNumber"]
                logger.info(f"Processing Season {year} - Round {round_num}: {gp_name}")

                session = downloader.load_session(year=year, gp=round_num, session_type="R")
                if session is not None:
                    session_df = SessionExtractor.extract_session_laps(session)
                    if not session_df.empty:
                        all_laps.append(session_df)

    if not all_laps:
        logger.error("No lap data extracted!")
        return pd.DataFrame()

    full_df = pd.concat(all_laps, ignore_index=True)
    logger.info(f"Data pipeline complete. Total Laps Extracted: {len(full_df)}")
    logger.info(f"Unique Seasons: {full_df['Season'].unique()}")
    logger.info(f"Unique Events: {full_df['EventName'].nunique()}")

    # Save to Parquet
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    full_df.to_parquet(out_file, engine="pyarrow", index=False)
    logger.info(f"Saved dataset cleanly to: {out_file.resolve()} ({out_file.stat().st_size / 1e6:.2f} MB)")

    return full_df


def main():
    config = get_config()
    parser = argparse.ArgumentParser(description="FastF1 Data Extraction Pipeline")
    parser.add_argument(
        "--seasons",
        type=int,
        nargs="+",
        default=config.get("fastf1.seasons", [2022, 2023, 2024]),
        help="List of F1 seasons to download (e.g. 2022 2023 2024)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=config.get("data.parquet_output", "data/raw/f1_races_2022_2024.parquet"),
        help="Target Parquet file path",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Run on sample race session (2023 Bahrain GP) for testing",
    )

    args = parser.parse_args()
    target_output = config.get("data.sample_parquet_output") if args.sample else args.output
    run_pipeline(seasons=args.seasons, output_path=target_output, sample_only=args.sample)


if __name__ == "__main__":
    main()
