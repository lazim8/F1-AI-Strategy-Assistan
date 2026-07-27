import pandas as pd
import numpy as np
from typing import Optional

from src.utils.logger import get_logger

logger = get_logger("F1-AI.Cleaner")


class DataCleaner:
    """
    Cleans raw FastF1 race data by filtering invalid/outlier laps,
    handling missing values, and validating data integrity.
    """

    def __init__(self, filter_pit_laps: bool = True, filter_sc_laps: bool = True) -> None:
        self.filter_pit_laps = filter_pit_laps
        self.filter_sc_laps = filter_sc_laps

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Applies cleaning pipeline to raw race DataFrame.

        Args:
            df: Raw input DataFrame from SessionExtractor.

        Returns:
            Cleaned pandas DataFrame.
        """
        if df.empty:
            logger.warning("Input DataFrame is empty. Returning empty DataFrame.")
            return df

        initial_count = len(df)
        logger.info(f"Starting data cleaning on {initial_count} raw laps...")
        cleaned_df = df.copy()

        # 1. Filter Missing or Non-Positive Lap Times
        cleaned_df = cleaned_df[cleaned_df["LapTimeSeconds"].notna() & (cleaned_df["LapTimeSeconds"] > 0)].copy()
        logger.info(f"Laps after dropping null/invalid lap times: {len(cleaned_df)}")

        # 2. Filter Pit Laps (In-Laps / Out-Laps) if enabled
        if self.filter_pit_laps and "IsPitLap" in cleaned_df.columns:
            cleaned_df = cleaned_df[~cleaned_df["IsPitLap"]].copy()
            logger.info(f"Laps after filtering pit in/out laps: {len(cleaned_df)}")

        # 3. Filter Safety Car / VSC / Red Flag Laps (TrackStatus != '1')
        if self.filter_sc_laps and "TrackStatus" in cleaned_df.columns:
            # TrackStatus '1' indicates normal green flag racing
            cleaned_df["TrackStatus_Clean"] = cleaned_df["TrackStatus"].astype(str).str.strip()
            cleaned_df = cleaned_df[cleaned_df["TrackStatus_Clean"] == "1"].copy()
            cleaned_df.drop(columns=["TrackStatus_Clean"], inplace=True)
            logger.info(f"Laps after filtering SC/VSC/Yellow flag laps (TrackStatus != '1'): {len(cleaned_df)}")

        # 4. Outlier Lap Filtering (e.g. lap times > 1.4x driver/session median)
        session_medians = cleaned_df.groupby(["Season", "RoundNumber", "EventName"])["LapTimeSeconds"].transform("median")
        cleaned_df = cleaned_df[cleaned_df["LapTimeSeconds"] <= 1.4 * session_medians].copy()
        logger.info(f"Laps after filtering extreme pace outliers (>1.4x session median): {len(cleaned_df)}")

        # 5. Handle Missing Weather / Speed Values via Interpolation & Group Medians
        cleaned_df = self._impute_missing_values(cleaned_df)

        final_count = len(cleaned_df)
        logger.info(f"Cleaning complete. Retained {final_count}/{initial_count} laps ({final_count/initial_count:.1%}).")
        return cleaned_df

    def _impute_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Imputes missing weather and speed features using session medians."""
        impute_cols = ["AirTemp", "TrackTemp", "Humidity", "Pressure", "WindSpeed"]
        for col in impute_cols:
            if col in df.columns and df[col].isnull().any():
                group_median = df.groupby(["Season", "RoundNumber"])[col].transform("median")
                df[col] = df[col].fillna(group_median).fillna(df[col].median())

        speed_cols = ["SpeedI1", "SpeedI2", "SpeedFL", "SpeedST"]
        for col in speed_cols:
            if col in df.columns and df[col].isnull().any():
                driver_median = df.groupby(["Season", "RoundNumber", "Driver"])[col].transform("median")
                df[col] = df[col].fillna(driver_median).fillna(df[col].median())

        return df
