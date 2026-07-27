import pandas as pd
import numpy as np
from typing import Dict, List

from src.utils.logger import get_logger

logger = get_logger("F1-AI.FeatureEngineer")

# Single Source of Truth for Model & Dashboard Input Features
FEATURE_COLUMNS: List[str] = [
    "TyreAge",
    "StintNumber",
    "CompoundHardness",
    "FreshTyre_Flag",
    "FuelWeightProxy",
    "RaceProgressRatio",
    "RollingAvgLapTime_3",
    "RollingStdLapTime_3",
    "PaceDeltaToSessionMedian",
    "PaceDeltaToDriverBest",
    "TrackTempDelta",
    "AirTemp",
    "TrackTemp",
    "Humidity",
    "Compound_SOFT",
    "Compound_MEDIUM",
    "Compound_HARD",
    "Compound_INTERMEDIATE",
    "Compound_WET",
]


class FeatureEngineer:
    """
    Transforms cleaned race data into machine-learning-ready features for
    lap performance prediction, tyre degradation modeling, and strategy recommendations.
    """

    COMPOUND_HARDNESS_MAP: Dict[str, int] = {
        "WET": 1,
        "INTERMEDIATE": 2,
        "SOFT": 3,
        "MEDIUM": 4,
        "HARD": 5,
    }

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculates engineered features on the input DataFrame.

        Args:
            df: Cleaned race DataFrame from DataCleaner.

        Returns:
            DataFrame augmented with machine learning features.
        """
        if df.empty:
            logger.warning("Input DataFrame is empty. Skipping feature engineering.")
            return df

        logger.info("Starting feature engineering pipeline...")
        engineered = df.copy()

        # Sort chronologically by Season, RoundNumber, Driver, LapNumber
        engineered.sort_values(["Season", "RoundNumber", "Driver", "LapNumber"], inplace=True)

        # 1. Tyre & Stint Features
        engineered["TyreAge"] = engineered["TyreLife"].fillna(1).astype(float)
        engineered["StintNumber"] = engineered["Stint"].fillna(1).astype(int)
        engineered["Compound_Clean"] = engineered["Compound"].fillna("MEDIUM").str.upper()
        
        engineered["CompoundHardness"] = engineered["Compound_Clean"].map(
            self.COMPOUND_HARDNESS_MAP
        ).fillna(3).astype(int)
        
        if "FreshTyre" in engineered.columns:
            engineered["FreshTyre_Flag"] = engineered["FreshTyre"].fillna(False).astype(int)
        else:
            engineered["FreshTyre_Flag"] = 0

        # 2. Fuel & Race Progression Proxies
        max_laps = engineered.groupby(["Season", "RoundNumber", "EventName"])["LapNumber"].transform("max")
        engineered["RaceMaxLaps"] = max_laps
        engineered["FuelWeightProxy"] = (1.0 - (engineered["LapNumber"] / max_laps)).clip(0.0, 1.0)
        engineered["RaceProgressRatio"] = (engineered["LapNumber"] / max_laps).clip(0.0, 1.0)

        # 3. Rolling Driver Pace Metrics (3-Lap Window per Stint)
        stint_grouped = engineered.groupby(["Season", "RoundNumber", "Driver", "StintNumber"])
        
        engineered["RollingAvgLapTime_3"] = stint_grouped["LapTimeSeconds"].transform(
            lambda x: x.rolling(window=3, min_periods=1).mean()
        )
        engineered["RollingStdLapTime_3"] = stint_grouped["LapTimeSeconds"].transform(
            lambda x: x.rolling(window=3, min_periods=1).std().fillna(0.0)
        )

        # 4. Pace Deltas & Relative Field Benchmarks
        session_grouped = engineered.groupby(["Season", "RoundNumber", "EventName"])
        session_median_lap = session_grouped["LapTimeSeconds"].transform("median")
        driver_best_lap = engineered.groupby(["Season", "RoundNumber", "Driver"])["LapTimeSeconds"].transform("min")

        engineered["PaceDeltaToSessionMedian"] = engineered["LapTimeSeconds"] - session_median_lap
        engineered["PaceDeltaToDriverBest"] = engineered["LapTimeSeconds"] - driver_best_lap

        # 5. Weather & Track Temperature Deltas
        if "TrackTemp" in engineered.columns and "AirTemp" in engineered.columns:
            engineered["TrackTempDelta"] = engineered["TrackTemp"] - engineered["AirTemp"]
        else:
            engineered["TrackTempDelta"] = 0.0

        # 6. One-Hot Encoding for Tyre Compounds
        compound_dummies = pd.get_dummies(engineered["Compound_Clean"], prefix="Compound", dtype=int)
        for comp in ["Compound_SOFT", "Compound_MEDIUM", "Compound_HARD", "Compound_INTERMEDIATE", "Compound_WET"]:
            if comp not in compound_dummies.columns:
                compound_dummies[comp] = 0
                
        engineered = pd.concat([engineered, compound_dummies], axis=1)

        logger.info(f"Feature engineering complete. Total features generated: {len(engineered.columns)}")
        return engineered
