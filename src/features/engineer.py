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
    "RollingAvgLapTime_5",
    "LapTimeDelta",
    "PaceDegradation",
    "StintLength",
    "RemainingTyreLifeEstimate",
    "AveragePacePerStint",
    "GapToCarAhead",
    "GapToCarBehind",
    "PositionChangePrevLap",
    "SafetyCarIndicator",
    "VirtualSafetyCarIndicator",
    "PitWindowIndicator",
    "IsOutLap",
    "IsInLap",
    "TrackEvolutionProxy",
    "RollingAvgS1_3",
    "RollingAvgS2_3",
    "RollingAvgS3_3",
    "DriverConsistencyScore",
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

    COMPOUND_OPTIMAL_LIFE: Dict[str, int] = {
        "SOFT": 18,
        "MEDIUM": 28,
        "HARD": 38,
        "INTERMEDIATE": 25,
        "WET": 25,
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

        logger.info("Starting advanced feature engineering pipeline...")
        engineered = df.copy()

        # Sort chronologically by Season, RoundNumber, Driver, LapNumber
        engineered.sort_values(["Season", "RoundNumber", "Driver", "LapNumber"], inplace=True)

        # Ensure weather features exist
        if "Humidity" not in engineered.columns:
            engineered["Humidity"] = 50.0
        if "AirTemp" not in engineered.columns:
            engineered["AirTemp"] = 25.0
        if "TrackTemp" not in engineered.columns:
            engineered["TrackTemp"] = 35.0

        # 1. Basic Tyre & Stint Features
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

        # 2. In-Lap & Out-Lap Binary Indicators
        if "PitOutTime" in engineered.columns:
            engineered["IsOutLap"] = engineered["PitOutTime"].notna().astype(int)
        else:
            engineered["IsOutLap"] = 0

        if "PitInTime" in engineered.columns:
            engineered["IsInLap"] = engineered["PitInTime"].notna().astype(int)
        else:
            engineered["IsInLap"] = 0

        # 3. Safety Car & Virtual Safety Car Flags (from TrackStatus)
        if "TrackStatus" in engineered.columns:
            ts_str = engineered["TrackStatus"].astype(str)
            engineered["SafetyCarIndicator"] = ts_str.str.contains("4").astype(int)
            engineered["VirtualSafetyCarIndicator"] = ts_str.str.contains("6").astype(int)
        else:
            engineered["SafetyCarIndicator"] = 0
            engineered["VirtualSafetyCarIndicator"] = 0

        # 4. Fuel & Race Progression Proxies
        max_laps = engineered.groupby(["Season", "RoundNumber", "EventName"])["LapNumber"].transform("max")
        engineered["RaceMaxLaps"] = max_laps
        engineered["FuelWeightProxy"] = (1.0 - (engineered["LapNumber"] / max_laps)).clip(0.0, 1.0)
        engineered["RaceProgressRatio"] = (engineered["LapNumber"] / max_laps).clip(0.0, 1.0)
        engineered["TrackEvolutionProxy"] = engineered["RaceProgressRatio"]

        # 5. Stint Metrics: StintLength, AveragePacePerStint, RemainingTyreLifeEstimate
        stint_grouped = engineered.groupby(["Season", "RoundNumber", "Driver", "StintNumber"])
        
        engineered["StintLength"] = stint_grouped["LapNumber"].transform("count").astype(int)
        engineered["AveragePacePerStint"] = stint_grouped["LapTimeSeconds"].transform("mean")
        
        optimal_max = engineered["Compound_Clean"].map(self.COMPOUND_OPTIMAL_LIFE).fillna(25)
        engineered["RemainingTyreLifeEstimate"] = (optimal_max - engineered["TyreAge"]).clip(lower=0)

        # 6. Pit Window Indicator (1 if RemainingTyreLife <= 3 and remaining race laps >= 5)
        laps_remaining = max_laps - engineered["LapNumber"]
        engineered["PitWindowIndicator"] = (
            (engineered["RemainingTyreLifeEstimate"] <= 3) & (laps_remaining >= 5)
        ).astype(int)

        # 7. Driver Pace Windows & Deltas
        driver_grouped = engineered.groupby(["Season", "RoundNumber", "Driver"])
        
        engineered["LapTimeDelta"] = driver_grouped["LapTimeSeconds"].diff().fillna(0.0)
        
        engineered["RollingAvgLapTime_3"] = stint_grouped["LapTimeSeconds"].transform(
            lambda x: x.rolling(window=3, min_periods=1).mean()
        )
        engineered["RollingAvgLapTime_5"] = stint_grouped["LapTimeSeconds"].transform(
            lambda x: x.rolling(window=5, min_periods=1).mean()
        )
        
        rolling_std_5 = stint_grouped["LapTimeSeconds"].transform(
            lambda x: x.rolling(window=5, min_periods=1).std().fillna(0.0)
        )
        engineered["RollingStdLapTime_3"] = stint_grouped["LapTimeSeconds"].transform(
            lambda x: x.rolling(window=3, min_periods=1).std().fillna(0.0)
        )
        
        # Driver Consistency Score (Inverse Rolling Std)
        engineered["DriverConsistencyScore"] = 1.0 / (1.0 + rolling_std_5)

        # Pace Degradation Rate (Difference between current lap and stint average)
        engineered["PaceDegradation"] = (engineered["LapTimeSeconds"] - engineered["AveragePacePerStint"]).clip(lower=0.0)

        # 8. Previous Sector Averages (S1, S2, S3)
        for s in [1, 2, 3]:
            col_sec = f"Sector{s}TimeSeconds"
            out_col = f"RollingAvgS{s}_3"
            if col_sec in engineered.columns:
                engineered[out_col] = stint_grouped[col_sec].transform(
                    lambda x: x.rolling(window=3, min_periods=1).mean()
                ).fillna(df[col_sec].median() if col_sec in df.columns else 30.0)
            else:
                engineered[out_col] = 30.0

        # 9. Position Changes & Competitor Gaps (GapToCarAhead, GapToCarBehind)
        engineered["PositionChangePrevLap"] = (
            driver_grouped["Position"].shift(1) - engineered["Position"]
        ).fillna(0.0)

        engineered["GapToCarAhead"] = self._compute_competitor_gaps(engineered, direction="ahead")
        engineered["GapToCarBehind"] = self._compute_competitor_gaps(engineered, direction="behind")

        # 10. Field Relative Pace & Weather Deltas
        session_grouped = engineered.groupby(["Season", "RoundNumber", "EventName"])
        session_median_lap = session_grouped["LapTimeSeconds"].transform("median")
        driver_best_lap = driver_grouped["LapTimeSeconds"].transform("min")

        engineered["PaceDeltaToSessionMedian"] = engineered["LapTimeSeconds"] - session_median_lap
        engineered["PaceDeltaToDriverBest"] = engineered["LapTimeSeconds"] - driver_best_lap

        engineered["TrackTempDelta"] = engineered["TrackTemp"] - engineered["AirTemp"]

        # 11. One-Hot Encoding for Tyre Compounds
        compound_dummies = pd.get_dummies(engineered["Compound_Clean"], prefix="Compound", dtype=int)
        for comp in ["Compound_SOFT", "Compound_MEDIUM", "Compound_HARD", "Compound_INTERMEDIATE", "Compound_WET"]:
            if comp not in compound_dummies.columns:
                compound_dummies[comp] = 0
                
        engineered = pd.concat([engineered, compound_dummies], axis=1)

        logger.info(f"Advanced feature engineering complete. Generated {len(engineered.columns)} features.")
        return engineered

    def _compute_competitor_gaps(self, df: pd.DataFrame, direction: str = "ahead") -> pd.Series:
        """
        Computes gap in seconds to competitor directly ahead or behind on the same lap.
        """
        gaps = pd.Series(2.5, index=df.index)  # Default fallback gap
        try:
            for (season, rnd, lap), group in df.groupby(["Season", "RoundNumber", "LapNumber"]):
                if len(group) <= 1:
                    continue
                sorted_group = group.sort_values("Position")
                pos_indices = sorted_group.index.tolist()
                
                for i, idx in enumerate(pos_indices):
                    if direction == "ahead" and i > 0:
                        ahead_idx = pos_indices[i - 1]
                        gaps.loc[idx] = abs(df.loc[idx, "LapTimeSeconds"] - df.loc[ahead_idx, "LapTimeSeconds"])
                    elif direction == "behind" and i < len(pos_indices) - 1:
                        behind_idx = pos_indices[i + 1]
                        gaps.loc[idx] = abs(df.loc[idx, "LapTimeSeconds"] - df.loc[behind_idx, "LapTimeSeconds"])
        except Exception as e:
            logger.warning(f"Competitor gap calculation fallback: {e}")

        return gaps.clip(0.0, 30.0)
