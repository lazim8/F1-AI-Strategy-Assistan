from typing import Optional, List
import pandas as pd
import numpy as np
import fastf1

from src.utils.logger import get_logger

logger = get_logger("F1-AI.Extractor")


class SessionExtractor:
    """
    Extracts, merges, and transforms structured lap, weather, tyre, and pit stop data
    from FastF1 Session objects into pandas DataFrames.
    """

    @staticmethod
    def extract_session_laps(session: fastf1.core.Session) -> pd.DataFrame:
        """
        Extracts structured lap records and merges nearest weather observations.

        Args:
            session: Loaded fastf1.core.Session object.

        Returns:
            DataFrame containing extracted lap-by-lap telemetry and weather.
        """
        if session is None or session.laps is None or session.laps.empty:
            logger.warning("Session contains no lap data.")
            return pd.DataFrame()

        logger.info(f"Extracting lap data for {session.event['EventName']} ({session.event.year})...")
        
        # 1. Base Laps DataFrame
        laps_df = session.laps.copy()
        
        # Add Session Metadata
        laps_df["Season"] = int(session.event.year)
        laps_df["RoundNumber"] = int(session.event["RoundNumber"])
        laps_df["EventName"] = str(session.event["EventName"])
        laps_df["Country"] = str(session.event.get("Country", ""))
        laps_df["Location"] = str(session.event.get("Location", ""))
        
        # 2. Select & Rename Target Columns
        required_cols = [
            "Season", "RoundNumber", "EventName", "Country", "Location",
            "Driver", "DriverNumber", "Team", "LapNumber", "LapTime",
            "Sector1Time", "Sector2Time", "Sector3Time", "Stint",
            "Compound", "TyreLife", "FreshTyre", "Position",
            "TrackStatus", "IsAccurate", "Time", "LapStartTime",
            "PitOutTime", "PitInTime", "SpeedI1", "SpeedI2", "SpeedFL", "SpeedST"
        ]
        
        existing_cols = [c for c in required_cols if c in laps_df.columns]
        df = laps_df[existing_cols].copy()
        
        # 3. Derive Helper Features
        if "LapTime" in df.columns:
            df["LapTimeSeconds"] = df["LapTime"].dt.total_seconds()
        else:
            df["LapTimeSeconds"] = np.nan
            
        for s in [1, 2, 3]:
            col_name = f"Sector{s}Time"
            sec_col = f"Sector{s}TimeSeconds"
            if col_name in df.columns:
                df[sec_col] = df[col_name].dt.total_seconds()
            else:
                df[sec_col] = np.nan
                
        df["IsPitLap"] = df["PitInTime"].notna() | df["PitOutTime"].notna()
        
        # 4. Merge Nearest Weather Observations
        if hasattr(session, "weather_data") and session.weather_data is not None and not session.weather_data.empty:
            df = SessionExtractor._merge_weather(df, session.weather_data)
        else:
            logger.warning("No weather data available in session. Filling defaults.")
            for col in ["AirTemp", "Humidity", "Pressure", "Rainfall", "TrackTemp", "WindDirection", "WindSpeed"]:
                df[col] = np.nan

        logger.info(f"Extracted {len(df)} laps across {df['Driver'].nunique()} drivers.")
        return df

    @staticmethod
    def _merge_weather(laps_df: pd.DataFrame, weather_df: pd.DataFrame) -> pd.DataFrame:
        """
        Merges closest timestamped weather record to each lap based on Lap completion Time.
        """
        w_df = weather_df.sort_values("Time").copy()
        l_df = laps_df.sort_values("Time").copy()
        
        # Perform asof merge based on Time timestamp
        merged = pd.merge_asof(
            l_df,
            w_df[["Time", "AirTemp", "Humidity", "Pressure", "Rainfall", "TrackTemp", "WindDirection", "WindSpeed"]],
            on="Time",
            direction="nearest"
        )
        return merged
