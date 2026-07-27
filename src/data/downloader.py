import os
from pathlib import Path
from typing import Optional, Union, List
import pandas as pd
import fastf1

from src.utils.logger import get_logger
from src.utils.config import get_config

logger = get_logger("F1-AI.Downloader")


class FastF1Downloader:
    """
    Downloader for Formula 1 historical race data using FastF1 API.
    Handles caching, session loading, and schedule queries.
    """

    def __init__(self, cache_dir: Optional[str] = None) -> None:
        config = get_config()
        self.cache_dir = Path(cache_dir or config.fastf1_cache_dir)
        self._setup_cache()

    def _setup_cache(self) -> None:
        """Enables FastF1 disk caching."""
        try:
            os.makedirs(self.cache_dir, exist_ok=True)
            fastf1.Cache.enable_cache(str(self.cache_dir))
            logger.info(f"FastF1 cache enabled at: {self.cache_dir.resolve()}")
        except Exception as e:
            logger.error(f"Failed to initialize FastF1 cache at {self.cache_dir}: {e}")
            raise

    def get_season_schedule(self, year: int) -> pd.DataFrame:
        """
        Retrieves the race schedule for a specific F1 season.

        Args:
            year: F1 Season year (e.g., 2023).

        Returns:
            DataFrame containing schedule events.
        """
        logger.info(f"Fetching event schedule for season {year}...")
        try:
            schedule = fastf1.get_event_schedule(year)
            # Filter for official conventional/sprint Grand Prix events
            schedule_filtered = schedule[schedule["EventFormat"] != "testing"].copy()
            logger.info(f"Retrieved {len(schedule_filtered)} events for season {year}.")
            return schedule_filtered
        except Exception as e:
            logger.error(f"Error fetching schedule for season {year}: {e}")
            raise

    def load_session(
        self,
        year: int,
        gp: Union[int, str],
        session_type: str = "R",
        laps: bool = True,
        telemetry: bool = False,
        weather: bool = True,
    ) -> Optional[fastf1.core.Session]:
        """
        Loads a specific F1 session with timing, laps, and weather data.

        Args:
            year: Season year (e.g. 2023).
            gp: Round number (int) or Grand Prix name (str, e.g. 'Bahrain').
            session_type: Session code ('R' for Race, 'Q' for Quali, etc.).
            laps: Whether to load lap timing data.
            telemetry: Whether to load high-frequency telemetry.
            weather: Whether to load weather data.

        Returns:
            Loaded fastf1.core.Session object or None if failed.
        """
        logger.info(f"Loading session: Year {year}, GP '{gp}', Session '{session_type}'...")
        try:
            session = fastf1.get_session(year, gp, session_type)
            session.load(laps=laps, telemetry=telemetry, weather=weather, messages=False)
            logger.info(f"Successfully loaded session '{session.event['EventName']}' ({year}).")
            return session
        except Exception as e:
            logger.error(f"Failed to load session (Year {year}, GP '{gp}'): {e}")
            return None
