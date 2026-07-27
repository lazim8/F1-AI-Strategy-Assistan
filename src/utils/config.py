import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml

from src.utils.logger import get_logger

logger = get_logger("F1-AI.Config")


class Config:
    """
    Configuration loader and manager for F1-AI pipeline.
    Provides strongly-typed accessors for project parameters.
    """

    def __init__(self, config_path: str = "config/config.yaml") -> None:
        self.config_path = Path(config_path)
        self._raw_config: Dict[str, Any] = self._load_config()

    def _load_config(self) -> Dict[str, Any]:
        """Loads and parses YAML configuration file."""
        if not self.config_path.exists():
            logger.warning(f"Config file not found at {self.config_path}. Falling back to default settings.")
            return {}
        
        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                config_data = yaml.safe_load(f) or {}
            logger.info(f"Loaded configuration from {self.config_path}")
            return config_data
        except Exception as e:
            logger.error(f"Failed to parse configuration file {self.config_path}: {e}")
            raise

    def get(self, key_path: str, default: Any = None) -> Any:
        """
        Retrieve configuration setting by dot-separated path (e.g. 'project.random_state').
        """
        keys = key_path.split(".")
        val = self._raw_config
        for key in keys:
            if isinstance(val, dict) and key in val:
                val = val[key]
            else:
                return default
        return val

    @property
    def random_state(self) -> int:
        """Global random seed for reproducibility."""
        return int(self.get("project.random_state", 42))

    @property
    def fastf1_cache_dir(self) -> str:
        """Path to FastF1 disk cache directory."""
        return str(self.get("data.fastf1_cache_dir", "data/raw/fastf1_cache"))

    @property
    def seasons(self) -> List[int]:
        """List of target F1 championship seasons."""
        return list(self.get("fastf1.seasons", [2022, 2023, 2024]))

    @property
    def parquet_output(self) -> str:
        """Target path for raw output Parquet dataset."""
        return str(self.get("data.parquet_output", "data/raw/f1_races_2022_2024.parquet"))

    @property
    def sample_parquet_output(self) -> str:
        """Target path for sample output Parquet dataset."""
        return str(self.get("data.sample_parquet_output", "data/raw/f1_sample_2023_bahrain.parquet"))

    @property
    def target_column(self) -> str:
        """Primary target column name for regression models."""
        return str(self.get("model.target_column", "LapTimeSeconds"))


_default_config: Optional[Config] = None


def get_config(config_path: str = "config/config.yaml") -> Config:
    """Singleton getter for configuration object."""
    global _default_config
    if _default_config is None or str(_default_config.config_path) != config_path:
        _default_config = Config(config_path)
    return _default_config
