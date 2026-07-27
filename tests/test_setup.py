import pytest
import pandas as pd
from pathlib import Path
from unittest.mock import patch

from src.utils.config import get_config, Config
from src.utils.logger import get_logger
from src.utils.exceptions import F1AIError, F1DataIngestionError, F1DataCleaningError, F1ModelError, F1StrategyError
from src.features.main import run_feature_pipeline, main as features_main
from src.visualization.main import generate_all_eda_plots, main as viz_main
from src.models.main import run_model_pipeline, main as models_main


def test_config_singleton():
    cfg1 = get_config()
    cfg2 = get_config()
    assert cfg1 is cfg2
    assert cfg1.random_state == 42
    assert isinstance(cfg1.fastf1_cache_dir, (str, Path))
    assert cfg1.get("project.name") == "F1-AI Race Strategy Assistant"
    assert cfg1.get("non.existent.key", default="fallback") == "fallback"


def test_logger_utility():
    logger = get_logger("F1-AI.TestLogger")
    assert logger is not None
    logger.info("Test logger message")


def test_exceptions_hierarchy():
    with pytest.raises(F1AIError):
        raise F1DataIngestionError("Data ingestion test error")

    with pytest.raises(F1AIError):
        raise F1DataCleaningError("Data cleaning test error")

    with pytest.raises(F1AIError):
        raise F1ModelError("Model test error")

    with pytest.raises(F1AIError):
        raise F1StrategyError("Strategy test error")


@patch("sys.argv", ["main.py", "--input", "data/raw/f1_sample_2023_bahrain.parquet", "--output", "data/processed/f1_ml_dataset.parquet"])
def test_features_main_cli():
    try:
        features_main()
    except Exception as e:
        pytest.fail(f"features_main CLI failed: {e}")


@patch("sys.argv", ["main.py", "--input", "data/processed/f1_ml_dataset.parquet", "--output-dir", "reports/figures"])
def test_viz_main_cli():
    try:
        viz_main()
    except Exception as e:
        pytest.fail(f"viz_main CLI failed: {e}")


@patch("sys.argv", ["main.py", "--input", "data/processed/f1_ml_dataset.parquet"])
def test_models_main_cli():
    try:
        models_main()
    except Exception as e:
        pytest.fail(f"models_main CLI failed: {e}")
