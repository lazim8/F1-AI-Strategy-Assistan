import os
from pathlib import Path
from src.utils.config import get_config
from src.utils.logger import get_logger


def test_directory_structure():
    """Verify all expected project directories exist."""
    base_dir = Path(__file__).resolve().parent.parent
    expected_dirs = [
        "data/raw",
        "data/processed",
        "data/external",
        "notebooks",
        "src/data",
        "src/features",
        "src/models",
        "src/strategy",
        "src/visualization",
        "src/utils",
        "app",
        "models",
        "reports",
        "tests",
        "config"
    ]
    for rel_dir in expected_dirs:
        dir_path = base_dir / rel_dir
        assert dir_path.exists(), f"Directory missing: {rel_dir}"
        assert dir_path.is_dir(), f"Not a directory: {rel_dir}"


def test_logger_initialization():
    """Test logger creation and formatting."""
    logger = get_logger("TestLogger")
    assert logger is not None
    assert logger.name == "TestLogger"


def test_config_loading():
    """Test loading configuration settings."""
    config = get_config()
    assert config.get("project.name") == "F1-AI Race Strategy Assistant"
    assert config.random_state == 42
    assert "fastf1_cache" in config.fastf1_cache_dir
