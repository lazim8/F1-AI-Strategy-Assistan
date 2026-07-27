import logging
import os
import sys
from typing import Optional


def get_logger(name: str = "F1-AI", log_file: Optional[str] = None, level: str = "INFO") -> logging.Logger:
    """
    Configures and returns a structured logger for the F1-AI project.

    Args:
        name: Name of the logger.
        log_file: Optional filepath to persist logs.
        level: Logging level (e.g. DEBUG, INFO, WARNING, ERROR).

    Returns:
        logging.Logger instance.
    """
    logger = logging.getLogger(name)
    log_level = os.getenv("LOG_LEVEL", level).upper()
    logger.setLevel(getattr(logging, log_level, logging.INFO))

    if not logger.handlers:
        # Console Handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        console_handler.setFormatter(console_formatter)
        logger.addHandler(console_handler)

        # File Handler (Optional)
        if log_file:
            os.makedirs(os.path.dirname(log_file), exist_ok=True)
            file_handler = logging.FileHandler(log_file)
            file_handler.setFormatter(console_formatter)
            logger.addHandler(file_handler)

    return logger
