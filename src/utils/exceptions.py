class F1AIError(Exception):
    """Base exception class for F1-AI project."""
    pass


class F1DataIngestionError(F1AIError):
    """Raised when FastF1 session downloading or schedule fetching fails."""
    pass


class F1DataCleaningError(F1AIError):
    """Raised during data cleaning or preprocessing pipeline failures."""
    pass


class F1ModelError(F1AIError):
    """Raised during machine learning model training or prediction errors."""
    pass


class F1StrategyError(F1AIError):
    """Raised during strategy recommendation engine calculation failures."""
    pass
