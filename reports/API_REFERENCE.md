# Python Package API Reference

## Data Package (`src.data`)

### `FastF1Downloader(cache_dir: Optional[str] = None)`
Manages disk caching and session downloading via FastF1 API.
- **`load_session(year: int, gp: Union[int, str], session_type: str = "R") -> Optional[fastf1.core.Session]`**: Downloads and loads specified session object with lap and weather timing.
- **`get_season_schedule(year: int) -> pd.DataFrame`**: Retrieves championship event schedule for specified season.

### `SessionExtractor`
Extracts, aligns, and structures lap telemetry and weather observations.
- **`extract_session_laps(session: fastf1.core.Session) -> pd.DataFrame`**: Converts FastF1 Session object into clean pandas DataFrame with aligned timestamps.

---

## Feature Engineering Package (`src.features`)

### `DataCleaner(filter_pit_laps: bool = True, filter_sc_laps: bool = True)`
Filters corrupted telemetry records, pit traversed laps, and neutralised Safety Car laps.
- **`clean(df: pd.DataFrame) -> pd.DataFrame`**: Filters out invalid lap times, pit in/out laps, track status non-green laps, and extreme pace outliers (>1.4x median).

### `FeatureEngineer`
Derives 37 machine-learning predictors (77 total feature columns).
- **`transform(df: pd.DataFrame) -> pd.DataFrame`**: Derives rolling pace averages, stint degradation rates, competitor track gaps, weather deltas, and one-hot encoded compounds.

---

## Machine Learning & XAI Package (`src.models`)

### `ModelTrainer(random_state: Optional[int] = None, db_path: str = "models/experiments.db")`
Trains tree-based regressors under strict temporal validation.
- **`temporal_train_test_split(df, train_seasons=[2022, 2023], test_seasons=[2024])`**: Performs season-based temporal partitioning.
- **`cross_validate_time_series(X_train, y_train, n_splits=5) -> Dict[str, float]`**: Runs 5-fold TimeSeriesSplit cross-validation.
- **`train_models(X_train, X_test, y_train, y_test) -> Tuple[Dict, Dict, str, Any]`**: Trains Random Forest, Gradient Boosting, and HistGradientBoosting regressors. Automatically logs metrics and execution latencies to SQLite.

### `SHAPExplainer(model: Any)`
Generates publication-quality SHAP explainability plots.
- **`explain(X: pd.DataFrame, output_dir: str) -> np.ndarray`**: Exports 6 SHAP figures (Summary, Feature Importance, Waterfall, Force, Decision, Dependence).
- **`explain_single_prediction(X_single: pd.DataFrame) -> Dict[str, Any]`**: Computes local instance SHAP breakdown for live Streamlit waterfall diagnosis.

### `ExperimentTracker(db_path: str = "models/experiments.db")`
Manages persistent SQLite experiment tracking.
- **`log_experiment(...) -> int`**: Inserts training run metadata, metrics, and latencies into SQLite table.
- **`get_all_experiments() -> pd.DataFrame`**: Returns all logged experiment records.

---

## Strategy Engine Package (`src.strategy`)

### `StrategyEngine(pit_loss_default_seconds: float = 22.0)`
Intelligent multi-factor race strategy decision engine.
- **`evaluate_strategy(predicted_lap_time, tyre_degradation_trend, current_stint, current_tyre, tyre_age, weather, track_status, current_position, gap_to_car_ahead, gap_to_car_behind, current_lap, total_race_laps) -> Dict[str, Any]`**: Computes multi-factor strategy recommendation, confidence score (%), expected time gain (+sec), expected time loss (-sec), explainable reasoning, and alternative strategy contingency.
