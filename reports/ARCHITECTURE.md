# System Architecture Document

## Executive Summary
This document specifies the software architecture, design patterns, data flows, and module interactions for **F1-AI: Formula 1 Race Strategy Assistant**. The system is built following Clean Architecture principles, ensuring modularity, scalability, strict separation of concerns, and full reproducibility.

---

## High-Level System Architecture

```
                                  +-----------------------+
                                  |     FastF1 API        |
                                  +-----------+-----------+
                                              |
                                              v
                                  +-----------------------+
                                  | FastF1 Data Downloader| (Session Caching)
                                  +-----------+-----------+
                                              |
                                              v
                                  +-----------------------+
                                  |    Data Cleaner &     | (Outlier & Pit Filtering)
                                  |  Feature Engineer     | (77 Features Engine)
                                  +-----------+-----------+
                                              |
                                              v
                                  +-----------------------+
                                  |  Temporal Validation  | (Train: 2022-2023)
                                  |   Model Pipeline      | (Test: 2024)
                                  +-----+-----------+-----+
                                        |           |
               +------------------------+           +------------------------+
               |                                                             |
               v                                                             v
+------------------------------+                            +------------------------------+
|   SQLite Experiment Tracker  |                            | Multi-Factor Strategy Engine |
|    (models/experiments.db)   |                            | (Pit Loss & Time Savings)    |
+------------------------------+                            +--------------+---------------+
                                                                           |
                                                                           v
                                                            +------------------------------+
                                                            |  Streamlit Pit Wall Command  |
                                                            |       Center Dashboard       |
                                                            +------------------------------+
```

---

## Core System Modules

### 1. Data Ingestion & Extraction Layer (`src/data/`)
- **`FastF1Downloader`**: Manages disk caching (`data/raw/fastf1_cache`) and automated session timing, lap telemetry, and weather data extraction.
- **`SessionExtractor`**: Merges timestamped weather data with lap telemetry via `asof` timestamp matching.

### 2. Feature Engineering Layer (`src/features/`)
- **`DataCleaner`**: Removes corrupted lap records, traverses pit in/out laps, and filters Safety Car / Yellow Flag neutralised laps (`TrackStatus != '1'`).
- **`FeatureEngineer`**: Derives 37 machine-learning predictors (77 total feature columns), including short/medium rolling pace windows, stint degradation slopes, competitor track gaps, weather deltas, and one-hot encoded tyre compounds.

### 3. Machine Learning & XAI Engine (`src/models/`)
- **`ModelTrainer`**: Executes strict season-based temporal train/test splitting (Train: 2022–2023, Test: 2024) and 5-fold `TimeSeriesSplit` cross-validation. Trains Random Forest, Gradient Boosting, and HistGradientBoosting regressors.
- **`SHAPExplainer`**: Computes Shapley Additive exPlanations and renders 6 publication-quality global and local explanation plots.
- **`ModelEvaluator`**: Computes MAE, RMSE, and $R^2$ metrics, generating Markdown and CSV performance reports.

### 4. Experiment Tracking Layer (`src/models/tracker.py`)
- **`ExperimentTracker`**: Persists training runs, hyperparameters, dataset versioning, evaluation metrics, and latency timings in an SQLite database (`models/experiments.db`).

### 5. Multi-Factor Strategy Engine (`src/strategy/`)
- **`StrategyEngine`**: Evaluates multi-dimensional race states (predicted pace, degradation trend, tyre age, rainfall, track status, position, competitor gaps). Dynamically adjusts pit lane loss penalty from 22.0s under Green Flag to 10.5s under Safety Car and 13.0s under VSC.

### 6. Command Center User Interface (`app/streamlit_app.py`)
- **Streamlit Pit Wall Dashboard**: Professional F1 dark-themed user interface presenting KPI metric cards, primary strategy callouts, alternative strategy contingency scenarios, interactive telemetry line charts, driver comparison overlays, tyre degradation curves, live SHAP waterfall diagnosis, session query logging, and SQLite experiment comparison.

---

## Design Patterns Implemented

1. **Singleton Pattern**: Config manager (`get_config()`) ensures single source of truth for global parameters across threads.
2. **Strategy Pattern**: `StrategyEngine` encapsulates decision rules and allows dynamic strategy switching based on track status.
3. **Pipeline Pattern**: Modular execution pipelines (`run_pipeline`, `run_feature_pipeline`, `run_model_pipeline`).
4. **Factory Pattern**: Model creation in `ModelTrainer` abstracts regressor instantiation based on library availability.
