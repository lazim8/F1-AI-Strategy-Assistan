import os
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit

from src.utils.logger import get_logger
from src.utils.config import get_config
from src.utils.exceptions import F1ModelError
from src.features.engineer import FEATURE_COLUMNS
from src.models.evaluator import ModelEvaluator

logger = get_logger("F1-AI.Trainer")

# Optional imports with fallbacks
XGBoostRegressor = None
try:
    from xgboost import XGBRegressor
    XGBoostRegressor = XGBRegressor
except Exception as e:
    logger.warning(f"XGBoost library import unavailable ({e}). Using GradientBoostingRegressor fallback.")

LightGBMRegressor = None
try:
    from lightgbm import LGBMRegressor
    LightGBMRegressor = LGBMRegressor
except Exception as e:
    logger.warning(f"LightGBM library import unavailable ({e}). Using HistGradientBoostingRegressor fallback.")


class ModelTrainer:
    """
    Trains, evaluates, and serializes machine learning models for F1 lap time prediction
    using strict temporal validation and time-series cross-validation.
    """

    def __init__(self, random_state: Optional[int] = None) -> None:
        config = get_config()
        self.random_state = random_state if random_state is not None else config.random_state
        self.feature_columns: List[str] = FEATURE_COLUMNS

    def temporal_train_test_split(
        self,
        df: pd.DataFrame,
        target_col: str = "LapTimeSeconds",
        train_seasons: List[int] = [2022, 2023],
        test_seasons: List[int] = [2024],
        test_ratio_fallback: float = 0.2,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Performs strict season-based temporal split (Train: 2022-2023, Test: 2024).
        If 2024 data is not present, falls back to strict chronological partitioning.
        """
        if df.empty:
            raise F1ModelError("Input DataFrame for temporal model preparation is empty.")

        avail_features = [f for f in self.feature_columns if f in df.columns]
        logger.info(f"Using {len(avail_features)} input features for temporal model training.")

        # Sort chronologically by available temporal columns
        sort_cols = [c for c in ["Season", "RoundNumber", "LapNumber"] if c in df.columns]
        df_sorted = df.sort_values(sort_cols).copy() if sort_cols else df.copy()

        # Check season availability
        has_train_seasons = "Season" in df_sorted.columns and df_sorted["Season"].isin(train_seasons).any()
        has_test_seasons = "Season" in df_sorted.columns and df_sorted["Season"].isin(test_seasons).any()

        if has_train_seasons and has_test_seasons:
            logger.info(f"Performing season-based temporal split (Train: {train_seasons}, Test: {test_seasons})...")
            train_mask = df_sorted["Season"].isin(train_seasons)
            test_mask = df_sorted["Season"].isin(test_seasons)
            
            train_df = df_sorted[train_mask]
            test_df = df_sorted[test_mask]
        else:
            logger.info("Executing chronological round-based temporal split (First 80% train, Last 20% test)...")
            split_idx = int(len(df_sorted) * (1.0 - test_ratio_fallback))
            train_df = df_sorted.iloc[:split_idx]
            test_df = df_sorted.iloc[split_idx:]

        X_train = train_df[avail_features].fillna(0)
        y_train = train_df[target_col]
        
        X_test = test_df[avail_features].fillna(0)
        y_test = test_df[target_col]

        logger.info(f"Temporal Split Complete -> Train: {X_train.shape[0]} laps | Test: {X_test.shape[0]} laps")
        return X_train, X_test, y_train, y_test

    def cross_validate_time_series(
        self, X_train: pd.DataFrame, y_train: pd.Series, n_splits: int = 5
    ) -> Dict[str, float]:
        """
        Performs TimeSeriesSplit cross-validation on temporal training data folds.
        """
        tscv = TimeSeriesSplit(n_splits=n_splits)
        rf_model = RandomForestRegressor(n_estimators=50, random_state=self.random_state, n_jobs=-1)
        
        maes: List[float] = []
        for fold, (train_idx, val_idx) in enumerate(tscv.split(X_train), start=1):
            X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
            
            rf_model.fit(X_tr, y_tr)
            preds = rf_model.predict(X_val)
            metrics = ModelEvaluator.evaluate_predictions(y_val.values, preds)
            maes.append(metrics["MAE"])
            logger.info(f"TimeSeriesSplit Fold {fold}/{n_splits} Validation MAE: {metrics['MAE']:.4f}s")

        mean_cv_mae = round(float(np.mean(maes)), 4)
        logger.info(f"Mean TimeSeriesSplit CV MAE across {n_splits} folds: {mean_cv_mae:.4f}s")
        return {"Mean_TSCV_MAE": mean_cv_mae}

    def train_models(
        self, X_train: pd.DataFrame, X_test: pd.DataFrame, y_train: pd.Series, y_test: pd.Series
    ) -> Tuple[Dict[str, Any], Dict[str, Dict[str, float]], str, Any]:
        """
        Trains Random Forest Baseline, Gradient Boosting / XGBoost, and HistGradientBoosting / LightGBM models.
        """
        models: Dict[str, Any] = {
            "RandomForest": RandomForestRegressor(
                n_estimators=100, random_state=self.random_state, n_jobs=-1
            ),
        }

        if XGBoostRegressor is not None:
            models["XGBoost"] = XGBoostRegressor(
                n_estimators=100, learning_rate=0.05, max_depth=6, random_state=self.random_state, n_jobs=-1
            )
        else:
            models["GradientBoosting"] = GradientBoostingRegressor(
                n_estimators=100, learning_rate=0.05, max_depth=5, random_state=self.random_state
            )

        if LightGBMRegressor is not None:
            models["LightGBM"] = LightGBMRegressor(
                n_estimators=100, learning_rate=0.05, num_leaves=31, random_state=self.random_state, verbose=-1, n_jobs=-1
            )
        else:
            models["HistGradientBoosting"] = HistGradientBoostingRegressor(
                max_iter=100, learning_rate=0.05, random_state=self.random_state
            )

        results: Dict[str, Dict[str, float]] = {}
        trained_models: Dict[str, Any] = {}

        best_name = ""
        best_mae = float("inf")
        best_model_obj = None

        for name, model in models.items():
            logger.info(f"Training model: {name} on temporal dataset...")
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
            metrics = ModelEvaluator.evaluate_predictions(y_test.values, y_pred)
            logger.info(f"{name} Temporal Evaluation -> MAE: {metrics['MAE']}s | RMSE: {metrics['RMSE']}s | R2: {metrics['R2']}")
            
            results[name] = metrics
            trained_models[name] = model

            if metrics["MAE"] < best_mae:
                best_mae = metrics["MAE"]
                best_name = name
                best_model_obj = model

        logger.info(f"Best temporal performing model: '{best_name}' with MAE = {best_mae:.4f}s")
        return trained_models, results, best_name, best_model_obj

    @staticmethod
    def save_model(model: Any, filepath: str) -> None:
        """Serializes trained model artifact using joblib."""
        out_path = Path(filepath)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, out_path)
        logger.info(f"Saved trained model artifact to {out_path.resolve()}")

    @staticmethod
    def load_model(filepath: str) -> Any:
        """Loads serialized joblib model artifact."""
        in_path = Path(filepath)
        if not in_path.exists():
            raise F1ModelError(f"Model checkpoint file not found at {in_path}")
        model = joblib.load(in_path)
        logger.info(f"Successfully loaded model from {in_path.resolve()}")
        return model
