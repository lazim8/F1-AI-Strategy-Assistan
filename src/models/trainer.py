import os
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split

from src.utils.logger import get_logger
from src.utils.config import get_config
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
    Trains, evaluates, and serializes machine learning models for F1 lap time prediction.
    """

    DEFAULT_FEATURES = [
        "TyreAge",
        "StintNumber",
        "CompoundHardness",
        "FreshTyre_Flag",
        "FuelWeightProxy",
        "RaceProgressRatio",
        "RollingAvgLapTime_3",
        "RollingStdLapTime_3",
        "PaceDeltaToSessionMedian",
        "PaceDeltaToDriverBest",
        "TrackTempDelta",
        "AirTemp",
        "TrackTemp",
        "Humidity",
        "Compound_SOFT",
        "Compound_MEDIUM",
        "Compound_HARD",
        "Compound_INTERMEDIATE",
        "Compound_WET",
    ]

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.feature_columns = self.DEFAULT_FEATURES

    def prepare_data(
        self, df: pd.DataFrame, target_col: str = "LapTimeSeconds", test_size: float = 0.2
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Extracts feature matrix X and target y, performing reproducible train/test split.
        """
        avail_features = [f for f in self.feature_columns if f in df.columns]
        logger.info(f"Using {len(avail_features)} input features for model training.")
        
        X = df[avail_features].copy().fillna(0)
        y = df[target_col].copy()

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state
        )
        logger.info(f"Train set shape: {X_train.shape}, Test set shape: {X_test.shape}")
        return X_train, X_test, y_train, y_test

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

        # Add XGBoost if available, else GradientBoostingRegressor
        if XGBoostRegressor is not None:
            models["XGBoost"] = XGBoostRegressor(
                n_estimators=100, learning_rate=0.05, max_depth=6, random_state=self.random_state, n_jobs=-1
            )
        else:
            models["GradientBoosting"] = GradientBoostingRegressor(
                n_estimators=100, learning_rate=0.05, max_depth=5, random_state=self.random_state
            )

        # Add LightGBM if available, else HistGradientBoostingRegressor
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
            logger.info(f"Training model: {name}...")
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
            metrics = ModelEvaluator.evaluate_predictions(y_test.values, y_pred)
            logger.info(f"{name} Evaluation -> MAE: {metrics['MAE']}s | RMSE: {metrics['RMSE']}s | R2: {metrics['R2']}")
            
            results[name] = metrics
            trained_models[name] = model

            if metrics["MAE"] < best_mae:
                best_mae = metrics["MAE"]
                best_name = name
                best_model_obj = model

        logger.info(f"Best performing model: '{best_name}' with MAE = {best_mae:.4f}s")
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
            raise FileNotFoundError(f"Model file not found at {in_path}")
        model = joblib.load(in_path)
        logger.info(f"Successfully loaded model from {in_path.resolve()}")
        return model
