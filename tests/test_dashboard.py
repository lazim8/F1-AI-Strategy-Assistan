import pytest
import pandas as pd
from pathlib import Path
from app.streamlit_app import load_ml_model, load_processed_data, initialize_session_state, root_dir


def test_dashboard_loaders():
    model = load_ml_model()
    # Model should load if models/best_lap_time_model.joblib exists
    model_path = root_dir / "models" / "best_lap_time_model.joblib"
    if model_path.exists():
        assert model is not None

    df_ml = load_processed_data()
    data_path = root_dir / "data" / "processed" / "f1_ml_dataset.parquet"
    if data_path.exists():
        assert not df_ml.empty
        assert isinstance(df_ml, pd.DataFrame)
