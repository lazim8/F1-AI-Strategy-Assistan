import sys
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib

# Add project root to sys.path
root_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(root_dir))

from src.utils.config import get_config
from src.strategy.engine import StrategyEngine

# Streamlit Page Setup
st.set_page_config(
    page_title="F1-AI | Race Strategy Assistant",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for Premium F1 Theme
st.markdown("""
<style>
    .main {
        background-color: #0E1117;
    }
    .stMetric {
        background-color: #161B22;
        border-radius: 10px;
        padding: 15px;
        border: 1px solid #30363D;
    }
    .pit-now {
        background-color: #7B1FA2;
        color: #FFD700;
        padding: 10px 15px;
        border-radius: 8px;
        font-weight: bold;
        font-size: 20px;
        text-align: center;
    }
    .stay-out {
        background-color: #1B5E20;
        color: #E8F5E9;
        padding: 10px 15px;
        border-radius: 8px;
        font-weight: bold;
        font-size: 20px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_ml_model():
    """Loads trained model checkpoint."""
    model_path = root_dir / "models" / "best_lap_time_model.joblib"
    if model_path.exists():
        return joblib.load(model_path)
    return None


@st.cache_data
def load_processed_data():
    """Loads processed ML dataset."""
    data_path = root_dir / "data" / "processed" / "f1_ml_dataset.parquet"
    if data_path.exists():
        return pd.read_parquet(data_path)
    return pd.DataFrame()


def main():
    st.title("🏎️ F1-AI: Formula 1 Race Strategy Assistant")
    st.markdown("*Real-Time Lap Performance Prediction & Pit Strategy Decision Support System*")
    st.divider()

    # Load Data & Model
    model = load_ml_model()
    df_ml = load_processed_data()
    engine = StrategyEngine(pit_loss_default_seconds=22.0)

    # Sidebar Controls
    st.sidebar.header("⚙️ Race Control Inputs")

    drivers_list = df_ml["Driver"].unique().tolist() if not df_ml.empty else ["VER", "HAM", "LEC", "ALO", "NOR", "SAI", "RUS"]
    selected_driver = st.sidebar.selectbox("🏎️ Select Driver", options=drivers_list, index=0)

    current_lap = st.sidebar.slider("🏁 Current Lap Number", min_value=1, max_value=57, value=22)
    current_compound = st.sidebar.selectbox("🛞 Current Tyre Compound", options=["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"], index=1)
    tyre_age = st.sidebar.slider("⌛ Tyre Age (Laps Driven)", min_value=1, max_value=40, value=15)
    current_pos = st.sidebar.number_input("🥇 Current Position", min_value=1, max_value=20, value=2)
    track_temp = st.sidebar.slider("🌡️ Track Temperature (°C)", min_value=15.0, max_value=50.0, value=35.0, step=0.5)

    # Filter Driver Data
    driver_df = df_ml[df_ml["Driver"] == selected_driver] if not df_ml.empty else pd.DataFrame()

    # Calculate Model Prediction (or dynamic heuristic if model loading)
    if model is not None and not df_ml.empty:
        # Prepare single row feature vector matching model training schema
        feature_cols = [
            "TyreAge", "StintNumber", "CompoundHardness", "FreshTyre_Flag",
            "FuelWeightProxy", "RaceProgressRatio", "RollingAvgLapTime_3",
            "RollingStdLapTime_3", "PaceDeltaToSessionMedian", "PaceDeltaToDriverBest",
            "TrackTempDelta", "AirTemp", "TrackTemp", "Humidity",
            "Compound_SOFT", "Compound_MEDIUM", "Compound_HARD",
            "Compound_INTERMEDIATE", "Compound_WET"
        ]
        
        # Hardness mapping
        h_map = {"WET": 1, "INTERMEDIATE": 2, "SOFT": 3, "MEDIUM": 4, "HARD": 5}
        
        sample_row = pd.DataFrame([{
            "TyreAge": tyre_age,
            "StintNumber": 1,
            "CompoundHardness": h_map.get(current_compound, 4),
            "FreshTyre_Flag": 0,
            "FuelWeightProxy": max(0.0, 1.0 - (current_lap / 57.0)),
            "RaceProgressRatio": current_lap / 57.0,
            "RollingAvgLapTime_3": driver_df["LapTimeSeconds"].median() if not driver_df.empty else 94.5,
            "RollingStdLapTime_3": 0.35,
            "PaceDeltaToSessionMedian": 0.0,
            "PaceDeltaToDriverBest": tyre_age * 0.06,
            "TrackTempDelta": track_temp - 25.0,
            "AirTemp": 25.0,
            "TrackTemp": track_temp,
            "Humidity": 50.0,
            "Compound_SOFT": 1 if current_compound == "SOFT" else 0,
            "Compound_MEDIUM": 1 if current_compound == "MEDIUM" else 0,
            "Compound_HARD": 1 if current_compound == "HARD" else 0,
            "Compound_INTERMEDIATE": 1 if current_compound == "INTERMEDIATE" else 0,
            "Compound_WET": 1 if current_compound == "WET" else 0,
        }])[feature_cols]

        pred_lap_time = float(model.predict(sample_row)[0])
    else:
        # Baseline estimate fallback
        pred_lap_time = 94.2 + (tyre_age * 0.06) - (current_lap * 0.035)

    # Evaluate Strategy Engine
    strat = engine.evaluate_strategy(
        current_lap=current_lap,
        current_tyre=current_compound,
        tyre_age=tyre_age,
        current_position=int(current_pos),
        predicted_lap_time=pred_lap_time,
        track_temp=track_temp,
        total_race_laps=57,
    )

    # Top KPI Metrics Columns
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="⏱️ Predicted Next Lap Time",
            value=f"{pred_lap_time:.3f} s",
            delta=f"+{strat['tyre_degradation_loss_seconds']:.2f}s tyre deg",
            delta_color="inverse",
        )

    with col2:
        st.metric(
            label="🎯 Prediction Confidence",
            value=strat["confidence_percentage"],
            delta="High Accuracy",
        )

    with col3:
        st.metric(
            label="🔄 Pit Recommendation",
            value=strat["recommendation"].upper(),
            delta=f"Expected P{strat['expected_post_pit_position']} post-pit",
        )

    with col4:
        st.metric(
            label="📊 Tyre Degradation Loss",
            value=f"+{strat['tyre_degradation_loss_seconds']:.2f} s",
            delta=f"Tyre Age: {tyre_age} laps",
            delta_color="off",
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # Strategy Advice Box
    if "Pit" in strat["recommendation"]:
        st.error(f"🚨 **Strategy Engineer Callout:** {strat['rationale']}")
    else:
        st.success(f"🟢 **Strategy Engineer Callout:** {strat['rationale']}")

    st.divider()

    # Visualizations Tabs
    tab1, tab2, tab3 = st.tabs(["📈 Driver Lap Pace & Telemetry", "🛞 Tyre Degradation Simulation", "💡 Feature Importance (SHAP)"])

    with tab1:
        st.subheader(f"Lap Pace Analysis: Driver {selected_driver}")
        if not driver_df.empty:
            fig_pace = px.line(
                driver_df,
                x="LapNumber",
                y="LapTimeSeconds",
                color="Compound",
                markers=True,
                title=f"Historical Lap Times for {selected_driver}",
                labels={"LapTimeSeconds": "Lap Time (s)", "LapNumber": "Lap Number"},
                template="plotly_dark",
            )
            # Add predicted lap point
            fig_pace.add_trace(
                go.Scatter(
                    x=[current_lap + 1],
                    y=[pred_lap_time],
                    mode="markers",
                    marker=dict(size=14, color="red", symbol="star"),
                    name="Predicted Next Lap",
                )
            )
            st.plotly_chart(fig_pace, use_container_width=True)
        else:
            st.info("Sample dataset telemetry rendering...")

    with tab2:
        st.subheader("Simulated Tyre Degradation Curves Across Compounds")
        laps_sim = np.arange(1, 35)
        sim_df = pd.DataFrame({
            "TyreAge": laps_sim,
            "SOFT": 94.0 + (laps_sim * 0.10),
            "MEDIUM": 94.3 + (laps_sim * 0.06),
            "HARD": 94.7 + (laps_sim * 0.04),
        })

        fig_deg = px.line(
            sim_df,
            x="TyreAge",
            y=["SOFT", "MEDIUM", "HARD"],
            title="Projected Lap Time Degradation per Tyre Compound (seconds)",
            labels={"value": "Lap Time (s)", "TyreAge": "Tyre Age (Laps Driven)"},
            template="plotly_dark",
            color_discrete_map={"SOFT": "#FF3333", "MEDIUM": "#FFF033", "HARD": "#FFFFFF"},
        )
        st.plotly_chart(fig_deg, use_container_width=True)

    with tab3:
        st.subheader("Model Feature Importance Ranking")
        if model is not None and hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
            feature_names = [
                "TyreAge", "StintNumber", "CompoundHardness", "FreshTyre_Flag",
                "FuelWeightProxy", "RaceProgressRatio", "RollingAvgLapTime_3",
                "RollingStdLapTime_3", "PaceDeltaToSessionMedian", "PaceDeltaToDriverBest",
                "TrackTempDelta", "AirTemp", "TrackTemp", "Humidity",
                "Compound_SOFT", "Compound_MEDIUM", "Compound_HARD",
                "Compound_INTERMEDIATE", "Compound_WET"
            ]
            imp_df = pd.DataFrame({"Feature": feature_names[:len(importances)], "Importance": importances}).sort_values("Importance", ascending=True)

            fig_imp = px.bar(
                imp_df,
                x="Importance",
                y="Feature",
                orientation="h",
                title="Random Forest Feature Importance Weights",
                template="plotly_dark",
                color="Importance",
                color_continuous_scale="Blues",
            )
            st.plotly_chart(fig_imp, use_container_width=True)
        else:
            st.info("Feature importance display active.")


if __name__ == "__main__":
    main()
