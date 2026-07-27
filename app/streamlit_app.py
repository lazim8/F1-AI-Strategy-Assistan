import sys
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import joblib

# Add project root to sys.path
root_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(root_dir))

from src.utils.config import get_config
from src.features.engineer import FEATURE_COLUMNS
from src.strategy.engine import StrategyEngine
from src.models.explainer import SHAPExplainer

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

    # Prepare single row feature vector matching model training schema
    h_map = {"WET": 1, "INTERMEDIATE": 2, "SOFT": 3, "MEDIUM": 4, "HARD": 5}
    laps_rem = max(0, 57 - current_lap)
    
    sample_row = pd.DataFrame([{
        "TyreAge": tyre_age,
        "StintNumber": 1,
        "CompoundHardness": h_map.get(current_compound, 4),
        "FreshTyre_Flag": 0,
        "FuelWeightProxy": max(0.0, 1.0 - (current_lap / 57.0)),
        "RaceProgressRatio": current_lap / 57.0,
        "RollingAvgLapTime_3": driver_df["LapTimeSeconds"].median() if not driver_df.empty else 94.5,
        "RollingAvgLapTime_5": driver_df["LapTimeSeconds"].median() if not driver_df.empty else 94.5,
        "LapTimeDelta": 0.05,
        "PaceDegradation": tyre_age * 0.06,
        "StintLength": tyre_age,
        "RemainingTyreLifeEstimate": max(0, 28 - tyre_age),
        "AveragePacePerStint": 94.5,
        "GapToCarAhead": 2.5,
        "GapToCarBehind": 4.0,
        "PositionChangePrevLap": 0.0,
        "SafetyCarIndicator": 0,
        "VirtualSafetyCarIndicator": 0,
        "PitWindowIndicator": 1 if (28 - tyre_age) <= 3 and laps_rem >= 5 else 0,
        "IsOutLap": 0,
        "IsInLap": 0,
        "TrackEvolutionProxy": current_lap / 57.0,
        "RollingAvgS1_3": 29.5,
        "RollingAvgS2_3": 34.5,
        "RollingAvgS3_3": 30.0,
        "DriverConsistencyScore": 0.85,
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
    }])[FEATURE_COLUMNS]

    # Calculate Model Prediction
    if model is not None:
        pred_lap_time = float(model.predict(sample_row)[0])
    else:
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
    tab1, tab2, tab3 = st.tabs(["📈 Driver Lap Pace & Telemetry", "🛞 Tyre Degradation Simulation", "💡 Explainable AI (SHAP)"])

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
        st.subheader("💡 Explainable AI (SHAP): Single Prediction Local Diagnosis")
        st.markdown(
            "Understand exactly **why** the AI model made this lap time prediction. "
            "SHAP values measure the positive (+sec) or negative (-sec) impact of each feature on the baseline pace."
        )

        if model is not None:
            explainer = SHAPExplainer(model)
            shap_diag = explainer.explain_single_prediction(sample_row)

            st.write(f"**Baseline Mean Lap Pace:** `{shap_diag['base_value']} seconds`")
            st.write(f"**Predicted Next Lap Time:** `{shap_diag['prediction_value']} seconds`")

            # Local Waterfall Plot
            st.pyplot(shap_diag["waterfall_fig"])
            plt.close()

            st.subheader("📋 Top Feature Contributions Table")
            st.dataframe(
                shap_diag["contributions"].head(10).style.format({
                    "Feature Value": "{:.2f}",
                    "SHAP Contribution (sec)": "{:+.3f} s"
                }),
                use_container_width=True
            )
        else:
            st.info("Train model to inspect live SHAP diagnostic figures.")


if __name__ == "__main__":
    main()
