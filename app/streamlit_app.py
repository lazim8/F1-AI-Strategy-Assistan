import sys
from pathlib import Path
from datetime import datetime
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
from src.models.tracker import ExperimentTracker

# Page Configuration
st.set_page_config(
    page_title="F1-AI | Pit Wall Strategy Command Center",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Premium F1 Dark Theme CSS
st.markdown("""
<style>
    /* Dark Theme Core */
    .stApp {
        background-color: #0B0E14;
        color: #F0F6FC;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    /* Header Container */
    .f1-header {
        background: linear-gradient(90deg, #FF1801 0%, #B30000 100%);
        padding: 20px 25px;
        border-radius: 12px;
        margin-bottom: 25px;
        box-shadow: 0 4px 20px rgba(255, 24, 1, 0.25);
    }
    .f1-header h1 {
        color: #FFFFFF !important;
        font-weight: 800;
        letter-spacing: -0.5px;
        margin: 0;
        font-size: 2.2rem;
    }
    .f1-header p {
        color: #FFD1CD !important;
        margin: 5px 0 0 0;
        font-size: 1.05rem;
    }

    /* Metric Cards */
    .stMetric {
        background: #161B22;
        border: 1px solid #30363D;
        border-radius: 10px;
        padding: 16px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.3);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .stMetric:hover {
        border-color: #FF1801;
        transform: translateY(-2px);
    }

    /* Strategy Panels */
    .recommendation-box {
        background: #161B22;
        border-left: 6px solid #FF1801;
        padding: 20px;
        border-radius: 8px;
        margin-top: 15px;
        margin-bottom: 15px;
    }
    .alt-strategy-box {
        background: #1C2128;
        border-left: 6px solid #388BFD;
        padding: 18px;
        border-radius: 8px;
        margin-top: 10px;
        margin-bottom: 20px;
    }

    /* Tab Custom Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 12px;
        border-bottom: 2px solid #21262D;
    }
    .stTabs [data-baseweb="tab"] {
        height: 48px;
        background-color: #161B22;
        border-radius: 8px 8px 0 0;
        border: 1px solid #30363D;
        color: #8B949E;
        font-weight: 600;
        padding: 0 20px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #FF1801 !important;
        color: #FFFFFF !important;
        border-color: #FF1801 !important;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_ml_model():
    """Loads serialized machine learning model checkpoint."""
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


def initialize_session_state():
    """Initializes in-memory prediction history log."""
    if "prediction_history" not in st.session_state:
        st.session_state.prediction_history = []


def main():
    initialize_session_state()

    # Premium F1 Header
    st.markdown("""
    <div class="f1-header">
        <h1>🏎️ F1-AI | Pit Wall Strategy Command Center</h1>
        <p>Real-Time Multi-Factor Telemetry, Lap Performance Prediction & SQLite Experiment Tracking Engine</p>
    </div>
    """, unsafe_allow_html=True)

    # Load Backend Model & Data
    model = load_ml_model()
    df_ml = load_processed_data()
    engine = StrategyEngine(pit_loss_default_seconds=22.0)
    tracker = ExperimentTracker(db_path=str(root_dir / "models" / "experiments.db"))

    # Sidebar Race Control Controls
    st.sidebar.markdown("### ⚙️ Race Control Parameters")

    drivers_list = df_ml["Driver"].unique().tolist() if not df_ml.empty else ["VER", "HAM", "LEC", "ALO", "NOR", "SAI", "RUS"]
    selected_driver = st.sidebar.selectbox("🏎️ Primary Driver", options=drivers_list, index=0)
    driver_b = st.sidebar.selectbox("🏎️ Compare Driver B", options=drivers_list, index=min(1, len(drivers_list)-1))

    current_lap = st.sidebar.slider("🏁 Current Lap", min_value=1, max_value=57, value=22)
    current_compound = st.sidebar.selectbox("🛞 Tyre Compound", options=["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"], index=1)
    tyre_age = st.sidebar.slider("⌛ Tyre Age (Laps)", min_value=1, max_value=40, value=15)
    current_pos = st.sidebar.number_input("🥇 Position", min_value=1, max_value=20, value=2)
    track_temp = st.sidebar.slider("🌡️ Track Temp (°C)", min_value=15.0, max_value=50.0, value=35.0, step=0.5)

    track_status_opt = st.sidebar.selectbox(
        "🚩 Track Status",
        options=["1 (Green Flag)", "4 (Safety Car)", "6 (Virtual Safety Car)", "2 (Yellow Flag)"],
        index=0
    )
    track_status_code = track_status_opt.split()[0]

    gap_ahead = st.sidebar.slider("🏎️ Gap Ahead (sec)", min_value=0.5, max_value=15.0, value=2.5, step=0.5)
    gap_behind = st.sidebar.slider("🚗 Gap Behind (sec)", min_value=0.5, max_value=15.0, value=4.0, step=0.5)

    # Filter Driver Telemetry Data
    driver_df = df_ml[df_ml["Driver"] == selected_driver] if not df_ml.empty else pd.DataFrame()
    driver_b_df = df_ml[df_ml["Driver"] == driver_b] if not df_ml.empty else pd.DataFrame()

    # Prepare Single Feature Vector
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
        "GapToCarAhead": gap_ahead,
        "GapToCarBehind": gap_behind,
        "PositionChangePrevLap": 0.0,
        "SafetyCarIndicator": 1 if track_status_code == "4" else 0,
        "VirtualSafetyCarIndicator": 1 if track_status_code == "6" else 0,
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
        predicted_lap_time=pred_lap_time,
        tyre_degradation_trend=tyre_age * 0.06,
        current_stint=1,
        current_tyre=current_compound,
        tyre_age=tyre_age,
        weather={"TrackTemp": track_temp, "AirTemp": 25.0, "Rainfall": 0.0},
        track_status=track_status_code,
        current_position=int(current_pos),
        gap_to_car_ahead=gap_ahead,
        gap_to_car_behind=gap_behind,
        current_lap=current_lap,
        total_race_laps=57,
    )

    # Append to Session Prediction History Log
    st.session_state.prediction_history.append({
        "Timestamp": datetime.now().strftime("%H:%M:%S"),
        "Driver": selected_driver,
        "Lap": current_lap,
        "Compound": current_compound,
        "Tyre Age": tyre_age,
        "Track Status": track_status_opt,
        "Predicted Pace": f"{pred_lap_time:.3f} s",
        "Confidence": strat["confidence_percentage"],
        "Recommendation": strat["recommendation"],
    })

    # KPI Top Bar Metrics Cards (5 Columns)
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric(
            label="⏱️ Predicted Next Lap",
            value=f"{pred_lap_time:.3f} s",
            delta=f"Lap {current_lap + 1}",
        )

    with col2:
        st.metric(
            label="🎯 Model Confidence",
            value=strat["confidence_percentage"],
            delta="Multi-Factor CV",
        )

    with col3:
        st.metric(
            label="🔄 Strategy Call",
            value=strat["recommendation"].upper(),
            delta=f"P{strat['expected_post_pit_position']} Post-Pit",
        )

    with col4:
        st.metric(
            label="📈 Expected Time Gain",
            value=f"+{strat['expected_time_gain_seconds']:.2f} s",
            delta="Over 5 Laps",
            delta_color="normal",
        )

    with col5:
        st.metric(
            label="⏱️ Pit Time Loss",
            value=f"{strat['expected_time_loss_seconds']:.1f} s",
            delta="SC Discount" if track_status_code in ["4", "6"] else "Green Flag",
            delta_color="inverse",
        )

    # Strategy Recommendation Panel
    st.markdown(f"""
    <div class="recommendation-box">
        <h3 style="margin-top:0; color:#FFFFFF;">💡 Primary Strategy Callout: {strat['recommendation']}</h3>
        <p style="font-size:1.05rem; margin-bottom:0;">{strat['reasoning']}</p>
    </div>
    <div class="alt-strategy-box">
        <h4 style="margin-top:0; color:#388BFD;">🔀 Alternative Strategy Contingency</h4>
        <p style="font-size:1.0rem; margin-bottom:0;">{strat['alternative_strategy']}</p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # 6 Interactive Analytics Tabs
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "🏎️ Lap Time Prediction",
        "⚔️ Driver & Race Comparison",
        "🛞 Tyre Degradation",
        "💡 Explainable AI (SHAP)",
        "📜 Prediction History",
        "🧪 Experiment Tracking"
    ])

    # Tab 1: Lap Time Prediction & Telemetry
    with tab1:
        st.subheader(f"Telemetry & Lap Time Progression for {selected_driver}")
        if not driver_df.empty:
            fig_pace = px.line(
                driver_df,
                x="LapNumber",
                y="LapTimeSeconds",
                color="Compound",
                markers=True,
                title=f"Historical Lap Pace & Predicted Next Lap ({selected_driver})",
                labels={"LapTimeSeconds": "Lap Time (seconds)", "LapNumber": "Lap Number"},
                template="plotly_dark",
                color_discrete_map={"SOFT": "#FF3333", "MEDIUM": "#FFF033", "HARD": "#FFFFFF"},
            )
            fig_pace.add_trace(
                go.Scatter(
                    x=[current_lap + 1],
                    y=[pred_lap_time],
                    mode="markers",
                    marker=dict(size=16, color="#FF1801", symbol="star", line=dict(width=2, color="white")),
                    name=f"Predicted Lap {current_lap+1}",
                )
            )
            st.plotly_chart(fig_pace, use_container_width=True)
        else:
            st.info("Sample telemetry rendering...")

    # Tab 2: Driver & Race Comparison
    with tab2:
        st.subheader(f"Side-by-Side Pace Comparison: {selected_driver} vs. {driver_b}")
        if not driver_df.empty and not driver_b_df.empty:
            comp_df = pd.concat([
                driver_df.assign(Driver_Label=selected_driver),
                driver_b_df.assign(Driver_Label=driver_b)
            ])
            fig_comp = px.line(
                comp_df,
                x="LapNumber",
                y="LapTimeSeconds",
                color="Driver_Label",
                title=f"Comparative Lap Pace Overlay ({selected_driver} vs. {driver_b})",
                labels={"LapTimeSeconds": "Lap Time (s)", "LapNumber": "Lap Number", "Driver_Label": "Driver"},
                template="plotly_dark",
            )
            st.plotly_chart(fig_comp, use_container_width=True)
        else:
            st.info("Driver comparison telemetry overlay...")

    # Tab 3: Tyre Degradation Analysis
    with tab3:
        st.subheader("Simulated & Historical Tyre Degradation Curves")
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
            title="Compound Degradation Rates (Lap Time Loss per Lap)",
            labels={"value": "Lap Time (s)", "TyreAge": "Tyre Age (Laps Driven)"},
            template="plotly_dark",
            color_discrete_map={"SOFT": "#FF3333", "MEDIUM": "#FFF033", "HARD": "#FFFFFF"},
        )
        st.plotly_chart(fig_deg, use_container_width=True)

    # Tab 4: Explainable AI (SHAP) & Feature Importance
    with tab4:
        st.subheader("💡 Explainable AI (SHAP) Diagnosis")
        col_shap1, col_shap2 = st.columns(2)

        with col_shap1:
            st.markdown("#### Single Prediction Local Waterfall Breakdown")
            if model is not None:
                explainer = SHAPExplainer(model)
                shap_diag = explainer.explain_single_prediction(sample_row)
                st.write(f"**Base Pace:** `{shap_diag['base_value']}s` | **Predicted:** `{shap_diag['prediction_value']}s`")
                st.pyplot(shap_diag["waterfall_fig"])
                plt.close()

        with col_shap2:
            st.markdown("#### Global Feature Importance (Mean |SHAP Value|)")
            fig_path = root_dir / "reports" / "figures" / "feature_importance.png"
            if fig_path.exists():
                st.image(str(fig_path), caption="Global Model Feature Importance", use_container_width=True)
            else:
                st.info("Run model pipeline to render feature importance figure.")

    # Tab 5: Session Prediction History Log
    with tab5:
        st.subheader("📜 Real-Time Session Strategy Query Log")
        if st.session_state.prediction_history:
            hist_df = pd.DataFrame(st.session_state.prediction_history).tail(20)
            st.dataframe(hist_df, use_container_width=True)
            
            csv_data = hist_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Export Session Log to CSV",
                data=csv_data,
                file_name="f1_strategy_prediction_history.csv",
                mime="text/csv",
            )
        else:
            st.info("No prediction queries logged yet in this session.")

    # Tab 6: SQLite Experiment Tracking & Model Comparison
    with tab6:
        st.subheader("🧪 SQLite Experiment Tracking & Model Benchmark Comparison")
        exp_df = tracker.get_all_experiments()

        if not exp_df.empty:
            st.markdown(f"**Logged Experiments in Database (`models/experiments.db`):** `{len(exp_df)} runs`")
            st.dataframe(
                exp_df[["experiment_id", "model_name", "mae", "rmse", "r2", "cv_score", "training_time_seconds", "prediction_time_seconds", "training_date", "dataset_version"]],
                use_container_width=True
            )

            st.divider()
            st.subheader("📊 Interactive Model Performance Comparison")

            fig_exp_mae = px.bar(
                exp_df,
                x="model_name",
                y="mae",
                color="model_name",
                hover_data=["rmse", "r2", "training_time_seconds"],
                title="Model Comparison: Mean Absolute Error (MAE in seconds)",
                labels={"mae": "MAE (seconds)", "model_name": "Model Architecture"},
                template="plotly_dark",
            )
            st.plotly_chart(fig_exp_mae, use_container_width=True)

            col_lat1, col_lat2 = st.columns(2)
            with col_lat1:
                fig_train_t = px.bar(
                    exp_df,
                    x="model_name",
                    y="training_time_seconds",
                    color="model_name",
                    title="Training Latency (seconds)",
                    template="plotly_dark",
                )
                st.plotly_chart(fig_train_t, use_container_width=True)

            with col_lat2:
                fig_pred_t = px.bar(
                    exp_df,
                    x="model_name",
                    y="prediction_time_seconds",
                    color="model_name",
                    title="Inference/Prediction Latency (seconds)",
                    template="plotly_dark",
                )
                st.plotly_chart(fig_pred_t, use_container_width=True)
        else:
            st.info("No training experiments recorded yet. Execute `python -m src.models.main` to populate SQLite database.")


if __name__ == "__main__":
    main()
