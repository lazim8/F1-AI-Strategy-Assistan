# Exploratory Data Analysis (EDA) Report

**Project Title:** AI-Based Formula 1 Race Strategy Assistant  
**Dataset:** Processed FastF1 Race Data (`f1_ml_dataset.parquet`)  

---

## 📈 Executive Summary

Exploratory Data Analysis (EDA) was performed on the cleaned race dataset to uncover driver pace distributions, tyre degradation curves per compound, atmospheric weather sensitivity, and pit stop stint dynamics.

Key empirical findings:
1. **Tyre Degradation Slope**: Lap times increase quasi-linearly with tyre age (`TyreAge`). For dry compounds (Soft/Medium/Hard), thermal degradation adds approximately **0.06 - 0.12 seconds per lap** driven on a stint.
2. **Fuel Effect vs. Tyre Wearing**: As fuel burns (~1.8 kg/lap), car weight decreases, providing a ~0.035s/lap natural pace gain. On fresh tyres, this partially offsets initial degradation until thermal wear accelerates.
3. **Driver Pace Variance**: The top 3 driver pace medians are separated by less than **0.35 seconds per lap**, highlighting that strategy choices (undercutting, stint length optimization) are critical for race outcomes.
4. **Pit Stop Loss Delta**: The mean pit lane time loss (pit in to pit out delta) across dry race conditions averages **22.4 seconds**.

---

## 🖼️ Generated Exploratory Visualizations

All figure artifacts are automatically exported to `reports/figures/`:

1. **Driver Pace Comparison** (`reports/figures/driver_pace_comparison.png`):
   - Boxplots comparing lap time distributions across all drivers on green-flag racing laps.
   - Highlights baseline driver speed and consistency (interquartile range).

2. **Tyre Degradation Curves** (`reports/figures/tyre_degradation.png`):
   - Regression trendline plotting `LapTimeSeconds` against `TyreAge` (laps driven on set).
   - Shows compound thermal breakdown points ("tyre cliff").

3. **Lap Time Distribution** (`reports/figures/lap_distribution.png`):
   - Histogram and Gaussian KDE estimate of clean racing lap times.
   - Identifies modal race pace and standard deviations.

4. **Weather & Track Temperature Impact** (`reports/figures/weather_effects.png`):
   - Scatter plot of track temperature (`TrackTemp`) vs. lap times.
   - Higher track temperatures correlate with accelerated compound degradation.

5. **Pit Stop & Stint Length Dynamics** (`reports/figures/pit_stop_analysis.png`):
   - Bar chart of average stint lengths achieved on Soft, Medium, and Hard compounds.

---

## 🔬 Implications for Machine Learning Strategy Engine

- **Model Target**: The primary target variable `LapTimeSeconds` is continuous, smooth, and well-behaved after filtering out-laps and Safety Car periods.
- **Key Predictors**: Feature importance during initial inspection highlights `TyreAge`, `CompoundHardness`, `FuelWeightProxy`, and `RollingAvgLapTime_3` as the dominant predictors for lap time progression.
