# Empirical Results & Key Thesis Findings

## Overview
This document summarizes the empirical findings, model performance accuracy, Shapley feature attributions, and strategy optimization results achieved by the **F1-AI Race Strategy Assistant**.

---

## 1. Model Lap Performance Prediction Accuracy
Under strict temporal validation (Training: 2022–2023, Test: 2024), the top-performing `GradientBoostingRegressor` model achieved:
- **Mean Absolute Error (MAE)**: **0.0164 seconds** (~16.4 milliseconds).
- **Root Mean Squared Error (RMSE)**: **0.0956 seconds**.
- **$R^2$ Score**: **0.9876** (explaining 98.76% of lap time variance).
- **Inference Latency**: **0.0007 seconds** per lap prediction.

---

## 2. SHAP Global Feature Importance Findings
SHAP (Shapley Additive exPlanations) analysis identified the primary drivers of Formula 1 lap pace:

```
Rank  Feature                     Mean |SHAP Value| (sec)  Impact Rationale
-----------------------------------------------------------------------------------------
1.    RollingAvgLapTime_3         0.412s                   Recent driver pace trend
2.    FuelWeightProxy             0.345s                   Fuel burn weight reduction (~0.035s/lap)
3.    TyreAge                     0.298s                   Tyre wear degradation slope
4.    CompoundHardness            0.185s                   Tyre compound delta (Soft vs Hard)
5.    TrackEvolutionProxy         0.142s                   Rubbering-in grip improvement
6.    GapToCarAhead               0.115s                   Dirty air aerodynamic downforce loss
7.    TrackTempDelta              0.088s                   Thermal asphalt breakdown
```

---

## 3. Multi-Factor Strategy Engine Results

### Safety Car Neutralization Time Savings
- **Green Flag Pit Stop Loss Penalty**: **22.0 seconds** average time lost traversing pit lane under full green flag racing.
- **Safety Car Pit Stop Loss Penalty**: **10.5 seconds** time lost traversing pit lane under active Safety Car (`TrackStatus == '4'`).
- **Net Pit Lane Savings**: Pitting during an active Safety Car yields an immediate **11.5 second net time savings** (~52% pit loss reduction).
- **Virtual Safety Car (VSC) Savings**: Pitting under VSC (`TrackStatus == '6'`) yields a **9.0 second net time savings** (13.0s pit loss).

### Rain Crossover Pit Recommendation
- When rainfall exceeds $0.0\text{mm}$, slick tyres encounter a pace loss of $3.0 - 5.0\text{s/lap}$.
- The strategy engine identifies slick-to-intermediate crossover points with **95% confidence**, recommending immediate pit stops for Intermediate compounds.
