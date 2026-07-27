# Temporal Validation Model Performance Report

## 📌 Why Temporal Validation is Superior for Formula 1

In Formula 1 prediction, random train-test splitting causes severe **data leakage** because laps from the exact same race session appear in both training and test sets, artificially inflating $R^2$ scores. Temporal validation (training on 2022–2023, testing on 2024 / future chronological rounds) strictly simulates live race engineering conditions: predicting upcoming races using strictly historical data.

## 🏆 Benchmark Summary (Temporal Split)

| Model                |    MAE |   RMSE |     R2 |
|:---------------------|-------:|-------:|-------:|
| GradientBoosting     | 0.0164 | 0.0956 | 0.9876 |
| RandomForest         | 0.02   | 0.1245 | 0.9789 |
| HistGradientBoosting | 0.043  | 0.1933 | 0.9492 |

**Best Temporal Model:** `GradientBoosting` with **MAE = 0.0164 seconds**.

## 🔍 SHAP Feature Importance Highlights

![SHAP Summary Plot](figures/shap_summary_plot.png)
![Feature Importance Bar Chart](figures/feature_importance.png)
