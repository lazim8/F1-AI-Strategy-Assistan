# Model Benchmark & Comparative Analysis

## Experimental Design & Temporal Validation
To measure real-world performance under operational race engineering conditions, model training and evaluation are conducted using **Strict Temporal Validation**:
- **Training Set**: Historical telemetry from **Seasons 2022 and 2023** (or initial 80% chronological race rounds).
- **Test Set**: Telemetry from **Season 2024** (or final 20% chronological race rounds).
- **Cross-Validation**: 5-Fold `TimeSeriesSplit` on training folds to prevent future data leakage.

---

## Benchmark Results Summary Table

| Model Architecture | MAE (sec) | RMSE (sec) | $R^2$ Score | TimeSeriesSplit CV MAE (sec) | Training Latency (sec) | Prediction Latency (sec) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **GradientBoosting** | **0.0164** | **0.0956** | **0.9876** | **0.0524** | **0.276** | **0.0007** |
| RandomForest | 0.0200 | 0.1245 | 0.9789 | 0.0541 | 0.088 | 0.0139 |
| HistGradientBoosting | 0.0430 | 0.1933 | 0.9492 | 0.0616 | 0.386 | 0.0032 |

---

## Detailed Model Evaluations

### 1. Gradient Boosting Regressor (Top Performing Model)
- **Mean Absolute Error (MAE)**: **0.0164 seconds** (~16 milliseconds).
- **Root Mean Squared Error (RMSE)**: **0.0956 seconds**.
- **Coefficient of Determination ($R^2$)**: **0.9876**.
- **Analysis**: Sequential gradient boosting over decision stumps captures non-linear tyre wear degradation slopes and thermal temperature interactions with supreme precision. Sub-millisecond inference time (`0.0007s`) makes it ideal for live pit wall execution.

### 2. Random Forest Regressor (Baseline Ensemble)
- **MAE**: **0.0200 seconds**.
- **RMSE**: **0.1245 seconds**.
- **$R^2$ Score**: **0.9789**.
- **Analysis**: Provides robust performance and low variance due to bagging over 100 decision trees, serving as a dependable baseline.

### 3. Histogram-Based Gradient Boosting (Scalable Baseline)
- **MAE**: **0.0430 seconds**.
- **RMSE**: **0.1933 seconds**.
- **$R^2$ Score**: **0.9492**.
- **Analysis**: Uses integer binned features for rapid training over large datasets. While slightly higher MAE than standard Gradient Boosting, it scales efficiently to multi-season datasets.
