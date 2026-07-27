# F1-AI: AI-Based Formula 1 Race Strategy Assistant

An intelligent decision-support system for Formula 1 race strategy recommendations, lap performance prediction, and tyre degradation analysis using historical FastF1 data.

---

## 🚀 Project Overview

Race strategy in Formula 1 involves critical real-time decisions:
- **Should the driver pit now or stay out?**
- **How much is tyre degradation impacting lap times?**
- **What is the predicted lap time for the next stint?**
- **What position will the driver emerge in post-pit stop?**

`F1-AI` processes high-resolution telemetry, timing data, weather conditions, track status, and pit stop data to provide real-time recommendations and strategy insights.

---

## 🛠️ Tech Stack & Architecture

- **Language:** Python 3.12+
- **Data Source:** [FastF1 API](https://github.com/theOehrly/Fast-F1)
- **Machine Learning:** Scikit-Learn, XGBoost, LightGBM
- **Explainability:** SHAP (Shapley Additive exPlanations)
- **Dashboard:** Streamlit & Plotly
- **Configuration & Storage:** PyYAML, Parquet, Joblib

---

## 📁 Repository Structure

```
F1-AI/
├── data/
│   ├── raw/                 # Raw FastF1 downloads & cached telemetry
│   ├── processed/           # Cleaned and feature-engineered Parquet datasets
│   └── external/            # External track info or static metadata
├── notebooks/               # Exploratory Data Analysis & experiments
├── src/
│   ├── data/                # FastF1 data ingestion & Parquet export pipelines
│   ├── features/            # Feature transformation & encoding
│   ├── models/              # Model training, CV, & SHAP evaluation
│   ├── strategy/            # Decision & strategy recommendation engine
│   ├── visualization/       # Chart generation utilities
│   └── utils/               # Structured logging & YAML config management
├── app/                     # Streamlit interactive strategy dashboard
├── models/                  # Saved model artifacts (.joblib)
├── reports/                 # Evaluation metrics & generated figures
├── tests/                   # Automated unit and integration test suite
├── config/                  # Project config.yaml
├── requirements.txt         # Dependency specifications
└── README.md                # Project documentation
```

---

## ⚙️ Getting Started

### 1. Prerequisites & Virtual Environment

Ensure Python 3.12+ is installed:
```bash
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Verify Setup

Run unit tests:
```bash
pytest tests/
```

---

## 📌 Milestone Roadmap

- [x] **Milestone 1:** Project Setup (Architecture, Config, Logger, Dependencies, Tests)
- [ ] **Milestone 2:** FastF1 Data Downloader & Cache Manager
- [ ] **Milestone 3:** Data Cleaning & Feature Engineering Pipeline
- [ ] **Milestone 4:** Exploratory Data Analysis (EDA) & Visualizations
- [ ] **Milestone 5:** Machine Learning Models (Random Forest, XGBoost, LightGBM, SHAP)
- [ ] **Milestone 6:** Strategy Recommendation Engine & Streamlit Dashboard
