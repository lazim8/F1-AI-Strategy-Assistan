# Installation & Deployment Guide

## System Requirements
- **Operating System**: macOS (Apple Silicon / Intel), Linux (Ubuntu 20.04+), or Windows 10/11 (WSL2 recommended)
- **Python Version**: Python 3.10, 3.11, 3.12, or 3.14
- **RAM**: Minimum 8 GB (16 GB recommended for FastF1 caching)
- **Disk Space**: 2 GB free disk space

---

## Step-by-Step Installation

### 1. Clone Project Repository
```bash
git clone https://github.com/your-username/F1-AI-Strategy-Assistant.git
cd F1-AI-Strategy-Assistant
```

### 2. Create and Activate Virtual Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1
```

### 3. Install Project Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Running Project Pipelines

### Data Downloader Pipeline (FastF1 Data Fetching)
```bash
python -m src.data.main --sample
```

### Feature Engineering Pipeline
```bash
python -m src.features.main --input data/raw/f1_sample_2023_bahrain.parquet --output data/processed/f1_ml_dataset.parquet
```

### Model Training & Temporal Validation Pipeline
```bash
python -m src.models.main --input data/processed/f1_ml_dataset.parquet
```

### Launch Interactive Streamlit Dashboard
```bash
streamlit run app/streamlit_app.py
```
*Access the web dashboard in your browser at `http://localhost:8501`.*

---

## Executing Automated Test Suite

To run all 38 automated unit & integration tests and generate code coverage reports:

```bash
pytest --cov=src --cov=app --cov-report=term-missing --cov-report=html:reports/coverage_html
```
- Open `reports/coverage_html/index.html` in any web browser to view line-by-line coverage metrics.
