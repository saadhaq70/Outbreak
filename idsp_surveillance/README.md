# IDSP Disease Outbreak Prediction System

## Overview
A machine learning system that predicts disease outbreaks in India using weekly IDSP (Integrated Disease Surveillance Programme) reports from 2012-2025. The system forecasts outbreak counts, detects anomalies, generates early warnings, and provides an interactive dashboard for public health officials.

## Features
- **Data Pipeline**: Automated download and extraction of IDSP weekly PDF reports (2012-2025)
- **Machine Learning**: XGBoost forecasting model with Isolation Forest anomaly detection
- **Alert System**: 4-tier risk classification (Normal/Watch/Warning/Alert) with consensus logic
- **Explainability**: SHAP-based feature importance and plain English explanations
- **Dashboard**: Interactive Streamlit app with 7 tabs for comprehensive analysis
- **Validation**: Walk-forward cross-validation and time-series splitting

## Project Structure
```
idsp_surveillance/
├── app.py                    # Main Streamlit application
├── requirements.txt          # Python dependencies
├── .streamlit/              # Streamlit configuration
├── text.md                  # Living project diary
├── ppt.md                   # Hackathon presentation guide
├── data/                    # Data directories
│   ├── raw/                 # Downloaded PDFs
│   ├── extracted/           # Extracted raw data
│   ├── cleaned/             # Cleaned and normalized data
│   └── processed/           # Feature-engineered data
├── src/                     # Source code modules
│   ├── scraper.py           # PDF download and link extraction
│   ├── extractor.py         # PDF table extraction
│   ├── cleaner.py           # Data cleaning and normalization
│   ├── features.py          # Feature engineering
│   ├── models.py            # ML models (XGBoost, Isolation Forest)
│   ├── alerts.py            # Alert generation logic
│   ├── explainability.py    # SHAP and feature importance
│   └── visualizations.py    # Plotly chart builders
├── models/                  # Trained model files
├── logs/                    # Pipeline logs
└── tests/                   # Unit tests
```

## Quick Start

### Prerequisites
- Python 3.9+
- Git

### Installation
1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd idsp_surveillance
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the data pipeline (optional - if you want to download and process data):
   ```bash
   python -m src.scraper
   python -m src.extractor
   python -m src.cleaner
   python -m src.features
   python -m src.models
   ```

4. Launch the dashboard:
   ```bash
   streamlit run app.py
   ```

## Usage Modes
- **With Data**: If you've run the pipeline, the app will load processed data and show predictions
- **Without Data**: If no data is available, the app shows setup instructions and sample visualizations

## Data Source
All data comes from the official IDSP website: https://idsp.mohfw.gov.in/index4.php?lang=1&level=0&linkid=406&lid=3689

**Year Range**: 2012-2025 only (2026 data is explicitly excluded per project constraints)

## Model Details
- **Primary Model**: XGBoost for outbreak count forecasting
- **Anomaly Detection**: Isolation Forest + statistical Z-score
- **Validation**: Walk-forward cross-validation with time-series splits
- **Metrics**: MAE, RMSE, Recall (primary), Precision, F1-score

## Alert System
The 4-tier alert system uses consensus logic requiring multiple signals to agree:
- 🟢 **Normal**: All within normal ranges
- 🟡 **Watch**: Exceeds 75th percentile or Z-score 1.0-1.5
- 🟠 **Warning**: Exceeds 90th percentile or Z-score 1.5-2.0
- 🔴 **Alert**: Exceeds 95th percentile, Z-score >2.0, or confirmed anomaly

## Limitations
- Predicts only known diseases with sufficient historical data
- Cannot predict novel disease emergence
- District-level predictions are limited due to data sparsity
- No external data (weather, demographics) used

## License
This project is for educational/hackathon purposes. IDSP data is publicly available from the Ministry of Health and Family Welfare, Government of India.

## Acknowledgments
- Integrated Disease Surveillance Programme (IDSP), MoHFW, India
- Dataful.in for schema validation
- Open-source libraries: Streamlit, XGBoost, Plotly, SHAP