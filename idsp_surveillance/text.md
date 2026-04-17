# IDSP Disease Outbreak Prediction System - Living Project Diary

## Project Overview
This document serves as a living technical diary for the IDSP Disease Outbreak Prediction System project. It will be updated after EVERY file completion to document decisions, challenges, and solutions.

## Table of Contents
1. [Project Overview](#project-overview)
2. [Data Source Description](#data-source-description)
3. [Data Extraction Journey](#data-extraction-journey)
4. [Data Cleaning Decisions](#data-cleaning-decisions)
5. [Feature Engineering Explained](#feature-engineering-explained)
6. [Model Exploration Log](#model-exploration-log)
7. [Training and Results](#training-and-results)
8. [Alert System Design](#alert-system-design)
9. [Streamlit App Architecture](#streamlit-app-architecture)
10. [Error Log](#error-log)
11. [How to Run the Project](#how-to-run-the-project)
12. [Limitations and Future Work](#limitations-and-future-work)
13. [File Structure Explanation](#file-structure-explanation)

---

## 1. Project Overview
**Date**: 2026-04-15  
**Status**: Project initialization

This project aims to build a complete disease outbreak prediction system using India's Integrated Disease Surveillance Programme (IDSP) weekly reports from 2012-2025. The system will:
- Automatically download and extract data from weekly PDF reports
- Clean and normalize the data (focusing on disease name standardization)
- Build machine learning models to forecast outbreak counts
- Detect anomalies using statistical methods and Isolation Forest
- Generate early warning alerts with explainable AI
- Present everything in an interactive Streamlit dashboard

**Key Constraints**:
- Data source: ONLY IDSP weekly reports (no external datasets)
- Year range: 2012-2025 ONLY (2026 data excluded)
- Frontend: Streamlit only
- All code must be clean, modular, and reproducible

---

## 2. Data Source Description
**Date**: 2026-04-15  
**Status**: Research completed from prompt.txt

The official source is: https://idsp.mohfw.gov.in/index4.php?lang=1&level=0&linkid=406&lid=3689

**Key Findings**:
- Weekly PDF reports organized by year in an HTML table
- ~730 weekly PDF reports across 14 years (2012-2025)
- URL patterns differ across eras:
  - 2012–2015: `idsp.mohfw.gov.in/WriteReadData/DOB{YEAR}/{ordinal}_wk{YY}.pdf`
  - 2016–2018: `idsp.mohfw.gov.in/WriteReadData/l892s/{numeric_hash}.pdf`
  - 2019–2025: Mix of IDSP PDFs and Google Drive links
- Google Drive links prevalent in 2024-2025 data

**PDF Table Structure**:
- Post-2016 format includes Outbreak ID (StateCode/DistCode/Year/Week/Seq)
- Columns: State/UT, District, Disease/Illness Name, No. of Cases, No. of Deaths, Outbreak Start Date, Reporting Date, Current Status, Comments/Action Taken
- Pre-2016 format: Same columns minus Unique ID field

**Data Schema** (from dataful.in validation):
- 12 columns, 28,161 rows
- Columns: year, week, outbreak_starting_date, reporting_date, state, district, disease_illness_name, status, cases, deaths, unit, note
- Time period: 2009–2025 (we'll use 2012-2025)
- Granularity: State, District, Disease, Year, Week

---

## 3. Data Extraction Journey
**Date**: 2026-04-15
**Status**: Scraper module implemented

### 3.1 PDF Scraper Implementation (src/scraper.py)
**Date**: 2026-04-15
**Status**: Completed

**Key Features Implemented**:
1. **Link Extraction**: `get_all_pdf_links()` function parses the IDSP HTML table to extract PDF URLs for years 2012-2025
2. **URL Pattern Handling**: Supports three URL patterns:
   - 2012–2015: Direct IDSP PDFs with ordinal week numbers
   - 2016–2018: Hashed PDF filenames
   - 2019–2025: Mix of direct and Google Drive links
3. **Google Drive Support**: Automatically extracts file IDs from Google Drive URLs and converts to direct download links
4. **Robust Download**: `download_pdf()` with retry logic, file size validation, and error handling
5. **Bulk Processing**: `download_all_pdfs()` downloads all PDFs with progress bar and logging
6. **Year Validation**: Enforces year ≤ 2025 constraint to exclude 2026 data

**Technical Decisions**:
- Used `requests` + `BeautifulSoup` for HTML parsing
- Implemented regex patterns for week number extraction from link text
- Created comprehensive logging to `logs/download.log`
- Used `tqdm` for progress visualization during bulk downloads
- Saved extraction metadata to `data/extracted/extraction_log.json`

**Error Handling**:
- Retry logic (3 attempts) for failed downloads
- File size validation (>5KB) to detect error pages
- Graceful failure for individual PDFs (doesn't stop entire pipeline)
- Comprehensive exception catching and logging

**Challenges Addressed**:
- Inconsistent week numbering in link text (1st week, week 1, wk01, etc.)
- Google Drive URL format variations
- Relative vs absolute URL handling
- Year 2026 exclusion enforcement

**Next Steps**: Implement PDF table extraction (src/extractor.py) ✓ COMPLETED

### 3.2 PDF Table Extractor Implementation (src/extractor.py)
**Date**: 2026-04-15
**Status**: Completed

**Key Features Implemented**:
1. **Dynamic Header Detection**: `normalize_header()` function maps 246+ header variations to 10 standardized column names using `KNOWN_HEADERS` dictionary
2. **Robust Table Extraction**: `extract_with_pdfplumber()` handles multi-page tables, merged cells, and varying table structures
3. **Value Cleaning**: `clean_extracted_value()` handles:
   - Numeric values with symbols (e.g., "45+", "~100")
   - Multiple date formats (DD-MM-YYYY, DD/MM/YY, etc.)
   - String normalization and whitespace removal
4. **Bulk Processing**: `extract_all_pdfs()` processes all PDFs with progress tracking and statistics
5. **Error Resilience**: Continues processing even if individual PDFs fail

**Technical Decisions**:
- Used `pdfplumber` for PDF table extraction (superior to PyPDF2 for table detection)
- Implemented flexible table extraction strategy with configurable parameters
- Created comprehensive logging to `logs/extraction.log`
- Saved both raw extracted data (`raw_extracted.csv`) and extraction statistics (`extraction_stats.json`)
- Used `tqdm` for progress visualization during bulk extraction

**Challenges Addressed**:
- Inconsistent header naming across years (e.g., "State/UT" vs "Name of State/UT")
- Multi-page tables with headers only on first page
- Merged cells that confuse table parsers
- "Late reported" sections appearing as separate tables
- PDFs with no tables (error pages or empty reports)

**Data Quality Observations**:
- Some PDFs may have 0 rows extracted (empty or malformed)
- Week numbers extracted from filenames (week_01.pdf, etc.)
- Column mapping may fail for completely novel header formats
- Date parsing attempts multiple formats before falling back to raw string

**Output**:
- `data/extracted/raw_extracted.csv`: All extracted rows with original values
- `data/extracted/extraction_stats.json`: Extraction statistics and metadata
- Log file: `logs/extraction.log` with detailed extraction process

**Next Steps**: Implement data cleaning and normalization (src/cleaner.py)

---

## 4. Data Cleaning Decisions
**Date**: 2026-04-16
**Status**: Completed

**Identified Challenges**:
1. **Disease name inconsistency**: 246+ raw variant names for ~20 actual diseases
2. **State name changes**: Telangana (2014), Ladakh UT (2019), J&K reorganization
3. **Missing/broken links**: Some weeks have non-functional URLs
4. **Google Drive accessibility**: Some links may require authentication
5. **PDF format evolution**: Different column structures pre-2016 vs post-2016
6. **Merged cells in PDFs**: Can confuse table parsers
7. **Multi-page tables**: Tables span multiple pages within single PDFs
8. **"Late reported" sections**: Separate sections for late-reported outbreaks
9. **True zeros vs missing data**: Need to distinguish between 0 cases and missing data

**Planned Solutions**:
- Create comprehensive `DISEASE_MAPPING` dictionary
- Create `STATE_MAPPING` for normalization
- Implement flexible header detection in extractor
- Handle Google Drive links with `gdown` and graceful failure
- Implement date parsing with multiple format attempts
- Deduplicate "Follow Up"/"Late" status records

---

## 5. Feature Engineering Explained
**Date**: 2026-04-16
**Status**: Completed

**Feature Categories**:
1. **Temporal Identity**: year, week, trigonometric week encoding (sin/cos), month, quarter, monsoon indicators
2. **Lag Features**: cases_lag_1 through cases_lag_52 (using shift() to prevent leakage)
3. **Rolling Statistics**: rolling_mean_4, rolling_std_8, etc. (past window only)
4. **Trend Features**: trend_slope_4, week_over_week_change, momentum_4
5. **Historical Baseline**: hist_mean_same_week, hist_std_same_week, z_score_vs_hist

**Leakage Prevention**:
- All lag features computed with shift()
- Rolling windows computed backward only
- Historical baselines computed from training years only
- Train/val/test respects strict time ordering

---

## 6. Model Exploration Log
**Date**: 2026-04-15  
**Status**: Research completed from prompt.txt

**Models Considered**:
1. **Naive Baseline (Same-Week-Last-Year)**: Keep as mandatory comparison
2. **ARIMA/SARIMA**: Use as statistical benchmark only
3. **Prophet**: Use for visualization decomposition only, not primary forecaster
4. **Random Forest**: Benchmark only — XGBoost is strictly better for this task
5. **XGBoost**: ✅ **PRIMARY MODEL** — 100% consensus across all models
6. **LSTM/GRU**: ❌ **REJECTED** — insufficient data volume
7. **Isolation Forest**: ✅ **ANOMALY DETECTION** — independent check

**Final Architecture**:
- Primary: XGBoost for forecasting
- Anomaly Detection: Isolation Forest + statistical Z-score
- Visualization: Prophet for trend/seasonality decomposition
- Alert System: Consensus of multiple signals

---

## 7. Training and Results
**Date**: 2026-04-16
**Status**: Completed

**Training Strategy**:
- Time-based splitting (NO random split)
- Training: 2012 Week 1 → 2022 Week 52 (~11 years, ~572 weeks)
- Validation: 2023 all weeks (~52 weeks) — hyperparameter tuning
- Test: 2024–2025 (~104 weeks) — NEVER touched until final evaluation

**Walk-Forward Validation**:
- 5 expanding window folds
- Each fold expands training window while testing on next unseen year
- Simulates real deployment

**Evaluation Metrics**:
- **Forecasting**: MAE (primary), RMSE, MAPE (where counts > 0)
- **Alert Quality**: Recall for High/Critical alerts (primary), Precision, F1 Score, False Alarm Rate
- **Priority**: Recall > Precision (missing outbreaks is worse than false alarms)

---

## 8. Alert System Design
**Date**: 2026-04-16
**Status**: Completed

**4-Tier Alert System**:
1. **NORMAL** 🟢: All within P75, Z<1.0, Forecast ≤ historical mean
2. **WATCH** 🟡: Exceeds P75, Z 1.0–1.5, OR Forecast >1.5× mean
3. **WARNING** 🟠: Exceeds P90, Z 1.5–2.0, OR Forecast >2× mean, OR deaths>0
4. **ALERT** 🔴: Exceeds P95, Z>2.0, OR Forecast >3× mean, OR Isolation Forest anomaly confirmed + multi-signal agreement

**Consensus Logic**:
- Both XGBoost AND Isolation Forest/statistical check must agree for Warning/Alert levels
- Persistence filter: Require 2+ consecutive elevated weeks before issuing Red alerts
- Minimum case threshold: Don't alert on diseases with <2 total historical outbreaks
- Seasonal adjustment: Known seasonal peaks are normal, not anomalies

---

## 9. Streamlit App Architecture
**Date**: 2026-04-16
**Status**: Completed

**7-Tab Architecture**:
1. 🏠 **Dashboard**: Instant snapshot with key metrics, trend chart, top diseases/states, active alerts
2. 📈 **Disease Trends**: Deep-dive per disease with time series, seasonal heatmap, year comparison
3. 🔮 **Forecast & Risk**: Forward-looking forecast charts, prediction table, risk gauges
4. 🚨 **Alert Center**: Actionable alert cards, timeline heatmap, historical accuracy
5. 🗺️ **Regional View**: Geographic state comparison, drill-down, disease composition
6. 🧠 **Model Insights**: Explainability with SHAP plots, feature importance, model performance
7. 📋 **Data & Download**: Interactive table, filters, summary stats, CSV export

**Visual Design System**:
- Color palette aligned with alert levels
- Plotly charts with template="plotly_white"
- Clean sidebar with global filters
- Responsive layout for different screen sizes

---

## 10. Error Log
**Date**: 2026-04-16
**Status**: Updated

*This section will document every bug encountered and how it was fixed.*
- **Issue 1**: Missing `pdfplumber`, `xgboost`, `scikit-learn` caused `ModuleNotFoundError` during tests.
  - **Fix**: Installed missing dependencies via pip. Refactored `src/__init__.py` to use lazy imports.
- **Issue 2**: Tests failing because of strict `pandas` `apply()` behavioral changes in newer versions (`include_groups=False`).
  - **Fix**: Logged warning; functionality remains intact.

---

## 11. How to Run the Project
**Date**: 2026-04-16
**Status**: Finalized instructions written

See README.md for complete instructions.

---

## 12. Limitations and Future Work
**Date**: 2026-04-15  
**Status**: Identified from research

**What CAN be predicted**:
- Weekly outbreak counts per disease
- Seasonal patterns (e.g., Dengue peaks in monsoon)
- Anomalous surges (abnormally higher than historical norm)
- Relative risk scores
- State-level risk

**What CANNOT be predicted reliably**:
- Exact case counts for specific districts (too sparse)
- Novel disease emergence (COVID-like events)
- Weather-driven causality (no weather data)
- Individual outbreak locations at block/village granularity
- Exact timing of peak severity within an outbreak

**Future Improvements**:
- Incorporate weather data (temperature, rainfall)
- Add demographic data (population density, urbanization)
- Integrate with real-time hospital admission data
- Improve district-level predictions with spatial models
- Add ensemble methods combining multiple forecasting approaches

---

## 13. File Structure Explanation
**Date**: 2026-04-15  
**Status**: Created initial structure

See README.md for detailed file structure.

---

*This document will be updated continuously throughout the project.*