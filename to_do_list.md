# IDSP Disease Outbreak Prediction System - Task Breakdown

## Project Overview
Build a complete disease outbreak prediction system using IDSP weekly PDF reports (2012-2025) with machine learning models, alert system, and Streamlit dashboard.

## Execution Order (Step-by-Step)

### PHASE 1: PROJECT SETUP AND INFRASTRUCTURE
- [ ] **Task 1.1**: Create project folder structure as specified
- [ ] **Task 1.2**: Create `requirements.txt` with all dependencies
- [ ] **Task 1.3**: Create `.streamlit/config.toml` with theme configuration
- [ ] **Task 1.4**: Create initial `README.md` with quick start instructions
- [ ] **Task 1.5**: Create initial `text.md` as living project diary (start with project overview)
- [ ] **Task 1.6**: Create initial `ppt.md` as hackathon presentation guide
- [ ] **Task 1.7**: Create `src/__init__.py`

### PHASE 2: DATA ACQUISITION
- [ ] **Task 2.1**: Implement `src/scraper.py` - PDF link extraction from IDSP website
  - [ ] Function: `get_all_pdf_links(base_url, year_start=2012, year_end=2025)`
  - [ ] Parse HTML table, extract year-week-URL combinations
  - [ ] Tag link types: "direct" or "gdrive"
  - [ ] Exclude 2026 data completely
  - [ ] Log extracted links
- [ ] **Task 2.2**: Implement PDF download functionality
  - [ ] Function: `download_pdf(url, save_path, link_type="direct", retries=3)`
  - [ ] Handle direct URLs with requests
  - [ ] Handle Google Drive URLs with gdown
  - [ ] Implement retry logic and error handling
  - [ ] Verify file size > 5KB
- [ ] **Task 2.3**: Implement bulk download
  - [ ] Function: `download_all_pdfs(year_start=2012, year_end=2025)`
  - [ ] Save to `data/raw/{year}/week_{week:02d}.pdf`
  - [ ] Return summary dict with success/failed/skipped status
  - [ ] Save summary to `data/extracted/extraction_log.json`
- [ ] **Task 2.4**: Create download logs in `logs/download.log`

### PHASE 3: DATA EXTRACTION
- [ ] **Task 3.1**: Implement `src/extractor.py` - PDF table extraction
  - [ ] Function: `extract_with_pdfplumber(pdf_path, year, week)`
  - [ ] Use pdfplumber to extract tables
  - [ ] Dynamic header detection with known_headers dictionary
  - [ ] Handle multi-page tables
  - [ ] Return list of dicts with raw values
- [ ] **Task 3.2**: Implement bulk extraction
  - [ ] Function: `extract_all_pdfs(year_start=2012, year_end=2025)`
  - [ ] Loop through all downloaded PDFs
  - [ ] Save to `data/extracted/raw_extracted.csv`
  - [ ] Log extraction stats per year
- [ ] **Task 3.3**: Create extraction logs in `logs/extraction.log`

### PHASE 4: DATA CLEANING AND NORMALIZATION
- [ ] **Task 4.1**: Implement `src/cleaner.py` - Data cleaning pipeline
  - [ ] Create comprehensive `DISEASE_MAPPING` dictionary (246+ raw names → ~20 categories)
  - [ ] Create `STATE_MAPPING` for state name normalization
  - [ ] Function: `normalize_disease_name(raw_name)`
  - [ ] Function: `clean_cases(raw_value)` - handle "45+", "~100", commas
  - [ ] Function: `clean_date(raw_value, year, week)` - multiple date formats
  - [ ] Function: `deduplicate(df)` - handle "Follow Up"/"Late" status
- [ ] **Task 4.2**: Implement main cleaning function
  - [ ] Function: `clean_all(input_path, output_path)`
  - [ ] Apply all cleaning functions
  - [ ] Remove rows where cases AND deaths are both 0 or NaN
  - [ ] Save to `data/cleaned/idsp_clean.csv`
  - [ ] Save disease mapping to `data/cleaned/disease_mapping.json`
- [ ] **Task 4.3**: Print cleaning summary and statistics

### PHASE 5: FEATURE ENGINEERING
- [ ] **Task 5.1**: Implement `src/features.py` - Feature engineering pipeline
  - [ ] Aggregate to national level (sum of outbreak counts per disease per week)
  - [ ] State-level aggregation as secondary
- [ ] **Task 5.2**: Implement temporal identity features
  - [ ] year, week, week_sin, week_cos
  - [ ] month, quarter, is_monsoon (week 22-38), is_post_monsoon (week 39-47)
  - [ ] years_from_start = year - 2012
- [ ] **Task 5.3**: Implement lag features (using shift() to prevent leakage)
  - [ ] cases_lag_1 through cases_lag_4, cases_lag_8, cases_lag_12, cases_lag_52
  - [ ] deaths_lag_1, deaths_lag_4
- [ ] **Task 5.4**: Implement rolling statistics (past window only)
  - [ ] rolling_mean_4, rolling_mean_8, rolling_mean_12
  - [ ] rolling_std_4, rolling_std_8
  - [ ] rolling_max_4, rolling_min_4, rolling_sum_4
- [ ] **Task 5.5**: Implement trend features
  - [ ] trend_slope_4, trend_slope_8
  - [ ] week_over_week_change, momentum_4
- [ ] **Task 5.6**: Implement historical baseline features
  - [ ] hist_mean_same_week, hist_std_same_week
  - [ ] z_score_vs_hist, ratio_vs_hist
  - [ ] hist_max_same_week
- [ ] **Task 5.7**: Save feature-engineered dataset to `data/processed/features.csv`

### PHASE 6: MODEL DEVELOPMENT
- [ ] **Task 6.1**: Implement `src/models.py` - XGBoost Count Forecaster
  - [ ] Function: `train_xgboost(features_df, train_end_year=2022, val_year=2023)`
  - [ ] Parameters: n_estimators=500, max_depth=5, learning_rate=0.05, etc.
  - [ ] Split: train (≤2022), val (2023), test (≥2024)
  - [ ] Evaluate: MAE, RMSE, MAPE on test set
  - [ ] Save to `models/xgb_model.pkl`
- [ ] **Task 6.2**: Implement walk-forward cross-validation
  - [ ] 5 expanding window folds (train up to year N, validate on year N+1)
  - [ ] Report mean MAE across folds
- [ ] **Task 6.3**: Implement prediction intervals
  - [ ] Train quantile regression models (alpha=0.05 and 0.95)
  - [ ] Generate lower/upper bounds
- [ ] **Task 6.4**: Implement Isolation Forest Anomaly Detector
  - [ ] Function: `train_isolation_forest(features_df, contamination=0.05)`
  - [ ] Features: rolling_mean_4, rolling_std_4, z_score_vs_hist, etc.
  - [ ] Train IsolationForest with n_estimators=200
  - [ ] Save to `models/iforest_model.pkl`
- [ ] **Task 6.5**: Implement combined evaluation
  - [ ] Compute precision/recall/F1 for alert detection
  - [ ] Save metrics to `models/model_metadata.json`

### PHASE 7: ALERT SYSTEM
- [ ] **Task 7.1**: Implement `src/alerts.py` - Alert generation logic
  - [ ] Function: `compute_alert_level(predicted_count, historical_mean, anomaly_score, trend_slope, hist_std, consecutive_rising_weeks)`
  - [ ] Implement 4-tier system: Level 0 (Normal), 1 (Watch), 2 (Warning), 3 (Alert)
  - [ ] Use consensus logic requiring multiple signals to agree
- [ ] **Task 7.2**: Implement alert message generation
  - [ ] Function: `generate_alert_message(disease, state, week, year, alert_level, predicted_count, historical_mean, anomaly_score, top_shap_features, confidence)`
  - [ ] Generate human-readable alert with disease name, location, timeframe
  - [ ] Include predicted vs historical comparison
  - [ ] Include anomaly detection status
  - [ ] Include top driving factors from SHAP
  - [ ] Include confidence level and recommended action

### PHASE 8: EXPLAINABILITY
- [ ] **Task 8.1**: Implement `src/explainability.py` - SHAP and feature importance
  - [ ] Function: `compute_shap_values(model, X, feature_names)`
  - [ ] Use shap.TreeExplainer(model)
  - [ ] Return SHAP values array
- [ ] **Task 8.2**: Implement SHAP to plain English conversion
  - [ ] Function: `shap_to_plain_english(feature_name, shap_value, feature_value)`
  - [ ] Convert SHAP values to human-readable explanations
- [ ] **Task 8.3**: Implement global feature importance
  - [ ] Function: `get_global_feature_importance(model, feature_names)`
  - [ ] Return DataFrame with feature_name, importance, description

### PHASE 9: VISUALIZATIONS
- [ ] **Task 9.1**: Implement `src/visualizations.py` - All Plotly chart builders
  - [ ] Use template="plotly_white" for clean look
  - [ ] Define color palette: Primary blue=#1A73E8, Alert red=#E74C3C, etc.
- [ ] **Task 9.2**: Implement chart functions:
  - [ ] `plot_disease_trend(df, disease_name, state="All India")`
  - [ ] `plot_seasonal_heatmap(df, top_diseases=10)`
  - [ ] `plot_forecast(historical_df, forecast_df, lower_df, upper_df, disease)`
  - [ ] `plot_shap_summary(shap_values_df, feature_names)`
  - [ ] `plot_alert_history(alert_history_df)`
  - [ ] `plot_walk_forward_cv(cv_results)`
  - [ ] `plot_state_comparison(df, disease)`
  - [ ] `plot_outbreak_distribution(df, disease)`

### PHASE 10: STREAMLIT APPLICATION
- [ ] **Task 10.1**: Implement `app.py` - Main Streamlit application
  - [ ] Set page config: title, icon, layout, sidebar state
  - [ ] Import from src/ modules for all logic
  - [ ] Use @st.cache_data/@st.cache_resource for expensive computations
- [ ] **Task 10.2**: Implement sidebar
  - [ ] App title with custom styling
  - [ ] Global filters: Disease selector, State selector, Year range slider
  - [ ] Data freshness indicator
  - [ ] Disclaimer text
- [ ] **Task 10.3**: Implement 7-tab architecture:
  - [ ] 🏠 Dashboard - KPI cards, trend chart, top diseases, active alerts
  - [ ] 📈 Disease Trends - Per-disease time series, seasonal pattern, year comparison
  - [ ] 🔮 Forecast & Risk - Forecast with confidence band, risk gauge, metrics
  - [ ] 🚨 Alerts - Alert cards colored by severity, alert history, performance
  - [ ] 🗺️ Regional View - State comparison, disease breakdown, district table
  - [ ] 🧠 Model Insights - SHAP plots, feature importance, walk-forward chart
  - [ ] 📋 Data & Download - Searchable data table, CSV download, methodology
- [ ] **Task 10.4**: Ensure app works in two modes:
  - [ ] Mode A: With data already extracted (loads from CSV files)
  - [ ] Mode B: Without data yet (shows setup instructions, doesn't crash)

### PHASE 11: TESTING
- [ ] **Task 11.1**: Create test files in `tests/` directory
  - [ ] `test_scraper.py`
  - [ ] `test_extractor.py`
  - [ ] `test_cleaner.py`
  - [ ] `test_features.py`
  - [ ] `test_models.py`
- [ ] **Task 11.2**: Implement basic unit tests for each module
- [ ] **Task 11.3**: Run tests to ensure functionality

### PHASE 12: DOCUMENTATION AND FINALIZATION
- [ ] **Task 12.1**: Complete `text.md` with all sections (13+ sections as specified)
  - [ ] Project Overview
  - [ ] Data Source Description
  - [ ] Data Extraction Journey
  - [ ] Data Cleaning Decisions
  - [ ] Feature Engineering Explained
  - [ ] Model Exploration Log
  - [ ] Training and Results
  - [ ] Alert System Design
  - [ ] Streamlit App Architecture
  - [ ] Error Log
  - [ ] How to Run the Project
  - [ ] Limitations and Future Work
  - [ ] File Structure Explanation
- [ ] **Task 12.2**: Complete `ppt.md` with hackathon presentation (10-12 slides)
  - [ ] Slide 1: Title + Impact
  - [ ] Slide 2: The Problem
  - [ ] Slide 3: The Data Source
  - [ ] Slide 4: The Pipeline
  - [ ] Slide 5: The Models
  - [ ] Slide 6: Seasonal Intelligence
  - [ ] Slide 7: Forecast Demo
  - [ ] Slide 8: Alert Demo
  - [ ] Slide 9: Explainability
  - [ ] Slide 10: Impact
  - [ ] Slide 11: Limitations
  - [ ] Slide 12: Thank You
- [ ] **Task 12.3**: Finalize `README.md` with complete instructions
- [ ] **Task 12.4**: Perform final full-project review of ALL files
- [ ] **Task 12.5**: Update `ppt.md` with final screenshots and performance numbers

### PHASE 13: LINE-BY-LINE CODE REVIEW (MANDATORY AFTER EACH FILE)
- [ ] **Task 13.1**: Self-review checklist after each file completion
  - [ ] Every function has type hints and docstring
  - [ ] All imports at top of file
  - [ ] No undefined variables
  - [ ] File paths use os.path.join() (never string concatenation)
  - [ ] All DataFrames checked for empty before processing
  - [ ] All divisions protected against divide-by-zero (epsilon)
  - [ ] Try/except around every I/O operation
  - [ ] Code handles NaN values in every column
  - [ ] No hardcoded paths that should be configurable
  - [ ] No magic numbers — named constants
  - [ ] No data leakage in feature engineering
  - [ ] Year 2026 excluded from all processing
  - [ ] All tqdm progress bars properly closed
  - [ ] Streamlit app works when NO data has been downloaded yet
- [ ] **Task 13.2**: Cross-file review after every new file
  - [ ] Column names match between all files that share data
  - [ ] Function signatures match between caller and callee
  - [ ] File paths written in one file match paths read in another
  - [ ] Model save paths match model load paths
  - [ ] All required imports present
  - [ ] No circular imports

## Status Tracking
**Current Status**: Planning Phase - Task list created
**Next Action**: Begin PHASE 1 - Project Setup and Infrastructure

## Notes
- All tasks must be executed in the exact order defined above
- After completing each task, update its status immediately
- Any new subtasks discovered must be added to this list before execution
- Maintain continuous synchronization between work progress and this task list
- Follow the closed-loop system: Analyze → Plan → Document → Execute → Update → Repeat

## Completion Criteria
- [ ] All extracted tasks from prompt.txt are executed
- [ ] No pending or undefined steps remain
- [ ] to_do_list.md reflects 100% completion with full traceability