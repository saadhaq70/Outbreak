"""
ML Model Training for IDSP Outbreak Prediction

Models:
  1. XGBoost Count Forecaster (PRIMARY)
     - Predicts weekly outbreak count per disease (national level)
     - With quantile regression for prediction intervals (5th/95th percentile)
     - Walk-forward cross-validation (5 folds, expanding window)

  2. Isolation Forest Anomaly Detector (INDEPENDENT CHECK)
     - Flags statistically anomalous weeks unsupervised
     - Combined with XGBoost output for consensus alerting

Outputs:
  models/xgb_model.pkl           — trained XGBoost regressor
  models/xgb_lower.pkl           — quantile regressor (α=0.05)
  models/xgb_upper.pkl           — quantile regressor (α=0.95)
  models/iforest_model.pkl       — trained IsolationForest
  models/disease_encoder.json    — encoded mapping of diseases
  models/anomaly_normalizer.json — min/max scores for normalization
  models/model_metadata.json     — training parameters and test metrics
  data/processed/historical_predictions.csv — full inference pass output
"""

import os
import json
import logging
import datetime
import sys
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error,
    r2_score, median_absolute_error, explained_variance_score
)
import xgboost as xgb

# Set global random seed
np.random.seed(42)

# ─── Logging ──────────────────────────────────────────────────────────────────
os.makedirs("logs", exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(os.path.join("logs", "pipeline.log")),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

# ─── Constants ────────────────────────────────────────────────────────────────
MAX_YEAR: int = 2025
TRAIN_END_YEAR: int = 2022
VAL_YEAR: int = 2023
TEST_START_YEAR: int = 2024

COVID_YEARS = {2020, 2021}
COVID_WEIGHT = 0.3

MODELS_DIR: str = "models"

# XGBoost hyperparameters
XGBOOST_PARAMS: Dict[str, Any] = {
    "n_estimators": 500,
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 3,
    "gamma": 0.1,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "objective": "reg:squarederror",
    "random_state": 42,
    "n_jobs": -1,
    "tree_method": "hist",  # Fast, works on CPU and GPU
}

# Features used for training (excludes target and identifier columns)
FEATURE_COLS: List[str] = [
    "disease_encoded",
    # Temporal identity
    "week_sin", "week_cos", "month", "quarter",
    "is_monsoon", "is_post_monsoon", "years_from_start",
    # Lag features
    "outbreak_count_lag_1", "outbreak_count_lag_2",
    "outbreak_count_lag_3", "outbreak_count_lag_4",
    "outbreak_count_lag_8", "outbreak_count_lag_12", "outbreak_count_lag_52",
    "cases_lag_1", "cases_lag_4",
    "deaths_lag_1", "deaths_lag_4",
    # Rolling statistics
    "rolling_mean_4", "rolling_std_4", "rolling_max_4", "rolling_min_4", "rolling_sum_4",
    "rolling_mean_8", "rolling_std_8",
    "rolling_mean_12",
    # Trend
    "trend_slope_4", "trend_slope_8",
    "week_over_week_change", "momentum_4",
    # Historical baseline
    "hist_mean_same_week", "hist_std_same_week", "hist_max_same_week",
    "z_score_vs_hist", "ratio_vs_hist",
    # Alert support
    "consecutive_rising_weeks",
]

TARGET_COL: str = "outbreak_count"

# Isolation Forest features (subset most informative for anomaly detection)
IFOREST_FEATURE_COLS: List[str] = [
    "rolling_mean_4",
    "rolling_std_4",
    "z_score_vs_hist",
    "ratio_vs_hist",
    "momentum_4",
    "outbreak_count_lag_1",
    "outbreak_count_lag_4",
    "hist_mean_same_week",
    "trend_slope_4",
]


# ─── Metric helpers ───────────────────────────────────────────────────────────

def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    hist_means: Optional[np.ndarray] = None
) -> Dict[str, Any]:
    """
    Compute comprehensive model performance metrics with human-readable grades.

    Args:
        y_true     : Actual outbreak counts
        y_pred     : Predicted outbreak counts
        hist_means : Historical mean per row (enables alert quality; optional)

    Returns:
        Dict containing all scored metrics, each with value/grade/colour/
        interpretation fields suitable for printing in a report card.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float).clip(0)
    results = {}

    # ── 1. R² SCORE ──────────────────────────────────────────────────────────
    var = np.var(y_true)
    if var < 1e-9:
        r2 = float("nan")
        r2_grade, r2_col = "N/A", "⚪"
        r2_note = "Cannot compute — no variance in true values"
    else:
        r2 = float(r2_score(y_true, y_pred))
        r2_grade = ("EXCELLENT" if r2 >= 0.75 else
                    "GOOD"      if r2 >= 0.55 else
                    "ACCEPTABLE" if r2 >= 0.30 else
                    "POOR")
        r2_col = ("🟢" if r2 >= 0.75 else
                  "🟡" if r2 >= 0.55 else
                  "🟠" if r2 >= 0.30 else
                  "🔴")
        r2_note = (
            f"Model explains {max(0, r2)*100:.1f}% of outbreak variation. "
            "NOTE: R² is supporting only — MAE and Recall are primary metrics."
        )
    results["r2"] = {
        "value": round(r2, 4) if not (isinstance(r2, float) and np.isnan(r2)) else None,
        "name": "R² Score",
        "description": "How much of the outbreak pattern the model explains (0–1, higher is better). Supporting metric only.",
        "grade": r2_grade,
        "colour": r2_col,
        "target": ">= 0.55 (realistic for health data)",
        "interpretation": r2_note
    }

    # ── 2. MAE — PRIMARY METRIC ───────────────────────────────────────────────
    mae = float(mean_absolute_error(y_true, y_pred))
    results["mae"] = {
        "value": round(mae, 4),
        "name": "MAE — Mean Absolute Error  ★ PRIMARY ★",
        "description": "Average outbreaks the prediction was off by. Same units as outbreak count.",
        "grade": ("EXCELLENT" if mae <= 1.5 else
                  "GOOD"      if mae <= 3.0 else
                  "ACCEPTABLE" if mae <= 5.0 else
                  "POOR"),
        "colour": ("🟢" if mae <= 1.5 else
                   "🟡" if mae <= 3.0 else
                   "🟠" if mae <= 5.0 else
                   "🔴"),
        "target": "<= 3 outbreaks",
        "interpretation": f"Predictions are off by {mae:.2f} outbreaks on average"
    }

    # ── 3. RMSE ───────────────────────────────────────────────────────────────
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    ratio = rmse / (mae + 1e-9)
    results["rmse"] = {
        "value": round(rmse, 4),
        "name": "RMSE — Root Mean Squared Error",
        "description": "Like MAE but penalises large errors more. RMSE much bigger than MAE means occasional huge mistakes.",
        "grade": ("EXCELLENT"  if ratio <= 1.3 else
                  "GOOD"       if ratio <= 1.8 else
                  "ACCEPTABLE" if ratio <= 2.5 else
                  "POOR"),
        "colour": ("🟢" if ratio <= 1.3 else
                   "🟡" if ratio <= 1.8 else
                   "🟠" if ratio <= 2.5 else
                   "🔴"),
        "target": "RMSE < 1.8× MAE",
        "interpretation": (
            f"RMSE is {ratio:.1f}× MAE — "
            + ("errors are consistent ✓" if ratio <= 1.8
               else "occasional very large errors ⚠")
        )
    }

    # ── 4. MAPE ───────────────────────────────────────────────────────────────
    mask = y_true > 0
    if mask.sum() > 0:
        mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)
        mape_grade = ("EXCELLENT"  if mape <= 20 else
                      "GOOD"       if mape <= 35 else
                      "ACCEPTABLE" if mape <= 50 else
                      "POOR")
        mape_col   = ("🟢" if mape <= 20 else
                      "🟡" if mape <= 35 else
                      "🟠" if mape <= 50 else
                      "🔴")
        mape_note  = f"{mape:.1f}% average percentage error (only where actual > 0)"
    else:
        mape, mape_grade, mape_col = float("nan"), "N/A", "⚪"
        mape_note = "Cannot compute — all true values are zero"
    results["mape"] = {
        "value": round(mape, 2) if not np.isnan(mape) else None,
        "name": "MAPE — Mean Absolute Percentage Error",
        "description": "Average error as %. Useful for comparing across diseases. Unreliable when counts near 0.",
        "grade": mape_grade,
        "colour": mape_col,
        "target": "<= 35%",
        "interpretation": mape_note
    }

    # ── 5. MEDIAN ABSOLUTE ERROR ──────────────────────────────────────────────
    med_ae = float(median_absolute_error(y_true, y_pred))
    results["median_ae"] = {
        "value": round(med_ae, 4),
        "name": "Median Absolute Error",
        "description": "Typical error on a normal week — less affected by occasional huge mistakes than MAE.",
        "grade": ("EXCELLENT"  if med_ae <= 1.5 else
                  "GOOD"       if med_ae <= 3.0 else
                  "ACCEPTABLE" if med_ae <= 5.0 else
                  "POOR"),
        "colour": ("🟢" if med_ae <= 1.5 else
                   "🟡" if med_ae <= 3.0 else
                   "🟠" if med_ae <= 5.0 else
                   "🔴"),
        "target": "<= 3 outbreaks",
        "interpretation": (
            f"On a typical week, off by {med_ae:.2f} outbreaks. "
            + ("Consistent with MAE ✓" if abs(med_ae - mae) < 1.0
               else "Much lower than MAE — a few weeks have very large errors ⚠")
        )
    }

    # ── 6. DIRECTIONAL ACCURACY ───────────────────────────────────────────────
    if len(y_true) > 1:
        true_dir = np.diff(y_true) > 0
        pred_dir = np.diff(y_pred) > 0
        dir_acc  = float((true_dir == pred_dir).mean()) * 100
    else:
        dir_acc = float("nan")
    results["directional_accuracy"] = {
        "value": round(dir_acc, 2) if not np.isnan(dir_acc) else None,
        "name": "Directional Accuracy",
        "description": "% of weeks where model correctly predicted UP or DOWN trend. Critical for early warning.",
        "grade": ("EXCELLENT"  if dir_acc >= 75 else
                  "GOOD"       if dir_acc >= 60 else
                  "ACCEPTABLE" if dir_acc >= 50 else
                  "POOR"),
        "colour": ("🟢" if dir_acc >= 75 else
                   "🟡" if dir_acc >= 60 else
                   "🟠" if dir_acc >= 50 else
                   "🔴"),
        "target": ">= 60%",
        "interpretation": f"Correctly predicted trend direction {dir_acc:.1f}% of weeks"
    }

    # ── 7. EXPLAINED VARIANCE ────────────────────────────────────────────────
    ev = float(explained_variance_score(y_true, y_pred))
    results["explained_variance"] = {
        "value": round(ev, 4),
        "name": "Explained Variance Score",
        "description": "Similar to R² but only measures systematic error (bias). Close to R² is good.",
        "grade": ("EXCELLENT"  if ev >= 0.75 else
                  "GOOD"       if ev >= 0.55 else
                  "ACCEPTABLE" if ev >= 0.30 else
                  "POOR"),
        "colour": ("🟢" if ev >= 0.75 else
                   "🟡" if ev >= 0.55 else
                   "🟠" if ev >= 0.30 else
                   "🔴"),
        "target": ">= 0.55",
        "interpretation": (
            "Close to R² — no systematic bias ✓" if abs(ev - (r2 if not np.isnan(r2) else 0)) < 0.05
            else "Much higher than R² — model has a systematic bias (consistently over or under predicting) ⚠"
        )
    }

    # ── 8. ALERT QUALITY (requires hist_means) ───────────────────────────────
    if hist_means is not None:
        hist_means     = np.asarray(hist_means, dtype=float)
        genuine_surge  = y_true > 2.0 * (hist_means + 1e-9)
        predicted_surge = y_pred > 2.0 * (hist_means + 1e-9)

        tp = float((genuine_surge  &  predicted_surge).sum())
        fp = float((~genuine_surge &  predicted_surge).sum())
        fn = float((genuine_surge  & ~predicted_surge).sum())
        tn = float((~genuine_surge & ~predicted_surge).sum())

        precision = tp / (tp + fp + 1e-9)
        recall    = tp / (tp + fn + 1e-9)
        f1        = 2 * precision * recall / (precision + recall + 1e-9)
        far       = fp / (fp + tn + 1e-9)

        if recall < 0.80:
            logger.warning(
                f"⚠ RECALL {recall:.3f} IS BELOW TARGET 0.80 — "
                "Model is missing too many real outbreak surges. "
                "Consider lowering the alert threshold."
            )

        results["alert_quality"] = {
            "recall": {
                "value": round(float(recall), 4),
                "name": "Recall  ★ PRIMARY ALERT METRIC ★",
                "description": "Of all real outbreak surges, what % did we catch?",
                "grade": ("EXCELLENT"  if recall >= 0.85 else
                          "GOOD"       if recall >= 0.75 else
                          "ACCEPTABLE" if recall >= 0.65 else
                          "POOR"),
                "colour": ("🟢" if recall >= 0.85 else
                           "🟡" if recall >= 0.75 else
                           "🟠" if recall >= 0.65 else
                           "🔴"),
                "target": ">= 0.80",
                "interpretation": (
                    f"Caught {recall*100:.1f}% of real surges "
                    + ("✓ TARGET MET" if recall >= 0.80 else "⚠ BELOW TARGET — REVIEW THRESHOLD")
                )
            },
            "precision": {
                "value": round(float(precision), 4),
                "name": "Precision",
                "description": "Of all alerts raised, what % were real surges?",
                "grade": ("EXCELLENT"  if precision >= 0.75 else
                          "GOOD"       if precision >= 0.60 else
                          "ACCEPTABLE" if precision >= 0.45 else
                          "POOR"),
                "colour": ("🟢" if precision >= 0.75 else
                           "🟡" if precision >= 0.60 else
                           "🟠" if precision >= 0.45 else
                           "🔴"),
                "target": ">= 0.60",
                "interpretation": f"{(precision)*100:.1f}% of raised alerts were genuine surges"
            },
            "f1": {
                "value": round(float(f1), 4),
                "name": "F1 Score",
                "description": "Balance between recall and precision.",
                "grade": ("EXCELLENT"  if f1 >= 0.75 else
                          "GOOD"       if f1 >= 0.60 else
                          "ACCEPTABLE" if f1 >= 0.50 else
                          "POOR"),
                "colour": ("🟢" if f1 >= 0.75 else
                           "🟡" if f1 >= 0.60 else
                           "🟠" if f1 >= 0.50 else
                           "🔴"),
                "target": ">= 0.60"
            },
            "false_alarm_rate": {
                "value": round(float(far * 100), 2),
                "name": "False Alarm Rate (%)",
                "description": "% of non-surge weeks where an alert was wrongly raised.",
                "grade": ("EXCELLENT"  if far <= 0.20 else
                          "ACCEPTABLE" if far <= 0.35 else
                          "POOR"),
                "colour": ("🟢" if far <= 0.20 else
                           "🟡" if far <= 0.35 else
                           "🔴"),
                "target": "<= 35%"
            }
        }

    return results

def interpret_scores(metrics: dict) -> dict:
    """
    Converts metrics dict into short plain-English sentences a non-technical
    person can read. Returns a dict of human-readable comments.
    """
    comments = {}
    mae_val = metrics.get("mae", {}).get("value")
    r2_val  = metrics.get("r2",  {}).get("value")
    if mae_val is not None:
        if mae_val <= 1.5:
            comments["overall"] = "Model is performing excellently. Predictions are very close to reality."
        elif mae_val <= 3.0:
            comments["overall"] = "Model is performing well. Predictions are generally reliable."
        elif mae_val <= 5.0:
            comments["overall"] = "Model is acceptable but has room for improvement."
        else:
            comments["overall"] = "Model accuracy is low. Check data quality and feature engineering."
            
    if r2_val is not None:
        comments["r2_note"] = (
            "R² is a supporting metric only. For outbreak forecasting, "
            "MAE and Recall matter more than R²."
        )
        
    aq = metrics.get("alert_quality", {})
    rec_val = aq.get("recall", {}).get("value")
    if rec_val is not None:
        if rec_val >= 0.80:
            comments["alert"] = f"Alert system is catching {rec_val*100:.0f}% of real surges. TARGET MET."
        else:
            comments["alert"] = (
                f"⚠ Alert system only catching {rec_val*100:.0f}% of real surges. "
                "Consider lowering alert threshold."
            )
    return comments


def print_model_report_card(metadata: dict) -> None:
    """
    Prints a clean, human-readable performance report card to the console.
    Also saves the report to models/report_card.txt.
    Must be readable by someone with no technical background.
    """
    width = 70
    output = []
    
    def add_line(t: str = ""):
        output.append(t)
        
    add_line("=" * width)
    add_line(f"{'IDSP OUTBREAK FORECASTING MODEL':^{width}}")
    add_line("=" * width)
    add_line(f" Trained At  : {metadata.get('trained_at', 'Unknown')}")
    add_line(f" Train Years : {metadata.get('train_years', 'Unknown')}")
    add_line(f" Test Years  : {metadata.get('test_years', 'Unknown')}")
    add_line(f" Python      : {metadata.get('python_version', 'Unknown').split(' ')[0]}")
    add_line(f" XGBoost     : {metadata.get('xgboost_version', 'Unknown')}")
    add_line("-" * width)
    
    add_line(" 1. REGRESSION SCORES (Test Set)")
    test_metrics = metadata.get('test_metrics', {})
    for m in ['r2', 'mae', 'rmse', 'mape', 'median_ae', 'directional_accuracy', 'explained_variance']:
        metric = test_metrics.get(m)
        if metric and metric['value'] is not None:
            col, name, val, grd = metric['colour'], metric['name'], metric['value'], metric['grade']
            add_line(f"    {col} {name:<40} : {val:<8} ({grd}) [Target: {metric.get('target', '')}]")
    add_line()
    
    add_line(" 2. WALK-FORWARD CV (5 Folds)")
    cv = metadata.get('walk_forward_cv', [])
    for c in cv:
        add_line(f"    Fold {c.get('fold')} (Val {c.get('val_year')}): MAE={c.get('mae', 'N/A')}, RMSE={c.get('rmse', 'N/A')}, MAPE={c.get('mape', 'N/A')}, R²={c.get('r2', 'N/A')}")
    add_line(f"    MEAN: MAE={metadata.get('mean_cv_mae', 'N/A')}, RMSE={metadata.get('mean_cv_rmse', 'N/A')}, R²={metadata.get('mean_cv_r2', 'N/A')}")
    add_line()
    
    add_line(" 3. VS. NAIVE BASELINE")
    base = metadata.get("naive_baseline", {}).get("aggregate", {})
    naive_mae = base.get("mae", {}).get("value")
    xgb_mae = test_metrics.get("mae", {}).get("value")
    if naive_mae and xgb_mae:
        improve = ((naive_mae - xgb_mae) / naive_mae) * 100
        winner = "XGBoost wins" if xgb_mae < naive_mae else "Baseline wins"
        add_line(f"    Naive MAE: {naive_mae} | XGBoost MAE: {xgb_mae}")
        add_line(f"    Improvement: {improve:.1f}% ({winner})")
    else:
        add_line("    Not available.")
    add_line()
    
    add_line(" 4. ALERT QUALITY")
    aq = test_metrics.get("alert_quality", {})
    if aq:
        for k in ['recall', 'precision', 'f1', 'false_alarm_rate']:
            if k in aq:
                m = aq[k]
                col, name, val = m['colour'], m['name'], m['value']
                add_line(f"    {col} {name:<30} : {val}")
    else:
        add_line("    Not available.")
    add_line()
    
    add_line(" 5. CONFIDENCE BANDS")
    cb = metadata.get("interval_metrics", {})
    if cb:
        add_line(f"    Coverage rate: {cb.get('coverage_90pct')} (Target 0.90)")
        add_line(f"    Avg band width: {cb.get('avg_band_width')}")
    else:
        add_line("    Not available.")
    add_line()
    
    add_line(" 6. SCORE INTERPRETATION")
    comments = interpret_scores(test_metrics)
    for k, v in comments.items():
        add_line(f"    - {v}")
        
    add_line("=" * width)
    
    full_text = "\n".join(output)
    print(full_text)
    
    try:
        os.makedirs(MODELS_DIR, exist_ok=True)
        report_path = os.path.join(MODELS_DIR, "report_card.txt")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(full_text)
        logger.info(f"Report card saved to {report_path}")
    except Exception as exc:
        logger.error(f"Failed to save report card: {exc}")


# ─── Data preparation ─────────────────────────────────────────────────────────

def filter_diseases_by_minimum_events(features_df: pd.DataFrame, min_events: int = 100) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """
    Keep only diseases with >= min_events total outbreak_count in training period.
    Rare diseases are excluded from model training but still accessible in the
    app as historical data.
    """
    train_only = features_df[features_df["year"] <= TRAIN_END_YEAR]
    totals = train_only.groupby("disease")["outbreak_count"].sum()
    included = totals[totals >= min_events].index.tolist()
    excluded = totals[totals < min_events].index.tolist()

    if excluded:
        logger.info(f"Excluded {len(excluded)} rare diseases: {excluded}")
    logger.info(f"Training on {len(included)} diseases: {included}")

    return features_df[features_df["disease"].isin(included)].copy(), included, excluded


def encode_diseases(features_df: pd.DataFrame, encoder=None) -> Tuple[pd.DataFrame, dict]:
    """
    Encode disease names as integers for use as a model feature.
    """
    if encoder is None:
        sorted_diseases = sorted(features_df["disease"].dropna().unique())
        encoder = {d: i for i, d in enumerate(sorted_diseases)}
    
    features_df = features_df.copy()
    features_df["disease_encoded"] = (
        features_df["disease"].map(encoder).fillna(-1).astype(int)
    )
    return features_df, encoder


def compute_naive_baseline(features_df: pd.DataFrame) -> dict:
    """
    For each (disease, week) in the test set, predict using the same
    disease + same week from the previous year.
    Falls back up to 3 years. Defaults to 0 if no prior history.
    """
    test_df = features_df[features_df["year"] >= TEST_START_YEAR].copy()
    all_data = features_df.copy()

    predictions = []
    for _, row in test_df.iterrows():
        naive_pred = 0.0
        for offset in [1, 2, 3]:
            prior = all_data[
                (all_data["disease"] == row["disease"]) &
                (all_data["week"] == row["week"]) &
                (all_data["year"] == row["year"] - offset) &
                (all_data["outbreak_count"].notna())
            ]
            if not prior.empty:
                naive_pred = float(prior["outbreak_count"].iloc[0])
                break
        predictions.append(naive_pred)

    test_df["naive_pred"] = predictions
    agg_metrics = compute_metrics(
        test_df["outbreak_count"].values,
        np.array(predictions)
    )

    per_disease = {}
    for disease in test_df["disease"].unique():
        ddf = test_df[test_df["disease"] == disease]
        if len(ddf) >= 5:
            per_disease[disease] = compute_metrics(
                ddf["outbreak_count"].values,
                ddf["naive_pred"].values
            )

    pct_imp_mae = None
    pct_imp_rmse = None
    if agg_metrics.get("mae") and agg_metrics["mae"]["value"] is not None:
        pct_imp_mae = -1 # Will be overwritten when XGBoost finishes.
        
    return {"aggregate": agg_metrics, "per_disease": per_disease}


def _get_available_features(df: pd.DataFrame, wanted: List[str]) -> List[str]:
    """Return only those feature columns that actually exist in df."""
    available = [c for c in wanted if c in df.columns]
    missing = [c for c in wanted if c not in df.columns]
    if missing:
        logger.warning(f"Missing feature columns (will be skipped): {missing}")
    return available


def impute_feature_matrix(X: pd.DataFrame) -> pd.DataFrame:
    """
    Fill NaN values in feature matrix using semantically correct defaults.
    Never use 0 as a universal fill — some features have different semantics.
    """
    X = X.copy()
    for col in X.columns:
        if any(col.startswith(p) for p in [
            "outbreak_count_lag", "cases_lag", "deaths_lag",
            "rolling_", "trend_", "consecutive_", "week_over_week"
        ]):
            X[col] = X[col].fillna(0)
        elif col == "z_score_vs_hist":
            X[col] = X[col].fillna(0.0)    # 0 = at historical average
        elif col == "ratio_vs_hist":
            X[col] = X[col].fillna(1.0)    # 1.0 = at historical average
        elif col == "momentum_4":
            X[col] = X[col].fillna(1.0)    # 1.0 = neutral momentum
        else:
            X[col] = X[col].fillna(0)      # safe default for unknowns
    return X


def prepare_xy(
    features_df: pd.DataFrame,
    feature_cols: Optional[List[str]] = None,
    target_col: str = TARGET_COL,
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """
    Prepare feature matrix X and target y from the engineered features DataFrame.
    """
    if feature_cols is None:
        feature_cols = FEATURE_COLS

    feature_cols = _get_available_features(features_df, feature_cols)

    if not feature_cols:
        raise ValueError("No valid feature columns available")
    if target_col not in features_df.columns:
        raise ValueError(f"Target column '{target_col}' not in DataFrame")

    valid_mask = features_df[target_col].notna()
    n_dropped = (~valid_mask).sum()
    if n_dropped > 0:
        logger.info(f"Dropped {n_dropped} rows with NaN target — not zero-filled")
    features_df = features_df[valid_mask].copy()

    X = features_df[feature_cols].copy()
    y = features_df[target_col].copy()
    meta = features_df[["disease", "year", "week"]].copy()

    X = impute_feature_matrix(X)

    return X, y, meta


# ─── Walk-forward cross-validation ────────────────────────────────────────────

def walk_forward_cv(
    features_df: pd.DataFrame,
    cv_folds: int = 5,
    feature_cols: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Perform 5-fold expanding-window walk-forward cross-validation.
    """
    assert "year" in features_df.columns, "DataFrame must have 'year' column"

    base_train_end = 2017  
    results = []

    for fold in range(cv_folds):
        train_end = base_train_end + fold
        val_year = train_end + 1

        if val_year > MAX_YEAR:
            break

        train_mask = features_df["year"] <= train_end
        val_mask = features_df["year"] == val_year

        if train_mask.sum() == 0 or val_mask.sum() == 0:
            logger.warning(f"Fold {fold + 1}: insufficient data, skipping")
            continue

        X_train, y_train, _ = prepare_xy(features_df[train_mask], feature_cols)
        X_val, y_val, val_meta = prepare_xy(features_df[val_mask], feature_cols)

        model = xgb.XGBRegressor(**XGBOOST_PARAMS, early_stopping_rounds=50)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )

        y_pred = model.predict(X_val).clip(0)
        # Assuming hist_mean exists and is in features_df for alert metrics
        hist_means = features_df[val_mask]["hist_mean_same_week"].values if "hist_mean_same_week" in features_df.columns else None
        # But we need exactly the valid ones:
        if "hist_mean_same_week" in features_df.columns:
            valid_val = features_df[val_mask][features_df[val_mask][TARGET_COL].notna()]
            if not valid_val.empty and "hist_mean_same_week" in valid_val.columns:
                hist_means = valid_val["hist_mean_same_week"].values
        
        metrics = compute_metrics(y_val.values, y_pred, hist_means)

        fold_result = {
            "fold": fold + 1,
            "train_years": f"2012–{train_end}",
            "val_year": val_year,
            "mae": metrics.get("mae", {}).get("value"),
            "rmse": metrics.get("rmse", {}).get("value"),
            "mape": metrics.get("mape", {}).get("value"),
            "r2": metrics.get("r2", {}).get("value"),
            "directional_accuracy": metrics.get("directional_accuracy", {}).get("value"),
        }
        results.append(fold_result)
        logger.info(
            f"Fold {fold + 1} (val {val_year}): MAE={fold_result['mae']:.3f}, "
            f"RMSE={fold_result['rmse']:.3f}"
        )

    if results:
        mean_mae = np.mean([r["mae"] for r in results if r["mae"] is not None])
        logger.info(f"Walk-forward CV mean MAE: {mean_mae:.3f}")

    return results


# ─── XGBoost training ─────────────────────────────────────────────────────────

def train_xgboost(
    features_df: pd.DataFrame,
    train_end_year: int = TRAIN_END_YEAR,
    val_year: int = VAL_YEAR,
) -> Tuple[xgb.XGBRegressor, xgb.XGBRegressor, xgb.XGBRegressor, Dict[str, Any]]:
    """
    Train XGBoost regressor (point estimate) plus quantile models (lower/upper bounds).
    """
    assert train_end_year <= MAX_YEAR, f"train_end_year {train_end_year} exceeds {MAX_YEAR}"
    assert val_year <= MAX_YEAR, f"val_year {val_year} exceeds {MAX_YEAR}"

    if features_df.empty:
        raise ValueError("Feature DataFrame is empty — cannot train models")

    # Benchmarks
    naive_baseline = compute_naive_baseline(features_df)

    # ── Split ─────────────────────────────────────────────────────────────────
    train_mask = features_df["year"] <= train_end_year
    val_mask = features_df["year"] == val_year
    test_mask = features_df["year"] >= TEST_START_YEAR

    logger.info(
        f"Data split — Train: {train_mask.sum()}, Val: {val_mask.sum()}, "
        f"Test: {test_mask.sum()}"
    )

    if train_mask.sum() == 0:
        raise ValueError("No training data available")

    X_train, y_train, train_meta = prepare_xy(features_df[train_mask])
    X_val, y_val, val_meta = prepare_xy(features_df[val_mask]) if val_mask.sum() > 0 else (pd.DataFrame(), pd.Series(), pd.DataFrame())
    X_test, y_test, test_meta = prepare_xy(features_df[test_mask]) if test_mask.sum() > 0 else (pd.DataFrame(), pd.Series(), pd.DataFrame())

    eval_set = [(X_val, y_val)] if not X_val.empty else []

    # COVID Weighting
    train_years_series = features_df.loc[
        (features_df["year"] <= train_end_year) & (features_df[TARGET_COL].notna()), "year"
    ]
    sample_weights = np.where(
        train_years_series.isin(COVID_YEARS), COVID_WEIGHT, 1.0
    )

    # Walk-forward CV
    logger.info("Running walk-forward cross-validation...")
    cv_results = walk_forward_cv(features_df)

    # ── Point estimate model ──────────────────────────────────────────────────
    logger.info("Training XGBoost point estimate model...")
    model = xgb.XGBRegressor(**XGBOOST_PARAMS, early_stopping_rounds=50 if eval_set else None)
    model.fit(X_train, y_train, eval_set=eval_set, sample_weight=sample_weights, verbose=False)

    # ── Quantile models (prediction intervals) ───────────────────────────────
    logger.info("Training quantile regression models...")
    lower_params = {**XGBOOST_PARAMS, "objective": "reg:quantileerror", "quantile_alpha": 0.05}
    upper_params = {**XGBOOST_PARAMS, "objective": "reg:quantileerror", "quantile_alpha": 0.95}

    lower_model = xgb.XGBRegressor(**lower_params, early_stopping_rounds=50 if eval_set else None)
    upper_model = xgb.XGBRegressor(**upper_params, early_stopping_rounds=50 if eval_set else None)

    quantile_fallback = False
    try:
        lower_model.fit(X_train, y_train, eval_set=eval_set, sample_weight=sample_weights, verbose=False)
        upper_model.fit(X_train, y_train, eval_set=eval_set, sample_weight=sample_weights, verbose=False)
    except Exception as exc:
        logger.warning(f"Quantile regression objective unsupported by installed XGBoost. Using fallback. Error: {exc}")
        quantile_fallback = True
        lower_model = None
        upper_model = None

    # ── Test evaluation ───────────────────────────────────────────────────────
    test_metrics: Dict[str, Any] = {}
    per_disease_test_metrics = {}
    interval_metrics = {}
    
    if not X_test.empty:
        y_pred_test = model.predict(X_test).clip(0)
        
        hist_means_test = None
        if "hist_mean_same_week" in X_test.columns:
            hist_means_test = X_test["hist_mean_same_week"].values
            
        test_metrics = compute_metrics(y_test.values, y_pred_test, hist_means_test)
        
        # Naive vs XGBoost comparison
        naive_mae = naive_baseline.get("aggregate", {}).get("mae", {}).get("value")
        xgb_mae = test_metrics.get("mae", {}).get("value")
        if naive_mae is not None and xgb_mae is not None and naive_mae > 0:
            imp = ((naive_mae - xgb_mae) / naive_mae) * 100
            logger.info(f"Naive baseline MAE: {naive_mae} | XGBoost MAE: {xgb_mae} | Improvement: {imp:.1f}%")
        
        for disease_name in test_meta["disease"].unique():
            d_mask = test_meta["disease"] == disease_name
            if d_mask.sum() >= 5:
                d_hist = hist_means_test[d_mask] if hist_means_test is not None else None
                per_disease_test_metrics[disease_name] = compute_metrics(
                    y_test[d_mask].values,
                    y_pred_test[d_mask],
                    d_hist
                )

        # Interval Coverage
        if not quantile_fallback:
            y_lower_test = lower_model.predict(X_test).clip(0)
            y_upper_test = upper_model.predict(X_test).clip(0)
            y_lower_test = np.minimum(y_lower_test, y_pred_test)
            y_upper_test = np.maximum(y_upper_test, y_pred_test)

            in_interval = (
                (y_test.values >= y_lower_test) &
                (y_test.values <= y_upper_test)
            ).mean()
            avg_width = float(np.mean(y_upper_test - y_lower_test))

            interval_metrics = {
                "coverage_90pct": round(float(in_interval), 4),
                "avg_band_width": round(avg_width, 2),
                "target_coverage": 0.90,
                "note": "Ideal coverage ~0.90 for 5th–95th percentile bands"
            }

            if in_interval < 0.85:
                logger.warning("Prediction bands are UNDER-COVERING test data")
            if in_interval > 0.97:
                logger.warning("Prediction bands may be TOO WIDE")

    # ── Validation Metrics ────────────────────────────────────────────────────
    val_metrics = {}
    if not X_val.empty:
        y_pred_val = model.predict(X_val).clip(0)
        hm_val = X_val["hist_mean_same_week"].values if "hist_mean_same_week" in X_val.columns else None
        val_metrics = compute_metrics(y_val.values, y_pred_val, hm_val)

    feature_importance = dict(
        zip(X_train.columns.tolist(), model.feature_importances_.tolist())
    )

    metadata: Dict[str, Any] = {
        "model_type": "XGBoost",
        "xgboost_version": xgb.__version__,
        "training_params": {k: str(v) if not isinstance(v, (int, float, bool)) else v
                            for k, v in XGBOOST_PARAMS.items()},
        "train_years": f"2012–{train_end_year}",
        "val_year": val_year,
        "test_years": f"{TEST_START_YEAR}–{MAX_YEAR}",
        "feature_columns": X_train.columns.tolist(),
        "n_features": len(X_train.columns),
        "test_metrics": test_metrics,
        "validation_metrics": val_metrics,
        "naive_baseline": naive_baseline,
        "per_disease_test_metrics": per_disease_test_metrics,
        "walk_forward_cv": cv_results,
        "mean_cv_mae": float(np.mean([r.get("mae") for r in cv_results if r.get("mae") is not None])) if cv_results else None,
        "mean_cv_rmse": float(np.mean([r.get("rmse") for r in cv_results if r.get("rmse") is not None])) if cv_results else None,
        "mean_cv_mape": float(np.mean([r.get("mape") for r in cv_results if r.get("mape") is not None])) if cv_results else None,
        "mean_cv_r2": float(np.mean([r.get("r2") for r in cv_results if r.get("r2") is not None])) if cv_results else None,
        "top_10_features": dict(
            sorted(feature_importance.items(), key=lambda x: -x[1])[:10]
        ),
        "quantile_fallback": quantile_fallback,
        "interval_metrics": interval_metrics,
        "covid_weight_applied": True,
        "covid_year_weight": COVID_WEIGHT,
        "trained_at": datetime.datetime.now().isoformat(),
        "python_version": sys.version,
        "n_training_rows": int(train_mask.sum()),
        "n_validation_rows": int(val_mask.sum()),
        "n_test_rows": int(test_mask.sum()),
    }

    return model, lower_model, upper_model, metadata


# ─── Isolation Forest training ────────────────────────────────────────────────

def train_isolation_forest(
    features_df: pd.DataFrame,
    contamination: float = 0.05,
) -> Tuple[IsolationForest, Dict[str, Any], Dict[str, float]]:
    """
    Train an Isolation Forest anomaly detector.
    Computes limits from training data to avoid test leakage.
    Returns: iforest_model, evaluation_metadata, normalizer_dict
    """
    if features_df.empty:
        raise ValueError("Feature DataFrame is empty")

    feature_cols = _get_available_features(features_df, IFOREST_FEATURE_COLS)
    if not feature_cols:
        raise ValueError("No valid Isolation Forest feature columns available")

    train_mask = features_df["year"] <= TRAIN_END_YEAR
    X_train = impute_feature_matrix(features_df[train_mask][feature_cols])

    logger.info(
        f"Training IsolationForest on {len(X_train)} samples "
        f"(contamination={contamination})"
    )

    iforest = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=42,
        n_jobs=-1,
    )
    iforest.fit(X_train)

    train_scores = iforest.decision_function(X_train)
    score_min = float(train_scores.min())
    score_max = float(train_scores.max())
    normalizer_dict = {"score_min": score_min, "score_max": score_max}
    
    evaluation: Dict[str, Any] = {"contamination": contamination, "n_features": len(feature_cols)}

    test_mask = features_df["year"] >= TEST_START_YEAR
    test_df = features_df[test_mask].copy()

    if not test_df.empty and "hist_mean_same_week" in test_df.columns and "outbreak_count" in test_df.columns:
        X_test = impute_feature_matrix(test_df[feature_cols])
        predicted_anomaly = iforest.predict(X_test) == -1
        genuine_outbreak = (test_df["outbreak_count"] > 2 * test_df["hist_mean_same_week"].fillna(0))

        tp = (genuine_outbreak & predicted_anomaly).sum()
        fp = (~genuine_outbreak & predicted_anomaly).sum()
        fn = (genuine_outbreak & ~predicted_anomaly).sum()

        precision = tp / (tp + fp + 1e-9)
        recall = tp / (tp + fn + 1e-9)
        f1 = 2 * precision * recall / (precision + recall + 1e-9)

        evaluation.update({
            "test_precision": round(float(precision), 4),
            "test_recall": round(float(recall), 4),
            "test_f1": round(float(f1), 4),
            "true_positives": int(tp),
            "false_positives": int(fp),
            "false_negatives": int(fn),
        })

    return iforest, evaluation, normalizer_dict

def compute_anomaly_score(model: IsolationForest, X: pd.DataFrame, normalizer_dict: dict) -> np.ndarray:
    scores = model.decision_function(X)
    clipped = np.clip(scores, normalizer_dict["score_min"], normalizer_dict["score_max"])
    s_min = normalizer_dict["score_min"]
    s_max = normalizer_dict["score_max"]
    return 1.0 - (clipped - s_min) / (s_max - s_min + 1e-9)


# ─── Save and load helpers ────────────────────────────────────────────────────

def save_models(
    xgb_model: xgb.XGBRegressor,
    lower_model: Optional[xgb.XGBRegressor],
    upper_model: Optional[xgb.XGBRegressor],
    iforest_model: IsolationForest,
    disease_encoder: dict,
    anomaly_normalizer: dict,
    metadata: Dict[str, Any],
) -> None:
    os.makedirs(MODELS_DIR, exist_ok=True)
    try:
        joblib.dump(xgb_model, os.path.join(MODELS_DIR, "xgb_model.pkl"))
        if lower_model: joblib.dump(lower_model, os.path.join(MODELS_DIR, "xgb_lower.pkl"))
        if upper_model: joblib.dump(upper_model, os.path.join(MODELS_DIR, "xgb_upper.pkl"))
        joblib.dump(iforest_model, os.path.join(MODELS_DIR, "iforest_model.pkl"))

        with open(os.path.join(MODELS_DIR, "disease_encoder.json"), "w") as f:
            json.dump(disease_encoder, f, indent=2)

        with open(os.path.join(MODELS_DIR, "anomaly_normalizer.json"), "w") as f:
            json.dump(anomaly_normalizer, f, indent=2)

        with open(os.path.join(MODELS_DIR, "model_metadata.json"), "w") as f:
            json.dump(metadata, f, indent=2, default=str)

        logger.info(f"Models saved to {MODELS_DIR}/")
    except Exception as exc:
        logger.error(f"Failed to save models: {exc}")
        raise


def load_models() -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    model_files = {
        "xgb": os.path.join(MODELS_DIR, "xgb_model.pkl"),
        "lower": os.path.join(MODELS_DIR, "xgb_lower.pkl"),
        "upper": os.path.join(MODELS_DIR, "xgb_upper.pkl"),
        "iforest": os.path.join(MODELS_DIR, "iforest_model.pkl"),
    }
    
    for key, path in model_files.items():
        try:
            if os.path.exists(path):
                result[key] = joblib.load(path)
        except Exception as exc:
            logger.error(f"Failed to load {path}: {exc}")

    try:
        env_path = os.path.join(MODELS_DIR, "disease_encoder.json")
        if os.path.exists(env_path):
            with open(env_path) as f:
                result["disease_encoder"] = json.load(f)
    except Exception as exc:
        logger.error(f"Failed to load disease_encoder: {exc}")
        
    try:
        norm_path = os.path.join(MODELS_DIR, "anomaly_normalizer.json")
        if os.path.exists(norm_path):
            with open(norm_path) as f:
                result["anomaly_normalizer"] = json.load(f)
    except Exception as exc:
        logger.error(f"Failed to load anomaly_normalizer: {exc}")

    metadata_path = os.path.join(MODELS_DIR, "model_metadata.json")
    if os.path.exists(metadata_path):
        try:
            with open(metadata_path) as f:
                result["metadata"] = json.load(f)
        except Exception as exc:
            logger.error(f"Failed to load metadata: {exc}")

    return result


# ─── Full training pipeline ───────────────────────────────────────────────────

def run_training_pipeline(
    features_path: str = os.path.join("data", "processed", "features.csv"),
) -> Dict[str, Any]:
    """End-to-end model training pipeline."""
    if not os.path.exists(features_path):
        raise FileNotFoundError(f"Features file not found: {features_path}.")

    logger.info(f"Loading features from {features_path}...")
    features_df = pd.read_csv(features_path)

    if features_df.empty:
        raise ValueError("Features DataFrame is empty")

    features_df = features_df[features_df["year"] <= MAX_YEAR].copy()

    features_df, included_diseases, excluded_diseases = filter_diseases_by_minimum_events(features_df, min_events=100)
    features_df, disease_encoder = encode_diseases(features_df)

    logger.info("Training XGBoost models...")
    xgb_model, lower_model, upper_model, xgb_metadata = train_xgboost(features_df)

    logger.info("Training Isolation Forest...")
    iforest_model, iforest_eval, anomaly_normalizer = train_isolation_forest(features_df)

    # Historical Predictions Generation
    feature_cols = _get_available_features(features_df, FEATURE_COLS)
    X_all = impute_feature_matrix(features_df[feature_cols])
    
    hist_out = features_df.copy()
    hist_out["xgb_predicted"] = xgb_model.predict(X_all).clip(0)
    
    if lower_model and upper_model:
        hist_out["xgb_lower"] = lower_model.predict(X_all).clip(0)
        hist_out["xgb_upper"] = upper_model.predict(X_all).clip(0)
    else:
        hist_out["xgb_lower"] = hist_out["xgb_predicted"] * 0.65
        hist_out["xgb_upper"] = hist_out["xgb_predicted"] * 1.35
        
    X_iforest_all = impute_feature_matrix(features_df[_get_available_features(features_df, IFOREST_FEATURE_COLS)])
    hist_out["anomaly_score"] = compute_anomaly_score(iforest_model, X_iforest_all, anomaly_normalizer)
    hist_out["is_anomaly"] = (iforest_model.predict(X_iforest_all) == -1).astype(int)
    
    output_cols = [
        "disease", "year", "week", "outbreak_count",
        "xgb_predicted", "xgb_lower", "xgb_upper",
        "anomaly_score", "is_anomaly"
    ]
    os.makedirs(os.path.join("data", "processed"), exist_ok=True)
    hist_pred_path = os.path.join("data", "processed", "historical_predictions.csv")
    hist_out[output_cols].to_csv(hist_pred_path, index=False)
    logger.info(f"Historical predictions saved -> {hist_pred_path}")

    full_metadata = {
        **xgb_metadata,
        "isolation_forest": {
            "n_estimators": 200,
            "contamination": 0.05,
            **iforest_eval,
        },
        "modelled_diseases": included_diseases,
        "excluded_rare_diseases": excluded_diseases,
    }

    save_models(xgb_model, lower_model, upper_model, iforest_model, disease_encoder, anomaly_normalizer, full_metadata)
    
    print_model_report_card(full_metadata)
    logger.info("Training pipeline completed successfully!")
    return full_metadata


# ─── Prediction helpers ───────────────────────────────────────────────────────

def advance_week(current_week: int, current_year: int) -> Tuple[int, int]:
    next_week = current_week + 1
    next_year = current_year
    if next_week > 52:
        next_week = 1
        next_year += 1
    return next_week, next_year


def predict_next_n_weeks(
    features_df: pd.DataFrame,
    disease: str,
    n_weeks: int = 4,
    models: Optional[Dict[str, Any]] = None,
    state: str = "All India"
) -> pd.DataFrame:
    """
    Generate predictions for the next N weeks for a given disease using recursive iterated steps.
    """
    assert n_weeks >= 1 and n_weeks <= 4, "Forecast horizon must be between 1–4 weeks"

    if models is None:
        models = load_models()

    xgb_model = models.get("xgb")
    lower_model = models.get("lower")
    upper_model = models.get("upper")
    encoder = models.get("disease_encoder")

    if xgb_model is None:
        logger.warning("XGBoost model not loaded")
        return pd.DataFrame()

    mask = features_df["disease"] == disease
    if "state" in features_df.columns and state != "All India":
        mask = mask & (features_df["state"] == state)
        
    disease_df = features_df[mask].copy()
    if disease_df.empty:
        logger.warning(f"No data for disease: {disease}")
        return pd.DataFrame()

    disease_df = disease_df.sort_values(["year", "week"])
    
    # Store hist mean constraints
    hist_mean_same_week_dict = dict(zip(disease_df["week"], disease_df["hist_mean_same_week"]))
    hist_std_same_week_dict = dict(zip(disease_df["week"], disease_df["hist_std_same_week"]))

    latest_row = disease_df.iloc[-1].copy()
    current_week = int(latest_row["week"])
    current_year = int(latest_row["year"])
    
    recent_history = disease_df["outbreak_count"].dropna().tolist()[-12:]
    if len(recent_history) < 12:
        recent_history = [0]*(12 - len(recent_history)) + recent_history

    feature_cols = _get_available_features(features_df, FEATURE_COLS)
    current_features = disease_df[feature_cols].copy().iloc[[-1]]
    current_features = impute_feature_matrix(current_features)
    
    if "disease_encoded" in feature_cols and encoder:
        current_features["disease_encoded"] = encoder.get(disease, -1)

    results = []
    
    for step in range(1, n_weeks + 1):
        # 1. Predict
        predicted = float(xgb_model.predict(current_features)[0])
        predicted = np.clip(predicted, 0, None)
        
        lower = float(lower_model.predict(current_features)[0]) if lower_model else predicted * 0.65
        upper = float(upper_model.predict(current_features)[0]) if upper_model else predicted * 1.35
        
        lower = np.clip(lower, 0, predicted)
        upper = np.clip(upper, predicted, None)

        next_w, next_y = advance_week(current_week, current_year)
        if next_y > MAX_YEAR:
            break

        results.append({
            "forecast_step": step,
            "year": next_y,
            "week": next_w,
            "predicted": round(predicted, 2),
            "lower": round(lower, 2),
            "upper": round(upper, 2),
            "disease": disease,
            "state": state
        })

        # 2. Update buffer
        recent_history.append(predicted)
        if len(recent_history) > 12:
            recent_history.pop(0)

        current_week, current_year = next_w, next_y

        # 3. Setup next features
        if step < n_weeks:
            for i in range(4, 0, -1):
                col = f"outbreak_count_lag_{i}"
                if col in feature_cols and len(recent_history) >= i:
                    current_features.loc[current_features.index[0], col] = recent_history[-i]
                    
            r4 = recent_history[-4:] if len(recent_history) >= 4 else recent_history
            r8 = recent_history[-8:] if len(recent_history) >= 8 else recent_history
            r12 = recent_history
            
            if "rolling_mean_4" in feature_cols: current_features.loc[current_features.index[0], "rolling_mean_4"] = np.mean(r4)
            if "rolling_std_4" in feature_cols: current_features.loc[current_features.index[0], "rolling_std_4"] = np.std(r4)
            if "rolling_max_4" in feature_cols: current_features.loc[current_features.index[0], "rolling_max_4"] = np.max(r4)
            if "rolling_min_4" in feature_cols: current_features.loc[current_features.index[0], "rolling_min_4"] = np.min(r4)
            if "rolling_sum_4" in feature_cols: current_features.loc[current_features.index[0], "rolling_sum_4"] = np.sum(r4)
            
            if "rolling_mean_8" in feature_cols: current_features.loc[current_features.index[0], "rolling_mean_8"] = np.mean(r8)
            if "rolling_std_8" in feature_cols: current_features.loc[current_features.index[0], "rolling_std_8"] = np.std(r8)
            if "rolling_mean_12" in feature_cols: current_features.loc[current_features.index[0], "rolling_mean_12"] = np.mean(r12)
            
            if "trend_slope_4" in feature_cols and len(r4) == 4:
                x4 = np.array([0,1,2,3])
                slope4, _ = np.polyfit(x4, r4, 1)
                current_features.loc[current_features.index[0], "trend_slope_4"] = slope4
                
            if "trend_slope_8" in feature_cols and len(r8) == 8:
                x8 = np.arange(8)
                slope8, _ = np.polyfit(x8, r8, 1)
                current_features.loc[current_features.index[0], "trend_slope_8"] = slope8
                
            if "week_over_week_change" in feature_cols and len(recent_history) >= 2:
                lag1 = recent_history[-1]
                lag2 = recent_history[-2]
                current_features.loc[current_features.index[0], "week_over_week_change"] = (lag1 - lag2) / (lag2 + 1e-9)
                
            if "momentum_4" in feature_cols:
                rm4 = np.mean(r4)
                rm8 = np.mean(r8) if len(r8) > 0 else rm4
                current_features.loc[current_features.index[0], "momentum_4"] = rm4 / (rm8 + 0.001)

            h_mean = hist_mean_same_week_dict.get(current_week, np.mean(recent_history))
            h_std = hist_std_same_week_dict.get(current_week, np.std(recent_history) + 1e-9)
            
            if "z_score_vs_hist" in feature_cols:
                current_features.loc[current_features.index[0], "z_score_vs_hist"] = (recent_history[-1] - h_mean) / (h_std + 1e-9)
            if "ratio_vs_hist" in feature_cols:
                current_features.loc[current_features.index[0], "ratio_vs_hist"] = recent_history[-1] / (h_mean + 1e-9)
                
            if "week_sin" in feature_cols: current_features.loc[current_features.index[0], "week_sin"] = np.sin(2 * np.pi * current_week / 52)
            if "week_cos" in feature_cols: current_features.loc[current_features.index[0], "week_cos"] = np.cos(2 * np.pi * current_week / 52)
            
            month = min(12, max(1, round((current_week / 52.0) * 12) + 1))
            if "month" in feature_cols: current_features.loc[current_features.index[0], "month"] = month
            if "quarter" in feature_cols: current_features.loc[current_features.index[0], "quarter"] = np.ceil(month / 3)
            
            if "is_monsoon" in feature_cols: current_features.loc[current_features.index[0], "is_monsoon"] = 1.0 if 22 <= current_week <= 38 else 0.0
            if "is_post_monsoon" in feature_cols: current_features.loc[current_features.index[0], "is_post_monsoon"] = 1.0 if 39 <= current_week <= 47 else 0.0

    return pd.DataFrame(results)


# ─── CLI entry point ──────────────────────────────────────────────────────────

def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description="Train ML models for IDSP outbreak prediction")
    parser.add_argument(
        "--features", "-f", type=str, default=os.path.join("data", "processed", "features.csv"),
        help="Path to features CSV",
    )
    args = parser.parse_args()

    try:
        run_training_pipeline(args.features)
        return 0
    except Exception as exc:
        logger.error(f"Training pipeline failed: {exc}")
        import traceback
        logger.error(traceback.format_exc())
        return 1

if __name__ == "__main__":
    sys.exit(main())
