"""
SHAP-based Explainability for IDSP Outbreak Predictions

Provides three layers of explanation:
  1. Local (per-prediction) SHAP values → plain English sentences
  2. Global feature importance ranking (TreeExplainer mean absolute SHAP)
  3. Summary plots data prepared for Streamlit/Plotly rendering

Design principle: Every alert must come with an explanation.
A public health officer needs to know WHY the model is raising an alarm —
not just THAT it is alarming.
"""

import logging
from typing import Dict, List, Optional, Any, Tuple

import numpy as np
import pandas as pd

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    logging.getLogger(__name__).warning(
        "shap library not installed — explainability features disabled"
    )

logger = logging.getLogger(__name__)

# ─── Feature → human-readable description map ─────────────────────────────────
FEATURE_DESCRIPTIONS: Dict[str, str] = {
    # Lag features
    "outbreak_count_lag_1": "Last week's outbreak count",
    "outbreak_count_lag_2": "2 weeks ago outbreak count",
    "outbreak_count_lag_3": "3 weeks ago outbreak count",
    "outbreak_count_lag_4": "4 weeks ago outbreak count",
    "outbreak_count_lag_8": "8 weeks ago outbreak count",
    "outbreak_count_lag_12": "12 weeks ago outbreak count",
    "outbreak_count_lag_52": "Same week last year",
    "cases_lag_1": "Last week's total cases",
    "cases_lag_4": "4 weeks ago total cases",
    "deaths_lag_1": "Last week's deaths",
    "deaths_lag_4": "4 weeks ago deaths",
    # Rolling statistics
    "rolling_mean_4":  "4-week rolling average outbreaks",
    "rolling_std_4":   "4-week outbreak variability",
    "rolling_max_4":   "Peak outbreaks in last 4 weeks",
    "rolling_min_4":   "Minimum outbreaks in last 4 weeks",
    "rolling_sum_4":   "Total outbreaks in last 4 weeks",
    "rolling_mean_8":  "8-week rolling average outbreaks",
    "rolling_std_8":   "8-week outbreak variability",
    "rolling_mean_12": "12-week rolling average outbreaks",
    # Trend
    "trend_slope_4":         "Short-term trend (4-week slope)",
    "trend_slope_8":         "Medium-term trend (8-week slope)",
    "week_over_week_change": "Week-over-week percentage change",
    "momentum_4":            "4-week momentum vs. 8-week average",
    # Historical baseline
    "hist_mean_same_week":  "Historical average for this calendar week",
    "hist_std_same_week":   "Historical variability for this week",
    "hist_max_same_week":   "Historical maximum for this week",
    "z_score_vs_hist":      "Standard deviations above historical mean",
    "ratio_vs_hist":        "Ratio vs. historical same-week average",
    # Temporal
    "week_sin":             "Seasonal position (cyclic sine)",
    "week_cos":             "Seasonal position (cyclic cosine)",
    "month":                "Calendar month",
    "quarter":              "Calendar quarter",
    "is_monsoon":           "Monsoon season flag (weeks 22–38)",
    "is_post_monsoon":      "Post-monsoon season flag (weeks 39–47)",
    "years_from_start":     "Years since 2012 (trend baseline)",
    # Alert support
    "consecutive_rising_weeks": "How many consecutive weeks rising",
}


def compute_shap_values(
    model,  # xgb.XGBRegressor
    X: pd.DataFrame,
    feature_names: Optional[List[str]] = None,
) -> Tuple[Optional[np.ndarray], Optional["shap.Explanation"]]:
    """
    Compute SHAP values for the given feature matrix X using TreeExplainer.

    Args:
        model: Trained XGBRegressor
        X: Feature matrix (rows = samples, cols = features)
        feature_names: Optional list of feature names (defaults to X.columns)

    Returns:
        (shap_values_array, shap_Explanation_object)
        Returns (None, None) if SHAP is unavailable or computation fails.
    """
    if not SHAP_AVAILABLE:
        logger.warning("SHAP not available — returning None")
        return None, None

    if model is None:
        logger.warning("Model is None — cannot compute SHAP values")
        return None, None

    if X is None or X.empty:
        logger.warning("Empty feature matrix — cannot compute SHAP values")
        return None, None

    if feature_names is None:
        feature_names = X.columns.tolist()

    try:
        explainer = shap.TreeExplainer(model)
        explanation = explainer(X)
        shap_values = explanation.values

        logger.info(f"SHAP values computed for {len(X)} samples, {shap_values.shape[1]} features")
        return shap_values, explanation

    except Exception as exc:
        logger.error(f"SHAP computation failed: {exc}")
        return None, None


def shap_to_plain_english(
    feature_name: str,
    shap_value: float,
    feature_value: float,
) -> str:
    """
    Convert a single SHAP value to a human-readable explanation sentence.

    The sentence describes WHAT the feature value is and HOW it affects the
    prediction (positively or negatively, by how much).

    Args:
        feature_name: Machine-readable feature name (e.g. "cases_lag_1")
        shap_value: SHAP contribution to prediction (positive = pushes up)
        feature_value: Actual value of the feature for this sample

    Returns:
        Plain English explanation string
    """
    description: str = FEATURE_DESCRIPTIONS.get(feature_name, feature_name.replace("_", " ").title())
    direction: str = "pushing prediction higher" if shap_value > 0 else "pulling prediction lower"
    magnitude: str

    abs_sv = abs(shap_value)
    if abs_sv >= 5.0:
        magnitude = "strongly"
    elif abs_sv >= 2.0:
        magnitude = "moderately"
    elif abs_sv >= 0.5:
        magnitude = "slightly"
    else:
        magnitude = "minimally"

    # Feature-specific phrasing
    if feature_name == "outbreak_count_lag_1":
        return (
            f"Last week had {feature_value:.0f} outbreaks, "
            f"{magnitude} {direction} (SHAP: {shap_value:+.2f})"
        )
    elif feature_name == "z_score_vs_hist":
        return (
            f"Last week was {feature_value:.1f} standard deviations above the "
            f"historical mean for this week, {magnitude} {direction} "
            f"(SHAP: {shap_value:+.2f})"
        )
    elif feature_name == "is_monsoon" and feature_value == 1:
        return (
            f"This is monsoon season (a historically high-risk period), "
            f"{magnitude} {direction} (SHAP: {shap_value:+.2f})"
        )
    elif feature_name == "consecutive_rising_weeks":
        return (
            f"Outbreaks have been rising for {feature_value:.0f} consecutive weeks, "
            f"{magnitude} {direction} (SHAP: {shap_value:+.2f})"
        )
    elif feature_name == "outbreak_count_lag_52":
        return (
            f"The same week last year had {feature_value:.0f} outbreaks, "
            f"{magnitude} {direction} (SHAP: {shap_value:+.2f})"
        )
    elif feature_name == "ratio_vs_hist":
        return (
            f"Current level is {feature_value:.1f}× the historical average, "
            f"{magnitude} {direction} (SHAP: {shap_value:+.2f})"
        )
    elif feature_name == "trend_slope_4":
        trend_word = "rising" if feature_value > 0 else "falling"
        return (
            f"The 4-week trend is {trend_word} (slope: {feature_value:.2f}), "
            f"{magnitude} {direction} (SHAP: {shap_value:+.2f})"
        )
    else:
        return (
            f"{description}: {feature_value:.2f} — "
            f"{magnitude} {direction} (SHAP: {shap_value:+.2f})"
        )


def get_global_feature_importance(
    model,
    feature_names: List[str],
) -> pd.DataFrame:
    """
    Get global feature importance from a trained XGBoost model.

    Uses the model's built-in feature_importances_ (weight-based) as a fast
    alternative to computing mean |SHAP| over all training samples.

    Args:
        model: Trained XGBRegressor
        feature_names: List of feature names in the same order as model was trained

    Returns:
        DataFrame with columns: feature_name, importance, description, rank
        Sorted by importance descending.
    """
    if model is None:
        logger.warning("Model is None — cannot compute feature importance")
        return pd.DataFrame()

    try:
        importances = model.feature_importances_
    except AttributeError:
        logger.error("Model has no feature_importances_ attribute")
        return pd.DataFrame()

    if len(importances) != len(feature_names):
        logger.warning(
            f"Mismatch: {len(importances)} importances vs {len(feature_names)} feature names. "
            "Truncating to shorter length."
        )
        min_len = min(len(importances), len(feature_names))
        importances = importances[:min_len]
        feature_names = feature_names[:min_len]

    df = pd.DataFrame({
        "feature_name": feature_names,
        "importance": importances,
    })
    df["description"] = df["feature_name"].map(FEATURE_DESCRIPTIONS).fillna(
        df["feature_name"].str.replace("_", " ").str.title()
    )
    df = df.sort_values("importance", ascending=False).reset_index(drop=True)
    df["rank"] = df.index + 1

    return df


def get_local_explanation(
    model,
    X_row: pd.DataFrame,
    feature_names: Optional[List[str]] = None,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """
    Get a local SHAP explanation for a single prediction row.

    Args:
        model: Trained XGBRegressor
        X_row: Single-row feature DataFrame (the sample to explain)
        feature_names: Feature names (defaults to X_row.columns)
        top_k: Number of top features to return

    Returns:
        List of dicts with keys: feature, value, shap_value, description
        Sorted by abs(shap_value) descending.
    """
    if feature_names is None:
        feature_names = X_row.columns.tolist()

    shap_values, explanation = compute_shap_values(model, X_row, feature_names)

    if shap_values is None:
        # Fallback: use model's built-in importance as proxy
        importance_df = get_global_feature_importance(model, feature_names)
        return [
            {
                "feature": row["feature_name"],
                "value": float(X_row[row["feature_name"]].iloc[0]) if row["feature_name"] in X_row.columns else 0.0,
                "shap_value": float(row["importance"]),
                "description": shap_to_plain_english(
                    row["feature_name"],
                    float(row["importance"]),
                    float(X_row[row["feature_name"]].iloc[0]) if row["feature_name"] in X_row.columns else 0.0,
                ),
            }
            for _, row in importance_df.head(top_k).iterrows()
        ]

    # SHAP available
    shap_vals_row = shap_values[0]  # shape: (n_features,)

    results = []
    for i, feat in enumerate(feature_names):
        if i < len(shap_vals_row):
            sv = float(shap_vals_row[i])
            fv = float(X_row[feat].iloc[0]) if feat in X_row.columns else 0.0
            results.append({
                "feature": feat,
                "value": fv,
                "shap_value": sv,
                "description": shap_to_plain_english(feat, sv, fv),
            })

    # Sort by absolute SHAP value, descending
    results.sort(key=lambda x: -abs(x["shap_value"]))
    return results[:top_k]


def compute_shap_summary_df(
    model,
    X: pd.DataFrame,
    feature_names: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Compute mean absolute SHAP values across all samples for a summary plot.

    Args:
        model: Trained XGBRegressor
        X: Feature matrix
        feature_names: Feature names

    Returns:
        DataFrame with columns: feature_name, mean_abs_shap, description
        Ready for use in bar charts.
    """
    if feature_names is None:
        feature_names = X.columns.tolist()

    shap_values, _ = compute_shap_values(model, X, feature_names)

    if shap_values is None:
        # Fall back to built-in importance
        return get_global_feature_importance(model, feature_names).rename(
            columns={"importance": "mean_abs_shap"}
        )

    mean_abs_shap = np.abs(shap_values).mean(axis=0)

    df = pd.DataFrame({
        "feature_name": feature_names,
        "mean_abs_shap": mean_abs_shap,
    })
    df["description"] = df["feature_name"].map(FEATURE_DESCRIPTIONS).fillna(
        df["feature_name"].str.replace("_", " ").str.title()
    )
    df = df.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    return df
