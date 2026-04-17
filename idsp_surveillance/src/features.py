"""
Feature Engineering for IDSP Outbreak Data

This module builds the feature matrix from idsp_clean.csv for use in ML models.
All features are engineered with strict data leakage prevention —
only past data (via shift()) is used to avoid peeking at future values.

Feature groups:
  1. Temporal identity (week, month, season flags — no leakage risk)
  2. Lag features (past 1–52 weeks using shift())
  3. Rolling statistics (backward windows only)
  4. Trend features (slope, momentum)
  5. Historical baseline (same-week mean/std across past training years)

Output: data/processed/features.csv
"""

import os
import json
import logging
import argparse
from typing import List, Optional, Tuple
import math

import numpy as np
import pandas as pd
from scipy import stats

# Set global random seed for reproducibility
np.random.seed(42)

# ─── Logging setup ────────────────────────────────────────────────────────────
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
MAX_YEAR: int = 2025          # Never process 2026+
MIN_YEAR: int = 2012          # First year of IDSP data used
MONSOON_WEEKS: Tuple[int, int] = (22, 38)     # Weeks 22–38 (roughly June–Sep)
POST_MONSOON_WEEKS: Tuple[int, int] = (39, 47) # Weeks 39–47 (Oct–Nov)

# Minimum events a disease must have (across all years) to be modeled
MIN_EVENTS_FOR_MODELING: int = 100

# Lag windows to compute (in weeks)
LAG_WINDOWS: List[int] = [1, 2, 3, 4, 8, 12, 52]

# Rolling windows to compute (in weeks)
ROLLING_WINDOWS: List[int] = [4, 8, 12]


# ─── Helper: compute rolling slope ────────────────────────────────────────────

def _slope_of_series(series: pd.Series) -> float:
    """
    Compute the linear regression slope over a short series.

    Returns 0.0 if insufficient data.
    """
    arr = series.dropna().values
    if len(arr) < 2:
        return 0.0
    x = np.arange(len(arr), dtype=float)
    slope, *_ = stats.linregress(x, arr.astype(float))
    return float(slope)


# ─── Core feature engineering ─────────────────────────────────────────────────

def build_national_weekly_series(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate cleaned data to national-level weekly outbreak counts per disease.

    Aggregation:
      - outbreak_count  : number of distinct outbreak events in that (year, week, disease)
      - total_cases     : sum of cases
      - total_deaths    : sum of deaths

    Args:
        df: Cleaned IDSP DataFrame (idsp_clean.csv)

    Returns:
        Wide-format DataFrame: one row per (disease, year, week)
    """
    assert df is not None and not df.empty, "Input DataFrame is empty"

    # Identify the normalised disease column
    disease_col = "disease_normalized" if "disease_normalized" in df.columns else "disease"
    cases_col = "cases_clean" if "cases_clean" in df.columns else "cases"
    deaths_col = "deaths_clean" if "deaths_clean" in df.columns else "deaths"

    agg = (
        df.groupby(["year", "week", disease_col], as_index=False)
        .agg(
            outbreak_count=(disease_col, "count"),
            total_cases=(cases_col, "sum"),
            total_deaths=(deaths_col, "sum"),
        )
        .rename(columns={disease_col: "disease"})
    )

    # Drop years outside allowed range
    agg = agg[(agg["year"] >= MIN_YEAR) & (agg["year"] <= MAX_YEAR)].copy()

    logger.info(
        f"National weekly series: {len(agg)} rows, "
        f"{agg['disease'].nunique()} diseases, "
        f"years {agg['year'].min()}–{agg['year'].max()}"
    )
    return agg


def build_state_weekly_series(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate to state-level weekly series (secondary, for UI drill-down).

    Args:
        df: Cleaned IDSP DataFrame

    Returns:
        DataFrame: one row per (state, disease, year, week)
    """
    assert df is not None and not df.empty, "Input DataFrame is empty"

    disease_col = "disease_normalized" if "disease_normalized" in df.columns else "disease"
    state_col = "state_normalized" if "state_normalized" in df.columns else "state"
    cases_col = "cases_clean" if "cases_clean" in df.columns else "cases"
    deaths_col = "deaths_clean" if "deaths_clean" in df.columns else "deaths"

    agg = (
        df.groupby(["year", "week", state_col, disease_col], as_index=False)
        .agg(
            outbreak_count=(disease_col, "count"),
            total_cases=(cases_col, "sum"),
            total_deaths=(deaths_col, "sum"),
        )
        .rename(columns={disease_col: "disease", state_col: "state"})
    )

    agg = agg[(agg["year"] >= MIN_YEAR) & (agg["year"] <= MAX_YEAR)].copy()
    logger.info(f"State weekly series: {len(agg)} rows")
    return agg


def build_complete_index(series_df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure every (disease, year, week) combination is present.

    Missing weeks are filled with 0 outbreak counts (not NaN) — these are
    genuine zero-outbreak weeks, distinct from failed-download NaN rows.

    Args:
        series_df: National weekly aggregation

    Returns:
        Complete-index DataFrame with zeros for missing weeks
    """
    if series_df.empty:
        return series_df

    diseases = series_df["disease"].unique()
    years = range(int(series_df["year"].min()), int(series_df["year"].max()) + 1)
    weeks = range(1, 53)  # weeks 1–52 (or 53 for leap years, handled below)

    full_idx = pd.MultiIndex.from_product(
        [diseases, years, weeks], names=["disease", "year", "week"]
    )
    full_df = pd.DataFrame(index=full_idx).reset_index()

    merged = full_df.merge(
        series_df, on=["disease", "year", "week"], how="left"
    )

    # Fill genuine zero weeks (not failed downloads)
    for col in ["outbreak_count", "total_cases", "total_deaths"]:
        if col in merged.columns:
            merged[col] = merged[col].fillna(0)

    logger.info(f"After completing index: {len(merged)} rows")
    return merged


# ─── Temporal identity features ───────────────────────────────────────────────

def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add time-based identity features. These carry zero leakage risk because
    they describe WHEN we are, not WHAT HAPPENED in the past.

    Features added:
      - week_sin, week_cos     : cyclic encoding of week (53-week period)
      - month                  : approximate month from week (1–12)
      - quarter                : calendar quarter
      - is_monsoon             : 1 if week in [22, 38]
      - is_post_monsoon        : 1 if week in [39, 47]
      - years_from_start       : year - 2012 (linear trend proxy)
    """
    assert "year" in df.columns and "week" in df.columns

    df = df.copy()
    df["week_sin"] = np.sin(2 * math.pi * df["week"] / 52)
    df["week_cos"] = np.cos(2 * math.pi * df["week"] / 52)

    # Approximate month from week (week 1 ≈ January, week 13 ≈ April, etc.)
    df["month"] = ((df["week"] - 1) // 4 + 1).clip(1, 12)
    df["quarter"] = ((df["month"] - 1) // 3 + 1)

    df["is_monsoon"] = (
        (df["week"] >= MONSOON_WEEKS[0]) & (df["week"] <= MONSOON_WEEKS[1])
    ).astype(int)
    df["is_post_monsoon"] = (
        (df["week"] >= POST_MONSOON_WEEKS[0]) & (df["week"] <= POST_MONSOON_WEEKS[1])
    ).astype(int)

    df["years_from_start"] = df["year"] - MIN_YEAR

    return df


# ─── Lag features (no leakage — all via shift()) ──────────────────────────────

def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add lag features for outbreak_count (and cases/deaths).

    CRITICAL: Uses shift(N) within each disease group, so lag_1 at time T
    equals the value at time T-1.  No future information ever leaks.

    Features added:
      - cases_lag_1 … cases_lag_4, cases_lag_8, cases_lag_12, cases_lag_52
      - deaths_lag_1, deaths_lag_4
      - outbreak_count_lag_1 … lag_4, lag_8, lag_12, lag_52
    """
    df = df.copy().sort_values(["disease", "year", "week"])

    for lag in LAG_WINDOWS:
        col_count = f"outbreak_count_lag_{lag}"
        col_cases = f"cases_lag_{lag}"
        df[col_count] = df.groupby("disease")["outbreak_count"].shift(lag)
        df[col_cases] = df.groupby("disease")["total_cases"].shift(lag)

    # Deaths lags
    df["deaths_lag_1"] = df.groupby("disease")["total_deaths"].shift(1)
    df["deaths_lag_4"] = df.groupby("disease")["total_deaths"].shift(4)

    return df


# ─── Rolling statistics (backward-only) ────────────────────────────────────────

def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add rolling window statistics computed over PAST data only.

    Uses shift(1) before rolling to ensure the current week is never included
    in the window (closed='left' equivalent via explicit shift).

    Features added (per window size W in [4, 8, 12]):
      - rolling_mean_W, rolling_std_W, rolling_max_W, rolling_min_W, rolling_sum_W
    """
    df = df.copy().sort_values(["disease", "year", "week"])

    for window in ROLLING_WINDOWS:
        # Shift by 1 first so current row is not included
        shifted = df.groupby("disease")["outbreak_count"].shift(1)

        df[f"rolling_mean_{window}"] = (
            shifted.groupby(df["disease"]).transform(
                lambda x: x.rolling(window, min_periods=1).mean()
            )
        )
        df[f"rolling_std_{window}"] = (
            shifted.groupby(df["disease"]).transform(
                lambda x: x.rolling(window, min_periods=1).std().fillna(0)
            )
        )
        df[f"rolling_max_{window}"] = (
            shifted.groupby(df["disease"]).transform(
                lambda x: x.rolling(window, min_periods=1).max()
            )
        )
        df[f"rolling_min_{window}"] = (
            shifted.groupby(df["disease"]).transform(
                lambda x: x.rolling(window, min_periods=1).min()
            )
        )
        df[f"rolling_sum_{window}"] = (
            shifted.groupby(df["disease"]).transform(
                lambda x: x.rolling(window, min_periods=1).sum()
            )
        )

    return df


# ─── Trend features ────────────────────────────────────────────────────────────

def add_trend_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add trend and momentum features.

    Features added:
      - trend_slope_4     : OLS slope over cases_lag_1 … cases_lag_4
      - trend_slope_8     : OLS slope over past 8 lag values
      - week_over_week_change : (lag1 - lag2) / (lag2 + 1)
      - momentum_4        : rolling_mean_4 / (rolling_mean_8 + 0.001)
    """
    df = df.copy().sort_values(["disease", "year", "week"])

    epsilon: float = 0.001  # Protect against divide-by-zero

    # Week-over-week change
    lag1 = df["outbreak_count_lag_1"].fillna(0)
    lag2 = df["outbreak_count_lag_2"].fillna(0)
    df["week_over_week_change"] = (lag1 - lag2) / (lag2 + epsilon)

    # Momentum: ratio of short-term to medium-term rolling mean
    if "rolling_mean_4" in df.columns and "rolling_mean_8" in df.columns:
        df["momentum_4"] = df["rolling_mean_4"] / (df["rolling_mean_8"] + epsilon)
    else:
        df["momentum_4"] = 0.0

    # Trend slope over 4 weeks (using shift-based lag columns)
    lag_cols_4 = [f"outbreak_count_lag_{i}" for i in [1, 2, 3, 4]]
    lag_cols_8 = [f"outbreak_count_lag_{i}" for i in [1, 2, 3, 4, 8]]

    def _row_slope(row: pd.Series, cols: List[str]) -> float:
        """Compute slope across lag columns for a single row."""
        vals = row[cols].values.astype(float)
        mask = ~np.isnan(vals)
        if mask.sum() < 2:
            return 0.0
        x = np.arange(len(vals))[mask]
        y = vals[mask]
        slope, *_ = stats.linregress(x, y)
        return float(slope)

    # Apply row-wise slope (slightly slow but correct for small DataFrames)
    if all(c in df.columns for c in lag_cols_4):
        df["trend_slope_4"] = df.apply(_row_slope, axis=1, args=(lag_cols_4,))
    else:
        df["trend_slope_4"] = 0.0

    if all(c in df.columns for c in [f"outbreak_count_lag_{i}" for i in [1, 2, 3, 4, 8]]):
        df["trend_slope_8"] = df.apply(
            _row_slope, axis=1,
            args=([f"outbreak_count_lag_{i}" for i in [1, 2, 3, 4, 8]],)
        )
    else:
        df["trend_slope_8"] = 0.0

    return df


# ─── Historical baseline features ─────────────────────────────────────────────

def add_historical_baseline_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add features that compare the current week against same-week historical patterns.

    LEAKAGE PREVENTION: Baselines are computed only from PAST YEARS within the
    function — for a given (disease, year, week) row, only years < current year
    contribute to the baseline.

    Features added:
      - hist_mean_same_week  : historical mean for (disease, week) across prior years
      - hist_std_same_week   : historical std
      - hist_max_same_week   : historical max
      - z_score_vs_hist      : (lag1 - hist_mean) / (hist_std + epsilon)
      - ratio_vs_hist        : lag1 / (hist_mean + epsilon)
    """
    epsilon: float = 0.001

    df = df.copy().sort_values(["disease", "year", "week"])

    # Pre-compute the full historical look-up table:
    # For each (disease, week, year), the mean/std/max from years < year.
    # We do this by grouping by (disease, week) and using expanding over years.

    hist_stats: dict = {}  # key: (disease, week), value: cumulative Σ and list of values by year order

    # Build a year-ordered lookup
    yearly = (
        df.groupby(["disease", "year", "week"])["outbreak_count"]
        .mean()  # One value per (disease, year, week)
        .reset_index()
        .sort_values(["disease", "week", "year"])
    )

    # Compute expanding (excluding current row) statistics
    def _expanding_stats(group: pd.DataFrame) -> pd.DataFrame:
        """For each year in a (disease, week) group, compute stats over all *prior* years."""
        group = group.sort_values("year").copy()
        means, stds, maxes = [], [], []

        for i in range(len(group)):
            past_vals = group.iloc[:i]["outbreak_count"].values.astype(float)
            if len(past_vals) == 0:
                means.append(np.nan)
                stds.append(np.nan)
                maxes.append(np.nan)
            else:
                means.append(np.nanmean(past_vals))
                stds.append(np.nanstd(past_vals) if len(past_vals) > 1 else 0.0)
                maxes.append(np.nanmax(past_vals))

        group["hist_mean_same_week"] = means
        group["hist_std_same_week"] = stds
        group["hist_max_same_week"] = maxes
        return group

    hist_df = (
        yearly.groupby(["disease", "week"], group_keys=False)
        .apply(_expanding_stats)
        [["disease", "year", "week", "hist_mean_same_week", "hist_std_same_week", "hist_max_same_week"]]
    )

    # Merge historical stats back
    df = df.merge(hist_df, on=["disease", "year", "week"], how="left")

    # Derived stats using lag_1 as "current observation"
    lag1 = df.get("outbreak_count_lag_1", pd.Series(np.zeros(len(df)), index=df.index)).fillna(0)
    hist_mean = df["hist_mean_same_week"].fillna(0)
    hist_std = df["hist_std_same_week"].fillna(epsilon)

    df["z_score_vs_hist"] = (lag1 - hist_mean) / (hist_std + epsilon)
    df["ratio_vs_hist"] = lag1 / (hist_mean + epsilon)

    return df


# ─── Consecutive rising weeks ─────────────────────────────────────────────────

def add_consecutive_rising_weeks(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add a feature counting how many consecutive weeks (ending at lag_1)
    showed rising outbreak counts. Used in alert logic.

    This is a purely backward-looking feature — no leakage.
    """
    df = df.copy().sort_values(["disease", "year", "week"])

    lag_cols = [f"outbreak_count_lag_{i}" for i in [4, 3, 2, 1]]

    def _count_rising(row: pd.Series) -> int:
        if not all(c in row for c in lag_cols):
            return 0
        vals = [row[c] for c in lag_cols]
        count = 0
        for i in range(1, len(vals)):
            if pd.notna(vals[i]) and pd.notna(vals[i - 1]) and vals[i] > vals[i - 1]:
                count += 1
            else:
                break
        return count

    df["consecutive_rising_weeks"] = df.apply(_count_rising, axis=1)
    return df


# ─── Main pipeline ────────────────────────────────────────────────────────────

def build_features(
    input_path: str = os.path.join("data", "cleaned", "idsp_clean.csv"),
    output_path: str = os.path.join("data", "processed", "features.csv"),
    state_output_path: str = os.path.join("data", "processed", "state_features.csv"),
) -> pd.DataFrame:
    """
    Full feature engineering pipeline: load → aggregate → engineer → save.

    Args:
        input_path: Path to idsp_clean.csv
        output_path: Where to save national-level features.csv
        state_output_path: Where to save state-level aggregation

    Returns:
        Feature-engineered DataFrame (national level)
    """
    assert not input_path.endswith("2026"), "Year 2026 data must never be processed"

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    os.makedirs(os.path.dirname(state_output_path), exist_ok=True)

    # ── Load cleaned data ──────────────────────────────────────────────────────
    if not os.path.exists(input_path):
        logger.error(f"Input file not found: {input_path}")
        raise FileNotFoundError(f"Run the cleaning pipeline first: {input_path}")

    try:
        df = pd.read_csv(input_path)
        logger.info(f"Loaded {len(df)} rows from {input_path}")
    except Exception as exc:
        logger.error(f"Failed to load {input_path}: {exc}")
        raise

    if df.empty:
        logger.warning("Input DataFrame is empty — skipping feature engineering")
        return pd.DataFrame()

    # ── Enforce year constraint ────────────────────────────────────────────────
    year_col = "year" if "year" in df.columns else None
    if year_col:
        df = df[df[year_col] <= MAX_YEAR].copy()

    # ── State-level series (saves separately, not in main feature pipeline) ───
    try:
        state_df = build_state_weekly_series(df)
        state_df.to_csv(state_output_path, index=False)
        logger.info(f"State-level series saved to {state_output_path}")
    except Exception as exc:
        logger.warning(f"Failed to build state series: {exc}")

    # ── National aggregation ──────────────────────────────────────────────────
    nat_df = build_national_weekly_series(df)
    nat_df = build_complete_index(nat_df)

    # ── Check disease coverage ────────────────────────────────────────────────
    disease_counts = nat_df.groupby("disease")["outbreak_count"].sum()
    modeled_diseases = disease_counts[disease_counts >= MIN_EVENTS_FOR_MODELING].index.tolist()
    logger.info(
        f"Diseases with ≥{MIN_EVENTS_FOR_MODELING} events (will be modeled): "
        f"{len(modeled_diseases)}: {modeled_diseases}"
    )

    # Save disease eligibility
    eligibility = {
        d: bool(cnt >= MIN_EVENTS_FOR_MODELING)
        for d, cnt in disease_counts.items()
    }
    eligibility_path = os.path.join("data", "processed", "disease_eligibility.json")
    os.makedirs(os.path.dirname(eligibility_path), exist_ok=True)
    with open(eligibility_path, "w") as f:
        json.dump(eligibility, f, indent=2)

    # ── Feature engineering ────────────────────────────────────────────────────
    logger.info("Adding temporal features...")
    nat_df = add_temporal_features(nat_df)

    logger.info("Adding lag features...")
    nat_df = add_lag_features(nat_df)

    logger.info("Adding rolling statistics...")
    nat_df = add_rolling_features(nat_df)

    logger.info("Adding trend features...")
    nat_df = add_trend_features(nat_df)

    logger.info("Adding historical baseline features...")
    nat_df = add_historical_baseline_features(nat_df)

    logger.info("Adding consecutive rising weeks...")
    nat_df = add_consecutive_rising_weeks(nat_df)

    # ── Drop rows where ALL lag features are NaN (first ~52 rows per disease) ──
    lag_cols = [c for c in nat_df.columns if c.startswith("outbreak_count_lag_")]
    before_drop = len(nat_df)
    nat_df = nat_df.dropna(subset=lag_cols, how="all").copy()
    logger.info(
        f"Dropped {before_drop - len(nat_df)} rows where all lag features were NaN"
    )

    # ── Sort and save ─────────────────────────────────────────────────────────
    nat_df = nat_df.sort_values(["disease", "year", "week"]).reset_index(drop=True)

    try:
        nat_df.to_csv(output_path, index=False)
        logger.info(f"Feature matrix saved to {output_path} (shape: {nat_df.shape})")
    except Exception as exc:
        logger.error(f"Failed to save feature matrix: {exc}")
        raise

    # ── Summary ───────────────────────────────────────────────────────────────
    logger.info("=" * 50)
    logger.info("FEATURE ENGINEERING SUMMARY")
    logger.info("=" * 50)
    logger.info(f"Total rows: {len(nat_df)}")
    logger.info(f"Total columns: {len(nat_df.columns)}")
    logger.info(f"Diseases: {nat_df['disease'].nunique()}")
    logger.info(f"Year range: {nat_df['year'].min()}–{nat_df['year'].max()}")
    logger.info(f"Features: {[c for c in nat_df.columns if c not in ['disease', 'year', 'week', 'outbreak_count', 'total_cases', 'total_deaths']]}")
    logger.info("=" * 50)

    return nat_df


# ─── CLI entry point ──────────────────────────────────────────────────────────

def main() -> int:
    """Main function for standalone CLI execution."""
    parser = argparse.ArgumentParser(
        description="Build feature matrix from cleaned IDSP data"
    )
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        default=os.path.join("data", "cleaned", "idsp_clean.csv"),
        help="Path to cleaned IDSP CSV (default: data/cleaned/idsp_clean.csv)",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=os.path.join("data", "processed", "features.csv"),
        help="Path to save feature matrix (default: data/processed/features.csv)",
    )
    args = parser.parse_args()

    try:
        feat_df = build_features(args.input, args.output)
        print(f"\nFeature matrix shape: {feat_df.shape}")
        print(f"Saved to: {args.output}")
        return 0
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
        return 1
    except Exception as exc:
        logger.error(f"Feature engineering failed: {exc}")
        import traceback
        logger.error(traceback.format_exc())
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
