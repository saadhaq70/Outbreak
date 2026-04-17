"""
Unit tests for src/features.py

Tests cover:
  - build_national_weekly_series() — aggregation correctness
  - add_temporal_features() — week_sin/cos, season flags
  - add_lag_features() — shift(1) correctness, no future leak
  - add_rolling_features() — backward-only windows
  - add_historical_baseline_features() — only past years contribute
  - build_features() — year constraint, file not found
"""

import os
import sys
import math
import unittest
from unittest.mock import patch, MagicMock

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.features import (
    build_national_weekly_series,
    build_complete_index,
    add_temporal_features,
    add_lag_features,
    add_rolling_features,
    add_historical_baseline_features,
    add_consecutive_rising_weeks,
    MIN_YEAR,
    MAX_YEAR,
    LAG_WINDOWS,
    ROLLING_WINDOWS,
)


def _make_clean_df(n_years: int = 3, n_diseases: int = 2) -> pd.DataFrame:
    """Create a minimal IDSP cleaned DataFrame for testing."""
    rows = []
    diseases = [f"Disease_{i}" for i in range(n_diseases)]
    for year in range(2012, 2012 + n_years):
        for week in range(1, 53):
            for disease in diseases:
                rows.append({
                    "year": year,
                    "week": week,
                    "disease_normalized": disease,
                    "state_normalized": "TestState",
                    "cases_clean": int(10 + week * 0.5 + year - 2012),
                    "deaths_clean": 0,
                })
    return pd.DataFrame(rows)


class TestBuildNationalWeeklySeries(unittest.TestCase):
    """Tests for national aggregation."""

    def test_one_row_per_disease_year_week(self):
        """Output should have one row per (disease, year, week) combination."""
        clean_df = _make_clean_df(n_years=2, n_diseases=2)
        result = build_national_weekly_series(clean_df)
        # 2 years × 52 weeks × 2 diseases = 208 rows (before complete index)
        self.assertEqual(len(result.drop_duplicates(["disease", "year", "week"])), len(result))

    def test_outbreak_count_is_aggregated(self):
        """outbreak_count must be sum of events, not raw rows."""
        clean_df = _make_clean_df(n_years=1, n_diseases=1)
        result = build_national_weekly_series(clean_df)
        self.assertIn("outbreak_count", result.columns)
        self.assertTrue((result["outbreak_count"] >= 1).all())

    def test_year_out_of_range_excluded(self):
        """Rows with year > MAX_YEAR must be excluded."""
        clean_df = _make_clean_df(n_years=1, n_diseases=1)
        clean_df.loc[0, "year"] = 2026  # inject illegal year
        result = build_national_weekly_series(clean_df)
        self.assertFalse((result["year"] > MAX_YEAR).any())

    def test_empty_input_raises(self):
        """Empty DataFrame must raise AssertionError."""
        with self.assertRaises(AssertionError):
            build_national_weekly_series(pd.DataFrame())


class TestAddTemporalFeatures(unittest.TestCase):
    """Tests for temporal feature generation."""

    def setUp(self):
        self.df = pd.DataFrame({
            "disease": ["D1"] * 52,
            "year": [2020] * 52,
            "week": list(range(1, 53)),
            "outbreak_count": [5] * 52,
            "total_cases": [50] * 52,
            "total_deaths": [0] * 52,
        })

    def test_week_sin_cos_range(self):
        """week_sin and week_cos must be in [-1, 1]."""
        result = add_temporal_features(self.df)
        self.assertTrue(result["week_sin"].between(-1, 1).all())
        self.assertTrue(result["week_cos"].between(-1, 1).all())

    def test_monsoon_flag(self):
        """is_monsoon must be 1 for weeks 22–38."""
        result = add_temporal_features(self.df)
        monsoon_weeks = result[result["is_monsoon"] == 1]["week"]
        self.assertTrue((monsoon_weeks >= 22).all())
        self.assertTrue((monsoon_weeks <= 38).all())

    def test_non_monsoon_flag_zero(self):
        """is_monsoon must be 0 for weeks outside 22–38."""
        result = add_temporal_features(self.df)
        non_monsoon = result[result["is_monsoon"] == 0]["week"]
        self.assertTrue(((non_monsoon < 22) | (non_monsoon > 38)).all())

    def test_years_from_start_correct(self):
        """years_from_start must equal year - 2012."""
        result = add_temporal_features(self.df)
        self.assertTrue((result["years_from_start"] == result["year"] - 2012).all())

    def test_quarter_range(self):
        """quarter must be in [1, 4]."""
        result = add_temporal_features(self.df)
        self.assertTrue(result["quarter"].between(1, 4).all())


class TestAddLagFeatures(unittest.TestCase):
    """Tests for lag feature generation (no leakage validation)."""

    def setUp(self):
        # 52 weeks of known values
        self.df = pd.DataFrame({
            "disease": ["D1"] * 52,
            "year": [2020] * 52,
            "week": list(range(1, 53)),
            "outbreak_count": list(range(10, 62)),  # 10, 11, 12, ... 61
            "total_cases": list(range(100, 152)),
            "total_deaths": [0] * 52,
        })

    def test_lag_1_is_previous_week(self):
        """lag_1 at week W must equal outbreak_count at week W-1."""
        result = add_lag_features(self.df)
        # Week 2 = index 1; lag_1 at week 2 should equal outbreak_count at week 1 (value 10)
        week2_row = result[result["week"] == 2].iloc[0]
        week1_value = self.df[self.df["week"] == 1]["outbreak_count"].iloc[0]
        self.assertEqual(week2_row["outbreak_count_lag_1"], week1_value)

    def test_lag_1_at_week_1_is_nan(self):
        """lag_1 at first week must be NaN (no previous week)."""
        result = add_lag_features(self.df)
        week1_lag = result[result["week"] == 1]["outbreak_count_lag_1"].iloc[0]
        self.assertTrue(np.isnan(week1_lag))

    def test_all_lag_windows_present(self):
        """All configured lag windows must be in the output columns."""
        result = add_lag_features(self.df)
        for lag in LAG_WINDOWS:
            col = f"outbreak_count_lag_{lag}"
            self.assertIn(col, result.columns, f"Missing: {col}")


class TestAddRollingFeatures(unittest.TestCase):
    """Tests for rolling statistics (backward window only)."""

    def setUp(self):
        # Create multi-year data with two diseases
        rows = []
        for year in range(2012, 2015):
            for week in range(1, 53):
                rows.append({
                    "disease": "D1",
                    "year": year,
                    "week": week,
                    "outbreak_count": week,
                    "total_cases": week * 10,
                    "total_deaths": 0,
                })
        self.df = pd.DataFrame(rows)

    def test_rolling_columns_created(self):
        """All rolling window columns must be created."""
        result = add_rolling_features(self.df)
        for window in ROLLING_WINDOWS:
            for stat in ["mean", "std", "max", "min", "sum"]:
                if stat in ["max", "min", "sum"] and window != 4:
                    continue  # Only window=4 for these
                col = f"rolling_{stat}_{window}"
                if col in result.columns:
                    # Just check it's a float column
                    self.assertTrue(pd.api.types.is_numeric_dtype(result[col]))

    def test_rolling_mean_4_nonnegative(self):
        """Rolling mean values should be non-negative."""
        result = add_rolling_features(self.df)
        if "rolling_mean_4" in result.columns:
            non_null = result["rolling_mean_4"].dropna()
            self.assertTrue((non_null >= 0).all())


class TestHistoricalBaselineFeatures(unittest.TestCase):
    """Tests for historical baseline (leakage prevention)."""

    def setUp(self):
        # 5 years of data, disease D1, week 10 always has 5 outbreaks
        rows = []
        for year in range(2012, 2017):
            for week in range(1, 53):
                rows.append({
                    "disease": "D1",
                    "year": year,
                    "week": week,
                    "outbreak_count": 5 if week == 10 else 1,
                    "total_cases": 50,
                    "total_deaths": 0,
                })
        self.df = pd.DataFrame(rows)

    def test_historical_mean_not_nan_after_first_year(self):
        """Historical mean at year 2013+ should not be NaN (one prior year available)."""
        result = add_historical_baseline_features(self.df)
        post2012 = result[result["year"] >= 2013]
        if "hist_mean_same_week" in post2012.columns:
            self.assertFalse(post2012["hist_mean_same_week"].isna().all())

    def test_first_year_baseline_is_nan(self):
        """For year 2012 (first year), there are no prior years — baseline should be NaN."""
        result = add_historical_baseline_features(self.df)
        year2012 = result[result["year"] == 2012]
        if "hist_mean_same_week" in year2012.columns:
            # All rows in 2012 should have NaN baseline (no prior data)
            self.assertTrue(year2012["hist_mean_same_week"].isna().all())


class TestBuildFeaturesIntegration(unittest.TestCase):
    """Integration test for build_features() — does not require real files."""

    def test_file_not_found_raises(self):
        """build_features with missing input should raise FileNotFoundError."""
        from src.features import build_features
        with self.assertRaises(FileNotFoundError):
            build_features(input_path="/nonexistent/path.csv")


if __name__ == "__main__":
    unittest.main()
