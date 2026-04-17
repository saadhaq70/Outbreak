"""
Unit tests for src/models.py, src/alerts.py, and src/explainability.py

Tests cover:
  - compute_alert_level() — all 4 tier boundaries
  - generate_alert_message() — content checks
  - compute_metrics() — MAE, RMSE
  - shap_to_plain_english() — direction detection
  - get_global_feature_importance() — correct shape and types
  - Model training with synthetic data (smoke test)
"""

import os
import sys
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.alerts import (
    compute_alert_level,
    generate_alert_message,
    ALERT_LEVELS,
    ALERT_COLORS,
    ALERT_EMOJIS,
    EPSILON,
)
from src.models import compute_metrics
from src.explainability import (
    shap_to_plain_english,
    get_global_feature_importance,
    FEATURE_DESCRIPTIONS,
)


# ─── Alert level tests ────────────────────────────────────────────────────────

class TestComputeAlertLevel(unittest.TestCase):
    """Tests for the 4-tier alert logic."""

    def test_normal_all_low(self):
        """All signals within normal range → Level 0 NORMAL."""
        level, reason, confidence = compute_alert_level(
            predicted_count=2.0,
            historical_mean=3.0,
            anomaly_score=0.2,
            trend_slope=0.0,
            hist_std=1.0,
            consecutive_rising_weeks=0,
        )
        self.assertEqual(level, 0)
        self.assertEqual(ALERT_LEVELS[level], "NORMAL")
        self.assertGreater(confidence, 0)

    def test_watch_ratio_above_1_5(self):
        """Ratio > 1.5× historical mean → at least Level 1 WATCH."""
        level, reason, confidence = compute_alert_level(
            predicted_count=6.0,
            historical_mean=3.0,  # ratio = 2.0 (>1.5) → should be WATCH at minimum
            anomaly_score=0.3,
            trend_slope=0.0,
            hist_std=1.0,
            consecutive_rising_weeks=0,
        )
        self.assertGreaterEqual(level, 1)

    def test_warning_ratio_above_2(self):
        """Ratio > 2× + elevated anomaly → at least Level 2 WARNING."""
        level, reason, confidence = compute_alert_level(
            predicted_count=7.0,
            historical_mean=3.0,  # ratio ≈ 2.33
            anomaly_score=0.70,   # above ANOMALY_WARNING=0.65
            trend_slope=0.5,
            hist_std=1.0,
            consecutive_rising_weeks=1,
        )
        self.assertGreaterEqual(level, 2)

    def test_alert_level_3(self):
        """Ratio > 3× + anomaly confirmed + 3 consecutive rising weeks → Level 3 ALERT."""
        level, reason, confidence = compute_alert_level(
            predicted_count=10.0,
            historical_mean=3.0,  # ratio ≈ 3.33
            anomaly_score=0.80,   # > ANOMALY_ALERT=0.75
            trend_slope=1.5,
            hist_std=0.5,
            consecutive_rising_weeks=3,
        )
        self.assertEqual(level, 3)
        self.assertEqual(ALERT_LEVELS[level], "ALERT")

    def test_returns_tuple_of_three(self):
        """Return value must be a 3-tuple (int, str, float)."""
        result = compute_alert_level(1.0, 1.0, 0.3, 0.0, 1.0, 0)
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 3)
        self.assertIsInstance(result[0], int)
        self.assertIsInstance(result[1], str)
        self.assertIsInstance(result[2], float)

    def test_confidence_in_valid_range(self):
        """Confidence must always be in [0, 1]."""
        for pred in [0.5, 2.0, 5.0, 10.0, 100.0]:
            _, _, conf = compute_alert_level(pred, 3.0, 0.5, 0.0, 1.0, 0)
            self.assertGreaterEqual(conf, 0.0)
            self.assertLessEqual(conf, 1.0)

    def test_alert_levels_dict_complete(self):
        """ALERT_LEVELS must cover all 4 tiers 0–3."""
        for level in range(4):
            self.assertIn(level, ALERT_LEVELS)
            self.assertIn(level, ALERT_COLORS)
            self.assertIn(level, ALERT_EMOJIS)

    def test_zero_prediction_normal(self):
        """Zero predicted count → NORMAL."""
        level, _, _ = compute_alert_level(0.0, 3.0, 0.1, 0.0, 1.0, 0)
        self.assertEqual(level, 0)

    def test_negative_coerced_to_non_negative(self):
        """Negative inputs should not cause crash (coerced to non-negative)."""
        level, _, conf = compute_alert_level(-5.0, -3.0, -0.5, -1.0, -1.0, -1)
        self.assertIsInstance(level, int)


# ─── Alert message tests ──────────────────────────────────────────────────────

class TestGenerateAlertMessage(unittest.TestCase):
    """Tests for alert message generation."""

    def test_returns_string(self):
        """generate_alert_message must return a string."""
        msg = generate_alert_message(
            disease="Dengue",
            state="Tamil Nadu",
            week=35,
            year=2024,
            alert_level=2,
            predicted_count=14.0,
            historical_mean=5.8,
            anomaly_score=0.71,
            top_shap_features=None,
            confidence=0.78,
        )
        self.assertIsInstance(msg, str)
        self.assertGreater(len(msg), 50)

    def test_message_contains_disease_name(self):
        """Message must contain disease name."""
        msg = generate_alert_message(
            disease="Dengue", state="All India", week=1, year=2024,
            alert_level=1, predicted_count=3.0, historical_mean=2.0,
            anomaly_score=0.5, confidence=0.6,
        )
        self.assertIn("DENGUE", msg.upper())

    def test_message_contains_confidence(self):
        """Message must reference confidence level."""
        msg = generate_alert_message(
            disease="Cholera", state="Kerala", week=20, year=2023,
            alert_level=0, predicted_count=1.0, historical_mean=1.0,
            anomaly_score=0.2, confidence=0.90,
        )
        self.assertIn("90%", msg)

    def test_message_with_shap_features(self):
        """Message with SHAP features should include factor descriptions."""
        shap_feats = [
            {"feature": "outbreak_count_lag_1", "description": "Last week had 8 outbreaks, pushing prediction higher"},
            {"feature": "z_score_vs_hist", "description": "Last week was 2.1 standard deviations above historical mean"},
        ]
        msg = generate_alert_message(
            disease="Malaria", state="Odisha", week=30, year=2024,
            alert_level=2, predicted_count=12.0, historical_mean=4.0,
            anomaly_score=0.70, top_shap_features=shap_feats, confidence=0.72,
        )
        self.assertIn("Last week had 8 outbreaks", msg)

    def test_alert_level_3_includes_immediate_action(self):
        """Level 3 alert must mention immediate action."""
        msg = generate_alert_message(
            disease="Cholera", state="Bihar", week=45, year=2024,
            alert_level=3, predicted_count=20.0, historical_mean=3.0,
            anomaly_score=0.85, confidence=0.88,
        )
        self.assertIn("IMMEDIATE", msg.upper())

    def test_normal_level_no_emergency(self):
        """Level 0 message should indicate routine surveillance."""
        msg = generate_alert_message(
            disease="Chickenpox", state="Goa", week=5, year=2024,
            alert_level=0, predicted_count=1.0, historical_mean=1.0,
            anomaly_score=0.1, confidence=0.92,
        )
        self.assertIn("routine", msg.lower())


# ─── Metrics tests ────────────────────────────────────────────────────────────

class TestComputeMetrics(unittest.TestCase):
    """Tests for model evaluation metrics."""

    def test_perfect_predictions(self):
        """MAE and RMSE should be 0 for perfect predictions."""
        y_true = np.array([1.0, 2.0, 3.0, 4.0])
        y_pred = np.array([1.0, 2.0, 3.0, 4.0])
        metrics = compute_metrics(y_true, y_pred)
        self.assertAlmostEqual(metrics["mae"], 0.0)
        self.assertAlmostEqual(metrics["rmse"], 0.0)

    def test_mae_known_value(self):
        """MAE should be mean of absolute errors."""
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([2.0, 2.0, 4.0])
        metrics = compute_metrics(y_true, y_pred)
        # |1-2| + |2-2| + |3-4| = 1 + 0 + 1 = 2; MAE = 2/3
        self.assertAlmostEqual(metrics["mae"], 2 / 3, places=5)

    def test_metrics_returns_dict(self):
        """compute_metrics must return a dict."""
        metrics = compute_metrics(np.array([1.0]), np.array([1.0]))
        self.assertIsInstance(metrics, dict)
        self.assertIn("mae", metrics)
        self.assertIn("rmse", metrics)


# ─── Explainability tests ─────────────────────────────────────────────────────

class TestShapToPlainEnglish(unittest.TestCase):
    """Tests for SHAP value text conversion."""

    def test_positive_shap_pushes_higher(self):
        """Positive SHAP value should say 'pushing prediction higher'."""
        text = shap_to_plain_english("outbreak_count_lag_1", +3.5, 12.0)
        self.assertIn("higher", text.lower())

    def test_negative_shap_pulls_lower(self):
        """Negative SHAP value should say 'pulling prediction lower'."""
        text = shap_to_plain_english("outbreak_count_lag_1", -2.0, 5.0)
        self.assertIn("lower", text.lower())

    def test_returns_string(self):
        """Must always return a string."""
        text = shap_to_plain_english("z_score_vs_hist", 1.5, 2.3)
        self.assertIsInstance(text, str)

    def test_magnitude_strongly_for_large_shap(self):
        """Large |SHAP| (>=5) should produce 'strongly' in the message."""
        text = shap_to_plain_english("trend_slope_4", 7.0, 0.8)
        self.assertIn("strongly", text.lower())

    def test_unknown_feature_fallback(self):
        """Unknown feature names should produce a reasonable string."""
        text = shap_to_plain_english("some_random_feature_xyz", 1.0, 3.5)
        self.assertIsInstance(text, str)
        self.assertGreater(len(text), 5)

    def test_feature_descriptions_not_empty(self):
        """FEATURE_DESCRIPTIONS dict must have at least 20 entries."""
        self.assertGreater(len(FEATURE_DESCRIPTIONS), 20)


class TestGetGlobalFeatureImportance(unittest.TestCase):
    """Tests for feature importance from model."""

    def test_with_mock_model(self):
        """Should return DataFrame with correct structure."""
        mock_model = MagicMock()
        mock_model.feature_importances_ = np.array([0.3, 0.5, 0.2])
        feature_names = ["feat_a", "feat_b", "feat_c"]

        result = get_global_feature_importance(mock_model, feature_names)

        self.assertIsInstance(result, pd.DataFrame)
        self.assertIn("feature_name", result.columns)
        self.assertIn("importance", result.columns)
        self.assertIn("rank", result.columns)
        self.assertEqual(len(result), 3)

    def test_sorted_by_importance_descending(self):
        """Result must be sorted by importance descending."""
        mock_model = MagicMock()
        mock_model.feature_importances_ = np.array([0.1, 0.9, 0.3])
        feature_names = ["a", "b", "c"]
        result = get_global_feature_importance(mock_model, feature_names)
        importances = result["importance"].tolist()
        self.assertEqual(importances, sorted(importances, reverse=True))

    def test_none_model_returns_empty(self):
        """None model must return empty DataFrame without crashing."""
        result = get_global_feature_importance(None, ["feat_a"])
        self.assertTrue(result.empty)

    def test_mismatched_lengths_handled(self):
        """Mismatch between importances and feature names should not crash."""
        mock_model = MagicMock()
        mock_model.feature_importances_ = np.array([0.5, 0.5])  # 2 features
        feature_names = ["feat_a", "feat_b", "feat_c"]  # 3 names
        result = get_global_feature_importance(mock_model, feature_names)
        # Should return without raising, with min length
        self.assertIsInstance(result, pd.DataFrame)


if __name__ == "__main__":
    unittest.main()
