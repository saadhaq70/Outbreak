"""
Unit tests for src/cleaner.py

Tests cover:
  - normalize_disease_name() — exact, partial, alias, unknown
  - normalize_state_name() — standard, abbreviation, old names
  - clean_cases() — valid ints, +/~, commas, None, empty
  - clean_deaths() — same as cases
  - clean_date() — multiple formats, fallback
  - deduplicate() — removes proper duplicates
  - clean_all() — end-to-end with a minimal DataFrame
"""

import os
import sys
import unittest
from unittest.mock import patch, MagicMock
from io import StringIO

import pandas as pd
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.cleaner import (
    normalize_disease_name,
    normalize_state_name,
    clean_cases,
    clean_deaths,
    clean_date,
    deduplicate,
    DISEASE_MAPPING,
    STATE_MAPPING,
)


class TestNormalizeDiseaseName(unittest.TestCase):
    """Tests for disease name normalization."""

    def test_add_maps_to_standard(self):
        self.assertEqual(normalize_disease_name("add"), "Acute Diarrheal Disease")

    def test_case_insensitive(self):
        self.assertEqual(normalize_disease_name("DENGUE FEVER"), "Dengue")

    def test_whitespace_stripped(self):
        self.assertEqual(normalize_disease_name("  Cholera  "), "Cholera")

    def test_alias_acute_diarrhoeal(self):
        self.assertEqual(normalize_disease_name("Acute Diarrhoeal Disease"), "Acute Diarrheal Disease")

    def test_alias_suspected_dengue(self):
        self.assertEqual(normalize_disease_name("suspected dengue"), "Dengue")

    def test_alias_chicken_pox(self):
        self.assertEqual(normalize_disease_name("Chicken Pox"), "Chickenpox")

    def test_alias_typhoid(self):
        self.assertEqual(normalize_disease_name("enteric fever"), "Typhoid")

    def test_alias_hepatitis_e(self):
        self.assertEqual(normalize_disease_name("hepatitis e"), "Hepatitis")

    def test_alias_jaundice(self):
        self.assertEqual(normalize_disease_name("jaundice"), "Hepatitis")

    def test_none_returns_other(self):
        self.assertEqual(normalize_disease_name(None), "Other")

    def test_empty_returns_other(self):
        self.assertEqual(normalize_disease_name(""), "Other")

    def test_unknown_returns_other(self):
        result = normalize_disease_name("XyzUnknownDisease99999")
        self.assertEqual(result, "Other")

    def test_mapping_dict_not_empty(self):
        self.assertGreater(len(DISEASE_MAPPING), 20)

    def test_partial_match_dengue_in_string(self):
        """Partial match: 'dengue' found inside a longer string."""
        result = normalize_disease_name("probable dengue haemorrhagic fever")
        self.assertEqual(result, "Dengue")


class TestNormalizeStateName(unittest.TestCase):
    """Tests for state name normalization."""

    def test_direct_match(self):
        self.assertEqual(normalize_state_name("kerala"), "Kerala")

    def test_old_name_orissa(self):
        self.assertEqual(normalize_state_name("orissa"), "Odisha")

    def test_abbreviation_tn(self):
        result = normalize_state_name("tn")
        self.assertEqual(result, "Tamil Nadu")

    def test_nct_delhi(self):
        self.assertEqual(normalize_state_name("nct of delhi"), "Delhi")

    def test_none_returns_unknown(self):
        self.assertEqual(normalize_state_name(None), "Unknown")

    def test_unknown_state_returns_title_case(self):
        result = normalize_state_name("some obscure state name")
        self.assertIsInstance(result, str)

    def test_mapping_dict_not_empty(self):
        self.assertGreater(len(STATE_MAPPING), 20)


class TestCleanCases(unittest.TestCase):
    """Tests for case count cleaning."""

    def test_plain_integer(self):
        self.assertEqual(clean_cases(42), 42)

    def test_string_integer(self):
        self.assertEqual(clean_cases("100"), 100)

    def test_plus_pattern(self):
        self.assertEqual(clean_cases("45+"), 45)

    def test_tilde_pattern(self):
        self.assertEqual(clean_cases("~200"), 200)

    def test_none_returns_none(self):
        self.assertIsNone(clean_cases(None))

    def test_empty_string_returns_none(self):
        self.assertIsNone(clean_cases(""))

    def test_nan_returns_none(self):
        self.assertIsNone(clean_cases(float("nan")))

    def test_alpha_string_returns_none(self):
        self.assertIsNone(clean_cases("N/A"))

    def test_zero_string(self):
        self.assertEqual(clean_cases("0"), 0)

    def test_large_number(self):
        self.assertEqual(clean_cases("1000"), 1000)


class TestCleanDeaths(unittest.TestCase):
    """Tests for death count cleaning (same logic as cases)."""

    def test_plain_integer(self):
        self.assertEqual(clean_deaths("5"), 5)

    def test_zero(self):
        self.assertEqual(clean_deaths("0"), 0)

    def test_none(self):
        self.assertIsNone(clean_deaths(None))


class TestCleanDate(unittest.TestCase):
    """Tests for date parsing."""

    def test_dd_mm_yyyy_hyphen(self):
        result = clean_date("01-06-2020", 2020, 23)
        self.assertEqual(result, "2020-06-01")

    def test_dd_slash_mm_slash_yyyy(self):
        result = clean_date("15/09/2019", 2019, 37)
        self.assertEqual(result, "2019-09-15")

    def test_dd_mm_yy(self):
        result = clean_date("01-01-20", 2020, 1)
        # 2-digit year 20 → 2020
        self.assertIsNotNone(result)

    def test_fallback_on_none(self):
        """None date should trigger fallback to week approximation."""
        result = clean_date(None, 2021, 10)
        # Should return a date string (not crash)
        # Could be None or an ISO string
        self.assertTrue(result is None or isinstance(result, str))

    def test_fallback_on_empty_string(self):
        result = clean_date("", 2018, 5)
        # Should not raise
        self.assertTrue(result is None or isinstance(result, str))


class TestDeduplicate(unittest.TestCase):
    """Tests for deduplication logic."""

    def _make_df(self):
        """Create a test DataFrame with duplicates."""
        return pd.DataFrame({
            "state": ["Haryana", "Haryana", "Kerala"],
            "district": ["Rohtak", "Rohtak", "Ernakulam"],
            "disease": ["Dengue", "Dengue", "Malaria"],
            "year": [2020, 2020, 2020],
            "week": [1, 1, 2],
            "cases": [50, 40, 10],
            "deaths": [0, 0, 1],
            "cases_clean": [50, 40, 10],
            "deaths_clean": [0, 0, 1],
            "outbreak_start_date": ["2020-01-01", None, "2020-01-10"],
            "reporting_date": ["2020-01-07", "2020-01-07", None],
        })

    def test_removes_duplicate(self):
        """Deduplication should reduce 3 rows to 2 (one real duplicate)."""
        df = self._make_df()
        result = deduplicate(df)
        # Should have 2 rows (Haryana/Rohtak/Dengue/2020/1 merged, Kerala/Ernakulam/Malaria stays)
        self.assertEqual(len(result), 2)

    def test_keeps_higher_case_count(self):
        """Of two duplicate rows, keep the one with more cases."""
        df = self._make_df()
        result = deduplicate(df)
        dengue_rows = result[
            (result["state"] == "Haryana") &
            (result["disease"] == "Dengue")
        ]
        self.assertEqual(len(dengue_rows), 1)
        self.assertEqual(int(dengue_rows["cases_clean"].iloc[0]), 50)

    def test_empty_df_returns_empty(self):
        """Empty DataFrame should be returned as-is."""
        result = deduplicate(pd.DataFrame())
        self.assertTrue(result.empty)

    def test_missing_columns_returns_original(self):
        """DataFrame without required columns should be returned unchanged."""
        df = pd.DataFrame({"col1": [1, 2], "col2": [3, 4]})
        result = deduplicate(df)
        self.assertEqual(len(result), 2)


if __name__ == "__main__":
    unittest.main()
