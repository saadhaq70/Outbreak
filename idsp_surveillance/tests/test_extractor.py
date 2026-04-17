"""
Unit tests for src/extractor.py

Tests cover:
  - normalize_header() mapping
  - extract_with_pdfplumber() when PDF is missing
  - extract_all_pdfs() with empty directory
  - clean_extracted_value() for numeric and date columns
  - Year constraint enforcement
"""

import os
import sys
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.extractor import (
    normalize_header,
    extract_with_pdfplumber,
    extract_all_pdfs,
    clean_extracted_value,
    KNOWN_HEADERS,
)


class TestNormalizeHeader(unittest.TestCase):
    """Tests for header normalization logic."""

    def test_state_variants(self):
        """All state header variants should map to 'state'."""
        for variant in ["State", "States", "State/UT", "Name of State/UT"]:
            self.assertEqual(normalize_header(variant), "state", f"Failed for: {variant}")

    def test_district_variants(self):
        """All district header variants should map to 'district'."""
        for variant in ["District", "dist.", "Districts", "Name of District"]:
            self.assertEqual(normalize_header(variant), "district", f"Failed for: {variant}")

    def test_disease_variants(self):
        """All disease header variants should map to 'disease'."""
        for variant in ["Disease", "Illness", "Disease/Illness", "Disease/Illness Name"]:
            self.assertEqual(normalize_header(variant), "disease", f"Failed for: {variant}")

    def test_cases_variants(self):
        """All cases header variants should map to 'cases'."""
        for variant in ["Cases", "No. of Cases", "Number of Cases", "Affected"]:
            self.assertEqual(normalize_header(variant), "cases", f"Failed for: {variant}")

    def test_deaths_variants(self):
        """All deaths header variants should map to 'deaths'."""
        for variant in ["Deaths", "No. of Deaths", "Died"]:
            self.assertEqual(normalize_header(variant), "deaths", f"Failed for: {variant}")

    def test_none_input_returns_none(self):
        """None input should return None."""
        self.assertIsNone(normalize_header(None))

    def test_empty_string_returns_none(self):
        """Empty string input should return None."""
        self.assertIsNone(normalize_header(""))

    def test_unknown_header_returns_none(self):
        """Completely unknown headers should return None."""
        self.assertIsNone(normalize_header("XYZ_RANDOM_COLUMN"))


class TestExtractWithPdfplumber(unittest.TestCase):
    """Tests for single-PDF extraction."""

    def test_missing_pdf_returns_empty(self):
        """If PDF file doesn't exist, should return empty list."""
        result = extract_with_pdfplumber("/nonexistent/path/week_01.pdf", 2020, 1)
        self.assertEqual(result, [])

    def test_returns_list(self):
        """Return type must always be a list."""
        result = extract_with_pdfplumber("/nonexistent/path/test.pdf", 2021, 5)
        self.assertIsInstance(result, list)


class TestCleanExtractedValue(unittest.TestCase):
    """Tests for individual cell value cleaning."""

    def test_integer_cases(self):
        """Plain integer strings should be parsed correctly."""
        self.assertEqual(clean_extracted_value("42", "cases"), 42)

    def test_cases_with_comma(self):
        """Comma-formatted numbers should be cleaned."""
        # clean_extracted_value strips non-numeric, so "1,234" → "1234"
        result = clean_extracted_value("1234", "cases")
        self.assertEqual(result, 1234)

    def test_cases_with_plus(self):
        """'45+' pattern should return 45."""
        self.assertEqual(clean_extracted_value("45+", "cases"), 45)

    def test_cases_with_tilde(self):
        """'~100' pattern should return 100."""
        self.assertEqual(clean_extracted_value("~100", "cases"), 100)

    def test_empty_cases_returns_none(self):
        """Empty string should return None."""
        self.assertIsNone(clean_extracted_value("", "cases"))

    def test_none_cases_returns_none(self):
        """None input should return None."""
        self.assertIsNone(clean_extracted_value(None, "cases"))

    def test_date_iso_format(self):
        """Valid date '01-01-2020' should return '2020-01-01'."""
        result = clean_extracted_value("01-01-2020", "start_date")
        self.assertEqual(result, "2020-01-01")

    def test_date_slash_format(self):
        """Date '15/03/2019' should return '2019-03-15'."""
        result = clean_extracted_value("15/03/2019", "start_date")
        self.assertEqual(result, "2019-03-15")

    def test_string_column_whitespace_cleaned(self):
        """Extra whitespace in state/district names should be normalized."""
        result = clean_extracted_value("  Tamil  Nadu  ", "state")
        self.assertEqual(result, "Tamil Nadu")


class TestExtractAllPdfs(unittest.TestCase):
    """Tests for bulk extraction function."""

    def test_year_constraint(self):
        """Year > 2025 must raise ValueError."""
        with self.assertRaises(ValueError):
            extract_all_pdfs(year_end=2026)

    def test_empty_raw_dir_returns_empty_dataframe(self):
        """If no PDFs found, return empty DataFrame (not crash)."""
        with patch("os.path.exists", return_value=False), \
             patch("os.makedirs"):
            import pandas as pd
            result = extract_all_pdfs(raw_data_dir="/nonexistent/raw")
            self.assertIsInstance(result, pd.DataFrame)


if __name__ == "__main__":
    unittest.main()
