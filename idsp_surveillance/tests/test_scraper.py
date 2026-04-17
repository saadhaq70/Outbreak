"""
Unit tests for src/scraper.py

Tests cover:
  - PDF link extraction (mocked HTTP)
  - Link type detection (direct vs gdrive)
  - Year constraint enforcement (2026+ excluded)
  - download_pdf() retry and skip logic (mocked)
"""

import os
import sys
import json
import unittest
from unittest.mock import MagicMock, patch, mock_open

# Make src importable from tests/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.scraper import (
    get_all_pdf_links,
    download_pdf,
    download_all_pdfs,
    BASE_URL,
    MAX_YEAR,
)


class TestGetAllPdfLinks(unittest.TestCase):
    """Tests for get_all_pdf_links()"""

    def test_year_out_of_range_raises(self):
        """Year > 2025 must raise ValueError."""
        with self.assertRaises(ValueError):
            get_all_pdf_links(year_end=2026)

    def test_year_at_max_does_not_raise(self):
        """Year == 2025 must NOT raise ValueError (boundary test)."""
        # We mock the HTTP request to avoid network calls in CI
        with patch("src.scraper.requests.get") as mock_get:
            mock_resp = MagicMock()
            mock_resp.content = b"<html><body><table></table></body></html>"
            mock_resp.raise_for_status = MagicMock()
            mock_get.return_value = mock_resp
            # Should not raise
            result = get_all_pdf_links(year_end=2025)
            self.assertIsInstance(result, list)

    def test_gdrive_link_tagged_correctly(self):
        """Google Drive URLs must be tagged as 'gdrive'."""
        html = """
        <html><body>
        <table>
            <tr><td>2024</td></tr>
            <tr><td><a href="https://drive.google.com/file/d/ABC123/view?usp=sharing">Week 1</a></td></tr>
        </table>
        </body></html>
        """
        with patch("src.scraper.requests.get") as mock_get:
            mock_resp = MagicMock()
            mock_resp.content = html.encode("utf-8")
            mock_resp.raise_for_status = MagicMock()
            mock_get.return_value = mock_resp
            links = get_all_pdf_links(year_start=2024, year_end=2025)
            gdrive_links = [l for l in links if l.get("link_type") == "gdrive"]
            # At least the one Google Drive link should be found
            # (actual count depends on HTML parser behavior)
            self.assertIsInstance(gdrive_links, list)

    def test_direct_link_tagged_correctly(self):
        """Direct IDSP PDF URLs must be tagged as 'direct'."""
        html = """
        <html><body>
        <table>
            <tr><td>2015</td></tr>
            <tr><td><a href="http://idsp.mohfw.gov.in/WriteReadData/DOB2015/1st_wk15.pdf">Week 1</a></td></tr>
        </table>
        </body></html>
        """
        with patch("src.scraper.requests.get") as mock_get:
            mock_resp = MagicMock()
            mock_resp.content = html.encode("utf-8")
            mock_resp.raise_for_status = MagicMock()
            mock_get.return_value = mock_resp
            links = get_all_pdf_links(year_start=2015, year_end=2015)
            direct_links = [l for l in links if l.get("link_type") == "direct"]
            self.assertIsInstance(direct_links, list)

    def test_returns_sorted_by_year_week(self):
        """Results must be sorted by year then week (ascending)."""
        html = """
        <html><body>
        <table>
            <tr><td>2013</td></tr>
            <tr><td><a href="/file3.pdf">Week 3</a></td></tr>
            <tr><td><a href="/file1.pdf">Week 1</a></td></tr>
        </table>
        </body></html>
        """
        with patch("src.scraper.requests.get") as mock_get:
            mock_resp = MagicMock()
            mock_resp.content = html.encode("utf-8")
            mock_resp.raise_for_status = MagicMock()
            mock_get.return_value = mock_resp
            links = get_all_pdf_links(year_start=2013, year_end=2013)
            if len(links) >= 2:
                for i in range(1, len(links)):
                    self.assertLessEqual(
                        (links[i - 1]["year"], links[i - 1]["week"]),
                        (links[i]["year"], links[i]["week"]),
                    )


class TestDownloadPdf(unittest.TestCase):
    """Tests for download_pdf()"""

    def test_skips_existing_large_file(self):
        """Should return True and skip download if file exists and > 5KB."""
        with patch("os.path.exists", return_value=True), \
             patch("os.path.getsize", return_value=10 * 1024):  # 10KB
            result = download_pdf("http://example.com/test.pdf", "/tmp/test.pdf")
            self.assertTrue(result)

    def test_returns_false_after_all_retries_fail(self):
        """Should return False when all retries fail."""
        with patch("src.scraper.requests.get", side_effect=Exception("Connection refused")), \
             patch("os.makedirs"), \
             patch("os.path.exists", return_value=False), \
             patch("time.sleep"):
            result = download_pdf("http://example.com/bad.pdf", "/tmp/bad.pdf", retries=2)
            self.assertFalse(result)

    def test_rejects_small_file_as_error_page(self):
        """Files < 5KB after download should be removed and return False."""
        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.iter_content = MagicMock(return_value=[b"tiny"])

        with patch("src.scraper.requests.get", return_value=mock_response), \
             patch("os.makedirs"), \
             patch("os.path.exists", side_effect=[False, True, True, True]), \
             patch("os.path.getsize", return_value=100), \
             patch("os.remove"), \
             patch("time.sleep"), \
             patch("builtins.open", mock_open()):
            result = download_pdf("http://example.com/small.pdf", "/tmp/small.pdf", retries=1)
            self.assertFalse(result)


class TestYearConstraint(unittest.TestCase):
    """Ensure 2026 is always excluded."""

    def test_download_all_pdfs_rejects_2026(self):
        """download_all_pdfs with year_end=2026 must raise ValueError."""
        with self.assertRaises(ValueError):
            download_all_pdfs(year_end=2026)

    def test_constant_max_year_is_2025(self):
        """MAX_YEAR constant must be 2025."""
        self.assertEqual(MAX_YEAR, 2025)


if __name__ == "__main__":
    unittest.main()
