"""
PDF Scraper for IDSP Weekly Outbreak Reports

This module downloads weekly PDF reports from the IDSP website (2012-2025).
Handles both direct IDSP links and Google Drive links.
"""

import os
import re
import time
import json
import logging
from typing import Dict, List, Tuple, Optional
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup
import gdown
from tqdm import tqdm

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("logs/download.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Constants
BASE_URL = "https://idsp.mohfw.gov.in/index4.php?lang=1&level=0&linkid=406&lid=3689"
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
HEADERS = {"User-Agent": USER_AGENT}
MAX_YEAR = 2025  # Do not process 2026 or later


def get_all_pdf_links(
    base_url: str = BASE_URL,
    year_start: int = 2012,
    year_end: int = 2025
) -> List[Dict[str, str]]:
    """
    Extract all PDF links from the IDSP weekly reports page.
    
    Args:
        base_url: URL of the IDSP weekly reports page
        year_start: First year to include (default: 2012)
        year_end: Last year to include (default: 2025, must not exceed 2025)
    
    Returns:
        List of dictionaries with keys: 'year', 'week', 'url', 'link_type'
    
    Raises:
        ValueError: If year_end > MAX_YEAR
        RuntimeError: If page cannot be fetched or parsed
    """
    if year_end > MAX_YEAR:
        raise ValueError(f"Year {year_end} exceeds maximum allowed year ({MAX_YEAR})")
    
    logger.info(f"Fetching PDF links from {base_url} for years {year_start}-{year_end}")
    
    try:
        response = requests.get(base_url, headers=HEADERS, timeout=30)
        response.raise_for_status()
    except requests.RequestException as e:
        logger.error(f"Failed to fetch {base_url}: {e}")
        raise RuntimeError(f"Could not fetch IDSP page: {e}")
    
    soup = BeautifulSoup(response.content, 'html.parser')
    
    # Find all tables - the page contains yearly tables
    tables = soup.find_all('table')
    if not tables:
        logger.error("No tables found on the page")
        raise RuntimeError("Could not find data tables on IDSP page")
    
    pdf_links = []
    
    # Regular expressions for parsing
    year_pattern = re.compile(r'(\d{4})')
    week_pattern = re.compile(r'(\d+)(?:st|nd|rd|th)?\s*(?:week|wk)?', re.IGNORECASE)
    
    for table in tables:
        # The table has multiple rows; each row corresponds to a year or contains year headers
        for row in table.find_all('tr'):
            # Find year in row text
            row_text = row.get_text(strip=True)
            year_match = year_pattern.search(row_text)
            
            if not year_match:
                continue
                
            year = int(year_match.group(1))
            if year < year_start or year > year_end:
                continue
            
            # Find all links in this row
            for link in row.find_all('a', href=True):
                url = link['href']
                link_text = link.get_text(strip=True)
                
                # Skip non-PDF links and sub-page links that aren't PDFs/Gdrive
                if not (url.endswith('.pdf') or 'drive.google.com' in url):
                    continue
                
                # Determine week number from link text (e.g. "1st", "week 2")
                week_match = week_pattern.search(link_text)
                if week_match:
                    week = int(week_match.group(1))
                else:
                    # Try to extract from URL pattern
                    week_match = re.search(r'(\d+)(?:st|nd|rd|th)?_wk', url, re.IGNORECASE)
                    if week_match:
                        week = int(week_match.group(1))
                    else:
                        logger.warning(f"Could not determine week for link: {link_text} in year {year}")
                        continue
                
                # Determine link type
                if 'drive.google.com' in url:
                    link_type = 'gdrive'
                    # Extract file ID from Google Drive URL
                    file_id_match = re.search(r'/d/([a-zA-Z0-9_-]+)', url)
                    if file_id_match:
                        file_id = file_id_match.group(1)
                        # Convert to direct download URL
                        url = f"https://drive.google.com/uc?id={file_id}"
                    else:
                        logger.warning(f"Could not extract file ID from Google Drive URL: {url}")
                        continue
                else:
                    link_type = 'direct'
                    # Ensure absolute URL
                    if not url.startswith('http'):
                        url = urljoin('https://idsp.mohfw.gov.in/', url)
                
                pdf_links.append({
                    'year': year,
                    'week': week,
                    'url': url,
                    'link_type': link_type,
                    'original_text': link_text
                })
    
    logger.info(f"Found {len(pdf_links)} PDF links for years {year_start}-{year_end}")
    
    # Sort by year, then week
    pdf_links.sort(key=lambda x: (x['year'], x['week']))
    
    return pdf_links


def download_pdf(
    url: str,
    save_path: str,
    link_type: str = "direct",
    retries: int = 3
) -> bool:
    """
    Download a PDF from a given URL.
    
    Args:
        url: Download URL
        save_path: Local path to save the PDF
        link_type: "direct" or "gdrive"
        retries: Number of retry attempts
    
    Returns:
        True if download successful, False otherwise
    """
    # Skip if file already exists and has reasonable size
    if os.path.exists(save_path):
        file_size = os.path.getsize(save_path)
        if file_size > 5 * 1024:  # > 5KB
            logger.debug(f"File already exists: {save_path} ({file_size} bytes)")
            return True
        else:
            logger.warning(f"File exists but is too small ({file_size} bytes), re-downloading")
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    for attempt in range(retries):
        try:
            if link_type == "gdrive":
                # Use gdown for Google Drive links
                logger.debug(f"Downloading Google Drive file: {url}")
                gdown.download(url, save_path, quiet=False)
            else:
                # Direct download with requests
                logger.debug(f"Downloading direct URL: {url}")
                response = requests.get(url, headers=HEADERS, stream=True, timeout=30)
                response.raise_for_status()
                
                with open(save_path, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
            
            # Verify download
            if os.path.exists(save_path):
                file_size = os.path.getsize(save_path)
                if file_size < 5 * 1024:  # < 5KB likely error page
                    logger.warning(f"Downloaded file too small ({file_size} bytes), may be error page")
                    os.remove(save_path)
                    if attempt < retries - 1:
                        time.sleep(2)
                        continue
                    return False
                
                logger.info(f"Successfully downloaded: {save_path} ({file_size} bytes)")
                return True
            else:
                logger.error(f"File not created after download: {save_path}")
                
        except Exception as e:
            logger.warning(f"Attempt {attempt + 1}/{retries} failed for {url}: {e}")
            if attempt < retries - 1:
                time.sleep(2)  # Wait before retry
    
    logger.error(f"All {retries} attempts failed for {url}")
    return False


def download_all_pdfs(
    year_start: int = 2012,
    year_end: int = 2025,
    base_url: str = BASE_URL
) -> Dict[int, Dict[int, str]]:
    """
    Download all PDFs for the specified year range.
    
    Args:
        year_start: First year to download
        year_end: Last year to download
        base_url: IDSP weekly reports page URL
    
    Returns:
        Dictionary mapping year->week->status ("success"/"failed"/"skipped")
    """
    if year_end > MAX_YEAR:
        raise ValueError(f"Year {year_end} exceeds maximum allowed year ({MAX_YEAR})")
    
    # Create logs directory if it doesn't exist
    os.makedirs("logs", exist_ok=True)
    
    # Get all PDF links
    try:
        pdf_links = get_all_pdf_links(base_url, year_start, year_end)
    except Exception as e:
        logger.error(f"Failed to get PDF links: {e}")
        return {}
    
    if not pdf_links:
        logger.warning("No PDF links found")
        return {}
    
    # Initialize status dictionary
    status_dict = {year: {} for year in range(year_start, year_end + 1)}
    
    # Download each PDF
    successful = 0
    failed = 0
    skipped = 0
    
    logger.info(f"Starting download of {len(pdf_links)} PDFs...")
    
    for link in tqdm(pdf_links, desc="Downloading PDFs"):
        year = link['year']
        week = link['week']
        url = link['url']
        link_type = link['link_type']
        
        # Create save path
        save_dir = os.path.join("data", "raw", str(year))
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f"week_{week:02d}.pdf")
        
        # Download
        if download_pdf(url, save_path, link_type):
            status_dict[year][week] = "success"
            successful += 1
        else:
            status_dict[year][week] = "failed"
            failed += 1
    
    # Save extraction log
    extraction_log = {
        "download_summary": {
            "total": len(pdf_links),
            "successful": successful,
            "failed": failed,
            "skipped": skipped
        },
        "yearly_status": status_dict,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "parameters": {
            "year_start": year_start,
            "year_end": year_end,
            "base_url": base_url
        }
    }
    
    log_path = os.path.join("data", "extracted", "extraction_log.json")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    
    with open(log_path, 'w') as f:
        json.dump(extraction_log, f, indent=2)
    
    logger.info(f"Download completed: {successful} successful, {failed} failed, {skipped} skipped")
    logger.info(f"Extraction log saved to {log_path}")
    
    return status_dict


def main():
    """Main function for standalone execution."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Download IDSP weekly PDF reports")
    parser.add_argument("--start-year", type=int, default=2012, help="Start year (default: 2012)")
    parser.add_argument("--end-year", type=int, default=2025, help="End year (default: 2025)")
    parser.add_argument("--url", type=str, default=BASE_URL, help="IDSP page URL")
    
    args = parser.parse_args()
    
    print(f"Starting IDSP PDF download for years {args.start_year}-{args.end_year}")
    print(f"URL: {args.url}")
    
    try:
        status = download_all_pdfs(args.start_year, args.end_year, args.url)
        
        # Print summary
        total_weeks = sum(len(weeks) for weeks in status.values())
        successful_weeks = sum(
            1 for year_data in status.values()
            for status_val in year_data.values()
            if status_val == "success"
        )
        
        print(f"\nDownload Summary:")
        print(f"  Total weeks attempted: {total_weeks}")
        print(f"  Successful downloads: {successful_weeks}")
        print(f"  Failed downloads: {total_weeks - successful_weeks}")
        print(f"\nLog saved to: data/extracted/extraction_log.json")
        
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())