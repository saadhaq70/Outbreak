"""
PDF Table Extractor for IDSP Weekly Outbreak Reports

This module extracts tables from downloaded IDSP PDF reports using pdfplumber.
Handles multiple PDF formats across different years and dynamic header detection.
"""

import os
import re
import json
import logging
from typing import Dict, List, Optional, Any
from datetime import datetime

import pdfplumber
import pandas as pd
from tqdm import tqdm

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("logs/extraction.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Known header patterns for dynamic column detection
KNOWN_HEADERS = {
    "state": ["state", "states", "state/ut", "state/ ut", "state/ut name", "name of state/ut"],
    "district": ["district", "dist.", "districts", "name of district"],
    "disease": ["disease", "illness", "disease/illness", "disease/illness name", "name of disease/illness"],
    "cases": ["cases", "affected", "no. of cases", "number of cases", "cases reported"],
    "deaths": ["deaths", "died", "no. of deaths", "number of deaths", "deaths reported"],
    "start_date": ["date of start of outbreak", "outbreak start date", "start date", "date of onset"],
    "report_date": ["date of reporting", "reporting date", "date reported", "date of report"],
    "status": ["current status", "status", "outbreak status", "report status"],
    "comments": ["comments", "action taken", "comments/action taken", "remarks"],
    "outbreak_id": ["unique id", "outbreak id", "id", "s.no", "sl.no", "serial no"]
}


def normalize_header(header_text: str) -> Optional[str]:
    """
    Normalize a header text to a standard column name.
    
    Args:
        header_text: Raw header text from PDF
    
    Returns:
        Standardized column name or None if not recognized
    """
    if not header_text:
        return None
    
    text = str(header_text).strip().lower()
    
    # Remove common punctuation and extra whitespace
    text = re.sub(r'[^\w\s/]', '', text)
    text = ' '.join(text.split())
    
    # Match against known headers
    for standard_name, variants in KNOWN_HEADERS.items():
        for variant in variants:
            if variant in text or text in variant:
                return standard_name
    
    # Special handling for common variations
    if 's.no' in text or 'sl.no' in text or 'serial' in text:
        return 'outbreak_id'
    if 'ut' in text and 'state' in text:
        return 'state'
    if 'name' in text and 'disease' in text:
        return 'disease'
    if 'no.' in text and 'cases' in text:
        return 'cases'
    if 'no.' in text and 'deaths' in text:
        return 'deaths'
    
    return None


def extract_with_pdfplumber(pdf_path: str, year: int, week: int) -> List[Dict[str, Any]]:
    """
    Extract tables from a single PDF using pdfplumber.
    Uses right-to-left parsing to handle shifted columns, missing states/districts,
    and differences between Main and Late Report tables.
    """
    if not os.path.exists(pdf_path):
        logger.warning(f"PDF not found: {pdf_path}")
        return []
    
    extracted_rows = []
    
    try:
        with pdfplumber.open(pdf_path) as pdf:
            logger.debug(f"Processing {pdf_path} ({len(pdf.pages)} pages)")
            
            current_state = None
            current_district = None
            is_late_report = False
            
            for page_num, page in enumerate(pdf.pages):
                # Check for table switch marker
                page_text = page.extract_text() or ""
                if "DISEASE OUTBREAKS OF PREVIOUS WEEKS REPORTED LATE" in page_text:
                    is_late_report = True
                
                tables = page.extract_tables()
                if not tables:
                    continue
                
                for table_num, table in enumerate(tables):
                    if not table or len(table) < 2:
                        continue
                    
                    for row_idx, row in enumerate(table):
                        # 1. Clean the row: filter out empty cells
                        cells = []
                        for cell in row:
                            if cell is not None:
                                cleaned = str(cell).strip().replace('\n', ' ')
                                if cleaned:
                                    cells.append(cleaned)
                        
                        if not cells:
                            continue
                            
                        # 2. Skip Headers and descriptive text
                        lower_text = " ".join(cells).lower()
                        if "name of district" in lower_text or "disease/ illness" in lower_text or "comments/" in lower_text:
                            if "reported late" in lower_text:
                                is_late_report = True
                            continue
                        
                        if "reporting status" in lower_text or "(including nil report)" in lower_text or "submitted outbreak" in lower_text or "district wise disease" in lower_text:
                            continue
                        
                        row_dict = {
                            'year': year,
                            'week': week,
                            'pdf_path': pdf_path,
                            'page_num': page_num + 1,
                            'table_num': table_num + 1,
                            'row_num': row_idx + 1
                        }
                        
                        # 3. Handle Comments Continuation or Short Rows
                        if len(cells) < 6:
                            # Likely a comment that spilled over or noise
                            if len(cells) == 1 and extracted_rows and len(cells[0]) > 10:
                                extracted_rows[-1]['comments'] = str(extracted_rows[-1].get('comments', '')) + " " + cells[0]
                            continue
                        
                        # 4. Right-to-Left Parsing
                        try:
                            # Right-most are always Comments & Status
                            row_dict['comments'] = cells[-1]
                            row_dict['status'] = cells[-2]
                            
                            if is_late_report:
                                # Late report (9 cols): ... Start Date, Deaths, Cases, Disease
                                row_dict['outbreak_start_date'] = cells[-3]
                                row_dict['deaths'] = cells[-4]
                                row_dict['cases'] = cells[-5]
                                row_dict['disease'] = cells[-6]
                                remaining_idx = len(cells) - 6
                            else:
                                # Main list (10 cols): ... Report Date, Start Date, Deaths, Cases, Disease
                                row_dict['reporting_date'] = cells[-3]
                                row_dict['outbreak_start_date'] = cells[-4]
                                row_dict['deaths'] = cells[-5]
                                row_dict['cases'] = cells[-6]
                                row_dict['disease'] = cells[-7]
                                remaining_idx = len(cells) - 7
                                
                            # 5. Extract Left-side values (State, District, Sl.No)
                            left_items = cells[:remaining_idx]
                            
                            if len(left_items) == 0:
                                # Relies on current_state and current_district
                                pass
                            elif len(left_items) == 1:
                                # Missing State, only District provided
                                current_district = left_items[0]
                            elif len(left_items) == 2:
                                # Usually [Sl.No, District] or [State, District]
                                import re
                                if re.match(r'^\d+\.?$', left_items[0]):
                                    current_district = left_items[1]
                                else:
                                    current_state = left_items[0]
                                    current_district = left_items[1]
                            elif len(left_items) >= 3:
                                # Standard full row: [Sl.No, State, District]
                                current_state = left_items[1]
                                current_district = left_items[2]
                                
                            row_dict['state'] = current_state if current_state else ""
                            row_dict['district'] = current_district if current_district else ""
                            
                            extracted_rows.append(row_dict)
                            
                        except IndexError as e:
                            logger.debug(f"Row structure too fragmented: {cells}")
                            
    except Exception as e:
        logger.error(f"Error extracting {pdf_path}: {e}")
    
    logger.debug(f"Extracted {len(extracted_rows)} rows from {pdf_path}")
    return extracted_rows


def clean_extracted_value(value: str, column_type: str) -> Any:
    """
    Clean extracted values based on column type.
    
    Args:
        value: Raw string value
        column_type: Type of column (cases, deaths, date, etc.)
    
    Returns:
        Cleaned value
    """
    if not value or str(value).strip() == '':
        return None
    
    value = str(value).strip()
    
    # Handle numeric columns
    if column_type in ['cases', 'deaths']:
        # Remove non-numeric characters except + and ~
        value = re.sub(r'[^\d+\-~]', '', value)
        
        # Handle "45+" or "~100" patterns
        if '+' in value:
            try:
                return int(value.replace('+', ''))
            except:
                return None
        elif '~' in value:
            try:
                return int(value.replace('~', ''))
            except:
                return None
        else:
            try:
                return int(value) if value else None
            except:
                return None
    
    # Handle date columns
    elif column_type in ['start_date', 'report_date']:
        # Try common date formats
        date_formats = [
            '%d-%m-%Y', '%d/%m/%Y', '%d.%m.%Y',
            '%d-%m-%y', '%d/%m/%y', '%d.%m.%y',
            '%Y-%m-%d', '%Y/%m/%d'
        ]
        
        for fmt in date_formats:
            try:
                return datetime.strptime(value, fmt).date().isoformat()
            except:
                continue
        
        # If no format matches, return raw value
        return value
    
    # Default: return string with extra whitespace removed
    return ' '.join(value.split())


def extract_all_pdfs(
    year_start: int = 2012,
    year_end: int = 2025,
    raw_data_dir: str = "data/raw"
) -> pd.DataFrame:
    """
    Extract tables from all downloaded PDFs.
    
    Args:
        year_start: First year to process
        year_end: Last year to process
        raw_data_dir: Directory containing raw PDFs
    
    Returns:
        DataFrame with all extracted data
    """
    if year_end > 2025:
        raise ValueError(f"Year {year_end} exceeds maximum allowed year (2025)")
    
    # Create output directory
    os.makedirs("data/extracted", exist_ok=True)
    
    all_rows = []
    stats = {
        'total_pdfs': 0,
        'successful': 0,
        'failed': 0,
        'total_rows': 0
    }
    
    # Find all PDF files
    pdf_files = []
    for year in range(year_start, year_end + 1):
        year_dir = os.path.join(raw_data_dir, str(year))
        if not os.path.exists(year_dir):
            logger.warning(f"Year directory not found: {year_dir}")
            continue
        
        for filename in os.listdir(year_dir):
            if filename.lower().endswith('.pdf'):
                pdf_path = os.path.join(year_dir, filename)
                # Extract week number from filename
                week_match = re.search(r'week_(\d+)', filename)
                if week_match:
                    week = int(week_match.group(1))
                else:
                    week_match = re.search(r'(\d+)', filename)
                    week = int(week_match.group(1)) if week_match else 1
                
                pdf_files.append((year, week, pdf_path))
    
    stats['total_pdfs'] = len(pdf_files)
    logger.info(f"Found {stats['total_pdfs']} PDF files to process")
    
    if not pdf_files:
        logger.warning("No PDF files found to extract")
        return pd.DataFrame()
    
    # Process each PDF
    for year, week, pdf_path in tqdm(pdf_files, desc="Extracting PDFs"):
        try:
            rows = extract_with_pdfplumber(pdf_path, year, week)
            if rows:
                all_rows.extend(rows)
                stats['successful'] += 1
                stats['total_rows'] += len(rows)
                logger.debug(f"Extracted {len(rows)} rows from {pdf_path}")
            else:
                stats['failed'] += 1
                logger.warning(f"No rows extracted from {pdf_path}")
        except Exception as e:
            stats['failed'] += 1
            logger.error(f"Failed to extract {pdf_path}: {e}")
    
    # Convert to DataFrame
    if not all_rows:
        logger.warning("No data extracted from any PDF")
        return pd.DataFrame()
    
    df = pd.DataFrame(all_rows)
    
    # Clean column values
    for col in df.columns:
        if col in KNOWN_HEADERS:
            df[col] = df[col].apply(lambda x: clean_extracted_value(x, col))
    
    # Save raw extracted data
    output_path = os.path.join("data", "extracted", "raw_extracted.csv")
    df.to_csv(output_path, index=False, encoding='utf-8')
    
    # Save extraction statistics
    stats['timestamp'] = datetime.now().isoformat()
    stats['output_path'] = output_path
    stats['dataframe_shape'] = df.shape
    
    stats_path = os.path.join("data", "extracted", "extraction_stats.json")
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    
    logger.info(f"Extraction completed:")
    logger.info(f"  PDFs: {stats['successful']}/{stats['total_pdfs']} successful")
    logger.info(f"  Rows extracted: {stats['total_rows']}")
    logger.info(f"  DataFrame shape: {df.shape}")
    logger.info(f"  Raw data saved to: {output_path}")
    logger.info(f"  Stats saved to: {stats_path}")
    
    return df


def main():
    """Main function for standalone execution."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Extract tables from IDSP PDF reports")
    parser.add_argument("--start-year", type=int, default=2012, help="Start year (default: 2012)")
    parser.add_argument("--end-year", type=int, default=2025, help="End year (default: 2025)")
    parser.add_argument("--input-dir", type=str, default="data/raw", help="Input directory with PDFs")
    
    args = parser.parse_args()
    
    print(f"Starting PDF extraction for years {args.start_year}-{args.end_year}")
    print(f"Input directory: {args.input_dir}")
    
    try:
        df = extract_all_pdfs(args.start_year, args.end_year, args.input_dir)
        
        if df.empty:
            print("No data extracted")
            return 1
        
        print(f"\nExtraction Summary:")
        print(f"  Total rows: {len(df)}")
        print(f"  Columns: {len(df.columns)}")
        print(f"  Column names: {', '.join(df.columns[:10])}{'...' if len(df.columns) > 10 else ''}")
        print(f"\nData saved to: data/extracted/raw_extracted.csv")
        
        # Show sample
        print(f"\nSample data (first 3 rows):")
        print(df.head(3).to_string())
        
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())