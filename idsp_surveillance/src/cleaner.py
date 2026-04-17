"""
Data Cleaning and Normalization for IDSP Outbreak Data

This module cleans and normalizes the raw extracted data from PDFs.
The most critical part is disease name normalization (246+ raw names → ~20 categories).
"""

import os
import json
import re
import logging
import argparse
from typing import Dict, List, Optional, Any, Union
from datetime import datetime, date
import pandas as pd
import numpy as np

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("logs/cleaning.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Comprehensive disease mapping (246+ raw names → ~20 categories)
# Based on IDSP P-form surveillance list and common variations
DISEASE_MAPPING = {
    # Acute Diarrheal Disease (ADD) - ~26% of all outbreaks
    "add": "Acute Diarrheal Disease",
    "acute diarrhoeal disease": "Acute Diarrheal Disease",
    "acute diarrheal disease": "Acute Diarrheal Disease",
    "acute diarrhoea": "Acute Diarrheal Disease",
    "acute diarrhea": "Acute Diarrheal Disease",
    "gastroenteritis": "Acute Diarrheal Disease",
    "acute gastroenteritis": "Acute Diarrheal Disease",
    "aw diarrhoea": "Acute Diarrheal Disease",
    "diarrhoea": "Acute Diarrheal Disease",
    "diarrhea": "Acute Diarrheal Disease",
    "diarrhoeal": "Acute Diarrheal Disease",
    "diarrheal": "Acute Diarrheal Disease",
    "add/ge": "Acute Diarrheal Disease",
    "ge/add": "Acute Diarrheal Disease",
    
    # Dengue - ~13% of all outbreaks
    "dengue": "Dengue",
    "dengue fever": "Dengue",
    "suspected dengue": "Dengue",
    "dhf": "Dengue",  # Dengue Hemorrhagic Fever
    "dss": "Dengue",  # Dengue Shock Syndrome
    "dengue/dhf": "Dengue",
    "dengue/dhf/dss": "Dengue",
    
    # Chickenpox - ~21% of all outbreaks
    "chickenpox": "Chickenpox",
    "chicken pox": "Chickenpox",
    "varicella": "Chickenpox",
    "chicken pox/varicella": "Chickenpox",
    
    # Food Poisoning - ~16% of all outbreaks
    "food poisoning": "Food Poisoning",
    "suspected food poisoning": "Food Poisoning",
    "foodborne": "Food Poisoning",
    "food borne": "Food Poisoning",
    
    # Measles - ~6% of all outbreaks
    "measles": "Measles",
    "suspected measles": "Measles",
    "rubella": "Measles",
    "measles/rubella": "Measles",
    
    # Cholera - ~6% of all outbreaks
    "cholera": "Cholera",
    "suspected cholera": "Cholera",
    "vibrio cholerae": "Cholera",
    
    # Hepatitis
    "hepatitis a": "Hepatitis",
    "hepatitis e": "Hepatitis",
    "hepatitis a and e": "Hepatitis",
    "viral hepatitis": "Hepatitis",
    "jaundice": "Hepatitis",
    "hepatitis": "Hepatitis",
    
    # Typhoid/Enteric Fever
    "typhoid": "Typhoid",
    "enteric fever": "Typhoid",
    "suspected typhoid": "Typhoid",
    
    # Malaria
    "malaria": "Malaria",
    "suspected malaria": "Malaria",
    "plasmodium": "Malaria",
    
    # Chikungunya
    "chikungunya": "Chikungunya",
    "chikv": "Chikungunya",
    
    # Encephalitis
    "acute encephalitis syndrome": "Encephalitis",
    "aes": "Encephalitis",
    "japanese encephalitis": "Encephalitis",
    "encephalitis": "Encephalitis",
    
    # Meningitis
    "meningitis": "Meningitis",
    "meningococcal": "Meningitis",
    
    # Diphtheria
    "diphtheria": "Diphtheria",
    
    # Pertussis (Whooping Cough)
    "pertussis": "Pertussis",
    "whooping cough": "Pertussis",
    
    # Influenza
    "influenza": "Influenza",
    "h1n1": "Influenza",
    "swine flu": "Influenza",
    "influenza like illness": "Influenza",
    "ili": "Influenza",
    
    # Acute Respiratory Infection
    "ari": "Acute Respiratory Infection",
    "acute respiratory infection": "Acute Respiratory Infection",
    "pneumonia": "Acute Respiratory Infection",
    
    # Leptospirosis
    "leptospirosis": "Leptospirosis",
    
    # Scrub Typhus
    "scrub typhus": "Scrub Typhus",
    
    # Acute Flaccid Paralysis
    "acute flaccid paralysis": "Acute Flaccid Paralysis",
    "afp": "Acute Flaccid Paralysis",
    
    # Fever of Unknown Origin
    "fever of unknown origin": "Fever of Unknown Origin",
    "fuo": "Fever of Unknown Origin",
    
    # Other/Unknown (catch-all)
    "other": "Other",
    "unknown": "Other",
    "not specified": "Other",
    "miscellaneous": "Other",
}

# State/UT name normalization
STATE_MAPPING = {
    # Standardize variations
    "andaman & nicobar islands": "Andaman and Nicobar Islands",
    "andaman and nicobar islands": "Andaman and Nicobar Islands",
    "andaman & nicobar": "Andaman and Nicobar Islands",
    "andhra pradesh": "Andhra Pradesh",
    "arunachal pradesh": "Arunachal Pradesh",
    "assam": "Assam",
    "bihar": "Bihar",
    "chandigarh": "Chandigarh",
    "chhattisgarh": "Chhattisgarh",
    "dadra & nagar haveli": "Dadra and Nagar Haveli",
    "dadra and nagar haveli": "Dadra and Nagar Haveli",
    "daman & diu": "Daman and Diu",
    "daman and diu": "Daman and Diu",
    "delhi": "Delhi",
    "nct of delhi": "Delhi",
    "goa": "Goa",
    "gujarat": "Gujarat",
    "haryana": "Haryana",
    "himachal pradesh": "Himachal Pradesh",
    "jammu & kashmir": "Jammu and Kashmir",
    "jammu and kashmir": "Jammu and Kashmir",
    "jharkhand": "Jharkhand",
    "karnataka": "Karnataka",
    "kerala": "Kerala",
    "ladakh": "Ladakh",
    "lakshadweep": "Lakshadweep",
    "madhya pradesh": "Madhya Pradesh",
    "maharashtra": "Maharashtra",
    "manipur": "Manipur",
    "meghalaya": "Meghalaya",
    "mizoram": "Mizoram",
    "nagaland": "Nagaland",
    "odisha": "Odisha",
    "orissa": "Odisha",  # Old name
    "puducherry": "Puducherry",
    "pondicherry": "Puducherry",  # Old name
    "punjab": "Punjab",
    "rajasthan": "Rajasthan",
    "sikkim": "Sikkim",
    "tamil nadu": "Tamil Nadu",
    "telangana": "Telangana",
    "tripura": "Tripura",
    "uttar pradesh": "Uttar Pradesh",
    "uttarakhand": "Uttarakhand",
    "uttaranchal": "Uttarakhand",  # Old name
    "west bengal": "West Bengal",
    
    # Common abbreviations
    "ap": "Andhra Pradesh",
    "ar": "Arunachal Pradesh",
    "as": "Assam",
    "br": "Bihar",
    "ch": "Chandigarh",
    "cg": "Chhattisgarh",
    "dn": "Dadra and Nagar Haveli",
    "dd": "Daman and Diu",
    "dl": "Delhi",
    "ga": "Goa",
    "gj": "Gujarat",
    "hr": "Haryana",
    "hp": "Himachal Pradesh",
    "jk": "Jammu and Kashmir",
    "jh": "Jharkhand",
    "ka": "Karnataka",
    "kl": "Kerala",
    "la": "Ladakh",
    "ld": "Lakshadweep",
    "mp": "Madhya Pradesh",
    "mh": "Maharashtra",
    "mn": "Manipur",
    "ml": "Meghalaya",
    "mz": "Mizoram",
    "nl": "Nagaland",
    "or": "Odisha",
    "py": "Puducherry",
    "pb": "Punjab",
    "rj": "Rajasthan",
    "sk": "Sikkim",
    "tn": "Tamil Nadu",
    "ts": "Telangana",
    "tr": "Tripura",
    "up": "Uttar Pradesh",
    "uk": "Uttarakhand",
    "wb": "West Bengal",
}


def normalize_disease_name(raw_name: str) -> str:
    """
    Normalize disease names using the DISEASE_MAPPING dictionary.
    
    Args:
        raw_name: Raw disease name from PDF
    
    Returns:
        Normalized disease name, or "Other" if not found
    """
    if not raw_name or pd.isna(raw_name):
        return "Other"
    
    # Clean the raw name
    name = str(raw_name).strip().lower()
    name = re.sub(r'[^\w\s/&-]', '', name)  # Remove special chars
    name = ' '.join(name.split())  # Normalize whitespace
    
    # Direct lookup
    if name in DISEASE_MAPPING:
        return DISEASE_MAPPING[name]
    
    # Try partial matches
    for key, value in DISEASE_MAPPING.items():
        if key in name or name in key:
            return value
    
    # Try removing common prefixes/suffixes
    name_parts = name.split()
    for part in name_parts:
        if part in DISEASE_MAPPING:
            return DISEASE_MAPPING[part]
    
    # Check for combined diseases (e.g., "Dengue/Chikungunya")
    if '/' in name:
        parts = name.split('/')
        for part in parts:
            part = part.strip()
            if part in DISEASE_MAPPING:
                return DISEASE_MAPPING[part]
    
    logger.debug(f"Disease name '{raw_name}' not found in mapping, categorized as 'Other'")
    return "Other"


def normalize_state_name(raw_state: str) -> str:
    """
    Normalize state/UT names using the STATE_MAPPING dictionary.
    
    Args:
        raw_state: Raw state name from PDF
    
    Returns:
        Normalized state name, or original if not found
    """
    if not raw_state or pd.isna(raw_state):
        return "Unknown"
    
    # Clean the raw state
    state = str(raw_state).strip().lower()
    state = re.sub(r'[^\w\s&]', '', state)  # Remove special chars
    state = ' '.join(state.split())  # Normalize whitespace
    
    # Direct lookup
    if state in STATE_MAPPING:
        return STATE_MAPPING[state]
    
    # Try partial matches
    for key, value in STATE_MAPPING.items():
        if key in state or state in key:
            return value
    
    # Return original with title case
    return raw_state.title()


def clean_cases(raw_value: Union[str, int, float]) -> Optional[int]:
    """
    Clean case count values.
    
    Args:
        raw_value: Raw value from PDF (could be "45+", "~100", "1,234", etc.)
    
    Returns:
        Integer case count, or None if invalid
    """
    if pd.isna(raw_value):
        return None
    
    try:
        # Convert to string and clean
        value_str = str(raw_value).strip()
        
        # Remove commas and other non-numeric characters (except + and ~)
        value_str = re.sub(r'[^\d+\-~]', '', value_str)
        
        # Handle empty strings
        if not value_str:
            return None
        
        # Handle "45+" pattern
        if '+' in value_str:
            return int(value_str.replace('+', ''))
        
        # Handle "~100" pattern
        if '~' in value_str:
            return int(value_str.replace('~', ''))
        
        # Handle ranges like "10-20" (take the first value)
        if '-' in value_str:
            parts = value_str.split('-')
            if parts[0]:
                return int(parts[0])
            else:
                return None
        
        # Regular integer
        return int(value_str)
    
    except (ValueError, TypeError):
        logger.debug(f"Could not parse case value: {raw_value}")
        return None


def clean_deaths(raw_value: Union[str, int, float]) -> Optional[int]:
    """
    Clean death count values.
    
    Args:
        raw_value: Raw value from PDF
    
    Returns:
        Integer death count, or None if invalid
    """
    # Use same logic as cases
    return clean_cases(raw_value)


def clean_date(raw_value: Any, year: int, week: int) -> Optional[str]:
    """
    Clean date values with multiple format attempts.
    
    Args:
        raw_value: Raw date string from PDF
        year: Year of the report (fallback)
        week: Week of the report (fallback)
    
    Returns:
        ISO format date string (YYYY-MM-DD), or None if invalid
    """
    if not raw_value or pd.isna(raw_value) or str(raw_value).strip() == '':
        # If no date, reconstruct from year and week (Monday of that week)
        try:
            # Approximate: Week 1 starts on first Monday of January
            # Simple approximation: January 1 + (week-1)*7 days
            date_obj = datetime(year, 1, 1)
            # Adjust to Monday of week 1
            while date_obj.weekday() != 0:  # 0 = Monday
                date_obj = date_obj.replace(day=date_obj.day + 1)
            # Add weeks
            date_obj = date_obj.replace(day=date_obj.day + (week - 1) * 7)
            return date_obj.date().isoformat()
        except:
            return None
    
    value_str = str(raw_value).strip()
    
    # Common date formats in IDSP data
    date_formats = [
        '%d-%m-%Y', '%d/%m/%Y', '%d.%m.%Y',  # DD-MM-YYYY
        '%d-%m-%y', '%d/%m/%y', '%d.%m.%y',  # DD-MM-YY
        '%Y-%m-%d', '%Y/%m/%d', '%Y.%m.%d',  # YYYY-MM-DD
        '%d %b %Y', '%d %B %Y',  # 01 Jan 2020
        '%b %d, %Y', '%B %d, %Y',  # Jan 01, 2020
    ]
    
    for fmt in date_formats:
        try:
            date_obj = datetime.strptime(value_str, fmt)
            return date_obj.date().isoformat()
        except ValueError:
            continue
    
    # Try to extract date from mixed strings
    date_patterns = [
        r'(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})',
        r'(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})',
    ]
    
    for pattern in date_patterns:
        match = re.search(pattern, value_str)
        if match:
            groups = match.groups()
            if len(groups) == 3:
                try:
                    # Try to parse as DD-MM-YYYY or YYYY-MM-DD
                    if len(groups[2]) == 4:  # YYYY-MM-DD
                        date_obj = datetime(int(groups[0]), int(groups[1]), int(groups[2]))
                    else:  # DD-MM-YY or DD-MM-YYYY
                        day, month, year_part = map(int, groups)
                        if year_part < 100:  # 2-digit year
                            year_full = 2000 + year_part if year_part < 50 else 1900 + year_part
                        else:
                            year_full = year_part
                        date_obj = datetime(year_full, month, day)
                    return date_obj.date().isoformat()
                except:
                    continue
    
    logger.debug(f"Could not parse date: {raw_value}, using year-week approximation")
    return None


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle duplicate records (e.g., "Follow Up"/"Late" status).
    
    IDSP reports sometimes include duplicate entries for the same outbreak
    with different statuses (e.g., "Follow Up", "Late", "Under Surveillance").
    This function identifies and removes duplicates, keeping only the most
    recent or most complete record.
    
    Strategy:
    1. Group by key fields (state, district, disease, year, week)
    2. For each group, keep the record with the highest cases (most complete)
    3. If cases are equal, keep the one with non-null dates
    4. If still tied, keep the first occurrence
    
    Args:
        df: Raw DataFrame with potential duplicates
        
    Returns:
        DataFrame with duplicates removed
    """
    if df.empty:
        return df
    
    logger.info(f"Before deduplication: {len(df)} records")
    
    # Create a unique key for grouping (excluding status and dates)
    df = df.copy()
    
    # Ensure required columns exist
    required_cols = ['state', 'district', 'disease', 'year', 'week']
    for col in required_cols:
        if col not in df.columns:
            logger.warning(f"Column '{col}' not found, cannot deduplicate")
            return df
    
    # Create a temporary grouping key
    df['_group_key'] = df['state'].astype(str) + '_' + \
                       df['district'].astype(str) + '_' + \
                       df['disease'].astype(str) + '_' + \
                       df['year'].astype(str) + '_' + \
                       df['week'].astype(str)
    
    # Sort by completeness (prefer records with higher case counts, then non-null dates)
    df['_cases_filled'] = df['cases'].fillna(0)
    df['_has_start_date'] = df['outbreak_start_date'].notna()
    df['_has_report_date'] = df['reporting_date'].notna()
    
    # Sort by: cases (desc), has_start_date (desc), has_report_date (desc)
    df_sorted = df.sort_values(
        by=['_cases_filled', '_has_start_date', '_has_report_date'],
        ascending=[False, False, False]
    )
    
    # Keep first record per group (the most complete)
    df_deduped = df_sorted.drop_duplicates(subset='_group_key', keep='first')
    
    # Drop temporary columns
    df_deduped = df_deduped.drop(columns=['_group_key', '_cases_filled', '_has_start_date', '_has_report_date'])
    
    logger.info(f"After deduplication: {len(df_deduped)} records (removed {len(df) - len(df_deduped)} duplicates)")
    
    return df_deduped


def clean_all(input_path: str, output_path: str = None) -> pd.DataFrame:
    """
    Main cleaning pipeline for IDSP outbreak data.
    
    Args:
        input_path: Path to raw extracted CSV file
        output_path: Optional path to save cleaned CSV (default: data/cleaned/idsp_clean.csv)
        
    Returns:
        Cleaned DataFrame
    """
    import os
    
    # Set default output path
    if output_path is None:
        output_path = os.path.join("data", "cleaned", "idsp_clean.csv")
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    logger.info(f"Starting cleaning pipeline for {input_path}")
    
    # Load raw data
    try:
        df = pd.read_csv(input_path)
        logger.info(f"Loaded {len(df)} records from {input_path}")
    except Exception as e:
        logger.error(f"Failed to load {input_path}: {e}")
        raise
    
    # Log initial stats
    initial_rows = len(df)
    logger.info(f"Initial rows: {initial_rows}")
    
    # 1. Ensure required columns exist
    required_columns = ['state', 'district', 'disease', 'cases', 'deaths', 'year', 'week']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        logger.warning(f"Missing columns: {missing_columns}. Attempting to infer from available columns.")
        # Try to map common column names
        column_mapping = {
            'state': ['state', 'State', 'STATE', 'state_ut', 'State/UT'],
            'district': ['district', 'District', 'DISTRICT'],
            'disease': ['disease', 'Disease', 'disease_illness_name', 'Disease/Illness'],
            'cases': ['cases', 'Cases', 'No. of Cases', 'cases_count'],
            'deaths': ['deaths', 'Deaths', 'No. of Deaths', 'deaths_count'],
            'year': ['year', 'Year', 'YEAR'],
            'week': ['week', 'Week', 'WEEK']
        }
        
        for target_col, possible_names in column_mapping.items():
            if target_col not in df.columns:
                for name in possible_names:
                    if name in df.columns:
                        df = df.rename(columns={name: target_col})
                        logger.info(f"Renamed column '{name}' to '{target_col}'")
                        break
    
    # 2. Normalize disease names
    logger.info("Normalizing disease names...")
    if 'disease' in df.columns:
        df['disease_normalized'] = df['disease'].apply(normalize_disease_name)
    else:
        logger.warning("'disease' column not found, skipping disease normalization")
        df['disease_normalized'] = 'Unknown'
    
    # 3. Normalize state names
    logger.info("Normalizing state names...")
    if 'state' in df.columns:
        df['state_normalized'] = df['state'].apply(normalize_state_name)
    else:
        logger.warning("'state' column not found, skipping state normalization")
        df['state_normalized'] = 'Unknown'
    
    # 4. Clean numeric columns
    logger.info("Cleaning cases and deaths...")
    if 'cases' in df.columns:
        df['cases_clean'] = df['cases'].apply(clean_cases)
    else:
        logger.warning("'cases' column not found")
        df['cases_clean'] = None
    
    if 'deaths' in df.columns:
        df['deaths_clean'] = df['deaths'].apply(clean_deaths)
    else:
        logger.warning("'deaths' column not found")
        df['deaths_clean'] = None
    
    # 5. Clean dates
    logger.info("Cleaning dates...")
    if 'outbreak_start_date' in df.columns and 'year' in df.columns and 'week' in df.columns:
        df['outbreak_start_date_clean'] = df.apply(
            lambda row: clean_date(row['outbreak_start_date'], row['year'], row['week']),
            axis=1
        )
    else:
        logger.warning("Missing columns for date cleaning")
        df['outbreak_start_date_clean'] = None
    
    if 'reporting_date' in df.columns and 'year' in df.columns and 'week' in df.columns:
        df['reporting_date_clean'] = df.apply(
            lambda row: clean_date(row['reporting_date'], row['year'], row['week']),
            axis=1
        )
    else:
        df['reporting_date_clean'] = None
    
    # 6. Remove rows where both cases AND deaths are 0 or NaN
    logger.info("Removing rows with both cases and deaths as 0 or NaN...")
    before_filter = len(df)
    
    # Create masks
    cases_null_or_zero = df['cases_clean'].isna() | (df['cases_clean'] == 0)
    deaths_null_or_zero = df['deaths_clean'].isna() | (df['deaths_clean'] == 0)
    
    # Keep rows where either cases OR deaths has a valid non-zero value
    df = df[~(cases_null_or_zero & deaths_null_or_zero)].copy()
    
    after_filter = len(df)
    logger.info(f"Removed {before_filter - after_filter} rows with both cases and deaths as 0/NaN")
    
    # 7. Handle duplicates
    logger.info("Deduplicating records...")
    df = deduplicate(df)
    
    # 8. Save disease mapping to JSON
    mapping_path = os.path.join("data", "cleaned", "disease_mapping.json")
    logger.info(f"Saving disease mapping to {mapping_path}")
    
    # Create reverse mapping (normalized -> list of raw names)
    reverse_mapping = {}
    for raw_name in df['disease'].unique() if 'disease' in df.columns else []:
        if pd.isna(raw_name):
            continue
        normalized = normalize_disease_name(raw_name)
        if normalized not in reverse_mapping:
            reverse_mapping[normalized] = []
        if raw_name not in reverse_mapping[normalized]:
            reverse_mapping[normalized].append(str(raw_name))
    
    # Save mapping
    with open(mapping_path, 'w') as f:
        json.dump(reverse_mapping, f, indent=2, ensure_ascii=False)
    
    # 9. Save cleaned data
    logger.info(f"Saving cleaned data to {output_path}")
    df.to_csv(output_path, index=False)
    
    # 10. Print summary statistics
    logger.info("=" * 50)
    logger.info("CLEANING SUMMARY")
    logger.info("=" * 50)
    logger.info(f"Initial rows: {initial_rows}")
    logger.info(f"Final rows: {len(df)}")
    logger.info(f"Rows removed: {initial_rows - len(df)}")
    
    if 'disease_normalized' in df.columns:
        disease_counts = df['disease_normalized'].value_counts()
        logger.info(f"\nTop 10 diseases after normalization:")
        for disease, count in disease_counts.head(10).items():
            logger.info(f"  {disease}: {count} rows")
    
    if 'state_normalized' in df.columns:
        state_counts = df['state_normalized'].value_counts()
        logger.info(f"\nTop 10 states after normalization:")
        for state, count in state_counts.head(10).items():
            logger.info(f"  {state}: {count} rows")
    
    logger.info(f"\nCases summary:")
    logger.info(f"  Total cases: {df['cases_clean'].sum() if 'cases_clean' in df.columns else 'N/A'}")
    logger.info(f"  Average cases per outbreak: {df['cases_clean'].mean() if 'cases_clean' in df.columns else 'N/A':.1f}")
    
    logger.info(f"\nDeaths summary:")
    logger.info(f"  Total deaths: {df['deaths_clean'].sum() if 'deaths_clean' in df.columns else 'N/A'}")
    logger.info(f"  Outbreaks with deaths: {(df['deaths_clean'] > 0).sum() if 'deaths_clean' in df.columns else 'N/A'}")
    
    logger.info("=" * 50)
    
    return df


def main():
    """Main function for standalone execution."""
    parser = argparse.ArgumentParser(description='Clean IDSP outbreak data')
    parser.add_argument('--input', '-i', type=str,
                       default='data/extracted/raw_extracted.csv',
                       help='Path to raw extracted CSV file')
    parser.add_argument('--output', '-o', type=str,
                       default='data/cleaned/idsp_clean.csv',
                       help='Path to save cleaned CSV file')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Enable verbose logging')
    
    args = parser.parse_args()
    
    if args.verbose:
        logger.setLevel(logging.DEBUG)
    
    # Check if input file exists
    if not os.path.exists(args.input):
        logger.error(f"Input file not found: {args.input}")
        logger.info("Please run the extraction pipeline first (src/extractor.py)")
        return 1
    
    # Run cleaning pipeline
    try:
        cleaned_df = clean_all(args.input, args.output)
        logger.info(f"Cleaning completed successfully!")
        logger.info(f"Output saved to: {args.output}")
        logger.info(f"Disease mapping saved to: data/cleaned/disease_mapping.json")
        return 0
    except Exception as e:
        logger.error(f"Cleaning failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return 1


if __name__ == "__main__":
    exit(main())
