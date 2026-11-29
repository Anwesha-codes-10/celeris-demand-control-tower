"""Central configuration: paths, canonical labels, and every tunable cleaning assumption.

Importing this module creates the output folders (mkdir parents, exist_ok).
Change an assumption here, not in clean.py.
"""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
OUT_DIR = ROOT / "outputs"
CLEANED_DIR = OUT_DIR / "cleaned"
ANOMALY_DIR = OUT_DIR / "anomalies"
FORECAST_DIR = OUT_DIR / "forecasts"
SUMMARY_DIR = OUT_DIR / "summaries"
DOCS_DIR = ROOT / "docs"

for _d in (RAW_DIR, CLEANED_DIR, ANOMALY_DIR, FORECAST_DIR, SUMMARY_DIR, DOCS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# raw inputs
TRAIN_CSV = RAW_DIR / "train.csv"
TEST_CSV = RAW_DIR / "test.csv"
MACRO_CSV = RAW_DIR / "macro_indicators.csv"
SKU_MASTER_CSV = RAW_DIR / "sku_master.csv"
EVENTS_CSV = RAW_DIR / "events_calendar.csv"
STOCKOUTS_CSV = RAW_DIR / "inventory_stockouts.csv"
SAMPLE_SUBMISSION_CSV = RAW_DIR / "sample_submission.csv"
RAW_FILES = [TRAIN_CSV, TEST_CSV, MACRO_CSV, SKU_MASTER_CSV, EVENTS_CSV, STOCKOUTS_CSV, SAMPLE_SUBMISSION_CSV]

# key outputs (exact names required by the brief)
TRAIN_CLEAN = CLEANED_DIR / "train_clean.parquet"
TRAIN_UNCONSTRAINED = CLEANED_DIR / "train_unconstrained.parquet"
MACRO_CLEAN = CLEANED_DIR / "macro_clean.parquet"
ANOMALY_REGISTER = ANOMALY_DIR / "anomaly_register.csv"
FORECAST_PARQUET = FORECAST_DIR / "forecast.parquet"
SUBMISSION_CSV = FORECAST_DIR / "submission.csv"
BACKTEST_METRICS = SUMMARY_DIR / "backtest_metrics.parquet"
DQ_REPORT = OUT_DIR / "data_quality_report.json"
DECISION_LOG = DOCS_DIR / "decision_log.md"

# extra cleaned artefacts (used by later stages)
TEST_CLEAN = CLEANED_DIR / "test_clean.parquet"
SKU_MASTER_CLEAN = CLEANED_DIR / "sku_master_clean.parquet"
EVENTS_CLEAN = CLEANED_DIR / "events_clean.parquet"
STOCKOUTS_CLEAN = CLEANED_DIR / "stockouts_clean.parquet"
PRICE_TABLE = CLEANED_DIR / "price_table.parquet"
QUARANTINE_TRAIN = CLEANED_DIR / "train_quarantine.parquet"
REGION_FILL_LOG = CLEANED_DIR / "region_fill_log.csv"

# --------------------------------------------------------------------------- reproducibility
SEED = 42

# --------------------------------------------------------------------------- time window
DATA_START = "2019-01"          # first valid history month
DATA_END = "2026-10"            # last valid history month
FORECAST_START = "2026-11"
FORECAST_END = "2028-05"

# --------------------------------------------------------------------------- canonical labels
REGIONS = ["North America", "Europe", "Asia Pacific", "India", "Latin America", "Middle East & Africa"]
CHANNELS = ["Direct OEM", "Tier-1 Distributor", "Aftermarket", "Export"]
CUSTOMERS = [
    "Vantara Auto", "Helios Auto Parts", "Orion Driveline", "Quantum Drive Systems",
    "Meridian Assembly", "Apex Tier One", "Solaris Automotive", "Nexon Motor Group",
    "Crestline Manufacturing", "Atlas Mideast Components", "Falcon Gulf Motors", "Kestrel Mobility",
]

# Keys are lower-case with everything except [a-z0-9] removed ("N. America" -> "namerica").
REGION_MAP = {
    "northamerica": "North America", "namerica": "North America", "na": "North America",
    "europe": "Europe", "eu": "Europe",
    "asiapacific": "Asia Pacific", "apac": "Asia Pacific",
    "india": "India",
    "latinamerica": "Latin America", "latam": "Latin America",
    "middleeastafrica": "Middle East & Africa", "middleeastandafrica": "Middle East & Africa",
    "mea": "Middle East & Africa",  # "ME&A" -> "mea"
}
CHANNEL_MAP = {
    "directoem": "Direct OEM", "oemdirect": "Direct OEM",
    "tier1distributor": "Tier-1 Distributor", "t1distributor": "Tier-1 Distributor",
    "aftermarket": "Aftermarket",
    "export": "Export",
}

# --------------------------------------------------------------------------- cleaning assumptions (EASY TO CHANGE)
# Customer names: typos (dropped letters) are matched to the 12 canonical names with difflib.
CUSTOMER_FUZZY_CUTOFF = 0.85    # min similarity (0-1) to accept a fuzzy match
CUSTOMER_AMBIGUITY_GAP = 0.03   # reject if the 2nd-best match is within this similarity of the best

# Date: if the parsed Date falls outside [DATA_START, DATA_END] (e.g. year typo 2062) fall back to Year+Month columns.
DATE_FALLBACK_TO_YEAR_MONTH = True

# Negative Units_Sold. Evidence in the data: |negative| ~ the SKU-region median, i.e. sign errors, not returns.
#   "abs"  -> flip the sign (default)      "null" -> treat as missing
NEGATIVE_UNITS_POLICY = "abs"

# Unit-scale errors (x10 / x100 appended zeros). A value is corrected only if ALL hold:
#   units / SKU-region median >= SCALE_ERR_MIN_REL, units divisible by the factor, and the corrected value
#   lands within SCALE_PLAUSIBLE_RANGE x median. Anything else big stays and is only flagged.
SCALE_ERR_MIN_REL = 5.0
SCALE_PLAUSIBLE_RANGE = (0.25, 4.0)
SCALE_FACTORS = (10, 100)
MIN_OBS_FOR_SKU_REGION_MEDIAN = 5   # fewer positive months -> use SKU-level median
SPIKE_FLAG_REL = 5.0                # unfixed units >= this x median are flagged Spike_Candidate (stage 2 judges them)

# Unit price rebuild: price = SKU-year base price x surcharge factor of that month.
PRICE_TRIM_BAND = (0.8, 1.25)       # rows outside this band around the SKU-year median are treated as errors
CURRENCY_ERROR_REGION = "Europe"      # Jan-Mar 2022 Europe prices sit at ~0.89x USD (EUR booked as USD)
CURRENCY_ERROR_RATIO_BAND = (0.88, 0.90)
PRICE_TOL = 0.01                    # relative tolerance when comparing reported and rebuilt price / revenue

# Region nulls. "unique": fill only when exactly one region is plausible (conservative, default).
#   "mode": if several are plausible take the most frequent    "off": quarantine all null-region rows
REGION_FILL_POLICY = "unique"

# Macro indicators
MACRO_BOUNDS = {"ISM_Manufacturing_PMI": (20.0, 80.0)}  # value outside -> try x10, else set missing then interpolate
MACRO_INTERP_LIMIT = 2                                    # max consecutive months interpolated

# Lifecycle: stage 1 only FLAGS sales outside Launch/EOL; stage 2 decides what to do with them.