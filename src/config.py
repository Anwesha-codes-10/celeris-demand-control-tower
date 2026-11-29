"""Central configuration: paths, canonical labels, and every tunable pipeline assumption.

Importing this module creates the output folders (mkdir parents, exist_ok).
Change an assumption here, not in clean.py, anomalies.py, features.py, or forecast.py.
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
HIERARCHY_RECONCILIATION = SUMMARY_DIR / "hierarchy_reconciliation.parquet"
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

# --------------------------------------------------------------------------- Stage 2: anomalies & stockouts (EASY TO CHANGE)
# Seasonal baseline estimation (level-adjusted seasonal expectation per SKU-Region)
MIN_OBS_FOR_SEASONAL = 3            # min clean positive obs per (SKU_ID, Region, Month) before family fallback
SEASONAL_FACTOR_CLIP = (0.4, 2.5)   # bounds on monthly seasonal multiplier
SEASONAL_LEVEL_WINDOW = 13          # centered rolling median window (months) on deseasonalised demand

# Unlisted stockout detection
UNLISTED_STOCKOUT_MIN_BASELINE = 5.0    # ignore tiny/intermittent baselines below this unit level
UNLISTED_STOCKOUT_DROP_RATIO = 0.55     # Units_Sold < ratio * seasonal_expected triggers drop check
UNLISTED_SEVERE_DROP_RATIO = 0.35       # severe drop ratio for non-intermittent series without event/catch-up
UNLISTED_STOCKOUT_MAX_ZERO_FRAC = 0.25  # max historical zero-order share to flag standalone severe drops
BACKORDER_CATCHUP_RATIO = 1.25          # t+1 Units_Sold >= ratio * seasonal_expected(t+1) indicates catch-up

# Stage 2 decimal/scale residual check (for extreme unfixed Spike_Candidate or x0.1/x0.01 drops)
STAGE2_SCALE_HIGH_REL = 8.0             # >= 8x seasonal_expected with exact 10/100 factor -> ERROR_unit_scale
STAGE2_SCALE_LOW_MAX_REL = 0.12         # <= 0.12x seasonal_expected where *10 or *100 lands in plausible band
STAGE2_SCALE_MIN_BASELINE = 20.0        # min baseline to avoid false x0.1 detection on small series

# Robust z-score (MAD) & IQR residual thresholds
ROBUST_Z_THRESHOLD = 4.5                # |modified z-score| on log1p residuals
IQR_MULTIPLIER = 2.5                    # Tukey fence multiplier on family-region log residuals

# Event-based anomaly classification
EARLY_BUYING_MIN_PRICE_HIKE_PCT = 3.0   # Jan price hike % required to classify Nov/Dec surge as REAL_early_buying
EARLY_BUYING_SURGE_RATIO = 1.35         # Nov/Dec Units_Sold >= ratio * seasonal_expected
EVENT_IMPACT_LOW_RATIO = 0.75           # drop threshold under Holiday / Disruption / Logistics / Customer Event
EVENT_IMPACT_HIGH_RATIO = 1.35          # surge threshold under Holiday / Event

# Structural breaks, ordering-cycle changes, and lost accounts
STRUCTURAL_BREAK_WINDOW = 6             # trailing vs forward window (months)
STRUCTURAL_BREAK_MIN_OBS = 4            # min valid obs per side
STRUCTURAL_BREAK_RATIO = 1.8            # >= 1.8x up or <= 1/1.8 down sustained shift
CYCLE_WINDOW = 12                       # trailing vs forward window (months) for ADI comparison
CYCLE_ADI_DELTA = 0.75                  # min change in ADI (avg inter-demand interval)
CYCLE_ZERO_FRAC_DELTA = 0.25            # min change in zero-order fraction
LOST_ACCOUNT_MIN_PRIOR_POS = 6          # min positive months before zero streak
LOST_ACCOUNT_MIN_ZERO_TAIL = 6          # min consecutive trailing zero months at DATA_END

# Master-data conflicts (Business Rule 5: no sales before Launch_Date or after EOL_Date)
#   "zero_all"      -> set Units_Unconstrained = 0 on all out-of-lifecycle rows
#   "smart_launch"  -> zero after EOL; before Launch, zero if <=2 months early (pilot), keep if >=3 months (master date wrong)
LIFECYCLE_CONFLICT_POLICY = "smart_launch"
LIFECYCLE_PILOT_MONTHS = 2

# Optional IsolationForest (explicitly skipped by default; rules + MAD z-score + IQR cover domain anomalies transparently)
USE_ISOLATION_FOREST = False

# --------------------------------------------------------------------------- Stage 3: features & forecasting (EASY TO CHANGE)
BACKTEST_HORIZON = 19                   # forecast horizon (months)
BACKTEST_ORIGINS = ["2023-08", "2025-03"]  # rolling-origin cutoffs (each evaluates 19 months; add "2024-06" for 3 folds)
TRAIN_ORIGIN_STRIDE_MONTHS = 6          # spacing of historical training origins for multi-origin direct-horizon LightGBM
MACRO_LAGS = (1, 2, 3, 4, 5, 6)         # macro indicator lags (months)
ONE_OFF_SAMPLE_WEIGHT = 0.2             # training sample weight for REAL_one_off_order rows
ONE_OFF_LAG_CAP_MULT = 2.0              # cap one-off spikes at mult * Seasonal_Expected when building lag stats
COLD_START_MIN_OBS = 3                  # fewer observed months at origin -> blend predecessor/segment prior
EOL_TAPER_MONTHS = 3                    # linear taper window leading into EOL_Date
TSB_ALPHA_D = 0.2                       # TSB demand smoothing parameter
TSB_ALPHA_P = 0.2                       # TSB inter-demand probability smoothing parameter
LGBM_TWEEDIE_POWER = 1.35               # Tweedie variance power (1 < p < 2 for zero-inflated demand)
LGBM_BLEND_WEIGHT = 0.65                # LightGBM weight in LGBM + best-baseline blend candidate
SEGMENT_SELECT_MIN_WAPE_GAIN = 0.002    # min WAPE improvement over best baseline to override per family
LGBM_PARAMS = {
    "n_estimators": 400,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 40,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "random_state": SEED,
    "n_jobs": -1,
    "verbose": -1,
}