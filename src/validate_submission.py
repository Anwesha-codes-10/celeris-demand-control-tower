"""Stage 3 - strict validation of outputs/forecasts/submission.csv and forecast.parquet.

Run:  python -m src.validate_submission
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src import clean
from src import config as cfg

log = logging.getLogger("celeris.validate")

EXPECTED_COLS = ["Date", "SKU_ID", "Region", "Units_Sold_Forecast"]
EXPECTED_MONTHS = set(pd.date_range(cfg.FORECAST_START + "-01", cfg.FORECAST_END + "-01", freq="MS").strftime("%Y-%m"))


def validate(
    submission_path: Path = cfg.SUBMISSION_CSV,
    test_path: Path = cfg.TEST_CSV,
    forecast_path: Path | None = cfg.FORECAST_PARQUET,
    master_path: Path | None = cfg.SKU_MASTER_CLEAN,
) -> dict:
    if not submission_path.exists():
        raise FileNotFoundError(f"Submission CSV not found: {submission_path}")
    if not test_path.exists():
        raise FileNotFoundError(f"Test CSV not found: {test_path}")

    sub_raw = pd.read_csv(submission_path, dtype=str, keep_default_na=False)
    if list(sub_raw.columns) != EXPECTED_COLS:
        raise ValueError(f"Invalid submission columns: {list(sub_raw.columns)} != expected {EXPECTED_COLS}")

    for c in EXPECTED_COLS:
        blank = sub_raw[c].str.strip().eq("")
        if blank.any():
            raise ValueError(f"Found {int(blank.sum())} blank/null values in submission column '{c}'")

    # Verify integer Units_Sold_Forecast (no floats, no NaNs, >= 0)
    if not sub_raw["Units_Sold_Forecast"].str.fullmatch(r"\d+").all():
        bad = sub_raw.loc[~sub_raw["Units_Sold_Forecast"].str.fullmatch(r"\d+"), "Units_Sold_Forecast"].head(5).tolist()
        raise ValueError(f"Units_Sold_Forecast must contain non-negative integers only; invalid samples: {bad}")

    sub = pd.read_csv(submission_path)
    if not pd.api.types.is_integer_dtype(sub["Units_Sold_Forecast"]):
        raise ValueError(f"Units_Sold_Forecast dtype must be integer, got {sub['Units_Sold_Forecast'].dtype}")
    if (sub["Units_Sold_Forecast"] < 0).any():
        raise ValueError("Units_Sold_Forecast contains negative values")

    test_df = pd.read_csv(test_path, dtype=str, keep_default_na=False)
    if len(sub) != len(test_df):
        raise ValueError(f"Row count mismatch: submission={len(sub)} vs test.csv={len(test_df)}")

    # Normalise test keys safely in case raw test has formatting variants
    t_dates = clean.parse_month(test_df["Date"])
    t_ym = clean.month_start(t_dates["year"], t_dates["month"]).dt.strftime("%Y-%m")
    t_sku = clean.normalise_sku(test_df["SKU_ID"])
    t_reg = clean.normalise_category(test_df["Region"], cfg.REGION_MAP)

    if sub.duplicated(["Date", "SKU_ID", "Region"]).any():
        n_dup = int(sub.duplicated(["Date", "SKU_ID", "Region"]).sum())
        raise ValueError(f"Submission contains {n_dup} duplicate (Date, SKU_ID, Region) keys")

    sub_months = set(sub["Date"].astype(str))
    if sub_months != EXPECTED_MONTHS:
        missing_m = sorted(EXPECTED_MONTHS - sub_months)
        extra_m = sorted(sub_months - EXPECTED_MONTHS)
        raise ValueError(f"Forecast months mismatch: missing={missing_m}, extra={extra_m}")

    sub_keys = set(zip(sub["Date"].astype(str), sub["SKU_ID"].astype(str), sub["Region"].astype(str)))
    test_keys = set(zip(t_ym.astype(str), t_sku.astype(str), t_reg.astype(str)))
    if sub_keys != test_keys:
        missing_k = list(test_keys - sub_keys)[:5]
        extra_k = list(sub_keys - test_keys)[:5]
        raise ValueError(f"Key set mismatch vs test.csv: missing_sample={missing_k}, extra_sample={extra_k}")

    result = {
        "rows": int(len(sub)),
        "months": len(sub_months),
        "total_units_forecast": int(sub["Units_Sold_Forecast"].sum()),
        "zero_rows": int((sub["Units_Sold_Forecast"] == 0).sum()),
    }

    # Optional deeper checks on forecast.parquet
    if forecast_path is not None and forecast_path.exists():
        fc = pd.read_parquet(forecast_path)
        if len(fc) != len(sub):
            raise ValueError(f"forecast.parquet rows ({len(fc)}) != submission rows ({len(sub)})")
        required_fc = {"Date", "SKU_ID", "Region", "P10", "P50", "P90", "Product_Family", "Business_Unit"}
        missing_fc = required_fc - set(fc.columns)
        if missing_fc:
            raise ValueError(f"forecast.parquet missing columns: {sorted(missing_fc)}")
        if (fc["P10"] < 0).any() or (fc["P10"] > fc["P50"]).any() or (fc["P50"] > fc["P90"]).any():
            raise ValueError("Quantile monotonicity violated in forecast.parquet (expected 0 <= P10 <= P50 <= P90)")

        # Bottom-up hierarchy check
        sku_sum = int(fc["P50"].sum())
        fam_sum = int(fc.groupby(["Date", "Product_Family"])["P50"].sum().sum())
        bu_sum = int(fc.groupby(["Date", "Business_Unit"])["P50"].sum().sum())
        reg_sum = int(fc.groupby(["Date", "Region"])["P50"].sum().sum())
        if not (sku_sum == fam_sum == bu_sum == reg_sum):
            raise ValueError(f"Hierarchy sums diverge: sku={sku_sum}, fam={fam_sum}, bu={bu_sum}, reg={reg_sum}")

        # Lifecycle hard-zero check
        if master_path is not None and master_path.exists():
            mm = pd.read_parquet(master_path).set_index("SKU_ID")
            fc_dt = pd.to_datetime(fc["Date"])
            launch = pd.to_datetime(fc["SKU_ID"].map(mm["Launch_Date"]))
            eol = pd.to_datetime(fc["SKU_ID"].map(mm["EOL_Date"]))
            bad_lc = ((launch.notna() & (fc_dt < launch)) | (eol.notna() & (fc_dt > eol))) & (fc["P50"] > 0)
            if bad_lc.any():
                raise ValueError(f"Found {int(bad_lc.sum())} positive forecast rows outside SKU lifecycle [Launch_Date, EOL_Date]")

        result["p10_total"] = int(fc["P10"].sum())
        result["p50_total"] = int(fc["P50"].sum())
        result["p90_total"] = int(fc["P90"].sum())

    return result


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    try:
        res = validate()
    except (FileNotFoundError, ValueError) as exc:
        log.error("VALIDATION FAILED: %s", exc)
        return 1
    log.info("VALIDATION PASSED: %s", res)
    return 0


if __name__ == "__main__":
    sys.exit(main())