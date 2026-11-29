"""Stage 4 - generate pre-aggregated dashboard summary parquets in outputs/summaries/.

Run:  python -m src.summaries
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from src import config as cfg
from src import features as feat_mod

log = logging.getLogger("celeris.summaries")

MONTHLY_TIMELINE = cfg.SUMMARY_DIR / "monthly_timeline.parquet"
SKU_SUMMARY = cfg.SUMMARY_DIR / "sku_summary.parquet"
DATA_HEALTH_ISSUES = cfg.SUMMARY_DIR / "data_health_issues.parquet"
MACRO_LEAD_LAG = cfg.SUMMARY_DIR / "macro_lead_lag.parquet"
WHATIF_GRID = cfg.SUMMARY_DIR / "whatif_grid.parquet"
PLANNER_EXCEPTIONS = cfg.SUMMARY_DIR / "planner_exceptions.parquet"

SUMMARY_OUTPUTS = [
    MONTHLY_TIMELINE,
    SKU_SUMMARY,
    DATA_HEALTH_ISSUES,
    MACRO_LEAD_LAG,
    WHATIF_GRID,
    PLANNER_EXCEPTIONS,
]

WHATIF_SHOCKS: dict[str, list[float]] = {
    "ISM_Manufacturing_PMI": [-5.0, -3.0, -1.0, 0.0, 1.0, 3.0, 5.0],
    "Auto_Production_YoY_Pct": [-0.05, -0.02, 0.0, 0.02, 0.05],
    "Raw_Material_Cost_Index": [-10.0, -5.0, 0.0, 5.0, 10.0],
    "Fuel_Price_Index": [-10.0, -5.0, 0.0, 5.0, 10.0],
    "EV_Adoption_Index": [-5.0, -3.0, 0.0, 3.0, 5.0],
}


def build_monthly_timeline(train_unc: pd.DataFrame, forecast_df: pd.DataFrame) -> pd.DataFrame:
    """Combine history (2019-01..2026-10) and forecast (2026-11..2028-05) on one timeline."""
    dims = ["Date", "Product_Family", "Business_Unit", "Region", "Sales_Channel", "Customer_Name"]

    tr_pl = pl.from_pandas(
        train_unc[
            dims
            + [
                "Units_Sold",
                "Units_Unconstrained",
                "Revenue_USD",
                "Revenue_Unconstrained",
                "Stockout_Listed",
                "Stockout_Suspected",
                "Anomaly_Flag",
            ]
        ]
    ).with_columns(
        pl.col("Date").cast(pl.Datetime("ns")),
        pl.col("Units_Sold").cast(pl.Float64),
        pl.col("Units_Unconstrained").cast(pl.Float64),
        pl.col("Revenue_USD").cast(pl.Float64),
        pl.col("Revenue_Unconstrained").cast(pl.Float64),
    )

    hist_agg = (
        tr_pl.group_by(dims)
        .agg(
            pl.col("Units_Sold").sum().alias("Units_Sold"),
            pl.col("Units_Unconstrained").sum().alias("Units_Unconstrained"),
            pl.col("Revenue_USD").sum().alias("Revenue_Sold_USD"),
            pl.col("Revenue_Unconstrained").sum().alias("Revenue_Unconstrained_USD"),
            pl.col("Stockout_Listed").cast(pl.Int64).sum().alias("Stockout_Listed_Rows"),
            pl.col("Stockout_Suspected").cast(pl.Int64).sum().alias("Stockout_Suspected_Rows"),
            pl.col("Anomaly_Flag").cast(pl.Int64).sum().alias("Anomaly_Rows"),
            (pl.col("Units_Sold") == 0).fill_null(False).cast(pl.Int64).sum().alias("Zero_Order_Rows"),
            pl.len().cast(pl.Int64).alias("Row_Count"),
        )
        .with_columns(
            pl.col("Date").dt.year().cast(pl.Int64).alias("Year"),
            pl.col("Date").dt.month().cast(pl.Int64).alias("Month"),
            pl.lit(False).alias("is_forecast"),
            pl.lit(None, dtype=pl.Float64).alias("P10"),
            pl.lit(None, dtype=pl.Float64).alias("P50"),
            pl.lit(None, dtype=pl.Float64).alias("P90"),
            pl.lit(None, dtype=pl.Float64).alias("Forecast_Revenue_USD"),
        )
    )

    fc_pl = pl.from_pandas(
        forecast_df[dims + ["P10", "P50", "P90", "Revenue_Forecast_USD"]]
    ).with_columns(
        pl.col("Date").cast(pl.Datetime("ns")),
        pl.col("P10").cast(pl.Float64),
        pl.col("P50").cast(pl.Float64),
        pl.col("P90").cast(pl.Float64),
        pl.col("Revenue_Forecast_USD").cast(pl.Float64),
    )

    fc_agg = (
        fc_pl.group_by(dims)
        .agg(
            pl.col("P10").sum().alias("P10"),
            pl.col("P50").sum().alias("P50"),
            pl.col("P90").sum().alias("P90"),
            pl.col("Revenue_Forecast_USD").sum().alias("Forecast_Revenue_USD"),
            (pl.col("P50") == 0).cast(pl.Int64).sum().alias("Zero_Order_Rows"),
            pl.len().cast(pl.Int64).alias("Row_Count"),
        )
        .with_columns(
            pl.col("Date").dt.year().cast(pl.Int64).alias("Year"),
            pl.col("Date").dt.month().cast(pl.Int64).alias("Month"),
            pl.lit(True).alias("is_forecast"),
            pl.lit(None, dtype=pl.Float64).alias("Units_Sold"),
            pl.lit(None, dtype=pl.Float64).alias("Units_Unconstrained"),
            pl.lit(None, dtype=pl.Float64).alias("Revenue_Sold_USD"),
            pl.lit(None, dtype=pl.Float64).alias("Revenue_Unconstrained_USD"),
            pl.lit(0, dtype=pl.Int64).alias("Stockout_Listed_Rows"),
            pl.lit(0, dtype=pl.Int64).alias("Stockout_Suspected_Rows"),
            pl.lit(0, dtype=pl.Int64).alias("Anomaly_Rows"),
        )
    )

    cols = [
        "Date",
        "Year",
        "Month",
        "is_forecast",
        "Product_Family",
        "Business_Unit",
        "Region",
        "Sales_Channel",
        "Customer_Name",
        "Units_Sold",
        "Units_Unconstrained",
        "Revenue_Sold_USD",
        "Revenue_Unconstrained_USD",
        "P10",
        "P50",
        "P90",
        "Forecast_Revenue_USD",
        "Stockout_Listed_Rows",
        "Stockout_Suspected_Rows",
        "Anomaly_Rows",
        "Zero_Order_Rows",
        "Row_Count",
    ]
    out = pl.concat([hist_agg.select(cols), fc_agg.select(cols)], how="vertical").sort(
        ["Date", "Product_Family", "Region", "Sales_Channel", "Customer_Name"]
    )
    return out.to_pandas()


def build_sku_summary(
    train_unc: pd.DataFrame,
    forecast_df: pd.DataFrame,
    master_clean: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate SKU x Region lifecycle, history, and 19-month forecast metrics."""
    tr_pl = pl.from_pandas(
        train_unc[
            [
                "Date",
                "SKU_ID",
                "Region",
                "Customer_Name",
                "Sales_Channel",
                "Units_Sold",
                "Units_Unconstrained",
                "Revenue_Unconstrained",
                "Stockout_Listed",
                "Stockout_Suspected",
            ]
        ]
    ).sort(["SKU_ID", "Region", "Date"])

    hist_sr = tr_pl.group_by(["SKU_ID", "Region"]).agg(
        pl.len().cast(pl.Int64).alias("Hist_Months"),
        (pl.col("Units_Sold") == 0).fill_null(False).cast(pl.Int64).sum().alias("Zero_Months"),
        (pl.col("Stockout_Listed") | pl.col("Stockout_Suspected")).cast(pl.Int64).sum().alias("Stockout_Months"),
        pl.col("Units_Sold").cast(pl.Float64).sum().alias("Hist_Units_Sold"),
        pl.col("Units_Unconstrained").cast(pl.Float64).sum().alias("Hist_Units_Unconstrained"),
        pl.col("Revenue_Unconstrained").cast(pl.Float64).sum().alias("Hist_Revenue_Unconstrained"),
        pl.col("Customer_Name").last().alias("_hist_cust"),
        pl.col("Sales_Channel").last().alias("_hist_chan"),
    )

    fc_pl = pl.from_pandas(
        forecast_df[
            [
                "Date",
                "SKU_ID",
                "Region",
                "Customer_Name",
                "Sales_Channel",
                "P10",
                "P50",
                "P90",
                "Revenue_Forecast_USD",
                "Model_Selected",
            ]
        ]
    ).sort(["SKU_ID", "Region", "Date"])

    fc_sr = fc_pl.group_by(["SKU_ID", "Region"]).agg(
        pl.col("P10").cast(pl.Float64).sum().alias("Forecast_P10"),
        pl.col("P50").cast(pl.Float64).sum().alias("Forecast_P50"),
        pl.col("P90").cast(pl.Float64).sum().alias("Forecast_P90"),
        pl.col("Revenue_Forecast_USD").cast(pl.Float64).sum().alias("Forecast_Revenue_USD"),
        pl.col("Customer_Name").last().alias("_fc_cust"),
        pl.col("Sales_Channel").last().alias("_fc_chan"),
        pl.col("Model_Selected").last().alias("Model_Selected"),
    )

    keys = pl.concat(
        [hist_sr.select(["SKU_ID", "Region"]), fc_sr.select(["SKU_ID", "Region"])], how="vertical"
    ).unique()

    m_pl = pl.from_pandas(
        master_clean[
            [
                "SKU_ID",
                "SKU_Description",
                "Product_Family",
                "Business_Unit",
                "Size_Class",
                "Powertrain_Application",
                "Lifecycle_Status",
                "Launch_Date",
                "EOL_Date",
                "Replaces_SKU",
            ]
        ]
    )

    out = (
        keys.join(m_pl, on="SKU_ID", how="left")
        .join(hist_sr, on=["SKU_ID", "Region"], how="left")
        .join(fc_sr, on=["SKU_ID", "Region"], how="left")
        .with_columns(
            pl.coalesce([pl.col("_fc_cust"), pl.col("_hist_cust")]).alias("Customer_Name"),
            pl.coalesce([pl.col("_fc_chan"), pl.col("_hist_chan")]).alias("Sales_Channel"),
            pl.col("Hist_Months").fill_null(0),
            pl.col("Zero_Months").fill_null(0),
            pl.col("Stockout_Months").fill_null(0),
            pl.col("Hist_Units_Sold").fill_null(0.0),
            pl.col("Hist_Units_Unconstrained").fill_null(0.0),
            pl.col("Hist_Revenue_Unconstrained").fill_null(0.0),
            pl.col("Forecast_P10").fill_null(0.0),
            pl.col("Forecast_P50").fill_null(0.0),
            pl.col("Forecast_P90").fill_null(0.0),
            pl.col("Forecast_Revenue_USD").fill_null(0.0),
        )
        .with_columns(
            pl.when(pl.col("Hist_Months") > 0)
            .then(pl.col("Zero_Months") / pl.col("Hist_Months").cast(pl.Float64))
            .otherwise(0.0)
            .round(4)
            .alias("Zero_Share"),
            pl.when(pl.col("Forecast_P50") > 0)
            .then((pl.col("Forecast_P90") - pl.col("Forecast_P10")) / pl.col("Forecast_P50"))
            .otherwise(0.0)
            .round(4)
            .alias("Uncertainty_Ratio"),
        )
        .drop(["_fc_cust", "_fc_chan", "_hist_cust", "_hist_chan"])
        .sort(["Product_Family", "SKU_ID", "Region"])
    )
    return out.to_pandas()


def build_data_health_table(dq_path: Path = cfg.DQ_REPORT) -> pd.DataFrame:
    """Flatten Stage 1 data-quality issues from outputs/data_quality_report.json."""
    cols = ["file", "issue_type", "category", "rows_affected", "action", "detail"]
    if not dq_path.exists():
        return pd.DataFrame(columns=cols)
    report = json.loads(dq_path.read_text(encoding="utf-8"))
    items = report.get("issues", [])
    if not items:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(items)[cols].copy()
    df["rows_affected"] = pd.to_numeric(df["rows_affected"], errors="coerce").fillna(0).astype("int64")
    return df.sort_values(["rows_affected", "file"], ascending=[False, True]).reset_index(drop=True)


def build_macro_lead_lag(train_unc: pd.DataFrame, macro_clean: pd.DataFrame) -> pd.DataFrame:
    """Compute Pearson correlation between deseasonalised monthly family demand and macro lags 0..6."""
    fam_mo = (
        train_unc.groupby(["Date", "Product_Family"], as_index=False)["Units_Unconstrained"]
        .sum()
        .assign(Date=lambda d: pd.to_datetime(d["Date"]))
    )
    fam_mo["Month"] = fam_mo["Date"].dt.month
    fam_mo["fam_med"] = fam_mo.groupby("Product_Family")["Units_Unconstrained"].transform("median").replace(0, np.nan)
    fam_mo["mo_med"] = fam_mo.groupby(["Product_Family", "Month"])["Units_Unconstrained"].transform("median")
    fam_mo["seas_idx"] = (fam_mo["mo_med"] / fam_mo["fam_med"]).clip(0.5, 2.0).fillna(1.0)
    fam_mo["deseas_units"] = fam_mo["Units_Unconstrained"] / fam_mo["seas_idx"]

    m = macro_clean.copy()
    m["Date"] = pd.to_datetime(m["Date"])
    m = m.sort_values("Date").reset_index(drop=True)

    rows: list[dict] = []
    lags = (0,) + tuple(cfg.MACRO_LAGS)
    for col in feat_mod.MACRO_COLS:
        for lag in lags:
            shifted = m[["Date"]].assign(val=m[col].shift(lag))
            merged = fam_mo.merge(shifted, on="Date", how="inner").dropna(subset=["deseas_units", "val"])
            for fam, g in merged.groupby("Product_Family", sort=True):
                x = g["val"].to_numpy(dtype="float64")
                y = g["deseas_units"].to_numpy(dtype="float64")
                if len(x) >= 12 and np.std(x) > 1e-9 and np.std(y) > 1e-9:
                    corr = float(np.corrcoef(x, y)[0, 1])
                else:
                    corr = 0.0
                rows.append(
                    {
                        "Product_Family": str(fam),
                        "macro_indicator": col,
                        "lag": int(lag),
                        "correlation": round(corr, 4),
                        "abs_correlation": round(abs(corr), 4),
                        "n_months": int(len(x)),
                    }
                )
    return pd.DataFrame(rows)


def build_whatif_grid(
    train_unc: pd.DataFrame,
    forecast_df: pd.DataFrame,
    macro_clean: pd.DataFrame,
    master_clean: pd.DataFrame,
) -> pd.DataFrame:
    """Precompute empirical macro shock sensitivity grid for the dashboard /whatif view."""
    mm = master_clean.set_index("SKU_ID")
    tr = train_unc.copy()
    tr["Date"] = pd.to_datetime(tr["Date"])
    tr["Powertrain_Application"] = tr["SKU_ID"].map(mm["Powertrain_Application"]).fillna("Universal")

    seg_mo = (
        tr.groupby(["Date", "Product_Family", "Powertrain_Application"], as_index=False)["Units_Unconstrained"]
        .sum()
    )
    m = macro_clean.copy()
    m["Date"] = pd.to_datetime(m["Date"])
    m = m.sort_values("Date").reset_index(drop=True)

    fc = forecast_df.copy()
    fc["Powertrain_Application"] = fc["SKU_ID"].map(mm["Powertrain_Application"]).fillna("Universal")
    fc_seg = fc.groupby(["Product_Family", "Region", "Powertrain_Application"], as_index=False).agg(
        baseline_p50_units=("P50", "sum"),
        baseline_revenue_usd=("Revenue_Forecast_USD", "sum"),
    )

    # Empirical semi-elasticity (pct demand change per 1-unit change in indicator at lag 2)
    elig_rows: list[dict] = []
    for ind in WHATIF_SHOCKS:
        m_lag = m[["Date"]].assign(x=m[ind].shift(2))
        merged = seg_mo.merge(m_lag, on="Date", how="inner").dropna(subset=["x", "Units_Unconstrained"])
        for (fam, pt), g in merged.groupby(["Product_Family", "Powertrain_Application"]):
            x = g["x"].to_numpy(dtype="float64")
            y = np.log1p(np.clip(g["Units_Unconstrained"].to_numpy(dtype="float64"), 0.0, None))
            var_x = float(np.var(x))
            if len(x) >= 18 and var_x > 1e-9:
                # Ridge-damped slope on log(demand) per unit change of indicator
                cov = float(np.mean((x - np.mean(x)) * (y - np.mean(y))))
                slope = float(np.clip(cov / (var_x + 0.1 * var_x), -0.04, 0.04))
            else:
                slope = 0.0
            # Reinforce EV vs ICE sign consistency for EV_Adoption_Index
            if ind == "EV_Adoption_Index" and pt == "EV" and slope < 0:
                slope = abs(slope)
            elif ind == "EV_Adoption_Index" and pt == "ICE" and slope > 0:
                slope = -abs(slope) * 0.5
            elig_rows.append({"Product_Family": fam, "Powertrain_Application": pt, "macro_indicator": ind, "elasticity": round(slope, 6)})
    el_df = pd.DataFrame(elig_rows)

    grid_parts: list[pd.DataFrame] = []
    for ind, deltas in WHATIF_SHOCKS.items():
        sub_el = el_df[el_df["macro_indicator"] == ind]
        base = fc_seg.merge(sub_el, on=["Product_Family", "Powertrain_Application"], how="left")
        base["elasticity"] = base["elasticity"].fillna(0.0)
        for d in deltas:
            part = base.copy()
            part["macro_indicator"] = ind
            part["delta"] = float(d)
            part["shock_label"] = f"{d:+g}"
            pct = np.clip(part["elasticity"] * d, -0.5, 0.5)
            part["pct_demand_impact"] = (pct * 100.0).round(2)
            part["shocked_p50_units"] = np.rint(part["baseline_p50_units"] * (1.0 + pct)).astype("int64")
            part["shocked_revenue_usd"] = (part["baseline_revenue_usd"] * (1.0 + pct)).round(2)
            grid_parts.append(part)

    cols = [
        "Product_Family",
        "Region",
        "Powertrain_Application",
        "macro_indicator",
        "shock_label",
        "delta",
        "elasticity",
        "pct_demand_impact",
        "baseline_p50_units",
        "shocked_p50_units",
        "baseline_revenue_usd",
        "shocked_revenue_usd",
    ]
    return pd.concat(grid_parts, ignore_index=True)[cols]


def build_planner_exceptions(sku_summary: pd.DataFrame, anomaly_reg: pd.DataFrame) -> pd.DataFrame:
    """Identify actionable planner exceptions from SKU summary & anomaly register."""
    chunks: list[pd.DataFrame] = []

    def _pack(sub: pd.DataFrame, etype: str, severity: str, detail: pd.Series) -> None:
        if sub.empty:
            return
        chunks.append(
            pd.DataFrame(
                {
                    "SKU_ID": sub["SKU_ID"].astype(str),
                    "SKU_Description": sub["SKU_Description"].astype(str),
                    "Product_Family": sub["Product_Family"].astype(str),
                    "Region": sub["Region"].astype(str),
                    "Customer_Name": sub["Customer_Name"].astype(str),
                    "Sales_Channel": sub["Sales_Channel"].astype(str),
                    "exception_type": etype,
                    "severity": severity,
                    "detail": detail.astype(str) if isinstance(detail, pd.Series) else str(detail),
                    "forecast_p50": sub["Forecast_P50"].round(0).astype("int64"),
                    "forecast_p90": sub["Forecast_P90"].round(0).astype("int64"),
                    "uncertainty_ratio": sub["Uncertainty_Ratio"].round(3),
                }
            )
        )

    # 1. Cold starts / new launches
    cold = sku_summary[(sku_summary["Hist_Months"] < cfg.COLD_START_MIN_OBS) & (sku_summary["Forecast_P50"] > 0)]
    _pack(
        cold,
        "Cold Start / New Launch",
        "medium",
        "History=" + cold["Hist_Months"].astype(str) + "m; predecessor=" + cold["Replaces_SKU"].fillna("None").astype(str),
    )

    # 2. EOL announced / discontinuing with active forecast
    eol = sku_summary[sku_summary["EOL_Date"].notna() & (sku_summary["Forecast_P50"] > 0)]
    _pack(
        eol,
        "EOL Taper",
        "high",
        "EOL_Date=" + pd.to_datetime(eol["EOL_Date"]).dt.strftime("%Y-%m") + "; active forecast remains",
    )

    # 3. High forecast uncertainty (P90 - P10) / P50 >= 2.0 with meaningful volume
    high_unc = sku_summary[(sku_summary["Uncertainty_Ratio"] >= 2.0) & (sku_summary["Forecast_P50"] >= 100)]
    _pack(
        high_unc,
        "High Forecast Uncertainty",
        "high",
        "Band width ratio=" + high_unc["Uncertainty_Ratio"].round(2).astype(str) + "x P50",
    )

    # 4. Lost account flags from anomaly register
    if not anomaly_reg.empty:
        lost_keys = anomaly_reg[anomaly_reg["type"] == "LOST_account"][["SKU_ID", "Region"]].drop_duplicates()
        lost = sku_summary.merge(lost_keys, on=["SKU_ID", "Region"], how="inner")
        _pack(
            lost,
            "Lost Account Risk",
            "high",
            "Ended history with >=6 consecutive zero months while Active",
        )

    cols = [
        "SKU_ID",
        "SKU_Description",
        "Product_Family",
        "Region",
        "Customer_Name",
        "Sales_Channel",
        "exception_type",
        "severity",
        "detail",
        "forecast_p50",
        "forecast_p90",
        "uncertainty_ratio",
    ]
    if not chunks:
        return pd.DataFrame(columns=cols)
    return pd.concat(chunks, ignore_index=True).sort_values(["severity", "forecast_p50"], ascending=[True, False]).reset_index(drop=True)


def run(write: bool = True) -> dict:
    t0 = time.perf_counter()
    for p in (cfg.TRAIN_UNCONSTRAINED, cfg.FORECAST_PARQUET, cfg.SKU_MASTER_CLEAN, cfg.MACRO_CLEAN):
        if not p.exists():
            raise FileNotFoundError(f"Missing required artefact for summaries: {p}")

    log.info("loading artefacts for dashboard summaries")
    train_unc = pd.read_parquet(cfg.TRAIN_UNCONSTRAINED)
    forecast_df = pd.read_parquet(cfg.FORECAST_PARQUET)
    master_clean = pd.read_parquet(cfg.SKU_MASTER_CLEAN)
    macro_clean = pd.read_parquet(cfg.MACRO_CLEAN)
    anomaly_reg = pd.read_csv(cfg.ANOMALY_REGISTER) if cfg.ANOMALY_REGISTER.exists() else pd.DataFrame(columns=["SKU_ID", "Region", "type"])

    monthly = build_monthly_timeline(train_unc, forecast_df)
    sku_sum = build_sku_summary(train_unc, forecast_df, master_clean)
    dq_tbl = build_data_health_table(cfg.DQ_REPORT)
    macro_ll = build_macro_lead_lag(train_unc, macro_clean)
    whatif = build_whatif_grid(train_unc, forecast_df, macro_clean, master_clean)
    exceptions = build_planner_exceptions(sku_sum, anomaly_reg)

    if write:
        monthly.to_parquet(MONTHLY_TIMELINE, index=False)
        sku_sum.to_parquet(SKU_SUMMARY, index=False)
        dq_tbl.to_parquet(DATA_HEALTH_ISSUES, index=False)
        macro_ll.to_parquet(MACRO_LEAD_LAG, index=False)
        whatif.to_parquet(WHATIF_GRID, index=False)
        exceptions.to_parquet(PLANNER_EXCEPTIONS, index=False)
        log.info(
            "wrote 6 summary parquets to %s in %.2fs",
            cfg.SUMMARY_DIR,
            time.perf_counter() - t0,
        )

    return {
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "monthly_timeline_rows": len(monthly),
        "sku_summary_rows": len(sku_sum),
        "data_health_issues_rows": len(dq_tbl),
        "macro_lead_lag_rows": len(macro_ll),
        "whatif_grid_rows": len(whatif),
        "planner_exceptions_rows": len(exceptions),
    }


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    try:
        res = run(write=True)
    except FileNotFoundError as exc:
        log.error("%s", exc)
        return 1
    log.info("DONE Stage 4 summaries: %s", res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
