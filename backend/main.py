"""Stage 5 - Read-only FastAPI server over outputs/ parquets, CSVs, and DQ report.

Run:  uvicorn backend.main:app --reload --port 8000
"""
from __future__ import annotations

import io
import os
import json
import logging
import math
from contextlib import asynccontextmanager
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
import polars as pl
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from src import config as cfg
from src import summaries as sum_mod

log = logging.getLogger("celeris.backend")

MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


# =========================================================================== data store
class DataStore:
    """In-memory read-only store loaded once from outputs/ artefacts."""

    def __init__(self) -> None:
        self.monthly_timeline = _read_pl_parquet(sum_mod.MONTHLY_TIMELINE, cast_date=True)
        self.sku_summary = _read_pl_parquet(sum_mod.SKU_SUMMARY)
        self.data_health_issues = _read_pl_parquet(sum_mod.DATA_HEALTH_ISSUES)
        self.macro_lead_lag = _read_pl_parquet(sum_mod.MACRO_LEAD_LAG)
        self.whatif_grid = _read_pl_parquet(sum_mod.WHATIF_GRID)
        self.planner_exceptions = _read_pl_parquet(sum_mod.PLANNER_EXCEPTIONS)

        self.backtest_metrics = _read_pl_parquet(cfg.BACKTEST_METRICS)
        self.hierarchy_reconciliation = _read_pl_parquet(cfg.HIERARCHY_RECONCILIATION, cast_date=True)
        self.train_unconstrained = _read_pl_parquet(cfg.TRAIN_UNCONSTRAINED, cast_date=True)
        self.forecast = _read_pl_parquet(cfg.FORECAST_PARQUET, cast_date=True)
        self.macro_clean = _read_pl_parquet(cfg.MACRO_CLEAN, cast_date=True)

        if cfg.ANOMALY_REGISTER.exists():
            self.anomaly_register = pl.read_csv(cfg.ANOMALY_REGISTER, try_parse_dates=True).with_columns(
                pl.col("Date").cast(pl.Date)
            )
        else:
            self.anomaly_register = pl.DataFrame()

        if cfg.DQ_REPORT.exists():
            self.dq_report: dict[str, Any] = json.loads(cfg.DQ_REPORT.read_text(encoding="utf-8"))
        else:
            self.dq_report = {}


def _read_pl_parquet(path: Path, cast_date: bool = False) -> pl.DataFrame:
    if not path.exists():
        return pl.DataFrame()
    df = pl.read_parquet(path)
    if cast_date and "Date" in df.columns:
        df = df.with_columns(pl.col("Date").cast(pl.Date))
    return df


_STORE: DataStore | None = None


def get_store() -> DataStore:
    global _STORE
    if _STORE is None:
        _STORE = DataStore()
    return _STORE


def reset_store(store: DataStore | None = None) -> None:
    global _STORE
    _STORE = store


@asynccontextmanager
async def lifespan(_: FastAPI):
    get_store()
    log.info("Loaded Control Tower outputs into memory")
    yield


app = FastAPI(
    title="Celeris Automobili Demand Control Tower API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in (
            "http://localhost:5173,"
            "http://127.0.0.1:5173,"
            "http://localhost:4173,"
            "http://127.0.0.1:4173,"
            + os.getenv("CORS_ORIGINS", "")
        ).split(",")
        if origin.strip()
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================================================================== helpers
class Filters:
    def __init__(
        self,
        family: str | None = Query(default=None, description="Comma-separated Product_Family values"),
        sku: str | None = Query(default=None, description="Comma-separated SKU_ID values"),
        region: str | None = Query(default=None, description="Comma-separated Region values"),
        channel: str | None = Query(default=None, description="Comma-separated Sales_Channel values"),
        customer: str | None = Query(default=None, description="Comma-separated Customer_Name values"),
        start_date: str | None = Query(default=None, description="YYYY-MM or YYYY-MM-DD"),
        end_date: str | None = Query(default=None, description="YYYY-MM or YYYY-MM-DD"),
    ) -> None:
        self.families = _split_csv(family)
        self.skus = _split_csv(sku)
        self.regions = _split_csv(region)
        self.channels = _split_csv(channel)
        self.customers = _split_csv(customer)
        self.start_date = _parse_date(start_date)
        self.end_date = _parse_date(end_date)


def _split_csv(val: str | None) -> list[str]:
    if not val:
        return []
    return [x.strip() for x in val.split(",") if x.strip() and x.strip().lower() != "all"]


def _parse_date(val: str | None) -> date | None:
    if not val:
        return None
    s = val.strip()[:7]
    try:
        ts = pd.Timestamp(s + "-01")
        return date(int(ts.year), int(ts.month), 1)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid date parameter '{val}'; expected YYYY-MM") from exc


def _apply_filters(df: pl.DataFrame, f: Filters, use_date: bool = True) -> pl.DataFrame:
    if df.is_empty():
        return df
    exprs: list[pl.Expr] = []
    if f.families and "Product_Family" in df.columns:
        exprs.append(pl.col("Product_Family").is_in(f.families))
    if f.skus and "SKU_ID" in df.columns:
        exprs.append(pl.col("SKU_ID").is_in(f.skus))
    if f.regions and "Region" in df.columns:
        exprs.append(pl.col("Region").is_in(f.regions))
    if f.channels and "Sales_Channel" in df.columns:
        exprs.append(pl.col("Sales_Channel").is_in(f.channels))
    if f.customers and "Customer_Name" in df.columns:
        exprs.append(pl.col("Customer_Name").is_in(f.customers))
    if use_date and "Date" in df.columns:
        if f.start_date is not None:
            exprs.append(pl.col("Date") >= f.start_date)
        if f.end_date is not None:
            exprs.append(pl.col("Date") <= f.end_date)
    return df.filter(pl.all_horizontal(exprs)) if exprs else df


def _clean_val(v: Any) -> Any:
    if isinstance(v, float):
        if math.isnan(v) or math.isinf(v):
            return None
        return round(v, 4)
    if isinstance(v, date):
        return v.strftime("%Y-%m")
    return v


def _clean_records(df: pl.DataFrame) -> list[dict[str, Any]]:
    if df.is_empty():
        return []
    return [{k: _clean_val(v) for k, v in row.items()} for row in df.to_dicts()]


def _get_timeline_source(store: DataStore, f: Filters) -> pl.DataFrame:
    """Use pre-aggregated monthly_timeline when sku is unfiltered; exact SKU rows when sku is filtered."""
    if not f.skus and not store.monthly_timeline.is_empty():
        return _apply_filters(store.monthly_timeline, f, use_date=True)

    tr = _apply_filters(store.train_unconstrained, f, use_date=True)
    fc = _apply_filters(store.forecast, f, use_date=True)
    parts: list[pl.DataFrame] = []
    dims = ["Date", "Product_Family", "Business_Unit", "Region", "Sales_Channel", "Customer_Name"]

    if not tr.is_empty():
        parts.append(
            tr.group_by(dims)
            .agg(
                pl.col("Units_Sold").cast(pl.Float64).sum().alias("Units_Sold"),
                pl.col("Units_Unconstrained").cast(pl.Float64).sum().alias("Units_Unconstrained"),
                pl.col("Revenue_USD").cast(pl.Float64).sum().alias("Revenue_Sold_USD"),
                pl.col("Revenue_Unconstrained").cast(pl.Float64).sum().alias("Revenue_Unconstrained_USD"),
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
    if not fc.is_empty():
        parts.append(
            fc.group_by(dims)
            .agg(
                pl.col("P10").cast(pl.Float64).sum().alias("P10"),
                pl.col("P50").cast(pl.Float64).sum().alias("P50"),
                pl.col("P90").cast(pl.Float64).sum().alias("P90"),
                pl.col("Revenue_Forecast_USD").cast(pl.Float64).sum().alias("Forecast_Revenue_USD"),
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
    if not parts:
        return pl.DataFrame()
    cols = store.monthly_timeline.columns if not store.monthly_timeline.is_empty() else parts[0].columns
    return pl.concat([p.select(cols) for p in parts], how="vertical")


def _build_mix(df: pl.DataFrame, dim: str) -> list[dict[str, Any]]:
    if df.is_empty() or dim not in df.columns:
        return []
    agg = (
        df.group_by(dim)
        .agg(
            pl.col("Units_Unconstrained").fill_null(0.0).sum().alias("hist_units"),
            pl.col("P50").fill_null(0.0).sum().alias("forecast_p50"),
            pl.col("Forecast_Revenue_USD").fill_null(0.0).sum().alias("forecast_revenue_usd"),
            pl.col("Revenue_Unconstrained_USD").fill_null(0.0).sum().alias("hist_revenue_usd"),
        )
        .sort("forecast_p50", descending=True)
    )
    tot_fc = float(agg["forecast_p50"].sum()) or 1.0
    agg = agg.with_columns((pl.col("forecast_p50") / tot_fc * 100.0).round(2).alias("share_pct")).rename({dim: "name"})
    return _clean_records(agg)


# =========================================================================== endpoints
@app.get("/health")
def health(store: DataStore = Depends(get_store)) -> dict[str, Any]:
    return {
        "status": "ok",
        "stages_completed": store.dq_report.get("stages_completed", []),
        "rows_monthly_timeline": len(store.monthly_timeline),
        "rows_forecast": len(store.forecast),
    }


@app.get("/meta/filters")
@lru_cache(maxsize=1)
def meta_filters() -> dict[str, Any]:
    store = get_store()
    sku_df = store.sku_summary
    if not sku_df.is_empty():
        skus_agg = (
            sku_df.group_by("SKU_ID")
            .agg(
                pl.col("SKU_Description").first(),
                pl.col("Product_Family").first(),
                pl.col("Business_Unit").first(),
                pl.col("Lifecycle_Status").first(),
                pl.col("Powertrain_Application").first(),
                pl.col("Region").drop_nulls().unique().sort().alias("regions"),
            )
            .sort("SKU_ID")
        )
        skus_list = _clean_records(skus_agg)
        customer_links = _clean_records(
            sku_df.select(["Customer_Name", "Product_Family", "Region", "Sales_Channel"]).unique().sort("Customer_Name")
        )
        families = sorted(sku_df["Product_Family"].drop_nulls().unique().to_list())
        customers = sorted(sku_df["Customer_Name"].drop_nulls().unique().to_list())
    else:
        skus_list, customer_links, families, customers = [], [], [], cfg.CUSTOMERS

    anom_types = (
        sorted(store.anomaly_register["type"].drop_nulls().unique().to_list())
        if not store.anomaly_register.is_empty()
        else []
    )
    shocks = {
        ind: sorted(store.whatif_grid.filter(pl.col("macro_indicator") == ind)["delta"].unique().to_list())
        for ind in (store.whatif_grid["macro_indicator"].unique().to_list() if not store.whatif_grid.is_empty() else [])
    }
    return {
        "families": families,
        "regions": cfg.REGIONS,
        "channels": cfg.CHANNELS,
        "customers": customers,
        "customer_links": customer_links,
        "skus": skus_list,
        "anomaly_types": anom_types,
        "whatif_shocks": shocks,
        "date_range": {
            "history_start": cfg.DATA_START,
            "history_end": cfg.DATA_END,
            "forecast_start": cfg.FORECAST_START,
            "forecast_end": cfg.FORECAST_END,
            "min_date": cfg.DATA_START,
            "max_date": cfg.FORECAST_END,
        },
    }


@app.get("/overview")
def overview(f: Filters = Depends(), store: DataStore = Depends(get_store)) -> dict[str, Any]:
    src = _get_timeline_source(store, f)
    if src.is_empty():
        return {"kpis": {}, "timeline": [], "mix_by_family": [], "mix_by_region": [], "mix_by_channel": []}

    hist = src.filter(~pl.col("is_forecast"))
    fc = src.filter(pl.col("is_forecast"))

    h_sold = float(hist["Units_Sold"].fill_null(0.0).sum()) if not hist.is_empty() else 0.0
    h_unc = float(hist["Units_Unconstrained"].fill_null(0.0).sum()) if not hist.is_empty() else 0.0
    h_rev = float(hist["Revenue_Unconstrained_USD"].fill_null(0.0).sum()) if not hist.is_empty() else 0.0
    f_p10 = float(fc["P10"].fill_null(0.0).sum()) if not fc.is_empty() else 0.0
    f_p50 = float(fc["P50"].fill_null(0.0).sum()) if not fc.is_empty() else 0.0
    f_p90 = float(fc["P90"].fill_null(0.0).sum()) if not fc.is_empty() else 0.0
    f_rev = float(fc["Forecast_Revenue_USD"].fill_null(0.0).sum()) if not fc.is_empty() else 0.0
    n_fc_months = int(fc["Date"].n_unique()) if not fc.is_empty() else 1

    sku_filt = _apply_filters(store.sku_summary, f, use_date=False)
    active_skus = int(sku_filt["SKU_ID"].n_unique()) if not sku_filt.is_empty() else 0

    tl = (
        src.group_by(["Date", "is_forecast"])
        .agg(
            pl.col("Units_Sold").sum().alias("units_sold"),
            pl.col("Units_Unconstrained").sum().alias("units_unconstrained"),
            pl.col("Revenue_Unconstrained_USD").sum().alias("revenue_unconstrained_usd"),
            pl.col("P10").sum().alias("p10"),
            pl.col("P50").sum().alias("p50"),
            pl.col("P90").sum().alias("p90"),
            pl.col("Forecast_Revenue_USD").sum().alias("forecast_revenue_usd"),
        )
        .sort("Date")
        .with_columns(pl.col("Date").dt.strftime("%Y-%m").alias("date"))
        .drop("Date")
    )

    return {
        "kpis": {
            "history_units_sold": round(h_sold),
            "history_units_unconstrained": round(h_unc),
            "stockout_uplift_units": round(h_unc - h_sold),
            "history_revenue_unconstrained_usd": round(h_rev, 2),
            "forecast_p10_units": round(f_p10),
            "forecast_p50_units": round(f_p50),
            "forecast_p90_units": round(f_p90),
            "forecast_revenue_usd": round(f_rev, 2),
            "avg_monthly_forecast_units": round(f_p50 / max(n_fc_months, 1)),
            "active_skus": active_skus,
        },
        "timeline": _clean_records(tl),
        "mix_by_family": _build_mix(src, "Product_Family"),
        "mix_by_region": _build_mix(src, "Region"),
        "mix_by_channel": _build_mix(src, "Sales_Channel"),
    }


@app.get("/data-health")
def data_health(
    file: str | None = Query(default=None),
    category: str | None = Query(default=None),
    store: DataStore = Depends(get_store),
) -> dict[str, Any]:
    issues = store.data_health_issues
    if not issues.is_empty():
        if file:
            issues = issues.filter(pl.col("file") == file)
        if category:
            issues = issues.filter(pl.col("category") == category)
        by_cat = _clean_records(
            issues.group_by("category").agg(pl.col("rows_affected").sum().alias("rows_affected"), pl.len().alias("issue_count")).sort("rows_affected", descending=True)
        )
        by_file = _clean_records(
            issues.group_by("file").agg(pl.col("rows_affected").sum().alias("rows_affected"), pl.len().alias("issue_count")).sort("rows_affected", descending=True)
        )
    else:
        by_cat, by_file = [], []

    return {
        "files": store.dq_report.get("files", {}),
        "before_after": store.dq_report.get("before_after", {}),
        "stage2_summary": store.dq_report.get("stage2_anomalies", {}),
        "issues_by_category": by_cat,
        "issues_by_file": by_file,
        "issues": _clean_records(issues),
    }


@app.get("/explorer")
def explorer(
    f: Filters = Depends(),
    limit: int = Query(default=200, ge=1, le=2000),
    store: DataStore = Depends(get_store),
) -> dict[str, Any]:
    src = _get_timeline_source(store, f)
    hist = src.filter(~pl.col("is_forecast")) if not src.is_empty() else pl.DataFrame()
    sku_filt = _apply_filters(store.sku_summary, f, use_date=False)

    h_sold = float(hist["Units_Sold"].fill_null(0.0).sum()) if not hist.is_empty() else 0.0
    h_unc = float(hist["Units_Unconstrained"].fill_null(0.0).sum()) if not hist.is_empty() else 0.0
    zero_rows = int(hist["Zero_Order_Rows"].sum()) if not hist.is_empty() else 0
    total_rows = int(hist["Row_Count"].sum()) if not hist.is_empty() else 0
    st_months = int((hist["Stockout_Listed_Rows"] + hist["Stockout_Suspected_Rows"]).sum()) if not hist.is_empty() else 0

    ts = (
        hist.group_by("Date")
        .agg(
            pl.col("Units_Sold").fill_null(0.0).sum().alias("units_sold"),
            pl.col("Units_Unconstrained").fill_null(0.0).sum().alias("units_unconstrained"),
            pl.col("Zero_Order_Rows").sum().alias("zero_order_rows"),
            (pl.col("Stockout_Listed_Rows") + pl.col("Stockout_Suspected_Rows")).sum().alias("stockout_rows"),
        )
        .sort("Date")
        .with_columns(pl.col("Date").dt.strftime("%Y-%m").alias("date"))
        .drop("Date")
        if not hist.is_empty()
        else pl.DataFrame()
    )

    if not hist.is_empty():
        seas_mo = (
            hist.group_by(["Date", "Month"])
            .agg(pl.col("Units_Unconstrained").fill_null(0.0).sum().alias("mo_units"))
            .group_by("Month")
            .agg(pl.col("mo_units").mean().alias("avg_units"))
            .sort("Month")
        )
        mean_all = float(seas_mo["avg_units"].mean()) or 1.0
        seas_mo = seas_mo.with_columns((pl.col("avg_units") / mean_all).round(3).alias("seasonal_index"))
        seasonality = [
            {
                "month": int(r["Month"]),
                "month_name": MONTH_NAMES[int(r["Month"]) - 1],
                "avg_units_unconstrained": round(float(r["avg_units"]), 1),
                "seasonal_index": float(r["seasonal_index"]),
            }
            for r in seas_mo.to_dicts()
        ]
    else:
        seasonality = []

    lc_breakdown = (
        _clean_records(
            sku_filt.group_by("Lifecycle_Status")
            .agg(
                pl.col("SKU_ID").n_unique().alias("sku_count"),
                pl.col("Hist_Units_Unconstrained").sum().alias("hist_units_unconstrained"),
                pl.col("Forecast_P50").sum().alias("forecast_p50"),
            )
            .sort("hist_units_unconstrained", descending=True)
        )
        if not sku_filt.is_empty()
        else []
    )

    cust_breakdown = (
        _clean_records(
            sku_filt.group_by(["Customer_Name", "Sales_Channel"])
            .agg(
                pl.col("Hist_Units_Unconstrained").sum().alias("hist_units_unconstrained"),
                pl.col("Forecast_P50").sum().alias("forecast_p50"),
                pl.col("Zero_Months").sum().alias("zero_months"),
                pl.col("Hist_Months").sum().alias("hist_months"),
            )
            .with_columns(
                pl.when(pl.col("hist_months") > 0)
                .then((pl.col("zero_months") / pl.col("hist_months").cast(pl.Float64) * 100.0).round(1))
                .otherwise(0.0)
                .alias("zero_share_pct")
            )
            .sort("hist_units_unconstrained", descending=True)
        )
        if not sku_filt.is_empty()
        else []
    )

    drill_skus = (
        _clean_records(sku_filt.sort("Hist_Units_Unconstrained", descending=True).head(limit))
        if not sku_filt.is_empty()
        else []
    )

    return {
        "kpis": {
            "sku_count": int(sku_filt["SKU_ID"].n_unique()) if not sku_filt.is_empty() else 0,
            "total_hist_units_sold": round(h_sold),
            "total_hist_units_unconstrained": round(h_unc),
            "zero_order_share_pct": round(zero_rows / max(total_rows, 1) * 100.0, 2),
            "stockout_events": st_months,
        },
        "timeseries": _clean_records(ts),
        "seasonality": seasonality,
        "lifecycle_breakdown": lc_breakdown,
        "customer_breakdown": cust_breakdown,
        "drilldown_skus": drill_skus,
    }


@app.get("/anomalies")
def anomalies_view(
    f: Filters = Depends(),
    anomaly_type: str | None = Query(default=None),
    action: str | None = Query(default=None),
    limit: int = Query(default=250, ge=1, le=2000),
    offset: int = Query(default=0, ge=0),
    store: DataStore = Depends(get_store),
) -> dict[str, Any]:
    reg = _apply_filters(store.anomaly_register, f, use_date=True)
    if not reg.is_empty():
        if anomaly_type:
            types = _split_csv(anomaly_type)
            if types:
                reg = reg.filter(pl.col("type").is_in(types))
        if action:
            acts = _split_csv(action)
            if acts:
                reg = reg.filter(pl.col("action").is_in(acts))

    src = _get_timeline_source(store, f)
    hist = src.filter(~pl.col("is_forecast")) if not src.is_empty() else pl.DataFrame()
    tl = (
        hist.group_by("Date")
        .agg(
            pl.col("Units_Sold").fill_null(0.0).sum().alias("units_sold"),
            pl.col("Units_Unconstrained").fill_null(0.0).sum().alias("units_unconstrained"),
            pl.col("Anomaly_Rows").sum().alias("anomaly_count"),
            (pl.col("Stockout_Listed_Rows") + pl.col("Stockout_Suspected_Rows")).sum().alias("stockout_count"),
        )
        .sort("Date")
        .with_columns(pl.col("Date").dt.strftime("%Y-%m").alias("date"))
        .drop("Date")
        if not hist.is_empty()
        else pl.DataFrame()
    )

    if not reg.is_empty():
        reg_delta = reg.with_columns(
            (pl.col("units_after").fill_null(0.0) - pl.col("units_before").fill_null(0.0)).abs().alias("_abs_delta")
        )
        counts_by_type = _clean_records(
            reg_delta.group_by(["type", "action"])
            .agg(
                pl.len().alias("count"),
                (pl.col("units_after").fill_null(0.0) - pl.col("units_before").fill_null(0.0)).sum().alias("net_units_delta"),
            )
            .sort("count", descending=True)
        )
        counts_by_action = _clean_records(reg.group_by("action").agg(pl.len().alias("count")).sort("count", descending=True))
        markers_df = (
            reg_delta.sort("_abs_delta", descending=True)
            .head(300)
            .with_columns(pl.col("Date").dt.strftime("%Y-%m").alias("date"))
            .drop(["Date", "_abs_delta"])
        )
        page_df = (
            reg_delta.sort(["Date", "_abs_delta"], descending=[True, True])
            .slice(offset, limit)
            .with_columns(pl.col("Date").dt.strftime("%Y-%m").alias("date"))
            .drop(["Date", "_abs_delta"])
        )
        total_reg = int(len(reg))
    else:
        counts_by_type, counts_by_action, markers_df, page_df, total_reg = [], [], pl.DataFrame(), pl.DataFrame(), 0

    return {
        "total": total_reg,
        "counts_by_type": counts_by_type,
        "counts_by_action": counts_by_action,
        "timeline": _clean_records(tl),
        "markers": _clean_records(markers_df),
        "records": _clean_records(page_df),
    }


@app.get("/forecast")
def forecast_view(
    f: Filters = Depends(),
    limit: int = Query(default=250, ge=1, le=2000),
    offset: int = Query(default=0, ge=0),
    store: DataStore = Depends(get_store),
) -> dict[str, Any]:
    src = _get_timeline_source(store, f)
    fc = src.filter(pl.col("is_forecast")) if not src.is_empty() else pl.DataFrame()
    sku_filt = _apply_filters(store.sku_summary, f, use_date=False)

    f_p10 = float(fc["P10"].fill_null(0.0).sum()) if not fc.is_empty() else 0.0
    f_p50 = float(fc["P50"].fill_null(0.0).sum()) if not fc.is_empty() else 0.0
    f_p90 = float(fc["P90"].fill_null(0.0).sum()) if not fc.is_empty() else 0.0
    f_rev = float(fc["Forecast_Revenue_USD"].fill_null(0.0).sum()) if not fc.is_empty() else 0.0

    tl = (
        src.group_by(["Date", "is_forecast"])
        .agg(
            pl.col("Units_Sold").sum().alias("units_sold"),
            pl.col("Units_Unconstrained").sum().alias("units_unconstrained"),
            pl.col("P10").sum().alias("p10"),
            pl.col("P50").sum().alias("p50"),
            pl.col("P90").sum().alias("p90"),
            pl.col("Forecast_Revenue_USD").sum().alias("forecast_revenue_usd"),
        )
        .sort("Date")
        .with_columns(pl.col("Date").dt.strftime("%Y-%m").alias("date"))
        .drop("Date")
        if not src.is_empty()
        else pl.DataFrame()
    )

    page_df = sku_filt.sort("Forecast_P50", descending=True).slice(offset, limit) if not sku_filt.is_empty() else pl.DataFrame()
    cold_skus = int(sku_filt.filter(pl.col("Hist_Months") < cfg.COLD_START_MIN_OBS).height) if not sku_filt.is_empty() else 0
    eol_skus = int(sku_filt.filter(pl.col("EOL_Date").is_not_null() & (pl.col("Forecast_P50") > 0)).height) if not sku_filt.is_empty() else 0

    return {
        "kpis": {
            "total_p10": round(f_p10),
            "total_p50": round(f_p50),
            "total_p90": round(f_p90),
            "total_revenue_usd": round(f_rev, 2),
            "band_width_pct": round((f_p90 - f_p10) / max(f_p50, 1.0) * 100.0, 1),
            "cold_start_series": cold_skus,
            "eol_taper_series": eol_skus,
        },
        "timeline": _clean_records(tl),
        "hierarchy_reconciliation": _clean_records(store.hierarchy_reconciliation),
        "total": int(len(sku_filt)),
        "items": _clean_records(page_df),
    }


@app.get("/accuracy")
def accuracy_view(
    origin: str = Query(default="ALL_FOLDS"),
    family: str | None = Query(default=None),
    region: str | None = Query(default=None),
    store: DataStore = Depends(get_store),
) -> dict[str, Any]:
    bt = store.backtest_metrics
    if bt.is_empty():
        return {"origins": [], "overall": [], "by_family": [], "by_region": [], "by_horizon": []}

    origins = sorted(bt["origin"].unique().to_list())
    sub = bt.filter(pl.col("origin") == origin)
    if sub.is_empty() and origins:
        sub = bt.filter(pl.col("origin") == origins[0])

    overall = _clean_records(sub.filter(pl.col("segment_type") == "overall").sort("wape"))

    fam_df = sub.filter(pl.col("segment_type") == "Product_Family")
    fams = _split_csv(family)
    if fams:
        fam_df = fam_df.filter(pl.col("segment_value").is_in(fams))

    reg_df = sub.filter(pl.col("segment_type") == "Region")
    regs = _split_csv(region)
    if regs:
        reg_df = reg_df.filter(pl.col("segment_value").is_in(regs))

    hor_df = (
        sub.filter(pl.col("segment_type") == "horizon")
        .with_columns(pl.col("segment_value").cast(pl.Float64).cast(pl.Int64).alias("horizon"))
        .sort(["horizon", "model"])
    )

    s3 = store.dq_report.get("stage3_forecast", {})
    return {
        "origins": origins,
        "selected_origin": origin,
        "overall_winner": s3.get("overall_winner"),
        "family_winners": s3.get("family_winners", {}),
        "overall": overall,
        "by_family": _clean_records(fam_df.sort(["segment_value", "wape"])),
        "by_region": _clean_records(reg_df.sort(["segment_value", "wape"])),
        "by_horizon": _clean_records(hor_df),
    }


# =========================================================================== optional views
@app.get("/macro-lead-lag")
def macro_lead_lag(
    family: str | None = Query(default=None),
    store: DataStore = Depends(get_store),
) -> dict[str, Any]:
    df = store.macro_lead_lag
    fams = _split_csv(family)
    if fams and not df.is_empty():
        df = df.filter(pl.col("Product_Family").is_in(fams))
    macro_series = (
        _clean_records(store.macro_clean.sort("Date").with_columns(pl.col("Date").dt.strftime("%Y-%m").alias("date")).drop("Date"))
        if not store.macro_clean.is_empty()
        else []
    )
    return {
        "heatmap": _clean_records(df.sort(["Product_Family", "macro_indicator", "lag"])) if not df.is_empty() else [],
        "macro_series": macro_series,
    }


@app.get("/whatif")
def whatif_view(
    indicator: str = Query(default="ISM_Manufacturing_PMI"),
    delta: float = Query(default=-3.0),
    family: str | None = Query(default=None),
    region: str | None = Query(default=None),
    store: DataStore = Depends(get_store),
) -> dict[str, Any]:
    grid = store.whatif_grid
    if grid.is_empty():
        return {"items": [], "summary": {}, "available_shocks": {}}

    sub = grid.filter(pl.col("macro_indicator") == indicator)
    if sub.is_empty():
        raise HTTPException(status_code=400, detail=f"Unknown macro indicator '{indicator}'")

    avail_deltas = sorted(sub["delta"].unique().to_list())
    chosen_delta = min(avail_deltas, key=lambda d: abs(d - delta))
    sub = sub.filter(pl.col("delta") == chosen_delta)

    fams = _split_csv(family)
    regs = _split_csv(region)
    if fams:
        sub = sub.filter(pl.col("Product_Family").is_in(fams))
    if regs:
        sub = sub.filter(pl.col("Region").is_in(regs))

    base_u = int(sub["baseline_p50_units"].sum())
    shock_u = int(sub["shocked_p50_units"].sum())
    base_r = float(sub["baseline_revenue_usd"].sum())
    shock_r = float(sub["shocked_revenue_usd"].sum())

    by_fam = _clean_records(
        sub.group_by("Product_Family")
        .agg(
            pl.col("baseline_p50_units").sum().alias("baseline_p50_units"),
            pl.col("shocked_p50_units").sum().alias("shocked_p50_units"),
            pl.col("baseline_revenue_usd").sum().alias("baseline_revenue_usd"),
            pl.col("shocked_revenue_usd").sum().alias("shocked_revenue_usd"),
        )
        .with_columns(
            (pl.col("shocked_p50_units") - pl.col("baseline_p50_units")).alias("units_delta"),
            pl.when(pl.col("baseline_p50_units") > 0)
            .then(((pl.col("shocked_p50_units") - pl.col("baseline_p50_units")) / pl.col("baseline_p50_units").cast(pl.Float64) * 100.0).round(2))
            .otherwise(0.0)
            .alias("pct_impact"),
        )
        .sort("baseline_p50_units", descending=True)
    )

    by_pt = _clean_records(
        sub.group_by("Powertrain_Application")
        .agg(
            pl.col("baseline_p50_units").sum().alias("baseline_p50_units"),
            pl.col("shocked_p50_units").sum().alias("shocked_p50_units"),
        )
        .with_columns(
            pl.when(pl.col("baseline_p50_units") > 0)
            .then(((pl.col("shocked_p50_units") - pl.col("baseline_p50_units")) / pl.col("baseline_p50_units").cast(pl.Float64) * 100.0).round(2))
            .otherwise(0.0)
            .alias("pct_impact")
        )
    )

    return {
        "indicator": indicator,
        "requested_delta": delta,
        "applied_delta": chosen_delta,
        "available_shocks": {
            ind: sorted(grid.filter(pl.col("macro_indicator") == ind)["delta"].unique().to_list())
            for ind in grid["macro_indicator"].unique().to_list()
        },
        "summary": {
            "baseline_p50_units": base_u,
            "shocked_p50_units": shock_u,
            "units_delta": shock_u - base_u,
            "pct_impact": round((shock_u - base_u) / max(base_u, 1) * 100.0, 2),
            "baseline_revenue_usd": round(base_r, 2),
            "shocked_revenue_usd": round(shock_r, 2),
        },
        "by_family": by_fam,
        "by_powertrain": by_pt,
    }


@app.get("/stockouts")
def stockouts_view(f: Filters = Depends(), store: DataStore = Depends(get_store)) -> dict[str, Any]:
    tr = _apply_filters(store.train_unconstrained, f, use_date=True)
    if tr.is_empty():
        return {"kpis": {}, "by_reason": [], "timeline": []}

    st = tr.filter(pl.col("Stockout_Listed") | pl.col("Stockout_Suspected"))
    listed = tr.filter(pl.col("Stockout_Listed"))
    recovered = float((st["Units_Unconstrained"].fill_null(0.0) - st["Units_Sold"].cast(pl.Float64).fill_null(0.0)).clip(lower_bound=0.0).sum())

    by_reason = _clean_records(
        st.with_columns(
            pl.when(pl.col("Stockout_Listed"))
            .then(pl.col("Stockout_Reason").fill_null("Listed (Unspecified)"))
            .otherwise(pl.lit("Unlisted (Rule-Detected)"))
            .alias("reason")
        )
        .group_by("reason")
        .agg(
            pl.len().alias("rows"),
            (pl.col("Units_Unconstrained").fill_null(0.0) - pl.col("Units_Sold").cast(pl.Float64).fill_null(0.0)).clip(lower_bound=0.0).sum().alias("recovered_units"),
            pl.col("Stockout_Lost_Units").fill_null(0.0).sum().alias("lost_units"),
            pl.col("Stockout_Backordered_Units").fill_null(0.0).sum().alias("backordered_units"),
        )
        .sort("recovered_units", descending=True)
    )

    tl = _clean_records(
        tr.group_by("Date")
        .agg(
            pl.col("Stockout_Listed").cast(pl.Int64).sum().alias("listed_count"),
            pl.col("Stockout_Suspected").cast(pl.Int64).sum().alias("suspected_count"),
            (pl.col("Units_Unconstrained").fill_null(0.0) - pl.col("Units_Sold").cast(pl.Float64).fill_null(0.0)).clip(lower_bound=0.0).sum().alias("recovered_units"),
        )
        .sort("Date")
        .with_columns(pl.col("Date").dt.strftime("%Y-%m").alias("date"))
        .drop("Date")
    )

    return {
        "kpis": {
            "listed_rows": int(listed.height),
            "suspected_rows": int(tr.filter(pl.col("Stockout_Suspected")).height),
            "recovered_units": round(recovered),
            "lost_units": round(float(listed["Stockout_Lost_Units"].fill_null(0.0).sum())),
            "backordered_units": round(float(listed["Stockout_Backordered_Units"].fill_null(0.0).sum())),
            "avg_fill_rate_pct": round(float(listed["Stockout_Fill_Rate_Pct"].mean() or 0.0), 1) if not listed.is_empty() else 100.0,
        },
        "by_reason": by_reason,
        "timeline": tl,
    }


@app.get("/exceptions")
def exceptions_view(
    f: Filters = Depends(),
    exception_type: str | None = Query(default=None),
    severity: str | None = Query(default=None),
    limit: int = Query(default=200, ge=1, le=2000),
    offset: int = Query(default=0, ge=0),
    store: DataStore = Depends(get_store),
) -> dict[str, Any]:
    ex = _apply_filters(store.planner_exceptions, f, use_date=False)
    if not ex.is_empty():
        if exception_type:
            ex = ex.filter(pl.col("exception_type") == exception_type)
        if severity:
            ex = ex.filter(pl.col("severity") == severity)
        counts = _clean_records(ex.group_by(["exception_type", "severity"]).agg(pl.len().alias("count")).sort("count", descending=True))
        items = _clean_records(ex.slice(offset, limit))
        total = int(len(ex))
    else:
        counts, items, total = [], [], 0
    return {"total": total, "counts": counts, "items": items}


@app.get("/download")
def download_dataset(
    dataset: str = Query(default="submission", pattern="^(submission|forecast|anomalies|backtest|exceptions|data_health)$"),
    f: Filters = Depends(),
    store: DataStore = Depends(get_store),
):
    if dataset == "data_health":
        payload = json.dumps(store.dq_report, indent=2)
        return StreamingResponse(
            io.BytesIO(payload.encode("utf-8")),
            media_type="application/json",
            headers={"Content-Disposition": "attachment; filename=data_quality_report.json"},
        )

    if dataset == "submission":
        if not cfg.SUBMISSION_CSV.exists():
            raise HTTPException(status_code=404, detail="submission.csv not generated yet")
        return StreamingResponse(
            cfg.SUBMISSION_CSV.open("rb"),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=submission.csv"},
        )

    if dataset == "forecast":
        df = _apply_filters(store.forecast, f, use_date=True)
        filename = "forecast_filtered.csv"
    elif dataset == "anomalies":
        df = _apply_filters(store.anomaly_register, f, use_date=True)
        filename = "anomaly_register_filtered.csv"
    elif dataset == "backtest":
        df = store.backtest_metrics
        filename = "backtest_metrics.csv"
    else:
        df = _apply_filters(store.planner_exceptions, f, use_date=False)
        filename = "planner_exceptions.csv"

    buf = io.StringIO()
    df.to_pandas().to_csv(buf, index=False)
    return StreamingResponse(
        io.BytesIO(buf.getvalue().encode("utf-8")),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )