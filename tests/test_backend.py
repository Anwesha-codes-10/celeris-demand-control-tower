"""Tests for Stage 5 FastAPI backend endpoints (backend/main.py).

Synthetic tests build an in-memory DataStore and verify every required & optional endpoint
without requiring raw CSVs or httpx. `@pytest.mark.realdata` tests run against real outputs/.
"""
from __future__ import annotations

from datetime import date

import pandas as pd
import polars as pl
import pytest

from backend import main as be
from src import config as cfg


def _synthetic_store() -> be.DataStore:
    store = be.DataStore.__new__(be.DataStore)
    store.dq_report = {
        "stages_completed": ["cleaning", "anomalies", "forecast"],
        "files": {"train.csv": {"rows_before": 100, "rows_after": 98, "rows_quarantined": 0}},
        "before_after": {"train.csv": {"rows": {"before": 100, "after": 98}}},
        "stage2_anomalies": {"rows_anomaly_register": 2},
        "stage3_forecast": {"overall_winner": "LightGBM_P50", "family_winners": {"Alpha Parts": "LightGBM_P50"}},
    }
    store.monthly_timeline = pl.DataFrame(
        {
            "Date": [date(2026, 10, 1), date(2026, 11, 1)],
            "Year": [2026, 2026],
            "Month": [10, 11],
            "is_forecast": [False, True],
            "Product_Family": ["Alpha Parts", "Alpha Parts"],
            "Business_Unit": ["Unit X", "Unit X"],
            "Region": ["Europe", "Europe"],
            "Sales_Channel": ["Direct OEM", "Direct OEM"],
            "Customer_Name": ["Vantara Auto", "Vantara Auto"],
            "Units_Sold": [80.0, None],
            "Units_Unconstrained": [100.0, None],
            "Revenue_Sold_USD": [8000.0, None],
            "Revenue_Unconstrained_USD": [10000.0, None],
            "P10": [None, 75.0],
            "P50": [None, 105.0],
            "P90": [None, 135.0],
            "Forecast_Revenue_USD": [None, 10500.0],
            "Stockout_Listed_Rows": [1, 0],
            "Stockout_Suspected_Rows": [0, 0],
            "Anomaly_Rows": [1, 0],
            "Zero_Order_Rows": [0, 0],
            "Row_Count": [1, 1],
        }
    )
    store.sku_summary = pl.DataFrame(
        {
            "SKU_ID": ["AAA-001"],
            "SKU_Description": ["Alpha one"],
            "Product_Family": ["Alpha Parts"],
            "Business_Unit": ["Unit X"],
            "Size_Class": ["Compact 12"],
            "Powertrain_Application": ["EV"],
            "Lifecycle_Status": ["Active"],
            "Launch_Date": [date(2020, 1, 1)],
            "EOL_Date": [None],
            "Replaces_SKU": [None],
            "Region": ["Europe"],
            "Customer_Name": ["Vantara Auto"],
            "Sales_Channel": ["Direct OEM"],
            "Hist_Months": [1],
            "Zero_Months": [0],
            "Zero_Share": [0.0],
            "Stockout_Months": [1],
            "Hist_Units_Sold": [80.0],
            "Hist_Units_Unconstrained": [100.0],
            "Hist_Revenue_Unconstrained": [10000.0],
            "Forecast_P10": [75.0],
            "Forecast_P50": [105.0],
            "Forecast_P90": [135.0],
            "Forecast_Revenue_USD": [10500.0],
            "Uncertainty_Ratio": [0.57],
            "Model_Selected": ["LightGBM_P50"],
        }
    )
    store.data_health_issues = pl.DataFrame(
        {
            "file": ["train.csv"],
            "issue_type": ["units_negative"],
            "category": ["error"],
            "rows_affected": [5],
            "action": ["sign flipped"],
            "detail": ["policy=abs"],
        }
    )
    store.macro_lead_lag = pl.DataFrame(
        {
            "Product_Family": ["Alpha Parts"],
            "macro_indicator": ["ISM_Manufacturing_PMI"],
            "lag": [2],
            "correlation": [0.62],
            "abs_correlation": [0.62],
            "n_months": [48],
        }
    )
    store.whatif_grid = pl.DataFrame(
        {
            "Product_Family": ["Alpha Parts"],
            "Region": ["Europe"],
            "Powertrain_Application": ["EV"],
            "macro_indicator": ["ISM_Manufacturing_PMI"],
            "shock_label": ["-3"],
            "delta": [-3.0],
            "elasticity": [0.02],
            "pct_demand_impact": [-6.0],
            "baseline_p50_units": [105],
            "shocked_p50_units": [99],
            "baseline_revenue_usd": [10500.0],
            "shocked_revenue_usd": [9870.0],
        }
    )
    store.planner_exceptions = pl.DataFrame(
        {
            "SKU_ID": ["AAA-001"],
            "SKU_Description": ["Alpha one"],
            "Product_Family": ["Alpha Parts"],
            "Region": ["Europe"],
            "Customer_Name": ["Vantara Auto"],
            "Sales_Channel": ["Direct OEM"],
            "exception_type": ["High Forecast Uncertainty"],
            "severity": ["high"],
            "detail": ["Band width ratio=2.1x P50"],
            "forecast_p50": [105],
            "forecast_p90": [135],
            "uncertainty_ratio": [2.1],
        }
    )
    store.backtest_metrics = pl.DataFrame(
        {
            "origin": ["ALL_FOLDS", "ALL_FOLDS", "ALL_FOLDS"],
            "segment_type": ["overall", "Product_Family", "horizon"],
            "segment_value": ["ALL", "Alpha Parts", "1"],
            "model": ["LightGBM_P50", "LightGBM_P50", "LightGBM_P50"],
            "wape": [0.35, 0.35, 0.31],
            "bias": [-0.02, -0.02, 0.01],
            "n_rows": [10, 10, 1],
            "actual_sum": [1000.0, 1000.0, 100.0],
            "pred_sum": [980.0, 980.0, 101.0],
        }
    )
    store.hierarchy_reconciliation = pl.DataFrame(
        {"Date": [date(2026, 11, 1)], "P10": [75], "P50": [105], "P90": [135], "level": ["SKU_Region"]}
    )
    store.train_unconstrained = pl.DataFrame(
        {
            "Date": [date(2026, 10, 1)],
            "SKU_ID": ["AAA-001"],
            "Region": ["Europe"],
            "Product_Family": ["Alpha Parts"],
            "Business_Unit": ["Unit X"],
            "Customer_Name": ["Vantara Auto"],
            "Sales_Channel": ["Direct OEM"],
            "Units_Sold": [80],
            "Units_Unconstrained": [100.0],
            "Revenue_USD": [8000.0],
            "Revenue_Unconstrained": [10000.0],
            "Stockout_Listed": [True],
            "Stockout_Suspected": [False],
            "Stockout_Lost_Units": [10.0],
            "Stockout_Backordered_Units": [10.0],
            "Stockout_Fill_Rate_Pct": [80.0],
            "Stockout_Days": [6.0],
            "Stockout_Reason": ["Logistics delay"],
            "Anomaly_Flag": [True],
            "Anomaly_Type": ["STOCKOUT_listed"],
            "Anomaly_Action": ["fixed"],
        }
    )
    store.forecast = pl.DataFrame(
        {
            "Date": [date(2026, 11, 1)],
            "SKU_ID": ["AAA-001"],
            "Region": ["Europe"],
            "P10": [75],
            "P50": [105],
            "P90": [135],
            "Product_Family": ["Alpha Parts"],
            "Business_Unit": ["Unit X"],
            "Customer_Name": ["Vantara Auto"],
            "Sales_Channel": ["Direct OEM"],
            "Unit_Price_USD": [100.0],
            "Revenue_Forecast_USD": [10500.0],
            "Model_Selected": ["LightGBM_P50"],
        }
    )
    store.macro_clean = pl.DataFrame({"Date": [date(2026, 10, 1)], "ISM_Manufacturing_PMI": [51.2]})
    store.anomaly_register = pl.DataFrame(
        {
            "Date": [date(2026, 10, 1)],
            "SKU_ID": ["AAA-001"],
            "Region": ["Europe"],
            "type": ["STOCKOUT_listed"],
            "reason": ["Logistics delay"],
            "action": ["fixed"],
            "Product_Family": ["Alpha Parts"],
            "Customer_Name": ["Vantara Auto"],
            "Sales_Channel": ["Direct OEM"],
            "units_before": [80.0],
            "units_after": [100.0],
        }
    )
    return store


def test_all_endpoints_synthetic():
    store = _synthetic_store()
    be.reset_store(store)
    be.meta_filters.cache_clear()

    f_all = be.Filters(family=None, sku=None, region=None, channel=None, customer=None, start_date=None, end_date=None)
    f_sku = be.Filters(family=None, sku="AAA-001", region=None, channel=None, customer=None, start_date=None, end_date=None)

    assert be.health(store)["status"] == "ok"
    meta = be.meta_filters()
    assert meta["families"] == ["Alpha Parts"] and len(meta["skus"]) == 1

    ov = be.overview(f_all, store)
    assert ov["kpis"]["history_units_unconstrained"] == 100
    assert ov["kpis"]["forecast_p50_units"] == 105
    assert len(ov["timeline"]) == 2
    assert be.overview(f_sku, store)["kpis"]["forecast_p50_units"] == 105

    dh = be.data_health(file=None, category=None, store=store)
    assert dh["issues"][0]["issue_type"] == "units_negative"

    exp = be.explorer(f_all, limit=50, store=store)
    assert len(exp["seasonality"]) == 1 and exp["drilldown_skus"][0]["SKU_ID"] == "AAA-001"

    an = be.anomalies_view(f_all, anomaly_type=None, action=None, limit=50, offset=0, store=store)
    assert an["total"] == 1 and an["records"][0]["type"] == "STOCKOUT_listed"

    fc = be.forecast_view(f_all, limit=50, offset=0, store=store)
    assert fc["kpis"]["total_p50"] == 105 and len(fc["timeline"]) == 2

    acc = be.accuracy_view(origin="ALL_FOLDS", family=None, region=None, store=store)
    assert acc["overall"][0]["model"] == "LightGBM_P50"

    wi = be.whatif_view(indicator="ISM_Manufacturing_PMI", delta=-3.0, family=None, region=None, store=store)
    assert wi["summary"]["shocked_p50_units"] == 99

    st = be.stockouts_view(f_all, store=store)
    assert st["kpis"]["recovered_units"] == 20

    ex = be.exceptions_view(f_all, exception_type=None, severity=None, limit=50, offset=0, store=store)
    assert ex["total"] == 1
    be.reset_store(None)


@pytest.mark.realdata
def test_real_backend_smoke():
    if not cfg.FORECAST_PARQUET.exists() or not be.sum_mod.MONTHLY_TIMELINE.exists():
        pytest.skip("Pipeline outputs/summaries not generated yet")
    be.reset_store(None)
    be.meta_filters.cache_clear()
    store = be.get_store()
    f_all = be.Filters(family=None, sku=None, region=None, channel=None, customer=None, start_date=None, end_date=None)

    ov = be.overview(f_all, store)
    assert ov["kpis"]["forecast_p50_units"] > 0
    assert len(ov["timeline"]) == 113  # 94 history + 19 forecast months
    acc = be.accuracy_view(origin="ALL_FOLDS", family=None, region=None, store=store)
    assert len(acc["overall"]) >= 4