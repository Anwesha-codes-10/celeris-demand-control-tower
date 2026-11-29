"""Tests for Stage 3 features, forecasting logic, and submission validation.

Synthetic tests run anywhere without data/raw. `@pytest.mark.realdata` tests verify the generated
submission.csv, forecast.parquet, and backtest_metrics.parquet when present.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import polars as pl
import pytest

from src import clean, config as cfg, features, forecast, validate_submission


def _synthetic_stage2_inputs():
    dates_hist = pd.date_range("2022-01-01", "2026-10-01", freq="MS")
    dates_test = pd.date_range("2026-11-01", "2028-05-01", freq="MS")
    dates_all = pd.date_range("2019-01-01", "2028-05-01", freq="MS")

    master = pd.DataFrame(
        {
            "SKU_ID": ["AAA-001", "AAA-002", "BBB-001"],
            "Product_Family": ["Alpha Parts", "Alpha Parts", "Beta Parts"],
            "Business_Unit": ["Unit X", "Unit X", "Unit Y"],
            "SKU_Description": ["Alpha 1", "Alpha 2 (new)", "Beta 1 (EOL)"],
            "Size_Class": ["Compact 12", "Compact 12", "Standard 25"],
            "Powertrain_Application": ["EV", "EV", "ICE"],
            "Launch_Date": pd.to_datetime(["2019-01-01", "2026-11-01", "2019-01-01"]),
            "EOL_Date": pd.to_datetime([pd.NaT, pd.NaT, "2027-03-01"]),
            "Replaces_SKU": pd.Series([pd.NA, "AAA-001", pd.NA], dtype="string"),
            "Lifecycle_Status": ["Active", "Planned Launch", "EOL Announced"],
        }
    )

    tr_rows = []
    for sku, fam, bu, base in [("AAA-001", "Alpha Parts", "Unit X", 80.0), ("BBB-001", "Beta Parts", "Unit Y", 40.0)]:
        for d in dates_hist:
            tr_rows.append(
                {
                    "Date": d,
                    "Year": d.year,
                    "Month": d.month,
                    "SKU_ID": sku,
                    "Region": "Europe",
                    "Product_Family": fam,
                    "Business_Unit": bu,
                    "SKU_Description": sku,
                    "Customer_Name": "Vantara Auto",
                    "Sales_Channel": "Direct OEM",
                    "Units_Unconstrained": base + (5.0 if d.month == 12 else 0.0),
                    "Seasonal_Expected": base,
                    "Anomaly_Type": pd.NA,
                }
            )
    train_unc = pd.DataFrame(tr_rows)

    te_rows = []
    for sku, fam, bu in [("AAA-001", "Alpha Parts", "Unit X"), ("AAA-002", "Alpha Parts", "Unit X"), ("BBB-001", "Beta Parts", "Unit Y")]:
        for d in dates_test:
            te_rows.append(
                {
                    "Date": d,
                    "Year": d.year,
                    "Month": d.month,
                    "Product_Family": fam,
                    "Business_Unit": bu,
                    "SKU_ID": sku,
                    "SKU_Description": sku,
                    "Customer_Name": "Vantara Auto",
                    "Sales_Channel": "Direct OEM",
                    "Region": "Europe",
                }
            )
    test_c = pd.DataFrame(te_rows)

    macro = pd.DataFrame(
        {
            "Date": dates_all,
            "Year": dates_all.year,
            "Month": dates_all.month,
            "ISM_Manufacturing_PMI": np.linspace(48.0, 54.0, len(dates_all)),
            "Auto_Production_YoY_Pct": np.zeros(len(dates_all)),
            "Vehicle_Inventory_Days": np.full(len(dates_all), 65.0),
            "Raw_Material_Cost_Index": np.full(len(dates_all), 100.0),
            "New_Vehicle_Orders_Index": np.full(len(dates_all), 98.0),
            "Industrial_Util_Rate_Pct": np.full(len(dates_all), 78.0),
            "Fuel_Price_Index": np.full(len(dates_all), 85.0),
            "EV_Adoption_Index": np.linspace(40.0, 90.0, len(dates_all)),
        }
    )

    events = clean.clean_events(
        pd.DataFrame(
            {
                "Event_ID": ["EV-1"],
                "Start_Date": ["2027-01"],
                "End_Date": ["2027-01"],
                "Scope_Type": ["Global"],
                "Scope_Value": ["All"],
                "Event_Type": ["Price Change"],
                "Description": ["Annual list-price increase of about 4.5% effective 1 January"],
            }
        )
    )

    years = list(range(2019, 2029))
    price_rows = [{"SKU_ID": s, "Year": y, "Base_Price_USD": 100.0, "Source": "observed"} for s in master["SKU_ID"] for y in years]
    price_tbl = pd.DataFrame(price_rows)
    return train_unc, test_c, master, macro, events, price_tbl


def test_features_strictly_leak_free_after_origin():
    train_unc, test_c, master, macro, events, price_tbl = _synthetic_stage2_inputs()
    origin_d = date(2025, 3, 1)

    tr_pl1, _ = features.build_base_panel(train_unc, test_c, master)
    # Corrupt ALL target observations strictly AFTER origin_d in copy 2
    train_unc2 = train_unc.copy()
    train_unc2.loc[pd.to_datetime(train_unc2["Date"]) > pd.Timestamp(origin_d), "Units_Unconstrained"] = 999999.0
    tr_pl2, _ = features.build_base_panel(train_unc2, test_c, master)

    macro_pl = features.prepare_macro_features(macro)
    price_pl = features.prepare_price_features(price_tbl, events)
    ev_exp, growth = features.prepare_event_panel(events)

    eval_rows = tr_pl1.filter(pl.col("Date") > origin_d).drop(["Units_Unconstrained", "Seasonal_Expected", "is_one_off", "y_for_lag"])
    f1 = features.build_feature_matrix(eval_rows, tr_pl1, macro_pl, price_pl, ev_exp, growth, origin_d)
    f2 = features.build_feature_matrix(eval_rows, tr_pl2, macro_pl, price_pl, ev_exp, growth, origin_d)

    for col in features.NUM_FEATURES:
        np.testing.assert_allclose(f1[col].to_numpy(), f2[col].to_numpy(), rtol=0, atol=1e-9, err_msg=f"Leakage in {col}")


def test_cold_start_predecessor_and_eol_hard_zeros():
    train_unc, test_c, master, macro, events, price_tbl = _synthetic_stage2_inputs()
    tr_pl, te_pl = features.build_base_panel(train_unc, test_c, master)
    macro_pl = features.prepare_macro_features(macro)
    price_pl = features.prepare_price_features(price_tbl, events)
    ev_exp, growth = features.prepare_event_panel(events)

    f_test = features.build_feature_matrix(te_pl, tr_pl, macro_pl, price_pl, ev_exp, growth, date(2026, 10, 1))
    f_pd = f_test.to_pandas()

    # Cold-start AAA-002 inherits predecessor AAA-001 (>0)
    cold = f_pd[f_pd["SKU_ID"] == "AAA-002"]
    assert (cold["pred_origin_roll_mean_12_scaled"] > 50.0).all()
    assert (cold["ev_x_adoption"] > 0).all()

    # BBB-001 EOL is 2027-03: post-EOL months must have in_lifecycle==0 & eol_taper_factor==0
    post_eol = f_pd[(f_pd["SKU_ID"] == "BBB-001") & (pd.to_datetime(f_pd["Date"]) > "2027-03-01")]
    assert (post_eol["in_lifecycle"] == 0.0).all()
    assert (post_eol["eol_taper_factor"] == 0.0).all()


def test_monotone_quantiles_and_hierarchy_consistency():
    q10, q50, q90 = forecast.enforce_monotone_quantiles(
        np.array([-5.0, 20.4, 15.0]),
        np.array([10.2, 12.1, 15.2]),
        np.array([8.0, 30.8, 15.1]),
    )
    assert (q10 >= 0).all() and (q10 <= q50).all() and (q50 <= q90).all()
    assert np.issubdtype(q50.dtype, np.integer)

    fc = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2026-11-01", "2026-11-01", "2026-12-01"]),
            "SKU_ID": ["AAA-001", "AAA-002", "BBB-001"],
            "Region": ["Europe", "India", "Europe"],
            "Product_Family": ["Alpha Parts", "Alpha Parts", "Beta Parts"],
            "Business_Unit": ["Unit X", "Unit X", "Unit Y"],
            "P10": q10,
            "P50": q50,
            "P90": q90,
        }
    )
    rec = forecast.check_hierarchy_consistency(fc)
    assert set(rec["level"]) == {"SKU_Region", "Product_Family", "Business_Unit", "Region"}


def test_validate_submission_catches_errors(tmp_path):
    months = pd.date_range(cfg.FORECAST_START + "-01", cfg.FORECAST_END + "-01", freq="MS").strftime("%Y-%m").tolist()
    test_df = pd.DataFrame(
        {
            "Date": months,
            "Year": [int(m[:4]) for m in months],
            "Month": [int(m[5:7]) for m in months],
            "Product_Family": ["Alpha Parts"] * len(months),
            "Business_Unit": ["Unit X"] * len(months),
            "SKU_ID": ["AAA-001"] * len(months),
            "SKU_Description": ["Alpha 1"] * len(months),
            "Customer_Name": ["Vantara Auto"] * len(months),
            "Sales_Channel": ["Direct OEM"] * len(months),
            "Region": ["Europe"] * len(months),
        }
    )
    t_path = tmp_path / "test.csv"
    test_df.to_csv(t_path, index=False)

    sub_df = pd.DataFrame({"Date": months, "SKU_ID": ["AAA-001"] * len(months), "Region": ["Europe"] * len(months), "Units_Sold_Forecast": [10] * len(months)})
    s_path = tmp_path / "sub.csv"
    sub_df.to_csv(s_path, index=False)

    res = validate_submission.validate(s_path, t_path, forecast_path=None)
    assert res["rows"] == len(months) and res["total_units_forecast"] == 10 * len(months)

    # Negative value -> ValueError
    bad_neg = sub_df.copy()
    bad_neg.loc[0, "Units_Sold_Forecast"] = -1
    bad_neg.to_csv(s_path, index=False)
    with pytest.raises(ValueError, match="non-negative integers"):
        validate_submission.validate(s_path, t_path, forecast_path=None)

    # Float value -> ValueError
    bad_flt = sub_df.copy()
    bad_flt["Units_Sold_Forecast"] = 10.5
    bad_flt.to_csv(s_path, index=False)
    with pytest.raises(ValueError, match="non-negative integers"):
        validate_submission.validate(s_path, t_path, forecast_path=None)

    # Row count mismatch -> ValueError
    sub_df.iloc[:-1].to_csv(s_path, index=False)
    with pytest.raises(ValueError, match="Row count mismatch"):
        validate_submission.validate(s_path, t_path, forecast_path=None)


@pytest.mark.realdata
def test_real_submission_and_forecast_valid():
    if not cfg.SUBMISSION_CSV.exists() or not cfg.TEST_CSV.exists():
        pytest.skip("submission.csv or test.csv not found")
    res = validate_submission.validate(cfg.SUBMISSION_CSV, cfg.TEST_CSV, cfg.FORECAST_PARQUET, cfg.SKU_MASTER_CLEAN)
    assert res["rows"] == 58219
    assert res["months"] == 19
    assert res["p10_total"] <= res["p50_total"] <= res["p90_total"]
    assert cfg.BACKTEST_METRICS.exists()
    bt = pd.read_parquet(cfg.BACKTEST_METRICS)
    assert {"SeasonalNaive", "TSB", "LightGBM_Tweedie"} <= set(bt["model"])