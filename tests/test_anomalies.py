"""Tests for Stage 2 anomaly detection and unconstrained demand recovery (src/anomalies.py).

Synthetic unit tests run anywhere. `@pytest.mark.realdata` tests verify the real Stage 2 outputs
if Stage 1 cleaned parquets exist in outputs/cleaned/.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from math import comb
from src import anomalies, clean, config as cfg


def _make_master() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "SKU_ID": ["AAA-001", "BBB-002"],
            "Product_Family": ["Alpha Parts", "Beta Parts"],
            "Business_Unit": ["Unit X", "Unit Y"],
            "SKU_Description": ["Alpha one", "Beta two"],
            "Size_Class": ["Compact 12", "Compact 12"],
            "Powertrain_Application": ["Universal", "Universal"],
            "Launch_Date": pd.to_datetime(["2018-01-01", "2020-01-01"]),
            "EOL_Date": pd.to_datetime([pd.NaT, "2024-06-01"]),
            "Replaces_SKU": pd.Series([pd.NA, pd.NA], dtype="string"),
            "Lifecycle_Status": ["Active", "Discontinued"],
        }
    )


def _make_events() -> pd.DataFrame:
    return clean.clean_events(
        pd.DataFrame(
            {
                "Event_ID": ["EV-H1", "EV-P1", "EV-S1", "EV-D1"],
                "Start_Date": ["2020-08", "2023-01", "2021-03", "2024-01"],
                "End_Date": ["2020-08", "2023-01", "2021-05", "2024-02"],
                "Scope_Type": ["Region", "Global", "Product_Family", "Customer"],
                "Scope_Value": ["Europe", "All", "Alpha Parts", "Vantara Auto | Europe"],
                "Event_Type": ["Holiday", "Price Change", "Supply Constraint", "Customer Event"],
                "Description": [
                    "European summer plant shutdowns",
                    "Annual list-price increase of about 9.0% effective 1 January",
                    "Global semiconductor shortage",
                    "Labour strike at Vantara Auto European plants",
                ],
            }
        )
    )


def _base_series(
    sku: str = "AAA-001",
    region: str = "Europe",
    family: str = "Alpha Parts",
    bu: str = "Unit X",
    customer: str = "Vantara Auto",
    channel: str = "Direct OEM",
    start: str = "2019-01-01",
    periods: int = 94,
    units: float = 100.0,
) -> pd.DataFrame:
    dates = pd.date_range(start, periods=periods, freq="MS")
    n = len(dates)
    return pd.DataFrame(
        {
            "Date": dates,
            "Year": dates.year.astype("int64"),
            "Month": dates.month.astype("int64"),
            "SKU_ID": pd.Series([sku] * n, dtype="string"),
            "Region": pd.Series([region] * n, dtype="string"),
            "Product_Family": pd.Series([family] * n, dtype="string"),
            "Business_Unit": pd.Series([bu] * n, dtype="string"),
            "SKU_Description": pd.Series(["Alpha one"] * n, dtype="string"),
            "Customer_Name": pd.Series([customer] * n, dtype="string"),
            "Sales_Channel": pd.Series([channel] * n, dtype="string"),
            "Units_Sold": pd.Series([int(units)] * n, dtype="Int64"),
            "Unit_Price_USD": np.full(n, 50.0, dtype="float64"),
            "Revenue_USD": np.full(n, units * 50.0, dtype="float64"),
            "Record_ID": pd.Series([f"R-{sku}-{region[:2]}-{i}" for i in range(n)], dtype="string"),
            "Load_Timestamp": pd.to_datetime(["2026-11-01"] * n),
            "Units_Reported": pd.Series([int(units)] * n, dtype="Int64"),
            "Units_Missing": np.zeros(n, dtype=bool),
            "Fix_Sign": np.zeros(n, dtype=bool),
            "Fix_Scale": np.zeros(n, dtype=bool),
            "Fix_Price": np.zeros(n, dtype=bool),
            "Spike_Candidate": np.zeros(n, dtype=bool),
            "Region_Imputed": np.zeros(n, dtype=bool),
            "Lifecycle_Violation": np.zeros(n, dtype=bool),
        }
    )


def _empty_stockouts() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "Date", "SKU_ID", "Region", "Requested_Units", "Carried_In_Units",
            "Shipped_Units", "Backordered_Units", "Lost_Units", "Fill_Rate_Pct",
            "Stockout_Days", "Reason",
        ]
    )


def test_listed_stockout_recovers_requested_and_logs_shipped_mismatch():
    df = _base_series()
    # Two listed stockout months: 2020-02 matches Shipped_Units=40, 2020-03 has mismatch (train=50 vs shipped=45)
    df.loc[df["Date"] == "2020-02-01", "Units_Sold"] = 40
    df.loc[df["Date"] == "2020-03-01", "Units_Sold"] = 50
    stock = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2020-02-01", "2020-03-01"]),
            "SKU_ID": ["AAA-001", "AAA-001"],
            "Region": ["Europe", "Europe"],
            "Requested_Units": [105, 110],
            "Carried_In_Units": [0, 0],
            "Shipped_Units": [40, 45],
            "Backordered_Units": [20, 25],
            "Lost_Units": [45, 40],
            "Fill_Rate_Pct": [38.1, 40.9],
            "Stockout_Days": [18, 17],
            "Reason": ["Logistics delay", "Tooling breakdown"],
        }
    )
    out, reg, summary = anomalies.detect_and_recover(df, stock, _make_master(), _make_events())

    r1 = out.loc[out["Date"] == "2020-02-01"].iloc[0]
    r2 = out.loc[out["Date"] == "2020-03-01"].iloc[0]
    assert r1["Units_Unconstrained"] == 105.0 and bool(r1["Stockout_Listed"]) and not bool(r1["Imputed"])
    assert r2["Units_Unconstrained"] == 110.0
    assert summary["stockouts"]["shipped_vs_train_mismatches"] == 1
    assert set(reg.loc[reg["type"] == "STOCKOUT_listed", "action"]) == {"fixed"}


def test_unlisted_stockout_detected_and_imputed():
    df = _base_series()
    # 2021-04 is inside EV-S1 Supply Constraint; drop to 20 -> unlisted stockout + backorder catch-up next month
    df.loc[df["Date"] == "2021-04-01", "Units_Sold"] = 20
    df.loc[df["Date"] == "2021-05-01", "Units_Sold"] = 140
    out, reg, _ = anomalies.detect_and_recover(df, _empty_stockouts(), _make_master(), _make_events())

    r = out.loc[out["Date"] == "2021-04-01"].iloc[0]
    assert bool(r["Stockout_Suspected"]) and bool(r["Imputed"])
    assert r["Units_Unconstrained"] >= 90.0
    assert ((reg["Date"] == "2021-04-01") & (reg["type"] == "STOCKOUT_unlisted")).any()


def test_early_buying_holiday_disruption_and_one_off_order():
    df = _base_series(region="Europe")
    # 2022-12 early buying before 9% 2023-01 price hike (EV-P1)
    df.loc[df["Date"] == "2022-12-01", "Units_Sold"] = 160
    # 2020-08 holiday shutdown (EV-H1)
    df.loc[df["Date"] == "2020-08-01", "Units_Sold"] = 60
    # 2024-01 customer strike disruption (EV-D1)
    df.loc[df["Date"] == "2024-01-01", "Units_Sold"] = 55
    # 2025-05 unexplained one-off spike
    df.loc[df["Date"] == "2025-05-01", "Units_Sold"] = 750
    df.loc[df["Date"] == "2025-05-01", "Spike_Candidate"] = True

    _, reg, _ = anomalies.detect_and_recover(df, _empty_stockouts(), _make_master(), _make_events())
    pairs = set(zip(reg["Date"], reg["type"]))
    assert ("2022-12-01", "REAL_early_buying") in pairs
    assert ("2020-08-01", "REAL_holiday") in pairs
    assert ("2024-01-01", "REAL_disruption") in pairs
    assert ("2025-05-01", "REAL_one_off_order") in pairs


def test_structural_break_cycle_change_customer_switch_and_lost_account():
    df = _base_series(region="India", units=100.0)
    # Structural break: step up to 250 from 2023-01 onwards
    df.loc[df["Date"] >= "2023-01-01", "Units_Sold"] = 250
    # Customer switch in 2022-06
    df.loc[df["Date"] >= "2022-06-01", "Customer_Name"] = "Helios Auto Parts"

    # Second series: cycle change from monthly to quarterly, ending in lost account (8 zero months to 2026-10)
    df2 = _base_series(sku="AAA-001", region="North America", units=80.0)
    q_mask = (df2["Date"] >= "2023-01-01") & (df2["Date"] <= "2025-12-01") & (df2["Month"] % 3 != 0)
    df2.loc[q_mask, "Units_Sold"] = 0
    df2.loc[df2["Date"] >= "2026-03-01", "Units_Sold"] = 0

    comb = pd.concat([df, df2], ignore_index=True)
    _, reg, _ = anomalies.detect_and_recover(comb, _empty_stockouts(), _make_master(), _make_events())
    types = set(reg["type"])
    assert "STRUCTURAL_break" in types
    assert "CUSTOMER_switch" in types
    assert "CYCLE_change" in types
    assert "LOST_account" in types


def test_master_data_conflict_and_stage1_error_propagation():
    df = _base_series(sku="BBB-002", family="Beta Parts", bu="Unit Y", start="2019-11-01", periods=60, units=40.0)
    # 2019-12 is 1 month before Launch_Date 2020-01; 2024-07 is after EOL_Date 2024-06
    df.loc[df["Date"] == "2020-06-01", "Fix_Sign"] = True
    df.loc[df["Date"] == "2020-07-01", "Fix_Scale"] = True
    df.loc[df["Date"] == "2020-08-01", "Units_Sold"] = pd.NA
    df.loc[df["Date"] == "2020-08-01", "Units_Missing"] = True

    out, reg, _ = anomalies.detect_and_recover(df, _empty_stockouts(), _make_master(), _make_events())
    assert out.loc[out["Date"] == "2024-07-01", "Units_Unconstrained"].iloc[0] == 0.0
    assert out.loc[out["Date"] == "2019-12-01", "Units_Unconstrained"].iloc[0] == 0.0
    assert set(anomalies.REGISTER_COLS) <= set(reg.columns)
    assert {"MASTER_DATA_conflict", "ERROR_negative", "ERROR_unit_scale", "ERROR_missing_not_zero"} <= set(reg["type"])


def test_dq_report_extension_preserves_stage1(tmp_path):
    dq = tmp_path / "dq.json"
    dq.write_text(json.dumps({"stage": "cleaning", "files": {"train.csv": {"rows_after": 100}}}), encoding="utf-8")
    anomalies._update_dq_report({"rows_anomaly_register": 5}, path=dq)
    loaded = json.loads(dq.read_text(encoding="utf-8"))
    assert loaded["stage"] == "cleaning"
    assert loaded["files"]["train.csv"]["rows_after"] == 100
    assert loaded["stage2_anomalies"]["rows_anomaly_register"] == 5
    assert "anomalies" in loaded["stages_completed"]


@pytest.mark.realdata
def test_real_stage2_outputs_valid():
    for p in (cfg.TRAIN_CLEAN, cfg.STOCKOUTS_CLEAN, cfg.SKU_MASTER_CLEAN, cfg.EVENTS_CLEAN):
        if not p.exists():
            pytest.skip("Stage 1 cleaned parquets not found in outputs/cleaned/")
    summary = anomalies.run(write=True)
    df_unc = pd.read_parquet(cfg.TRAIN_UNCONSTRAINED)
    reg = pd.read_csv(cfg.ANOMALY_REGISTER)
    assert len(df_unc) == len(pd.read_parquet(cfg.TRAIN_CLEAN))
    assert (df_unc["Units_Unconstrained"].dropna() >= 0).all()
    assert summary["stockouts"]["recovered_uplift_units"] >= 0
    assert list(reg.columns[:6]) == ["Date", "SKU_ID", "Region", "type", "reason", "action"]
    assert reg["type"].notna().all() and reg["action"].isin(["fixed", "excluded", "modelled", "kept"]).all()