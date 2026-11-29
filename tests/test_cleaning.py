"""Tests for the cleaning rules (src/clean.py).

Synthetic tests run anywhere. Tests marked `realdata` run the full cleaner on data/raw and are skipped
automatically if the CSVs are not there.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import clean, config as cfg

RAW_COLS = ["Record_ID", "Date", "Year", "Month", "Product_Family", "Business_Unit", "SKU_ID", "SKU_Description",
            "Customer_Name", "Sales_Channel", "Region", "Units_Sold", "Unit_Price_USD", "Revenue_USD", "Load_Timestamp"]


# --------------------------------------------------------------------------- fixtures
def _master() -> pd.DataFrame:
    return pd.DataFrame({
        "SKU_ID": ["AAA-001", "BBB-002"], "Product_Family": ["Alpha Parts", "Beta Parts"],
        "Business_Unit": ["Unit X", "Unit Y"], "SKU_Description": ["Alpha one", "Beta two"],
        "Size_Class": ["Compact 12", "Compact 12"], "Powertrain_Application": ["Universal", "Universal"],
        "Launch_Date": ["2018-01", "2019-03"], "EOL_Date": ["", ""], "Replaces_SKU": ["", ""], "Lifecycle_Status": ["Active", "Active"],
    })


def _events() -> pd.DataFrame:
    return pd.DataFrame({
        "Event_ID": ["E1", "E2"], "Start_Date": ["2019-01", "2020-01"], "End_Date": ["2019-01", "2020-01"],
        "Scope_Type": ["Global", "Global"], "Scope_Value": ["All", "All"], "Event_Type": ["Price Change", "Price Change"],
        "Description": ["Annual list-price increase of about 2.0% effective 1 January",
                        "Annual list-price increase of about 2.0% effective 1 January"],
    })


def _row(i: int, date: str, units: str, region: str = "Europe", **kw) -> dict:
    row = dict(Record_ID=f"R{i:05d}", Date=date, Year=date[:4] if date[:4].isdigit() else "2019", Month="1",
               Product_Family="Alpha Parts", Business_Unit="Unit X", SKU_ID="AAA-001", SKU_Description="Alpha one",
               Customer_Name="Vantara Auto", Sales_Channel="Direct OEM", Region=region, Units_Sold=units,
               Unit_Price_USD="100.0", Revenue_USD="", Load_Timestamp="2019-12-01 10:00:00")
    row.update(kw)
    return row


def _history() -> list[dict]:
    """12 clean months for Europe and 11 for India (June missing) at 10 units, USD 100."""
    rows, i = [], 0
    for region in ("Europe", "India"):
        for m in range(1, 13):
            if region == "India" and m == 6:
                continue
            i += 1
            rows.append(_row(i, f"2019-{m:02d}", "10", region=region, Month=str(m), Revenue_USD="1000.0"))
    return rows


def _clean(extra: list[dict]):
    raw = pd.DataFrame(_history() + extra, columns=RAW_COLS)
    return clean.clean_train(raw, _master(), _events())


def _find(res, rid: str) -> pd.Series:
    d = res.df
    return d.loc[d["Record_ID"] == rid].iloc[0]


# --------------------------------------------------------------------------- normalisers
@pytest.mark.parametrize("raw,expected", [
    ("BSS-032", "BSS-032"), ("BSS032", "BSS-032"), ("PMP_023", "PMP-023"), ("css-007", "CSS-007"),
    ("CSS-31", "CSS-031"), (" CSS-7 ", "CSS-007"), ("  hyd 045", "HYD-045"),
])
def test_normalise_sku(raw, expected):
    assert clean.normalise_sku(pd.Series([raw])).iloc[0] == expected


def test_normalise_sku_invalid_is_na():
    assert clean.normalise_sku(pd.Series(["", "12-345", "ABCD-001"])).isna().all()


@pytest.mark.parametrize("raw,expected", [
    ("APAC", "Asia Pacific"), ("Asia-Pacific", "Asia Pacific"), ("asia pacific ", "Asia Pacific"), ("EU", "Europe"),
    ("EUROPE", "Europe"), ("LATAM", "Latin America"), ("LatAm", "Latin America"), ("Latin-America", "Latin America"),
    ("N. America", "North America"), ("NA", "North America"), ("MEA", "Middle East & Africa"), ("ME&A", "Middle East & Africa"),
    ("Middle East and Africa", "Middle East & Africa"), ("Middle East & Africa ", "Middle East & Africa"), ("india", "India"),
])
def test_normalise_region(raw, expected):
    assert clean.normalise_category(pd.Series([raw]), cfg.REGION_MAP).iloc[0] == expected


@pytest.mark.parametrize("raw,expected", [
    ("T1 Distributor", "Tier-1 Distributor"), ("Tier 1 Distributor", "Tier-1 Distributor"), ("tier-1 distributor", "Tier-1 Distributor"),
    ("After-market", "Aftermarket"), ("AfterMarket", "Aftermarket"), ("OEM Direct", "Direct OEM"), ("Direct-OEM", "Direct OEM"),
    ("DIRECT OEM", "Direct OEM"), ("export ", "Export"),
])
def test_normalise_channel(raw, expected):
    assert clean.normalise_category(pd.Series([raw]), cfg.CHANNEL_MAP).iloc[0] == expected


def test_unknown_labels_become_na():
    assert clean.normalise_category(pd.Series(["Atlantis", ""]), cfg.REGION_MAP).isna().all()


@pytest.mark.parametrize("raw,expected", [
    ("Vantara Auto Inc.", "Vantara Auto"), ("Vantara  Auto", "Vantara Auto"), ("VANTARA AUTO", "Vantara Auto"),
    ("Apex Tier Oe", "Apex Tier One"), ("Vantaraauto", "Vantara Auto"), ("Neon Motor Group", "Nexon Motor Group"),
    ("Falcon Gulf Motors Inc.", "Falcon Gulf Motors"),
])
def test_normalise_customer(raw, expected):
    out, unmapped = clean.normalise_customer(pd.Series([raw]))
    assert out.iloc[0] == expected and not unmapped


def test_customer_unknown_not_forced():
    out, unmapped = clean.normalise_customer(pd.Series(["Totally Different Corp"]))
    assert out.isna().all() and unmapped == ["Totally Different Corp"]


@pytest.mark.parametrize("raw", ["2019-01", "2019/01", "01/2019", "01-2019", "Jan-2019", "Jan 2019", "2019-01-01", " 2019-01 "])
def test_parse_all_date_formats(raw):
    p = clean.parse_month(pd.Series([raw]))
    assert (p["year"].iloc[0], p["month"].iloc[0]) == (2019, 1)


def test_parse_units():
    num, m = clean.parse_units(pd.Series(["4,400", "-", "", " 12 ", "abc", "0"]))
    assert num.iloc[0] == 4400 and num.iloc[3] == 12 and num.iloc[5] == 0
    assert np.isnan(num.iloc[1]) and np.isnan(num.iloc[2])          # '-' and blank are missing, NOT zero
    assert m["dash"].tolist() == [False, True, False, False, False, False]
    assert m["unparseable"].tolist() == [False, False, False, False, True, False]


# --------------------------------------------------------------------------- clean_train rules
def test_duplicate_record_id_latest_timestamp_wins():
    res = _clean([
        _row(900, "2019-04", "50", region="Europe", Record_ID="DUP1", Load_Timestamp="2019-05-01 00:00:00", SKU_ID="BBB-002",
             Product_Family="Beta Parts", Business_Unit="Unit Y", SKU_Description="Beta two"),
        _row(901, "2019-04", "55", region="Europe", Record_ID="DUP1", Load_Timestamp="2019-05-20 00:00:00", SKU_ID="BBB-002",
             Product_Family="Beta Parts", Business_Unit="Unit Y", SKU_Description="Beta two"),
    ])
    r = res.df[res.df["Record_ID"] == "DUP1"]
    assert len(r) == 1 and r["Units_Sold"].iloc[0] == 55


def test_one_row_per_date_sku_region():
    res = _clean([_row(910, "2019/03", "10"), _row(911, "Mar 2019", "10", Load_Timestamp="2019-12-02 00:00:00")])
    assert not res.df.duplicated(["Date", "SKU_ID", "Region"]).any()


def test_dates_parsed_year_month_derived_from_date():
    res = _clean([_row(920, "Jan 2020", "7", Year="1999", Month="12")])
    r = _find(res, "R00920")
    assert r["Date"] == pd.Timestamp("2020-01-01") and r["Year"] == 2020 and r["Month"] == 1


def test_year_typo_2062_falls_back_to_year_month_columns():
    res = _clean([_row(921, "2062-03", "7", Year="2019", Month="3")])
    assert _find(res, "R00921")["Date"] == pd.Timestamp("2019-03-01")


def test_missing_units_are_not_zero_and_no_rows_invented():
    res = _clean([_row(930, "2020-02", "-"), _row(931, "2020-03", "0")])
    assert pd.isna(_find(res, "R00930")["Units_Sold"]) and bool(_find(res, "R00930")["Units_Missing"])
    assert _find(res, "R00931")["Units_Sold"] == 0
    assert len(res.df) == len(_history()) + 2                      # absent months were NOT added as zero rows


def test_thousands_separator_and_negative_sign_fix():
    res = _clean([_row(940, "2020-02", "4,400", Unit_Price_USD="0"), _row(941, "2020-03", "-10")])
    assert _find(res, "R00941")["Units_Sold"] == 10 and bool(_find(res, "R00941")["Fix_Sign"])
    assert _find(res, "R00940")["Units_Reported"] == 4400


def test_scale_error_fixed_but_non_divisible_spike_only_flagged():
    res = _clean([_row(950, "2020-02", "100"), _row(951, "2020-03", "1000", Region="India"), _row(952, "2020-04", "95")])
    assert _find(res, "R00950")["Units_Sold"] == 10 and bool(_find(res, "R00950")["Fix_Scale"])
    assert _find(res, "R00951")["Units_Sold"] == 10 and bool(_find(res, "R00951")["Fix_Scale"])
    r = _find(res, "R00952")
    assert r["Units_Sold"] == 95 and bool(r["Spike_Candidate"]) and not bool(r["Fix_Scale"])


def test_prices_rebuilt_zero_x100_and_currency_and_revenue_recomputed():
    res = _clean([
        _row(960, "2019-02", "0", Unit_Price_USD="0", Revenue_USD="0"),                       # zeroed price on a no-order row
        _row(961, "2019-03", "10", Unit_Price_USD="10000.0", Revenue_USD="100000.0", Region="India"),  # x100
        _row(962, "2020-02", "10", Unit_Price_USD="1.02", Revenue_USD="10.2", Region="India"),   # x0.01
    ])
    d = res.df
    assert (d["Unit_Price_USD"] > 0).all()
    assert (d.loc[d["Date"].dt.year == 2019, "Unit_Price_USD"] == 100.0).all()
    assert (d["Revenue_USD"] - d["Units_Sold"].astype("float64") * d["Unit_Price_USD"]).abs().max() < 0.01
    assert res.stats["revenue_mismatch_rows_after"] == 0


def test_price_grows_with_events_calendar_and_is_same_in_all_regions():
    res = _clean([_row(970, "2020-02", "10", Region="Europe", Unit_Price_USD="102.0"),
                  _row(971, "2020-02", "10", Region="India", Unit_Price_USD="102.0")])
    p = res.df.loc[res.df["Date"] == pd.Timestamp("2020-02-01"), "Unit_Price_USD"]
    assert p.nunique() == 1 and abs(p.iloc[0] - 102.0) < 0.01       # 100 * (1 + 2.0% from the events calendar)


def test_null_region_imputed_from_free_candidate_only():
    res = _clean([_row(980, "2019-06", "10", Region="")])
    r = _find(res, "R00980")
    assert r["Region"] == "India" and bool(r["Region_Imputed"])     # Europe already has 2019-06, India does not


def test_null_region_quarantined_when_ambiguous():
    # SKU BBB-002 has no history -> no candidates -> cannot be filled
    res = _clean([_row(981, "2019-06", "10", Region="", SKU_ID="BBB-002", Product_Family="Beta Parts", Business_Unit="Unit Y")])
    assert (res.quarantine["Record_ID"] == "R00981").any()
    assert res.df["Region"].notna().all()


def test_master_fills_family_and_description():
    res = _clean([_row(990, "2020-02", "10", Product_Family="", SKU_Description="", Region="India")])
    r = _find(res, "R00990")
    assert r["Product_Family"] == "Alpha Parts" and r["SKU_Description"] == "Alpha one"


# --------------------------------------------------------------------------- macro
def test_macro_cleaning():
    months = pd.date_range("2019-01-01", periods=6, freq="MS").strftime("%Y-%m").tolist()
    raw = pd.DataFrame({
        "Date": months + [months[2]],
        "Year": [2019] * 7, "Month": [1, 2, 3, 4, 5, 6, 3],
        "ISM_Manufacturing_PMI": [50.0, 51.0, 52.0, 4.79, 53.0, 54.0, 52.0],
        "Fuel_Price_Index": [80.0, np.nan, 82.0, 83.0, 84.0, 85.0, 82.0],
    })
    issues = clean.IssueLog()
    m = clean.clean_macro(raw, issues)
    assert len(m) == 6 and m["Date"].is_unique                      # duplicate month removed
    assert abs(m.loc[m["Date"] == "2019-04-01", "ISM_Manufacturing_PMI"].iloc[0] - 47.9) < 1e-9
    assert abs(m.loc[m["Date"] == "2019-02-01", "Fuel_Price_Index"].iloc[0] - 81.0) < 1e-9   # interpolated
    assert not m.drop(columns="Date").isna().any().any()
    assert {"duplicate_month"} <= {i["issue_type"] for i in issues.items}


def test_issue_log_skips_zero_counts():
    il = clean.IssueLog()
    il.add("x.csv", "nothing", 0, "none")
    il.add("x.csv", "something", 3, "fixed")
    assert [i["issue_type"] for i in il.items] == ["something"]


# --------------------------------------------------------------------------- real data
@pytest.fixture(scope="module")
def real():
    if not all(p.exists() for p in cfg.RAW_FILES):
        pytest.skip("raw CSVs not found in data/raw")
    train, master, events = (clean.read_raw(cfg.TRAIN_CSV), clean.read_raw(cfg.SKU_MASTER_CSV), clean.read_raw(cfg.EVENTS_CSV))
    return clean.clean_train(train, master, events), train


@pytest.mark.realdata
def test_real_unique_keys_and_canonical_labels(real):
    res, _ = real
    d = res.df
    assert not d.duplicated(["Date", "SKU_ID", "Region"]).any()
    assert d[["Date", "SKU_ID", "Region", "Customer_Name", "Sales_Channel", "Product_Family", "Business_Unit"]].notna().all().all()
    assert set(d["Region"]) == set(cfg.REGIONS)
    assert set(d["Sales_Channel"]) == set(cfg.CHANNELS)
    assert set(d["Customer_Name"]) == set(cfg.CUSTOMERS)
    assert d["SKU_ID"].str.fullmatch(r"[A-Z]{3}-\d{3}").all()
    assert d["Date"].between(cfg.DATA_START, cfg.DATA_END).all()


@pytest.mark.realdata
def test_real_prices_and_revenue_reconcile(real):
    d = real[0].df
    assert (d["Unit_Price_USD"] > 0).all()
    assert (d["Units_Sold"].dropna() >= 0).all()
    assert (d["Revenue_USD"] - d["Units_Sold"].astype("float64") * d["Unit_Price_USD"]).abs().max() < 0.01
    # price identical across regions within SKU-month
    assert d.groupby(["SKU_ID", "Date"])["Unit_Price_USD"].nunique().max() == 1


@pytest.mark.realdata
def test_real_missing_not_zero_and_dedupe_counts(real):
    res, raw = real
    d = res.df
    assert d["Units_Sold"].isna().sum() > 0                          # '-' / null stayed missing
    assert d["Units_Missing"].sum() == d["Units_Sold"].isna().sum()
    assert 0.99 * raw["Record_ID"].nunique() <= len(d) <= raw["Record_ID"].nunique()