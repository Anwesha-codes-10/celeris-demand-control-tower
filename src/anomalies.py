"""Stage 2 - anomaly classification, event attribution, and unconstrained demand recovery.

Run:  python -m src.anomalies

Reads Stage 1 parquet artefacts from outputs/cleaned/, reconciles inventory_stockouts.csv,
detects unlisted stockouts and demand/data anomalies using vectorised rules + robust MAD z-scores/IQR,
produces:
  - outputs/cleaned/train_unconstrained.parquet
  - outputs/anomalies/anomaly_register.csv
and extends outputs/data_quality_report.json with Stage 2 summaries.

All tunable thresholds live in src/config.py. IsolationForest is intentionally skipped
(USE_ISOLATION_FOREST=False) in favour of fast, explainable domain rules + robust statistics.
"""
from __future__ import annotations

import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src import clean
from src import config as cfg

log = logging.getLogger("celeris.anomalies")

KEY = ["Date", "SKU_ID", "Region"]
REGISTER_COLS = [
    "Date",
    "SKU_ID",
    "Region",
    "type",
    "reason",
    "action",
    "Product_Family",
    "Customer_Name",
    "Sales_Channel",
    "units_before",
    "units_after",
]

# Priority used only for the single primary Anomaly_Type column on train_unconstrained.parquet
# (anomaly_register.csv retains all distinct (Date, SKU_ID, Region, type) entries).
TYPE_PRIORITY = [
    "MASTER_DATA_conflict",
    "ERROR_negative",
    "ERROR_unit_scale",
    "ERROR_missing_not_zero",
    "STOCKOUT_listed",
    "STOCKOUT_unlisted",
    "REAL_disruption",
    "REAL_early_buying",
    "REAL_holiday",
    "REAL_one_off_order",
    "STRUCTURAL_break",
    "CYCLE_change",
    "LOST_account",
    "CUSTOMER_switch",
]


# =========================================================================== helpers
def _ensure_month_col(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    p = clean.parse_month(series)
    return clean.month_start(p["year"], p["month"])


def _expand_events(events: pd.DataFrame) -> pd.DataFrame:
    """Expand the ~68 events_calendar rows to one row per (Event_ID, Date, scope)."""
    ev = events.copy()
    if "Start_Month" not in ev.columns:
        ev["Start_Month"] = _ensure_month_col(ev["Start_Date"])
    if "End_Month" not in ev.columns:
        ev["End_Month"] = _ensure_month_col(ev["End_Date"])

    forecast_end = pd.Timestamp(cfg.FORECAST_END + "-01")
    data_end = pd.Timestamp(cfg.DATA_END + "-01")
    open_ended = ev["End_Month"].isna()
    # Open-ended events (e.g. EV-052 capacity expansion) persist through forecast end
    ev.loc[open_ended, "End_Month"] = forecast_end
    ev["End_Month"] = ev["End_Month"].clip(upper=data_end)

    rows: list[dict] = []
    for _, r in ev.iterrows():
        s_ts, e_ts = r["Start_Month"], r["End_Month"]
        if pd.isna(s_ts) or pd.isna(e_ts) or e_ts < s_ts:
            continue
        scope_type = str(r["Scope_Type"]).strip()
        scope_val = str(r["Scope_Value"]).strip()
        cust_val, reg_val = None, None
        if scope_type == "Customer" and "|" in scope_val:
            parts = [x.strip() for x in scope_val.split("|", 1)]
            cust_val, reg_val = parts[0], parts[1]
        elif scope_type == "Customer":
            cust_val = scope_val
        for dt in pd.date_range(s_ts, e_ts, freq="MS"):
            rows.append(
                {
                    "Date": dt,
                    "Event_ID": str(r["Event_ID"]),
                    "Event_Type": str(r["Event_Type"]).strip(),
                    "Scope_Type": scope_type,
                    "Scope_Value": scope_val,
                    "Customer_Scope": cust_val,
                    "Region_Scope": reg_val,
                    "Description": str(r["Description"]).strip(),
                }
            )
    if not rows:
        return pd.DataFrame(
            columns=["Date", "Event_ID", "Event_Type", "Scope_Type", "Scope_Value", "Customer_Scope", "Region_Scope", "Description"]
        )
    return pd.DataFrame(rows)


def _match_events_to_df(df: pd.DataFrame, ev_exp: pd.DataFrame) -> pd.DataFrame:
    """Attach boolean flags and descriptive labels for in-scope events without duplicating rows."""
    out = pd.DataFrame(index=df.index)
    categories = {
        "ev_supply_disrupt": {"Supply Constraint", "Disruption", "Logistics"},
        "ev_holiday": {"Holiday"},
        "ev_customer": {"Customer Event"},
        "ev_system": {"System"},
        "ev_market_entry": {"Market Entry"},
    }
    for col in categories:
        out[col] = False
        out[f"{col}_desc"] = pd.Series("", index=df.index, dtype="string")

    if ev_exp.empty:
        return out

    def _agg_join(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
        g = frame.groupby(keys, dropna=False).agg(
            desc=("Description", lambda s: "; ".join(dict.fromkeys(s))),
            eid=("Event_ID", lambda s: ",".join(dict.fromkeys(s))),
        )
        g["label"] = g["eid"] + ": " + g["desc"]
        return g[["label"]].reset_index()

    for col, etypes in categories.items():
        sub = ev_exp[ev_exp["Event_Type"].isin(etypes)]
        if sub.empty:
            continue
        # Special case: EV-052 is a permanent positive capacity expansion, not a negative disruption
        if col == "ev_customer":
            pos_cap = sub["Description"].str.contains("capacity increase", case=False, na=False)
            sub_disrupt = sub[~pos_cap]
        else:
            sub_disrupt = sub

        if sub_disrupt.empty:
            continue

        scope_specs = [
            ("Global", ["Date"], None),
            ("Region", ["Date", "Region"], {"Scope_Value": "Region"}),
            ("Product_Family", ["Date", "Product_Family"], {"Scope_Value": "Product_Family"}),
            ("Channel", ["Date", "Sales_Channel"], {"Scope_Value": "Sales_Channel"}),
        ]
        for stype, merge_keys, rename_map in scope_specs:
            s = sub_disrupt[sub_disrupt["Scope_Type"] == stype]
            if s.empty:
                continue
            if rename_map:
                s = s.rename(columns=rename_map)
            agg = _agg_join(s, merge_keys)
            merged = df[merge_keys].merge(agg, on=merge_keys, how="left")
            hit = merged["label"].notna().to_numpy()
            out.loc[hit, col] = True
            prev = out.loc[hit, f"{col}_desc"]
            add = merged.loc[hit, "label"].astype("string").to_numpy()
            out.loc[hit, f"{col}_desc"] = np.where(prev == "", add, prev + "; " + add)

        # Customer | Region scope
        sc = sub_disrupt[sub_disrupt["Scope_Type"] == "Customer"].copy()
        if not sc.empty:
            has_reg = sc["Region_Scope"].notna()
            if has_reg.any():
                scr = sc.loc[has_reg].rename(columns={"Customer_Scope": "Customer_Name", "Region_Scope": "Region"})
                agg = _agg_join(scr, ["Date", "Customer_Name", "Region"])
                merged = df[["Date", "Customer_Name", "Region"]].merge(agg, on=["Date", "Customer_Name", "Region"], how="left")
                hit = merged["label"].notna().to_numpy()
                out.loc[hit, col] = True
                prev = out.loc[hit, f"{col}_desc"]
                add = merged.loc[hit, "label"].astype("string").to_numpy()
                out.loc[hit, f"{col}_desc"] = np.where(prev == "", add, prev + "; " + add)
            if (~has_reg).any():
                sc0 = sc.loc[~has_reg].rename(columns={"Customer_Scope": "Customer_Name"})
                agg = _agg_join(sc0, ["Date", "Customer_Name"])
                merged = df[["Date", "Customer_Name"]].merge(agg, on=["Date", "Customer_Name"], how="left")
                hit = merged["label"].notna().to_numpy()
                out.loc[hit, col] = True
                prev = out.loc[hit, f"{col}_desc"]
                add = merged.loc[hit, "label"].astype("string").to_numpy()
                out.loc[hit, f"{col}_desc"] = np.where(prev == "", add, prev + "; " + add)

    # Also capture positive capacity expansion separately (structural break driver)
    cap_ev = ev_exp[ev_exp["Description"].str.contains("capacity increase", case=False, na=False)]
    out["ev_capacity_up"] = False
    out["ev_capacity_up_desc"] = pd.Series("", index=df.index, dtype="string")
    if not cap_ev.empty:
        sc = cap_ev.rename(columns={"Customer_Scope": "Customer_Name", "Region_Scope": "Region"})
        # Flag only the onset month per scope for structural break attribution
        onset = sc.sort_values("Date").groupby(["Customer_Name", "Region"], as_index=False).first()
        merged = df[["Date", "Customer_Name", "Region"]].merge(
            onset[["Date", "Customer_Name", "Region", "Event_ID", "Description"]],
            on=["Date", "Customer_Name", "Region"],
            how="left",
        )
        hit = merged["Event_ID"].notna().to_numpy()
        out.loc[hit, "ev_capacity_up"] = True
        out.loc[hit, "ev_capacity_up_desc"] = (merged.loc[hit, "Event_ID"] + ": " + merged.loc[hit, "Description"]).astype("string").to_numpy()

    return out


def _compute_seasonal_baseline(df: pd.DataFrame, clean_mask: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Compute level-adjusted seasonal expectation per row (vectorised).

    Returns (seasonal_expected, seasonal_factor).
    """
    u = df["Units_Sold"].astype("float64")
    clean_pos = clean_mask & (u > 0)

    # 1. Family-Region-Month seasonal factor (robust fallback for every SKU)
    fr_med = u.where(clean_pos).groupby([df["Product_Family"], df["Region"]]).transform("median")
    frm_med = u.where(clean_pos).groupby([df["Product_Family"], df["Region"], df["Month"]]).transform("median")
    fam_factor = (frm_med / fr_med.replace(0, np.nan)).clip(*cfg.SEASONAL_FACTOR_CLIP).fillna(1.0)

    # 2. SKU-Region-Month seasonal factor where sufficient clean positive obs exist
    sr_med = u.where(clean_pos).groupby([df["SKU_ID"], df["Region"]]).transform("median")
    srm_cnt = u.where(clean_pos).groupby([df["SKU_ID"], df["Region"], df["Month"]]).transform("count")
    srm_med = u.where(clean_pos).groupby([df["SKU_ID"], df["Region"], df["Month"]]).transform("median")
    sku_factor = (srm_med / sr_med.replace(0, np.nan)).clip(*cfg.SEASONAL_FACTOR_CLIP)
    factor = sku_factor.where(srm_cnt >= cfg.MIN_OBS_FOR_SEASONAL, fam_factor).fillna(1.0)

    # 3. Deseasonalise clean positive values and compute centered rolling local level per SKU-Region
    work = pd.DataFrame(
        {
            "SKU_ID": df["SKU_ID"],
            "Region": df["Region"],
            "Date": df["Date"],
            "deseas": np.where(clean_pos, u / factor.replace(0, np.nan), np.nan),
        },
        index=df.index,
    ).sort_values(["SKU_ID", "Region", "Date"], kind="stable")

    rolling_lvl = work.groupby(["SKU_ID", "Region"])["deseas"].transform(
        lambda s: s.rolling(cfg.SEASONAL_LEVEL_WINDOW, center=True, min_periods=1).median()
    )
    # Fill masked gaps inside a series by forward/backward fill within SKU-Region
    work["lvl"] = rolling_lvl
    work["lvl"] = work.groupby(["SKU_ID", "Region"])["lvl"].ffill().bfill()

    # Fallback to SKU median, then Product_Family median, then 0
    lvl = work["lvl"].reindex(df.index)
    sku_all_med = u.where(clean_pos).groupby(df["SKU_ID"]).transform("median")
    fam_all_med = u.where(clean_pos).groupby(df["Product_Family"]).transform("median")
    lvl = lvl.fillna(sr_med).fillna(sku_all_med).fillna(fam_all_med).fillna(0.0)

    expected = (lvl * factor).clip(lower=0.0)
    return expected, factor


# =========================================================================== core pipeline
def detect_and_recover(
    train_clean: pd.DataFrame,
    stockouts_clean: pd.DataFrame,
    master_clean: pd.DataFrame,
    events_clean: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Run Stage 2 anomaly classification and unconstrained demand recovery."""
    t_start = time.perf_counter()
    df = train_clean.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(KEY, kind="stable").reset_index(drop=True)

    register_chunks: list[pd.DataFrame] = []

    def add_reg(mask: pd.Series | np.ndarray, atype: str, reason: str | pd.Series, action: str, u_before: pd.Series, u_after: pd.Series) -> None:
        m = pd.Series(mask, index=df.index).fillna(False).to_numpy(bool)
        if not m.any():
            return
        r_series = reason if isinstance(reason, pd.Series) else pd.Series(reason, index=df.index)
        chunk = pd.DataFrame(
            {
                "Date": df.loc[m, "Date"].dt.strftime("%Y-%m-%d"),
                "SKU_ID": df.loc[m, "SKU_ID"].astype(str),
                "Region": df.loc[m, "Region"].astype(str),
                "type": atype,
                "reason": r_series.loc[m].astype(str),
                "action": action,
                "Product_Family": df.loc[m, "Product_Family"].astype(str),
                "Customer_Name": df.loc[m, "Customer_Name"].astype(str),
                "Sales_Channel": df.loc[m, "Sales_Channel"].astype(str),
                "units_before": pd.to_numeric(u_before.loc[m], errors="coerce").to_numpy(),
                "units_after": pd.to_numeric(u_after.loc[m], errors="coerce").to_numpy(),
            }
        )
        register_chunks.append(chunk)

    u_raw_clean = df["Units_Sold"].astype("float64")
    u_unc = u_raw_clean.copy()

    # ------------------------------------------------------------------ 1. Stockouts (listed)
    t0 = time.perf_counter()
    st = stockouts_clean.copy()
    st["Date"] = pd.to_datetime(st["Date"])
    st = st.sort_values(KEY).drop_duplicates(KEY, keep="last")

    merged_st = df[KEY].merge(st, on=KEY, how="left", indicator=True)
    stockout_listed = merged_st["_merge"].eq("both").to_numpy()

    # Check unmatched stockout rows (present in stockouts_clean, absent in train_clean)
    st_keys_in_train = df[KEY].merge(st[KEY], on=KEY, how="inner")
    unmatched_stockouts = int(len(st) - len(st_keys_in_train))

    # Verify Units_Sold == Shipped_Units on listed stockout rows
    shipped_st = pd.to_numeric(merged_st["Shipped_Units"], errors="coerce")
    req_st = pd.to_numeric(merged_st["Requested_Units"], errors="coerce")
    mismatch_mask = pd.Series(stockout_listed, index=df.index) & (
        u_raw_clean.isna() | shipped_st.isna() | (u_raw_clean.fillna(-1) != shipped_st.fillna(-2))
    )
    n_shipped_mismatch = int(mismatch_mask.sum())
    sample_mismatches = (
        df.loc[mismatch_mask, KEY]
        .assign(
            train_units=u_raw_clean.loc[mismatch_mask].to_numpy(),
            stockout_shipped=shipped_st.loc[mismatch_mask].to_numpy(),
        )
        .head(10)
        .assign(Date=lambda x: x["Date"].dt.strftime("%Y-%m-%d"))
        .to_dict("records")
    )
    log.info(
        "1/7 listed stockouts: %d matched train rows (%d unmatched stockout rows); Shipped_Units mismatches=%d (%.2fs)",
        int(stockout_listed.sum()),
        unmatched_stockouts,
        n_shipped_mismatch,
        time.perf_counter() - t0,
    )

    # Set Units_Unconstrained = Requested_Units in listed stockout months
    listed_valid_req = pd.Series(stockout_listed, index=df.index) & req_st.notna()
    u_unc = u_unc.where(~listed_valid_req, req_st.clip(lower=0.0))

    df["Stockout_Listed"] = stockout_listed
    df["Stockout_Requested_Units"] = req_st.to_numpy()
    df["Stockout_Shipped_Units"] = shipped_st.to_numpy()
    df["Stockout_Backordered_Units"] = pd.to_numeric(merged_st["Backordered_Units"], errors="coerce").to_numpy()
    df["Stockout_Lost_Units"] = pd.to_numeric(merged_st["Lost_Units"], errors="coerce").to_numpy()
    df["Stockout_Fill_Rate_Pct"] = pd.to_numeric(merged_st["Fill_Rate_Pct"], errors="coerce").to_numpy()
    df["Stockout_Days"] = pd.to_numeric(merged_st["Stockout_Days"], errors="coerce").to_numpy()
    df["Stockout_Reason"] = merged_st["Reason"].astype("string").to_numpy()

    st_reason = (
        "Listed stockout ("
        + df["Stockout_Reason"].fillna("Unknown")
        + ", fill="
        + df["Stockout_Fill_Rate_Pct"].round(1).astype(str)
        + "%): recovered Requested_Units"
    )
    add_reg(listed_valid_req, "STOCKOUT_listed", st_reason, "fixed", u_raw_clean, u_unc)

    # ------------------------------------------------------------------ 2. Events expansion & scope match
    t0 = time.perf_counter()
    ev_exp = _expand_events(events_clean)
    ev_flags = _match_events_to_df(df, ev_exp)
    _, annual_growth = clean.parse_price_events(events_clean)
    log.info("2/7 events expanded (%d event-months) and matched to scope (%.2fs)", len(ev_exp), time.perf_counter() - t0)

    # ------------------------------------------------------------------ 3. Lifecycle & Master data conflicts
    t0 = time.perf_counter()
    mm = master_clean.set_index("SKU_ID")
    launch = pd.to_datetime(df["SKU_ID"].map(mm["Launch_Date"]))
    eol = pd.to_datetime(df["SKU_ID"].map(mm["EOL_Date"]))
    pos_sale = u_raw_clean.fillna(0) > 0
    before_launch = pos_sale & launch.notna() & (df["Date"] < launch)
    after_eol = pos_sale & eol.notna() & (df["Date"] > eol)

    # Months before launch
    months_early = ((launch.dt.year - df["Date"].dt.year) * 12 + (launch.dt.month - df["Date"].dt.month)).fillna(0)
    pre_launch_cnt = before_launch.groupby(df["SKU_ID"]).transform("sum")

    if cfg.LIFECYCLE_CONFLICT_POLICY == "smart_launch":
        pilot_before = before_launch & (months_early <= cfg.LIFECYCLE_PILOT_MONTHS) & (pre_launch_cnt <= cfg.LIFECYCLE_PILOT_MONTHS)
        master_err_before = before_launch & ~pilot_before
    else:
        pilot_before = before_launch
        master_err_before = pd.Series(False, index=df.index)

    # Business Rule 5: zero out sales after EOL and pilot/isolated pre-launch anomalies
    u_unc = u_unc.where(~(after_eol | pilot_before), 0.0)
    add_reg(after_eol, "MASTER_DATA_conflict", "Positive sales after EOL_Date (Business Rule 5)", "fixed", u_raw_clean, u_unc)
    add_reg(pilot_before, "MASTER_DATA_conflict", "Isolated pre-Launch_Date transaction (pilot/rule 5)", "excluded", u_raw_clean, u_unc)
    add_reg(
        master_err_before,
        "MASTER_DATA_conflict",
        "Repeated sales >2 months before Launch_Date (likely master Launch_Date error)",
        "kept",
        u_raw_clean,
        u_unc,
    )
    in_lifecycle = (launch.isna() | (df["Date"] >= launch)) & (eol.isna() | (df["Date"] <= eol))
    log.info(
        "3/7 lifecycle conflicts: before_launch=%d, after_eol=%d (%.2fs)",
        int(before_launch.sum()),
        int(after_eol.sum()),
        time.perf_counter() - t0,
    )

    # ------------------------------------------------------------------ 4. Seasonal baseline & Stage 1 error log
    t0 = time.perf_counter()
    clean_for_base = (
        (~df["Units_Missing"])
        & (~df["Stockout_Listed"])
        & (~df["Fix_Scale"])
        & (~df["Spike_Candidate"])
        & (~before_launch)
        & (~after_eol)
        & (~ev_flags["ev_supply_disrupt"])
    )
    seasonal_expected, _ = _compute_seasonal_baseline(df, clean_for_base)
    df["Seasonal_Expected"] = seasonal_expected.round(2)

    # Propagate Stage 1 fixes to anomaly_register.csv
    add_reg(df["Fix_Sign"], "ERROR_negative", "Negative Units_Sold (~SKU-region median); sign flipped in Stage 1", "fixed", df["Units_Reported"].astype("float64"), u_raw_clean)
    add_reg(df["Fix_Scale"], "ERROR_unit_scale", "Units_Sold x10/x100 appended zero error fixed in Stage 1", "fixed", df["Units_Reported"].astype("float64"), u_raw_clean)

    # Missing units (Business Rule 3) - annotate ERP migration if applicable
    erp_miss = df["Units_Missing"] & ev_flags["ev_system"]
    miss_reason = pd.Series("Raw Units_Sold was '-' or blank (missing is NOT zero)", index=df.index)
    miss_reason = miss_reason.where(~erp_miss, "Missing Units_Sold during ERP migration (" + ev_flags["ev_system_desc"] + ")")
    add_reg(df["Units_Missing"], "ERROR_missing_not_zero", miss_reason, "kept", u_raw_clean, u_unc)

    # Stage 2 residual unit-scale check (extreme spikes with exact x10/x100 or rare x0.1/x0.01 drops)
    rel_exp = u_raw_clean / seasonal_expected.replace(0, np.nan)
    s2_scale_hi = (
        df["Spike_Candidate"]
        & (rel_exp >= cfg.STAGE2_SCALE_HIGH_REL)
        & ((u_raw_clean % 10 == 0) | (u_raw_clean % 100 == 0))
    )
    s2_factor = np.where((u_raw_clean % 100 == 0) & ((u_raw_clean / 100.0) / seasonal_expected.replace(0, np.nan)).between(0.4, 2.5), 100.0, 10.0)
    s2_hi_valid = s2_scale_hi & ((u_raw_clean / s2_factor) / seasonal_expected.replace(0, np.nan)).between(0.4, 2.5)
    u_unc = u_unc.where(~s2_hi_valid, (u_raw_clean / s2_factor).round())
    add_reg(
        s2_hi_valid,
        "ERROR_unit_scale",
        "Extreme spike divisible by 10/100 landing near seasonal expectation (Stage 2 scale fix)",
        "fixed",
        u_raw_clean,
        u_unc,
    )

    s2_lo = (
        (~df["Units_Missing"])
        & (~df["Stockout_Listed"])
        & (u_raw_clean > 0)
        & (seasonal_expected >= cfg.STAGE2_SCALE_MIN_BASELINE)
        & (rel_exp <= cfg.STAGE2_SCALE_LOW_MAX_REL)
    )
    s2_lo_10 = s2_lo & ((u_raw_clean * 10.0) / seasonal_expected).between(0.6, 1.6)
    s2_lo_100 = s2_lo & ~s2_lo_10 & ((u_raw_clean * 100.0) / seasonal_expected).between(0.6, 1.6)
    s2_lo_valid = s2_lo_10 | s2_lo_100
    s2_lo_mult = np.where(s2_lo_100, 100.0, 10.0)
    u_unc = u_unc.where(~s2_lo_valid, (u_raw_clean * s2_lo_mult).round())
    add_reg(
        s2_lo_valid,
        "ERROR_unit_scale",
        "Decimal slip (x0.1/x0.01 vs seasonal expectation) rescaled in Stage 2",
        "fixed",
        u_raw_clean,
        u_unc,
    )
    log.info("4/7 seasonal baseline + Stage 1/2 unit errors done (%.2fs)", time.perf_counter() - t0)

    # ------------------------------------------------------------------ 5. Unlisted stockouts
    t0 = time.perf_counter()
    df = df.assign(_original_index=df.index)
    df = df.sort_values(["SKU_ID", "Region", "Date"], kind="stable").reset_index(drop=True)
    order_idx = df["_original_index"].to_numpy()
    u_raw_clean = u_raw_clean.iloc[order_idx].reset_index(drop=True)
    u_unc = u_unc.iloc[order_idx].reset_index(drop=True)
    df = df.drop(columns="_original_index")
    # Re-align series after sort? Wit: df was sorted by KEY=(Date,SKU,Region), now sort by (SKU,Region,Date) cleanly via index permutation
    # To avoid index mismatch with ev_flags/seasonal_expected, work on explicit series aligned before re-sorting:
    order_sr = np.lexsort((df["Date"].to_numpy(), df["Region"].astype(str).to_numpy(), df["SKU_ID"].astype(str).to_numpy()))
    inv_order = np.argsort(order_sr)

    u_sr = u_raw_clean.to_numpy()[order_sr]
    exp_sr = seasonal_expected.to_numpy()[order_sr]
    sku_sr = df["SKU_ID"].to_numpy()[order_sr]
    reg_sr = df["Region"].to_numpy()[order_sr]
    same_next = np.zeros(len(df), dtype=bool)
    same_next[:-1] = (sku_sr[:-1] == sku_sr[1:]) & (reg_sr[:-1] == reg_sr[1:])
    next_u = np.where(same_next, np.roll(u_sr, -1), np.nan)
    next_exp = np.where(same_next, np.roll(exp_sr, -1), np.nan)
    catchup_next = (pd.Series(next_u[inv_order], index=df.index) >= cfg.BACKORDER_CATCHUP_RATIO * pd.Series(next_exp[inv_order], index=df.index)).fillna(False)

    zero_frac = (u_raw_clean == 0).groupby([df["SKU_ID"], df["Region"]]).transform("mean").fillna(1.0)
    drop_cand = (
        (~df["Stockout_Listed"])
        & (~df["Units_Missing"])
        & in_lifecycle
        & (~s2_lo_valid)
        & (seasonal_expected >= cfg.UNLISTED_STOCKOUT_MIN_BASELINE)
        & (u_raw_clean < cfg.UNLISTED_STOCKOUT_DROP_RATIO * seasonal_expected)
    )
    unlisted_event = drop_cand & ev_flags["ev_supply_disrupt"]
    unlisted_catchup = drop_cand & catchup_next & (~ev_flags["ev_holiday"]) & (~ev_flags["ev_customer"])
    unlisted_severe = (
        drop_cand
        & (u_raw_clean <= cfg.UNLISTED_SEVERE_DROP_RATIO * seasonal_expected)
        & (zero_frac <= cfg.UNLISTED_STOCKOUT_MAX_ZERO_FRAC)
        & (~ev_flags["ev_holiday"])
        & (~ev_flags["ev_customer"])
    )
    stockout_suspected = unlisted_event | unlisted_catchup | unlisted_severe
    imputed_vals = np.maximum(u_raw_clean, np.round(seasonal_expected))
    u_unc = u_unc.where(~stockout_suspected, imputed_vals)

    df["Stockout_Suspected"] = stockout_suspected.to_numpy()
    df["Imputed"] = stockout_suspected.to_numpy()

    unl_reason = np.where(
        unlisted_event,
        "Unlisted stockout: drop + active supply/disruption event (" + ev_flags["ev_supply_disrupt_desc"] + ")",
        np.where(
            unlisted_catchup,
            "Unlisted stockout: drop followed by backorder catch-up spike in t+1",
            "Unlisted stockout: severe unexplained drop on continuous SKU-Region",
        ),
    )
    add_reg(stockout_suspected, "STOCKOUT_unlisted", pd.Series(unl_reason, index=df.index), "fixed", u_raw_clean, u_unc)
    log.info("5/7 unlisted stockouts detected & imputed: %d rows (%.2fs)", int(stockout_suspected.sum()), time.perf_counter() - t0)

    # ------------------------------------------------------------------ 6. Real events + MAD/IQR outliers + structural/cycle/customer
    t0 = time.perf_counter()
    # Residual statistics on log1p(u) - log1p(seasonal_expected)
    valid_res = (~df["Units_Missing"]) & (~df["Stockout_Listed"]) & (~stockout_suspected) & (~s2_hi_valid) & (~s2_lo_valid)
    log_res = np.log1p(u_raw_clean.clip(lower=0)) - np.log1p(seasonal_expected.clip(lower=0))

    med_r = log_res.where(valid_res).groupby([df["Product_Family"], df["Region"]]).transform("median")
    mad_r = (log_res - med_r).abs().where(valid_res).groupby([df["Product_Family"], df["Region"]]).transform("median")
    robust_z = (0.6745 * (log_res - med_r) / mad_r.replace(0, np.nan)).fillna(0.0)

    q1 = log_res.where(valid_res).groupby([df["Product_Family"], df["Region"]]).transform(lambda s: s.quantile(0.25))
    q3 = log_res.where(valid_res).groupby([df["Product_Family"], df["Region"]]).transform(lambda s: s.quantile(0.75))
    iqr = (q3 - q1).replace(0, np.nan)
    iqr_outlier = valid_res & ((log_res > q3 + cfg.IQR_MULTIPLIER * iqr) | (log_res < q1 - cfg.IQR_MULTIPLIER * iqr))
    stat_spike = valid_res & ((robust_z >= cfg.ROBUST_Z_THRESHOLD) | (iqr_outlier & (log_res > 0)))
    stat_drop = valid_res & ((robust_z <= -cfg.ROBUST_Z_THRESHOLD) | (iqr_outlier & (log_res < 0)))

    # REAL_early_buying: Nov/Dec surge before Jan price rise >= EARLY_BUYING_MIN_PRICE_HIKE_PCT
    next_jan_year = df["Date"].dt.year + 1
    next_hike = next_jan_year.map(annual_growth).fillna(0.0)
    early_buying = (
        valid_res
        & df["Month"].isin([11, 12])
        & (next_hike >= cfg.EARLY_BUYING_MIN_PRICE_HIKE_PCT)
        & (seasonal_expected >= cfg.UNLISTED_STOCKOUT_MIN_BASELINE)
        & (u_raw_clean >= cfg.EARLY_BUYING_SURGE_RATIO * seasonal_expected)
    )
    eb_reason = (
        "Pre-January price increase forward buying (upcoming "
        + next_hike.round(1).astype(str)
        + "% hike in "
        + next_jan_year.astype(str)
        + "-01)"
    )
    add_reg(early_buying, "REAL_early_buying", eb_reason, "modelled", u_raw_clean, u_unc)

    # REAL_holiday
    holiday_hit = (
        valid_res
        & ev_flags["ev_holiday"]
        & (
            (u_raw_clean <= cfg.EVENT_IMPACT_LOW_RATIO * seasonal_expected)
            | (u_raw_clean >= cfg.EVENT_IMPACT_HIGH_RATIO * seasonal_expected)
            | (robust_z.abs() >= 2.5)
        )
    )
    add_reg(holiday_hit, "REAL_holiday", ev_flags["ev_holiday_desc"], "modelled", u_raw_clean, u_unc)

    # REAL_disruption (COVID lockdowns, strikes, Red Sea logistics)
    disrupt_hit = (
        valid_res
        & (ev_flags["ev_supply_disrupt"] | ev_flags["ev_customer"])
        & (
            (u_raw_clean <= cfg.EVENT_IMPACT_LOW_RATIO * seasonal_expected)
            | (robust_z <= -2.5)
        )
    )
    dis_desc = np.where(ev_flags["ev_customer"], ev_flags["ev_customer_desc"], ev_flags["ev_supply_disrupt_desc"])
    add_reg(disrupt_hit, "REAL_disruption", pd.Series(dis_desc, index=df.index), "modelled", u_raw_clean, u_unc)

    # REAL_one_off_order: remaining Spike_Candidate or robust positive statistical spike not explained above
    explained_pos = early_buying | holiday_hit | ev_flags["ev_capacity_up"]
    one_off = valid_res & (df["Spike_Candidate"] | stat_spike) & (~explained_pos) & (u_raw_clean > 0)
    add_reg(
        one_off,
        "REAL_one_off_order",
        "Unexplained high-demand spike (Stage 1 Spike_Candidate / MAD z-score >= " + str(cfg.ROBUST_Z_THRESHOLD) + ")",
        "excluded",
        u_raw_clean,
        u_unc,
    )

    debug_mask = (
        (df["SKU_ID"] == "AAA-001") &
        (df["Region"] == "North America")
    )


    # Vectorised Structural break, Cycle change, Customer switch, Lost account in (SKU_ID, Region, Date) order
    w_df = pd.DataFrame(
        {
            "orig_idx": df.index.to_numpy(),
            "SKU_ID": df["SKU_ID"].to_numpy(),
            "Region": df["Region"].to_numpy(),
            "Date": df["Date"].to_numpy(),
            "Customer_Name": df["Customer_Name"].to_numpy(),
            "u": u_unc.to_numpy(),
            "u_observed": u_raw_clean.to_numpy(),
            "eol": eol.to_numpy(),
            "ev_cap": ev_flags["ev_capacity_up"].to_numpy(),
            "ev_cap_desc": ev_flags["ev_capacity_up_desc"].to_numpy(),
            "ev_me": ev_flags["ev_market_entry"].to_numpy(),
            "ev_me_desc": ev_flags["ev_market_entry_desc"].to_numpy(),
        }
    ).sort_values(["SKU_ID", "Region", "Date"], kind="stable").reset_index(drop=True)

    grp = w_df.groupby(["SKU_ID", "Region"], sort=False)

    # Structural break: trailing W months vs forward W months median ratio
    W = cfg.STRUCTURAL_BREAK_WINDOW
    prev_cols = pd.concat([grp["u"].shift(i) for i in range(1, W + 1)], axis=1)
    next_cols = pd.concat([grp["u"].shift(-i) for i in range(0, W)], axis=1)
    prev_med = prev_cols.median(axis=1)
    next_med = next_cols.median(axis=1)
    prev_cnt = prev_cols.notna().sum(axis=1)
    next_cnt = next_cols.notna().sum(axis=1)
    sb_ratio = (next_med + 1.0) / (prev_med + 1.0)
    sb_cand = (
        (prev_cnt >= cfg.STRUCTURAL_BREAK_MIN_OBS)
        & (next_cnt >= cfg.STRUCTURAL_BREAK_MIN_OBS)
        & ((sb_ratio >= cfg.STRUCTURAL_BREAK_RATIO) | (sb_ratio <= 1.0 / cfg.STRUCTURAL_BREAK_RATIO))
    )
    w_df["sb_score"] = np.where(sb_cand, np.abs(np.log(sb_ratio)), -1.0)
    sb_best_idx = w_df.loc[w_df["sb_score"] > 0].groupby(["SKU_ID", "Region"])["sb_score"].idxmax()
    sb_mask_w = np.zeros(len(w_df), dtype=bool)
    sb_mask_w[sb_best_idx.to_numpy()] = True
    # Also include explicit capacity expansion / market entry events
    sb_mask_w = sb_mask_w | w_df["ev_cap"] | w_df["ev_me"]
    sb_reason_w = np.where(
        w_df["ev_cap"],
        w_df["ev_cap_desc"],
        np.where(
            w_df["ev_me"],
            w_df["ev_me_desc"],
            "Sustained level shift (" + pd.Series(sb_ratio).round(2).astype(str) + "x trailing " + str(W) + "-month median)",
        ),
    )

    # Cycle change: trailing C months ADI vs forward C months ADI
    C = cfg.CYCLE_WINDOW
    c_prev = pd.concat([grp["u"].shift(i) for i in range(1, C + 1)], axis=1)
    c_next = pd.concat([grp["u"].shift(-i) for i in range(0, C)], axis=1)
    n_prev = c_prev.notna().sum(axis=1)
    n_next = c_next.notna().sum(axis=1)
    pos_prev = (c_prev > 0).sum(axis=1).replace(0, np.nan)
    pos_next = (c_next > 0).sum(axis=1).replace(0, np.nan)
    adi_prev = n_prev / pos_prev
    adi_next = n_next / pos_next
    zf_prev = (c_prev == 0).sum(axis=1) / n_prev.replace(0, np.nan)
    zf_next = (c_next == 0).sum(axis=1) / n_next.replace(0, np.nan)
    cy_cand = (
        (n_prev >= C)
        & (n_next >= C)
        & ((adi_next - adi_prev).abs() >= cfg.CYCLE_ADI_DELTA)
        & ((zf_next - zf_prev).abs() >= cfg.CYCLE_ZERO_FRAC_DELTA)
    )
    w_df["cy_score"] = np.where(cy_cand, (adi_next - adi_prev).abs(), -1.0)
    cy_best_idx = w_df.loc[w_df["cy_score"] > 0].groupby(["SKU_ID", "Region"])["cy_score"].idxmax()
    cy_mask_w = np.zeros(len(w_df), dtype=bool)
    cy_mask_w[cy_best_idx.to_numpy()] = True
    cy_reason_w = (
        "Ordering-cycle change: ADI shifted "
        + adi_prev.round(2).astype(str)
        + " -> "
        + adi_next.round(2).astype(str)
    )

    # Customer switch within (SKU_ID, Region)
    prev_cust = grp["Customer_Name"].shift(1)
    cswitch_w = prev_cust.notna() & (w_df["Customer_Name"] != prev_cust)
    cswitch_reason_w = "Customer changed within SKU-Region: " + prev_cust.fillna("") + " -> " + w_df["Customer_Name"]

    # Lost account: active SKU with >=6 prior positive months ending in >=6 consecutive zero months at DATA_END
    data_end_ts = pd.Timestamp(cfg.DATA_END + "-01")
    obs_grp = w_df.groupby(["SKU_ID", "Region"], sort=False)["u_observed"]
    z_tail = pd.concat([obs_grp.shift(i) for i in range(0, cfg.LOST_ACCOUNT_MIN_ZERO_TAIL)], axis=1)
    all_zero_tail = (z_tail == 0).all(axis=1) & (z_tail.notna().sum(axis=1) == cfg.LOST_ACCOUNT_MIN_ZERO_TAIL)
    prior_pos = (w_df["u_observed"] > 0).groupby([w_df["SKU_ID"], w_df["Region"]]).cumsum()
    still_active = pd.Series(w_df["eol"]).isna() | (pd.Series(w_df["eol"]) > data_end_ts)
    lost_w = (w_df["Date"] == data_end_ts) & all_zero_tail & (prior_pos >= cfg.LOST_ACCOUNT_MIN_PRIOR_POS) & still_active.to_numpy()
    lost_reason_w = (
        "Active SKU ended with >="
        + str(cfg.LOST_ACCOUNT_MIN_ZERO_TAIL)
        + " consecutive zero months after >="
        + str(cfg.LOST_ACCOUNT_MIN_PRIOR_POS)
        + " positive months"
    )

    # Map w_df masks back to df index order
    inv_w = np.argsort(w_df["orig_idx"].to_numpy())
    add_reg(sb_mask_w[inv_w], "STRUCTURAL_break", pd.Series(sb_reason_w[inv_w], index=df.index), "modelled", u_raw_clean, u_unc)
    add_reg(cy_mask_w[inv_w], "CYCLE_change", pd.Series(cy_reason_w.to_numpy()[inv_w], index=df.index), "modelled", u_raw_clean, u_unc)
    add_reg(cswitch_w.to_numpy()[inv_w], "CUSTOMER_switch", pd.Series(cswitch_reason_w.to_numpy()[inv_w], index=df.index), "kept", u_raw_clean, u_unc)
    add_reg(lost_w.to_numpy()[inv_w], "LOST_account", lost_reason_w, "excluded", u_raw_clean, u_unc)

    log.info("6/7 event/statistical/structural/cycle/account anomalies classified (%.2fs)", time.perf_counter() - t0)

    # ------------------------------------------------------------------ 7. Assemble register & train_unconstrained
    t0 = time.perf_counter()
    if register_chunks:
        reg_df = pd.concat(register_chunks, ignore_index=True)
        reg_df = reg_df.sort_values(["Date", "SKU_ID", "Region", "type"], kind="stable").drop_duplicates(
            ["Date", "SKU_ID", "Region", "type"], keep="first"
        ).reset_index(drop=True)
    else:
        reg_df = pd.DataFrame(columns=REGISTER_COLS)

    # Assign primary anomaly label back onto train_unconstrained
    rank_map = {t: i for i, t in enumerate(TYPE_PRIORITY)}
    if not reg_df.empty:
        reg_tmp = reg_df.copy()
        reg_tmp["_rank"] = reg_tmp["type"].map(rank_map).fillna(999)
        reg_tmp["Date_dt"] = pd.to_datetime(reg_tmp["Date"])
        primary = (
            reg_tmp.sort_values("_rank", kind="stable")
            .drop_duplicates(["Date_dt", "SKU_ID", "Region"], keep="first")
            .rename(columns={"type": "Anomaly_Type", "action": "Anomaly_Action"})
        )

        primary["Date"] = primary["Date_dt"]

        primary = primary[
            ["Date", "SKU_ID", "Region", "Anomaly_Type", "Anomaly_Action"]
        ]
        df = df.merge(primary, on=KEY, how="left")
    else:
        df["Anomaly_Type"] = pd.Series(pd.NA, index=df.index, dtype="string")
        df["Anomaly_Action"] = pd.Series(pd.NA, index=df.index, dtype="string")

    df["Anomaly_Flag"] = df["Anomaly_Type"].notna().to_numpy()
    df["Anomaly_Type"] = df["Anomaly_Type"].astype("string")
    df["Anomaly_Action"] = df["Anomaly_Action"].astype("string")
    df["Units_Unconstrained"] = u_unc.clip(lower=0.0).astype("float64")
    df["Revenue_Unconstrained"] = (df["Units_Unconstrained"] * df["Unit_Price_USD"]).round(2)

    df = df.sort_values(KEY, kind="stable").reset_index(drop=True)

    counts_by_type = reg_df["type"].value_counts().to_dict() if not reg_df.empty else {}
    counts_by_action = reg_df["action"].value_counts().to_dict() if not reg_df.empty else {}
    total_sold = float(u_raw_clean.sum(skipna=True))
    total_unc = float(df["Units_Unconstrained"].sum(skipna=True))

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "runtime_seconds": round(time.perf_counter() - t_start, 3),
        "rows_train_unconstrained": int(len(df)),
        "rows_anomaly_register": int(len(reg_df)),
        "stockouts": {
            "listed_matched_rows": int(df["Stockout_Listed"].sum()),
            "listed_unmatched_rows": unmatched_stockouts,
            "shipped_vs_train_mismatches": n_shipped_mismatch,
            "shipped_mismatch_sample": sample_mismatches,
            "unlisted_suspected_rows": int(df["Stockout_Suspected"].sum()),
            "imputed_rows": int(df["Imputed"].sum()),
            "units_sold_total": round(total_sold, 2),
            "units_unconstrained_total": round(total_unc, 2),
            "recovered_uplift_units": round(total_unc - total_sold, 2),
        },
        "anomaly_counts_by_type": {str(k): int(v) for k, v in counts_by_type.items()},
        "anomaly_counts_by_action": {str(k): int(v) for k, v in counts_by_action.items()},
        "skipped_methods": {
            "IsolationForest": (
                "Skipped (cfg.USE_ISOLATION_FOREST=False). Domain rules + event calendar scoping "
                "+ robust MAD z-score/IQR already cover all anomaly classes transparently in ~2s."
            )
        },
        "assumptions": {
            k: getattr(cfg, k)
            for k in (
                "MIN_OBS_FOR_SEASONAL",
                "SEASONAL_LEVEL_WINDOW",
                "UNLISTED_STOCKOUT_DROP_RATIO",
                "UNLISTED_SEVERE_DROP_RATIO",
                "BACKORDER_CATCHUP_RATIO",
                "ROBUST_Z_THRESHOLD",
                "IQR_MULTIPLIER",
                "EARLY_BUYING_MIN_PRICE_HIKE_PCT",
                "STRUCTURAL_BREAK_RATIO",
                "CYCLE_ADI_DELTA",
                "LIFECYCLE_CONFLICT_POLICY",
                "USE_ISOLATION_FOREST",
            )
        },
    }
    log.info(
        "7/7 finished Stage 2 in %.2fs: %d register rows, +%.0f recovered units",
        time.perf_counter() - t_start,
        len(reg_df),
        total_unc - total_sold,
    )
    return df, reg_df[REGISTER_COLS], summary


# =========================================================================== orchestration
def _update_dq_report(summary: dict, path: Path = cfg.DQ_REPORT) -> None:
    if path.exists():
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            report = {}
    else:
        report = {}
    stages = list(report.get("stages_completed", ["cleaning"]))
    if "anomalies" not in stages:
        stages.append("anomalies")
    report["stages_completed"] = stages
    report["stage2_anomalies"] = summary
    path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    log.info("updated %s", path)


def run(write: bool = True) -> dict:
    for p in (cfg.TRAIN_CLEAN, cfg.STOCKOUTS_CLEAN, cfg.SKU_MASTER_CLEAN, cfg.EVENTS_CLEAN):
        if not p.exists():
            raise FileNotFoundError(f"Missing Stage 1 artefact: {p}. Run `python -m src.clean` first.")

    log.info("loading Stage 1 cleaned parquets from %s", cfg.CLEANED_DIR)
    train_c = pd.read_parquet(cfg.TRAIN_CLEAN)
    stock_c = pd.read_parquet(cfg.STOCKOUTS_CLEAN)
    master_c = pd.read_parquet(cfg.SKU_MASTER_CLEAN)
    events_c = pd.read_parquet(cfg.EVENTS_CLEAN)

    df_unc, reg_df, summary = detect_and_recover(train_c, stock_c, master_c, events_c)

    if write:
        clean.write_parquet(df_unc, cfg.TRAIN_UNCONSTRAINED)
        reg_df.to_csv(cfg.ANOMALY_REGISTER, index=False)
        log.info("wrote %s (%d rows)", cfg.ANOMALY_REGISTER, len(reg_df))
        _update_dq_report(summary, cfg.DQ_REPORT)

    return summary


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    try:
        summary = run()
    except FileNotFoundError as exc:
        log.error("%s", exc)
        return 1
    log.info(
        "DONE Stage 2: %d anomaly entries | recovered %+.0f units",
        summary["rows_anomaly_register"],
        summary["stockouts"]["recovered_uplift_units"],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())