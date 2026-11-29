"""Stage 3 - leak-free multi-origin feature engineering using Polars.

Strategy for the 19-month forecast horizon (no target leakage):
  - Multi-origin direct-horizon panel (`horizon = 1..19`).
  - For any forecast origin T_origin, ALL demand-derived features (lags, rolling means/medians/stds,
    EWM, same-calendar-month averages, intermittency ADI/CV2, months since last order, and
    predecessor Replaces_SKU scaled baselines) are computed strictly from observations with Date <= T_origin.
  - Known-in-advance features at target Date (calendar seasonality, macro indicators + lags 1..6,
    scoped calendar events, lifecycle age / months-to-EOL, Powertrain x EV_Adoption_Index, and
    rebuilt Unit_Price_USD) are joined at target Date.
"""
from __future__ import annotations

import logging
import math
from datetime import date

import numpy as np
import pandas as pd
import polars as pl

from src import clean
from src import config as cfg

log = logging.getLogger("celeris.features")

MACRO_COLS = [
    "ISM_Manufacturing_PMI",
    "Auto_Production_YoY_Pct",
    "Vehicle_Inventory_Days",
    "Raw_Material_Cost_Index",
    "New_Vehicle_Orders_Index",
    "Industrial_Util_Rate_Pct",
    "Fuel_Price_Index",
    "EV_Adoption_Index",
]

CAT_FEATURES = [
    "Product_Family",
    "Business_Unit",
    "Region",
    "Sales_Channel",
    "Customer_Name",
    "Size_Class",
    "Powertrain_Application",
]

NUM_FEATURES = (
    [
        "Year",
        "Month",
        "Quarter",
        "month_sin",
        "month_cos",
        "is_jan",
        "is_dec",
        "is_q4",
        "horizon",
        "Unit_Price_USD",
        "price_yoy_pct",
        "sku_age_months",
        "months_to_eol",
        "eol_taper_factor",
        "has_predecessor",
        "in_lifecycle",
        # Origin-frozen demand features (Date <= origin)
        "origin_last",
        "origin_roll_mean_3",
        "origin_roll_mean_6",
        "origin_roll_mean_12",
        "origin_roll_median_12",
        "origin_roll_std_12",
        "origin_ewm_6",
        "origin_trend_ratio",
        "origin_obs_months",
        "origin_zero_frac",
        "adi",
        "cv2",
        "intermittency_class",
        "months_since_last_order_origin",
        "months_since_last_order_proj",
        "cycle_phase",
        "same_month_hist_mean",
        "same_month_last_obs",
        "fam_seasonal_index",
        "pred_origin_roll_mean_12_scaled",
        "pred_same_month_scaled",
        "cold_start_prior",
        # Event flags at target Date
        "ev_holiday",
        "ev_disruption",
        "ev_supply_constraint",
        "ev_customer_event",
        "ev_capacity_up",
        "ev_price_hike_pct",
        "ev_pre_hike_nov_dec",
        # Powertrain x EV adoption
        "ev_x_adoption",
        "ice_x_adoption",
        "ev_adoption_change_6m",
    ]
    + MACRO_COLS
    + [f"{c}_lag{lag}" for c in MACRO_COLS for lag in cfg.MACRO_LAGS]
)

FEATURE_COLS = CAT_FEATURES + NUM_FEATURES


def _to_date(val: str | pd.Timestamp | date) -> date:
    ts = pd.Timestamp(val)
    return date(int(ts.year), int(ts.month), 1)


def _add_months(d: date, months: int) -> date:
    total = (d.year * 12 + (d.month - 1)) + months
    y, m = divmod(total, 12)
    return date(y, m + 1, 1)


def _month_diff_expr(later: pl.Expr, earlier: pl.Expr) -> pl.Expr:
    return (later.dt.year() - earlier.dt.year()) * 12 + (later.dt.month() - earlier.dt.month())


def prepare_macro_features(macro_clean: pd.DataFrame) -> pl.DataFrame:
    """Create macro table with lags 1..6 across 2019-01..2028-05."""
    m = macro_clean.copy()
    m["Date"] = pd.to_datetime(m["Date"]).dt.date
    m = m.sort_values("Date").reset_index(drop=True)
    pl_m = pl.from_pandas(m[["Date"] + MACRO_COLS])
    exprs = [pl.col(c).cast(pl.Float64) for c in MACRO_COLS]
    for c in MACRO_COLS:
        for lag in cfg.MACRO_LAGS:
            exprs.append(pl.col(c).cast(pl.Float64).shift(lag).alias(f"{c}_lag{lag}"))
    pl_m = pl_m.with_columns(exprs)
    pl_m = pl_m.with_columns(
        (pl.col("EV_Adoption_Index") - pl.col("EV_Adoption_Index_lag6")).fill_null(0.0).alias("ev_adoption_change_6m")
    )
    # Forward/backward fill leading edge macro lags (2019-01..2019-06) so no NaN in early lags
    lag_cols = [f"{c}_lag{lag}" for c in MACRO_COLS for lag in cfg.MACRO_LAGS]
    pl_m = pl_m.with_columns([pl.col(c).backward_fill().forward_fill() for c in lag_cols])
    return pl_m


def prepare_price_features(price_table: pd.DataFrame, events_clean: pd.DataFrame) -> pl.DataFrame:
    """Build (SKU_ID, Date, Unit_Price_USD, price_yoy_pct) across 2019-01..2028-05."""
    surcharge, growth = clean.parse_price_events(events_clean)
    pt = price_table.copy()
    pt["Year"] = pt["Year"].astype("int64")
    pt["Base_Price_USD"] = pd.to_numeric(pt["Base_Price_USD"], errors="coerce")

    start_d = pd.Timestamp(cfg.DATA_START + "-01")
    end_d = pd.Timestamp(cfg.FORECAST_END + "-01")
    all_dates = pd.date_range(start_d, end_d, freq="MS")
    date_df = pd.DataFrame(
        {
            "Date": all_dates,
            "Year": all_dates.year.astype("int64"),
            "surcharge": [float(surcharge.get(ts, 1.0)) for ts in all_dates],
            "jan_hike_pct": [float(growth.get(int(ts.year), 0.0)) for ts in all_dates],
        }
    )
    merged = pt[["SKU_ID", "Year", "Base_Price_USD"]].merge(date_df, on="Year", how="inner")
    merged["Unit_Price_USD"] = (merged["Base_Price_USD"] * merged["surcharge"]).round(2)
    merged["Date"] = merged["Date"].dt.date
    pl_p = pl.from_pandas(merged[["SKU_ID", "Date", "Unit_Price_USD", "jan_hike_pct"]]).sort(["SKU_ID", "Date"])
    pl_p = pl_p.with_columns(
        (
            (pl.col("Unit_Price_USD") - pl.col("Unit_Price_USD").shift(12).over("SKU_ID"))
            / pl.col("Unit_Price_USD").shift(12).over("SKU_ID").clip(lower_bound=0.01)
        )
        .fill_null(0.0)
        .alias("price_yoy_pct")
    )
    return pl_p


def prepare_event_panel(events_clean: pd.DataFrame) -> tuple[pl.DataFrame, dict[int, float]]:
    """Expand events_calendar across full DATA_START..FORECAST_END for scope joins."""
    ev = events_clean.copy()
    for col, raw_col in (("Start_Month", "Start_Date"), ("End_Month", "End_Date")):
        if col not in ev.columns:
            p = clean.parse_month(ev[raw_col])
            ev[col] = clean.month_start(p["year"], p["month"])
    ev["Start_Month"] = pd.to_datetime(ev["Start_Month"])
    ev["End_Month"] = pd.to_datetime(ev["End_Month"]).fillna(pd.Timestamp(cfg.FORECAST_END + "-01"))

    _, annual_growth = clean.parse_price_events(events_clean)

    rows: list[dict] = []
    for _, r in ev.iterrows():
        s_ts, e_ts = r["Start_Month"], r["End_Month"]
        if pd.isna(s_ts) or pd.isna(e_ts) or e_ts < s_ts:
            continue
        stype = str(r["Scope_Type"]).strip()
        sval = str(r["Scope_Value"]).strip()
        etype = str(r["Event_Type"]).strip()
        desc = str(r["Description"]).strip()
        cust, reg = None, None
        if stype == "Customer" and "|" in sval:
            cust, reg = [x.strip() for x in sval.split("|", 1)]
        elif stype == "Customer":
            cust = sval
        is_cap = "capacity increase" in desc.lower()
        for dt in pd.date_range(s_ts, e_ts, freq="MS"):
            rows.append(
                {
                    "Date": dt.date(),
                    "Scope_Type": stype,
                    "Scope_Value": sval,
                    "Customer_Scope": cust,
                    "Region_Scope": reg,
                    "ev_holiday": int(etype == "Holiday"),
                    "ev_disruption": int(etype in ("Disruption", "Logistics") or (etype == "Customer Event" and not is_cap)),
                    "ev_supply_constraint": int(etype == "Supply Constraint"),
                    "ev_customer_event": int(etype == "Customer Event" and not is_cap),
                    "ev_capacity_up": int(is_cap),
                }
            )
    if not rows:
        return pl.DataFrame(), annual_growth
    return pl.DataFrame(rows), annual_growth


def attach_event_flags(panel: pl.DataFrame, ev_exp: pl.DataFrame, annual_growth: dict[int, float]) -> pl.DataFrame:
    """Join expanded events onto any panel by Date + Scope_Type without duplicating rows."""
    flag_cols = ["ev_holiday", "ev_disruption", "ev_supply_constraint", "ev_customer_event", "ev_capacity_up"]
    out = panel.with_columns([pl.lit(0).cast(pl.Int8).alias(c) for c in flag_cols])

    if not ev_exp.is_empty():
        scope_joins = [
            ("Global", ["Date"], {}),
            ("Region", ["Date", "Region"], {"Scope_Value": "Region"}),
            ("Product_Family", ["Date", "Product_Family"], {"Scope_Value": "Product_Family"}),
            ("Channel", ["Date", "Sales_Channel"], {"Scope_Value": "Sales_Channel"}),
        ]
        for stype, keys, rename_map in scope_joins:
            sub = ev_exp.filter(pl.col("Scope_Type") == stype)
            if sub.is_empty():
                continue
            if rename_map:
                sub = sub.rename(rename_map)
            agg = sub.group_by(keys).agg([pl.col(c).max().alias(f"_{c}") for c in flag_cols])
            out = out.join(agg, on=keys, how="left")
            out = out.with_columns(
                [pl.max_horizontal(pl.col(c), pl.col(f"_{c}").fill_null(0)).cast(pl.Int8).alias(c) for c in flag_cols]
            ).drop([f"_{c}" for c in flag_cols])

        sc = ev_exp.filter(pl.col("Scope_Type") == "Customer")
        if not sc.is_empty():
            scr = sc.filter(pl.col("Region_Scope").is_not_null()).rename(
                {"Customer_Scope": "Customer_Name", "Region_Scope": "Region"}
            )
            if not scr.is_empty():
                agg = scr.group_by(["Date", "Customer_Name", "Region"]).agg(
                    [pl.col(c).max().alias(f"_{c}") for c in flag_cols]
                )
                out = out.join(agg, on=["Date", "Customer_Name", "Region"], how="left")
                out = out.with_columns(
                    [pl.max_horizontal(pl.col(c), pl.col(f"_{c}").fill_null(0)).cast(pl.Int8).alias(c) for c in flag_cols]
                ).drop([f"_{c}" for c in flag_cols])

    # Price hike % for next Jan (early buying Nov/Dec signal)
    hike_map = {int(k): float(v) for k, v in annual_growth.items()}
    out = out.with_columns(
        pl.col("Date").dt.year().cast(pl.Int64).alias("_yr"),
        (pl.col("Date").dt.year() + 1).cast(pl.Int64).alias("_next_yr"),
        pl.col("Date").dt.month().cast(pl.Int64).alias("_mo"),
    )
    hike_df = pl.DataFrame(
        {
            "_next_yr": list(hike_map.keys()) if hike_map else [2020],
            "next_jan_hike": list(hike_map.values()) if hike_map else [0.0],
        }
    ).with_columns(pl.col("_next_yr").cast(pl.Int64))
    curr_hike_df = hike_df.rename({"_next_yr": "_yr", "next_jan_hike": "ev_price_hike_pct"})
    out = (
        out.join(curr_hike_df, on="_yr", how="left")
        .join(hike_df, on="_next_yr", how="left")
        .with_columns(
            pl.when(pl.col("_mo") == 1).then(pl.col("ev_price_hike_pct").fill_null(0.0)).otherwise(0.0).alias("ev_price_hike_pct"),
            pl.when(pl.col("_mo").is_in([11, 12]) & (pl.col("next_jan_hike").fill_null(0.0) >= cfg.EARLY_BUYING_MIN_PRICE_HIKE_PCT))
            .then(1)
            .otherwise(0)
            .cast(pl.Int8)
            .alias("ev_pre_hike_nov_dec"),
        )
        .drop(["_yr", "_next_yr", "_mo", "next_jan_hike"])
    )
    return out


def build_base_panel(
    train_unc: pd.DataFrame,
    test_clean: pd.DataFrame,
    master_clean: pd.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return (train_hist_pl, test_grid_pl) enriched with sku_master attributes."""
    tr = train_unc.copy()
    tr["Date"] = pd.to_datetime(tr["Date"]).dt.date
    if "Anomaly_Type" in tr.columns:
        tr["is_one_off"] = (tr["Anomaly_Type"].fillna("") == "REAL_one_off_order").astype("int8")
    else:
        tr["is_one_off"] = np.int8(0)
    if "Seasonal_Expected" not in tr.columns:
        tr["Seasonal_Expected"] = np.nan

    keep_tr = [
        "Date", "SKU_ID", "Region", "Product_Family", "Business_Unit",
        "Customer_Name", "Sales_Channel", "Units_Unconstrained",
        "Seasonal_Expected", "is_one_off",
    ]
    tr_pl = pl.from_pandas(tr[keep_tr]).with_columns(
        pl.col("Date").cast(pl.Date),
        pl.col("Units_Unconstrained").cast(pl.Float64),
        pl.col("Seasonal_Expected").cast(pl.Float64),
        pl.col("is_one_off").cast(pl.Int8),
    )

    te = test_clean.copy()
    te["Date"] = pd.to_datetime(te["Date"]).dt.date
    keep_te = ["Date", "SKU_ID", "Region", "Product_Family", "Business_Unit", "Customer_Name", "Sales_Channel"]
    te_pl = pl.from_pandas(te[keep_te]).with_columns(pl.col("Date").cast(pl.Date))

    m = master_clean.copy()
    m["Launch_Date"] = pd.to_datetime(m["Launch_Date"]).dt.date
    m["EOL_Date"] = pd.to_datetime(m["EOL_Date"]).dt.date
    m["Replaces_SKU"] = m["Replaces_SKU"].astype("string").replace("", pd.NA)
    m_pl = pl.from_pandas(
        m[["SKU_ID", "Size_Class", "Powertrain_Application", "Launch_Date", "EOL_Date", "Replaces_SKU", "Lifecycle_Status"]]
    ).with_columns(
        pl.col("Launch_Date").cast(pl.Date),
        pl.col("EOL_Date").cast(pl.Date),
    )

    tr_pl = tr_pl.join(m_pl, on="SKU_ID", how="left")
    te_pl = te_pl.join(m_pl, on="SKU_ID", how="left")

    # Capped target used ONLY for lag/rolling computation so one-off spikes don't inflate forecasts
    tr_pl = tr_pl.with_columns(
        pl.when((pl.col("is_one_off") == 1) & pl.col("Seasonal_Expected").is_not_null())
        .then(pl.min_horizontal(pl.col("Units_Unconstrained"), pl.col("Seasonal_Expected") * cfg.ONE_OFF_LAG_CAP_MULT))
        .otherwise(pl.col("Units_Unconstrained"))
        .alias("y_for_lag")
    )
    return tr_pl, te_pl


def compute_origin_stats(train_hist_pl: pl.DataFrame, origin_d: date) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Compute strictly leak-free demand stats using ONLY Date <= origin_d."""
    hist = train_hist_pl.filter((pl.col("Date") <= origin_d) & pl.col("y_for_lag").is_not_null())
    if hist.is_empty():
        raise ValueError(f"No valid training observations on or before origin {origin_d}")

    d3 = _add_months(origin_d, -3)
    d6 = _add_months(origin_d, -6)
    d12 = _add_months(origin_d, -12)

    hist = hist.with_columns(
        _month_diff_expr(pl.lit(origin_d).cast(pl.Date), pl.col("Date")).cast(pl.Float64).alias("_age_o"),
        pl.col("Date").dt.month().cast(pl.Int64).alias("Month"),
    ).with_columns(
        (-0.25 * pl.col("_age_o")).exp().alias("_ewm_w")
    )

    sr = hist.sort(["SKU_ID", "Region", "Date"]).group_by(["SKU_ID", "Region"]).agg(
        pl.col("y_for_lag").last().alias("origin_last"),
        pl.col("y_for_lag").filter(pl.col("Date") > d3).mean().alias("origin_roll_mean_3"),
        pl.col("y_for_lag").filter(pl.col("Date") > d6).mean().alias("origin_roll_mean_6"),
        pl.col("y_for_lag").filter(pl.col("Date") > d12).mean().alias("origin_roll_mean_12"),
        pl.col("y_for_lag").filter(pl.col("Date") > d12).median().alias("origin_roll_median_12"),
        pl.col("y_for_lag").filter(pl.col("Date") > d12).std().alias("origin_roll_std_12"),
        (
            (pl.col("y_for_lag") * pl.col("_ewm_w")).sum()
            / pl.col("_ewm_w").sum().clip(lower_bound=1e-9)
        ).alias("origin_ewm_6"),
        pl.len().cast(pl.Float64).alias("origin_obs_months"),
        (pl.col("Units_Unconstrained") > 0).sum().cast(pl.Float64).alias("_pos_cnt"),
        (pl.col("Units_Unconstrained") == 0).mean().cast(pl.Float64).alias("origin_zero_frac"),
        pl.col("y_for_lag").filter(pl.col("Units_Unconstrained") > 0).mean().alias("_pos_mean"),
        pl.col("y_for_lag").filter(pl.col("Units_Unconstrained") > 0).std().alias("_pos_std"),
        pl.col("Date").filter(pl.col("Units_Unconstrained") > 0).max().alias("_last_pos_date"),
        pl.col("y_for_lag").mean().alias("_all_mean"),
    )

    sr = sr.with_columns(
        pl.col("origin_roll_mean_12").fill_null(pl.col("_all_mean")).fill_null(0.0),
        pl.col("origin_roll_median_12").fill_null(pl.col("_all_mean")).fill_null(0.0),
        pl.col("origin_roll_std_12").fill_null(0.0),
        pl.col("origin_ewm_6").fill_null(pl.col("_all_mean")).fill_null(0.0),
    ).with_columns(
        pl.col("origin_roll_mean_3").fill_null(pl.col("origin_roll_mean_6")).fill_null(pl.col("origin_roll_mean_12")),
        pl.col("origin_roll_mean_6").fill_null(pl.col("origin_roll_mean_12")),
        (pl.col("origin_obs_months") / pl.col("_pos_cnt").clip(lower_bound=1.0)).alias("adi"),
        pl.when(pl.col("_pos_mean").fill_null(0.0) > 0)
        .then((pl.col("_pos_std").fill_null(0.0) / pl.col("_pos_mean").clip(lower_bound=1e-6)) ** 2)
        .otherwise(0.0)
        .alias("cv2"),
        pl.when(pl.col("_last_pos_date").is_not_null())
        .then(_month_diff_expr(pl.lit(origin_d).cast(pl.Date), pl.col("_last_pos_date")).cast(pl.Float64))
        .otherwise(999.0)
        .alias("months_since_last_order_origin"),
    ).with_columns(
        (pl.col("origin_roll_mean_3") / pl.col("origin_roll_mean_12").clip(lower_bound=0.1)).clip(0.2, 5.0).alias("origin_trend_ratio"),
        (
            (pl.col("adi") >= 1.32).cast(pl.Int8) * 2 + (pl.col("cv2") >= 0.49).cast(pl.Int8)
        ).cast(pl.Float64).alias("intermittency_class"),
    ).drop(["_pos_cnt", "_pos_mean", "_pos_std", "_last_pos_date", "_all_mean"])

    # Same-calendar-month stats per (SKU_ID, Region, Month)
    srm = hist.sort(["SKU_ID", "Region", "Date"]).group_by(["SKU_ID", "Region", "Month"]).agg(
        pl.col("y_for_lag").mean().alias("same_month_hist_mean"),
        pl.col("y_for_lag").last().alias("same_month_last_obs"),
    )

    # Family-Region-Month seasonal index (clean fallback)
    fr_mean = hist.group_by(["Product_Family", "Region"]).agg(pl.col("y_for_lag").mean().alias("_fr_mean"))
    frm = hist.group_by(["Product_Family", "Region", "Month"]).agg(pl.col("y_for_lag").mean().alias("_frm_mean"))
    fam_idx = (
        frm.join(fr_mean, on=["Product_Family", "Region"], how="left")
        .with_columns((pl.col("_frm_mean") / pl.col("_fr_mean").clip(lower_bound=0.1)).clip(0.3, 2.5).fill_null(1.0).alias("fam_seasonal_index"))
        .select(["Product_Family", "Region", "Month", "fam_seasonal_index"])
    )

    # Segment cold-start priors + Size_Class scaling table (strictly Date <= origin_d)
    seg_prior = (
        hist.group_by(["Product_Family", "Size_Class", "Region"])
        .agg(pl.col("y_for_lag").median().alias("seg_prior"))
    )
    fam_reg_prior = hist.group_by(["Product_Family", "Region"]).agg(pl.col("y_for_lag").median().alias("fam_reg_prior"))
    size_scale = hist.group_by(["Product_Family", "Size_Class"]).agg(pl.col("y_for_lag").median().alias("size_med"))

    # Combine segment prior & size_scale into one bundle returned as 4th df? Keep tuple clean:
    priors = seg_prior.join(fam_reg_prior, on=["Product_Family", "Region"], how="left").join(
        size_scale, on=["Product_Family", "Size_Class"], how="left"
    )
    return sr, srm, fam_idx, priors


def build_feature_matrix(
    target_rows: pl.DataFrame,
    train_hist_pl: pl.DataFrame,
    macro_pl: pl.DataFrame,
    price_pl: pl.DataFrame,
    ev_exp: pl.DataFrame,
    annual_growth: dict[int, float],
    origin_d: date,
) -> pl.DataFrame:
    """Attach strictly leak-free features for `target_rows` from forecast origin `origin_d`."""
    sr, srm, fam_idx, priors = compute_origin_stats(train_hist_pl, origin_d)
    size_tbl = priors.select(["Product_Family", "Size_Class", "size_med"]).unique()
    seg_tbl = priors.select(["Product_Family", "Size_Class", "Region", "seg_prior"]).unique()
    fr_tbl = priors.select(["Product_Family", "Region", "fam_reg_prior"]).unique()

    # Predecessor lookup table (from origin stats)
    pred_sr = sr.select(
        pl.col("SKU_ID").alias("Replaces_SKU"),
        "Region",
        pl.col("origin_roll_mean_12").alias("_pred_roll12"),
    )
    pred_srm = srm.select(
        pl.col("SKU_ID").alias("Replaces_SKU"),
        "Region",
        "Month",
        pl.col("same_month_hist_mean").alias("_pred_same_mo"),
    )
    # Predecessor Size_Class (to scale predecessor demand -> successor Size_Class)
    sku_size = train_hist_pl.select(["SKU_ID", "Product_Family", "Size_Class"]).unique()
    pred_size = sku_size.rename({"SKU_ID": "Replaces_SKU", "Size_Class": "_pred_size", "Product_Family": "_pred_fam"}).join(
        size_tbl.rename({"Product_Family": "_pred_fam", "Size_Class": "_pred_size", "size_med": "_pred_size_med"}),
        on=["_pred_fam", "_pred_size"],
        how="left",
    ).select(["Replaces_SKU", "_pred_size_med"])

    df = target_rows.with_columns(
        pl.col("Date").dt.year().cast(pl.Float64).alias("Year"),
        pl.col("Date").dt.month().cast(pl.Int64).alias("_mo_int"),
        pl.col("Date").dt.month().cast(pl.Float64).alias("Month"),
        ((pl.col("Date").dt.month() - 1) // 3 + 1).cast(pl.Float64).alias("Quarter"),
        _month_diff_expr(pl.col("Date"), pl.lit(origin_d).cast(pl.Date)).cast(pl.Float64).alias("horizon"),
    ).with_columns(
        (2.0 * math.pi * pl.col("Month") / 12.0).sin().alias("month_sin"),
        (2.0 * math.pi * pl.col("Month") / 12.0).cos().alias("month_cos"),
        (pl.col("Month") == 1).cast(pl.Float64).alias("is_jan"),
        (pl.col("Month") == 12).cast(pl.Float64).alias("is_dec"),
        pl.col("Month").is_in([10.0, 11.0, 12.0]).cast(pl.Float64).alias("is_q4"),
        pl.col("Replaces_SKU").is_not_null().cast(pl.Float64).alias("has_predecessor"),
        (
            (pl.col("Launch_Date").is_null() | (pl.col("Date") >= pl.col("Launch_Date")))
            & (pl.col("EOL_Date").is_null() | (pl.col("Date") <= pl.col("EOL_Date")))
        )
        .cast(pl.Float64)
        .alias("in_lifecycle"),
        pl.when(pl.col("Launch_Date").is_not_null())
        .then(_month_diff_expr(pl.col("Date"), pl.col("Launch_Date")).cast(pl.Float64).clip(lower_bound=-12.0))
        .otherwise(60.0)
        .alias("sku_age_months"),
        pl.when(pl.col("EOL_Date").is_not_null())
        .then(_month_diff_expr(pl.col("EOL_Date"), pl.col("Date")).cast(pl.Float64))
        .otherwise(999.0)
        .alias("months_to_eol"),
    ).with_columns(
        pl.when(pl.col("months_to_eol") < 0)
        .then(0.0)
        .when(pl.col("months_to_eol") <= cfg.EOL_TAPER_MONTHS)
        .then((pl.col("months_to_eol") + 1.0) / float(cfg.EOL_TAPER_MONTHS + 1))
        .otherwise(1.0)
        .alias("eol_taper_factor")
    )

    # Joins: origin stats, same-month stats, family seasonal, priors, predecessor, macro, price, events
    df = (
        df.join(sr, on=["SKU_ID", "Region"], how="left")
        .join(srm, left_on=["SKU_ID", "Region", "_mo_int"], right_on=["SKU_ID", "Region", "Month"], how="left")
        .join(fam_idx, left_on=["Product_Family", "Region", "_mo_int"], right_on=["Product_Family", "Region", "Month"], how="left")
        .join(seg_tbl, on=["Product_Family", "Size_Class", "Region"], how="left")
        .join(fr_tbl, on=["Product_Family", "Region"], how="left")
        .join(size_tbl, on=["Product_Family", "Size_Class"], how="left")
        .join(pred_sr, on=["Replaces_SKU", "Region"], how="left")
        .join(pred_srm, left_on=["Replaces_SKU", "Region", "_mo_int"], right_on=["Replaces_SKU", "Region", "Month"], how="left")
        .join(pred_size, on="Replaces_SKU", how="left")
        .join(macro_pl, on="Date", how="left")
        .join(price_pl.select(["SKU_ID", "Date", "Unit_Price_USD", "price_yoy_pct"]), on=["SKU_ID", "Date"], how="left")
    )

    df = attach_event_flags(df, ev_exp, annual_growth)

    # Predecessor scaling & cold-start prior fill
    df = df.with_columns(
        (pl.col("size_med") / pl.col("_pred_size_med").clip(lower_bound=1.0)).clip(0.25, 4.0).fill_null(1.0).alias("_pred_scale")
    ).with_columns(
        (pl.col("_pred_roll12") * pl.col("_pred_scale")).fill_null(0.0).alias("pred_origin_roll_mean_12_scaled"),
        (pl.col("_pred_same_mo") * pl.col("_pred_scale")).fill_null(0.0).alias("pred_same_month_scaled"),
        pl.coalesce([pl.col("seg_prior"), pl.col("fam_reg_prior"), pl.lit(10.0)]).alias("_seg_fallback"),
        pl.col("fam_seasonal_index").fill_null(1.0),
    ).with_columns(
        pl.when(pl.col("pred_origin_roll_mean_12_scaled") > 0)
        .then(pl.col("pred_origin_roll_mean_12_scaled") * pl.col("fam_seasonal_index"))
        .otherwise(pl.col("_seg_fallback") * pl.col("fam_seasonal_index"))
        .alias("cold_start_prior")
    )

    # Fill origin stats for cold-start SKUs using cold_start_prior
    df = df.with_columns(
        pl.col("origin_obs_months").fill_null(0.0),
        pl.col("origin_last").fill_null(pl.col("cold_start_prior")),
        pl.col("origin_roll_mean_3").fill_null(pl.col("cold_start_prior")),
        pl.col("origin_roll_mean_6").fill_null(pl.col("cold_start_prior")),
        pl.col("origin_roll_mean_12").fill_null(pl.col("cold_start_prior")),
        pl.col("origin_roll_median_12").fill_null(pl.col("cold_start_prior")),
        pl.col("origin_roll_std_12").fill_null(0.0),
        pl.col("origin_ewm_6").fill_null(pl.col("cold_start_prior")),
        pl.col("origin_trend_ratio").fill_null(1.0),
        pl.col("origin_zero_frac").fill_null(0.0),
        pl.col("adi").fill_null(1.0),
        pl.col("cv2").fill_null(0.1),
        pl.col("intermittency_class").fill_null(0.0),
        pl.col("months_since_last_order_origin").fill_null(1.0),
        pl.col("same_month_hist_mean").fill_null(
            pl.when(pl.col("pred_same_month_scaled") > 0)
            .then(pl.col("pred_same_month_scaled"))
            .otherwise(pl.col("cold_start_prior"))
        ),
        pl.col("same_month_last_obs").fill_null(
            pl.when(pl.col("pred_same_month_scaled") > 0)
            .then(pl.col("pred_same_month_scaled"))
            .otherwise(pl.col("cold_start_prior"))
        ),
        pl.col("Unit_Price_USD").fill_null(pl.col("Unit_Price_USD").median()).fill_null(50.0),
        pl.col("price_yoy_pct").fill_null(0.0),
    ).with_columns(
        (pl.col("months_since_last_order_origin") + pl.col("horizon")).alias("months_since_last_order_proj"),
        ((pl.col("months_since_last_order_origin") + pl.col("horizon")) / pl.col("adi").clip(lower_bound=1.0)).alias("cycle_phase"),
        ((pl.col("Powertrain_Application") == "EV").cast(pl.Float64) * pl.col("EV_Adoption_Index")).alias("ev_x_adoption"),
        ((pl.col("Powertrain_Application") == "ICE").cast(pl.Float64) * pl.col("EV_Adoption_Index")).alias("ice_x_adoption"),
    )

    drop_tmp = ["_mo_int", "_pred_roll12", "_pred_mo", "_pred_same_mo", "_pred_size_med", "_pred_scale", "_seg_fallback", "seg_prior", "fam_reg_prior", "size_med"]
    existing_drop = [c for c in drop_tmp if c in df.columns]
    if existing_drop:
        df = df.drop(existing_drop)

    for c in ["ev_holiday", "ev_disruption", "ev_supply_constraint", "ev_customer_event", "ev_capacity_up", "ev_pre_hike_nov_dec"]:
        df = df.with_columns(pl.col(c).cast(pl.Float64))
    df = df.with_columns(pl.col("ev_price_hike_pct").cast(pl.Float64))
    return df


def build_multi_origin_train(
    train_hist_pl: pl.DataFrame,
    macro_pl: pl.DataFrame,
    price_pl: pl.DataFrame,
    ev_exp: pl.DataFrame,
    annual_growth: dict[int, float],
    cutoff_d: date,
    stride_months: int = cfg.TRAIN_ORIGIN_STRIDE_MONTHS,
    horizon: int = cfg.BACKTEST_HORIZON,
) -> pl.DataFrame:
    """Build a multi-origin direct-horizon training dataset strictly <= cutoff_d."""
    min_origin = _add_months(_to_date(cfg.DATA_START + "-01"), 12)
    max_origin = _add_months(cutoff_d, -1)
    origins: list[date] = []
    cur = max_origin
    while cur >= min_origin:
        origins.append(cur)
        cur = _add_months(cur, -stride_months)
    origins.sort()

    valid_obs = train_hist_pl.filter(
        (pl.col("Date") <= cutoff_d)
        & pl.col("Units_Unconstrained").is_not_null()
        & (pl.col("Launch_Date").is_null() | (pl.col("Date") >= pl.col("Launch_Date")))
        & (pl.col("EOL_Date").is_null() | (pl.col("Date") <= pl.col("EOL_Date")))
    )

    chunks: list[pl.DataFrame] = []
    for o_d in origins:
        end_w = min(_add_months(o_d, horizon), cutoff_d)
        window = valid_obs.filter((pl.col("Date") > o_d) & (pl.col("Date") <= end_w))
        if window.is_empty():
            continue
        feat = build_feature_matrix(window, train_hist_pl, macro_pl, price_pl, ev_exp, annual_growth, o_d)
        chunks.append(feat)

    if not chunks:
        raise ValueError(f"Empty multi-origin training dataset for cutoff {cutoff_d}")
    return pl.concat(chunks, how="vertical_relaxed")