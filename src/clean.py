"""Stage 1 - data cleaning and data-quality report.

Run:  python -m src.clean

Every rule here is vectorised (no row loops; the only Python loops are over <=220 distinct labels or
the 68 calendar events). All tunable assumptions live in src/config.py. Every fix is counted in an
IssueLog that ends up in outputs/data_quality_report.json.

Principles
- Date is authoritative (Year/Month are derived from it).
- A repeated Record_ID was loaded twice: the row with the latest Load_Timestamp wins.
- Units_Sold: "-" / blank are MISSING (NaN), never zero. 0 means "no order". Absent rows are never invented.
- Prices are per SKU-year (same in all regions) x event surcharge factor; Revenue = Units x Price.
- Errors are fixed here; unusual-but-possibly-real events are only FLAGGED here (stage 2 decides).
"""
from __future__ import annotations

import difflib
import json
import logging
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src import config as cfg

log = logging.getLogger("celeris.clean")

MONTHS = {m: i + 1 for i, m in enumerate(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])}
KEY = ["Date", "SKU_ID", "Region"]


# =========================================================================== issue log
class IssueLog:
    """Collects one entry per (file, issue type) for the machine-readable data-quality report."""

    def __init__(self) -> None:
        self.items: list[dict] = []

    def add(self, file: str, issue_type: str, rows: int, action: str, detail: str = "", category: str = "error") -> None:
        rows = int(rows)
        if rows <= 0:
            return
        self.items.append(
            {"file": file, "issue_type": issue_type, "category": category, "rows_affected": rows, "action": action, "detail": detail}
        )
        log.info("  [%s] %-34s rows=%-7d %s", file, issue_type, rows, action)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.items, columns=["file", "issue_type", "category", "rows_affected", "action", "detail"])


# =========================================================================== helpers: IO
def read_raw(path: Path) -> pd.DataFrame:
    """Read a CSV as strings (nothing is silently coerced); blanks stay '' and 'NA' stays 'NA'."""
    if not path.exists():
        raise FileNotFoundError(
            f"Missing input file: {path}\nPut the 7 raw CSVs in {cfg.RAW_DIR} (train, test, macro_indicators, "
            "sku_master, events_calendar, inventory_stockouts, sample_submission)."
        )
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    try:
        df.to_parquet(path, index=False)
    except ImportError as exc:  # pragma: no cover
        raise ImportError("pyarrow is required to write parquet: pip install -r requirements.txt") from exc
    log.info("wrote %s (%d rows, %d cols)", path.relative_to(cfg.ROOT) if path.is_relative_to(cfg.ROOT) else path, len(df), df.shape[1])


def _s(series: pd.Series) -> pd.Series:
    """Stripped string series where blanks become <NA>."""
    out = series.astype("string").str.strip()
    return out.mask(out == "")


def _squash(series: pd.Series) -> pd.Series:
    return series.astype("string").str.lower().str.replace(r"[^a-z0-9]", "", regex=True).mask(lambda x: x == "")


# =========================================================================== normalisers
def normalise_category(raw: pd.Series, mapping: dict[str, str]) -> pd.Series:
    """Map messy labels (case/space/punctuation variants) to canonical ones; unknown labels -> <NA>."""
    return _squash(raw).map(mapping).astype("string")


def normalise_sku(raw: pd.Series) -> pd.Series:
    """'bss032', ' PMP_023', 'CSS-31', 'css-7' -> 'BSS-032', 'PMP-023', 'CSS-031', 'CSS-007'."""
    parts = _s(raw).str.upper().str.extract(r"^([A-Z]{3})[-_\s]?(\d+)$")
    num = parts[1].str.lstrip("0").str.zfill(3)
    out = (parts[0] + "-" + num).astype("string")
    return out.where(out.str.fullmatch(r"[A-Z]{3}-\d{3}").fillna(False))


def build_customer_map(values: pd.Series, canonical: list[str] | None = None) -> tuple[dict, list[str]]:
    """Map every distinct raw customer string to a canonical name.

    Handles case, double spaces, 'Inc.' suffix, and dropped-letter typos ('Apex Tier Oe', 'Vantaraauto')
    via difflib similarity on letters-only keys. Loops only over distinct values (~220).
    Returns (mapping, unmapped_values).
    """
    canonical = canonical or cfg.CUSTOMERS
    ckeys = {re.sub(r"[^a-z]", "", c.lower()): c for c in canonical}
    mapping: dict[str, str] = {}
    unmapped: list[str] = []
    for v in pd.unique(values.dropna()):
        k = re.sub(r"\binc\.?\s*$", "", str(v).strip().lower())
        k = re.sub(r"[^a-z]", "", k)
        if k in ckeys:
            mapping[v] = ckeys[k]
            continue
        scored = sorted(((difflib.SequenceMatcher(None, k, ck).ratio(), ck) for ck in ckeys), reverse=True)
        best, second = scored[0], scored[1]
        if best[0] >= cfg.CUSTOMER_FUZZY_CUTOFF and (best[0] - second[0]) >= cfg.CUSTOMER_AMBIGUITY_GAP:
            mapping[v] = ckeys[best[1]]
        else:
            unmapped.append(v)
    return mapping, unmapped


def normalise_customer(raw: pd.Series) -> tuple[pd.Series, list[str]]:
    mapping, unmapped = build_customer_map(_s(raw))
    return _s(raw).map(mapping).astype("string"), unmapped


def parse_month(raw: pd.Series) -> pd.DataFrame:
    """Parse ~10 date spellings to (year, month, fmt).

    Supported: 2019-01, 2019/01, 2019-01-01, 01/2019, 01-2019, Jan-2019, Jan 2019 (also full month names).
    Day-less 'MM/YYYY' is read month-first (the file never has a day component in that form).
    """
    s = _s(raw)
    a = s.str.extract(r"^(\d{4})[-/](\d{1,2})(?:-\d{1,2})?$")     # year, month
    b = s.str.extract(r"^(\d{1,2})[-/](\d{4})$")                   # month, year
    c = s.str.extract(r"^([A-Za-z]{3,9})[-\s](\d{4})$")            # monthname, year
    year = pd.to_numeric(a[0]).fillna(pd.to_numeric(b[1])).fillna(pd.to_numeric(c[1]))
    month = pd.to_numeric(a[1]).fillna(pd.to_numeric(b[0])).fillna(pd.to_numeric(c[0].str[:3].str.title().map(MONTHS)))
    month = month.where(month.between(1, 12))
    conds = [
        s.str.fullmatch(r"\d{4}-\d{2}"), s.str.fullmatch(r"\d{4}-\d{2}-\d{2}"), s.str.fullmatch(r"\d{4}/\d{1,2}"),
        s.str.fullmatch(r"\d{1,2}/\d{4}"), s.str.fullmatch(r"\d{1,2}-\d{4}"),
        s.str.fullmatch(r"[A-Za-z]{3,9}-\d{4}"), s.str.fullmatch(r"[A-Za-z]{3,9}\s\d{4}"),
    ]
    names = ["YYYY-MM", "YYYY-MM-DD", "YYYY/MM", "MM/YYYY", "MM-YYYY", "Mon-YYYY", "Mon YYYY"]
    fmt = np.select([c_.fillna(False).to_numpy(bool) for c_ in conds], names, default="unparsed")
    return pd.DataFrame({"year": year.astype("float64"), "month": month.astype("float64"), "fmt": fmt}, index=raw.index)


def month_start(year: pd.Series, month: pd.Series) -> pd.Series:
    return pd.to_datetime(pd.DataFrame({"year": year, "month": month, "day": 1}), errors="coerce")


def resolve_dates(raw_date: pd.Series, raw_year: pd.Series, raw_month: pd.Series, file: str, issues: IssueLog) -> pd.Series:
    """Date is authoritative. Fallback to Year+Month only if Date is unparseable or outside the data window
    (e.g. the '2062' year typos). Logs format variants and Year/Month mismatches."""
    p = parse_month(raw_date)
    date = month_start(p["year"], p["month"])
    lo, hi = pd.Timestamp(cfg.DATA_START + "-01"), pd.Timestamp(cfg.FORECAST_END + "-01")
    if file == "train.csv":
        hi = pd.Timestamp(cfg.DATA_END + "-01")
    out_of_window = date.isna() | (date < lo) | (date > hi)
    issues.add(file, "date_format_variants", (p["fmt"] != "YYYY-MM").sum() - (p["fmt"] == "unparsed").sum(),
               "parsed to a month start (YYYY-MM-01)", "formats: " + ", ".join(sorted(set(p["fmt"]) - {"YYYY-MM"})), "format")
    if cfg.DATE_FALLBACK_TO_YEAR_MONTH and out_of_window.any():
        fb = month_start(pd.to_numeric(raw_year, errors="coerce"), pd.to_numeric(raw_month, errors="coerce"))
        usable = out_of_window & fb.notna() & (fb >= lo) & (fb <= hi)
        issues.add(file, "date_out_of_window", out_of_window.sum(),
                   f"{int(usable.sum())} replaced by Year+Month columns (e.g. year typo 2062), rest quarantined",
                   f"valid window {lo:%Y-%m}..{hi:%Y-%m}")
        date = date.where(~usable, fb)
        date = date.where(~(out_of_window & ~usable))
    ry, rm = pd.to_numeric(raw_year, errors="coerce"), pd.to_numeric(raw_month, errors="coerce")
    mismatch = date.notna() & ((ry != date.dt.year) | (rm != date.dt.month))
    issues.add(file, "year_month_mismatch", mismatch.sum(), "Year and Month re-derived from Date (Date is authoritative)")
    return date


def parse_units(raw: pd.Series) -> tuple[pd.Series, dict[str, pd.Series]]:
    """'4,400' -> 4400 ; '-' and blank -> NaN (missing, NOT zero). Returns (float series, masks)."""
    u = raw.astype("string").str.strip()
    dash = u.eq("-").fillna(False)
    blank = (u.isna() | u.eq("")).fillna(False)
    comma = u.str.contains(",", regex=False).fillna(False)
    num = pd.to_numeric(u.str.replace(",", "", regex=False), errors="coerce").astype("float64")
    bad = num.isna() & ~dash & ~blank
    return num, {"dash": dash, "blank": blank, "comma": comma, "unparseable": bad}


# =========================================================================== events / prices
def parse_price_events(events: pd.DataFrame) -> tuple[dict[pd.Timestamp, float], dict[int, float]]:
    """From events_calendar 'Price Change' rows return (surcharge factor by month, annual list-price growth % by year).

    'Temporary 6% raw-material surcharge on all invoices' (2022-07..2022-12) -> factor 1.06 in those months.
    'Annual list-price increase of about 9.0% effective 1 January' (2023-01) -> growth[2023] = 9.0.
    """
    surcharge: dict[pd.Timestamp, float] = {}
    growth: dict[int, float] = {}
    pc = events[events["Event_Type"].str.strip().eq("Price Change")]
    for _, r in pc.iterrows():  # 11 rows
        m = re.search(r"(\d+(?:\.\d+)?)\s*%", r["Description"])
        if not m:
            continue
        pct = float(m.group(1))
        start = parse_month(pd.Series([r["Start_Date"]]))
        s_ts = month_start(start["year"], start["month"]).iloc[0]
        if "surcharge" in r["Description"].lower():
            end_raw = r["End_Date"] if str(r["End_Date"]).strip() else r["Start_Date"]
            e = parse_month(pd.Series([end_raw]))
            e_ts = month_start(e["year"], e["month"]).iloc[0]
            for ts in pd.date_range(s_ts, e_ts, freq="MS"):
                surcharge[ts] = surcharge.get(ts, 1.0) * (1 + pct / 100)
        else:
            growth[int(s_ts.year)] = pct
    return surcharge, growth


def rebuild_prices(df: pd.DataFrame, events: pd.DataFrame, price_col: str = "_price_raw") -> tuple[pd.Series, pd.DataFrame]:
    """Rebuild Unit_Price_USD for every row = SKU-year base price x month surcharge factor.

    Base price per SKU-year = median of the positive reported prices (surcharge removed) that lie within
    PRICE_TRIM_BAND of the SKU-year median (drops x10 / x100 errors). SKU-years with no usable price are
    filled from the SKU's other years using the annual growth in the events calendar.
    Returns (price per row, long price table [SKU_ID, Year, Base_Price_USD, Source]).
    """
    surcharge, growth = parse_price_events(events)
    years = list(range(pd.Timestamp(cfg.DATA_START + "-01").year, pd.Timestamp(cfg.FORECAST_END + "-01").year + 1))
    sur = df["Date"].map(surcharge).astype("float64").fillna(1.0)
    year = df["Date"].dt.year
    p = df[price_col].where(df[price_col] > 0)
    norm = p / sur
    ref = norm.groupby([df["SKU_ID"], year]).transform("median")
    lo, hi = cfg.PRICE_TRIM_BAND
    good = norm.between(ref * lo, ref * hi)
    base = norm.where(good).groupby([df["SKU_ID"], year]).median().round(2).unstack().reindex(columns=years)

    # cumulative list-price index G (G[first year]=1) used to fill gaps / extend into 2027-2028
    g_idx, level = {}, 1.0
    for y in years:
        level *= 1 + growth.get(y, 0.0) / 100 if y != years[0] else 1.0
        g_idx[y] = level
    gi = pd.Series(g_idx)
    base.index.name, base.columns.name = "SKU_ID", "Year"
    sku_level = base.div(gi, axis=1).median(axis=1)
    implied = pd.DataFrame(np.outer(sku_level.to_numpy(), gi.to_numpy()), index=base.index, columns=base.columns)
    filled = base.fillna(implied).round(2)
    table = filled.stack().rename("Base_Price_USD").reset_index()
    observed = base.notna().stack().rename("_obs").reset_index()
    table = table.merge(observed, on=["SKU_ID", "Year"], how="left")
    table["Source"] = np.where(table.pop("_obs"), "observed", "imputed_growth")
    table["Year"] = table["Year"].astype(int)

    lookup = table.set_index(["SKU_ID", "Year"])["Base_Price_USD"]
    idx = pd.MultiIndex.from_arrays([df["SKU_ID"], year])
    base_row = pd.Series(lookup.reindex(idx).to_numpy(), index=df.index)
    return (base_row * sur).round(2), table


# =========================================================================== region null fill
def fill_regions(df: pd.DataFrame, policy: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fill null Region using history, conservatively.

    For a null-region row, candidate regions are those where the same (SKU, customer, channel) [then
    (SKU, customer), then SKU] have sold, EXCLUDING regions that already have a row for that Date+SKU
    (a Date-SKU-Region key is unique). policy='unique' fills only when exactly one candidate remains.
    Needs columns: _row, Date, SKU_ID, Customer_Name, Sales_Channel, Region. Returns (df, fill_log).
    """
    policy = policy or cfg.REGION_FILL_POLICY
    out = df.copy()
    out["Region_Imputed"] = False
    null_mask = out["Region"].isna()
    empty_log = pd.DataFrame(columns=["_row", "Region", "tier", "n_candidates"])
    if not null_mask.any() or policy == "off":
        return out, empty_log

    known = out.loc[~null_mask]
    occupied = known[["Date", "SKU_ID", "Region"]].drop_duplicates().assign(_occ=1)
    remaining = out.loc[null_mask, ["_row", "Date", "SKU_ID", "Customer_Name", "Sales_Channel"]]
    tiers = [("sku+customer+channel", ["SKU_ID", "Customer_Name", "Sales_Channel"]),
             ("sku+customer", ["SKU_ID", "Customer_Name"]), ("sku", ["SKU_ID"])]
    picks = []
    for tier, keys in tiers:
        if remaining.empty:
            break
        hist = known.groupby(keys + ["Region"], dropna=False).size().rename("_n").reset_index()
        cand = remaining.merge(hist, on=keys, how="inner")
        cand = cand.merge(occupied, on=["Date", "SKU_ID", "Region"], how="left")
        cand = cand[cand["_occ"].isna()]
        if cand.empty:
            continue
        cand["n_candidates"] = cand.groupby("_row")["Region"].transform("size")
        chosen = cand[cand["n_candidates"] == 1]
        if policy == "mode":
            chosen = cand.sort_values(["_row", "_n"], ascending=[True, False]).drop_duplicates("_row")
        chosen = chosen.assign(tier=tier)[["_row", "Region", "tier", "n_candidates"]]
        picks.append(chosen)
        remaining = remaining[~remaining["_row"].isin(chosen["_row"])]
    if not picks:
        return out, empty_log
    fill = pd.concat(picks, ignore_index=True)
    rmap = fill.set_index("_row")["Region"]
    hit = null_mask & out["_row"].isin(rmap.index)
    out.loc[hit, "Region"] = out.loc[hit, "_row"].map(rmap).astype("string")
    out.loc[hit, "Region_Imputed"] = True
    return out, fill


# =========================================================================== master / macro / others
def clean_master(master: pd.DataFrame, family_bu: dict[str, str], issues: IssueLog) -> pd.DataFrame:
    m = master.copy()
    for c in m.columns:
        m[c] = _s(m[c])
    m["SKU_ID"] = normalise_sku(m["SKU_ID"])
    for c in ("Launch_Date", "EOL_Date"):
        p = parse_month(m[c])
        m[c] = month_start(p["year"], p["month"])
    want = m["Product_Family"].map(family_bu)
    conflict = want.notna() & (want != m["Business_Unit"])
    issues.add("sku_master.csv", "business_unit_contradicts_transactions", conflict.sum(),
               "Business_Unit set to the unit used by ALL transactions and test rows of that family",
               "SKUs: " + ", ".join(m.loc[conflict, "SKU_ID"].astype(str)), "master_data")
    m["Business_Unit"] = want.fillna(m["Business_Unit"])
    both = m["EOL_Date"].notna() & (m["EOL_Date"] < m["Launch_Date"])
    issues.add("sku_master.csv", "eol_before_launch", both.sum(), "flagged only", category="master_data")
    pred_missing = m["Replaces_SKU"].notna() & ~m["Replaces_SKU"].isin(m["SKU_ID"])
    issues.add("sku_master.csv", "replaces_sku_not_in_master", pred_missing.sum(), "flagged only", category="master_data")
    return m


def clean_macro(raw: pd.DataFrame, issues: IssueLog) -> pd.DataFrame:
    f = "macro_indicators.csv"
    m = raw.copy()
    m["Date"] = resolve_dates(m["Date"], m["Year"], m["Month"], f, issues)
    value_cols = [c for c in m.columns if c not in ("Date", "Year", "Month")]
    for c in value_cols:
        m[c] = pd.to_numeric(m[c].replace("", np.nan), errors="coerce")
    n0 = len(m)
    m = m.sort_values("Date", kind="stable").drop_duplicates("Date", keep="last")
    issues.add(f, "duplicate_month", n0 - len(m), "kept last row per Date")
    # decimal-place slips (e.g. PMI 4.79 for 47.9)
    for c, (lo, hi) in cfg.MACRO_BOUNDS.items():
        bad = ~m[c].between(lo, hi) & m[c].notna()
        fixable = bad & (m[c] * 10).between(lo, hi)
        m.loc[fixable, c] = m.loc[fixable, c] * 10
        m.loc[bad & ~fixable, c] = np.nan
        issues.add(f, f"implausible_value:{c}", bad.sum(), f"{int(fixable.sum())} rescaled x10, rest set missing then interpolated",
                   f"bounds {lo}..{hi}")
    full = pd.date_range(m["Date"].min(), m["Date"].max(), freq="MS")
    gap = len(full) - len(m)
    issues.add(f, "missing_month", gap, "re-indexed to a complete monthly grid and interpolated")
    m = m.set_index("Date").reindex(full).rename_axis("Date")
    for c in value_cols:
        n_null = int(m[c].isna().sum())
        m[c] = m[c].interpolate(method="linear", limit=cfg.MACRO_INTERP_LIMIT, limit_direction="both")
        issues.add(f, f"null_interpolated:{c}", n_null - int(m[c].isna().sum()), "linear interpolation in time", category="missing")
        issues.add(f, f"null_remaining:{c}", int(m[c].isna().sum()), "NOT fixable within interpolation limit", category="missing")
    m = m.reset_index()
    m["Year"], m["Month"] = m["Date"].dt.year.astype("int64"), m["Date"].dt.month.astype("int64")
    return m[["Date", "Year", "Month"] + value_cols]


def clean_events(raw: pd.DataFrame) -> pd.DataFrame:
    e = raw.copy()
    for c in e.columns:
        e[c] = _s(e[c])
    for c in ("Start_Date", "End_Date"):
        p = parse_month(e[c])
        e[c.replace("_Date", "_Month")] = month_start(p["year"], p["month"])
    return e


def clean_stockouts(raw: pd.DataFrame, issues: IssueLog) -> pd.DataFrame:
    f = "inventory_stockouts.csv"
    s = raw.copy()
    p = parse_month(s["Date"])
    s["Date"] = month_start(p["year"], p["month"])
    s["SKU_ID"] = normalise_sku(s["SKU_ID"])
    s["Region"] = normalise_category(s["Region"], cfg.REGION_MAP)
    num = ["Requested_Units", "Carried_In_Units", "Shipped_Units", "Backordered_Units", "Lost_Units", "Fill_Rate_Pct", "Stockout_Days"]
    for c in num:
        s[c] = pd.to_numeric(s[c], errors="coerce")
    n0 = len(s)
    s = s.sort_values(["Date", "SKU_ID", "Region"]).drop_duplicates(KEY, keep="last")
    issues.add(f, "duplicate_key", n0 - len(s), "kept last")
    ident = (s["Requested_Units"] + s["Carried_In_Units"] - s["Shipped_Units"] - s["Backordered_Units"] - s["Lost_Units"]).abs() > 1
    issues.add(f, "lost_units_identity_broken", ident.sum(), "flagged only", "Requested+Carried_In-Shipped-Backordered-Lost != 0")
    issues.add(f, "incomplete_by_design", 0, "", "file lists only some stockout months (see brief); stage 2 adds rule-based suspects")
    return s.reset_index(drop=True)


# =========================================================================== TRAIN
@dataclass
class TrainResult:
    df: pd.DataFrame
    quarantine: pd.DataFrame
    price_table: pd.DataFrame
    region_fill_log: pd.DataFrame
    family_bu: dict
    stats: dict = field(default_factory=dict)


def _null_counts(df: pd.DataFrame, cols: list[str], dash_as_null: tuple[str, ...] = ()) -> dict[str, int]:
    out = {}
    for c in cols:
        s = df[c].astype("string").str.strip()
        isnull = s.isna() | s.eq("")
        if c in dash_as_null:
            isnull = isnull | s.eq("-")
        out[c] = int(isnull.sum())
    return out


def clean_train(raw: pd.DataFrame, master: pd.DataFrame, events: pd.DataFrame, issues: IssueLog | None = None) -> TrainResult:
    f = "train.csv"
    issues = issues if issues is not None else IssueLog()
    stats: dict = {"rows_raw": len(raw)}
    raw_cols = list(raw.columns)
    df = raw.copy().reset_index(drop=True)
    df["_row"] = np.arange(len(df))
    df["_ts"] = pd.to_datetime(df["Load_Timestamp"], errors="coerce")
    master_m = master.copy()
    master_m["SKU_ID"] = normalise_sku(master_m["SKU_ID"])
    stats["null_counts_before"] = _null_counts(df, ["Product_Family", "SKU_Description", "Region", "Units_Sold", "Revenue_USD", "Unit_Price_USD"], ("Units_Sold",))
    stats["distinct_before"] = {c: int(df[c].nunique()) for c in ["SKU_ID", "Region", "Sales_Channel", "Customer_Name", "Date"]}

    # ---- 1. duplicates by Record_ID: latest Load_Timestamp wins -------------------------------------
    log.info("1/9 de-duplicating on Record_ID")
    rid = _s(df["Record_ID"])
    in_group = rid.notna() & rid.duplicated(keep=False)
    df = df.sort_values(["_ts", "_row"], kind="stable", na_position="first").reset_index(drop=True)
    rid = _s(df["Record_ID"])
    drop = (rid.notna() & rid.duplicated(keep="last")).to_numpy()
    exact = df.duplicated(subset=raw_cols, keep="last").to_numpy() & drop
    issues.add(f, "duplicate_record_id", drop.sum(), "kept row with latest Load_Timestamp",
               f"{int(in_group.sum())} rows were in duplicate groups; {int(exact.sum())} removed rows were exact copies, "
               f"{int((drop & ~exact).sum())} were restated loads (different Load_Timestamp / Units)", "duplicate")
    df = df.loc[~drop].reset_index(drop=True)

    # ---- 2. dates -----------------------------------------------------------------------------------
    log.info("2/9 normalising Date / SKU / Region / Channel / Customer")
    df["Date"] = resolve_dates(df["Date"], df["Year"], df["Month"], f, issues)
    bad_date = df["Date"].isna()
    q_date = df.loc[bad_date].assign(_reason="unparseable_or_out_of_window_date")
    df = df.loc[~bad_date].reset_index(drop=True)

    # ---- 3. labels ----------------------------------------------------------------------------------
    sku = normalise_sku(df["SKU_ID"])
    issues.add(f, "sku_format_variants", (sku.notna() & (sku != _s(df["SKU_ID"]))).sum(),
               "normalised to XXX-NNN", f"{df['SKU_ID'].nunique()} raw spellings -> {sku.nunique()} SKUs", "format")
    unknown = sku.isna() | ~sku.isin(master_m["SKU_ID"])
    issues.add(f, "sku_not_in_master", unknown.sum(), "quarantined (cannot be validated)", "", "master_data")
    q_sku = df.loc[unknown].assign(_reason="sku_not_in_master")
    df["SKU_ID"] = sku
    df = df.loc[~unknown].reset_index(drop=True)

    region_raw = _s(df["Region"])
    region = normalise_category(df["Region"], cfg.REGION_MAP)
    issues.add(f, "region_label_variants", (region.notna() & (region != region_raw)).sum(), "mapped to 6 canonical regions",
               f"{region_raw.nunique()} raw spellings -> {region.nunique()}", "format")
    issues.add(f, "region_unrecognised", (region.isna() & region_raw.notna()).sum(), "treated as null region", "", "format")
    df["Region"] = region

    chan_raw = _s(df["Sales_Channel"])
    chan = normalise_category(df["Sales_Channel"], cfg.CHANNEL_MAP)
    issues.add(f, "channel_label_variants", (chan.notna() & (chan != chan_raw)).sum(), "mapped to 4 canonical channels",
               f"{chan_raw.nunique()} raw spellings -> {chan.nunique()}", "format")
    issues.add(f, "channel_unrecognised", (chan.isna()).sum(), "left null", "", "format")
    df["Sales_Channel"] = chan

    cust_raw = _s(df["Customer_Name"])
    cust, unmapped = normalise_customer(df["Customer_Name"])
    issues.add(f, "customer_name_variants", (cust.notna() & (cust != cust_raw)).sum(), "mapped to 12 canonical customers (case, spaces, 'Inc.', letter typos)",
               f"{cust_raw.nunique()} raw spellings -> {cust.nunique()}", "format")
    issues.add(f, "customer_unrecognised", cust.isna().sum(), "left null", f"unmapped: {unmapped[:10]}", "format")
    df["Customer_Name"] = cust

    # ---- 4. master-data fills (family, description, business unit) -----------------------------------
    log.info("4/9 filling family / description / business unit from sku_master")
    mm = master_m.set_index("SKU_ID")
    fam_raw = _s(df["Product_Family"])
    fam_m = df["SKU_ID"].map(mm["Product_Family"]).astype("string")
    issues.add(f, "null_product_family", fam_raw.isna().sum(), "filled from sku_master", "", "missing")
    issues.add(f, "family_contradicts_master", (fam_raw.notna() & (fam_raw != fam_m)).sum(), "master value used (SKU prefix identifies family)", "", "master_data")
    df["Product_Family"] = fam_m
    desc_raw = _s(df["SKU_Description"])
    desc_m = df["SKU_ID"].map(mm["SKU_Description"]).astype("string")
    issues.add(f, "null_sku_description", desc_raw.isna().sum(), "filled from sku_master", "", "missing")
    issues.add(f, "description_contradicts_master", (desc_raw.notna() & (desc_raw != desc_m)).sum(), "master value used", "", "master_data")
    df["SKU_Description"] = desc_m
    bu_raw = _s(df["Business_Unit"])
    fam_bu = (pd.DataFrame({"f": df["Product_Family"], "b": bu_raw}).dropna().groupby("f")["b"]
              .agg(lambda s: s.value_counts().idxmax()).to_dict())
    df["Business_Unit"] = df["Product_Family"].map(fam_bu).astype("string")

    # ---- 5. null regions ----------------------------------------------------------------------------
    log.info("5/9 imputing null regions (policy=%s)", cfg.REGION_FILL_POLICY)
    n_null_region = int(df["Region"].isna().sum())
    df, fill_log = fill_regions(df)
    still = df["Region"].isna()
    issues.add(f, "null_region", n_null_region, f"{int(df['Region_Imputed'].sum())} imputed from history, {int(still.sum())} quarantined",
               f"policy={cfg.REGION_FILL_POLICY}; tiers: SKU+customer+channel -> SKU+customer -> SKU, excluding occupied Date-SKU-Region keys", "missing")
    q_region = df.loc[still].assign(_reason="region_null_unresolved")
    df = df.loc[~still].reset_index(drop=True)
    if len(fill_log):
        fill_log = fill_log.merge(df[["_row", "Record_ID", "Date", "SKU_ID"]], on="_row", how="left").drop(columns="_row")

    # ---- 6. one row per Date-SKU-Region -------------------------------------------------------------
    n0 = len(df)
    df = df.sort_values(KEY + ["_ts", "_row"], kind="stable").drop_duplicates(KEY, keep="last").reset_index(drop=True)
    issues.add(f, "duplicate_date_sku_region", n0 - len(df), "kept row with latest Load_Timestamp", "keys that still collided after Record_ID de-dup / region fill", "duplicate")

    # ---- 7. units -----------------------------------------------------------------------------------
    log.info("7/9 cleaning Units_Sold")
    u, m = parse_units(df["Units_Sold"])
    issues.add(f, "units_dash_missing", m["dash"].sum(), "kept as MISSING (NaN), not zero", "'-' in ERP extract", "missing")
    issues.add(f, "units_null_missing", m["blank"].sum(), "kept as MISSING (NaN), not zero", "", "missing")
    issues.add(f, "units_thousands_separator", m["comma"].sum(), "commas removed", "e.g. '4,400'", "format")
    issues.add(f, "units_unparseable", m["unparseable"].sum(), "set to missing", "", "format")
    non_int = u.notna() & (u % 1 != 0)
    issues.add(f, "units_non_integer", non_int.sum(), "rounded", "", "format")
    u = u.round()
    df["Units_Reported"] = u.astype("Int64")
    neg = u < 0
    if cfg.NEGATIVE_UNITS_POLICY == "abs":
        u = u.abs()
        act = "sign flipped (|negative| ~ SKU-region median, i.e. sign errors rather than returns)"
    else:
        u = u.mask(neg)
        act = "set to missing"
    issues.add(f, "units_negative", neg.sum(), act, f"policy={cfg.NEGATIVE_UNITS_POLICY}", "error")
    df["Fix_Sign"] = neg.fillna(False).to_numpy()

    upos = u.where(u > 0)
    grp = upos.groupby([df["SKU_ID"], df["Region"]])
    ref = grp.transform("median").where(grp.transform("count") >= cfg.MIN_OBS_FOR_SKU_REGION_MEDIAN,
                                        upos.groupby(df["SKU_ID"]).transform("median"))
    rel = u / ref
    cand = (u > 0) & (rel >= cfg.SCALE_ERR_MIN_REL)
    lo, hi = cfg.SCALE_PLAUSIBLE_RANGE
    best = pd.Series(np.nan, index=df.index)
    best_err = pd.Series(np.inf, index=df.index)
    for fac in cfg.SCALE_FACTORS:
        c = u / fac
        ok = cand & ((u % fac) == 0) & (c / ref).between(lo, hi)
        with np.errstate(divide="ignore", invalid="ignore"):
            err = np.abs(np.log(c / ref))
        take = ok & (err < best_err)
        best, best_err = best.where(~take, c), best_err.where(~take, err)
    fixed = best.notna()
    df["_price_raw"] = pd.to_numeric(df["Unit_Price_USD"].replace("", np.nan), errors="coerce")
    rev_rep = pd.to_numeric(df["Revenue_USD"].replace("", np.nan), errors="coerce")
    confirm = fixed & ((rev_rep - best * df["_price_raw"]).abs() <= np.maximum(0.05, cfg.PRICE_TOL * (best * df["_price_raw"]).abs()))
    issues.add(f, "units_scale_error", fixed.sum(), "divided by 10 or 100 (appended zeros)",
               f"{int(confirm.sum())} of these are confirmed by reported Revenue = corrected units x price", "error")
    u = u.where(~fixed, best)
    df["Fix_Scale"] = fixed.to_numpy()
    rel2 = u / ref
    df["Spike_Candidate"] = (rel2 >= cfg.SPIKE_FLAG_REL).fillna(False).to_numpy()
    issues.add(f, "units_spike_unresolved", df["Spike_Candidate"].sum(), "kept and FLAGGED (real one-off order vs error is decided in stage 2)",
               f">= {cfg.SPIKE_FLAG_REL}x SKU-region median", "anomaly")
    df["Units_Sold"] = u.round().astype("Int64")
    df["Units_Missing"] = df["Units_Sold"].isna().to_numpy()

    # ---- 8. prices and revenue ----------------------------------------------------------------------
    log.info("8/9 rebuilding prices and revenue")
    price, price_table = rebuild_prices(df, events)
    rp = df["_price_raw"]
    ratio = rp / price
    z_pos = (rp <= 0) | rp.isna()
    issues.add(f, "price_zero_or_negative", z_pos.sum(), "rebuilt from SKU-year price table",
               f"{int((z_pos & (df['Units_Sold'] == 0)).sum())} of them on zero-unit rows (price zeroed when no order), "
               f"{int((z_pos & (df['Units_Sold'] > 0)).sum())} on rows with units", "error")
    issues.add(f, "price_x100_error", (~z_pos & ((ratio - 100).abs() < 1)).sum(), "rebuilt (price x100 / cents-vs-dollars)", "", "error")
    issues.add(f, "price_x10_error", (~z_pos & ((ratio - 10).abs() < 0.1)).sum(), "rebuilt (price x10)", "", "error")
    lo_c, hi_c = cfg.CURRENCY_ERROR_RATIO_BAND
    eur = ~z_pos & ratio.between(lo_c, hi_c) & df["Region"].eq(cfg.CURRENCY_ERROR_REGION)
    issues.add(f, "price_currency_error_eur", eur.sum(), "rebuilt in USD (reported price = USD price x ~0.89, i.e. EUR booked as USD)",
               f"{cfg.CURRENCY_ERROR_REGION} only, months {sorted(df.loc[eur, 'Date'].dt.strftime('%Y-%m').unique())}", "error")
    other = ~z_pos & ~eur & ((ratio - 1).abs() > cfg.PRICE_TOL) & ~((ratio - 100).abs() < 1) & ~((ratio - 10).abs() < 0.1)
    issues.add(f, "price_other_mismatch", other.sum(), "rebuilt", "positive price not matching SKU-year price x surcharge", "error")
    issues.add(f, "price_unrebuildable", price.isna().sum(), "price/revenue left missing", "SKU has no positive price in any year", "missing")

    # revenue before: reported vs reported units x reported price
    exp_before = df["Units_Reported"].astype("float64") * df["_price_raw"]
    has_rev = rev_rep.notna()
    mism = has_rev & ((rev_rep - exp_before).abs() > np.maximum(0.05, cfg.PRICE_TOL * exp_before.abs()))
    r = (rev_rep / exp_before.replace(0, np.nan))
    for name, cond in [("x0.01", (r - 0.01).abs() < 0.002), ("x0.1", (r - 0.1).abs() < 0.02), ("x10", (r - 10).abs() < 1), ("x100", (r - 100).abs() < 10)]:
        issues.add(f, f"revenue_mismatch_{name}", (mism & cond).sum(), "recomputed = Units x rebuilt Price", "decimal / unit / currency slip", "error")
    issues.add(f, "revenue_mismatch_other", (mism & ~(((r - 0.01).abs() < 0.002) | ((r - 0.1).abs() < 0.02) | ((r - 10).abs() < 1) | ((r - 100).abs() < 10))).sum(),
               "recomputed", "", "error")
    issues.add(f, "null_revenue", (~has_rev).sum(), "recomputed = Units x rebuilt Price", "", "missing")
    stats["revenue_mismatch_rows_before"] = int(mism.sum())
    df["Unit_Price_USD"] = price
    df["Revenue_USD"] = (df["Units_Sold"].astype("float64") * price).round(2)
    stats["revenue_mismatch_rows_after"] = int(((df["Revenue_USD"] - df["Units_Sold"].astype("float64") * df["Unit_Price_USD"]).abs() > 0.01).sum())
    df["Fix_Price"] = (z_pos | other | eur | ((ratio - 100).abs() < 1) | ((ratio - 10).abs() < 0.1)).fillna(False).to_numpy()

    # ---- 9. lifecycle flags + finalise --------------------------------------------------------------
    log.info("9/9 lifecycle flags and final columns")
    lc = master_m.set_index("SKU_ID")
    lp, ep = parse_month(lc["Launch_Date"]), parse_month(lc["EOL_Date"])
    launch = df["SKU_ID"].map(month_start(lp["year"], lp["month"]))
    eol = df["SKU_ID"].map(month_start(ep["year"], ep["month"]))
    sold = df["Units_Sold"] > 0
    before_launch = sold & (df["Date"] < launch)
    after_eol = sold & (df["Date"] > eol)
    issues.add(f, "sales_before_launch", before_launch.sum(), "FLAGGED only (stage 2 decides: master error vs real)", "business rule 5", "master_data")
    issues.add(f, "sales_after_eol", after_eol.sum(), "FLAGGED only (stage 2 decides: master error vs real)", "business rule 5", "master_data")
    df["Lifecycle_Violation"] = (before_launch | after_eol).to_numpy()

    df["Year"] = df["Date"].dt.year.astype("int64")
    df["Month"] = df["Date"].dt.month.astype("int64")
    cols = ["Date", "Year", "Month", "SKU_ID", "Region", "Product_Family", "Business_Unit", "SKU_Description", "Customer_Name",
            "Sales_Channel", "Units_Sold", "Unit_Price_USD", "Revenue_USD", "Record_ID", "Load_Timestamp",
            "Units_Reported", "Units_Missing", "Fix_Sign", "Fix_Scale", "Fix_Price", "Spike_Candidate", "Region_Imputed", "Lifecycle_Violation"]
    out = df[cols].copy()
    out["Record_ID"] = out["Record_ID"].astype("string")
    out["Load_Timestamp"] = pd.to_datetime(out["Load_Timestamp"], errors="coerce")
    for c in ["Product_Family", "Business_Unit", "SKU_Description", "Customer_Name", "Sales_Channel", "SKU_ID", "Region"]:
        out[c] = out[c].astype("string")
    out = out.sort_values(KEY).reset_index(drop=True)

    quarantine = pd.concat([q_date, q_sku, q_region], ignore_index=True)
    quarantine = quarantine[raw_cols + ["_reason"]] if len(quarantine) else pd.DataFrame(columns=raw_cols + ["_reason"])
    stats.update(
        rows_clean=len(out), rows_quarantined=len(quarantine),
        null_counts_after={"Product_Family": int(out["Product_Family"].isna().sum()), "SKU_Description": int(out["SKU_Description"].isna().sum()),
                           "Region": int(out["Region"].isna().sum()), "Units_Sold": int(out["Units_Sold"].isna().sum()),
                           "Revenue_USD": int(out["Revenue_USD"].isna().sum()), "Unit_Price_USD": int(out["Unit_Price_USD"].isna().sum())},
        distinct_after={"SKU_ID": int(out["SKU_ID"].nunique()), "Region": int(out["Region"].nunique()),
                        "Sales_Channel": int(out["Sales_Channel"].nunique()), "Customer_Name": int(out["Customer_Name"].nunique()),
                        "Date": int(out["Date"].nunique())},
        zero_unit_rows=int((out["Units_Sold"] == 0).sum()),
        price_nonpositive_after=int((out["Unit_Price_USD"] <= 0).sum()),
    )
    return TrainResult(out, quarantine, price_table, fill_log, fam_bu, stats)


# =========================================================================== TEST
def clean_test(raw: pd.DataFrame, master_clean: pd.DataFrame, issues: IssueLog) -> pd.DataFrame:
    """test.csv is stated to be clean: apply the same normalisers and VERIFY (counts should all be 0)."""
    f = "test.csv"
    t = raw.copy()
    t["Date"] = resolve_dates(t["Date"], t["Year"], t["Month"], f, issues)
    sku = normalise_sku(t["SKU_ID"])
    issues.add(f, "sku_format_variants", (sku != _s(t["SKU_ID"])).sum(), "normalised")
    t["SKU_ID"] = sku
    t["Region"] = normalise_category(t["Region"], cfg.REGION_MAP)
    t["Sales_Channel"] = normalise_category(t["Sales_Channel"], cfg.CHANNEL_MAP)
    t["Customer_Name"], _ = normalise_customer(t["Customer_Name"])
    for c in ["Date", "SKU_ID", "Region", "Sales_Channel", "Customer_Name"]:
        issues.add(f, f"null_{c}", t[c].isna().sum(), "needs manual review")
    issues.add(f, "sku_not_in_master", (~t["SKU_ID"].isin(master_clean["SKU_ID"])).sum(), "flagged", category="master_data")
    issues.add(f, "duplicate_key", t.duplicated(KEY).sum(), "flagged")
    t["Year"], t["Month"] = t["Date"].dt.year.astype("int64"), t["Date"].dt.month.astype("int64")
    bu = master_clean.set_index("SKU_ID")["Business_Unit"]
    issues.add(f, "business_unit_contradicts_master", (t["SKU_ID"].map(bu) != t["Business_Unit"]).sum(), "flagged", category="master_data")
    return t.sort_values(KEY).reset_index(drop=True)


# =========================================================================== orchestration
def run(write: bool = True) -> dict:
    t0 = datetime.now(timezone.utc)
    log.info("reading raw files from %s", cfg.RAW_DIR)
    train, test, macro = read_raw(cfg.TRAIN_CSV), read_raw(cfg.TEST_CSV), read_raw(cfg.MACRO_CSV)
    master, events, stock = read_raw(cfg.SKU_MASTER_CSV), read_raw(cfg.EVENTS_CSV), read_raw(cfg.STOCKOUTS_CSV)
    issues = IssueLog()

    events_c = clean_events(events)
    res = clean_train(train, master, events, issues)
    master_c = clean_master(master, res.family_bu, issues)
    macro_c = clean_macro(macro, issues)
    stock_c = clean_stockouts(stock, issues)
    test_c = clean_test(test, master_c, issues)

    if write:
        write_parquet(res.df, cfg.TRAIN_CLEAN)
        write_parquet(macro_c, cfg.MACRO_CLEAN)
        write_parquet(test_c, cfg.TEST_CLEAN)
        write_parquet(master_c, cfg.SKU_MASTER_CLEAN)
        write_parquet(events_c, cfg.EVENTS_CLEAN)
        write_parquet(stock_c, cfg.STOCKOUTS_CLEAN)
        write_parquet(res.price_table, cfg.PRICE_TABLE)
        write_parquet(res.quarantine.astype("string"), cfg.QUARANTINE_TRAIN)
        res.region_fill_log.to_csv(cfg.REGION_FILL_LOG, index=False)

    idf = issues.to_frame()
    by_file = idf.groupby("file")["rows_affected"].sum().to_dict() if len(idf) else {}
    report = {
        "generated_at_utc": t0.isoformat(timespec="seconds"),
        "stage": "cleaning",
        "assumptions": {k: getattr(cfg, k) for k in (
            "NEGATIVE_UNITS_POLICY", "REGION_FILL_POLICY", "SCALE_ERR_MIN_REL", "SCALE_PLAUSIBLE_RANGE", "SCALE_FACTORS",
            "SPIKE_FLAG_REL", "PRICE_TRIM_BAND", "PRICE_TOL", "CUSTOMER_FUZZY_CUTOFF", "DATE_FALLBACK_TO_YEAR_MONTH", "MACRO_INTERP_LIMIT")},
        "files": {
            "train.csv": {"rows_before": len(train), "rows_after": len(res.df), "rows_quarantined": len(res.quarantine)},
            "test.csv": {"rows_before": len(test), "rows_after": len(test_c)},
            "macro_indicators.csv": {"rows_before": len(macro), "rows_after": len(macro_c)},
            "sku_master.csv": {"rows_before": len(master), "rows_after": len(master_c)},
            "events_calendar.csv": {"rows_before": len(events), "rows_after": len(events_c)},
            "inventory_stockouts.csv": {"rows_before": len(stock), "rows_after": len(stock_c)},
        },
        "issue_rows_by_file": {k: int(v) for k, v in by_file.items()},
        "issues": issues.items,
        "before_after": {
            "train.csv": {
                "rows": {"before": res.stats["rows_raw"], "after": res.stats["rows_clean"]},
                "null_counts": {c: {"before": res.stats["null_counts_before"][c], "after": res.stats["null_counts_after"][c]} for c in res.stats["null_counts_after"]},
                "distinct_values": {c: {"before": res.stats["distinct_before"][c], "after": res.stats["distinct_after"][c]} for c in res.stats["distinct_after"]},
                "revenue_mismatch_rows": {"before": res.stats["revenue_mismatch_rows_before"], "after": res.stats["revenue_mismatch_rows_after"]},
                "price_nonpositive_rows": {"before": int(issues.to_frame().query("issue_type == 'price_zero_or_negative'")["rows_affected"].sum()),
                                           "after": res.stats["price_nonpositive_after"]},
                "zero_unit_rows_kept": res.stats["zero_unit_rows"],
            },
            "macro_indicators.csv": {"null_counts": {c: {"before": int(macro[c].replace("", np.nan).isna().sum()), "after": int(macro_c[c].isna().sum())}
                                                      for c in macro_c.columns if c not in ("Date", "Year", "Month")}},
        },
    }
    if write:
        cfg.DQ_REPORT.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        log.info("wrote %s", cfg.DQ_REPORT)
    return report


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    try:
        report = run()
    except FileNotFoundError as exc:
        log.error("%s", exc)
        return 1
    tr = report["files"]["train.csv"]
    log.info("DONE train: %d raw -> %d clean (+%d quarantined); %d issue types logged",
             tr["rows_before"], tr["rows_after"], tr["rows_quarantined"], len(report["issues"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())