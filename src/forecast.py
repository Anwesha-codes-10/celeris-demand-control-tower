"""Stage 3 - baselines (StatsForecast), global LightGBM (Tweedie + P10/P50/P90),
rolling-origin backtesting, hierarchy reconciliation, and final submission generation.

Run:  python -m src.forecast

Produces:
  - outputs/forecasts/forecast.parquet
  - outputs/forecasts/submission.csv
  - outputs/summaries/backtest_metrics.parquet
  - outputs/summaries/hierarchy_reconciliation.parquet
and extends outputs/data_quality_report.json with stage3_forecast metrics.
"""
from __future__ import annotations

import json
import logging
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from statsforecast import StatsForecast
from statsforecast.models import SeasonalNaive, TSB

from src import config as cfg
from src import features as feat_mod

log = logging.getLogger("celeris.forecast")

KEY = ["Date", "SKU_ID", "Region"]
CAT_CATEGORIES: dict[str, list[str]] = {}


def _to_lgbm_frame(df_pl: pl.DataFrame, cat_categories: dict[str, list[str]] | None = None) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Convert Polars feature matrix to pandas DataFrame with fixed categorical dtypes."""
    cols = [c for c in feat_mod.FEATURE_COLS if c in df_pl.columns]
    pdf = df_pl.select(cols).to_pandas()
    cats = dict(cat_categories) if cat_categories is not None else {}
    for c in feat_mod.CAT_FEATURES:
        s = pdf[c].astype("string").fillna("Unknown")
        if c not in cats:
            cats[c] = sorted(s.unique().tolist())
            if "Unknown" not in cats[c]:
                cats[c].append("Unknown")
        pdf[c] = pd.Categorical(s.where(s.isin(cats[c]), "Unknown"), categories=cats[c])
    for c in feat_mod.NUM_FEATURES:
        if c in pdf.columns:
            pdf[c] = pd.to_numeric(pdf[c], errors="coerce").astype("float32")
    return pdf, cats


def run_statsforecast_baselines(
    train_hist_pl: pl.DataFrame,
    target_keys_pd: pd.DataFrame,
    origin_d: date,
    horizon: int = cfg.BACKTEST_HORIZON,
) -> pd.DataFrame:
    """Fit StatsForecast SeasonalNaive(12) & TSB per (SKU_ID, Region) strictly <= origin_d."""
    t0 = time.perf_counter()
    hist = (
        train_hist_pl.filter(pl.col("Date") <= origin_d)
        .select(["SKU_ID", "Region", "Date", "Units_Unconstrained", "Seasonal_Expected"])
        .with_columns(
            pl.coalesce([pl.col("Units_Unconstrained"), pl.col("Seasonal_Expected"), pl.lit(0.0)]).clip(lower_bound=0.0).alias("y"),
            (pl.col("SKU_ID") + "__" + pl.col("Region")).alias("unique_id"),
        )
        .to_pandas()
    )
    hist["ds"] = pd.to_datetime(hist["Date"])

    # Only forecast series that actually appear in target_keys_pd
    target_uids = set((target_keys_pd["SKU_ID"].astype(str) + "__" + target_keys_pd["Region"].astype(str)).unique())
    hist = hist[hist["unique_id"].isin(target_uids)].copy()

    # Regularise each series onto monthly grid up to origin_d (fill missing months with 0 for TSB continuity)
    if hist.empty:
        out = target_keys_pd[KEY].copy()
        out["pred_snaive"] = 0.0
        out["pred_tsb"] = 0.0
        return out

    origin_ts = pd.Timestamp(origin_d)
    min_dates = hist.groupby("unique_id")["ds"].min()
    grid_parts = []
    for uid, m_ds in min_dates.items():
        ds_rng = pd.date_range(m_ds, origin_ts, freq="MS")
        grid_parts.append(pd.DataFrame({"unique_id": uid, "ds": ds_rng}))
    grid = pd.concat(grid_parts, ignore_index=True)
    sf_df = grid.merge(hist[["unique_id", "ds", "y"]], on=["unique_id", "ds"], how="left")
    sf_df["y"] = sf_df["y"].fillna(0.0).astype("float64")

    sf = StatsForecast(
        models=[
            SeasonalNaive(season_length=12),
            TSB(alpha_d=cfg.TSB_ALPHA_D, alpha_p=cfg.TSB_ALPHA_P),
        ],
        freq="MS",
        n_jobs=1,
    )
    fc = sf.forecast(df=sf_df, h=horizon)
    if "unique_id" not in fc.columns:
        fc = fc.reset_index()
    fc["ds"] = pd.to_datetime(fc["ds"])
    split = fc["unique_id"].str.split("__", n=1, expand=True)
    fc["SKU_ID"] = split[0]
    fc["Region"] = split[1]
    fc = fc.rename(columns={"ds": "Date", "SeasonalNaive": "pred_snaive", "TSB": "pred_tsb"})

    out = target_keys_pd[KEY].copy()
    out["Date"] = pd.to_datetime(out["Date"])
    out = out.merge(fc[["Date", "SKU_ID", "Region", "pred_snaive", "pred_tsb"]], on=KEY, how="left")
    out["pred_snaive"] = out["pred_snaive"].fillna(0.0).clip(lower=0.0)
    out["pred_tsb"] = out["pred_tsb"].fillna(0.0).clip(lower=0.0)
    log.info("  StatsForecast baselines for origin %s (%d series) in %.2fs", origin_d, len(min_dates), time.perf_counter() - t0)
    return out


def compute_wape_bias(df: pd.DataFrame, y_col: str, pred_col: str) -> tuple[float, float]:
    actual_sum = float(df[y_col].sum())
    if actual_sum <= 0:
        return 0.0, 0.0
    wape = float(np.abs(df[y_col] - df[pred_col]).sum() / actual_sum)
    bias = float((df[pred_col] - df[y_col]).sum() / actual_sum)
    return wape, bias


def evaluate_models_table(eval_df: pd.DataFrame, origin_label: str, model_cols: dict[str, str]) -> pd.DataFrame:
    """Compute WAPE & Bias overall, by Product_Family, Region, and horizon."""
    rows: list[dict] = []
    segs = [
        ("overall", None),
        ("Product_Family", "Product_Family"),
        ("Region", "Region"),
        ("horizon", "horizon"),
    ]
    for seg_type, col in segs:
        if col is None:
            groups = [("ALL", eval_df)]
        else:
            groups = list(eval_df.groupby(col, sort=True))
        for seg_val, g in groups:
            actual_sum = float(g["y_true"].sum())
            for m_name, p_col in model_cols.items():
                wape, bias = compute_wape_bias(g, "y_true", p_col)
                rows.append(
                    {
                        "origin": origin_label,
                        "segment_type": seg_type,
                        "segment_value": str(seg_val),
                        "model": m_name,
                        "wape": round(wape, 6),
                        "bias": round(bias, 6),
                        "n_rows": int(len(g)),
                        "actual_sum": round(actual_sum, 2),
                        "pred_sum": round(float(g[p_col].sum()), 2),
                    }
                )
    return pd.DataFrame(rows)


def _train_lgbm_model(X: pd.DataFrame, y: np.ndarray, weights: np.ndarray, objective: str, **extra) -> lgb.LGBMRegressor:
    params = dict(cfg.LGBM_PARAMS)
    params["objective"] = objective
    params.update(extra)
    model = lgb.LGBMRegressor(**params)
    model.fit(X, y, sample_weight=weights)
    return model


def _apply_lifecycle_and_cold_start(
    pred: np.ndarray,
    feat_pdf: pd.DataFrame,
    is_cold_start: np.ndarray | None = None,
) -> np.ndarray:
    """Enforce Business Rule 5 hard zeros outside [Launch_Date, EOL_Date] and EOL taper."""
    out = np.clip(pred.astype("float64"), 0.0, None)
    if is_cold_start is not None and is_cold_start.any():
        prior = feat_pdf["cold_start_prior"].to_numpy(dtype="float64")
        same_mo = feat_pdf["same_month_hist_mean"].to_numpy(dtype="float64")
        cold_blend = 0.5 * out + 0.5 * np.where(same_mo > 0, same_mo, prior)
        out = np.where(is_cold_start, cold_blend, out)
    taper = feat_pdf["eol_taper_factor"].to_numpy(dtype="float64")
    in_lc = feat_pdf["in_lifecycle"].to_numpy(dtype="float64")
    out = out * taper * in_lc
    return np.clip(out, 0.0, None)


def enforce_monotone_quantiles(p10: np.ndarray, p50: np.ndarray, p90: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Clamp >= 0, sort row-wise so P10 <= P50 <= P90, and return rounded integer arrays."""
    stacked = np.vstack([np.clip(p10, 0.0, None), np.clip(p50, 0.0, None), np.clip(p90, 0.0, None)]).T
    stacked = np.sort(stacked, axis=1)
    q10 = np.rint(stacked[:, 0]).astype("int64")
    q50 = np.rint(stacked[:, 1]).astype("int64")
    q90 = np.rint(stacked[:, 2]).astype("int64")
    # Re-ensure monotonicity after integer rounding
    q50 = np.maximum(q50, q10)
    q90 = np.maximum(q90, q50)
    return q10, q50, q90


def check_hierarchy_consistency(forecast_df: pd.DataFrame) -> pd.DataFrame:
    """Compute bottom-up totals across SKU -> Product_Family -> Business_Unit -> Region."""
    by_sku = forecast_df.groupby("Date", as_index=False)[["P10", "P50", "P90"]].sum().assign(level="SKU_Region")
    by_fam = (
        forecast_df.groupby(["Date", "Product_Family"], as_index=False)[["P10", "P50", "P90"]]
        .sum()
        .groupby("Date", as_index=False)[["P10", "P50", "P90"]]
        .sum()
        .assign(level="Product_Family")
    )
    by_bu = (
        forecast_df.groupby(["Date", "Business_Unit"], as_index=False)[["P10", "P50", "P90"]]
        .sum()
        .groupby("Date", as_index=False)[["P10", "P50", "P90"]]
        .sum()
        .assign(level="Business_Unit")
    )
    by_reg = (
        forecast_df.groupby(["Date", "Region"], as_index=False)[["P10", "P50", "P90"]]
        .sum()
        .groupby("Date", as_index=False)[["P10", "P50", "P90"]]
        .sum()
        .assign(level="Region")
    )
    rec = pd.concat([by_sku, by_fam, by_bu, by_reg], ignore_index=True)
    # Verify exact integer bottom-up coherence per Date
    piv = rec.pivot(index="Date", columns="level", values="P50")
    max_diff = float((piv.max(axis=1) - piv.min(axis=1)).max())
    if max_diff > 0:
        raise AssertionError(f"Bottom-up hierarchy reconciliation mismatch: max diff = {max_diff}")
    return rec


def run_forecast_pipeline(write: bool = True) -> dict:
    t_total = time.perf_counter()
    for p in (cfg.TRAIN_UNCONSTRAINED, cfg.TEST_CLEAN, cfg.MACRO_CLEAN, cfg.SKU_MASTER_CLEAN, cfg.EVENTS_CLEAN, cfg.PRICE_TABLE):
        if not p.exists():
            raise FileNotFoundError(f"Missing required input artefact: {p}. Run Stage 1 and Stage 2 first.")

    log.info("1/6 loading Stage 1 & Stage 2 artefacts")
    train_unc = pd.read_parquet(cfg.TRAIN_UNCONSTRAINED)
    test_clean = pd.read_parquet(cfg.TEST_CLEAN)
    macro_clean = pd.read_parquet(cfg.MACRO_CLEAN)
    master_clean = pd.read_parquet(cfg.SKU_MASTER_CLEAN)
    events_clean = pd.read_parquet(cfg.EVENTS_CLEAN)
    price_table = pd.read_parquet(cfg.PRICE_TABLE)

    train_hist_pl, test_grid_pl = feat_mod.build_base_panel(train_unc, test_clean, master_clean)
    macro_pl = feat_mod.prepare_macro_features(macro_clean)
    price_pl = feat_mod.prepare_price_features(price_table, events_clean)
    ev_exp, annual_growth = feat_mod.prepare_event_panel(events_clean)

    # ------------------------------------------------------------------ 2. Rolling-origin backtest
    log.info("2/6 running rolling-origin backtest on %s (h=%d)", cfg.BACKTEST_ORIGINS, cfg.BACKTEST_HORIZON)
    backtest_tables: list[pd.DataFrame] = []
    eval_frames: list[pd.DataFrame] = []

    for origin_str in cfg.BACKTEST_ORIGINS:
        t_fold = time.perf_counter()
        origin_d = feat_mod._to_date(origin_str + "-01")
        end_d = feat_mod._add_months(origin_d, cfg.BACKTEST_HORIZON)

        train_fold_pl = feat_mod.build_multi_origin_train(
            train_hist_pl, macro_pl, price_pl, ev_exp, annual_growth, cutoff_d=origin_d
        )
        X_tr, cat_map = _to_lgbm_frame(train_fold_pl)
        y_tr = train_fold_pl["Units_Unconstrained"].to_numpy().astype("float64")
        w_tr = np.where(train_fold_pl["is_one_off"].to_numpy() == 1, cfg.ONE_OFF_SAMPLE_WEIGHT, 1.0)

        m_tw = _train_lgbm_model(X_tr, y_tr, w_tr, "tweedie", tweedie_variance_power=cfg.LGBM_TWEEDIE_POWER)
        m_q50 = _train_lgbm_model(X_tr, y_tr, w_tr, "quantile", alpha=0.50)

        eval_pl = train_hist_pl.filter(
            (pl.col("Date") > origin_d)
            & (pl.col("Date") <= end_d)
            & pl.col("Units_Unconstrained").is_not_null()
        )
        eval_feat_pl = feat_mod.build_feature_matrix(eval_pl, train_hist_pl, macro_pl, price_pl, ev_exp, annual_growth, origin_d)
        X_ev, _ = _to_lgbm_frame(eval_feat_pl, cat_map)
        cold_ev = eval_feat_pl["origin_obs_months"].to_numpy() < cfg.COLD_START_MIN_OBS

        eval_pdf = eval_feat_pl.select(
            ["Date", "SKU_ID", "Region", "Product_Family", "horizon", "Units_Unconstrained", "eol_taper_factor", "in_lifecycle", "cold_start_prior", "same_month_hist_mean"]
        ).to_pandas()
        eval_pdf["Date"] = pd.to_datetime(eval_pdf["Date"])
        eval_pdf = eval_pdf.rename(columns={"Units_Unconstrained": "y_true"})

        base_fc = run_statsforecast_baselines(train_hist_pl, eval_pdf, origin_d, cfg.BACKTEST_HORIZON)
        eval_pdf["pred_snaive"] = _apply_lifecycle_and_cold_start(base_fc["pred_snaive"].to_numpy(), eval_pdf, cold_ev)
        eval_pdf["pred_tsb"] = _apply_lifecycle_and_cold_start(base_fc["pred_tsb"].to_numpy(), eval_pdf, cold_ev)
        eval_pdf["pred_lgbm_tweedie"] = _apply_lifecycle_and_cold_start(m_tw.predict(X_ev), eval_pdf, cold_ev)
        eval_pdf["pred_lgbm_p50"] = _apply_lifecycle_and_cold_start(m_q50.predict(X_ev), eval_pdf, cold_ev)
        eval_pdf["pred_blend_tw_snaive"] = cfg.LGBM_BLEND_WEIGHT * eval_pdf["pred_lgbm_tweedie"] + (1.0 - cfg.LGBM_BLEND_WEIGHT) * eval_pdf["pred_snaive"]
        eval_pdf["pred_blend_tw_tsb"] = cfg.LGBM_BLEND_WEIGHT * eval_pdf["pred_lgbm_tweedie"] + (1.0 - cfg.LGBM_BLEND_WEIGHT) * eval_pdf["pred_tsb"]
        eval_pdf["origin"] = origin_str

        model_cols = {
            "SeasonalNaive": "pred_snaive",
            "TSB": "pred_tsb",
            "LightGBM_Tweedie": "pred_lgbm_tweedie",
            "LightGBM_P50": "pred_lgbm_p50",
            "Blend_LGBM_SeasonalNaive": "pred_blend_tw_snaive",
            "Blend_LGBM_TSB": "pred_blend_tw_tsb",
        }
        fold_metrics = evaluate_models_table(eval_pdf, origin_str, model_cols)
        backtest_tables.append(fold_metrics)
        eval_frames.append(eval_pdf)

        ov = fold_metrics[fold_metrics["segment_type"] == "overall"].set_index("model")["wape"].to_dict()
        log.info("  Fold %s finished in %.2fs | overall WAPE: %s", origin_str, time.perf_counter() - t_fold, {k: round(v, 4) for k, v in ov.items()})

    bt_df = pd.concat(backtest_tables, ignore_index=True)
    all_eval = pd.concat(eval_frames, ignore_index=True)

    # ------------------------------------------------------------------ 3. Honest segment model selection
    # Aggregate WAPE across all backtest folds per Product_Family
    model_cols = {
        "SeasonalNaive": "pred_snaive",
        "TSB": "pred_tsb",
        "LightGBM_Tweedie": "pred_lgbm_tweedie",
        "LightGBM_P50": "pred_lgbm_p50",
        "Blend_LGBM_SeasonalNaive": "pred_blend_tw_snaive",
        "Blend_LGBM_TSB": "pred_blend_tw_tsb",
    }
    agg_overall = evaluate_models_table(all_eval, "ALL_FOLDS", model_cols)
    bt_all = pd.concat([bt_df, agg_overall], ignore_index=True)

    fam_scores = agg_overall[agg_overall["segment_type"] == "Product_Family"]
    family_winner: dict[str, str] = {}
    for fam, g in fam_scores.groupby("segment_value"):
        best_row = g.sort_values("wape").iloc[0]
        family_winner[str(fam)] = str(best_row["model"])
    overall_winner = str(agg_overall[agg_overall["segment_type"] == "overall"].sort_values("wape").iloc[0]["model"])
    log.info("3/6 Backtest overall winner=%s | per-family winners=%s", overall_winner, family_winner)

    # ------------------------------------------------------------------ 4. Full-history final models (<= 2026-10)
    log.info("4/6 fitting final models on full history <= %s", cfg.DATA_END)
    t0 = time.perf_counter()
    final_origin = feat_mod._to_date(cfg.DATA_END + "-01")
    full_train_pl = feat_mod.build_multi_origin_train(
        train_hist_pl, macro_pl, price_pl, ev_exp, annual_growth, cutoff_d=final_origin
    )
    X_full, final_cats = _to_lgbm_frame(full_train_pl)
    y_full = full_train_pl["Units_Unconstrained"].to_numpy().astype("float64")
    w_full = np.where(full_train_pl["is_one_off"].to_numpy() == 1, cfg.ONE_OFF_SAMPLE_WEIGHT, 1.0)

    m_final_tw = _train_lgbm_model(X_full, y_full, w_full, "tweedie", tweedie_variance_power=cfg.LGBM_TWEEDIE_POWER)
    m_final_q10 = _train_lgbm_model(X_full, y_full, w_full, "quantile", alpha=0.10)
    m_final_q50 = _train_lgbm_model(X_full, y_full, w_full, "quantile", alpha=0.50)
    m_final_q90 = _train_lgbm_model(X_full, y_full, w_full, "quantile", alpha=0.90)
    log.info("  Final 4 LightGBM models trained on %d rows in %.2fs", len(X_full), time.perf_counter() - t0)

    # ------------------------------------------------------------------ 5. Forecast 2026-11..2028-05
    log.info("5/6 generating 19-month forecast for %d test rows", len(test_clean))
    test_feat_pl = feat_mod.build_feature_matrix(
        test_grid_pl, train_hist_pl, macro_pl, price_pl, ev_exp, annual_growth, final_origin
    )
    X_test, _ = _to_lgbm_frame(test_feat_pl, final_cats)
    cold_test = test_feat_pl["origin_obs_months"].to_numpy() < cfg.COLD_START_MIN_OBS

    fc_pdf = test_feat_pl.select(
        [
            "Date", "SKU_ID", "Region", "Product_Family", "Business_Unit",
            "Customer_Name", "Sales_Channel", "Unit_Price_USD",
            "eol_taper_factor", "in_lifecycle", "cold_start_prior", "same_month_hist_mean",
        ]
    ).to_pandas()
    fc_pdf["Date"] = pd.to_datetime(fc_pdf["Date"])

    base_test = run_statsforecast_baselines(train_hist_pl, fc_pdf, final_origin, cfg.BACKTEST_HORIZON)
    p_snaive = _apply_lifecycle_and_cold_start(base_test["pred_snaive"].to_numpy(), fc_pdf, cold_test)
    p_tsb = _apply_lifecycle_and_cold_start(base_test["pred_tsb"].to_numpy(), fc_pdf, cold_test)
    p_tw = _apply_lifecycle_and_cold_start(m_final_tw.predict(X_test), fc_pdf, cold_test)
    p_q10 = _apply_lifecycle_and_cold_start(m_final_q10.predict(X_test), fc_pdf, cold_test)
    p_q50 = _apply_lifecycle_and_cold_start(m_final_q50.predict(X_test), fc_pdf, cold_test)
    p_q90 = _apply_lifecycle_and_cold_start(m_final_q90.predict(X_test), fc_pdf, cold_test)

    cand_map = {
        "SeasonalNaive": p_snaive,
        "TSB": p_tsb,
        "LightGBM_Tweedie": p_tw,
        "LightGBM_P50": p_q50,
        "Blend_LGBM_SeasonalNaive": cfg.LGBM_BLEND_WEIGHT * p_tw + (1.0 - cfg.LGBM_BLEND_WEIGHT) * p_snaive,
        "Blend_LGBM_TSB": cfg.LGBM_BLEND_WEIGHT * p_tw + (1.0 - cfg.LGBM_BLEND_WEIGHT) * p_tsb,
    }

    # Select winning model per Product_Family; preserve quantile spread around selected P50
    selected_model = fc_pdf["Product_Family"].map(family_winner).fillna(overall_winner).to_numpy()
    chosen_p50 = np.zeros(len(fc_pdf), dtype="float64")
    for m_name, arr in cand_map.items():
        mask = selected_model == m_name
        chosen_p50 = np.where(mask, arr, chosen_p50)

    # Anchor quantile bands symmetrically/proportionally around chosen_p50 while keeping raw uncertainty width
    lo_spread = np.maximum(p_q50 - p_q10, 0.0)
    hi_spread = np.maximum(p_q90 - p_q50, 0.0)
    adj_p10 = np.where(fc_pdf["in_lifecycle"].to_numpy() > 0, np.maximum(chosen_p50 - lo_spread, 0.0), 0.0)
    adj_p90 = np.where(fc_pdf["in_lifecycle"].to_numpy() > 0, chosen_p50 + hi_spread, 0.0)
    adj_p50 = np.where(fc_pdf["in_lifecycle"].to_numpy() > 0, chosen_p50, 0.0)

    q10_i, q50_i, q90_i = enforce_monotone_quantiles(adj_p10, adj_p50, adj_p90)

    forecast_out = pd.DataFrame(
        {
            "Date": fc_pdf["Date"],
            "SKU_ID": fc_pdf["SKU_ID"].astype("string"),
            "Region": fc_pdf["Region"].astype("string"),
            "P10": q10_i,
            "P50": q50_i,
            "P90": q90_i,
            "Product_Family": fc_pdf["Product_Family"].astype("string"),
            "Business_Unit": fc_pdf["Business_Unit"].astype("string"),
            "Customer_Name": fc_pdf["Customer_Name"].astype("string"),
            "Sales_Channel": fc_pdf["Sales_Channel"].astype("string"),
            "Unit_Price_USD": fc_pdf["Unit_Price_USD"].astype("float64"),
            "Revenue_Forecast_USD": (q50_i * fc_pdf["Unit_Price_USD"].to_numpy()).round(2),
            "Model_Selected": pd.Series(selected_model, dtype="string"),
        }
    ).sort_values(KEY, kind="stable").reset_index(drop=True)

    rec_df = check_hierarchy_consistency(forecast_out)

    # Align submission.csv order to test.csv (YYYY-MM Date string)
    sub_df = forecast_out[["Date", "SKU_ID", "Region", "P50"]].copy()
    sub_df["Date"] = sub_df["Date"].dt.strftime("%Y-%m")
    sub_df = sub_df.rename(columns={"P50": "Units_Sold_Forecast"})
    sub_df["Units_Sold_Forecast"] = sub_df["Units_Sold_Forecast"].astype("int64")

    # ------------------------------------------------------------------ 6. Write outputs
    log.info("6/6 writing forecast outputs (total time %.2fs)", time.perf_counter() - t_total)
    if write:
        forecast_out.to_parquet(cfg.FORECAST_PARQUET, index=False)
        log.info("wrote %s (%d rows, %d cols)", cfg.FORECAST_PARQUET, len(forecast_out), forecast_out.shape[1])
        sub_df.to_csv(cfg.SUBMISSION_CSV, index=False)
        log.info("wrote %s (%d rows)", cfg.SUBMISSION_CSV, len(sub_df))
        bt_all.to_parquet(cfg.BACKTEST_METRICS, index=False)
        log.info("wrote %s (%d rows)", cfg.BACKTEST_METRICS, len(bt_all))
        rec_df.to_parquet(cfg.HIERARCHY_RECONCILIATION, index=False)
        log.info("wrote %s (%d rows)", cfg.HIERARCHY_RECONCILIATION, len(rec_df))

    ov_all = agg_overall[agg_overall["segment_type"] == "overall"].set_index("model")[["wape", "bias"]].to_dict("index")
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "runtime_seconds": round(time.perf_counter() - t_total, 2),
        "strategy": "multi_origin_direct_horizon_1_to_19_leak_free",
        "backtest_origins": cfg.BACKTEST_ORIGINS,
        "overall_backtest_metrics": {k: {m: round(float(v), 4) for m, v in d.items()} for k, d in ov_all.items()},
        "overall_winner": overall_winner,
        "family_winners": family_winner,
        "forecast_rows": int(len(forecast_out)),
        "total_forecast_p10": int(forecast_out["P10"].sum()),
        "total_forecast_p50": int(forecast_out["P50"].sum()),
        "total_forecast_p90": int(forecast_out["P90"].sum()),
        "total_forecast_revenue_usd": round(float(forecast_out["Revenue_Forecast_USD"].sum()), 2),
        "cold_start_rows": int(cold_test.sum()),
        "zero_lifecycle_rows": int((fc_pdf["in_lifecycle"] == 0).sum()),
    }
    if write:
        _update_dq_report(summary, cfg.DQ_REPORT)
    return summary


def _update_dq_report(summary: dict, path: Path = cfg.DQ_REPORT) -> None:
    report = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    stages = list(report.get("stages_completed", ["cleaning", "anomalies"]))
    if "forecast" not in stages:
        stages.append("forecast")
    report["stages_completed"] = stages
    report["stage3_forecast"] = summary
    path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    log.info("updated %s", path)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    try:
        summary = run_forecast_pipeline(write=True)
    except FileNotFoundError as exc:
        log.error("%s", exc)
        return 1
    log.info(
        "DONE Stage 3: %d rows | P10=%d P50=%d P90=%d | overall winner=%s",
        summary["forecast_rows"],
        summary["total_forecast_p10"],
        summary["total_forecast_p50"],
        summary["total_forecast_p90"],
        summary["overall_winner"],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())