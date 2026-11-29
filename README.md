# Celeris Automobili Industrial — Demand Forecasting & Planning Control Tower

End-to-end demand cleaning, anomaly/stockout recovery, leak-free 19-month probabilistic forecasting (`P10`/`P50`/`P90`), and interactive Planning Control Tower for ~600 automotive/industrial SKUs across 7 product families and 6 regions (`2019-01` -> `2028-05`).

## 1. Setup

**Prerequisites**: Python 3.11+ (3.10+ compatible) and Node.js 18+ (for Stage 6 frontend).

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Place the 7 raw CSV inputs inside `data/raw/`:
`train.csv`, `test.csv`, `macro_indicators.csv`, `sku_master.csv`, `events_calendar.csv`, `inventory_stockouts.csv`, `sample_submission.csv`.

*(Once Stage 6 `frontend/` is added)*:
```powershell
cd frontend
npm install
cd ..
```

## 2. Single-Command Execution

Run the full batch pipeline (default `--pipeline-only`):
```powershell
python run_all.py
```

Reuse existing intermediate outputs while iterating on downstream stages:
```powershell
python run_all.py --pipeline-only --skip-clean --skip-anomalies
```

Run the pipeline and launch both FastAPI (`:8000`) and Vite React Control Tower (`:5173`):
```powershell
python run_all.py --full
```

## 3. Repository & Outputs Map

```text
celeris-demand-control-tower/
├── data/raw/                     # 7 raw CSV inputs
├── docs/decision_log.md          # Modelling & cleaning rationale
├── outputs/
│   ├── data_quality_report.json  # Machine-readable Stage 1-3 quality & model metrics
│   ├── cleaned/
│   │   ├── train_clean.parquet           # 244,566 cleaned history rows
│   │   ├── train_unconstrained.parquet   # + Units_Unconstrained, Stockout/Anomaly flags
│   │   ├── macro_clean.parquet           # 113 monthly macro rows (2019-01..2028-05)
│   │   ├── test_clean.parquet            # 58,219 validated forecast keys
│   │   ├── sku_master_clean.parquet      # 601 SKUs with lifecycle & predecessor links
│   │   ├── events_clean.parquet          # 68 scoped business events
│   │   ├── stockouts_clean.parquet       # 5,830 listed stockout rows
│   │   ├── price_table.parquet           # Rebuilt SKU-Year base prices (2019-2028)
│   │   └── train_quarantine.parquet      # Unresolvable rows (0 on provided raw data)
│   ├── anomalies/
│   │   └── anomaly_register.csv          # Date, SKU_ID, Region, type, reason, action, context
│   ├── forecasts/
│   │   ├── forecast.parquet              # 58,219 rows with P10/P50/P90 + revenue + model
│   │   └── submission.csv                # Validated integer submission matching test.csv
│   └── summaries/
│       ├── backtest_metrics.parquet          # WAPE & bias by origin/family/region/horizon
│       ├── hierarchy_reconciliation.parquet  # Bottom-up SKU -> Family -> BU -> Region totals
│       ├── monthly_timeline.parquet          # Unified history + forecast cube for dashboard
│       ├── sku_summary.parquet               # Per SKU-Region lifecycle, history & forecast KPIs
│       ├── data_health_issues.parquet        # Flattened cleaning issues table
│       ├── macro_lead_lag.parquet            # Family x macro indicator lag 0..6 correlations
│       ├── whatif_grid.parquet               # Precomputed macro shock scenario grid
│       └── planner_exceptions.parquet        # Cold-start, EOL, uncertainty & lost-account alerts
├── src/
│   ├── config.py                 # Central paths, canonical labels & tunable thresholds
│   ├── clean.py                  # Stage 1 cleaning & reconciliation
│   ├── anomalies.py              # Stage 2 anomaly classification & stockout recovery
│   ├── features.py               # Stage 3 leak-free Polars multi-origin feature builder
│   ├── forecast.py               # Stage 3 StatsForecast + LightGBM + rolling backtest
│   ├── validate_submission.py    # Strict submission & hierarchy integrity gate
│   └── summaries.py              # Stage 4 dashboard summary pre-aggregations
├── tests/                        # Pytest suites (synthetic + @pytest.mark.realdata)
└── run_all.py                    # Single-command orchestrator
```

## 4. Key Assumptions (Tunable in `src/config.py`)

- **Authoritative Date & Deduplication**: `Date` overrides disagreeing `Year`/`Month`; latest `Load_Timestamp` wins on duplicate `Record_ID`.
- **Missing vs Zero (`Rule 3`)**: `"-"`/blank `Units_Sold` stays `NaN` (`Units_Missing=True`), never converted to `0`; missing calendar rows are never fabricated as zeros.
- **Price & Currency (`Rule 4`)**: Uniform USD price per `(SKU_ID, Year)` × event surcharge across all regions; Europe Q1 2022 EUR-booked-as-USD (`~0.89x`) and x10/x100 slips are rebuilt.
- **Unconstrained Recovery**: Listed stockouts use `Requested_Units`; unlisted stockouts (`Drop < 0.55x` seasonal baseline + event/catch-up/low-zero-share corroboration) are imputed with level-adjusted `Seasonal_Expected` (`Imputed=True`). `IsolationForest` is skipped (`USE_ISOLATION_FOREST=False`) in favour of transparent rules + MAD z-score/IQR.
- **Leak-Free 19-Month Forecasting**: Multi-origin direct-horizon (`horizon = 1..19`) features frozen strictly at `Date <= origin`. `REAL_one_off_order` spikes are downweighted (`0.2`) and capped (`2.0x`) in lag stats. Cold starts inherit `Replaces_SKU` scaled by `(Product_Family, Size_Class)` median ratios; `EOL_Date` enforces linear 3-month taper and hard zeros post-EOL (`Rule 5`).
- **Model Selection & Quantiles**: Rolling-origin 19-month backtest (`2023-08`, `2025-03`) compares `SeasonalNaive`, `TSB`, `LightGBM_Tweedie`, `LightGBM_P50`, and blends, picking the lowest-WAPE winner per `Product_Family` (`LightGBM_P50` overall WAPE `0.4416` vs `TSB` `0.5655` and `SeasonalNaive` `0.6204`). Monotone integer quantiles (`0 <= P10 <= P50 <= P90`) add up identically across `SKU -> Product_Family -> Business_Unit -> Region`.

## 5. Known Limitations

- **Stage 2 Row-Order Alignment**: In the current Stage 2 run (`outputs/data_quality_report.json`), `src/anomalies.py` sorted `df`/`u_raw_clean`/`u_unc` to `(SKU_ID, Region, Date)` at lines 487–492 without re-indexing `ev_flags` and `seasonal_expected`, inflating `STOCKOUT_unlisted` (`58,632` rows) and misaligning some event flags. Re-aligning those vectors in `src/anomalies.py` and re-running Stage 2 + Stage 3 will tighten `Units_Unconstrained` and backtest WAPE.
- **Precomputed What-If Grid**: `whatif_grid.parquet` estimates macro shock impacts via damped historical log-linear elasticities per `(Product_Family, Powertrain_Application)` rather than re-running full LightGBM inference per slider move.

## 6. Running Tests

Run fast synthetic unit tests (no raw data needed):
```powershell
pytest -m "not realdata" -v
```

Run full test suite including real-data checks:
```powershell
pytest -v
```