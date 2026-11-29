# Celeris Demand Control Tower — Decision Log

## Stage 1: Data Cleaning Decisions (`src/clean.py`)

1. **Authoritative Date & Year/Month Mismatches (Business Rule 1)**
   - *Decision*: Parse ~10 date variants into `YYYY-MM-01`. Fall back to `Year` + `Month` only when parsed `Date` is unparseable or outside `[2019-01, 2026-10]` (e.g., `2062` typos). Re-derive `Year` and `Month` from `Date`.
   - *Config*: `DATE_FALLBACK_TO_YEAR_MONTH = True`.

2. **Duplicate `Record_ID` & Colliding `(Date, SKU_ID, Region)` Keys (Business Rule 2)**
   - *Decision*: Keep the row with the latest `Load_Timestamp` (tie-break on row order). Enforce one row per `(Date, SKU_ID, Region)`.

3. **Missing `Units_Sold` vs Explicit Zeros (Business Rule 3)**
   - *Decision*: `"-"` and blank strings remain `NaN` (`Units_Missing = True`), never converted to `0`. Explicit `0` means no order. Absent `(Date, SKU_ID, Region)` rows are not fabricated during cleaning.

4. **Negative & Unit-Scale Errors in `Units_Sold`**
   - *Decision*: `|negative|` values match SKU-region medians, indicating sign-entry errors rather than product returns; flipped via `abs` (`Fix_Sign = True`). Values `>= 5x` median that are divisible by `10` or `100` and land in `(0.25, 4.0)x` median are rescaled (`Fix_Scale = True`); remaining spikes are preserved and flagged `Spike_Candidate = True` for Stage 2 adjudication.

5. **Price & Revenue Reconciliation (Business Rule 4)**
   - *Decision*: Rebuild `Unit_Price_USD` from trimmed SKU-year base median × `events_calendar` monthly surcharge factor (ensuring identical price across regions per SKU-month and fixing Europe Q1 2022 EUR-as-USD ~0.89x slips, x10/x100 slips, and zeroed prices). Recompute `Revenue_USD = Units_Sold * Unit_Price_USD`.

6. **Null `Region` Imputation**
   - *Decision*: `REGION_FILL_POLICY = "unique"` fills null regions only when historical `(SKU, Customer, Channel)` -> `(SKU, Customer)` -> `(SKU)` identifies a single unoccupied region for that `(Date, SKU_ID)`.

---

## Stage 2: Anomaly Classification & Unconstrained Demand Recovery (`src/anomalies.py`)

1. **Listed Stockouts (`inventory_stockouts.csv`)**
   - *Decision*: Left-join `stockouts_clean` onto `train_clean` on `(Date, SKU_ID, Region)`. In listed stockout months, set `Units_Unconstrained = Requested_Units` (`Stockout_Listed = True`, `Imputed = False`). Verify `train_clean.Units_Sold == Shipped_Units` and record any discrepancies in `outputs/data_quality_report.json` under `stage2_anomalies.shipped_vs_train_mismatches`.
   - *Rationale*: `Requested_Units` is the direct customer order quantity before supply allocation; `Units_Sold` reflects constrained shipments.

2. **Unlisted Stockouts & Seasonal Baseline Imputation**
   - *Decision*: Construct a level-adjusted seasonal expectation (`Seasonal_Expected`) per `(SKU_ID, Region, Month)` using a centered 13-month rolling median on deseasonalised clean positive demand (excluding listed stockouts, scale fixes, spikes, lifecycle conflicts, and supply-disruption months), with `(Product_Family, Region, Month)` factor fallback. Flag `Stockout_Suspected = True` & `Imputed = True` when `Units_Sold < 0.55 * Seasonal_Expected` (on baselines `>= 5` units) AND corroborated by either:
     - an in-scope `Supply Constraint` / `Disruption` / `Logistics` event (e.g., `EV-019` semiconductor shortage, `EV-039` Red Sea disruption), OR
     - a `t+1` backorder catch-up spike (`>= 1.25 * Seasonal_Expected(t+1)`), OR
     - a severe drop (`<= 0.35 * Seasonal_Expected`) on a continuous series (`zero_frac <= 0.25`) outside holidays/customer events.
     - Impute `Units_Unconstrained = max(Units_Sold, round(Seasonal_Expected))`.
   - *Config*: `UNLISTED_STOCKOUT_DROP_RATIO = 0.55`, `UNLISTED_SEVERE_DROP_RATIO = 0.35`, `BACKORDER_CATCHUP_RATIO = 1.25`, `SEASONAL_LEVEL_WINDOW = 13`.

3. **Separating Errors (Fix) from Real Events (Model / Keep / Exclude)**
   - **Errors (`action = fixed` / `kept`)**:
     - `ERROR_negative`: Stage 1 sign flips (`Fix_Sign`).
     - `ERROR_unit_scale`: Stage 1 x10/x100 fixes (`Fix_Scale`) plus Stage 2 residual scale fixes (`>= 8x` exact x10/x100 spikes and `<= 0.12x` x0.1/x0.01 decimal slips on baselines `>= 20`).
     - `ERROR_missing_not_zero`: `Units_Missing = True` kept as `NaN` (`action = kept`), annotating `EV-033` Latin America ERP migration (`2023-03..2023-05`) where applicable.
   - **Real Events (`action = modelled`)**:
     - `REAL_early_buying`: Nov/Dec demand `>= 1.35x` seasonal baseline ahead of a January price increase `>= 3.0%` (e.g. `EV-030`/`EV-031` 9% 2023 increase).
     - `REAL_holiday`: Deviations matching in-scope `Holiday` events (Lunar New Year, Ramadan, NA July retooling, EU August shutdowns).
     - `REAL_disruption`: Drops matching in-scope `Disruption` / `Logistics` / strike `Customer Event` (COVID-19 lockdowns, `EV-038` Nexon strike, `EV-039` Red Sea).
     - `STRUCTURAL_break`: Sustained `>= 1.8x` (up or down) 6-month median step shifts plus `EV-024` (MEA entry) and `EV-052` (Helios India second line).
     - `CYCLE_change`: Shifts in 12-month ordering-cycle `ADI` (`|delta| >= 0.75`) and zero-order fraction (`|delta| >= 0.25`).
   - **Excluded / Continuity**:
     - `REAL_one_off_order` (`action = excluded`): Unexplained spikes (`Spike_Candidate` or robust MAD `|z| >= 4.5` / IQR fence) not attributable to price hikes, holidays, or capacity expansion; flagged so Stage 3 downweights/excludes them from future demand baselines.
     - `LOST_account` (`action = excluded`): Active SKUs ending history (`2026-10`) with `>= 6` consecutive zero months after `>= 6` positive months.
     - `CUSTOMER_switch` (`action = kept`): Customer transition within `(SKU_ID, Region)` preserved for SKU-Region continuity.

4. **Master Data vs Transactions (`MASTER_DATA_conflict`, Business Rule 5)**
   - *Decision*: Sales after `EOL_Date` are zeroed (`action = fixed`). Sales before `Launch_Date` use `LIFECYCLE_CONFLICT_POLICY = "smart_launch"`: isolated `<= 2`-month early pilot orders are excluded (`Units_Unconstrained = 0`, `action = excluded`), whereas `>= 3` pre-launch sales months are flagged as likely `sku_master.Launch_Date` errors (`action = kept`).

5. **Skipped Optional Method**
   - *Decision*: `IsolationForest` (`USE_ISOLATION_FOREST = False`) was skipped. Cheap deterministic rules + event calendar scoping + per-family-region robust MAD z-score (`0.6745 * (r - med) / MAD`) and Tukey IQR fences cover every domain anomaly mechanism cleanly, reproducibly, and in ~2 seconds.