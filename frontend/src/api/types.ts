export interface FilterState {
  family: string;
  sku: string;
  region: string;
  channel: string;
  customer: string;
  startDate: string;
  endDate: string;
}

export interface SkuMeta {
  SKU_ID: string;
  SKU_Description: string;
  Product_Family: string;
  Business_Unit: string;
  Lifecycle_Status: string;
  Powertrain_Application: string;
  regions: string[];
}

export interface CustomerLink {
  Customer_Name: string;
  Product_Family: string;
  Region: string;
  Sales_Channel: string;
}

export interface MetaFiltersResponse {
  families: string[];
  regions: string[];
  channels: string[];
  customers: string[];
  customer_links: CustomerLink[];
  skus: SkuMeta[];
  anomaly_types: string[];
  whatif_shocks: Record<string, number[]>;
  date_range: {
    history_start: string;
    history_end: string;
    forecast_start: string;
    forecast_end: string;
    min_date: string;
    max_date: string;
  };
}

export interface HealthResponse {
  status: string;
  stages_completed: string[];
  rows_monthly_timeline: number;
  rows_forecast: number;
}

export interface TimelinePoint {
  date: string;
  is_forecast: boolean;
  units_sold: number | null;
  units_unconstrained: number | null;
  revenue_unconstrained_usd: number | null;
  p10: number | null;
  p50: number | null;
  p90: number | null;
  forecast_revenue_usd: number | null;
}

export interface MixRow {
  name: string;
  hist_units: number;
  forecast_p50: number;
  forecast_revenue_usd: number;
  hist_revenue_usd: number;
  share_pct: number;
}

export interface OverviewResponse {
  kpis: {
    history_units_sold?: number;
    history_units_unconstrained?: number;
    stockout_uplift_units?: number;
    history_revenue_unconstrained_usd?: number;
    forecast_p10_units?: number;
    forecast_p50_units?: number;
    forecast_p90_units?: number;
    forecast_revenue_usd?: number;
    avg_monthly_forecast_units?: number;
    active_skus?: number;
  };
  timeline: TimelinePoint[];
  mix_by_family: MixRow[];
  mix_by_region: MixRow[];
  mix_by_channel: MixRow[];
}

export interface DataHealthIssue {
  file: string;
  issue_type: string;
  category: string;
  rows_affected: number;
  action: string;
  detail: string;
}

export interface DataHealthResponse {
  files: Record<string, { rows_before?: number; rows_after?: number; rows_quarantined?: number }>;
  before_after: {
    train?: unknown;
    "train.csv"?: {
      rows: { before: number; after: number };
      null_counts: Record<string, { before: number; after: number }>;
      distinct_values: Record<string, { before: number; after: number }>;
      revenue_mismatch_rows: { before: number; after: number };
      price_nonpositive_rows: { before: number; after: number };
      zero_unit_rows_kept: number;
    };
    "macro_indicators.csv"?: {
      null_counts: Record<string, { before: number; after: number }>;
    };
  };
  stage2_summary: Record<string, unknown>;
  issues_by_category: Array<{ category: string; rows_affected: number; issue_count: number }>;
  issues_by_file: Array<{ file: string; rows_affected: number; issue_count: number }>;
  issues: DataHealthIssue[];
}

export interface SkuSummaryRow {
  SKU_ID: string;
  SKU_Description: string;
  Product_Family: string;
  Business_Unit: string;
  Size_Class: string;
  Powertrain_Application: string;
  Lifecycle_Status: string;
  Launch_Date: string | null;
  EOL_Date: string | null;
  Replaces_SKU: string | null;
  Region: string;
  Customer_Name: string;
  Sales_Channel: string;
  Hist_Months: number;
  Zero_Months: number;
  Zero_Share: number;
  Stockout_Months: number;
  Hist_Units_Sold: number;
  Hist_Units_Unconstrained: number;
  Hist_Revenue_Unconstrained: number;
  Forecast_P10: number;
  Forecast_P50: number;
  Forecast_P90: number;
  Forecast_Revenue_USD: number;
  Uncertainty_Ratio: number;
  Model_Selected: string | null;
}

export interface ExplorerResponse {
  kpis: {
    sku_count: number;
    total_hist_units_sold: number;
    total_hist_units_unconstrained: number;
    zero_order_share_pct: number;
    stockout_events: number;
  };
  timeseries: Array<{
    date: string;
    units_sold: number;
    units_unconstrained: number;
    zero_order_rows: number;
    stockout_rows: number;
  }>;
  seasonality: Array<{
    month: number;
    month_name: string;
    avg_units_unconstrained: number;
    seasonal_index: number;
  }>;
  lifecycle_breakdown: Array<{
    Lifecycle_Status: string;
    sku_count: number;
    hist_units_unconstrained: number;
    forecast_p50: number;
  }>;
  customer_breakdown: Array<{
    Customer_Name: string;
    Sales_Channel: string;
    hist_units_unconstrained: number;
    forecast_p50: number;
    zero_share_pct: number;
  }>;
  drilldown_skus: SkuSummaryRow[];
}

export interface AnomalyRecord {
  date: string;
  SKU_ID: string;
  Region: string;
  type: string;
  reason: string;
  action: string;
  Product_Family: string;
  Customer_Name: string;
  Sales_Channel: string;
  units_before: number | null;
  units_after: number | null;
}

export interface AnomaliesResponse {
  total: number;
  counts_by_type: Array<{ type: string; action: string; count: number; net_units_delta: number }>;
  counts_by_action: Array<{ action: string; count: number }>;
  timeline: Array<{
    date: string;
    units_sold: number;
    units_unconstrained: number;
    anomaly_count: number;
    stockout_count: number;
  }>;
  markers: AnomalyRecord[];
  records: AnomalyRecord[];
}

export interface ForecastResponse {
  kpis: {
    total_p10: number;
    total_p50: number;
    total_p90: number;
    total_revenue_usd: number;
    band_width_pct: number;
    cold_start_series: number;
    eol_taper_series: number;
  };
  timeline: TimelinePoint[];
  hierarchy_reconciliation: Array<{ Date: string; P10: number; P50: number; P90: number; level: string }>;
  total: number;
  items: SkuSummaryRow[];
}

export interface BacktestRow {
  origin: string;
  segment_type: string;
  segment_value: string;
  model: string;
  wape: number;
  bias: number;
  n_rows: number;
  actual_sum: number;
  pred_sum: number;
  horizon?: number;
}

export interface AccuracyResponse {
  origins: string[];
  selected_origin: string;
  overall_winner: string | null;
  family_winners: Record<string, string>;
  overall: BacktestRow[];
  by_family: BacktestRow[];
  by_region: BacktestRow[];
  by_horizon: BacktestRow[];
}