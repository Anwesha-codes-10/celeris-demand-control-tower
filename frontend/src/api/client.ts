import type {
  AccuracyResponse,
  AnomaliesResponse,
  DataHealthResponse,
  ExplorerResponse,
  FilterState,
  ForecastResponse,
  HealthResponse,
  MetaFiltersResponse,
  OverviewResponse,
} from "./types";

const BASE_URL = import.meta.env.VITE_API_BASE || "/api";

export function buildFilterParams(
  filters: FilterState,
  extra?: Record<string, string | number | undefined>
): URLSearchParams {
  const params = new URLSearchParams();
  if (filters.family) params.set("family", filters.family);
  if (filters.sku) params.set("sku", filters.sku);
  if (filters.region) params.set("region", filters.region);
  if (filters.channel) params.set("channel", filters.channel);
  if (filters.customer) params.set("customer", filters.customer);
  if (filters.startDate) params.set("start_date", filters.startDate);
  if (filters.endDate) params.set("end_date", filters.endDate);
  if (extra) {
    for (const [k, v] of Object.entries(extra)) {
      if (v !== undefined && v !== "") params.set(k, String(v));
    }
  }
  return params;
}

async function getJson<T>(path: string, params?: URLSearchParams): Promise<T> {
  const qs = params && params.toString() ? `?${params.toString()}` : "";
  const res = await fetch(`${BASE_URL}${path}${qs}`);
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`API ${path} (${res.status}): ${text || res.statusText}`);
  }
  return (await res.json()) as T;
}

export const api = {
  health: () => getJson<HealthResponse>("/health"),
  metaFilters: () => getJson<MetaFiltersResponse>("/meta/filters"),
  overview: (f: FilterState) => getJson<OverviewResponse>("/overview", buildFilterParams(f)),
  dataHealth: (file?: string, category?: string) => {
    const p = new URLSearchParams();
    if (file) p.set("file", file);
    if (category) p.set("category", category);
    return getJson<DataHealthResponse>("/data-health", p);
  },
  explorer: (f: FilterState, limit = 200) =>
    getJson<ExplorerResponse>("/explorer", buildFilterParams(f, { limit })),
  anomalies: (
    f: FilterState,
    opts?: { anomalyType?: string; action?: string; limit?: number; offset?: number }
  ) =>
    getJson<AnomaliesResponse>(
      "/anomalies",
      buildFilterParams(f, {
        anomaly_type: opts?.anomalyType,
        action: opts?.action,
        limit: opts?.limit ?? 250,
        offset: opts?.offset ?? 0,
      })
    ),
  forecast: (f: FilterState, limit = 250, offset = 0) =>
    getJson<ForecastResponse>("/forecast", buildFilterParams(f, { limit, offset })),
  accuracy: (origin = "ALL_FOLDS", family?: string, region?: string) => {
    const p = new URLSearchParams({ origin });
    if (family) p.set("family", family);
    if (region) p.set("region", region);
    return getJson<AccuracyResponse>("/accuracy", p);
  },
  downloadUrl: (dataset: string, f: FilterState) => {
    const qs = buildFilterParams(f, { dataset }).toString();
    return `${BASE_URL}/download?${qs}`;
  },
};