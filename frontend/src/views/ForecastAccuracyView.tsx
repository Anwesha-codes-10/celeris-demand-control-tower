import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import type { ColumnDef } from "@tanstack/react-table";
import type { EChartsOption } from "echarts";
import { api } from "@/api/client";
import type { BacktestRow, SkuSummaryRow } from "@/api/types";
import { useFilters } from "@/hooks/useFilters";
import { DataTable } from "@/components/DataTable";
import { EChartBox } from "@/components/charts/EChartBox";
import {
  Badge,
  Card,
  CardContent,
  CardHeader,
  ErrorBanner,
  KpiCard,
  ViewSkeleton,
} from "@/components/ui/primitives";
import { fmtCompact, fmtNum, fmtPct, fmtRatioPct, fmtUsd } from "@/lib/utils";

type Metric = "wape" | "bias";

const MODEL_COLORS = ["#2563eb", "#f59e0b", "#10b981", "#8b5cf6", "#ef4444", "#64748b"];

function pctAxis(v: number): string {
  return `${v.toFixed(0)}%`;
}

function buildGroupedBar(rows: BacktestRow[], metric: Metric): EChartsOption {
  const cats = Array.from(new Set(rows.map((r) => r.segment_value))).sort();
  const models = Array.from(new Set(rows.map((r) => r.model))).sort();
  const lookup = new Map(rows.map((r) => [`${r.segment_value}|${r.model}`, r[metric] * 100]));
  return {
    tooltip: {
      trigger: "axis",
      axisPointer: { type: "shadow" },
      valueFormatter: (v: any) => (typeof v === "number" ? `${v.toFixed(1)}%` : "—"),
    },
    legend: { top: 0, textStyle: { fontSize: 11 } },
    grid: { left: 52, right: 16, top: 34, bottom: 62 },
    xAxis: { type: "category", data: cats, axisLabel: { fontSize: 10, interval: 0, rotate: cats.length > 5 ? 28 : 0 } },
    yAxis: { type: "value", axisLabel: { fontSize: 10, formatter: pctAxis } },
    series: models.map((m, i) => ({
      name: m,
      type: "bar" as const,
      itemStyle: { color: MODEL_COLORS[i % MODEL_COLORS.length], borderRadius: [3, 3, 0, 0] },
      data: cats.map((c) => lookup.get(`${c}|${m}`) ?? null),
    })),
  } as EChartsOption;
}

function buildHorizonLines(rows: BacktestRow[], metric: Metric): EChartsOption {
  const horizons = Array.from(new Set(rows.map((r) => r.horizon ?? Number(r.segment_value)))).sort((a, b) => a - b);
  const models = Array.from(new Set(rows.map((r) => r.model))).sort();
  const lookup = new Map(rows.map((r) => [`${r.horizon ?? Number(r.segment_value)}|${r.model}`, r[metric] * 100]));
  return {
    tooltip: {
      trigger: "axis",
      valueFormatter: (v: any) => (typeof v === "number" ? `${v.toFixed(1)}%` : "—"),
    },
    legend: { top: 0, textStyle: { fontSize: 11 } },
    grid: { left: 52, right: 16, top: 34, bottom: 38 },
    xAxis: { type: "category", name: "Months ahead", nameLocation: "middle", nameGap: 24, data: horizons.map(String), axisLabel: { fontSize: 10 } },
    yAxis: { type: "value", axisLabel: { fontSize: 10, formatter: pctAxis } },
    series: models.map((m, i) => ({
      name: m,
      type: "line" as const,
      showSymbol: false,
      lineStyle: { width: 2, color: MODEL_COLORS[i % MODEL_COLORS.length] },
      itemStyle: { color: MODEL_COLORS[i % MODEL_COLORS.length] },
      data: horizons.map((h) => lookup.get(`${h}|${m}`) ?? null),
    })),
  } as EChartsOption;
}

export function ForecastAccuracyView() {
  const { filters } = useFilters();
  const [origin, setOrigin] = useState("ALL_FOLDS");
  const [metric, setMetric] = useState<Metric>("wape");

  const fc = useQuery({
    queryKey: ["forecast", filters],
    queryFn: () => api.forecast(filters, 250, 0),
  });

  const acc = useQuery({
    queryKey: ["accuracy", origin, filters.family, filters.region],
    queryFn: () => api.accuracy(origin, filters.family || undefined, filters.region || undefined),
  });

  const timelineOption = useMemo<EChartsOption>(() => {
    const tl = fc.data?.timeline ?? [];
    if (!tl.length) return {};
    const dates = tl.map((d) => d.date);
    const firstFcIdx = tl.findIndex((d) => d.is_forecast);
    const lastHistIdx = firstFcIdx > 0 ? firstFcIdx - 1 : tl.findLastIndex((d) => !d.is_forecast);
    const firstFcDate = firstFcIdx >= 0 ? tl[firstFcIdx].date : undefined;
    const lastFcDate = tl[tl.length - 1]?.date;

    const hist = tl.map((d) => (d.is_forecast ? null : d.units_unconstrained));
    const sold = tl.map((d) => (d.is_forecast ? null : d.units_sold));
    const p50 = tl.map((d, i) => {
      if (d.is_forecast) return d.p50;
      if (i === lastHistIdx && firstFcIdx >= 0) return d.units_unconstrained;
      return null;
    });
    const p10 = tl.map((d) => (d.is_forecast ? d.p10 : null));
    const band = tl.map((d) =>
      d.is_forecast && d.p10 !== null && d.p90 !== null ? Math.max(d.p90 - d.p10, 0) : null
    );

    const markArea: any =
      firstFcDate && lastFcDate
        ? { silent: true, data: [[{ xAxis: firstFcDate, itemStyle: { color: "rgba(37, 99, 235, 0.07)" } }, { xAxis: lastFcDate }]] }
        : undefined;
    const markLine: any = firstFcDate
      ? {
          symbol: ["none", "none"],
          label: { formatter: "Forecast ->", position: "insideEndTop", fontSize: 11 },
          lineStyle: { color: "#2563eb", type: "dashed", width: 1.5 },
          data: [{ xAxis: firstFcDate }],
        }
      : undefined;

    return {
      tooltip: {
        trigger: "axis",
        formatter: (params: any) => {
          const items = Array.isArray(params) ? params : [params];
          const pt = tl[items[0]?.dataIndex ?? 0];
          if (!pt) return "";
          const lines = [`<strong>${pt.date}</strong> ${pt.is_forecast ? "(Forecast)" : "(History)"}`];
          if (pt.is_forecast) {
            lines.push(`P50: <b>${fmtNum(pt.p50)}</b>`);
            lines.push(`P10 - P90: ${fmtNum(pt.p10)} - ${fmtNum(pt.p90)}`);
            lines.push(`Revenue (P50): ${fmtUsd(pt.forecast_revenue_usd)}`);
          } else {
            lines.push(`Unconstrained: ${fmtNum(pt.units_unconstrained)}`);
            lines.push(`Shipped: ${fmtNum(pt.units_sold)}`);
          }
          return lines.join("<br/>");
        },
      },
      legend: { top: 0, data: ["Units shipped", "History (unconstrained)", "Forecast P50", "P10-P90 band"], textStyle: { fontSize: 11 } },
      grid: { left: 65, right: 24, top: 40, bottom: 62 },
      dataZoom: [{ type: "inside" }, { type: "slider", height: 16, bottom: 6, start: 35, end: 100 }],
      xAxis: { type: "category", data: dates, axisLabel: { fontSize: 10 } },
      yAxis: { type: "value", axisLabel: { fontSize: 10, formatter: (v: number) => fmtCompact(v) } },
      series: [
        {
          name: "Units shipped",
          type: "line",
          showSymbol: false,
          lineStyle: { width: 1.3, color: "#94a3b8", type: "dotted" },
          data: sold,
        },
        {
          name: "History (unconstrained)",
          type: "line",
          showSymbol: false,
          lineStyle: { width: 2.2, color: "#0f172a" },
          itemStyle: { color: "#0f172a" },
          data: hist,
        },
        {
          name: "P10 base",
          type: "line",
          stack: "band",
          symbol: "none",
          lineStyle: { opacity: 0 },
          tooltip: { show: false },
          silent: true,
          data: p10,
        },
        {
          name: "P10-P90 band",
          type: "line",
          stack: "band",
          symbol: "none",
          lineStyle: { opacity: 0 },
          areaStyle: { color: "rgba(37, 99, 235, 0.18)" },
          tooltip: { show: false },
          data: band,
        },
        {
          name: "Forecast P50",
          type: "line",
          showSymbol: false,
          lineStyle: { width: 2.5, color: "#2563eb", type: "dashed" },
          itemStyle: { color: "#2563eb" },
          data: p50,
          markLine,
          markArea,
        },
      ],
    } as EChartsOption;
  }, [fc.data?.timeline]);

  const familyOption = useMemo(() => buildGroupedBar(acc.data?.by_family ?? [], metric), [acc.data?.by_family, metric]);
  const regionOption = useMemo(() => buildGroupedBar(acc.data?.by_region ?? [], metric), [acc.data?.by_region, metric]);
  const horizonOption = useMemo(() => buildHorizonLines(acc.data?.by_horizon ?? [], metric), [acc.data?.by_horizon, metric]);

  const hierarchy = useMemo(() => {
    const m = new Map<string, { p10: number; p50: number; p90: number }>();
    for (const r of fc.data?.hierarchy_reconciliation ?? []) {
      const cur = m.get(r.level) ?? { p10: 0, p50: 0, p90: 0 };
      cur.p10 += r.P10;
      cur.p50 += r.P50;
      cur.p90 += r.P90;
      m.set(r.level, cur);
    }
    const rows = Array.from(m.entries()).map(([level, v]) => ({ level, ...v }));
    const vals = rows.map((r) => r.p50);
    const max = vals.length ? Math.max(...vals) : 0;
    const min = vals.length ? Math.min(...vals) : 0;
    const consistent = rows.length > 0 && max > 0 ? (max - min) / max < 0.001 : rows.length > 0;
    return { rows, consistent };
  }, [fc.data?.hierarchy_reconciliation]);

  const skuColumns = useMemo<ColumnDef<SkuSummaryRow, any>[]>(
    () => [
      { accessorKey: "SKU_ID", header: "SKU", cell: ({ getValue }) => <span className="font-mono font-semibold">{getValue<string>()}</span> },
      { accessorKey: "Product_Family", header: "Family" },
      { accessorKey: "Region", header: "Region" },
      { accessorKey: "Customer_Name", header: "Customer" },
      {
        accessorKey: "Lifecycle_Status",
        header: "Lifecycle",
        cell: ({ getValue }) => {
          const st = getValue<string>();
          return <Badge variant={st === "Active" ? "success" : st === "Planned Launch" ? "info" : "warning"}>{st}</Badge>;
        },
      },
      { accessorKey: "Forecast_P10", header: "P10", cell: ({ getValue }) => <span className="font-mono">{fmtNum(getValue<number>())}</span> },
      { accessorKey: "Forecast_P50", header: "P50", cell: ({ getValue }) => <span className="font-mono font-semibold">{fmtNum(getValue<number>())}</span> },
      { accessorKey: "Forecast_P90", header: "P90", cell: ({ getValue }) => <span className="font-mono">{fmtNum(getValue<number>())}</span> },
      { accessorKey: "Uncertainty_Ratio", header: "Uncertainty", cell: ({ getValue }) => <span className="font-mono">{fmtNum(getValue<number>(), 2)}</span> },
      { accessorKey: "Forecast_Revenue_USD", header: "Revenue (P50)", cell: ({ getValue }) => <span className="font-mono">{fmtUsd(getValue<number>(), true)}</span> },
      { accessorKey: "Model_Selected", header: "Model", cell: ({ getValue }) => <span className="text-muted-foreground">{getValue<string | null>() ?? "—"}</span> },
    ],
    []
  );

  if (fc.isLoading || acc.isLoading) return <ViewSkeleton />;
  if (fc.error) return <ErrorBanner message={(fc.error as Error).message} onRetry={() => fc.refetch()} />;
  if (acc.error) return <ErrorBanner message={(acc.error as Error).message} onRetry={() => acc.refetch()} />;

  const k = fc.data?.kpis;
  const originOptions = ["ALL_FOLDS", ...(acc.data?.origins ?? []).filter((o) => o !== "ALL_FOLDS")];
  const overall = acc.data?.overall ?? [];
  const winner = acc.data?.overall_winner;

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-lg font-bold tracking-tight">Forecast & Accuracy</h1>
        <p className="text-xs text-muted-foreground">
          19-month unconstrained forecast (2026-11 to 2028-05) with P10/P50/P90 ranges, and time-based backtest WAPE and bias
        </p>
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <KpiCard
          label="19-Month Forecast (P50)"
          value={fmtNum(k?.total_p50)}
          sub={`P10 ${fmtCompact(k?.total_p10)} - P90 ${fmtCompact(k?.total_p90)}`}
          badge={<Badge variant="info">Units</Badge>}
        />
        <KpiCard
          label="Forecast Revenue (P50)"
          value={fmtUsd(k?.total_revenue_usd, true)}
          sub={`Exact: ${fmtUsd(k?.total_revenue_usd)}`}
          badge={<Badge variant="info">USD</Badge>}
        />
        <KpiCard
          label="Interval Width"
          value={fmtPct(k?.band_width_pct)}
          sub="(P90 - P10) / P50 across the horizon"
          badge={<Badge variant="warning">Uncertainty</Badge>}
        />
        <KpiCard
          label="Cold-Start / EOL Series"
          value={`${fmtNum(k?.cold_start_series)} / ${fmtNum(k?.eol_taper_series)}`}
          sub="Short-history SKUs / SKUs tapering to EOL"
          badge={<Badge>Lifecycle</Badge>}
        />
      </div>

      <Card>
        <CardHeader
          title="History into Forecast (one continuous timeline)"
          subtitle="Shaded zone and divider mark the forecast; blue band = P10 to P90. Use the slider below the chart to zoom."
        />
        <CardContent>
          <EChartBox option={timelineOption} height={380} empty={!fc.data?.timeline?.length} />
        </CardContent>
      </Card>

      <div className="flex flex-wrap items-center justify-between gap-2 pt-2">
        <div>
          <h2 className="text-base font-bold tracking-tight">Backtest Accuracy</h2>
          <p className="text-xs text-muted-foreground">
            WAPE = total absolute error / total actual. Bias = (forecast - actual) / actual: above 0% over-forecasts, below 0% under-forecasts.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <select value={origin} onChange={(e) => setOrigin(e.target.value)} className="h-8 rounded border bg-card px-2">
            {originOptions.map((o) => (
              <option key={o} value={o}>
                {o === "ALL_FOLDS" ? "All folds (average)" : `Origin ${o}`}
              </option>
            ))}
          </select>
          <div className="inline-flex rounded-md border bg-card p-0.5">
            {(["wape", "bias"] as Metric[]).map((m) => (
              <button
                key={m}
                onClick={() => setMetric(m)}
                className={`rounded px-3 py-1 font-medium ${metric === m ? "bg-primary text-primary-foreground" : "text-muted-foreground hover:text-foreground"}`}
              >
                {m === "wape" ? "WAPE" : "Bias"}
              </button>
            ))}
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <Card>
          <CardHeader
            title="Overall by Model"
            subtitle={winner ? `Best overall model: ${winner}` : "Backtest summary"}
            right={winner ? <Badge variant="success">{winner}</Badge> : undefined}
          />
          <CardContent>
            <div className="overflow-auto rounded border">
              <table className="w-full text-xs">
                <thead className="bg-muted">
                  <tr>
                    <th className="px-3 py-2 text-left font-semibold">Model</th>
                    <th className="px-3 py-2 text-right font-semibold">WAPE</th>
                    <th className="px-3 py-2 text-right font-semibold">Bias</th>
                    <th className="px-3 py-2 text-right font-semibold">Rows</th>
                  </tr>
                </thead>
                <tbody className="divide-y">
                  {overall.map((r) => (
                    <tr key={`${r.origin}-${r.model}`} className="hover:bg-muted/40">
                      <td className="px-3 py-1.5 font-medium">
                        {r.model} {r.model === winner && <Badge variant="success" className="ml-1">best</Badge>}
                      </td>
                      <td className="px-3 py-1.5 text-right font-mono">{fmtRatioPct(r.wape)}</td>
                      <td className="px-3 py-1.5 text-right font-mono">{fmtRatioPct(r.bias)}</td>
                      <td className="px-3 py-1.5 text-right font-mono text-muted-foreground">{fmtNum(r.n_rows)}</td>
                    </tr>
                  ))}
                  {!overall.length && (
                    <tr>
                      <td colSpan={4} className="px-3 py-6 text-center text-muted-foreground">
                        No backtest results available.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
            {Object.keys(acc.data?.family_winners ?? {}).length > 0 && (
              <div className="mt-3 space-y-1">
                <div className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">Best model by family</div>
                <div className="flex flex-wrap gap-1.5">
                  {Object.entries(acc.data?.family_winners ?? {}).map(([fam, m]) => (
                    <Badge key={fam}>
                      {fam.split(" ")[0]}: {m}
                    </Badge>
                  ))}
                </div>
              </div>
            )}
          </CardContent>
        </Card>

        <Card className="lg:col-span-2">
          <CardHeader
            title={`${metric === "wape" ? "WAPE" : "Bias"} by Horizon`}
            subtitle="Error as the forecast looks further ahead (months from origin)"
          />
          <CardContent>
            <EChartBox option={horizonOption} height={300} empty={!acc.data?.by_horizon?.length} />
          </CardContent>
        </Card>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Card>
          <CardHeader title={`${metric === "wape" ? "WAPE" : "Bias"} by Product Family`} subtitle="One bar per model" />
          <CardContent>
            <EChartBox option={familyOption} height={320} empty={!acc.data?.by_family?.length} />
          </CardContent>
        </Card>
        <Card>
          <CardHeader title={`${metric === "wape" ? "WAPE" : "Bias"} by Region`} subtitle="One bar per model" />
          <CardContent>
            <EChartBox option={regionOption} height={320} empty={!acc.data?.by_region?.length} />
          </CardContent>
        </Card>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <Card>
          <CardHeader
            title="Hierarchy Consistency"
            subtitle="19-month P50 total at each level (full portfolio)"
            right={<Badge variant={hierarchy.consistent ? "success" : "danger"}>{hierarchy.consistent ? "Adds up" : "Mismatch"}</Badge>}
          />
          <CardContent>
            <div className="overflow-auto rounded border">
              <table className="w-full text-xs">
                <thead className="bg-muted">
                  <tr>
                    <th className="px-3 py-2 text-left font-semibold">Level</th>
                    <th className="px-3 py-2 text-right font-semibold">P50 total</th>
                  </tr>
                </thead>
                <tbody className="divide-y">
                  {hierarchy.rows.map((r) => (
                    <tr key={r.level}>
                      <td className="px-3 py-1.5 font-medium">{r.level.replace("_", " x ")}</td>
                      <td className="px-3 py-1.5 text-right font-mono">{fmtNum(r.p50)}</td>
                    </tr>
                  ))}
                  {!hierarchy.rows.length && (
                    <tr>
                      <td colSpan={2} className="px-3 py-6 text-center text-muted-foreground">
                        No reconciliation data.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </CardContent>
        </Card>

        <Card className="lg:col-span-2">
          <CardHeader
            title="Forecast by SKU x Region"
            subtitle={`Top ${fmtNum(fc.data?.items?.length ?? 0)} of ${fmtNum(fc.data?.total ?? 0)} series by P50 volume`}
          />
          <CardContent>
            <DataTable
              data={fc.data?.items ?? []}
              columns={skuColumns}
              searchPlaceholder="Search SKU, family, customer..."
              maxHeight="360px"
            />
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
