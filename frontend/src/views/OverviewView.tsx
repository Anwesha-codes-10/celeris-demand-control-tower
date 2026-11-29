import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import type { EChartsOption } from "echarts";
import { api } from "@/api/client";
import type { MixRow } from "@/api/types";
import { useFilters } from "@/hooks/useFilters";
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
import { fmtCompact, fmtNum, fmtPct, fmtUsd } from "@/lib/utils";

type MetricMode = "units" | "revenue";

function buildMixOption(rows: MixRow[], mode: MetricMode): EChartsOption {
  const sorted = [...rows].reverse();
  return {
    tooltip: {
      trigger: "axis",
      axisPointer: { type: "shadow" },
    },
    legend: { top: 0, textStyle: { fontSize: 11 } },
    grid: { left: 135, right: 20, top: 32, bottom: 24 },
    xAxis: {
      type: "value",
      axisLabel: {
        fontSize: 10,
        formatter: (v: number) => (mode === "revenue" ? fmtUsd(v, true) : fmtCompact(v)),
      },
    },
    yAxis: {
      type: "category",
      data: sorted.map((r) => r.name),
      axisLabel: { fontSize: 11 },
    },
    series: [
      {
        name: "History (Unconstrained)",
        type: "bar",
        itemStyle: { color: "#64748b", borderRadius: [0, 3, 3, 0] },
        data: sorted.map((r) => (mode === "revenue" ? r.hist_revenue_usd : r.hist_units)),
      },
      {
        name: "Forecast 19m (P50)",
        type: "bar",
        itemStyle: { color: "#2563eb", borderRadius: [0, 3, 3, 0] },
        data: sorted.map((r) => (mode === "revenue" ? r.forecast_revenue_usd : r.forecast_p50)),
      },
    ],
  };
}

export function OverviewView() {
  const { filters } = useFilters();
  const [mode, setMode] = useState<MetricMode>("units");

  const { data, isLoading, error, refetch } = useQuery({
    queryKey: ["overview", filters],
    queryFn: () => api.overview(filters),
  });

  const timelineOption = useMemo<EChartsOption>(() => {
    const tl = data?.timeline ?? [];
    if (!tl.length) return {};

    const dates = tl.map((d) => d.date);
    const firstFcIdx = tl.findIndex((d) => d.is_forecast);
    const lastHistIdx = firstFcIdx > 0 ? firstFcIdx - 1 : tl.findLastIndex((d) => !d.is_forecast);
    const firstFcDate = firstFcIdx >= 0 ? tl[firstFcIdx].date : undefined;
    const lastFcDate = tl[tl.length - 1]?.date;

    const soldSeries = tl.map((d) => (d.is_forecast ? null : d.units_sold));
    const uncSeries = tl.map((d) =>
      d.is_forecast ? null : mode === "revenue" ? d.revenue_unconstrained_usd : d.units_unconstrained
    );
    const fcSeries = tl.map((d, idx) => {
      if (d.is_forecast) return mode === "revenue" ? d.forecast_revenue_usd : d.p50;
      if (idx === lastHistIdx && firstFcIdx >= 0) {
        return mode === "revenue" ? d.revenue_unconstrained_usd : d.units_unconstrained;
      }
      return null;
    });

    const p10Base = mode === "units" ? tl.map((d) => (d.is_forecast ? d.p10 : null)) : [];
    const bandWidth =
      mode === "units"
        ? tl.map((d) => (d.is_forecast && d.p90 !== null && d.p10 !== null ? Math.max(d.p90 - d.p10, 0) : null))
        : [];

    const markAreaData =
      firstFcDate && lastFcDate
        ? [[{ xAxis: firstFcDate, itemStyle: { color: "rgba(37, 99, 235, 0.07)" } }, { xAxis: lastFcDate }]]
        : [];

    const series: EChartsOption["series"] = [
      ...(mode === "units"
        ? [
            {
              name: "Units Sold (Constrained)",
              type: "line" as const,
              showSymbol: false,
              lineStyle: { width: 1.5, color: "#94a3b8", type: "dotted" as const },
              data: soldSeries,
            },
          ]
        : []),
      {
        name: mode === "revenue" ? "History Revenue (Unconstrained)" : "History Unconstrained",
        type: "line",
        showSymbol: false,
        lineStyle: { width: 2.2, color: "#0f172a" },
        itemStyle: { color: "#0f172a" },
        data: uncSeries,
      },
      ...(mode === "units"
        ? [
            {
              name: "P10 Base",
              type: "line" as const,
              stack: "ci-band",
              symbol: "none",
              lineStyle: { opacity: 0 },
              areaStyle: { opacity: 0 },
              tooltip: { show: false },
              silent: true,
              data: p10Base,
            },
            {
              name: "P10–P90 Band",
              type: "line" as const,
              stack: "ci-band",
              symbol: "none",
              lineStyle: { opacity: 0 },
              areaStyle: { color: "rgba(37, 99, 235, 0.16)" },
              tooltip: { show: false },
              data: bandWidth,
            },
          ]
        : []),
      {
        name: mode === "revenue" ? "Forecast Revenue (P50)" : "Forecast P50",
        type: "line",
        showSymbol: false,
        lineStyle: { width: 2.5, color: "#2563eb", type: "dashed" },
        itemStyle: { color: "#2563eb" },
        data: fcSeries,
        markLine: firstFcDate
          ? {
              symbol: ["none", "none"],
              label: { formatter: "Forecast ->", position: "insideEndTop", fontSize: 11 },
              lineStyle: { color: "#2563eb", type: "dashed", width: 1.5 },
              data: [{ xAxis: firstFcDate }],
            }
          : undefined,
        markArea: markAreaData.length ? ({ silent: true, data: markAreaData } as any) : undefined,
      },
    ];

    return {
      tooltip: {
        trigger: "axis",
        formatter: (params: any) => {
          const items = Array.isArray(params) ? params : [params];
          const idx = items[0]?.dataIndex ?? 0;
          const pt = tl[idx];
          if (!pt) return "";
          const lines = [`<strong>${pt.date}</strong> ${pt.is_forecast ? "(Forecast)" : "(History)"}`];
          if (!pt.is_forecast) {
            if (mode === "units") {
              lines.push(`Units Sold: ${fmtNum(pt.units_sold)}`);
              lines.push(`Unconstrained: ${fmtNum(pt.units_unconstrained)}`);
            } else {
              lines.push(`Unconstrained Rev: ${fmtUsd(pt.revenue_unconstrained_usd)}`);
            }
          } else {
            if (mode === "units") {
              lines.push(`Forecast P50: <b>${fmtNum(pt.p50)}</b>`);
              lines.push(`P10–P90: ${fmtNum(pt.p10)} – ${fmtNum(pt.p90)}`);
            } else {
              lines.push(`Forecast Rev: <b>${fmtUsd(pt.forecast_revenue_usd)}</b>`);
            }
          }
          return lines.join("<br/>");
        },
      },
      legend: { top: 0, textStyle: { fontSize: 11 } },
      grid: { left: 65, right: 24, top: 40, bottom: 32 },
      xAxis: { type: "category", data: dates, axisLabel: { fontSize: 10 } },
      yAxis: {
        type: "value",
        axisLabel: {
          fontSize: 10,
          formatter: (v: number) => (mode === "revenue" ? fmtUsd(v, true) : fmtCompact(v)),
        },
      },
      series,
    };
  }, [data, mode]);

  if (isLoading) return <ViewSkeleton />;
  if (error) return <ErrorBanner message={(error as Error).message} onRetry={() => refetch()} />;

  const k = data?.kpis ?? {};

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-lg font-bold tracking-tight">Executive Overview</h1>
          <p className="text-xs text-muted-foreground">
            Continuous history (2019-01–2026-10) into 19-month unconstrained forecast (2026-11–2028-05)
          </p>
        </div>
        <div className="inline-flex rounded-md border bg-card p-0.5 text-xs">
          <button
            onClick={() => setMode("units")}
            className={`rounded px-3 py-1 font-medium ${mode === "units" ? "bg-primary text-primary-foreground" : "text-muted-foreground hover:text-foreground"}`}
          >
            Units
          </button>
          <button
            onClick={() => setMode("revenue")}
            className={`rounded px-3 py-1 font-medium ${mode === "revenue" ? "bg-primary text-primary-foreground" : "text-muted-foreground hover:text-foreground"}`}
          >
            Revenue (USD)
          </button>
        </div>
      </div>

      {/* Headline KPIs */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <KpiCard
          label="19-Month Forecast (P50)"
          value={fmtNum(k.forecast_p50_units)}
          sub={`P10 ${fmtCompact(k.forecast_p10_units)} – P90 ${fmtCompact(k.forecast_p90_units)} | Avg ${fmtNum(k.avg_monthly_forecast_units)}/mo`}
          badge={<Badge variant="info">Forecast</Badge>}
        />
        <KpiCard
          label="Forecast Revenue (P50)"
          value={fmtUsd(k.forecast_revenue_usd, true)}
          sub={`Exact: ${fmtUsd(k.forecast_revenue_usd)}`}
          badge={<Badge variant="info">USD</Badge>}
        />
        <KpiCard
          label="History Unconstrained"
          value={fmtNum(k.history_units_unconstrained)}
          sub={`Shipped: ${fmtNum(k.history_units_sold)} (+${fmtNum(k.stockout_uplift_units)} stockout uplift)`}
          badge={<Badge variant="success">Recovered</Badge>}
        />
        <KpiCard
          label="History Revenue & Scope"
          value={fmtUsd(k.history_revenue_unconstrained_usd, true)}
          sub={`${fmtNum(k.active_skus)} SKUs in current filter`}
          badge={<Badge>{fmtNum(k.active_skus)} SKUs</Badge>}
        />
      </div>

      {/* Continuous Timeline */}
      <Card>
        <CardHeader
          title={mode === "units" ? "Continuous Demand Timeline (Units)" : "Continuous Revenue Timeline (USD)"}
          subtitle="Shaded region and vertical divider mark forecast horizon (2026-11..2028-05)"
        />
        <CardContent>
          <EChartBox option={timelineOption} height={360} empty={!data?.timeline?.length} />
        </CardContent>
      </Card>

      {/* Mix Breakdown */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <Card>
          <CardHeader title="Mix by Product Family" subtitle="History vs 19-month forecast" />
          <CardContent>
            <EChartBox
              option={buildMixOption(data?.mix_by_family ?? [], mode)}
              height={280}
              empty={!data?.mix_by_family?.length}
            />
            <div className="mt-2 flex flex-wrap gap-1.5">
              {data?.mix_by_family?.slice(0, 4).map((r) => (
                <Badge key={r.name}>
                  {r.name.split(" ")[0]}: {fmtPct(r.share_pct)}
                </Badge>
              ))}
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader title="Mix by Region" subtitle="6 canonical sales regions" />
          <CardContent>
            <EChartBox
              option={buildMixOption(data?.mix_by_region ?? [], mode)}
              height={280}
              empty={!data?.mix_by_region?.length}
            />
            <div className="mt-2 flex flex-wrap gap-1.5">
              {data?.mix_by_region?.map((r) => (
                <Badge key={r.name}>
                  {r.name}: {fmtPct(r.share_pct)}
                </Badge>
              ))}
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader title="Mix by Sales Channel" subtitle="OEM, Distributor, Aftermarket, Export" />
          <CardContent>
            <EChartBox
              option={buildMixOption(data?.mix_by_channel ?? [], mode)}
              height={280}
              empty={!data?.mix_by_channel?.length}
            />
            <div className="mt-2 flex flex-wrap gap-1.5">
              {data?.mix_by_channel?.map((r) => (
                <Badge key={r.name}>
                  {r.name}: {fmtPct(r.share_pct)}
                </Badge>
              ))}
            </div>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}