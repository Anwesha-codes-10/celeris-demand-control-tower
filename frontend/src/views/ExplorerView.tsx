import { useMemo } from "react";
import { useQuery } from "@tanstack/react-query";
import type { ColumnDef } from "@tanstack/react-table";
import type { EChartsOption } from "echarts";
import { api } from "@/api/client";
import type { SkuSummaryRow } from "@/api/types";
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
import { fmtCompact, fmtNum, fmtPct, fmtRatioPct } from "@/lib/utils";

export function ExplorerView() {
  const { filters, setFilter } = useFilters();

  const { data, isLoading, error, refetch } = useQuery({
    queryKey: ["explorer", filters],
    queryFn: () => api.explorer(filters, 200),
  });

  // Lifecycle markers (Launch_Date / EOL_Date) when a single SKU is focused
  const lifecycleMarkers = useMemo(() => {
    if (!filters.sku || !data?.drilldown_skus?.length) return [];
    const first = data.drilldown_skus[0];
    const marks: Array<{ xAxis: string; name: string; lineStyle: { color: string } }> = [];
    if (first.Launch_Date) {
      marks.push({ xAxis: first.Launch_Date, name: `Launch ${first.Launch_Date}`, lineStyle: { color: "#10b981" } });
    }
    if (first.EOL_Date) {
      marks.push({ xAxis: first.EOL_Date, name: `EOL ${first.EOL_Date}`, lineStyle: { color: "#ef4444" } });
    }
    return marks;
  }, [filters.sku, data?.drilldown_skus]);

  const tsOption = useMemo<EChartsOption>(() => {
    const ts = data?.timeseries ?? [];
    if (!ts.length) return {};
    const validDates = new Set(ts.map((t) => t.date));
    const visibleMarks = lifecycleMarkers.filter((m) => validDates.has(m.xAxis));

    return {
      tooltip: { trigger: "axis" },
      legend: { top: 0, textStyle: { fontSize: 11 } },
      grid: { left: 60, right: 55, top: 36, bottom: 28 },
      xAxis: { type: "category", data: ts.map((d) => d.date), axisLabel: { fontSize: 10 } },
      yAxis: [
        {
          type: "value",
          name: "Units",
          axisLabel: { fontSize: 10, formatter: (v: number) => fmtCompact(v) },
        },
        {
          type: "value",
          name: "Zero / Stockout Rows",
          axisLabel: { fontSize: 10 },
          splitLine: { show: false },
        },
      ],
      series: [
        {
          name: "Units Sold",
          type: "line",
          showSymbol: false,
          lineStyle: { width: 1.5, color: "#94a3b8", type: "dashed" },
          data: ts.map((d) => d.units_sold),
        },
        {
          name: "Units Unconstrained",
          type: "line",
          showSymbol: false,
          lineStyle: { width: 2.3, color: "#2563eb" },
          data: ts.map((d) => d.units_unconstrained),
          markLine: visibleMarks.length
            ? {
                symbol: ["none", "none"],
                label: { formatter: "{b}", fontSize: 10 },
                data: visibleMarks,
              }
            : undefined,
        },
        {
          name: "Zero-Order Rows",
          type: "bar",
          yAxisIndex: 1,
          itemStyle: { color: "rgba(245, 158, 11, 0.35)" },
          data: ts.map((d) => d.zero_order_rows),
        },
        {
          name: "Stockout Rows",
          type: "bar",
          yAxisIndex: 1,
          itemStyle: { color: "rgba(239, 68, 68, 0.45)" },
          data: ts.map((d) => d.stockout_rows),
        },
      ],
    };
  }, [data?.timeseries, lifecycleMarkers]);

  const seasonOption = useMemo<EChartsOption>(() => {
    const s = data?.seasonality ?? [];
    if (!s.length) return {};
    return {
      tooltip: { trigger: "axis" },
      grid: { left: 50, right: 20, top: 24, bottom: 26 },
      xAxis: { type: "category", data: s.map((r) => r.month_name), axisLabel: { fontSize: 11 } },
      yAxis: { type: "value", axisLabel: { fontSize: 10 } },
      series: [
        {
          name: "Seasonal Index",
          type: "bar",
          itemStyle: {
            color: (p: any) => ((p.value ?? 1) >= 1 ? "#2563eb" : "#64748b"),
            borderRadius: [3, 3, 0, 0],
          },
          data: s.map((r) => r.seasonal_index),
          markLine: {
            symbol: ["none", "none"],
            lineStyle: { color: "#94a3b8", type: "dashed" },
            data: [{ yAxis: 1.0 }],
          },
        },
      ],
    };
  }, [data?.seasonality]);

  const skuColumns = useMemo<ColumnDef<SkuSummaryRow, any>[]>(
    () => [
      {
        accessorKey: "SKU_ID",
        header: "SKU",
        cell: ({ row }) => (
          <button
            onClick={() => {
              setFilter("family", row.original.Product_Family);
              setFilter("sku", row.original.SKU_ID);
              setFilter("region", row.original.Region);
            }}
            className="font-mono font-semibold text-primary hover:underline"
            title="Click to drill down to this SKU-Region"
          >
            {row.original.SKU_ID}
          </button>
        ),
      },
      { accessorKey: "Product_Family", header: "Family" },
      { accessorKey: "Region", header: "Region" },
      {
        accessorKey: "Customer_Name",
        header: "Customer",
        cell: ({ row }) => (
          <button
            onClick={() => setFilter("customer", row.original.Customer_Name)}
            className="hover:text-primary hover:underline"
          >
            {row.original.Customer_Name}
          </button>
        ),
      },
      { accessorKey: "Sales_Channel", header: "Channel" },
      {
        accessorKey: "Lifecycle_Status",
        header: "Lifecycle",
        cell: ({ row }) => {
          const st = row.original.Lifecycle_Status;
          const v = st === "Active" ? "success" : st === "Planned Launch" ? "info" : "warning";
          return <Badge variant={v}>{st}</Badge>;
        },
      },
      {
        accessorKey: "Launch_Date",
        header: "Launch",
        cell: ({ getValue }) => <span className="font-mono">{getValue<string | null>() ?? "—"}</span>,
      },
      {
        accessorKey: "EOL_Date",
        header: "EOL",
        cell: ({ getValue }) => <span className="font-mono">{getValue<string | null>() ?? "—"}</span>,
      },
      {
        accessorKey: "Zero_Share",
        header: "Zero %",
        cell: ({ getValue }) => <span className="font-mono">{fmtRatioPct(getValue<number>())}</span>,
      },
      {
        accessorKey: "Hist_Units_Unconstrained",
        header: "Hist Unconstrained",
        cell: ({ getValue }) => <span className="font-mono">{fmtNum(getValue<number>())}</span>,
      },
      {
        accessorKey: "Forecast_P50",
        header: "Forecast P50",
        cell: ({ getValue }) => <span className="font-mono font-semibold">{fmtNum(getValue<number>())}</span>,
      },
    ],
    [setFilter]
  );

  if (isLoading) return <ViewSkeleton />;
  if (error) return <ErrorBanner message={(error as Error).message} onRetry={() => refetch()} />;

  const k = data?.kpis;

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-lg font-bold tracking-tight">Demand Explorer</h1>
        <p className="text-xs text-muted-foreground">
          Drill-down Family -&gt; SKU -&gt; Region -&gt; Customer, monthly seasonality, zero-order months, and lifecycle status
        </p>
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <KpiCard label="SKUs in Slice" value={fmtNum(k?.sku_count)} sub="Across active filter scope" />
        <KpiCard
          label="Historical Unconstrained"
          value={fmtNum(k?.total_hist_units_unconstrained)}
          sub={`Shipped: ${fmtNum(k?.total_hist_units_sold)}`}
        />
        <KpiCard
          label="Zero-Order Month Share"
          value={fmtPct(k?.zero_order_share_pct)}
          sub="Explicit 0-unit orders (intermittent cadence)"
          badge={<Badge variant="warning">Rule 3</Badge>}
        />
        <KpiCard
          label="Stockout Month Events"
          value={fmtNum(k?.stockout_events)}
          sub="Listed + suspected stockout occurrences"
        />
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <Card className="lg:col-span-2">
          <CardHeader
            title="Historical Demand, Zero Months & Stockouts"
            subtitle={filters.sku ? `Focused on ${filters.sku} (Launch/EOL markers shown if in window)` : "Click a SKU in the table below to focus"}
          />
          <CardContent>
            <EChartBox option={tsOption} height={320} empty={!data?.timeseries?.length} />
          </CardContent>
        </Card>

        <Card>
          <CardHeader title="Seasonality Profile" subtitle="1.0 = annual average unconstrained demand" />
          <CardContent>
            <EChartBox option={seasonOption} height={320} empty={!data?.seasonality?.length} />
          </CardContent>
        </Card>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <Card>
          <CardHeader title="Lifecycle Breakdown" subtitle="SKUs & volume by Lifecycle_Status" />
          <CardContent>
            <div className="space-y-2">
              {(data?.lifecycle_breakdown ?? []).map((lc) => (
                <div key={lc.Lifecycle_Status} className="flex items-center justify-between rounded border p-2.5 text-xs">
                  <div>
                    <div className="font-semibold">{lc.Lifecycle_Status}</div>
                    <div className="text-muted-foreground">{fmtNum(lc.sku_count)} SKUs</div>
                  </div>
                  <div className="text-right font-mono">
                    <div>Hist: {fmtCompact(lc.hist_units_unconstrained)}</div>
                    <div className="text-primary">Fcst: {fmtCompact(lc.forecast_p50)}</div>
                  </div>
                </div>
              ))}
            </div>
          </CardContent>
        </Card>

        <Card className="lg:col-span-2">
          <CardHeader title="Customer & Channel Drill-Down" subtitle="Click a customer to filter globally" />
          <CardContent>
            <div className="max-h-72 overflow-auto rounded border">
              <table className="w-full text-xs">
                <thead className="bg-muted sticky top-0">
                  <tr>
                    <th className="px-3 py-2 text-left font-semibold">Customer</th>
                    <th className="px-3 py-2 text-left font-semibold">Channel</th>
                    <th className="px-3 py-2 text-right font-semibold">Zero %</th>
                    <th className="px-3 py-2 text-right font-semibold">Hist Unconstrained</th>
                    <th className="px-3 py-2 text-right font-semibold">Forecast P50</th>
                  </tr>
                </thead>
                <tbody className="divide-y">
                  {(data?.customer_breakdown ?? []).map((c) => (
                    <tr key={`${c.Customer_Name}-${c.Sales_Channel}`} className="hover:bg-muted/40">
                      <td className="px-3 py-1.5">
                        <button
                          onClick={() => setFilter("customer", c.Customer_Name)}
                          className="font-medium text-primary hover:underline"
                        >
                          {c.Customer_Name}
                        </button>
                      </td>
                      <td className="px-3 py-1.5">{c.Sales_Channel}</td>
                      <td className="px-3 py-1.5 text-right font-mono">{fmtPct(c.zero_share_pct)}</td>
                      <td className="px-3 py-1.5 text-right font-mono">{fmtNum(c.hist_units_unconstrained)}</td>
                      <td className="px-3 py-1.5 text-right font-mono font-semibold">{fmtNum(c.forecast_p50)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </CardContent>
        </Card>
      </div>

      <Card>
        <CardHeader title="SKU × Region Explorer" subtitle="Click any SKU_ID to drill down globally" />
        <CardContent>
          <DataTable
            data={data?.drilldown_skus ?? []}
            columns={skuColumns}
            searchPlaceholder="Search SKU, description, customer, lifecycle..."
            maxHeight="400px"
          />
        </CardContent>
      </Card>
    </div>
  );
}