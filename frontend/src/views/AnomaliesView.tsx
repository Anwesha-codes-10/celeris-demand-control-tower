import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import type { ColumnDef } from "@tanstack/react-table";
import type { EChartsOption } from "echarts";
import { api } from "@/api/client";
import type { AnomalyRecord } from "@/api/types";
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
import { fmtCompact, fmtNum } from "@/lib/utils";

type AnomalyClass = "Error" | "Real event" | "Structural / master data" | "Stockout" | "Other";

const CLASS_ORDER: AnomalyClass[] = ["Error", "Real event", "Structural / master data", "Stockout", "Other"];

const CLASS_COLOR: Record<AnomalyClass, string> = {
  Error: "#ef4444",
  "Real event": "#2563eb",
  "Structural / master data": "#f59e0b",
  Stockout: "#8b5cf6",
  Other: "#64748b",
};

const CLASS_BADGE: Record<AnomalyClass, "danger" | "info" | "warning" | "default"> = {
  Error: "danger",
  "Real event": "info",
  "Structural / master data": "warning",
  Stockout: "default",
  Other: "default",
};

function classify(type: string): AnomalyClass {
  const t = (type ?? "").toUpperCase();
  if (t.startsWith("ERROR")) return "Error";
  if (t.startsWith("REAL")) return "Real event";
  if (t.includes("STOCKOUT")) return "Stockout";
  if (
    t.startsWith("STRUCT") ||
    t.startsWith("CYCLE") ||
    t.startsWith("CUSTOMER") ||
    t.startsWith("LOST") ||
    t.startsWith("MASTER")
  ) {
    return "Structural / master data";
  }
  return "Other";
}

const DEFAULT_ACTIONS = ["fixed", "excluded", "modelled", "kept"];

export function AnomaliesView() {
  const { filters, meta } = useFilters();
  const [anomalyType, setAnomalyType] = useState("");
  const [action, setAction] = useState("");
  const [limit, setLimit] = useState(250);

  const { data, isLoading, error, refetch } = useQuery({
    queryKey: ["anomalies", filters, anomalyType, action, limit],
    queryFn: () =>
      api.anomalies(filters, {
        anomalyType: anomalyType || undefined,
        action: action || undefined,
        limit,
      }),
  });

  const actionOptions = useMemo(() => {
    const set = new Set<string>(DEFAULT_ACTIONS);
    for (const a of data?.counts_by_action ?? []) set.add(a.action);
    return Array.from(set);
  }, [data?.counts_by_action]);

  const typeOptions = useMemo(() => {
    const set = new Set<string>(meta?.anomaly_types ?? []);
    for (const t of data?.counts_by_type ?? []) set.add(t.type);
    return Array.from(set).sort();
  }, [meta?.anomaly_types, data?.counts_by_type]);

  const typeTotals = useMemo(() => {
    const m = new Map<string, { count: number; net: number }>();
    for (const r of data?.counts_by_type ?? []) {
      const cur = m.get(r.type) ?? { count: 0, net: 0 };
      cur.count += r.count;
      cur.net += r.net_units_delta ?? 0;
      m.set(r.type, cur);
    }
    return Array.from(m.entries())
      .map(([type, v]) => ({ type, ...v }))
      .sort((a, b) => b.count - a.count);
  }, [data?.counts_by_type]);

  // markers grouped by month and class (for scatter points on the time series)
  const markersByDate = useMemo(() => {
    const m = new Map<string, Map<AnomalyClass, number>>();
    for (const r of data?.markers ?? []) {
      const cls = classify(r.type);
      const inner = m.get(r.date) ?? new Map<AnomalyClass, number>();
      inner.set(cls, (inner.get(cls) ?? 0) + 1);
      m.set(r.date, inner);
    }
    return m;
  }, [data?.markers]);

  const timelineOption = useMemo<EChartsOption>(() => {
    const tl = data?.timeline ?? [];
    if (!tl.length) return {};
    const dates = tl.map((d) => d.date);
    const uncByDate = new Map(tl.map((d) => [d.date, d.units_unconstrained]));

    const scatterSeries = CLASS_ORDER.map((cls) => {
      const pts: Array<[string, number, number]> = [];
      markersByDate.forEach((inner, date) => {
        const c = inner.get(cls);
        if (c) pts.push([date, uncByDate.get(date) ?? 0, c]);
      });
      return {
        name: `${cls} flags`,
        type: "scatter" as const,
        symbolSize: (v: number[]) => Math.min(8 + (v[2] ?? 1) * 3, 26),
        itemStyle: { color: CLASS_COLOR[cls], opacity: 0.85 },
        data: pts,
        z: 5,
      };
    }).filter((s) => s.data.length > 0);

    return {
      tooltip: {
        trigger: "axis",
        formatter: (params: any) => {
          const items = Array.isArray(params) ? params : [params];
          const idx = items[0]?.dataIndex ?? 0;
          const pt = tl[idx];
          if (!pt) return "";
          const lines = [`<strong>${pt.date}</strong>`];
          lines.push(`Units sold: ${fmtNum(pt.units_sold)}`);
          lines.push(`Unconstrained: ${fmtNum(pt.units_unconstrained)}`);
          lines.push(`Anomaly rows: ${fmtNum(pt.anomaly_count)} | Stockout rows: ${fmtNum(pt.stockout_count)}`);
          const inner = markersByDate.get(pt.date);
          if (inner) {
            inner.forEach((c, cls) => lines.push(`<span style="color:${CLASS_COLOR[cls]}">●</span> ${cls}: ${c} (top flags)`));
          }
          return lines.join("<br/>");
        },
      },
      legend: { top: 0, textStyle: { fontSize: 11 } },
      grid: { left: 62, right: 50, top: 42, bottom: 58 },
      dataZoom: [{ type: "inside" }, { type: "slider", height: 16, bottom: 6 }],
      xAxis: { type: "category", data: dates, axisLabel: { fontSize: 10 } },
      yAxis: [
        { type: "value", name: "Units", axisLabel: { fontSize: 10, formatter: (v: number) => fmtCompact(v) } },
        { type: "value", name: "Flagged rows", splitLine: { show: false }, axisLabel: { fontSize: 10 } },
      ],
      series: [
        {
          name: "Anomaly rows",
          type: "bar",
          yAxisIndex: 1,
          itemStyle: { color: "rgba(245, 158, 11, 0.28)" },
          data: tl.map((d) => d.anomaly_count),
        },
        {
          name: "Units sold",
          type: "line",
          showSymbol: false,
          lineStyle: { width: 1.5, color: "#94a3b8", type: "dashed" },
          data: tl.map((d) => d.units_sold),
        },
        {
          name: "Unconstrained",
          type: "line",
          showSymbol: false,
          lineStyle: { width: 2.2, color: "#0f172a" },
          itemStyle: { color: "#0f172a" },
          data: tl.map((d) => d.units_unconstrained),
        },
        ...scatterSeries,
      ],
    } as EChartsOption;
  }, [data?.timeline, markersByDate]);

  const typeOption = useMemo<EChartsOption>(() => {
    const rows = [...typeTotals].reverse();
    return {
      tooltip: {
        trigger: "axis",
        axisPointer: { type: "shadow" },
        formatter: (params: any) => {
          const p = Array.isArray(params) ? params[0] : params;
          const row = rows[p?.dataIndex ?? 0];
          if (!row) return "";
          return `<strong>${row.type}</strong><br/>${fmtNum(row.count)} records<br/>Net units change: ${fmtNum(row.net)}`;
        },
      },
      grid: { left: 150, right: 24, top: 12, bottom: 24 },
      xAxis: { type: "value", axisLabel: { fontSize: 10 } },
      yAxis: { type: "category", data: rows.map((r) => r.type), axisLabel: { fontSize: 10 } },
      series: [
        {
          type: "bar",
          data: rows.map((r) => ({
            value: r.count,
            itemStyle: { color: CLASS_COLOR[classify(r.type)], borderRadius: [0, 3, 3, 0] },
          })),
        },
      ],
    } as EChartsOption;
  }, [typeTotals]);

  const columns = useMemo<ColumnDef<AnomalyRecord, any>[]>(
    () => [
      { accessorKey: "date", header: "Month", cell: ({ getValue }) => <span className="font-mono">{getValue<string>()}</span> },
      { accessorKey: "SKU_ID", header: "SKU", cell: ({ getValue }) => <span className="font-mono font-semibold">{getValue<string>()}</span> },
      { accessorKey: "Region", header: "Region" },
      { accessorKey: "Customer_Name", header: "Customer" },
      {
        accessorKey: "type",
        header: "Type",
        cell: ({ row }) => <Badge variant={CLASS_BADGE[classify(row.original.type)]}>{row.original.type}</Badge>,
      },
      {
        accessorKey: "reason",
        header: "Reason",
        cell: ({ getValue }) => (
          <span className="block max-w-[420px] truncate text-muted-foreground" title={getValue<string>()}>
            {getValue<string>()}
          </span>
        ),
      },
      {
        accessorKey: "action",
        header: "Action",
        cell: ({ getValue }) => {
          const a = (getValue<string>() ?? "").toLowerCase();
          const v = a === "fixed" ? "success" : a === "excluded" ? "danger" : a === "modelled" ? "info" : "default";
          return <Badge variant={v}>{a || "—"}</Badge>;
        },
      },
      {
        accessorKey: "units_before",
        header: "Units Before",
        cell: ({ getValue }) => <span className="font-mono">{fmtNum(getValue<number | null>())}</span>,
      },
      {
        accessorKey: "units_after",
        header: "Units After",
        cell: ({ getValue }) => <span className="font-mono font-semibold">{fmtNum(getValue<number | null>())}</span>,
      },
    ],
    []
  );

  if (isLoading) return <ViewSkeleton />;
  if (error) return <ErrorBanner message={(error as Error).message} onRetry={() => refetch()} />;

  const fixedCount = (data?.counts_by_action ?? [])
    .filter((a) => a.action.toLowerCase() === "fixed")
    .reduce((s, a) => s + a.count, 0);
  const realCount = typeTotals.filter((t) => classify(t.type) === "Real event").reduce((s, t) => s + t.count, 0);
  const stockoutRows = (data?.timeline ?? []).reduce((s, t) => s + (t.stockout_count ?? 0), 0);
  const netDelta = typeTotals.reduce((s, t) => s + t.net, 0);

  const selectClass = "h-8 rounded border bg-card px-2 text-xs";

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-lg font-bold tracking-tight">Anomaly Monitor</h1>
          <p className="text-xs text-muted-foreground">
            Flagged points on the history timeline, separating data errors (fixed) from real events (modelled or kept)
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <select value={anomalyType} onChange={(e) => setAnomalyType(e.target.value)} className={selectClass}>
            <option value="">All types</option>
            {typeOptions.map((t) => (
              <option key={t} value={t}>
                {t}
              </option>
            ))}
          </select>
          <select value={action} onChange={(e) => setAction(e.target.value)} className={selectClass}>
            <option value="">All actions</option>
            {actionOptions.map((a) => (
              <option key={a} value={a}>
                {a}
              </option>
            ))}
          </select>
          <select value={limit} onChange={(e) => setLimit(Number(e.target.value))} className={selectClass}>
            {[250, 500, 1000, 2000].map((n) => (
              <option key={n} value={n}>
                Show {n} rows
              </option>
            ))}
          </select>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <KpiCard label="Flagged Records" value={fmtNum(data?.total)} sub="Matching filters and date range" badge={<Badge variant="warning">Register</Badge>} />
        <KpiCard label="Errors Fixed" value={fmtNum(fixedCount)} sub="Action = fixed" badge={<Badge variant="success">Cleaned</Badge>} />
        <KpiCard label="Real Events" value={fmtNum(realCount)} sub="One-offs, early buying, holidays, disruptions" badge={<Badge variant="info">Kept / modelled</Badge>} />
        <KpiCard
          label="Stockout Rows"
          value={fmtNum(stockoutRows)}
          sub={`Net unit change from adjustments: ${fmtNum(netDelta)}`}
          badge={<Badge>Unconstrained</Badge>}
        />
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <Card className="lg:col-span-2">
          <CardHeader
            title="Flagged Points on the Demand Timeline"
            subtitle="Dots mark months with the largest flagged adjustments (size = number flagged); bars = flagged rows per month"
          />
          <CardContent>
            <EChartBox option={timelineOption} height={360} empty={!data?.timeline?.length} />
            <div className="mt-2 flex flex-wrap gap-2 text-[11px] text-muted-foreground">
              {CLASS_ORDER.map((c) => (
                <span key={c} className="inline-flex items-center gap-1">
                  <span className="inline-block h-2 w-2 rounded-full" style={{ background: CLASS_COLOR[c] }} />
                  {c}
                </span>
              ))}
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader title="Flags by Type" subtitle="Colour = error, real event or structural" />
          <CardContent>
            <EChartBox option={typeOption} height={360} empty={!typeTotals.length} />
          </CardContent>
        </Card>
      </div>

      <Card>
        <CardHeader
          title="Anomaly Register"
          subtitle={`Showing ${fmtNum(data?.records?.length ?? 0)} of ${fmtNum(data?.total ?? 0)} records (newest first, largest change first)`}
        />
        <CardContent>
          <DataTable
            data={data?.records ?? []}
            columns={columns}
            searchPlaceholder="Search SKU, customer, type, reason..."
            maxHeight="460px"
          />
        </CardContent>
      </Card>
    </div>
  );
}
