import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import type { ColumnDef } from "@tanstack/react-table";
import type { EChartsOption } from "echarts";
import { api } from "@/api/client";
import type { DataHealthIssue } from "@/api/types";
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
import { fmtNum } from "@/lib/utils";

const CAT_BADGE: Record<string, "danger" | "warning" | "info" | "default"> = {
  error: "danger",
  missing: "warning",
  format: "info",
  duplicate: "warning",
  master_data: "info",
  anomaly: "default",
};

export function DataHealthView() {
  const [fileFilter, setFileFilter] = useState("");
  const [catFilter, setCatFilter] = useState("");

  const { data, isLoading, error, refetch } = useQuery({
    queryKey: ["data-health", fileFilter, catFilter],
    queryFn: () => api.dataHealth(fileFilter || undefined, catFilter || undefined),
  });

  const catOption = useMemo<EChartsOption>(() => {
    const rows = [...(data?.issues_by_category ?? [])].reverse();
    return {
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
      grid: { left: 110, right: 24, top: 16, bottom: 24 },
      xAxis: { type: "value", axisLabel: { fontSize: 10 } },
      yAxis: { type: "category", data: rows.map((r) => r.category), axisLabel: { fontSize: 11 } },
      series: [
        {
          name: "Rows Affected",
          type: "bar",
          itemStyle: { color: "#f59e0b", borderRadius: [0, 3, 3, 0] },
          data: rows.map((r) => r.rows_affected),
        },
      ],
    };
  }, [data]);

  const fileOption = useMemo<EChartsOption>(() => {
    const rows = [...(data?.issues_by_file ?? [])].reverse();
    return {
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
      grid: { left: 155, right: 24, top: 16, bottom: 24 },
      xAxis: { type: "value", axisLabel: { fontSize: 10 } },
      yAxis: { type: "category", data: rows.map((r) => r.file), axisLabel: { fontSize: 11 } },
      series: [
        {
          name: "Rows Affected",
          type: "bar",
          itemStyle: { color: "#2563eb", borderRadius: [0, 3, 3, 0] },
          data: rows.map((r) => r.rows_affected),
        },
      ],
    };
  }, [data]);

  const columns = useMemo<ColumnDef<DataHealthIssue, any>[]>(
    () => [
      { accessorKey: "file", header: "File" },
      { accessorKey: "issue_type", header: "Issue Type" },
      {
        accessorKey: "category",
        header: "Category",
        cell: ({ row }) => (
          <Badge variant={CAT_BADGE[row.original.category] ?? "default"}>{row.original.category}</Badge>
        ),
      },
      {
        accessorKey: "rows_affected",
        header: "Rows Affected",
        cell: ({ getValue }) => <span className="font-mono">{fmtNum(getValue<number>())}</span>,
      },
      { accessorKey: "action", header: "Action Taken" },
      {
        accessorKey: "detail",
        header: "Detail",
        cell: ({ getValue }) => <span className="text-muted-foreground">{getValue<string>() || "—"}</span>,
      },
    ],
    []
  );

  if (isLoading) return <ViewSkeleton />;
  if (error) return <ErrorBanner message={(error as Error).message} onRetry={() => refetch()} />;

  const trainFile = data?.files?.["train.csv"];
  const baTrain = data?.before_after?.["train.csv"];
  const baMacro = data?.before_after?.["macro_indicators.csv"];

  const beforeAfterRows: Array<{ metric: string; before: string; after: string }> = [];
  if (baTrain) {
    beforeAfterRows.push({
      metric: "train.csv rows",
      before: fmtNum(baTrain.rows.before),
      after: fmtNum(baTrain.rows.after),
    });
    beforeAfterRows.push({
      metric: "Revenue mismatches",
      before: fmtNum(baTrain.revenue_mismatch_rows.before),
      after: fmtNum(baTrain.revenue_mismatch_rows.after),
    });
    beforeAfterRows.push({
      metric: "Non-positive prices",
      before: fmtNum(baTrain.price_nonpositive_rows.before),
      after: fmtNum(baTrain.price_nonpositive_rows.after),
    });
    for (const [k, v] of Object.entries(baTrain.distinct_values)) {
      beforeAfterRows.push({
        metric: `Distinct ${k}`,
        before: fmtNum(v.before),
        after: fmtNum(v.after),
      });
    }
    for (const [k, v] of Object.entries(baTrain.null_counts)) {
      beforeAfterRows.push({
        metric: `Null ${k}`,
        before: fmtNum(v.before),
        after: fmtNum(v.after),
      });
    }
  }
  if (baMacro) {
    for (const [k, v] of Object.entries(baMacro.null_counts)) {
      if (v.before > 0 || v.after > 0) {
        beforeAfterRows.push({
          metric: `Macro null: ${k}`,
          before: fmtNum(v.before),
          after: fmtNum(v.after),
        });
      }
    }
  }

  const totalIssueRows = (data?.issues ?? []).reduce((s, r) => s + r.rows_affected, 0);

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-lg font-bold tracking-tight">Data Health & Cleaning Audit</h1>
          <p className="text-xs text-muted-foreground">
            Stage 1 data quality issues by type and file, plus before vs after reconciliation
          </p>
        </div>
        <div className="flex flex-wrap gap-2 text-xs">
          <select
            value={fileFilter}
            onChange={(e) => setFileFilter(e.target.value)}
            className="h-8 rounded border bg-card px-2"
          >
            <option value="">All Files</option>
            {Object.keys(data?.files ?? {}).map((fn) => (
              <option key={fn} value={fn}>
                {fn}
              </option>
            ))}
          </select>
          <select
            value={catFilter}
            onChange={(e) => setCatFilter(e.target.value)}
            className="h-8 rounded border bg-card px-2"
          >
            <option value="">All Categories</option>
            {["error", "format", "missing", "duplicate", "master_data", "anomaly"].map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <KpiCard
          label="Train Rows (Before -> After)"
          value={fmtNum(trainFile?.rows_after)}
          sub={`Raw: ${fmtNum(trainFile?.rows_before)} | Quarantined: ${fmtNum(trainFile?.rows_quarantined)}`}
          badge={<Badge variant="success">Clean</Badge>}
        />
        <KpiCard
          label="Issue Instances Logged"
          value={fmtNum(totalIssueRows)}
          sub={`${data?.issues?.length ?? 0} distinct issue rules triggered`}
          badge={<Badge variant="warning">Audited</Badge>}
        />
        <KpiCard
          label="Revenue & Price Fixes"
          value={fmtNum(baTrain?.revenue_mismatch_rows?.before)}
          sub={`After: ${fmtNum(baTrain?.revenue_mismatch_rows?.after)} mismatches | ${fmtNum(baTrain?.price_nonpositive_rows?.before)} zero/bad prices fixed`}
          badge={<Badge variant="info">Rebuilt</Badge>}
        />
        <KpiCard
          label="Zero vs Missing Units"
          value={fmtNum(baTrain?.zero_unit_rows_kept)}
          sub={`Explicit zero orders kept | ${fmtNum(baTrain?.null_counts?.Units_Sold?.after)} missing kept NaN`}
          badge={<Badge>Rule 3</Badge>}
        />
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Card>
          <CardHeader title="Issues by Category" subtitle="Total rows affected per cleaning category" />
          <CardContent>
            <EChartBox option={catOption} height={260} empty={!data?.issues_by_category?.length} />
          </CardContent>
        </Card>

        <Card>
          <CardHeader title="Issues by Source File" subtitle="Total rows affected per raw CSV" />
          <CardContent>
            <EChartBox option={fileOption} height={260} empty={!data?.issues_by_file?.length} />
          </CardContent>
        </Card>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <Card className="lg:col-span-1">
          <CardHeader title="Before vs After Cleaning" subtitle="train.csv & macro_indicators.csv" />
          <CardContent>
            <div className="max-h-[420px] overflow-auto rounded border">
              <table className="w-full text-xs">
                <thead className="bg-muted sticky top-0">
                  <tr>
                    <th className="px-3 py-2 text-left font-semibold">Metric</th>
                    <th className="px-3 py-2 text-right font-semibold">Before</th>
                    <th className="px-3 py-2 text-right font-semibold">After</th>
                  </tr>
                </thead>
                <tbody className="divide-y">
                  {beforeAfterRows.map((r) => (
                    <tr key={r.metric} className="hover:bg-muted/40">
                      <td className="px-3 py-1.5 font-medium">{r.metric}</td>
                      <td className="px-3 py-1.5 text-right font-mono text-muted-foreground">{r.before}</td>
                      <td className="px-3 py-1.5 text-right font-mono font-semibold">{r.after}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </CardContent>
        </Card>

        <Card className="lg:col-span-2">
          <CardHeader title="Data Quality Issue Register" subtitle="Every logged transformation from data_quality_report.json" />
          <CardContent>
            <DataTable
              data={data?.issues ?? []}
              columns={columns}
              searchPlaceholder="Search issue type, file, action..."
              maxHeight="420px"
            />
          </CardContent>
        </Card>
      </div>
    </div>
  );
}