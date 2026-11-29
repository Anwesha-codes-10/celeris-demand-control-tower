import { useEffect, useRef } from "react";
import * as echarts from "echarts";
import type { EChartsOption } from "echarts";
import { EmptyState } from "@/components/ui/primitives";

interface EChartBoxProps {
  option: EChartsOption;
  height?: number;
  empty?: boolean;
  emptyMessage?: string;
}

export function EChartBox({
  option,
  height = 340,
  empty = false,
  emptyMessage = "No chart data for the selected filters.",
}: EChartBoxProps) {
  const ref = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<echarts.ECharts | null>(null);

  useEffect(() => {
    if (empty || !ref.current) return;
    const isDark = document.documentElement.classList.contains("dark");
    const chart = echarts.init(ref.current, isDark ? "dark" : undefined);
    chartRef.current = chart;

    const ro = new ResizeObserver(() => {
      chart.resize();
    });
    ro.observe(ref.current);

    return () => {
      ro.disconnect();
      chart.dispose();
      chartRef.current = null;
    };
  }, [empty]);

  useEffect(() => {
    if (!empty && chartRef.current) {
      chartRef.current.setOption(
        {
          backgroundColor: "transparent",
          ...option,
        },
        { notMerge: true }
      );
    }
  }, [option, empty]);

  if (empty) return <EmptyState message={emptyMessage} />;
  return <div ref={ref} style={{ height }} className="w-full" />;
}