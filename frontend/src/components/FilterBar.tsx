import { Filter, RotateCcw } from "lucide-react";
import { useFilters } from "@/hooks/useFilters";
import { Badge } from "@/components/ui/primitives";

export function FilterBar() {
  const {
    filters,
    setFilter,
    resetFilters,
    meta,
    metaLoading,
    availableSkus,
    availableCustomers,
    activeFilterCount,
  } = useFilters();

  const selectClass =
    "h-8 w-full rounded border bg-background px-2 text-xs text-foreground focus:outline-none focus:ring-1 focus:ring-primary";

  return (
    <div className="border-b bg-card/90 px-4 py-2.5 backdrop-blur">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
        <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-muted-foreground">
          <Filter className="h-3.5 w-3.5 text-primary" />
          <span>Global Control Tower Filters</span>
          {activeFilterCount > 0 && <Badge variant="info">{activeFilterCount} active</Badge>}
        </div>
        {activeFilterCount > 0 && (
          <button
            onClick={resetFilters}
            className="inline-flex items-center gap-1 rounded border px-2 py-1 text-xs font-medium hover:bg-muted"
          >
            <RotateCcw className="h-3 w-3" />
            Reset all
          </button>
        )}
      </div>

      <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-7">
        <div>
          <label className="block text-[10px] font-medium text-muted-foreground mb-0.5">Product Family</label>
          <select
            className={selectClass}
            value={filters.family}
            disabled={metaLoading}
            onChange={(e) => setFilter("family", e.target.value)}
          >
            <option value="">All Families ({meta?.families.length ?? "—"})</option>
            {meta?.families.map((fam) => (
              <option key={fam} value={fam}>
                {fam}
              </option>
            ))}
          </select>
        </div>

        <div>
          <label className="block text-[10px] font-medium text-muted-foreground mb-0.5">SKU</label>
          <select
            className={selectClass}
            value={filters.sku}
            disabled={metaLoading}
            onChange={(e) => setFilter("sku", e.target.value)}
          >
            <option value="">All SKUs ({availableSkus.length})</option>
            {availableSkus.map((s) => (
              <option key={s.SKU_ID} value={s.SKU_ID}>
                {s.SKU_ID} — {s.SKU_Description.slice(0, 26)}
              </option>
            ))}
          </select>
        </div>

        <div>
          <label className="block text-[10px] font-medium text-muted-foreground mb-0.5">Region</label>
          <select
            className={selectClass}
            value={filters.region}
            disabled={metaLoading}
            onChange={(e) => setFilter("region", e.target.value)}
          >
            <option value="">All Regions</option>
            {meta?.regions.map((r) => (
              <option key={r} value={r}>
                {r}
              </option>
            ))}
          </select>
        </div>

        <div>
          <label className="block text-[10px] font-medium text-muted-foreground mb-0.5">Sales Channel</label>
          <select
            className={selectClass}
            value={filters.channel}
            disabled={metaLoading}
            onChange={(e) => setFilter("channel", e.target.value)}
          >
            <option value="">All Channels</option>
            {meta?.channels.map((ch) => (
              <option key={ch} value={ch}>
                {ch}
              </option>
            ))}
          </select>
        </div>

        <div>
          <label className="block text-[10px] font-medium text-muted-foreground mb-0.5">Customer</label>
          <select
            className={selectClass}
            value={filters.customer}
            disabled={metaLoading}
            onChange={(e) => setFilter("customer", e.target.value)}
          >
            <option value="">All Customers ({availableCustomers.length})</option>
            {availableCustomers.map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>
        </div>

        <div>
          <label className="block text-[10px] font-medium text-muted-foreground mb-0.5">Start Month</label>
          <input
            type="month"
            className={selectClass}
            min={meta?.date_range.min_date}
            max={meta?.date_range.max_date}
            value={filters.startDate}
            onChange={(e) => setFilter("startDate", e.target.value)}
          />
        </div>

        <div>
          <label className="block text-[10px] font-medium text-muted-foreground mb-0.5">End Month</label>
          <input
            type="month"
            className={selectClass}
            min={meta?.date_range.min_date}
            max={meta?.date_range.max_date}
            value={filters.endDate}
            onChange={(e) => setFilter("endDate", e.target.value)}
          />
        </div>
      </div>
    </div>
  );
}