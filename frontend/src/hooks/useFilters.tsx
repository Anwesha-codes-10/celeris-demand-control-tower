import React, { createContext, useContext, useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "@/api/client";
import type { FilterState, MetaFiltersResponse, SkuMeta } from "@/api/types";

const DEFAULT_FILTERS: FilterState = {
  family: "",
  sku: "",
  region: "",
  channel: "",
  customer: "",
  startDate: "",
  endDate: "",
};

interface FilterContextValue {
  filters: FilterState;
  setFilter: <K extends keyof FilterState>(key: K, value: FilterState[K]) => void;
  resetFilters: () => void;
  meta: MetaFiltersResponse | undefined;
  metaLoading: boolean;
  metaError: Error | null;
  availableSkus: SkuMeta[];
  availableCustomers: string[];
  activeFilterCount: number;
}

const FilterContext = createContext<FilterContextValue | null>(null);

export function FilterProvider({ children }: { children: React.ReactNode }) {
  const [filters, setFilters] = useState<FilterState>(DEFAULT_FILTERS);

  const {
    data: meta,
    isLoading: metaLoading,
    error: metaError,
  } = useQuery({
    queryKey: ["meta-filters"],
    queryFn: api.metaFilters,
    staleTime: Infinity,
  });

  // Cascading SKU options based on selected Family and Region
  const availableSkus = useMemo(() => {
    if (!meta?.skus) return [];
    return meta.skus.filter((s) => {
      if (filters.family && s.Product_Family !== filters.family) return false;
      if (filters.region && s.regions && !s.regions.includes(filters.region)) return false;
      return true;
    });
  }, [meta, filters.family, filters.region]);

  // Cascading Customer options based on selected Family and Region
  const availableCustomers = useMemo(() => {
    if (!meta) return [];
    if (!meta.customer_links?.length) return meta.customers;
    const set = new Set<string>();
    for (const link of meta.customer_links) {
      if (filters.family && link.Product_Family !== filters.family) continue;
      if (filters.region && link.Region !== filters.region) continue;
      if (filters.channel && link.Sales_Channel !== filters.channel) continue;
      set.add(link.Customer_Name);
    }
    return Array.from(set).sort();
  }, [meta, filters.family, filters.region, filters.channel]);

  const setFilter = <K extends keyof FilterState>(key: K, value: FilterState[K]) => {
    setFilters((prev) => {
      const next = { ...prev, [key]: value };
      if ((key === "family" || key === "region") && meta?.skus) {
        const skuOk = meta.skus.some(
          (s) =>
            s.SKU_ID === next.sku &&
            (!next.family || s.Product_Family === next.family) &&
            (!next.region || !s.regions || s.regions.includes(next.region))
        );
        if (next.sku && !skuOk) next.sku = "";
      }
      if ((key === "family" || key === "region" || key === "channel") && meta?.customer_links?.length) {
        const custOk = meta.customer_links.some(
          (l) =>
            l.Customer_Name === next.customer &&
            (!next.family || l.Product_Family === next.family) &&
            (!next.region || l.Region === next.region) &&
            (!next.channel || l.Sales_Channel === next.channel)
        );
        if (next.customer && !custOk) next.customer = "";
      }
      return next;
    });
  };

  const resetFilters = () => setFilters(DEFAULT_FILTERS);

  const activeFilterCount = useMemo(
    () => Object.values(filters).filter((v) => v !== "").length,
    [filters]
  );

  return (
    <FilterContext.Provider
      value={{
        filters,
        setFilter,
        resetFilters,
        meta,
        metaLoading,
        metaError: metaError as Error | null,
        availableSkus,
        availableCustomers,
        activeFilterCount,
      }}
    >
      {children}
    </FilterContext.Provider>
  );
}

export function useFilters(): FilterContextValue {
  const ctx = useContext(FilterContext);
  if (!ctx) throw new Error("useFilters must be used inside FilterProvider");
  return ctx;
}