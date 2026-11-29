import React, { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Compass,
  Menu,
  Moon,
  ShieldCheck,
  Sun,
  TrendingUp,
  X,
} from "lucide-react";
import { api } from "@/api/client";
import { FilterBar } from "@/components/FilterBar";
import { Badge } from "@/components/ui/primitives";
import { cn } from "@/lib/utils";

export type ViewId = "overview" | "data-health" | "explorer" | "anomalies" | "forecast";

interface NavItem {
  id: ViewId;
  label: string;
  section: "Both" | "Training data" | "Prediction";
  icon: React.ComponentType<{ className?: string }>;
}

const NAV_ITEMS: NavItem[] = [
  { id: "overview", label: "Executive Overview", section: "Both", icon: BarChart3 },
  { id: "data-health", label: "Data Health", section: "Training data", icon: ShieldCheck },
  { id: "explorer", label: "Demand Explorer", section: "Training data", icon: Compass },
  { id: "anomalies", label: "Anomaly Monitor", section: "Training data", icon: AlertTriangle },
  { id: "forecast", label: "Forecast & Accuracy", section: "Prediction", icon: TrendingUp },
];

export function Layout({
  activeView,
  onSelectView,
  children,
}: {
  activeView: ViewId;
  onSelectView: (v: ViewId) => void;
  children: React.ReactNode;
}) {
  const [dark, setDark] = useState(false);
  const [mobileNav, setMobileNav] = useState(false);

  const { data: health } = useQuery({
    queryKey: ["api-health"],
    queryFn: api.health,
    retry: 1,
  });

  const toggleTheme = () => {
    const next = !dark;
    setDark(next);
    document.documentElement.classList.toggle("dark", next);
  };

  const sections: Array<{ title: string; filter: NavItem["section"] }> = [
    { title: "Control Tower", filter: "Both" },
    { title: "Training data (2019–2026)", filter: "Training data" },
    { title: "Prediction (2026–2028)", filter: "Prediction" },
  ];

  const navContent = (
    <div className="flex h-full flex-col justify-between p-3">
      <div className="space-y-5">
        <div className="px-2 pt-1">
          <div className="text-xs font-bold uppercase tracking-widest text-primary">Celeris Automobili</div>
          <div className="text-sm font-semibold">Demand Control Tower</div>
        </div>

        {sections.map((sec) => (
          <div key={sec.title} className="space-y-1">
            <div className="px-2 text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
              {sec.title}
            </div>
            {NAV_ITEMS.filter((n) => n.section === sec.filter).map((item) => {
              const Icon = item.icon;
              const active = activeView === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => {
                    onSelectView(item.id);
                    setMobileNav(false);
                  }}
                  className={cn(
                    "flex w-full items-center gap-2.5 rounded-md px-2.5 py-2 text-left text-xs font-medium transition-colors",
                    active ? "bg-primary text-primary-foreground" : "text-foreground/80 hover:bg-muted"
                  )}
                >
                  <Icon className="h-4 w-4 shrink-0" />
                  <span>{item.label}</span>
                </button>
              );
            })}
          </div>
        ))}
      </div>

      <div className="border-t pt-3 space-y-2 px-1">
        <div className="flex items-center justify-between text-xs">
          <span className="flex items-center gap-1.5 text-muted-foreground">
            <Activity className="h-3.5 w-3.5" />
            API Status
          </span>
          <Badge variant={health?.status === "ok" ? "success" : "warning"}>
            {health?.status === "ok" ? "Online" : "Connecting"}
          </Badge>
        </div>
        <button
          onClick={toggleTheme}
          className="flex w-full items-center justify-between rounded-md border px-2.5 py-1.5 text-xs font-medium hover:bg-muted"
        >
          <span>{dark ? "Dark Mode" : "Light Mode"}</span>
          {dark ? <Moon className="h-3.5 w-3.5" /> : <Sun className="h-3.5 w-3.5" />}
        </button>
      </div>
    </div>
  );

  return (
    <div className="flex min-h-screen bg-background text-foreground">
      {/* Desktop Sidebar */}
      <aside className="hidden w-60 shrink-0 border-r bg-card md:block">{navContent}</aside>

      {/* Mobile Drawer */}
      {mobileNav && (
        <div className="fixed inset-0 z-50 flex md:hidden">
          <div className="w-64 border-r bg-card shadow-xl">{navContent}</div>
          <div className="flex-1 bg-black/40" onClick={() => setMobileNav(false)} />
        </div>
      )}

      {/* Main Content */}
      <div className="flex flex-1 flex-col min-w-0">
        <header className="flex items-center justify-between border-b bg-card px-4 py-2.5 md:hidden">
          <span className="text-sm font-semibold">Celeris Control Tower</span>
          <button onClick={() => setMobileNav(!mobileNav)} className="rounded border p-1.5">
            {mobileNav ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
          </button>
        </header>

        <FilterBar />

        <main className="flex-1 p-4 lg:p-6 max-w-[1600px] w-full mx-auto">{children}</main>
      </div>
    </div>
  );
}