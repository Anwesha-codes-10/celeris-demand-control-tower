import { useEffect, useState } from "react";
import { Layout, type ViewId } from "@/components/Layout";
import { OverviewView } from "@/views/OverviewView";
import { DataHealthView } from "@/views/DataHealthView";
import { ExplorerView } from "@/views/ExplorerView";
import { AnomaliesView } from "@/views/AnomaliesView";
import { ForecastAccuracyView } from "@/views/ForecastAccuracyView";

const VIEW_IDS: ViewId[] = ["overview", "data-health", "explorer", "anomalies", "forecast"];

function viewFromHash(): ViewId {
  const h = window.location.hash.replace("#", "") as ViewId;
  return VIEW_IDS.includes(h) ? h : "overview";
}

export default function App() {
  const [view, setView] = useState<ViewId>(viewFromHash);

  useEffect(() => {
    const onHash = () => setView(viewFromHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  const select = (v: ViewId) => {
    window.location.hash = v;
    setView(v);
  };

  return (
    <Layout activeView={view} onSelectView={select}>
      {view === "overview" && <OverviewView />}
      {view === "data-health" && <DataHealthView />}
      {view === "explorer" && <ExplorerView />}
      {view === "anomalies" && <AnomaliesView />}
      {view === "forecast" && <ForecastAccuracyView />}
    </Layout>
  );
}
