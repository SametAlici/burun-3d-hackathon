import { lazy, Suspense, useEffect, useState } from "react";
import LandingPage from "./ui/LandingPage";

const Studio = lazy(() => import("./Studio"));
const isStudioLocation = () => window.location.hash === "#/studio" || window.location.pathname.replace(/\/$/, "") === "/studio" || new URLSearchParams(window.location.search).has("job");

export default function App() {
  const [studio, setStudio] = useState(isStudioLocation);
  useEffect(() => {
    const sync = () => setStudio(isStudioLocation());
    window.addEventListener("popstate", sync);
    window.addEventListener("hashchange", sync);
    return () => {
      window.removeEventListener("popstate", sync);
      window.removeEventListener("hashchange", sync);
    };
  }, []);
  const navigate = (path: string) => {
    window.history.pushState({}, "", path);
    setStudio(isStudioLocation());
    window.scrollTo(0, 0);
  };
  if (!studio) return <LandingPage onStudio={() => navigate("/#/studio")} />;
  return (
    <div className="studio-page">
      <div className="studio-navigation">
        <a href="/" onClick={event => {
          if (event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
          event.preventDefault(); navigate("/");
        }}>← Anasayfa</a>
        <span>Burun 3D <span aria-hidden="true">/</span> Simülasyon Stüdyosu</span>
      </div>
      <div className="studio-content">
        <Suspense fallback={<div className="studio-loading" role="status">Stüdyo hazırlanıyor…</div>}><Studio /></Suspense>
      </div>
    </div>
  );
}
