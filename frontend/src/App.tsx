import { lazy, Suspense, useEffect, useState } from "react";
import LandingPage from "./ui/LandingPage";
import "./ui/studio.css";

const Studio = lazy(() => import("./Studio"));
const isStudioLocation = () =>
  window.location.hash === "#/studio" ||
  window.location.pathname.replace(/\/$/, "") === "/studio" ||
  new URLSearchParams(window.location.search).has("job");

export default function App() {
  const [studio, setStudio] = useState(isStudioLocation);
  const [ambientMotion, setAmbientMotion] = useState(
    () => !window.matchMedia("(prefers-reduced-motion: reduce)").matches,
  );
  useEffect(() => {
    const preference = window.matchMedia("(prefers-reduced-motion: reduce)");
    const sync = () => setAmbientMotion(!preference.matches);
    preference.addEventListener("change", sync);
    return () => preference.removeEventListener("change", sync);
  }, []);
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
  const goHome = (event: React.MouseEvent<HTMLAnchorElement>) => {
    if (event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    navigate("/");
  };
  if (!studio) return <LandingPage onStudio={(demo = false) => navigate(demo ? "/?demo=1#/studio" : "/#/studio")} />;
  return (
    <div className={`studio-page ${ambientMotion ? "studio-motion" : "studio-still"}`}>
      <div className="studio-atmosphere" aria-hidden="true"><i /><i /><i /><span /></div>
      <header className="studio-navigation">
        <a className="studio-logo" href="/" onClick={goHome} aria-label="Burun 3D anasayfa">
          <svg width="31" height="36" viewBox="0 0 31 36" fill="none" aria-hidden="true">
            <path
              d="M18 3C10 3 6 8 7 16l-4 6 6 2c0 7 4 9 11 9M18 3c7 0 11 5 10 13-1 7-6 9-6 17M15 10c-1 7-1 10-4 14h7"
              stroke="currentColor"
              strokeWidth="1.5"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </svg>
          <span className="studio-brand">burun<sup>3D</sup></span>
        </a>
        <span className="studio-workspace">Simülasyon Stüdyosu</span>
        <div className="studio-header-actions">
          <div id="studio-person-selector" />
          <a className="studio-home-button" href="/" onClick={goHome}>
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true">
              <path d="m10 5-7 7 7 7M3 12h18" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
            Anasayfa
          </a>
          <button
            className="ambient-toggle"
            onClick={() => setAmbientMotion((value) => !value)}
            aria-pressed={ambientMotion}
            aria-label="Arka plan hareketi"
          >
            <svg width="13" height="13" viewBox="0 0 16 16" aria-hidden="true">
              {ambientMotion ? (
                <path d="M5 3v10m6-10v10" stroke="currentColor" strokeWidth="1.5" />
              ) : (
                <path d="m5 3 8 5-8 5Z" fill="currentColor" />
              )}
            </svg>
            Arka plan hareketi
          </button>
          <div id="studio-editor-actions" />
        </div>
      </header>
      <div className="studio-content">
        <Suspense fallback={<div className="studio-loading" role="status">Stüdyo hazırlanıyor…</div>}>
          <Studio initialDemo={new URLSearchParams(window.location.search).get("demo") === "1"} />
        </Suspense>
      </div>
    </div>
  );
}
