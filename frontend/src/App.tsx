import { useCallback, useEffect, useState } from "react";
import { getApiBase, type ReconResponse } from "./lib/api";
import {
  demoHead,
  loadRecentPersons,
  loadServerHead,
  removeRecentPerson,
  renameRecentPerson,
  saveRecentPersons,
  upsertRecentPerson,
  type HeadData,
  type RecentPerson,
} from "./lib/head";
import Editor from "./ui/Editor";
import UploadScreen from "./ui/UploadScreen";

type Screen =
  | { kind: "upload" }
  | { kind: "loading"; label: string }
  | { kind: "editor"; head: HeadData; totalMs: number | null; warnings: string[] }
  | { kind: "error"; message: string };

function syncJobUrl(jobId: string, apiBase: string) {
  try {
    const url = new URL(window.location.href);
    url.searchParams.set("job", jobId);
    const cleanBase = apiBase.trim().replace(/\/+$/, "");
    if (cleanBase) url.searchParams.set("api", cleanBase);
    else url.searchParams.delete("api");
    window.history.replaceState(null, "", `${url.pathname}${url.search}${url.hash}`);
  } catch {
    /* tarayıcı geçmişi kısıtlıysa yok say */
  }
}

function clearJobUrl() {
  try {
    const url = new URL(window.location.href);
    if (!url.searchParams.has("job") && !url.searchParams.has("api")) return;
    url.searchParams.delete("job");
    url.searchParams.delete("api");
    window.history.replaceState(null, "", `${url.pathname}${url.search}${url.hash}`);
  } catch {
    /* yok say */
  }
}

export default function App() {
  const [screen, setScreen] = useState<Screen>({ kind: "upload" });
  const [recentPersons, setRecentPersons] = useState<RecentPerson[]>(() => loadRecentPersons());

  const onResult = useCallback(async (resp: ReconResponse, apiBase: string, elapsedMs: number) => {
    const t0 = performance.now();
    setScreen({ kind: "loading", label: "3D model yükleniyor…" });
    try {
      const head = await loadServerHead(apiBase, resp);
      // F18: yüklemeden düzenlenebilir modele kadar geçen toplam süre (sunucu + indirme + hazırlık)
      const totalMs = elapsedMs + (performance.now() - t0);
      if (resp.job_id) {
        setRecentPersons((prev) => {
          const next = upsertRecentPerson(prev, { jobId: resp.job_id, apiBase });
          saveRecentPersons(next);
          return next;
        });
        syncJobUrl(resp.job_id, apiBase);
      }
      setScreen({ kind: "editor", head, totalMs, warnings: resp.warnings ?? [] });
    } catch (e) {
      setScreen({ kind: "error", message: `Model yüklenemedi: ${(e as Error).message}` });
    }
  }, []);

  /** Kayıtlı veya URL ile verilen işi mevcut ?job=&api= akışıyla yükler. */
  const loadJob = useCallback(async (jobId: string, apiBase?: string) => {
    const base = (apiBase ?? getApiBase()).replace(/\/+$/, "");
    const files = `/files/${jobId}`;
    setScreen({ kind: "loading", label: "3D model yükleniyor…" });
    let meta: {
      timings?: Record<string, number>;
      warnings?: string[];
      mode_used?: "full" | "fast";
      errors_px?: Record<string, number>;
    } = {};
    try {
      const r = await fetch(`${base}${files}/meta.json`);
      if (r.ok) meta = await r.json();
    } catch {
      /* meta yoksa da açılır */
    }
    const resp: ReconResponse = {
      job_id: jobId,
      mode_used: meta.mode_used ?? "fast",
      glb_url: `${files}/head.glb`,
      regions_url: `${files}/regions.json`,
      vmap_url: `${files}/vmap.json`,
      timings: meta.timings ?? {},
      warnings: meta.warnings ?? [],
      errors_px: meta.errors_px ?? {},
    };
    await onResult(resp, base, (meta.timings?.total ?? 0) * 1000);
  }, [onResult]);

  // Adresle doğrudan bir sonucu aç: ?job=<12 hane>&api=<sunucu> (api yoksa kayıtlı/aynı adres)
  useEffect(() => {
    const q = new URLSearchParams(window.location.search);
    const job = q.get("job");
    if (!job || !/^[0-9a-f]{12}$/.test(job)) return;
    const base = q.get("api") ?? undefined;
    void loadJob(job, base);
  }, [loadJob]);

  const onSelectPerson = useCallback((person: RecentPerson) => {
    void loadJob(person.jobId, person.apiBase);
  }, [loadJob]);

  const onRenamePerson = useCallback((jobId: string, label: string) => {
    setRecentPersons((prev) => {
      const next = renameRecentPerson(prev, jobId, label);
      saveRecentPersons(next);
      return next;
    });
  }, []);

  const onRemovePerson = useCallback((jobId: string) => {
    setRecentPersons((prev) => {
      const next = removeRecentPerson(prev, jobId);
      saveRecentPersons(next);
      return next;
    });
  }, []);

  const onDemo = () => {
    clearJobUrl();
    setScreen({ kind: "loading", label: "Demo kafa hazırlanıyor…" });
    setTimeout(() => setScreen({ kind: "editor", head: demoHead(), totalMs: null, warnings: [] }), 30);
  };

  const onNew = () => {
    clearJobUrl();
    setScreen({ kind: "upload" });
  };

  if (screen.kind === "upload")
    return (
      <UploadScreen
        onResult={onResult}
        onDemo={onDemo}
        recentPersons={recentPersons}
        onSelectPerson={onSelectPerson}
        onRenamePerson={onRenamePerson}
        onRemovePerson={onRemovePerson}
      />
    );
  if (screen.kind === "editor")
    return (
      <Editor
        key={screen.head.resp?.job_id ?? screen.head.source}
        head={screen.head}
        timing={screen.totalMs ? { totalMs: screen.totalMs } : null}
        warnings={screen.warnings}
        onNew={onNew}
        recentPersons={recentPersons}
        onSelectPerson={onSelectPerson}
        onRenamePerson={onRenamePerson}
        onRemovePerson={onRemovePerson}
      />
    );
  return (
    <div className="h-full flex flex-col items-center justify-center gap-4 p-6 text-center">
      {screen.kind === "loading" ? (
        <>
          <div className="h-1.5 w-56 rounded-full bg-line overflow-hidden">
            <div className="h-full w-1/3 bg-teal rounded-full animate-pulse" />
          </div>
          <p className="text-slate-600">{screen.label}</p>
        </>
      ) : (
        <>
          <p className="text-red-700 font-semibold">{screen.message}</p>
          <button className="pill" onClick={onNew}>Geri dön</button>
        </>
      )}
    </div>
  );
}
