import { useEffect, useState } from "react";
import { getApiBase, type ReconResponse } from "./lib/api";
import { demoHead, loadServerHead, type HeadData } from "./lib/head";
import Editor from "./ui/Editor";
import UploadScreen from "./ui/UploadScreen";

type Screen =
  | { kind: "upload" }
  | { kind: "loading"; label: string }
  | { kind: "editor"; head: HeadData; totalMs: number | null; warnings: string[] }
  | { kind: "error"; message: string };

export default function Studio({ initialDemo = false }: { initialDemo?: boolean }) {
  const [screen, setScreen] = useState<Screen>({ kind: "upload" });
  const [demoRequest, setDemoRequest] = useState(() => initialDemo && !new URLSearchParams(window.location.search).has("job") ? 1 : 0);
  useEffect(() => {
    if (!demoRequest) return;
    const controller = new AbortController();
    let loaded: HeadData | undefined;
    setScreen({ kind: "loading", label: "Örnek heykel hazırlanıyor…" });
    void demoHead(controller.signal).then(head => {
      if (controller.signal.aborted) { head.geometry.dispose(); head.material.dispose(); return; }
      loaded = head;
      setScreen({ kind: "editor", head, totalMs: null, warnings: [] });
    }).catch(() => {
      if (!controller.signal.aborted) setScreen({ kind: "error", message: "Örnek heykel yüklenemedi. Lütfen yeniden deneyin." });
    });
    return () => { controller.abort(); loaded?.geometry.dispose(); loaded?.material.dispose(); };
  }, [demoRequest]);

  const onResult = async (resp: ReconResponse, apiBase: string, elapsedMs: number) => {
    const t0 = performance.now();
    setScreen({ kind: "loading", label: "3D model yükleniyor…" });
    try {
      const head = await loadServerHead(apiBase, resp);
      // F18: yüklemeden düzenlenebilir modele kadar geçen toplam süre (sunucu + indirme + hazırlık)
      const totalMs = elapsedMs + (performance.now() - t0);
      setScreen({ kind: "editor", head, totalMs, warnings: resp.warnings ?? [] });
    } catch (e) {
      setScreen({ kind: "error", message: `Model yüklenemedi: ${(e as Error).message}` });
    }
  };

  // Adresle doğrudan bir sonucu aç: ?job=<12 hane>&api=<sunucu> (api yoksa kayıtlı/aynı adres)
  useEffect(() => {
    const q = new URLSearchParams(window.location.search);
    const job = q.get("job");
    if (!job || !/^[0-9a-f]{12}$/.test(job)) return;
    const base = (q.get("api") ?? getApiBase()).replace(/\/+$/, "");
    const files = `/files/${job}`;
    (async () => {
      let meta: { timings?: Record<string, number>; warnings?: string[]; mode_used?: "full" | "fast"; errors_px?: Record<string, number> } = {};
      try { meta = await (await fetch(`${base}${files}/meta.json`)).json(); } catch { /* meta yoksa da açılır */ }
      const resp: ReconResponse = {
        job_id: job, mode_used: meta.mode_used ?? "fast", glb_url: `${files}/head.glb`, regions_url: `${files}/regions.json`,
        vmap_url: `${files}/vmap.json`, timings: meta.timings ?? {}, warnings: meta.warnings ?? [], errors_px: meta.errors_px ?? {},
      };
      await onResult(resp, base, (meta.timings?.total ?? 0) * 1000);
    })();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const onDemo = () => setDemoRequest(value => value + 1);

  if (screen.kind === "upload") return <UploadScreen onResult={onResult} onDemo={onDemo} />;
  if (screen.kind === "editor")
    return (
      <Editor head={screen.head} timing={screen.totalMs ? { totalMs: screen.totalMs } : null}
        warnings={screen.warnings} onNew={() => setScreen({ kind: "upload" })} />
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
          <button className="pill" onClick={() => setScreen({ kind: "upload" })}>Geri dön</button>
        </>
      )}
    </div>
  );
}
