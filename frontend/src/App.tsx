import { useState } from "react";
import type { ReconResponse } from "./lib/api";
import { demoHead, loadServerHead, type HeadData } from "./lib/head";
import Editor from "./ui/Editor";
import UploadScreen from "./ui/UploadScreen";

type Screen =
  | { kind: "upload" }
  | { kind: "loading"; label: string }
  | { kind: "editor"; head: HeadData; totalMs: number | null; warnings: string[] }
  | { kind: "error"; message: string };

export default function App() {
  const [screen, setScreen] = useState<Screen>({ kind: "upload" });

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

  const onDemo = () => {
    setScreen({ kind: "loading", label: "Demo kafa hazırlanıyor…" });
    setTimeout(() => setScreen({ kind: "editor", head: demoHead(), totalMs: null, warnings: [] }), 30);
  };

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
