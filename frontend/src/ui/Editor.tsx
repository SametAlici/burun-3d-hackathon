// Düzenleme ekranı — organizasyonun "Araçlar" sayfasıyla aynı düzen (docs/ARAYUZ.md).
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { exportZip } from "../lib/exporter";
import { subScalar, writeToGeometry, type HeadData } from "../lib/head";
import {
  applyTools, buildRig, changeList, displacementMm, formatValue, measuredEffect, TOOLS, zeroValues,
  type ToolDef, type ToolValues, type ViewId,
} from "../lib/nose";
import { computeMeasurements, findExtraAnchors, type Measurements } from "../lib/measure";
import { makePafta } from "../lib/pafta";
import { VIEWS, viewPose } from "../lib/views";
import HeadCanvas, { animateTo, newCamState, type Look } from "./HeadCanvas";
import MeasureOverlay from "./Measurements";

const fmtNum = (v: number, unit: string) => `${unit === "°" ? Math.round(v) : v.toFixed(1).replace(".", ",")} ${unit}`;

function MeasureTable({ before, after }: { before: Measurements; after: Measurements }) {
  const rows: [string, keyof Omit<Measurements, "points">, string][] = [
    ["Nazofrontal açı", "nasofrontal", "°"],
    ["Nazolabial açı", "nasolabial", "°"],
    ["Uç projeksiyonu", "tipProjection", "mm"],
    ["Burun uzunluğu", "length", "mm"],
    ["Kanat tabanı genişliği", "alarWidth", "mm"],
  ];
  return (
    <table className="w-full text-sm">
      <thead>
        <tr className="label text-left">
          <th className="font-normal py-1">Ölçüm</th><th className="font-normal text-right">Öncesi</th>
          <th className="font-normal text-right">Sonrası</th><th className="font-normal text-right">Fark</th>
        </tr>
      </thead>
      <tbody className="tabular-nums">
        {rows.map(([label, key, unit]) => {
          const d = after[key] - before[key];
          return (
            <tr key={key} className="border-t border-line">
              <td className="py-1">{label}</td>
              <td className="text-right">{fmtNum(before[key], unit)}</td>
              <td className="text-right font-semibold">{fmtNum(after[key], unit)}</td>
              <td className={`text-right ${Math.abs(d) > 0.05 ? "text-teal-dark font-semibold" : "text-slate-400"}`}>
                {Math.abs(d) > 0.05 ? (d > 0 ? "+" : "−") + fmtNum(Math.abs(d), unit) : "—"}
              </td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

export interface EditorProps {
  head: HeadData;
  timing?: { totalMs: number } | null;
  warnings?: string[];
  onNew: () => void;
}

type CompareMode = "side" | "curtain";

// 0 mm gri → 1,5 mm teal → 3+ mm turuncu
function diffColor(mm: number, out: number[]) {
  const stops: [number, [number, number, number]][] = [
    [0, [0.9, 0.92, 0.93]], [0.15, [0.85, 0.9, 0.91]], [1.5, [0.23, 0.48, 0.53]], [3, [0.93, 0.55, 0.2]], [5, [0.8, 0.2, 0.15]],
  ];
  let i = 0;
  while (i < stops.length - 2 && mm > stops[i + 1][0]) i++;
  const [a, ca] = stops[i], [b, cb] = stops[i + 1];
  const t = Math.max(0, Math.min(1, (mm - a) / (b - a)));
  out[0] = ca[0] + (cb[0] - ca[0]) * t; out[1] = ca[1] + (cb[1] - ca[1]) * t; out[2] = ca[2] + (cb[2] - ca[2]) * t;
}

function Slider({ def, value, active, onFocusTool, onChange, onCommit }: {
  def: ToolDef; value: number; active: boolean;
  onFocusTool: (d: ToolDef) => void; onChange: (v: number) => void; onCommit: () => void;
}) {
  const fill = ((value - def.min) / (def.max - def.min)) * 100;
  return (
    <label className={`block rounded-xl px-2.5 py-2 transition ${active ? "bg-teal-light/70" : "hover:bg-mist"}`} title={def.hint}>
      <div className="flex items-baseline justify-between gap-2">
        <span className="label leading-tight">{def.label}</span>
        <span className="font-semibold tabular-nums text-[17px] text-ink whitespace-nowrap">{formatValue(value, def.unit)}</span>
      </div>
      <input
        aria-label={def.label}
        className="slider mt-1"
        type="range"
        min={def.min}
        max={def.max}
        step={def.step}
        value={value}
        style={{ ["--fill" as string]: `${fill}%` }}
        onPointerDown={() => onFocusTool(def)}
        onFocus={() => onFocusTool(def)}
        onChange={(e) => onChange(Number(e.target.value))}
        onPointerUp={onCommit}
        onKeyUp={onCommit}
        onDoubleClick={() => { onChange(0); onCommit(); }}
      />
      <div className="flex justify-between font-mono text-[10px] text-slate-400 -mt-0.5">
        <span>{formatValue(def.min, def.unit)}</span>
        <span>{formatValue(def.max, def.unit)}</span>
      </div>
    </label>
  );
}

export default function Editor({ head, timing, warnings = [], onNew }: EditorProps) {
  const rig = useMemo(() => buildRig(head.base, head.noseMask), [head]);
  const before = useMemo(() => head.geometry.clone(), [head]);
  const after = useMemo(() => head.geometry.clone(), [head]);
  const diffMat = useMemo(() => new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.7, metalness: 0 }), []);
  const hasMap = !!(head.material as THREE.MeshStandardMaterial).map;
  const [look, setLook] = useState<Look>(hasMap ? "photo" : "studio");
  const photoMat = useMemo(() => {
    const src = head.material as THREE.MeshStandardMaterial;
    if (!src.map) return head.material;
    const m = src.clone();
    m.emissive = new THREE.Color(1, 1, 1);
    m.emissiveMap = src.map;
    m.emissiveIntensity = 0.78;
    m.roughness = 1;
    m.metalness = 0;
    return m;
  }, [head]);
  const baseMat = look === "photo" ? photoMat : head.material;
  const extraAnchors = useMemo(() => findExtraAnchors(head.base, rig.anchors), [head, rig]);
  const mBefore = useMemo(() => computeMeasurements(head.base, rig.anchors, extraAnchors), [head, rig, extraAnchors]);

  const [values, setValues] = useState<ToolValues>(zeroValues);
  const afterPos = useMemo(() => applyTools(rig, values), [rig, values]);
  const mAfter = useMemo(() => computeMeasurements(afterPos, rig.anchors, extraAnchors), [afterPos, rig, extraAnchors]);
  const [showMeasure, setShowMeasure] = useState(false);
  const [past, setPast] = useState<ToolValues[]>([]);
  const [future, setFuture] = useState<ToolValues[]>([]);
  const committed = useRef<ToolValues>(zeroValues());
  const [activeTool, setActiveTool] = useState<string | null>(null);
  const [view, setView] = useState<ViewId>("right45");
  const [mode, setMode] = useState<CompareMode>("side");
  const [curtain, setCurtain] = useState(50);
  const [showDiff, setShowDiff] = useState(false);
  const [busy, setBusy] = useState<string | null>(null);

  const cam = useRef(newCamState(viewPose("right45", head.base, rig.anchors)));

  // Deformasyonu uygula
  useEffect(() => {
    const p = afterPos;
    writeToGeometry(head, after, p);
    if (showDiff) {
      const d = subScalar(head, displacementMm(rig, p));
      const n = head.vmap.length;
      let attr = after.getAttribute("color") as THREE.BufferAttribute | undefined;
      if (!attr || attr.count !== n) {
        attr = new THREE.BufferAttribute(new Float32Array(n * 3), 3);
        after.setAttribute("color", attr);
      }
      const arr = attr.array as Float32Array;
      const c = [0, 0, 0];
      for (let i = 0; i < n; i++) {
        diffColor(d[head.vmap[i]], c);
        arr[3 * i] = c[0]; arr[3 * i + 1] = c[1]; arr[3 * i + 2] = c[2];
      }
      attr.needsUpdate = true;
    } else if (head.geometry.getAttribute("color")) {
      // demo kafanın ten renklerini geri yükle
      after.setAttribute("color", (head.geometry.getAttribute("color") as THREE.BufferAttribute).clone());
    }
  }, [afterPos, rig, head, after, showDiff]);

  const selectView = useCallback((v: ViewId) => {
    setView(v);
    animateTo(cam.current, viewPose(v, head.base, rig.anchors));
  }, [head, rig]);

  const focusTool = (d: ToolDef) => {
    setActiveTool(d.id);
    if (d.view !== view) selectView(d.view);
  };

  const commit = () => {
    const prev = committed.current;
    if (TOOLS.every((t) => prev[t.id] === values[t.id])) return;
    setPast((p) => [...p.slice(-49), prev]);
    setFuture([]);
    committed.current = { ...values };
  };
  const undo = () => {
    if (!past.length) return;
    const prev = past[past.length - 1];
    setPast(past.slice(0, -1));
    setFuture((f) => [committed.current, ...f]);
    committed.current = prev;
    setValues(prev);
  };
  const redo = () => {
    if (!future.length) return;
    const next = future[0];
    setFuture(future.slice(1));
    setPast((p) => [...p, committed.current]);
    committed.current = next;
    setValues(next);
  };
  const reset = () => {
    setPast((p) => [...p, committed.current]);
    setFuture([]);
    committed.current = zeroValues();
    setValues(zeroValues());
  };

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "z") { e.preventDefault(); e.shiftKey ? redo() : undo(); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  const changes = changeList(values);
  const active = activeTool ? TOOLS.find((t) => t.id === activeTool) : null;
  const measured = active && active.kind !== "symmetry" ? measuredEffect(rig, active.id, values[active.id]) : null;
  const afterMat = showDiff ? diffMat : baseMat;

  const doExport = async () => {
    setBusy("Dışa aktarılıyor…");
    try {
      await exportZip(head, before, after, values, { kaynak: head.source, job_id: head.resp?.job_id ?? null,
        sure_sn: timing ? Number((timing.totalMs / 1000).toFixed(1)) : null });
    } finally { setBusy(null); }
  };
  const doPafta = async (fmt: "png" | "pdf") => {
    setBusy("Pafta hazırlanıyor…");
    try { await makePafta({ head, before, after, rig, values, material: baseMat, look }, fmt); } finally { setBusy(null); }
  };

  const onCurtainDrag = (e: React.PointerEvent<HTMLDivElement>) => {
    const box = (e.currentTarget.parentElement as HTMLElement).getBoundingClientRect();
    const move = (ev: PointerEvent) => setCurtain(Math.max(2, Math.min(98, ((ev.clientX - box.left) / box.width) * 100)));
    const up = () => { window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up); };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
    e.preventDefault();
  };

  const basic = TOOLS.filter((t) => t.basic);
  const extra = TOOLS.filter((t) => !t.basic);
  const renderSlider = (t: ToolDef) => (
    <Slider key={t.id} def={t} value={values[t.id]} active={activeTool === t.id} onFocusTool={focusTool}
      onChange={(v) => setValues((s) => ({ ...s, [t.id]: v }))} onCommit={commit} />
  );

  return (
    <div className="min-h-full flex flex-col">
      <header className="px-5 lg:px-10 pt-6 pb-4 flex flex-col lg:flex-row lg:items-end gap-4 justify-between">
        <div>
          <div className="flex items-center gap-3 font-mono text-[12px] text-teal">
            <span>02</span><span className="h-px w-8 bg-teal/50" /><span className="text-slate-500">Düzenleme araçları</span>
          </div>
          <h1 className="mt-2 text-3xl lg:text-[40px] font-extrabold tracking-tight leading-[1.05]">
            Kaydırıcıyı oynat,<br />burun <span className="text-teal">değişsin</span>.
          </h1>
        </div>
        <div className="flex flex-wrap items-center gap-2 lg:justify-end">
          {timing && (
            <span className="pill !bg-teal-light !border-teal/30 !text-teal-dark">
              Yüklemeden modele: {(timing.totalMs / 1000).toFixed(1).replace(".", ",")} sn
            </span>
          )}
          <span className="pill">{head.source === "demo" ? "Demo kafa" : `İş ${head.resp?.job_id ?? ""} · ${head.resp?.mode_used === "full" ? "tam kalite" : "hızlı mod"}`}</span>
          <button onClick={onNew} className="pill hover:border-teal hover:text-teal">Yeni fotoğraflar</button>
        </div>
      </header>

      <main className="flex-1 px-5 lg:px-10 pb-8 grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        {/* Görünümler — yükseklik ekrana sabit, panel uzasa da tuval orantısı bozulmaz */}
        <section className="lg:col-span-7 card overflow-hidden flex flex-col h-[62vh] min-h-[360px] lg:h-[calc(100vh-170px)] lg:sticky lg:top-4">
          <div className="relative flex-1 min-h-0">
            {mode === "side" ? (
              <div className="absolute inset-0 grid grid-cols-2">
                <div className="relative border-r border-line">
                  <HeadCanvas id="before" geometry={before} material={baseMat} cam={cam} look={look}
                    overlay={showMeasure ? <MeasureOverlay m={mBefore} color="#64748b" /> : null} />
                  <span className="pill absolute top-3 left-3">öncesi</span>
                </div>
                <div className="relative">
                  <HeadCanvas id="after" geometry={after} material={afterMat} cam={cam} look={look}
                    overlay={showMeasure ? <MeasureOverlay m={mAfter} /> : null} />
                  <span className="pill absolute top-3 left-3 !text-teal-dark !border-teal/40">sonrası</span>
                </div>
              </div>
            ) : (
              <div className="absolute inset-0">
                <div className="absolute inset-0"><HeadCanvas id="after" geometry={after} material={afterMat} cam={cam} look={look}
                    overlay={showMeasure ? <MeasureOverlay m={mAfter} /> : null} /></div>
                <div className="absolute inset-0" style={{ clipPath: `inset(0 ${100 - curtain}% 0 0)` }}>
                  <HeadCanvas id="before" geometry={before} material={baseMat} cam={cam} look={look}
                    overlay={showMeasure ? <MeasureOverlay m={mBefore} color="#64748b" /> : null} />
                </div>
                <div className="absolute top-0 bottom-0 w-8 -ml-4 cursor-ew-resize flex justify-center z-10"
                  style={{ left: `${curtain}%` }} onPointerDown={onCurtainDrag} role="slider" aria-label="Perde"
                  aria-valuenow={Math.round(curtain)}>
                  <div className="w-0.5 h-full bg-teal" />
                  <div className="absolute top-1/2 -translate-y-1/2 w-8 h-8 rounded-full bg-white border-2 border-teal shadow flex items-center justify-center text-teal text-xs">⇆</div>
                </div>
                <span className="pill absolute top-3 left-3">öncesi</span>
                <span className="pill absolute top-3 right-3 !text-teal-dark !border-teal/40">sonrası</span>
              </div>
            )}
          </div>
          <div className="border-t border-line px-4 py-2.5 flex flex-wrap items-center gap-2 justify-between">
            <div className="flex gap-1 bg-mist rounded-full p-1">
              {(["side", "curtain"] as CompareMode[]).map((m) => (
                <button key={m} onClick={() => setMode(m)}
                  className={`px-3 py-1 rounded-full text-sm ${mode === m ? "bg-teal text-white" : "text-slate-600"}`}>
                  {m === "side" ? "Yan yana" : "Perde"}
                </button>
              ))}
            </div>
            {hasMap && (
              <div className="flex gap-1 bg-mist rounded-full p-1" title="Fotoğraf: doku fotoğraftaki gibi; Stüdyo: 3D ışık">
                {(["photo", "studio"] as Look[]).map((l) => (
                  <button key={l} onClick={() => setLook(l)}
                    className={`px-3 py-1 rounded-full text-sm ${look === l ? "bg-teal text-white" : "text-slate-600"}`}>
                    {l === "photo" ? "Fotoğraf" : "Stüdyo"}
                  </button>
                ))}
              </div>
            )}
            <label className="flex items-center gap-2 text-sm text-slate-600 cursor-pointer">
              <input type="checkbox" checked={showMeasure} onChange={(e) => setShowMeasure(e.target.checked)} className="accent-teal" />
              Ölçüm çizgileri
            </label>
            <label className="flex items-center gap-2 text-sm text-slate-600 cursor-pointer">
              <input type="checkbox" checked={showDiff} onChange={(e) => setShowDiff(e.target.checked)} className="accent-teal" />
              Fark haritası (mm)
              {showDiff && (
                <span className="ml-1 h-2 w-28 rounded-full" style={{ background: "linear-gradient(90deg,#e6eaec,#3b7a86 45%,#ed8c33 70%,#cc3326)" }} />
              )}
              {showDiff && <span className="font-mono text-[10px] text-slate-400">0 → 5 mm</span>}
            </label>
          </div>
        </section>

        {/* Panel */}
        <aside className="lg:col-span-5 card p-4 lg:p-5 flex flex-col gap-4">
          <div className="flex flex-col gap-2">
            <span className="label">Referans görünüm</span>
            <div className="grid grid-cols-3 sm:grid-cols-6 gap-1 bg-mist rounded-2xl p-1">
              {VIEWS.map((v) => (
                <button key={v.id} onClick={() => selectView(v.id)} aria-pressed={view === v.id}
                  className={`px-2 py-1.5 rounded-xl text-sm font-medium transition ${view === v.id ? "bg-teal text-white shadow-sm" : "text-slate-600 hover:text-ink"}`}>
                  {v.short}
                </button>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-2 gap-x-2 gap-y-1">{basic.map(renderSlider)}</div>

          <details className="group border-t border-line pt-3" open>
            <summary className="label cursor-pointer select-none list-none flex items-center justify-between">
              <span>6 ek araç</span><span className="text-slate-400 group-open:rotate-180 transition">▾</span>
            </summary>
            <div className="grid grid-cols-2 gap-x-2 gap-y-1 mt-2">{extra.map(renderSlider)}</div>
          </details>

          <div className="border-t border-line pt-3 text-sm">
            {changes.length === 0 ? (
              <p className="font-semibold">Başlangıç: kişinin kendi burnu. Öncesi ve sonrası aynı.</p>
            ) : (
              <p className="font-semibold leading-relaxed">
                {changes.map((c) => `${c.label} ${formatValue(c.value, c.unit)}`).join(" · ")}
              </p>
            )}
            {active && (
              <p className="text-slate-500 mt-1">
                {active.hint}
                {measured !== null && (
                  <span className="font-mono text-[11px] ml-1 text-teal-dark">
                    (modelde ölçülen: {formatValue(measured, active.unit)})
                  </span>
                )}
              </p>
            )}
          </div>

          {showMeasure && (
            <div className="border-t border-line pt-3">
              <span className="label">Ölçümler (modelden) · NF nazofrontal · NL nazolabial · U uzunluk · UP uç projeksiyonu · KT kanat tabanı</span>
              <div className="mt-1"><MeasureTable before={mBefore} after={mAfter} /></div>
            </div>
          )}

          <div className="flex flex-wrap gap-2 mt-auto">
            <button onClick={undo} disabled={!past.length} className="pill disabled:opacity-40">↶ Geri al</button>
            <button onClick={redo} disabled={!future.length} className="pill disabled:opacity-40">↷ İleri al</button>
            <button onClick={reset} className="pill">Sıfırla</button>
            <div className="flex-1" />
            <button onClick={() => doPafta("png")} className="pill">Pafta PNG</button>
            <button onClick={() => doPafta("pdf")} className="pill">Pafta PDF</button>
            <button onClick={doExport} className="px-4 py-1.5 rounded-full bg-teal text-white text-sm font-semibold hover:bg-teal-dark">
              Dışa aktar (GLB + JSON)
            </button>
          </div>
          {busy && <p className="text-sm text-teal-dark">{busy}</p>}
          {warnings.length > 0 && (
            <details className="text-xs text-amber-700">
              <summary className="cursor-pointer">{warnings.length} fotoğraf uyarısı</summary>
              <ul className="list-disc ml-4 mt-1 space-y-0.5">{warnings.map((w, i) => <li key={i}>{w}</li>)}</ul>
            </details>
          )}
        </aside>
      </main>
    </div>
  );
}
