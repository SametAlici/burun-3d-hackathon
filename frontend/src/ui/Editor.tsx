// Düzenleme ekranı — organizasyonun "Araçlar" sayfasıyla aynı düzen (docs/ARAYUZ.md).
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { createPortal } from "react-dom";

import "./workbench.css";
import { exportZip } from "../lib/exporter";
import { subScalar, writeToGeometry, type HeadData } from "../lib/head";
import {
  applyTools, buildRig, displacementMm, formatValue, measuredEffect, TOOLS, zeroValues,
  type ToolDef, type ToolValues, type ViewId,
} from "../lib/nose";
import { computeMeasurements, findExtraAnchors, type Measurements } from "../lib/measure";
import { makePafta } from "../lib/pafta";
import { frameHeadPose, VIEWS, viewPose } from "../lib/views";
import HeadCanvas, { animateTo, newCamState, type CameraInteraction, type Look } from "./HeadCanvas";
import MeasureOverlay from "./Measurements";
import ResizableDrawer from "./ResizableDrawer";
import useViewerFullscreen from "./useViewerFullscreen";
import NoseTemplateCatalog from "./NoseTemplateCatalog";
import { NOSE_TEMPLATES, type NoseTemplate } from "./noseTemplates";

const fmtNum = (v: number, unit: string) => `${v.toFixed(1).replace(".", ",")} ${unit}`;

function MeasureCards({ before, after }: { before: Measurements; after: Measurements }) {
  const rows: [string, keyof Omit<Measurements, "points">, string][] = [
    ["Nazofrontal açı", "nasofrontal", "°"],
    ["Nazolabial açı", "nasolabial", "°"],
    ["Uç projeksiyonu", "tipProjection", "mm"],
    ["Burun uzunluğu", "length", "mm"],
    ["Kanat tabanı genişliği", "alarWidth", "mm"],
  ];
  return (
    <div className="measurement-grid">
        {rows.map(([label, key, unit]) => {
          const d = after[key] - before[key];
          return (
            <article className="measurement-card" key={key} aria-label={label}>
              <h2>{label}</h2>
              <dl>
                <div><dt>Öncesi</dt><dd>{fmtNum(before[key], unit)}</dd></div>
                <div><dt>Sonrası</dt><dd className="measurement-after">{fmtNum(after[key], unit)}</dd></div>
                <div><dt>Fark</dt><dd className={Math.abs(d) > 0.05 ? "measurement-change" : ""}>{Math.abs(d) > 0.05 ? (d > 0 ? "+" : "−") + fmtNum(Math.abs(d), unit) : "—"}</dd></div>
              </dl>
            </article>
          );
        })}
    </div>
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
    <label className="tool-slider block rounded-xl px-2.5 py-2" data-active={active} title={`${def.label}: ${def.hint} Aralık: ${formatValue(def.min, def.unit)} – ${formatValue(def.max, def.unit)}.`}>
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
  const valuesRef = useRef(values);
  valuesRef.current = values;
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

  const poseForView = useCallback((next: ViewId) => {
    const pose = viewPose(next, head.base, rig.anchors);
    if (next !== "bottom") {
      return frameHeadPose(pose, head.geometry, head.source === "demo" ? 1.35 : 1.2);
    }
    return pose;
  }, [head, rig]);
  const cam = useRef(newCamState(poseForView("right45")));
  const [tab, setTab] = useState<"bridge" | "tip" | "wings" | "all" | "measurements">("bridge");
  const [drawerOpen, setDrawerOpen] = useState(true);
  const [interaction, setInteraction] = useState<CameraInteraction>("rotate");
  const viewer = useRef<HTMLElement>(null);
  const { fullscreen, toggleFullscreen, fullscreenTrigger } = useViewerFullscreen(viewer);
  const [catalogOpen, setCatalogOpen] = useState(false);
  const [selectedTemplateId, setSelectedTemplateId] = useState<string | null>(null);
  const selectedTemplate = NOSE_TEMPLATES.find(template => template.id === selectedTemplateId);
  const selectTemplate = (template: NoseTemplate) => {
    // UI seçimi. Model uygulaması bu noktaya ayrıca bağlanacak.
    setSelectedTemplateId(template.id);
  };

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
    animateTo(cam.current, poseForView(v));
  }, [poseForView]);

  const focusTool = (d: ToolDef) => {
    setActiveTool(d.id);
    if (d.view !== view) selectView(d.view);
  };

  const commit = () => {
    const prev = committed.current;
    const snapshot = valuesRef.current;
    if (TOOLS.every((t) => prev[t.id] === snapshot[t.id])) return;
    setPast((p) => [...p.slice(-49), prev]);
    setFuture([]);
    committed.current = { ...snapshot };
  };
  const undo = () => {
    if (!past.length) return;
    const current = committed.current;
    const prev = past[past.length - 1];
    setPast(past.slice(0, -1));
    setFuture((f) => [current, ...f]);
    committed.current = prev;
    setValues(prev);
  };
  const redo = () => {
    if (!future.length) return;
    const current = committed.current;
    const next = future[0];
    setFuture(future.slice(1));
    setPast((p) => [...p, current]);
    committed.current = next;
    setValues(next);
  };
  const reset = () => {
    const current = committed.current;
    setPast((p) => [...p, current]);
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
    try { await makePafta({ head, before, after, rig, values }, fmt); } finally { setBusy(null); }
  };

  const groups = {
    bridge: { label: "Burun sırtı", ids: ["hump", "dorsumWidth", "radix"] },
    tip: { label: "Burun ucu", ids: ["tipProjection", "tipRotation", "tipWidth"] },
    wings: { label: "Kanatlar", ids: ["alarBase", "alarFlare", "columella"] },
  };
  const renderSlider = (tool: ToolDef) => <Slider key={tool.id} def={tool} value={values[tool.id]} active={activeTool === tool.id}
    onFocusTool={focusTool} onChange={value => { const next = { ...valuesRef.current, [tool.id]: value }; valuesRef.current = next; setValues(next); }} onCommit={commit} />;
  const visibleTools = tab === "all" ? TOOLS : tab === "measurements" ? [] : TOOLS.filter(tool => groups[tab].ids.includes(tool.id));
  const selectTab = (next: typeof tab) => { setTab(next); setDrawerOpen(true); };
  const actionsHost = document.getElementById("studio-editor-actions");
  const exportActions = <details className="workbench-export"><summary>Dışa aktar <span aria-hidden="true">↗</span></summary><div>
    <button onClick={doExport} disabled={!!busy}>3D model + JSON</button><button onClick={() => doPafta("png")} disabled={!!busy}>Pafta PNG</button><button onClick={() => doPafta("pdf")} disabled={!!busy}>Pafta PDF</button>
  </div></details>;
  const updateCurtain = (event: React.PointerEvent<HTMLDivElement>) => {
    const bounds = event.currentTarget.parentElement!.getBoundingClientRect();
    setCurtain(Math.max(0, Math.min(100, (event.clientX - bounds.left) / bounds.width * 100)));
  };
  return <main className="workbench" aria-label="Simülasyon düzenleyicisi">
    <h1 className="sr-only">Simülasyon Stüdyosu — model düzenleme</h1>
    {actionsHost ? createPortal(exportActions, actionsHost) : <div className="workbench-export-fallback">{exportActions}</div>}
    <section ref={viewer} className={`workbench-viewer${fullscreen ? " is-fullscreen" : ""}`} aria-label="3D karşılaştırma alanı">
      <div className="workbench-cameras" role="group" aria-label="Referans görünüm">{VIEWS.map(item => <button key={item.id} aria-pressed={view === item.id} onClick={() => selectView(item.id)}>{item.short}</button>)}</div>
      <div className="workbench-view-tools">
        <div role="group" aria-label="Kamera hareketi" className="workbench-interaction">
          <button aria-label="Kamerayı döndür" aria-pressed={interaction === "rotate"} onClick={() => setInteraction("rotate")} title="Sürükleyerek döndür"><svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M20 9a8 8 0 1 0 0 6M20 4v5h-5" /></svg><span>Döndür</span></button>
          <button aria-label="Kamerayı taşı" aria-pressed={interaction === "pan"} onClick={() => setInteraction("pan")} title="Sürükleyerek yukarı, aşağı veya yanlara taşı"><svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M12 3v18M3 12h18M8 7l4-4 4 4M8 17l4 4 4-4M7 8l-4 4 4 4M17 8l4 4-4 4" /></svg><span>Taşı</span></button>
        </div>
        <button className="workbench-view-action" aria-label="Kamerayı ortala" title="Kamerayı seçili görünüme geri getir" onClick={() => selectView(view)}><svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M8 3H3v5M16 3h5v5M3 16v5h5M21 16v5h-5" /><circle cx="12" cy="12" r="3" /></svg></button>
        <button ref={fullscreenTrigger} className="workbench-view-action workbench-fullscreen" aria-label={fullscreen ? "Tam ekrandan çık" : "Tam ekran"} aria-pressed={fullscreen} title={fullscreen ? "Tam ekrandan çık (Esc)" : "Görünümü tam ekran aç"} onClick={() => void toggleFullscreen()}><svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d={fullscreen ? "M3 8h5V3M16 3v5h5M8 21v-5H3M21 16h-5v5" : "M8 3H3v5M16 3h5v5M3 16v5h5M21 16v5h-5"} /></svg><span>{fullscreen ? "Çık" : "Tam ekran"}</span></button>
      </div>
      <div className="workbench-stage">
        {mode === "side" ? <div className="workbench-side">
          <div><HeadCanvas transparent id="before" geometry={before} material={baseMat} cam={cam} look={look} interaction={interaction} overlay={showMeasure ? <MeasureOverlay m={mBefore} /> : null} /></div>
          <div><HeadCanvas transparent id="after" geometry={after} material={afterMat} cam={cam} look={look} interaction={interaction} overlay={showMeasure ? <MeasureOverlay m={mAfter} /> : null} /></div>
        </div> : <>
          <div className="workbench-render workbench-after" style={{ "--curtain-position": `${curtain}%` } as React.CSSProperties}><HeadCanvas transparent id="after" geometry={after} material={afterMat} cam={cam} look={look} interaction={interaction} overlay={showMeasure ? <MeasureOverlay m={mAfter} /> : null} /></div>
          <div className="workbench-render" style={{ clipPath: `inset(0 ${100 - curtain}% 0 0)` }}><HeadCanvas transparent id="before" geometry={before} material={baseMat} cam={cam} look={look} interaction={interaction} overlay={showMeasure ? <MeasureOverlay m={mBefore} /> : null} /></div>
          <div className="workbench-curtain" style={{ left: `${curtain}%` }} role="slider" tabIndex={0} aria-label="Öncesi sonrası perdesi" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(curtain)} aria-orientation="horizontal"
            onPointerDown={event => { event.currentTarget.setPointerCapture(event.pointerId); updateCurtain(event); }} onPointerMove={event => { if (event.currentTarget.hasPointerCapture(event.pointerId)) updateCurtain(event); }} onPointerUp={event => event.currentTarget.releasePointerCapture(event.pointerId)}
            onKeyDown={event => { const delta = event.key === "ArrowLeft" ? -2 : event.key === "ArrowRight" ? 2 : 0; if (delta || event.key === "Home" || event.key === "End") { event.preventDefault(); setCurtain(value => event.key === "Home" ? 0 : event.key === "End" ? 100 : Math.max(0, Math.min(100, value + delta))); } }}><span /><i aria-hidden="true">‹ ›</i></div>
        </>}
      </div>
      <span className="workbench-before">Öncesi</span><span className="workbench-after-label">Sonrası</span>
      <div className="workbench-compare" role="group" aria-label="Karşılaştırma modu"><button aria-pressed={mode === "side"} onClick={() => setMode("side")}>Yan yana</button><button aria-pressed={mode === "curtain"} onClick={() => setMode("curtain")}>Perde</button></div>
      <span className="workbench-source">{head.source === "demo" ? "Örnek model" : "Kişisel model"}{timing ? ` · ${(timing.totalMs / 1000).toFixed(1)} sn` : ""}</span>
      <button className="workbench-new" onClick={onNew}>Yeni fotoğraflar</button>
      <button className={`nose-catalog-trigger${selectedTemplate ? " has-selection" : ""}`} aria-label="Burun şablonları kataloğunu aç" aria-haspopup="dialog" title={selectedTemplate ? `Seçilen stil: ${selectedTemplate.name}` : "Hazır burun stillerini keşfedin"} onClick={() => setCatalogOpen(true)}><svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><rect x="3" y="3" width="7" height="7" rx="2" /><rect x="14" y="3" width="7" height="7" rx="2" /><rect x="3" y="14" width="7" height="7" rx="2" /><rect x="14" y="14" width="7" height="7" rx="2" /></svg><span>Burun şablonları</span></button>
      <span className="sr-only" aria-live="polite">{selectedTemplate ? `Seçilen burun stili: ${selectedTemplate.name}. Model henüz değiştirilmedi.` : ""}</span>
      <NoseTemplateCatalog open={catalogOpen} selectedId={selectedTemplateId} onClose={() => setCatalogOpen(false)} onSelect={selectTemplate} />
    </section>
    <ResizableDrawer open={drawerOpen} onExpand={() => setDrawerOpen(true)}>
      <div className="drawer-toolbar"><div className="drawer-tabs" role="group" aria-label="Araç kategorileri">
        {(["bridge", "tip", "wings", "measurements", "all"] as const).map(key => <button key={key} aria-pressed={tab === key} onClick={() => selectTab(key)}>{key === "all" ? "Tüm araçlar" : key === "measurements" ? "Ölçümler" : groups[key].label}</button>)}
      </div><button className="drawer-toggle" aria-expanded={drawerOpen} aria-controls="workbench-controls" onClick={() => setDrawerOpen(value => !value)}><svg width="15" height="15" viewBox="0 0 20 20" fill="none" aria-hidden="true" style={{ transform: drawerOpen ? "rotate(180deg)" : "none" }}><path d="m4 7 6 6 6-6" stroke="currentColor" strokeWidth="1.5" /></svg>{drawerOpen ? "Araçları gizle" : "Araçları göster"}</button></div>
      <div id="workbench-controls" hidden={!drawerOpen}>
        {tab === "measurements" ? <div className="drawer-measurements"><div className="drawer-measure-options"><label><input type="checkbox" checked={showMeasure} onChange={event => setShowMeasure(event.target.checked)} /> Ölçüm çizgileri</label><label><input type="checkbox" checked={showDiff} onChange={event => setShowDiff(event.target.checked)} /> Fark haritası (mm)</label>{hasMap && <button onClick={() => setLook(value => value === "photo" ? "studio" : "photo")}>{look === "photo" ? "Stüdyo ışığı" : "Fotoğraf dokusu"}</button>}</div><MeasureCards before={mBefore} after={mAfter} />{showDiff && <p className="drawer-note">Fark haritası: gri 0 mm, yeşil 1,5 mm, turuncu 3 mm ve üzeri.</p>}</div>
          : <div className={`drawer-sliders ${tab === "all" ? "all-tools" : ""}`}>{visibleTools.map(renderSlider)}</div>}
        <footer className="drawer-footer"><p className="drawer-note" aria-live="polite">{busy || (active ? `${active.hint}${measured !== null ? ` Modelde: ${formatValue(measured, active.unit)}` : ""}` : "Bir aracı seçin; modeli her açıdan inceleyin.")}</p><div className="drawer-history"><button onClick={undo} disabled={!past.length}>↶ Geri al</button><button onClick={redo} disabled={!future.length}>↷ İleri al</button><button onClick={reset}>Sıfırla</button></div></footer>
      </div>
    </ResizableDrawer>
    {warnings.length > 0 && <details className="workbench-warnings"><summary>{warnings.length} fotoğraf uyarısı</summary><ul>{warnings.map((warning, index) => <li key={index}>{warning}</li>)}</ul></details>}
  </main>;
}
