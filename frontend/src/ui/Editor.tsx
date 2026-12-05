// Düzenleme ekranı — organizasyonun "Araçlar" sayfasıyla aynı düzen (docs/ARAYUZ.md).
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { exportZip } from "../lib/exporter";
import {
  geometryMinY,
  photoMaterial,
  subScalar,
  writeToGeometry,
  type HeadData,
  type RecentPerson,
} from "../lib/head";
import {
  applyTools, buildRig, changeList, displacementMm, formatValue, measuredEffect, TOOLS, zeroValues,
  type ToolDef, type ToolValues, type ViewId,
} from "../lib/nose";
import {
  computeMeasurements,
  findExtraAnchors,
  hasSurgicalLimitWarning,
  SURGICAL_LIMIT_WARNING,
} from "../lib/measure";
import { makePafta } from "../lib/pafta";
import {
  effectiveDistance,
  fovForDistance,
  loadPerspective,
  savePerspective,
  VIEWS,
  viewPose,
  type PerspectiveMode,
} from "../lib/views";
import HeadCanvas, { animateTo, newCamState, type Look } from "./HeadCanvas";
import MeasureOverlay, { MeasureTable } from "./Measurements";

export interface EditorProps {
  head: HeadData;
  timing?: { totalMs: number } | null;
  warnings?: string[];
  onNew: () => void;
  recentPersons?: RecentPerson[];
  onSelectPerson?: (person: RecentPerson) => void;
  onRenamePerson?: (jobId: string, label: string) => void;
  onRemovePerson?: (jobId: string) => void;
}

export interface ClinicalPreset {
  id: string;
  label: string;
  values: Record<string, number>;
  view?: ViewId;
}

/** Tek tıkla uygulanabilen klinik ön ayarlar (araç kimlikleri src/lib/nose.ts ile birebir). */
export const CLINICAL_PRESETS: readonly ClinicalPreset[] = [
  {
    id: "natural-hump",
    label: "Doğal kemer düzeltme",
    values: { hump: -2, dorsumWidth: -0.5 },
    view: "right90",
  },
  {
    id: "tip-shaping",
    label: "Uç şekillendirme",
    values: { tipWidth: -1, tipProjection: 1 },
    view: "right45",
  },
  {
    id: "subtle-upturn",
    label: "Hafif kalkık uç",
    values: { tipRotation: 6 },
    view: "right90",
  },
];

/** Ön ayar değerlerini tüm araçları 0'dan başlatarak tam ToolValues nesnesine dönüştürür. */
export function buildPresetValues(preset: ClinicalPreset): ToolValues {
  return { ...zeroValues(), ...preset.values };
}

type CompareMode = "side" | "curtain";

export interface HistorySnapshot {
  past: ToolValues[];
  present: ToolValues;
  future: ToolValues[];
}

export const HISTORY_LIMIT = 50;

/** İki araç değeri kümesinin tüm kaydırıcılarda eşit olup olmadığını kontrol eder. */
export function areToolValuesEqual(a: ToolValues, b: ToolValues): boolean {
  return TOOLS.every((t) => a[t.id] === b[t.id]);
}

/** Tek bir kaydırıcıyı sıfırlayıp yeni durumu üretir (çift tıklama sıfırlaması için). */
export function resetSingleTool(values: ToolValues, id: ToolDef["id"]): ToolValues {
  return { ...values, [id]: 0 };
}

/** Yeni değeri geri alma geçmişine kaydeder; değişiklik yoksa geçmişi değiştirmez. */
export function commitHistory(state: HistorySnapshot, next: ToolValues): HistorySnapshot {
  if (areToolValuesEqual(state.present, next)) return state;
  return {
    past: [...state.past.slice(-(HISTORY_LIMIT - 1)), state.present],
    present: { ...next },
    future: [],
  };
}

/** Bir önceki kaydedilmiş duruma döner. */
export function undoHistory(state: HistorySnapshot): HistorySnapshot {
  if (!state.past.length) return state;
  const prev = state.past[state.past.length - 1];
  return {
    past: state.past.slice(0, -1),
    present: prev,
    future: [state.present, ...state.future],
  };
}

/** Geri alınmış bir sonraki duruma ilerler. */
export function redoHistory(state: HistorySnapshot): HistorySnapshot {
  if (!state.future.length) return state;
  const next = state.future[0];
  return {
    past: [...state.past.slice(-(HISTORY_LIMIT - 1)), state.present],
    present: next,
    future: state.future.slice(1),
  };
}

// Backend boru hattı aşama sırası ve Türkçe etiketleri (bilinmeyen anahtarlar ham gösterilir)
const TIMING_PIPELINE_ORDER: readonly string[] = [
  "load",
  "landmarks",
  "video",
  "fit",
  "segment",
  "refine",
  "segment_all",
  "ears",
  "hair",
  "texture",
  "export",
];

const TIMING_LABELS: Record<string, string> = {
  load: "Yükleme",
  landmarks: "Yüz noktaları",
  video: "Video",
  fit: "Model uydurma",
  segment: "Profil ayrımı",
  refine: "Profil ince ayar",
  segment_all: "Bölümleme",
  ears: "Kulak",
  hair: "Saç",
  texture: "Doku",
  export: "Dışa aktarma",
  total: "Toplam",
};

export interface TimingRow {
  key: string;
  label: string;
  seconds: number;
  formatted: string;
}

/** Saniye değerini tek ondalık basamakla Türkçe biçimlendirir (ör. "1,2"). */
export function formatSecondsTr(seconds: number): string {
  return seconds.toFixed(1).replace(".", ",");
}

/** Backend mode_used değerini kısa Türkçe etikete çevirir ("tam" / "hızlı"). */
export function formatModeUsed(mode?: "full" | "fast" | null): "tam" | "hızlı" | null {
  if (mode === "full") return "tam";
  if (mode === "fast") return "hızlı";
  return null;
}

/**
 * resp.timings nesnesini boru hattı sırasına göre sıralar ve Türkçe etiketlerle döner.
 * Bilinmeyen anahtarlar export sonrasında ham adıyla yer alır; "total" her zaman en sondadır.
 */
export function buildTimingBreakdown(timings?: Record<string, number> | null): TimingRow[] {
  if (!timings) return [];
  const entries = Object.entries(timings).filter(
    ([, sec]) => typeof sec === "number" && Number.isFinite(sec) && sec >= 0,
  );
  const rank = (key: string): number => {
    if (key === "total") return TIMING_PIPELINE_ORDER.length + 1;
    const idx = TIMING_PIPELINE_ORDER.indexOf(key);
    return idx === -1 ? TIMING_PIPELINE_ORDER.length : idx;
  };
  return entries
    .sort(([a], [b]) => rank(a) - rank(b))
    .map(([key, seconds]) => ({
      key,
      label: TIMING_LABELS[key] ?? key,
      seconds,
      formatted: `${formatSecondsTr(seconds)} sn`,
    }));
}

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

function Slider({ def, value, active, onFocusTool, onChange, onCommit, onReset }: {
  def: ToolDef; value: number; active: boolean;
  onFocusTool: (d: ToolDef) => void;
  onChange: (v: number) => void;
  onCommit: () => void;
  onReset: () => void;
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
        onPointerUp={() => onCommit()}
        onKeyUp={() => onCommit()}
        onDoubleClick={onReset}
      />
      <div className="flex justify-between font-mono text-[10px] text-slate-400 -mt-0.5">
        <span>{formatValue(def.min, def.unit)}</span>
        <span>{formatValue(def.max, def.unit)}</span>
      </div>
    </label>
  );
}

export default function Editor({
  head,
  timing,
  warnings = [],
  onNew,
  recentPersons = [],
  onSelectPerson,
  onRenamePerson,
  onRemovePerson,
}: EditorProps) {
  const rig = useMemo(
    () => buildRig(head.base, head.noseMask, { index: head.subIndex, parents: head.parents }),
    [head],
  );
  const before = useMemo(() => head.geometry.clone(), [head]);
  const after = useMemo(() => head.geometry.clone(), [head]);
  const diffMat = useMemo(() => new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.7, metalness: 0 }), []);
  const hasMap = !!(head.material as THREE.MeshStandardMaterial).map;
  const [look, setLook] = useState<Look>(hasMap ? "photo" : "studio");
  const [perspective, setPerspective] = useState<PerspectiveMode>(() => loadPerspective());
  const viewDist = effectiveDistance(head.photoDistance, perspective);
  const viewFov = fovForDistance(viewDist);
  const updatePerspective = useCallback((next: PerspectiveMode) => {
    setPerspective(next);
    savePerspective(next);
  }, []);
  const photoMat = useMemo(() => {
    const src = head.material as THREE.MeshStandardMaterial;
    if (!src.map) return head.material;
    return photoMaterial(src, 1, 1.18, { neckMinY: geometryMinY(head.geometry) });
  }, [head]);
  useEffect(() => {
    if (photoMat !== head.material) return () => photoMat.dispose();
    return undefined;
  }, [photoMat, head.material]);
  const baseMat = look === "photo" ? photoMat : head.material;
  const extraAnchors = useMemo(() => findExtraAnchors(head.base, rig.anchors), [head, rig]);
  const mBefore = useMemo(() => computeMeasurements(head.base, rig.anchors, extraAnchors), [head, rig, extraAnchors]);

  const [values, setValues] = useState<ToolValues>(zeroValues);
  const afterPos = useMemo(() => applyTools(rig, values), [rig, values]);
  const mAfter = useMemo(() => computeMeasurements(afterPos, rig.anchors, extraAnchors), [afterPos, rig, extraAnchors]);
  const [showMeasure, setShowMeasure] = useState(false);
  const [history, setHistory] = useState<HistorySnapshot>(() => ({
    past: [],
    present: zeroValues(),
    future: [],
  }));
  const { past, future } = history;
  const [activeTool, setActiveTool] = useState<string | null>(null);
  const [view, setView] = useState<ViewId>("right45");
  const [mode, setMode] = useState<CompareMode>("side");
  const [curtain, setCurtain] = useState(50);
  const [showGhost, setShowGhost] = useState(false);
  const [showDiff, setShowDiff] = useState(false);
  const [busy, setBusy] = useState<string | null>(null);

  const cam = useRef(newCamState(viewPose("right45", head.base, rig.anchors, viewDist)));
  const prevHeadRef = useRef(head);
  const prevDistRef = useRef(viewDist);

  // Kafa veya perspektif mesafesi değiştiğinde kamera konumunu yeni FOV ile eşzamanlı güncelle
  useEffect(() => {
    if (prevHeadRef.current !== head) {
      prevHeadRef.current = head;
      prevDistRef.current = viewDist;
      const pose = viewPose(view, head.base, rig.anchors, viewDist);
      cam.current.pose.pos.copy(pose.pos);
      cam.current.pose.target.copy(pose.target);
      cam.current.anim = null;
    } else if (prevDistRef.current !== viewDist) {
      const ratio = viewDist / prevDistRef.current;
      prevDistRef.current = viewDist;
      const c = cam.current;
      c.pose.pos.sub(c.pose.target).multiplyScalar(ratio).add(c.pose.target);
      if (c.anim) {
        c.anim.from.pos.sub(c.anim.from.target).multiplyScalar(ratio).add(c.anim.from.target);
        c.anim.to.pos.sub(c.anim.to.target).multiplyScalar(ratio).add(c.anim.to.target);
      }
    }
  }, [head, rig, view, viewDist]);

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
    animateTo(cam.current, viewPose(v, head.base, rig.anchors, viewDist));
  }, [head, rig, viewDist]);

  const focusTool = (d: ToolDef) => {
    setActiveTool(d.id);
    if (d.view !== view) selectView(d.view);
  };

  const commit = (next: ToolValues = values) => {
    setHistory((h) => commitHistory(h, next));
  };
  const undo = () => {
    const next = undoHistory(history);
    if (next === history) return;
    setHistory(next);
    setValues(next.present);
  };
  const redo = () => {
    const next = redoHistory(history);
    if (next === history) return;
    setHistory(next);
    setValues(next.present);
  };
  const reset = () => {
    const next = zeroValues();
    setValues(next);
    commit(next);
  };
  const applyPreset = (preset: ClinicalPreset) => {
    const next = buildPresetValues(preset);
    setValues(next);
    commit(next);
    setActiveTool(null);
    if (preset.view && preset.view !== view) selectView(preset.view);
  };

  // Kişi değiştiricide çift tıklamayla yeniden adlandırma tek tıklamayla çakışmasın
  const personClickTimer = useRef<number | null>(null);
  useEffect(() => () => {
    if (personClickTimer.current !== null) window.clearTimeout(personClickTimer.current);
  }, []);
  const cancelPersonClick = () => {
    if (personClickTimer.current !== null) {
      window.clearTimeout(personClickTimer.current);
      personClickTimer.current = null;
    }
  };
  const handlePersonClick = (person: RecentPerson, isCurrent: boolean) => {
    if (isCurrent || !onSelectPerson) return;
    cancelPersonClick();
    personClickTimer.current = window.setTimeout(() => {
      personClickTimer.current = null;
      onSelectPerson(person);
    }, 220);
  };
  const handlePersonDoubleClick = (person: RecentPerson) => {
    cancelPersonClick();
    if (!onRenamePerson) return;
    const next = window.prompt("Kişi adını düzenle:", person.label);
    if (next && next.trim()) onRenamePerson(person.jobId, next.trim());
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
    try {
      await makePafta(
        {
          head,
          before,
          after,
          rig,
          values,
          material: baseMat,
          look,
          perspective,
          measurements: { before: mBefore, after: mAfter },
        },
        fmt,
      );
    } finally { setBusy(null); }
  };

  const onCurtainDrag = (e: React.PointerEvent<HTMLDivElement>) => {
    const box = (e.currentTarget.parentElement as HTMLElement).getBoundingClientRect();
    const move = (ev: PointerEvent) => setCurtain(Math.max(2, Math.min(98, ((ev.clientX - box.left) / box.width) * 100)));
    const up = () => { window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up); };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
    e.preventDefault();
  };

  const timingBreakdown = useMemo(
    () => buildTimingBreakdown(head.resp?.timings),
    [head.resp?.timings],
  );
  const modeUsedLabel = formatModeUsed(head.resp?.mode_used);

  const basic = TOOLS.filter((t) => t.basic);
  const extra = TOOLS.filter((t) => !t.basic);
  const renderSlider = (t: ToolDef) => (
    <Slider
      key={t.id}
      def={t}
      value={values[t.id]}
      active={activeTool === t.id}
      onFocusTool={focusTool}
      onChange={(v) => setValues((s) => ({ ...s, [t.id]: v }))}
      onCommit={() => commit()}
      onReset={() => {
        // Çift tıklamada stale closure'a düşmemek için sıfırlanan değer doğrudan commit edilir
        const next = resetSingleTool(values, t.id);
        setValues(next);
        commit(next);
      }}
    />
  );

  const currentJobId = head.resp?.job_id ?? null;

  return (
    <div className="min-h-full flex flex-col">
      {recentPersons.length > 0 && (
        <nav
          aria-label="Son yüklenen kişiler"
          className="border-b border-line bg-white/80 backdrop-blur px-5 lg:px-10 py-2 flex flex-wrap items-center gap-x-1.5 gap-y-1.5 text-xs"
        >
          <span className="label mr-1.5">Kişiler</span>
          {recentPersons.map((person, idx) => {
            const isCurrent = currentJobId === person.jobId;
            return (
              <span key={person.jobId} className="inline-flex items-center gap-1.5">
                {idx > 0 && <span className="text-slate-300 select-none" aria-hidden="true">·</span>}
                <span
                  className={`inline-flex items-center gap-1 rounded-full border pl-2.5 pr-1 py-0.5 transition ${
                    isCurrent
                      ? "bg-teal-light border-teal/40 text-teal-dark font-semibold"
                      : "bg-white border-line text-slate-600 hover:border-teal/60 hover:text-teal-dark"
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => handlePersonClick(person, isCurrent)}
                    onDoubleClick={() => handlePersonDoubleClick(person)}
                    aria-current={isCurrent ? "page" : undefined}
                    title={
                      isCurrent
                        ? "Aktif kişi · yeniden adlandırmak için çift tıkla"
                        : "Yüklemek için tıkla · yeniden adlandırmak için çift tıkla"
                    }
                    className="leading-tight focus:outline-none"
                  >
                    {person.label}
                  </button>
                  {onRemovePerson && (
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        cancelPersonClick();
                        onRemovePerson(person.jobId);
                      }}
                      aria-label={`${person.label} kaydını kaldır`}
                      title="Listeden kaldır"
                      className="w-4 h-4 rounded-full inline-flex items-center justify-center text-slate-400 hover:text-red-600 hover:bg-red-50 transition"
                    >
                      ×
                    </button>
                  )}
                </span>
              </span>
            );
          })}
          <span className="hidden sm:inline ml-auto text-[11px] text-slate-400">
            Ad değiştirmek için çift tıkla
          </span>
        </nav>
      )}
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
              Yüklemeden modele: {formatSecondsTr(timing.totalMs / 1000)} sn
            </span>
          )}
          {timingBreakdown.length > 0 && (
            <details className="group relative">
              <summary className="pill cursor-pointer select-none list-none inline-flex items-center gap-1 hover:border-teal hover:text-teal">
                <span>Süre detayı</span>
                {modeUsedLabel && <span className="text-slate-400">({modeUsedLabel})</span>}
                <span className="text-slate-400 group-open:rotate-180 transition-transform" aria-hidden="true">▾</span>
              </summary>
              <div className="absolute left-0 lg:left-auto lg:right-0 mt-1.5 z-30 w-64 rounded-2xl border border-line bg-white/95 backdrop-blur p-3 shadow-lg text-xs">
                <div className="flex items-center justify-between pb-2 mb-2 border-b border-line">
                  <span className="label">Aşama süreleri</span>
                  {modeUsedLabel && (
                    <span className="font-mono text-[10px] px-2 py-0.5 rounded-full bg-teal-light text-teal-dark">
                      mod: {modeUsedLabel}
                    </span>
                  )}
                </div>
                <dl className="space-y-1">
                  {timingBreakdown.map((item) => (
                    <div
                      key={item.key}
                      className={`flex items-center justify-between gap-3 ${
                        item.key === "total"
                          ? "pt-1.5 mt-1.5 border-t border-line font-semibold text-ink"
                          : "text-slate-600"
                      }`}
                    >
                      <dt className="truncate" title={item.key}>{item.label}</dt>
                      <dd className="font-mono tabular-nums text-ink whitespace-nowrap">{item.formatted}</dd>
                    </div>
                  ))}
                </dl>
              </div>
            </details>
          )}
          {head.resp?.fallback_notice && (
            <span role="status" className="pill !bg-amber-50 !border-amber-200 !text-amber-900">
              {head.resp.fallback_notice}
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
                  <HeadCanvas id="before" geometry={before} material={baseMat} cam={cam} look={look} fov={viewFov}
                    overlay={showMeasure ? <MeasureOverlay m={mBefore} color="#64748b" /> : null} />
                  <span className="pill absolute top-3 left-3">öncesi</span>
                </div>
                <div className="relative">
                  <HeadCanvas id="after" geometry={after} material={afterMat} cam={cam} look={look} fov={viewFov}
                    ghostGeometry={showGhost ? before : null}
                    overlay={showMeasure ? <MeasureOverlay m={mAfter} /> : null} />
                  <span className="pill absolute top-3 left-3 !text-teal-dark !border-teal/40">sonrası</span>
                </div>
              </div>
            ) : (
              <div className="absolute inset-0">
                <div className="absolute inset-0"><HeadCanvas id="after" geometry={after} material={afterMat} cam={cam} look={look} fov={viewFov}
                    ghostGeometry={showGhost ? before : null}
                    overlay={showMeasure ? <MeasureOverlay m={mAfter} /> : null} /></div>
                <div className="absolute inset-0" style={{ clipPath: `inset(0 ${100 - curtain}% 0 0)` }}>
                  <HeadCanvas id="before" geometry={before} material={baseMat} cam={cam} look={look} fov={viewFov}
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
            <div className="flex items-center gap-2">
              <div className="flex gap-1 bg-mist rounded-full p-1">
                {(["side", "curtain"] as CompareMode[]).map((m) => (
                  <button key={m} onClick={() => setMode(m)}
                    className={`px-3 py-1 rounded-full text-sm ${mode === m ? "bg-teal text-white" : "text-slate-600"}`}>
                    {m === "side" ? "Yan yana" : "Perde"}
                  </button>
                ))}
              </div>
              <button
                type="button"
                onClick={() => setShowGhost((g) => !g)}
                aria-pressed={showGhost}
                title="Sonrası görünümünde öncesi burnu yarı saydam hayalet katman olarak gösterir"
                className={`px-3 py-1.5 rounded-full text-sm border transition ${
                  showGhost
                    ? "bg-teal text-white border-teal"
                    : "bg-mist text-slate-600 border-transparent hover:border-teal/40"
                }`}
              >
                Hayalet
              </button>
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
            <div
              className="flex items-center gap-1.5"
              title={
                head.photoDistance !== undefined
                  ? `Fotoğraf gibi: çekim mesafesi (~${Math.round(head.photoDistance * 100)} cm); Klinik (uzak): standart klinik mesafe (50 cm)`
                  : "Fotoğraf gibi: telefon fotoğrafı mesafesi (sunucu modellerinde); Klinik (uzak): standart klinik mesafe (50 cm)"
              }
            >
              <span className="text-xs font-medium text-slate-500">Perspektif:</span>
              <div className="flex gap-1 bg-mist rounded-full p-1" role="group" aria-label="Perspektif">
                {(["photo", "clinical"] as PerspectiveMode[]).map((p) => (
                  <button
                    key={p}
                    type="button"
                    onClick={() => updatePerspective(p)}
                    aria-pressed={perspective === p}
                    className={`px-3 py-1 rounded-full text-sm ${perspective === p ? "bg-teal text-white" : "text-slate-600"}`}
                  >
                    {p === "photo" ? "Fotoğraf gibi" : "Klinik (uzak)"}
                  </button>
                ))}
              </div>
            </div>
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

          <div className="flex flex-col gap-1.5">
            <span className="label">Hazır profiller</span>
            <div className="flex flex-wrap gap-1.5">
              {CLINICAL_PRESETS.map((preset) => {
                const activePreset = areToolValuesEqual(values, buildPresetValues(preset));
                return (
                  <button
                    key={preset.id}
                    type="button"
                    onClick={() => applyPreset(preset)}
                    aria-pressed={activePreset}
                    className={`px-2.5 py-1 rounded-full text-xs font-medium border transition ${
                      activePreset
                        ? "bg-teal text-white border-teal shadow-sm"
                        : "bg-mist/80 text-slate-700 border-line hover:border-teal/60 hover:text-teal-dark"
                    }`}
                  >
                    {preset.label}
                  </button>
                );
              })}
              <button
                type="button"
                onClick={reset}
                disabled={changes.length === 0}
                className="px-2.5 py-1 rounded-full text-xs font-medium border border-line bg-white text-slate-600 hover:border-teal/60 hover:text-teal-dark transition disabled:opacity-40"
              >
                Sıfırla
              </button>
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
            {!showMeasure && changes.length > 0 && hasSurgicalLimitWarning(mAfter) && (
              <div
                role="alert"
                className="mt-2 rounded-xl border border-amber-300 bg-amber-50 px-3 py-2 text-xs font-medium text-amber-900"
              >
                ⚠ {SURGICAL_LIMIT_WARNING}
              </div>
            )}
          </div>

          {showMeasure && (
            <div className="border-t border-line pt-3">
              <span className="label">Ölçümler (modelden) · NF nazofrontal · NL nazolabial · G Goode · U uzunluk · UP uç projeksiyonu · KT kanat tabanı</span>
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
