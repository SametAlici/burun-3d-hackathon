// Düzenleme ekranı — cam stüdyo arayüzü + tüm klinik düzenleme, ölçüm ve karşılaştırma araçları.
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { createPortal } from "react-dom";

import "./workbench.css";
import { exportZip } from "../lib/exporter";
import {
  faceFadeMaterial,
  geometryEarZ,
  geometryMinY,
  loadHeadDisplay,
  photoMaterial,
  removeHairFromBase,
  saveHeadDisplay,
  subScalar,
  writeToGeometry,
  type HeadData,
  type HeadDisplayMode,
} from "../lib/head";
import {
  applyTools,
  buildRig,
  changeList,
  displacementMm,
  formatValue,
  measuredEffect,
  TOOLS,
  zeroValues,
  type ToolDef,
  type ToolValues,
  type ViewId,
} from "../lib/nose";
import {
  CLINICAL_RANGES,
  computeMeasurements,
  evaluateMeasure,
  findExtraAnchors,
  hasSurgicalLimitWarning,
  SURGICAL_LIMIT_WARNING,
  type MeasureKey,
  type Measurements,
} from "../lib/measure";
import { makePafta } from "../lib/pafta";
import {
  effectiveDistance,
  fovForDistance,
  frameHeadPose,
  loadPerspective,
  savePerspective,
  VIEWS,
  viewPose,
  type PerspectiveMode,
} from "../lib/views";
import HeadCanvas, { animateTo, newCamState, type CameraInteraction, type Look } from "./HeadCanvas";
import NoseHandles from "./NoseHandles";
import MeasureOverlay from "./Measurements";
import { areToolValuesEqual, resetSingleTool } from "../lib/toolHistory";
import useDesignSlots from "./useDesignSlots";
import DesignSlots from "./DesignSlots";
import ResizableDrawer from "./ResizableDrawer";
import useViewerFullscreen from "./useViewerFullscreen";
import NoseTemplateCatalog from "./NoseTemplateCatalog";
import { NOSE_TEMPLATES, type NoseTemplate } from "./noseTemplates";
import { fitTemplate } from "../lib/templateFit";

const fmtDeg = (v: number): string => `${Math.round(v)}°`;
const fmtMm = (v: number): string => `${v.toFixed(1).replace(".", ",")} mm`;
const fmtRatio = (v: number): string => v.toFixed(2).replace(".", ",");

type CardRowDef = {
  label: string;
  key: MeasureKey;
  unit: "°" | "mm" | "";
  eps: number;
};

const CARD_ROWS: readonly CardRowDef[] = [
  { label: "Nazofrontal açı", key: "nasofrontal", unit: "°", eps: 0.5 },
  { label: "Nazolabial açı", key: "nasolabial", unit: "°", eps: 0.5 },
  { label: "Goode oranı", key: "goodeRatio", unit: "", eps: 0.005 },
  { label: "Uç projeksiyonu", key: "tipProjection", unit: "mm", eps: 0.05 },
  { label: "Burun uzunluğu", key: "length", unit: "mm", eps: 0.05 },
  { label: "Kanat tabanı", key: "alarWidth", unit: "mm", eps: 0.05 },
];

function fmtMeasureVal(v: number, unit: "°" | "mm" | ""): string {
  if (unit === "°") return fmtDeg(v);
  if (unit === "mm") return fmtMm(v);
  return fmtRatio(v);
}

/** Yatay klinik ölçüm kartları: Goode oranı, ideal aralık rozetleri ve cerrahi sınır uyarısı. */
function MeasureCards({ before, after }: { before: Measurements; after: Measurements }) {
  const limitExceeded = hasSurgicalLimitWarning(after);
  return (
    <div className="measurement-section">
      <div className="measurement-grid">
        {CARD_ROWS.map((row) => {
          const d = after[row.key] - before[row.key];
          const changed = Math.abs(d) >= row.eps;
          const range = CLINICAL_RANGES[row.key];
          const status = evaluateMeasure(row.key, after[row.key]);
          return (
            <article className="measurement-card" key={row.key} aria-label={row.label}>
              <div className="measurement-card-head">
                <h2 title={range?.note ? `${row.label} (${range.note})` : row.label}>{row.label}</h2>
                {range ? (
                  <span
                    className={`measurement-badge ${status === "ideal" ? "is-ideal" : "is-warn"}`}
                    title={
                      (status === "ideal" ? "Klinik ideal aralıkta" : "Klinik ideal aralık dışında") +
                      (range.note ? ` · ${range.note}` : "")
                    }
                  >
                    <i aria-hidden="true" />
                    {range.rangeLabel}
                  </span>
                ) : status === "extreme" ? (
                  <span className="measurement-badge is-warn" title="Anatomik sınır dışında">
                    <i aria-hidden="true" />
                    Sınır dışı
                  </span>
                ) : null}
              </div>
              <dl>
                <div>
                  <dt>Öncesi</dt>
                  <dd>{fmtMeasureVal(before[row.key], row.unit)}</dd>
                </div>
                <div>
                  <dt>Sonrası</dt>
                  <dd className="measurement-after">{fmtMeasureVal(after[row.key], row.unit)}</dd>
                </div>
                <div>
                  <dt>Fark</dt>
                  <dd className={changed ? "measurement-change" : ""}>
                    {changed ? (d > 0 ? "+" : "−") + fmtMeasureVal(Math.abs(d), row.unit) : "—"}
                  </dd>
                </div>
              </dl>
            </article>
          );
        })}
      </div>
      {limitExceeded && (
        <div role="alert" className="measurement-warning">
          ⚠ {SURGICAL_LIMIT_WARNING}
        </div>
      )}
    </div>
  );
}

export interface EditorProps {
  head: HeadData;
  timing?: { totalMs: number } | null;
  warnings?: string[];
  onNew: () => void;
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

export { areToolValuesEqual, resetSingleTool, commitHistory, undoHistory, redoHistory, HISTORY_LIMIT, type HistorySnapshot } from "../lib/toolHistory";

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
    [0, [0.9, 0.92, 0.93]],
    [0.15, [0.85, 0.9, 0.91]],
    [1.5, [0.23, 0.48, 0.53]],
    [3, [0.93, 0.55, 0.2]],
    [5, [0.8, 0.2, 0.15]],
  ];
  let i = 0;
  while (i < stops.length - 2 && mm > stops[i + 1][0]) i++;
  const [a, ca] = stops[i];
  const [b, cb] = stops[i + 1];
  const t = Math.max(0, Math.min(1, (mm - a) / (b - a)));
  out[0] = ca[0] + (cb[0] - ca[0]) * t;
  out[1] = ca[1] + (cb[1] - ca[1]) * t;
  out[2] = ca[2] + (cb[2] - ca[2]) * t;
}

function Slider({
  def,
  value,
  active,
  onFocusTool,
  onChange,
  onCommit,
  onReset,
  disabled = false,
}: {
  def: ToolDef;
  value: number;
  active: boolean;
  onFocusTool: (d: ToolDef) => void;
  onChange: (v: number) => void;
  onCommit: () => void;
  onReset: () => void;
  disabled?: boolean;
}) {
  const fill = ((value - def.min) / (def.max - def.min)) * 100;
  return (
    <label
      className="tool-slider block rounded-xl px-2.5 py-2"
      data-active={active}
      title={`${def.label}: ${def.hint} Aralık: ${formatValue(def.min, def.unit)} – ${formatValue(def.max, def.unit)}. Çift tıklayarak sıfırlayabilirsiniz.`}
    >
      <div className="flex items-baseline justify-between gap-2">
        <span className="label leading-tight">{def.label}</span>
        <span className="font-semibold tabular-nums text-[17px] text-ink whitespace-nowrap">
          {formatValue(value, def.unit)}
        </span>
      </div>
      <input
        disabled={disabled}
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
}: EditorProps) {
  const rig = useMemo(
    () => buildRig(head.base, head.noseMask, { index: head.subIndex, parents: head.parents }),
    [head],
  );
  const before = useMemo(() => head.geometry.clone(), [head]);
  const after = useMemo(() => head.geometry.clone(), [head]);
  useEffect(() => {
    return () => {
      before.dispose();
      after.dispose();
    };
  }, [before, after]);

  const hasMap = !!(head.material as THREE.MeshStandardMaterial).map;
  const [look, setLook] = useState<Look>(hasMap ? "photo" : "studio");
  const [surfaceLightEnabled, setSurfaceLightEnabled] = useState(true);
  const surfaceLightAvailable = hasMap && !!head.regionMatMap;
  const canAdjustSurfaceLight = surfaceLightAvailable && look === "photo";
  const [perspective, setPerspective] = useState<PerspectiveMode>(() => loadPerspective());
  const [headDisplay, setHeadDisplay] = useState<HeadDisplayMode>(() => loadHeadDisplay());
  const viewDist = effectiveDistance(head.photoDistance, perspective);
  const viewFov = fovForDistance(viewDist);
  const updatePerspective = useCallback((next: PerspectiveMode) => {
    setPerspective(next);
    savePerspective(next);
  }, []);
  const updateHeadDisplay = useCallback((next: HeadDisplayMode) => {
    setHeadDisplay(next);
    saveHeadDisplay(next);
  }, []);

  const neckMinY = useMemo(() => geometryMinY(head.geometry), [head]);
  const earZ = useMemo(() => geometryEarZ(head.geometry), [head]);
  const faceOnly = headDisplay === "face";
  const ghostFaceFade = useMemo(
    () => (faceOnly ? { earZ, neckMinY } : null),
    [faceOnly, earZ, neckMinY],
  );

  const photoMat = useMemo(() => {
    const src = head.material as THREE.MeshStandardMaterial;
    if (!src.map) return head.material;
    return photoMaterial(src, 1, 1.18, { neckMinY, earZ, faceOnly, regionMatMap: surfaceLightEnabled ? head.regionMatMap : null });
  }, [head, neckMinY, earZ, faceOnly, surfaceLightEnabled]);
  useEffect(() => {
    if (photoMat !== head.material) return () => photoMat.dispose();
    return undefined;
  }, [photoMat, head.material]);

  const studioMat = useMemo(() => {
    const src = head.material as THREE.MeshStandardMaterial;
    if (!faceOnly || !src.isMeshStandardMaterial) return head.material;
    return faceFadeMaterial(src, { earZ, neckMinY });
  }, [head.material, faceOnly, earZ, neckMinY]);
  useEffect(() => {
    if (studioMat !== head.material) return () => studioMat.dispose();
    return undefined;
  }, [studioMat, head.material]);

  const diffMat = useMemo(() => {
    const base = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.7, metalness: 0 });
    if (!faceOnly) return base;
    const faded = faceFadeMaterial(base, { earZ, neckMinY });
    base.dispose();
    return faded;
  }, [faceOnly, earZ, neckMinY]);
  useEffect(() => () => diffMat.dispose(), [diffMat]);

  const baseMat = look === "photo" && hasMap ? photoMat : studioMat;
  const extraAnchors = useMemo(() => findExtraAnchors(head.base, rig.anchors), [head, rig]);
  const mBefore = useMemo(
    () => computeMeasurements(head.base, rig.anchors, extraAnchors),
    [head, rig, extraAnchors],
  );

  const designs = useDesignSlots(head.resp?.job_id ?? (head.source === "demo" ? "demo:david-v1" : null));
  const { values, setValues, commit, undo, redo, history, readOnly } = designs;
  const valuesRef = useRef(values);
  valuesRef.current = values;
  const changes = useMemo(() => changeList(values), [values]);
  const afterPos = useMemo(() => applyTools(rig, values), [rig, values]);
  const mAfter = useMemo(
    () => computeMeasurements(afterPos, rig.anchors, extraAnchors),
    [afterPos, rig, extraAnchors],
  );
  const surgicalWarn = changes.length > 0 && hasSurgicalLimitWarning(mAfter);

  const [showMeasure, setShowMeasure] = useState(false);
  const [directEdit, setDirectEdit] = useState(false);
  const { past, future } = history;
  const [activeTool, setActiveTool] = useState<string | null>(null);
  const [view, setView] = useState<ViewId>("right45");
  const [mode, setMode] = useState<CompareMode>("side");
  const [curtain, setCurtain] = useState(50);
  const [showGhost, setShowGhost] = useState(false);
  const [showDiff, setShowDiff] = useState(false);
  const [busy, setBusy] = useState<string | null>(null);
  const [tab, setTab] = useState<"bridge" | "tip" | "wings" | "all" | "measurements">("bridge");
  const [drawerOpen, setDrawerOpen] = useState(true);
  const [interaction, setInteraction] = useState<CameraInteraction>("rotate");
  const viewer = useRef<HTMLElement>(null);
  const { fullscreen, toggleFullscreen, fullscreenTrigger } = useViewerFullscreen(viewer);
  const [catalogOpen, setCatalogOpen] = useState(false);
  const [selectedTemplateId, setSelectedTemplateId] = useState<string | null>(null);
  const selectedTemplate = NOSE_TEMPLATES.find(template => template.id === selectedTemplateId);
  const selectTemplate = (template: NoseTemplate) => {
    if (readOnly) return;
    // Şablonun araç değerleri hazır ayar olarak uygulanır (geri al/ileri al geçmişine girer)
    setSelectedTemplateId(template.id);
    // Kişinin kendi burnu ölçülüp şablonun hedef aralıklarına göre araç değerleri hesaplanır
    const values = fitTemplate(rig, head.base, extraAnchors, template.target);
    applyPreset({ id: `template-${template.id}`, label: template.name, values, view: template.view });
  };

  const poseForView = useCallback(
    (next: ViewId, dist = viewDist) => {
      const pose = viewPose(next, head.base, rig.anchors, dist);
      if (next !== "bottom") {
        return frameHeadPose(
          pose,
          head.geometry,
          head.source === "demo" ? 1.35 : 1.2,
          fovForDistance(dist),
        );
      }
      return pose;
    },
    [head, rig, viewDist],
  );

  const cam = useRef(newCamState(poseForView("right45")));
  const prevHeadRef = useRef(head);
  const prevDistRef = useRef(viewDist);

  // Kafa veya perspektif mesafesi değiştiğinde kamera konumunu yeni FOV ile eşzamanlı güncelle
  useEffect(() => {
    if (prevHeadRef.current !== head) {
      prevHeadRef.current = head;
      prevDistRef.current = viewDist;
      const pose = poseForView(view, viewDist);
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
  }, [head, poseForView, view, viewDist]);

  const beforePos = useMemo(
    () => (headDisplay === "hairless" ? removeHairFromBase(head, head.base) : head.base),
    [head, headDisplay],
  );
  const afterDisplayPos = useMemo(
    () => (headDisplay === "hairless" ? removeHairFromBase(head, afterPos) : afterPos),
    [head, afterPos, headDisplay],
  );

  // Öncesi geometrisini kafa görünümüne (Tam / Saçsız) göre güncelle
  useEffect(() => {
    writeToGeometry(head, before, beforePos);
  }, [head, before, beforePos]);

  // Deformasyonu (+ gerekirse saçsız ofsetini) uygula
  useEffect(() => {
    writeToGeometry(head, after, afterDisplayPos);
    if (showDiff) {
      const d = subScalar(head, displacementMm(rig, afterPos));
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
        arr[3 * i] = c[0];
        arr[3 * i + 1] = c[1];
        arr[3 * i + 2] = c[2];
      }
      attr.needsUpdate = true;
    } else if (head.geometry.getAttribute("color")) {
      // demo kafanın ten renklerini geri yükle
      after.setAttribute("color", (head.geometry.getAttribute("color") as THREE.BufferAttribute).clone());
    }
  }, [afterPos, afterDisplayPos, rig, head, after, showDiff]);

  const selectView = useCallback(
    (v: ViewId) => {
      if (v !== "right90" && v !== "left90") setDirectEdit(false);
      setView(v);
      animateTo(cam.current, poseForView(v));
    },
    [poseForView],
  );

  const focusTool = (d: ToolDef) => {
    setActiveTool(d.id);
    if (d.view !== view) selectView(d.view);
  };

  const previewDirectEdit = useCallback((next: ToolValues) => {
    valuesRef.current = next;
    setValues(next);
  }, [setValues]);

  const reset = () => {
    const next = zeroValues();
    valuesRef.current = next;
    setValues(next);
    commit(next);
  };

  const applyPreset = (preset: ClinicalPreset) => {
    const next = buildPresetValues(preset);
    valuesRef.current = next;
    setValues(next);
    commit(next);
    setActiveTool(null);
    if (preset.view && preset.view !== view) selectView(preset.view);
  };

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA" || target.isContentEditable)) {
        return;
      }
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "z") {
        e.preventDefault();
        if (cam.current.editing) return;
        if (e.shiftKey) redo();
        else undo();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [undo, redo]);

  const active = activeTool ? TOOLS.find((t) => t.id === activeTool) : null;
  const measured = active && active.kind !== "symmetry" ? measuredEffect(rig, active.id, values[active.id]) : null;
  const afterMat = showDiff ? diffMat : baseMat;

  const timingBreakdown = useMemo(
    () => buildTimingBreakdown(head.resp?.timings),
    [head.resp?.timings],
  );
  const modeUsedLabel = formatModeUsed(head.resp?.mode_used);

  const exportRef = useRef<HTMLDetailsElement>(null);
  const closeExportMenu = () => {
    if (exportRef.current) exportRef.current.open = false;
  };

  const doExport = async () => {
    closeExportMenu();
    setBusy("Dışa aktarılıyor…");
    const exportBefore = before.clone();
    const exportAfter = after.clone();
    try {
      await exportZip(head, exportBefore, exportAfter, values, {
        kaynak: head.source,
        job_id: head.resp?.job_id ?? null,
        sure_sn: timing ? Number((timing.totalMs / 1000).toFixed(1)) : null,
      });
    } finally {
      exportBefore.dispose();
      exportAfter.dispose();
      setBusy(null);
    }
  };
  const doPafta = async (fmt: "png" | "pdf") => {
    closeExportMenu();
    setBusy("Pafta hazırlanıyor…");
    const exportBefore = before.clone();
    const exportAfter = after.clone();
    try {
      await makePafta(
        {
          head,
          before: exportBefore,
          after: exportAfter,
          rig,
          values,
          material: baseMat,
          look,
          perspective,
          measurements: { before: mBefore, after: mAfter },
        },
        fmt,
      );
    } finally {
      exportBefore.dispose();
      exportAfter.dispose();
      setBusy(null);
    }
  };

  const groups = {
    bridge: { label: "Burun sırtı", ids: ["hump", "dorsumWidth", "radix"] },
    tip: { label: "Burun ucu", ids: ["tipProjection", "tipRotation", "tipWidth"] },
    wings: { label: "Kanatlar", ids: ["alarBase", "alarFlare", "columella"] },
  };

  const renderSlider = (tool: ToolDef) => (
    <Slider
      key={tool.id}
      def={tool}
      value={values[tool.id]}
      active={activeTool === tool.id}
      disabled={readOnly}
      onFocusTool={focusTool}
      onChange={(value) => {
        const next = { ...valuesRef.current, [tool.id]: value };
        valuesRef.current = next;
        setValues(next);
      }}
      onCommit={() => commit(valuesRef.current)}
      onReset={() => {
        // Çift tıklamada stale closure'a düşmemek için sıfırlanan değer doğrudan commit edilir
        const next = resetSingleTool(valuesRef.current, tool.id);
        valuesRef.current = next;
        setValues(next);
        commit(next);
      }}
    />
  );

  const visibleTools =
    tab === "all"
      ? TOOLS
      : tab === "measurements"
        ? []
        : TOOLS.filter((tool) => groups[tab].ids.includes(tool.id));
  const selectTab = (next: typeof tab) => {
    setTab(next);
    setDrawerOpen(true);
  };

  const actionsHost = typeof document !== "undefined" ? document.getElementById("studio-editor-actions") : null;
  const exportActions = (
    <details ref={exportRef} className="workbench-export">
      <summary>
        Dışa aktar <span aria-hidden="true">↗</span>
      </summary>
      <div>
        <button type="button" onClick={doExport} disabled={!!busy}>
          3D model + JSON
        </button>
        <button type="button" onClick={() => doPafta("png")} disabled={!!busy}>
          Pafta PNG
        </button>
        <button type="button" onClick={() => doPafta("pdf")} disabled={!!busy}>
          Pafta PDF
        </button>
      </div>
    </details>
  );

  const updateCurtain = (event: React.PointerEvent<HTMLDivElement>) => {
    const bounds = event.currentTarget.parentElement!.getBoundingClientRect();
    setCurtain(Math.max(0, Math.min(100, ((event.clientX - bounds.left) / bounds.width) * 100)));
  };
  const perspectiveTitle =
    head.photoDistance !== undefined
      ? `Fotoğraf gibi: çekim mesafesi (~${Math.round(head.photoDistance * 100)} cm); Klinik (uzak): standart klinik mesafe (50 cm)`
      : "Fotoğraf gibi: telefon fotoğrafı mesafesi (sunucu modellerinde); Klinik (uzak): standart klinik mesafe (50 cm)";

  return (
    <main className="workbench" aria-label="Simülasyon düzenleyicisi">
      <h1 className="sr-only">Simülasyon Stüdyosu — model düzenleme</h1>
      {actionsHost ? (
        createPortal(exportActions, actionsHost)
      ) : (
        <div className="workbench-export-fallback">{exportActions}</div>
      )}

      <section
        ref={viewer}
        className={`workbench-viewer${fullscreen ? " is-fullscreen" : ""}`}
        aria-label="3D karşılaştırma alanı"
      >
        <div className="workbench-left-rail">
          <DesignSlots state={designs.state} onSelect={(selection) => { cam.current.cancelEdit?.(); setDirectEdit(false); designs.select(selection); setActiveTool(null); setSelectedTemplateId(null); }} onRename={designs.rename} onSave={designs.save} storageStatus={designs.storageStatus} />
          <div className="workbench-left-actions" role="group" aria-label="Model düzenleme araçları">
            <button type="button" className="direct-edit-toggle" aria-label="3B tut-çek düzenleme" aria-pressed={directEdit}
              disabled={!!busy || readOnly} title="Profilde kemer ve burun ucunu doğrudan sürükleyerek düzenleyin"
              onClick={() => {
                if (directEdit) setDirectEdit(false);
                else { setMode("side"); setDirectEdit(true); selectView(view === "left90" ? "left90" : "right90"); }
              }}>
              <svg viewBox="0 0 20 20" aria-hidden="true"><circle cx="6" cy="5" r="2" /><circle cx="14" cy="15" r="2" /><path d="m7.5 6.5 5 7M6 9v7M3 13l3 3 3-3M14 11V4M11 7l3-3 3 3" /></svg>
              <span>3B tut-çek</span>
            </button>
            <button type="button" className={`nose-catalog-trigger${selectedTemplate ? " has-selection" : ""}`} disabled={readOnly} aria-label="Burun şablonları kataloğunu aç" aria-haspopup="dialog" title={selectedTemplate ? `Seçilen stil: ${selectedTemplate.name}` : "Hazır burun stillerini keşfedin"} onClick={() => setCatalogOpen(true)}><svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><rect x="3" y="3" width="7" height="7" rx="2" /><rect x="14" y="3" width="7" height="7" rx="2" /><rect x="3" y="14" width="7" height="7" rx="2" /><rect x="14" y="14" width="7" height="7" rx="2" /></svg><span>Burun şablonları</span></button>
          </div>
        </div>
        <div className="workbench-viewport">
        <div className="workbench-cameras" role="group" aria-label="Referans görünüm">
          {VIEWS.map((item) => (
            <button
              key={item.id}
              type="button"
              aria-pressed={view === item.id}
              onClick={() => selectView(item.id)}
            >
              {item.short}
            </button>
          ))}
        </div>

        <div className="workbench-view-tools">
          <div role="group" aria-label="Kamera hareketi" className="workbench-interaction">
            <button
              type="button"
              aria-label="Kamerayı döndür"
              aria-pressed={interaction === "rotate"}
              onClick={() => setInteraction("rotate")}
              title="Sürükleyerek döndür"
            >
              <svg viewBox="0 0 24 24" fill="none" aria-hidden="true">
                <path d="M20 9a8 8 0 1 0 0 6M20 4v5h-5" />
              </svg>
              <span>Döndür</span>
            </button>
            <button
              type="button"
              aria-label="Kamerayı taşı"
              aria-pressed={interaction === "pan"}
              onClick={() => setInteraction("pan")}
              title="Sürükleyerek yukarı, aşağı veya yanlara taşı"
            >
              <svg viewBox="0 0 24 24" fill="none" aria-hidden="true">
                <path d="M12 3v18M3 12h18M8 7l4-4 4 4M8 17l4 4 4-4M7 8l-4 4 4 4M17 8l4 4-4 4" />
              </svg>
              <span>Taşı</span>
            </button>
          </div>
          <button
            type="button"
            className="workbench-view-action"
            aria-label="Kamerayı ortala"
            title="Kamerayı seçili görünüme geri getir"
            onClick={() => selectView(view)}
          >
            <svg viewBox="0 0 24 24" fill="none" aria-hidden="true">
              <path d="M8 3H3v5M16 3h5v5M3 16v5h5M21 16v5h-5" />
              <circle cx="12" cy="12" r="3" />
            </svg>
          </button>
          <div className="workbench-interaction workbench-head-mode" role="group" aria-label="Kafa görünümü">
            {(["full", "hairless", "face"] as HeadDisplayMode[]).map((m) => (
              <button
                key={m}
                type="button"
                aria-pressed={headDisplay === m}
                disabled={m === "hairless" && !head.hairOffsets}
                onClick={() => updateHeadDisplay(m)}
                title={
                  m === "full"
                    ? "Tam kafa (saçla birlikte)"
                    : m === "hairless"
                      ? head.hairOffsets
                        ? "Saç hacmi çıkarılmış kafa"
                        : "Bu modelde saç katmanı yok — yeniden üretilen modellerde çalışır"
                      : "Yalnız yüz: kulak arkası ve ense yumuşakça gizlenir"
                }
              >
                {m === "full" ? "Tam" : m === "hairless" ? "Saçsız" : "Yüz"}
              </button>
            ))}
          </div>
          <button
            ref={fullscreenTrigger}
            type="button"
            className="workbench-view-action workbench-fullscreen"
            aria-label={fullscreen ? "Tam ekrandan çık" : "Tam ekran"}
            aria-pressed={fullscreen}
            title={fullscreen ? "Tam ekrandan çık (Esc)" : "Görünümü tam ekran aç"}
            onClick={() => void toggleFullscreen()}
          >
            <svg viewBox="0 0 24 24" fill="none" aria-hidden="true">
              <path
                d={
                  fullscreen
                    ? "M3 8h5V3M16 3v5h5M8 21v-5H3M21 16h-5v5"
                    : "M8 3H3v5M16 3h5v5M3 16v5h5M21 16v5h-5"
                }
              />
            </svg>
            <span>{fullscreen ? "Çık" : "Tam ekran"}</span>
          </button>
        </div>

        {(timingBreakdown.length > 0 || head.resp?.fallback_notice) && (
          <div className="workbench-meta-bar">
            {head.resp?.fallback_notice && (
              <span role="status" className="workbench-fallback-badge">
                {head.resp.fallback_notice}
              </span>
            )}
            {timingBreakdown.length > 0 && (
              <details className="workbench-timing">
                <summary>
                  <span>Süre detayı</span>
                  {modeUsedLabel && <span className="workbench-timing-mode">({modeUsedLabel})</span>}
                  <span className="workbench-timing-caret" aria-hidden="true">▾</span>
                </summary>
                <div className="workbench-timing-panel">
                  <div className="workbench-timing-head">
                    <span>Aşama süreleri</span>
                    {modeUsedLabel && <span className="workbench-mode-chip">mod: {modeUsedLabel}</span>}
                  </div>
                  {timing && (
                    <div className="workbench-timing-total">
                      <span>Yüklemeden modele</span>
                      <span>{formatSecondsTr(timing.totalMs / 1000)} sn</span>
                    </div>
                  )}
                  <dl>
                    {timingBreakdown.map((item) => (
                      <div key={item.key} className={item.key === "total" ? "is-total" : ""}>
                        <dt title={item.key}>{item.label}</dt>
                        <dd>{item.formatted}</dd>
                      </div>
                    ))}
                  </dl>
                </div>
              </details>
            )}
          </div>
        )}

        <div className="workbench-stage">
          {mode === "side" ? (
            <div className="workbench-side">
              <div>
                <HeadCanvas
                  transparent
                  id="before"
                  geometry={before}
                  material={baseMat}
                  cam={cam}
                  look={look}
                  fov={viewFov}
                  interaction={interaction}
                  overlay={showMeasure ? <MeasureOverlay m={mBefore} color="#64748b" /> : null}
                />
              </div>
              <div>
                <HeadCanvas
                  transparent
                  id="after"
                  geometry={after}
                  material={afterMat}
                  cam={cam}
                  look={look}
                  fov={viewFov}
                  interaction={interaction}
                  ghostGeometry={showGhost ? before : null}
                  faceFade={ghostFaceFade}
                  overlay={<>
                    {showMeasure && <MeasureOverlay m={mAfter} />}
                    {directEdit && !busy && !readOnly && <NoseHandles rig={rig} positions={afterDisplayPos} values={values} cam={cam}
                      getValues={() => valuesRef.current}
                      onPreview={previewDirectEdit} onCommit={commit}
                      onBegin={(kind) => { setActiveTool(kind === "hump" ? "hump" : "tipProjection"); setTab(kind === "hump" ? "bridge" : "tip"); }} />}
                  </>}
                />
              </div>
            </div>
          ) : (
            <>
              <div
                className="workbench-render workbench-after"
                style={{ "--curtain-position": `${curtain}%` } as React.CSSProperties}
              >
                <HeadCanvas
                  transparent
                  id="after"
                  geometry={after}
                  material={afterMat}
                  cam={cam}
                  look={look}
                  fov={viewFov}
                  interaction={interaction}
                  ghostGeometry={showGhost ? before : null}
                  faceFade={ghostFaceFade}
                  overlay={showMeasure ? <MeasureOverlay m={mAfter} /> : null}
                />
              </div>
              <div className="workbench-render" style={{ clipPath: `inset(0 ${100 - curtain}% 0 0)` }}>
                <HeadCanvas
                  transparent
                  id="before"
                  geometry={before}
                  material={baseMat}
                  cam={cam}
                  look={look}
                  fov={viewFov}
                  interaction={interaction}
                  overlay={showMeasure ? <MeasureOverlay m={mBefore} color="#64748b" /> : null}
                />
              </div>
              <div
                className="workbench-curtain"
                style={{ left: `${curtain}%` }}
                role="slider"
                tabIndex={0}
                aria-label="Öncesi sonrası perdesi"
                aria-valuemin={0}
                aria-valuemax={100}
                aria-valuenow={Math.round(curtain)}
                aria-orientation="horizontal"
                onPointerDown={(event) => {
                  event.currentTarget.setPointerCapture(event.pointerId);
                  updateCurtain(event);
                }}
                onPointerMove={(event) => {
                  if (event.currentTarget.hasPointerCapture(event.pointerId)) updateCurtain(event);
                }}
                onPointerUp={(event) => event.currentTarget.releasePointerCapture(event.pointerId)}
                onKeyDown={(event) => {
                  const delta = event.key === "ArrowLeft" ? -2 : event.key === "ArrowRight" ? 2 : 0;
                  if (delta || event.key === "Home" || event.key === "End") {
                    event.preventDefault();
                    setCurtain((value) =>
                      event.key === "Home"
                        ? 0
                        : event.key === "End"
                          ? 100
                          : Math.max(0, Math.min(100, value + delta)),
                    );
                  }
                }}
              >
                <span />
                <i aria-hidden="true">‹ ›</i>
              </div>
            </>
          )}
        </div>

        <span className="workbench-before">Öncesi</span>
        <span className="workbench-after-label">{designs.label}</span>

        <div className="workbench-compare" role="group" aria-label="Karşılaştırma modu">
          <button type="button" aria-pressed={mode === "side"} onClick={() => setMode("side")}>
            Yan yana
          </button>
          <button type="button" aria-pressed={mode === "curtain"} onClick={() => { setDirectEdit(false); setMode("curtain"); }}>
            Perde
          </button>
          <span className="workbench-compare-sep" aria-hidden="true" />
          <button
            type="button"
            aria-pressed={showGhost}
            onClick={() => setShowGhost((g) => !g)}
            title="Sonrası görünümünde öncesi burnu yarı saydam hayalet katman olarak gösterir"
          >
            Hayalet
          </button>
        </div>



        <button type="button" className="workbench-light-toggle" role="switch" aria-label="Yüzey ışığı"
          aria-checked={canAdjustSurfaceLight && surfaceLightEnabled} disabled={!canAdjustSurfaceLight}
          title={!surfaceLightAvailable ? "Yeni oluşturulan, fotoğraf dokulu modellerde kullanılabilir."
            : look !== "photo" ? "Yüzey ışığını ayarlamak için Fotoğraf görünümüne geçin."
              : surfaceLightEnabled ? "Göz parıltısını ve yüzey parlaklığını kapat" : "Göz parıltısını ve yüzey parlaklığını aç"}
          onClick={() => setSurfaceLightEnabled(value => !value)}>
          <svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><circle cx="12" cy="12" r="4" /><path d="M12 2v2M12 20v2M2 12h2M20 12h2M5 5l1.5 1.5M17.5 17.5 19 19M5 19l1.5-1.5M17.5 6.5 19 5" /></svg>
          <span>{canAdjustSurfaceLight ? surfaceLightEnabled ? "Işık açık" : "Işık kapalı" : "Yüzey ışığı"}</span>
        </button>
        <span className="workbench-source">
          {head.source === "demo"
            ? "Örnek model"
            : `İş ${head.resp?.job_id ?? ""} · ${head.resp?.mode_used === "full" ? "tam kalite" : "hızlı mod"}`}
          {timing ? ` · ${formatSecondsTr(timing.totalMs / 1000)} sn` : ""}
        </span>

        <button type="button" className="workbench-new" onClick={onNew}>
          Yeni fotoğraflar
        </button>

        <span className="sr-only" aria-live="polite">{selectedTemplate ? `Seçilen burun stili: ${selectedTemplate.name} modele uygulandı.` : ""}</span>
        <NoseTemplateCatalog open={catalogOpen} selectedId={selectedTemplateId} onClose={() => setCatalogOpen(false)} onSelect={selectTemplate} />
        </div>
      </section>

      <ResizableDrawer open={drawerOpen} onExpand={() => setDrawerOpen(true)}>
        <div className="drawer-toolbar">
          <div className="drawer-tabs" role="group" aria-label="Araç kategorileri">
            {(["bridge", "tip", "wings", "measurements", "all"] as const).map((key) => (
              <button
                key={key}
                type="button"
                aria-pressed={tab === key}
                onClick={() => selectTab(key)}
              >
                {key === "all" ? "Tüm araçlar" : key === "measurements" ? "Ölçümler" : groups[key].label}
              </button>
            ))}
          </div>
          <button
            type="button"
            className="drawer-toggle"
            aria-expanded={drawerOpen}
            aria-controls="workbench-controls"
            onClick={() => setDrawerOpen((value) => !value)}
          >
            <svg
              width="15"
              height="15"
              viewBox="0 0 20 20"
              fill="none"
              aria-hidden="true"
              style={{ transform: drawerOpen ? "rotate(180deg)" : "none" }}
            >
              <path d="m4 7 6 6 6-6" stroke="currentColor" strokeWidth="1.5" />
            </svg>
            {drawerOpen ? "Araçları gizle" : "Araçları göster"}
          </button>
        </div>

        <div id="workbench-controls" hidden={!drawerOpen}>
          {tab !== "measurements" && (
            <div className="drawer-presets" role="group" aria-label="Hazır profiller">
              <span className="drawer-presets-label">Hazır profiller</span>
              {CLINICAL_PRESETS.map((preset) => {
                const activePreset = areToolValuesEqual(values, buildPresetValues(preset));
                return (
                  <button
                    key={preset.id}
                    type="button"
                    aria-pressed={activePreset}
                    disabled={readOnly}
                    onClick={() => applyPreset(preset)}
                  >
                    {preset.label}
                  </button>
                );
              })}
            </div>
          )}

          {tab === "measurements" ? (
            <div className="drawer-measurements">
              <div className="drawer-measure-options">
                <label>
                  <input
                    type="checkbox"
                    checked={showMeasure}
                    onChange={(event) => setShowMeasure(event.target.checked)}
                  />
                  Ölçüm çizgileri
                </label>
                <label>
                  <input
                    type="checkbox"
                    checked={showDiff}
                    onChange={(event) => setShowDiff(event.target.checked)}
                  />
                  Fark haritası (mm)
                  {showDiff && (
                    <span className="drawer-diff-legend" aria-hidden="true">
                      <i />
                      <span>0 → 5 mm</span>
                    </span>
                  )}
                </label>

                {hasMap && (
                  <div
                    className="drawer-segmented"
                    role="group"
                    aria-label="Görünüm ışığı"
                    title="Fotoğraf: doku fotoğraftaki gibi; Stüdyo: 3D ışık"
                  >
                    {(["photo", "studio"] as Look[]).map((l) => (
                      <button
                        key={l}
                        type="button"
                        aria-pressed={look === l}
                        onClick={() => setLook(l)}
                      >
                        {l === "photo" ? "Fotoğraf" : "Stüdyo"}
                      </button>
                    ))}
                  </div>
                )}

                <div className="drawer-perspective-group" title={perspectiveTitle}>
                  <span className="drawer-opt-label">Perspektif:</span>
                  <div className="drawer-segmented" role="group" aria-label="Perspektif">
                    {(["photo", "clinical"] as PerspectiveMode[]).map((p) => (
                      <button
                        key={p}
                        type="button"
                        aria-pressed={perspective === p}
                        onClick={() => updatePerspective(p)}
                      >
                        {p === "photo" ? "Fotoğraf gibi" : "Klinik (uzak)"}
                      </button>
                    ))}
                  </div>
                </div>

                <div
                  className="drawer-perspective-group"
                  title="Tam: mevcut kafa; Saçsız: saç hacmi çıkarılmış kafatası; Sadece yüz: kulak arkasını yumuşakça gizler"
                >
                  <span className="drawer-opt-label">Kafa:</span>
                  <div className="drawer-segmented" role="group" aria-label="Kafa görünümü">
                    {(["full", "hairless", "face"] as HeadDisplayMode[]).map((m) => (
                      <button
                        key={m}
                        type="button"
                        aria-pressed={headDisplay === m}
                        onClick={() => updateHeadDisplay(m)}
                      >
                        {m === "full" ? "Tam" : m === "hairless" ? "Saçsız" : "Sadece yüz"}
                      </button>
                    ))}
                  </div>
                </div>
              </div>

              <MeasureCards before={mBefore} after={mAfter} />
              {showDiff && (
                <p className="drawer-note mt-1.5">
                  Fark haritası: gri 0 mm, yeşil 1,5 mm, turuncu 3 mm ve üzeri.
                </p>
              )}
            </div>
          ) : (
            <div className={`drawer-sliders ${tab === "all" ? "all-tools" : ""}`}>
              {visibleTools.map(renderSlider)}
            </div>
          )}

          <footer className="drawer-footer">
            <p className={`drawer-note ${surgicalWarn && tab !== "measurements" ? "is-warning" : ""}`} aria-live="polite">
              {busy || (readOnly ? "Orijinal görünüm. Düzenlemek için çalışma taslağını veya bir tasarımı seçin." : null) ||
                (surgicalWarn && tab !== "measurements"
                  ? `⚠ ${SURGICAL_LIMIT_WARNING}`
                  : active
                    ? `${active.hint}${measured !== null ? ` (modelde ölçülen: ${formatValue(measured, active.unit)})` : ""}`
                    : changes.length > 0
                      ? changes.map((c) => `${c.label} ${formatValue(c.value, c.unit)}`).join(" · ")
                      : "Bir aracı seçin; modeli her açıdan inceleyin.")}
            </p>
            <div className="drawer-history">
              <button type="button" onClick={undo} disabled={readOnly || !past.length}>
                ↶ Geri al
              </button>
              <button type="button" onClick={redo} disabled={readOnly || !future.length}>
                ↷ İleri al
              </button>
              <button type="button" onClick={reset} disabled={readOnly || changes.length === 0}>
                Sıfırla
              </button>
            </div>
          </footer>
        </div>
      </ResizableDrawer>

      {warnings.length > 0 && (
        <details className="workbench-warnings">
          <summary>{warnings.length} fotoğraf uyarısı</summary>
          <ul>
            {warnings.map((warning, index) => (
              <li key={index}>{warning}</li>
            ))}
          </ul>
        </details>
      )}
    </main>
  );
}
