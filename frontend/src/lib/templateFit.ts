/**
 * Burun şablonları → kişiye özgü araç değerleri.
 *
 * Şablonlar mutlak bir burun değil, hedeflerdir. Sırt kemeri kişinin modelinde ölçülüp hedef aralığa çekilir; uç/uzunluk/
 * genişlik ölçülü sabit değişimlerdir. Not: burun–dudak açısı ve Goode oranı gerçek FLAME kafalarda güvenilir çıkmadı
 * (ör. 60° / 133°), bu yüzden hedef olarak kullanılmaz (alanlar deneme için duruyor).
 * Araçlar kişinin kendi burnuna göre göreli çalıştığı için sabit değerler herkeste aynı şekli vermez (kemerli birinde
 * "düz profil" yetmez, düz birinde çukur açar). Burada her ölçüt için kişinin değeri aralığın dışındaysa ilgili araç,
 * kişinin kendi modeli üzerinde deforme edip ölçerek (sekant) aralığın en yakın ucuna çekilir; aralıktaysa dokunulmaz.
 */
import { applyTools, TOOLS, zeroValues, type Anchors, type NoseRig, type ToolValues } from "./nose";
import { computeMeasurements, type ExtraAnchors } from "./measure";

export interface TemplateTarget {
  /** Sırt kemeri (mm): rhinion'un nasion–uç doğrusuna göre öne çıkıntısı; + kemerli, − çukur */
  convexityMm?: [number, number];
  /** Burun–dudak açısı (°): büyük = kalkık uç */
  nasolabialDeg?: [number, number];
  /** Goode oranı (uç projeksiyonu / uzunluk) */
  goodeRatio?: [number, number];
  /** Uzunluk değişimi (kişinin kendi uzunluğuna göre oran, ör. −0.08 = %8 kısa) */
  lengthPct?: number;
  /** Doğrudan uygulanan araç değerleri (genişlikler vb.) */
  fixed?: Record<string, number>;
}

const MM = 0.001;
const get = (p: ArrayLike<number>, i: number): [number, number, number] => [p[3 * i], p[3 * i + 1], p[3 * i + 2]];

/** Sırt kemeri (mm): rhinion ve supratip arası en çıkık sırt noktasının nasion–uç doğrusuna dik (öne) uzaklığı. */
export function dorsalConvexityMm(pos: ArrayLike<number>, a: Anchors): number {
  const N = get(pos, a.nasion);
  const T = get(pos, a.tip);
  const dy = T[1] - N[1];
  const dz = T[2] - N[2];
  const l = Math.hypot(dy, dz) || 1;
  // y–z düzleminde doğruya dik, öne (z+) bakan birim vektör
  let ny = -dz / l;
  let nz = dy / l;
  if (nz < 0) { ny = -ny; nz = -nz; }
  const off = (i: number) => {
    const P = get(pos, i);
    return (P[1] - N[1]) * ny + (P[2] - N[2]) * nz;
  };
  return Math.max(off(a.rhinion), 0.5 * (off(a.rhinion) + off(a.supratip))) / MM;
}

const RANGE: Record<string, [number, number]> = Object.fromEntries(TOOLS.map((t) => [t.id, [t.min, t.max]]));
const clampTool = (id: string, v: number) => Math.min(RANGE[id][1], Math.max(RANGE[id][0], v));
/** Görsel güvenlik sınırları (aracın tam aralığından dar): şablon tek tıkla aşırı sonuç vermesin */
const SAFE: Record<string, [number, number]> = {
  hump: [-4, 2], tipRotation: [-10, 12], length: [-4, 4], tipProjection: [-3, 3],
};
const clampSafe = (id: string, v: number) => {
  const s = SAFE[id];
  const c = clampTool(id, v);
  return s ? Math.min(s[1], Math.max(s[0], c)) : c;
};

interface Metric {
  tool: string;
  measure: (p: Float32Array) => number;
  target: (cur: number) => number | null; // null → dokunma
}

/** Kişinin modeli için şablon araç değerlerini hesaplar. */
export function fitTemplate(rig: NoseRig, base: Float32Array, extra: ExtraAnchors, target: TemplateTarget): ToolValues {
  const vals: ToolValues = { ...zeroValues() };
  for (const [k, v] of Object.entries(target.fixed ?? {})) if (k in RANGE) vals[k] = clampTool(k, v);
  const a = rig.anchors;
  const m = (p: Float32Array) => computeMeasurements(p, a, extra);
  const inRange = (r: [number, number] | undefined) => (cur: number) =>
    !r ? null : cur < r[0] ? r[0] : cur > r[1] ? r[1] : null;
  const base0 = m(base);
  const metrics: Metric[] = [];
  if (target.convexityMm)
    metrics.push({ tool: "hump", measure: (p) => dorsalConvexityMm(p, a), target: inRange(target.convexityMm) });
  if (target.lengthPct)
    metrics.push({ tool: "length", measure: (p) => m(p).length, target: () => base0.length * (1 + target.lengthPct!) });
  if (target.nasolabialDeg)
    metrics.push({ tool: "tipRotation", measure: (p) => m(p).nasolabial, target: inRange(target.nasolabialDeg) });
  if (target.goodeRatio)
    metrics.push({ tool: "tipProjection", measure: (p) => m(p).goodeRatio, target: inRange(target.goodeRatio) });

  const evalAt = (tool: string, v: number, mf: (p: Float32Array) => number) => {
    const t = { ...vals, [tool]: v };
    return mf(applyTools(rig, t));
  };
  // Koordinat iniş: araçlar birbirini etkilediği için (uç kalkıklığı Goode'u değiştirir vb.) 3 tur
  for (let pass = 0; pass < 3; pass++) {
    for (const mt of metrics) {
      const cur = mt.measure(applyTools(rig, vals));
      const goal = mt.target(cur);
      if (goal === null || !Number.isFinite(goal) || !Number.isFinite(cur)) continue;
      // Sekant: x0 = mevcut, x1 = küçük adım
      let x0 = vals[mt.tool];
      let f0 = cur - goal;
      const step = mt.tool === "tipRotation" ? 2 : 0.5;
      let x1 = clampSafe(mt.tool, x0 + (f0 > 0 ? -step : step));
      let f1 = evalAt(mt.tool, x1, mt.measure) - goal;
      for (let it = 0; it < 6 && Math.abs(f1) > 1e-4; it++) {
        const den = f1 - f0;
        if (Math.abs(den) < 1e-9) break;
        const x2 = clampSafe(mt.tool, x1 - (f1 * (x1 - x0)) / den);
        if (Math.abs(x2 - x1) < 1e-3) { x1 = x2; break; }
        x0 = x1; f0 = f1; x1 = x2;
        f1 = evalAt(mt.tool, x1, mt.measure) - goal;
      }
      vals[mt.tool] = x1;
    }
  }
  // Kaydırıcı adımlarına yuvarla
  for (const t of TOOLS) {
    const s = t.step || 0.1;
    vals[t.id] = clampTool(t.id, Math.round(vals[t.id] / s) * s);
    if (Math.abs(vals[t.id]) < 1e-9) vals[t.id] = 0;
  }
  return vals;
}
