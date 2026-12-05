// Burun estetik ölçümleri (açılar ve mesafeler) — saf matematik.
// Çerçeve: FLAME kanonik — metre, y yukarı, z ileri, x yatay.

import type { Anchors, Vec3 } from "./nose";

export interface ExtraAnchors {
  glabella: number;
  lip: number;
}

export interface Measurements {
  nasofrontal: number;   // derece: glabella–nasion–uç açısı (ideal 115–130°)
  nasolabial: number;    // derece: kolumella–subnasale–üst dudak açısı (ideal 90–105°)
  tipProjection: number; // mm: ucun subnasale'ye göre ileri çıkıntısı (tip.z - subnasale.z)
  length: number;        // mm: nasion → uç mesafesi
  alarWidth: number;     // mm: |alarBaseL.x - alarBaseR.x|
  goodeRatio: number;    // Goode oranı: uç projeksiyonu / burun uzunluğu (ideal 0,55–0,60)
  points: {
    glabella: Vec3;
    nasion: Vec3;
    tip: Vec3;
    subnasale: Vec3;
    columella: Vec3;
    lip: Vec3;
    alarL: Vec3;
    alarR: Vec3;
  };
}

export type MeasureKey = keyof Omit<Measurements, "points">;
export type ClinicalStatus = "ideal" | "warn" | "extreme" | "none";

export interface ClinicalRange {
  min: number;
  max: number;
  extremeMin: number;
  extremeMax: number;
  rangeLabel: string;
  note?: string;
}

export const SURGICAL_LIMIT_WARNING = "Cerrahi sınırları zorluyor — hekim değerlendirmesi gerekir";

export const CLINICAL_RANGES: Partial<Record<MeasureKey, ClinicalRange>> = {
  nasofrontal: {
    min: 115,
    max: 130,
    extremeMin: 100,
    extremeMax: 145,
    rangeLabel: "115–130°",
  },
  nasolabial: {
    min: 90,
    max: 105,
    extremeMin: 75,
    extremeMax: 118,
    rangeLabel: "90–105°",
    note: "kadın 95–105°, erkek 90–95°",
  },
  goodeRatio: {
    min: 0.55,
    max: 0.60,
    extremeMin: 0.40,
    extremeMax: 0.72,
    rangeLabel: "0,55–0,60",
  },
};

const ANATOMICAL_LIMITS: Partial<Record<MeasureKey, [number, number]>> = {
  tipProjection: [10, 42],
  length: [30, 75],
  alarWidth: [18, 52],
};

/** Tek bir ölçümü klinik ideal aralığa ve cerrahi sınırlara göre değerlendirir. */
export function evaluateMeasure(key: MeasureKey, value: number): ClinicalStatus {
  const r = CLINICAL_RANGES[key];
  if (r) {
    if (value < r.extremeMin || value > r.extremeMax) return "extreme";
    if (value >= r.min && value <= r.max) return "ideal";
    return "warn";
  }
  const lim = ANATOMICAL_LIMITS[key];
  if (lim && (value < lim[0] || value > lim[1])) return "extreme";
  return "none";
}

/** NL > 118° veya herhangi bir ölçüm ideal aralıktan çok uzaksa uyarı verir. */
export function hasSurgicalLimitWarning(m: Measurements): boolean {
  if (m.nasolabial > 118) return true;
  const keys: MeasureKey[] = ["nasofrontal", "nasolabial", "goodeRatio", "tipProjection", "length", "alarWidth"];
  return keys.some((k) => evaluateMeasure(k, m[k]) === "extreme");
}

const MM = 0.001;
const RAD2DEG = 180 / Math.PI;

function getPoint(pos: Float32Array, idx: number): Vec3 {
  const o = 3 * idx;
  return [pos[o], pos[o + 1], pos[o + 2]];
}

function dist(a: Vec3, b: Vec3): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

function angleDeg(p1: Vec3, vertex: Vec3, p2: Vec3): number {
  const ux = p1[0] - vertex[0];
  const uy = p1[1] - vertex[1];
  const uz = p1[2] - vertex[2];
  const vx = p2[0] - vertex[0];
  const vy = p2[1] - vertex[1];
  const vz = p2[2] - vertex[2];
  const lu = Math.hypot(ux, uy, uz);
  const lv = Math.hypot(vx, vy, vz);
  if (lu < 1e-12 || lv < 1e-12) return 0;
  const cos = Math.max(-1, Math.min(1, (ux * vx + uy * vy + uz * vz) / (lu * lv)));
  return Math.acos(cos) * RAD2DEG;
}

function maxZInBand(
  base: Float32Array,
  midX: number,
  xTol: number,
  yMin: number,
  yMax: number,
): number {
  const n = base.length / 3;
  let best = -1;
  let bestZ = -Infinity;
  for (let i = 0; i < n; i++) {
    const o = 3 * i;
    const x = base[o];
    const y = base[o + 1];
    if (Math.abs(x - midX) >= xTol) continue;
    if (y < yMin || y > yMax) continue;
    const z = base[o + 2];
    if (z > bestZ) {
      bestZ = z;
      best = i;
    }
  }
  return best;
}

/**
 * Ölçümler için gereken ek çapa noktalarını (glabella ve üst dudak / labrale superius)
 * deforme edilmemiş temel model üzerinde bir kez bulur.
 */
export function findExtraAnchors(base: Float32Array, a: Anchors): ExtraAnchors {
  const nasionY = base[3 * a.nasion + 1];
  const subnasaleY = base[3 * a.subnasale + 1];

  let glabella = maxZInBand(base, a.midX, 4 * MM, nasionY + 6 * MM, nasionY + 25 * MM);
  if (glabella < 0) {
    glabella = maxZInBand(base, a.midX, 12 * MM, nasionY + 4 * MM, nasionY + 30 * MM);
  }
  if (glabella < 0) glabella = a.nasion;

  let lip = maxZInBand(base, a.midX, 4 * MM, subnasaleY - 18 * MM, subnasaleY - 4 * MM);
  if (lip < 0) {
    lip = maxZInBand(base, a.midX, 12 * MM, subnasaleY - 24 * MM, subnasaleY - 2 * MM);
  }
  if (lip < 0) lip = a.subnasale;

  return { glabella, lip };
}

/**
 * Verilen (temel veya deforme) konum dizisinden burun açı ve uzunluk ölçümlerini hesaplar.
 */
export function computeMeasurements(
  pos: Float32Array,
  a: Anchors,
  extra: ExtraAnchors,
): Measurements {
  const glabella = getPoint(pos, extra.glabella);
  const nasion = getPoint(pos, a.nasion);
  const tip = getPoint(pos, a.tip);
  const subnasale = getPoint(pos, a.subnasale);
  const columella = getPoint(pos, a.columella);
  const lip = getPoint(pos, extra.lip);
  const alarL = getPoint(pos, a.alarBaseL);
  const alarR = getPoint(pos, a.alarBaseR);

  // Nazofrontal ve nazolabial açılar klinikte profil (sagittal, y–z) düzleminde ölçülür → x bileşenini at.
  const sag = (p: Vec3): Vec3 => [0, p[1], p[2]];
  const tipProjection = (tip[2] - subnasale[2]) / MM;
  const length = dist(nasion, tip) / MM;
  const goodeRatio = length > 1e-6 ? tipProjection / length : 0;
  return {
    nasofrontal: angleDeg(sag(glabella), sag(nasion), sag(tip)),
    nasolabial: angleDeg(sag(columella), sag(subnasale), sag(lip)),
    tipProjection,
    length,
    alarWidth: Math.abs(alarL[0] - alarR[0]) / MM,
    goodeRatio,
    points: {
      glabella,
      nasion,
      tip,
      subnasale,
      columella,
      lip,
      alarL,
      alarR,
    },
  };
}
