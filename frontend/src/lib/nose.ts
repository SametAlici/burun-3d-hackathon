// Burun deformasyon motoru — saf matematik (three.js'e bağlı değil, birim testli).
//
// Çerçeve: FLAME kanonik — metre, y yukarı, z ileri (yüzün baktığı yön), x yatay.
// Her araç bir yer değiştirme alanıdır: Δp = s · w(p) · d(p). Ağırlık w, aracın çekirdek vertex'inde tam 1'dir,
// kenara doğru smoothstep ile 0'a iner. Böylece çekirdekteki yer değiştirme TANIM GEREĞİ kaydırıcı değerine eşittir
// (genişlik araçlarında: toplam genişlik değişimi = kaydırıcı değeri; her yan s/2).

export type Vec3 = [number, number, number];
export type ViewId = "front" | "right45" | "left45" | "right90" | "left90" | "bottom";

export interface Anchors {
  midX: number;
  tip: number;
  nasion: number;
  rhinion: number;
  supratip: number;
  subnasale: number;
  columella: number;
  alarBaseL: number; // +x tarafı (kişinin solu)
  alarBaseR: number; // -x tarafı (kişinin sağı)
  alarRimL: number;
  alarRimR: number;
  dorsumL: number;
  dorsumR: number;
}

export type ToolKind = "translate" | "lateral" | "rotate" | "symmetry" | "length";

export interface ToolDef {
  id: string;
  label: string;
  unit: "mm" | "°" | "%";
  min: number;
  max: number;
  step: number;
  view: ViewId;
  basic: boolean;
  kind: ToolKind;
  hint: string;
}

// Aralıklar şartnameden (Bölüm 6). Sıra = paneldeki sıra.
export const TOOLS: ToolDef[] = [
  { id: "hump", label: "Kemer", unit: "mm", min: -4, max: 2, step: 0.1, view: "right90", basic: true, kind: "translate", hint: "Burun sırtındaki kemeri azaltır (−) ya da artırır (+)." },
  { id: "tipProjection", label: "Uç çıkıklığı", unit: "mm", min: -4, max: 4, step: 0.1, view: "right90", basic: true, kind: "translate", hint: "Burun ucunu yüzden öne çıkarır ya da geri alır." },
  { id: "tipRotation", label: "Uç kalkıklığı", unit: "°", min: -15, max: 15, step: 0.5, view: "right90", basic: true, kind: "rotate", hint: "Burun ucunu yukarı kaldırır (+) ya da indirir (−)." },
  { id: "tipWidth", label: "Uç genişliği", unit: "mm", min: -3, max: 1, step: 0.1, view: "front", basic: true, kind: "lateral", hint: "Burun ucunu inceltir ya da genişletir." },
  { id: "alarBase", label: "Kanat tabanı", unit: "mm", min: -4, max: 2, step: 0.1, view: "bottom", basic: true, kind: "lateral", hint: "Burun kanatlarının yüze birleştiği genişlik." },
  { id: "dorsumWidth", label: "Sırt genişliği", unit: "mm", min: -2, max: 2, step: 0.1, view: "front", basic: true, kind: "lateral", hint: "Önden bakışta sırt çizgisinin genişliği." },
  { id: "radix", label: "Burun kökü", unit: "mm", min: -3, max: 3, step: 0.1, view: "right90", basic: false, kind: "translate", hint: "Gözler arasındaki başlangıç noktasının yüksekliği." },
  { id: "length", label: "Burun uzunluğu", unit: "mm", min: -5, max: 5, step: 0.1, view: "right90", basic: false, kind: "length", hint: "Kökten uca uzunluk." },
  { id: "columella", label: "Delikler arası köprü", unit: "mm", min: -3, max: 3, step: 0.1, view: "right90", basic: false, kind: "translate", hint: "Kolumellanın yandan görünürlüğü." },
  { id: "alarFlare", label: "Kanat açıklığı", unit: "mm", min: -2, max: 2, step: 0.1, view: "bottom", basic: false, kind: "lateral", hint: "Burun deliklerinin dışa açılması." },
  { id: "deviation", label: "Eğrilik düzeltme", unit: "%", min: 0, max: 100, step: 1, view: "front", basic: false, kind: "symmetry", hint: "Eğri burnu yüzün orta çizgisine getirir." },
  { id: "supratip", label: "Uç üstü çukurluğu", unit: "mm", min: -2, max: 2, step: 0.1, view: "right90", basic: false, kind: "translate", hint: "Burun ucunun hemen üstündeki hafif çukurluk." },
];

export const TOOL_BY_ID: Record<string, ToolDef> = Object.fromEntries(TOOLS.map((t) => [t.id, t]));

export type ToolValues = Record<string, number>;
export const zeroValues = (): ToolValues => Object.fromEntries(TOOLS.map((t) => [t.id, 0]));

// ------------------------------------------------------------------ yardımcılar

const MM = 0.001;
const smooth = (t: number) => (t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3 - 2 * t));
const get = (p: Float32Array, i: number): Vec3 => [p[3 * i], p[3 * i + 1], p[3 * i + 2]];
const dist = (a: Vec3, b: Vec3) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const norm = (a: Vec3): Vec3 => {
  const l = Math.hypot(a[0], a[1], a[2]) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
};

function argBest(n: number, ok: (i: number) => boolean, score: (i: number) => number): number {
  let best = -1;
  let bs = -Infinity;
  for (let i = 0; i < n; i++) {
    if (!ok(i)) continue;
    const s = score(i);
    if (s > bs) {
      bs = s;
      best = i;
    }
  }
  return best;
}

function nearest(pos: Float32Array, n: number, target: Vec3, ok: (i: number) => boolean = () => true): number {
  return argBest(n, ok, (i) => -dist(get(pos, i), target));
}

// ------------------------------------------------------------------ çapa noktaları (geometriden)

/**
 * Burun çapa noktalarını kanonik kafadan geometriyle bulur. `noseMask` (FLAME_masks "nose") varsa onu kullanır;
 * yoksa uca 35 mm'den yakın ve yeterince öndeki vertex'leri burun sayar.
 */
export function computeAnchors(pos: Float32Array, noseMask?: ArrayLike<number> | null): { anchors: Anchors; mask: Uint8Array } {
  const n = pos.length / 3;
  let mask = new Uint8Array(n);
  if (noseMask && noseMask.length > 0) for (let k = 0; k < noseMask.length; k++) mask[noseMask[k]] = 1;

  // Uç: maskede (yoksa orta hatta yakın) en öndeki nokta
  const hasMask = noseMask && noseMask.length > 0;
  let cx = 0;
  if (!hasMask) {
    let mn = Infinity, mx = -Infinity;
    for (let i = 0; i < n; i++) { mn = Math.min(mn, pos[3 * i]); mx = Math.max(mx, pos[3 * i]); }
    cx = (mn + mx) / 2;
  }
  const tip = argBest(n, (i) => (hasMask ? mask[i] === 1 : Math.abs(pos[3 * i] - cx) < 0.015), (i) => pos[3 * i + 2]);
  const T = get(pos, tip);
  const midX = T[0];

  if (!hasMask) {
    mask = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      const p = get(pos, i);
      if (dist(p, T) < 0.035 && p[2] > T[2] - 0.03 && p[1] < T[1] + 0.045 && p[1] > T[1] - 0.025) mask[i] = 1;
    }
  }

  const midline = (i: number, tol = 0.004) => Math.abs(pos[3 * i] - midX) < tol;
  // Nasion: orta hatta, ucun 25–60 mm üstünde, en geride (z en küçük) kalan nokta — kaşlar arası çukur
  const nasion = argBest(n, (i) => midline(i) && pos[3 * i + 1] > T[1] + 0.025 && pos[3 * i + 1] < T[1] + 0.06 && pos[3 * i + 2] > T[2] - 0.05,
    (i) => -pos[3 * i + 2]);
  // Subnasale: ucun 5–25 mm altında, orta hatta en geride kalan nokta (kolumella–dudak birleşimi)
  const subnasale = argBest(n, (i) => midline(i) && pos[3 * i + 1] < T[1] - 0.004 && pos[3 * i + 1] > T[1] - 0.025 && pos[3 * i + 2] > T[2] - 0.035,
    (i) => -pos[3 * i + 2]);
  const N = get(pos, nasion);
  const S = get(pos, subnasale);
  const onLine = (t: number) => nearest(pos, n, [midX, N[1] + (T[1] - N[1]) * t, N[2] + (T[2] - N[2]) * t + 0.002],
    (i) => midline(i, 0.005) && pos[3 * i + 2] > Math.min(N[2], T[2]) - 0.01);
  // Sırt noktalarını yüzeyde bulmak için: o yükseklikte orta hatta en öndeki vertex
  const dorsalAt = (t: number) => {
    const y = N[1] + (T[1] - N[1]) * t;
    return argBest(n, (i) => midline(i, 0.004) && Math.abs(pos[3 * i + 1] - y) < 0.003, (i) => pos[3 * i + 2]);
  };
  const rhinion = dorsalAt(0.5) >= 0 ? dorsalAt(0.5) : onLine(0.5);
  const supratip = dorsalAt(0.82) >= 0 ? dorsalAt(0.82) : onLine(0.82);
  const columella = nearest(pos, n, [midX, (T[1] + S[1]) / 2, (T[2] + S[2]) / 2 - 0.002], (i) => midline(i, 0.004));

  // Belirli yükseklik bandında (ve istenirse yeterince önde) orta hattan en uzak maske noktası
  const side = (sgn: number, yLo: number, yHi: number, zMin = -Infinity) => {
    const best = argBest(n, (i) => mask[i] === 1 && pos[3 * i + 1] >= yLo && pos[3 * i + 1] <= yHi &&
      pos[3 * i + 2] >= zMin && sgn * (pos[3 * i] - midX) > 0, (i) => sgn * (pos[3 * i] - midX));
    return best >= 0 ? best : argBest(n, (i) => mask[i] === 1 && pos[3 * i + 1] >= yLo && pos[3 * i + 1] <= yHi &&
      sgn * (pos[3 * i] - midX) > 0, (i) => sgn * (pos[3 * i] - midX));
  };
  const alarBaseL = side(1, S[1] - 0.004, S[1] + 0.008);
  const alarBaseR = side(-1, S[1] - 0.004, S[1] + 0.008);
  // Kanat kenarı (lobül): kanat tabanından daha önde kalan en dış nokta
  const alarRimL = side(1, S[1] + 0.002, T[1], S[2] - 0.004);
  const alarRimR = side(-1, S[1] + 0.002, T[1], S[2] - 0.004);
  const Rh = get(pos, rhinion);
  // Sırt çizgileri: sırtın üst yüzeyi (rhinion'un en çok 4 mm gerisi). FLAME burun maskesi yan duvarları da
  // kapsadığından bu filtre olmadan "sırt" yanaklara yakın çıkıyordu (gerçek kafada ±15 mm).
  const dorsumL = side(1, Rh[1] - 0.003, Rh[1] + 0.003, Rh[2] - 0.004);
  const dorsumR = side(-1, Rh[1] - 0.003, Rh[1] + 0.003, Rh[2] - 0.004);

  return {
    anchors: { midX, tip, nasion, rhinion, supratip, subnasale, columella, alarBaseL, alarBaseR, alarRimL, alarRimR, dorsumL, dorsumR },
    mask,
  };
}

// ------------------------------------------------------------------ araç alanları

export interface ToolField {
  def: ToolDef;
  w: Float32Array;          // vertex ağırlıkları [0,1]
  dir?: Vec3;               // translate/length yönü
  halfWidth?: number;       // lateral: çekirdeğin orta hatta uzaklığı (m)
  core?: [number, number];  // lateral: çekirdeğin sol/sağ en dış vertex'i (ölçüm için)
  pivot?: Vec3;             // rotate
  mirror?: Int32Array;      // symmetry: ayna vertex'i
}

export interface NoseRig {
  n: number;
  base: Float32Array;
  anchors: Anchors;
  mask: Uint8Array;
  maskSoft: Float32Array;   // maske içinde 1, dışında 3 mm'de 0'a iner
  fields: Record<string, ToolField>;
}

/** Merkezde Rc yarıçaplı plato (w=1), R'de 0. */
const falloff = (d: number, R: number, Rc: number) => (d <= Rc ? 1 : smooth(1 - (d - Rc) / (R - Rc)));

function radial(pos: Float32Array, n: number, c: Vec3, R: number, soft: Float32Array, Rc = 0): Float32Array {
  const w = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const s = soft[i];
    if (s <= 0) continue;
    w[i] = falloff(dist(get(pos, i), c), R, Rc) * s;
  }
  return w;
}

/** Simetrik çift çapa için: her iki çapadan uzaklığın küçüğü. */
function radialPair(pos: Float32Array, n: number, a: Vec3, b: Vec3, R: number, soft: Float32Array, Rc = 0): Float32Array {
  const w = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    if (soft[i] <= 0) continue;
    const p = get(pos, i);
    w[i] = falloff(Math.min(dist(p, a), dist(p, b)), R, Rc) * soft[i];
  }
  return w;
}

/** Ağırlığı ≥ 0.999 olan vertex'ler arasında orta hattın iki yanındaki en dış noktalar. */
function coreExtremes(pos: Float32Array, w: Float32Array, midX: number): [number, number, number] {
  let li = -1, ri = -1, lx = -Infinity, rx = Infinity;
  for (let i = 0; i < w.length; i++) {
    if (w[i] < 0.999) continue;
    const x = pos[3 * i];
    if (x > lx) { lx = x; li = i; }
    if (x < rx) { rx = x; ri = i; }
  }
  const half = li >= 0 && ri >= 0 ? (Math.abs(lx - midX) + Math.abs(rx - midX)) / 2 : 0.005;
  return [li, ri, Math.max(half, 0.002)];
}

export function buildRig(base: Float32Array, noseMask?: ArrayLike<number> | null): NoseRig {
  const n = base.length / 3;
  const { anchors: A, mask } = computeAnchors(base, noseMask);
  const P = (i: number) => get(base, i);
  const T = P(A.tip), N = P(A.nasion), S = P(A.subnasale), Rh = P(A.rhinion), St = P(A.supratip), Co = P(A.columella);

  // Maske sınırına işaretli uzaklık (içeride +, dışarıda −). Her araç kendi geçiş genişliğiyle yumuşatır:
  // soft(band) = sınırın band/2 içinden band/2 dışına smoothstep → basamak oluşmaz.
  const sd = new Float32Array(n).fill(-1);
  const near: number[] = [];
  for (let i = 0; i < n; i++) if (dist(P(i), T) < 0.08) near.push(i);
  const inMask = near.filter((i) => mask[i]);
  const outMask = near.filter((i) => !mask[i]);
  for (const i of near) {
    const p = P(i);
    let d = Infinity;
    for (const j of mask[i] ? outMask : inMask) {
      const q = 3 * j;
      const dd = (p[0] - base[q]) ** 2 + (p[1] - base[q + 1]) ** 2 + (p[2] - base[q + 2]) ** 2;
      if (dd < d) d = dd;
    }
    sd[i] = mask[i] ? Math.sqrt(d) : -Math.sqrt(d);
  }
  const soft = (band: number) => {
    const s = new Float32Array(n);
    for (let i = 0; i < n; i++) s[i] = smooth(0.5 + sd[i] / band);
    return s;
  };
  const maskSoft = soft(0.006);
  const wideSoft = soft(0.016);
  // Kök (nasion) maskenin dışında kalabilir: kök çevresine ayrıca yumuşak alan
  const rootSoft = new Float32Array(n);
  for (let i = 0; i < n; i++) rootSoft[i] = Math.max(maskSoft[i], smooth(1 - dist(P(i), N) / 0.012));

  const noseLen = Math.max(dist(N, T), 0.02);
  const fields: Record<string, ToolField> = {};
  const def = (id: string) => TOOL_BY_ID[id];

  // 1) Kemer: nasion→uç doğrusu üzerinde t≈0.5 çevresinde tümsek, orta hattan yana azalan
  {
    const w = new Float32Array(n);
    const axis = sub(T, N);
    const L2 = axis[0] ** 2 + axis[1] ** 2 + axis[2] ** 2;
    const halfW = Math.max(Math.abs(P(A.dorsumL)[0] - A.midX), 0.006);
    for (let i = 0; i < n; i++) {
      if (maskSoft[i] <= 0) continue;
      const p = P(i);
      const d = sub(p, N);
      const t = (d[0] * axis[0] + d[1] * axis[1] + d[2] * axis[2]) / L2;
      const along = smooth(1 - Math.abs(t - 0.5) / 0.36);
      const lateral = smooth(1 - Math.abs(p[0] - A.midX) / Math.max(halfW * 2.6, 0.009));
      // yalnız sırt yüzeyi (sırt çizgisinin 4 mm gerisinden önü)
      const tz = N[2] + (T[2] - N[2]) * t;
      const front = smooth(1 - (tz - p[2]) / 0.014);
      w[i] = along * lateral * front * maskSoft[i];
    }
    normalizeAt(w, A.rhinion);
    fields.hump = { def: def("hump"), w, dir: [0, 0, 1] };
  }
  // 2) Uç çıkıklığı: uç çevresi, ileri
  {
    const w = radial(base, n, T, 0.012, maskSoft, 0.002);
    normalizeAt(w, A.tip);
    fields.tipProjection = { def: def("tipProjection"), w, dir: [0, 0, 1] };
  }
  // 3) Uç kalkıklığı: uç + kolumella, subnasale'nin 4 mm gerisindeki pivot etrafında x ekseninde dönme
  {
    // Şartname: "burun ile üst dudak arasındaki açı değişir" → dönme merkezi subnasale; kolumella ve uç birlikte
    // döner, üst dudak (subnasale'nin altı) sabit kalır. Böylece nazolabial açı ≈ kaydırıcı değeri kadar değişir.
    const w = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      if (wideSoft[i] <= 0) continue;
      const p = P(i);
      const dTip = falloff(dist(p, T), 0.028, 0.003);
      const dCol = falloff(dist(p, Co), 0.015, 0.002);
      const aboveLip = smooth(0.5 + (p[1] - S[1]) / 0.005);
      w[i] = Math.max(dTip, dCol) * aboveLip * wideSoft[i];
    }
    normalizeAt(w, A.tip);
    fields.tipRotation = { def: def("tipRotation"), w, pivot: [A.midX, S[1], S[2]] };
  }
  // Genişlik araçları: plato çekirdek (w=1) + yumuşak kenar; çekirdeğin en dış noktaları s/2 kadar kayar
  const lateral = (id: string, w: Float32Array): ToolField => {
    const [li, ri, half] = coreExtremes(base, w, A.midX);
    return { def: def(id), w, halfWidth: half, core: [li, ri] };
  };
  // 4) Uç genişliği: uç lobülü
  fields.tipWidth = lateral("tipWidth", radial(base, n, T, 0.012, maskSoft, 0.0055));
  // 5) Kanat tabanı: iki alar taban çapası
  fields.alarBase = lateral("alarBase", radialPair(base, n, P(A.alarBaseL), P(A.alarBaseR), 0.009, maskSoft, 0.003));
  // 6) Sırt genişliği: sırt orta bölgesi (boyunca plato)
  {
    const w = new Float32Array(n);
    const axis = sub(T, N);
    const L2 = axis[0] ** 2 + axis[1] ** 2 + axis[2] ** 2;
    for (let i = 0; i < n; i++) {
      if (maskSoft[i] <= 0) continue;
      const d = sub(P(i), N);
      const t = (d[0] * axis[0] + d[1] * axis[1] + d[2] * axis[2]) / L2;
      w[i] = falloff(Math.abs(t - 0.5), 0.32, 0.1) * (mask[i] ? 1 : maskSoft[i]);
    }
    // Çekirdek = sırt çizgileri; onların ötesinde (yan duvarlar) etki 3,5 kat uzaklıkta sıfıra iner
    const dl = P(A.dorsumL), dr = P(A.dorsumR);
    const half = Math.max((Math.abs(dl[0] - A.midX) + Math.abs(dr[0] - A.midX)) / 2, 0.002);
    for (let i = 0; i < n; i++) if (w[i]) w[i] *= falloff(Math.abs(base[3 * i] - A.midX), half * 3.5, half);
    fields.dorsumWidth = { def: def("dorsumWidth"), w, halfWidth: half, core: [A.dorsumL, A.dorsumR] };
  }
  // 7) Kök: nasion çevresi, ileri
  {
    const w = radial(base, n, N, 0.013, rootSoft, 0.002);
    normalizeAt(w, A.nasion);
    fields.radix = { def: def("radix"), w, dir: [0, 0, 1] };
  }
  // 8) Uzunluk: alt yarı (uç tarafı) kök→uç yönünde
  {
    const w = new Float32Array(n);
    const axis = sub(T, N);
    const L2 = axis[0] ** 2 + axis[1] ** 2 + axis[2] ** 2;
    for (let i = 0; i < n; i++) {
      if (wideSoft[i] <= 0) continue;
      const d = sub(P(i), N);
      const t = (d[0] * axis[0] + d[1] * axis[1] + d[2] * axis[2]) / L2;
      w[i] = smooth((t - 0.2) / 0.75) * falloff(dist(P(i), T), 0.03, 0.004) * wideSoft[i];
    }
    normalizeAt(w, A.tip);
    fields.length = { def: def("length"), w, dir: norm(sub(T, N)) };
  }
  // 9) Kolumella: aşağı (+ = daha görünür, kolumella aşağı iner)
  {
    const w = radial(base, n, Co, 0.007, maskSoft, 0.0015);
    normalizeAt(w, A.columella);
    fields.columella = { def: def("columella"), w, dir: [0, -1, 0] };
  }
  // 10) Kanat açıklığı: alar kenarlar
  fields.alarFlare = lateral("alarFlare", radialPair(base, n, P(A.alarRimL), P(A.alarRimR), 0.008, maskSoft, 0.0025));
  // 11) Eğrilik: ayna eşlemesiyle orta hatta simetrileştirme
  {
    const w = new Float32Array(n);
    const mirror = new Int32Array(n).fill(-1);
    const cand: number[] = [];
    for (let i = 0; i < n; i++) if (maskSoft[i] > 0) cand.push(i);
    for (const i of cand) {
      const p = P(i);
      const r: Vec3 = [2 * A.midX - p[0], p[1], p[2]];
      let best = -1, bd = Infinity;
      for (const j of cand) {
        const d = dist(r, P(j));
        if (d < bd) { bd = d; best = j; }
      }
      if (bd < 0.004) { mirror[i] = best; w[i] = maskSoft[i]; }
    }
    fields.deviation = { def: def("deviation"), w, mirror };
  }
  // 12) Uç üstü çukurluğu: supratip, geri (+ = daha derin çukur)
  {
    const w = radial(base, n, St, 0.007, maskSoft, 0.0015);
    normalizeAt(w, A.supratip);
    fields.supratip = { def: def("supratip"), w, dir: [0, 0, -1] };
  }

  void noseLen;
  void Rh;
  return { n, base, anchors: A, mask, maskSoft, fields };
}

function normalizeAt(w: Float32Array, core: number) {
  const m = w[core] > 1e-6 ? w[core] : Math.max(...w);
  if (m > 0) for (let i = 0; i < w.length; i++) w[i] = Math.min(1, w[i] / m);
}

// ------------------------------------------------------------------ uygula

/** Araç değerlerini uygula → yeni konumlar (Float32Array, base ile aynı uzunlukta). */
export function applyTools(rig: NoseRig, values: ToolValues, out?: Float32Array): Float32Array {
  const { n, base, fields, anchors: A } = rig;
  const p = out ?? new Float32Array(base.length);
  p.set(base);

  // 1) Öteleme türü araçlar (orijinal konumdan hesaplanır, toplanır)
  for (const id of ["hump", "tipProjection", "radix", "length", "columella", "supratip"]) {
    const v = values[id] ?? 0;
    if (!v) continue;
    const f = fields[id];
    const s = v * MM;
    const d = f.dir!;
    for (let i = 0; i < n; i++) {
      const w = f.w[i];
      if (!w) continue;
      p[3 * i] += s * w * d[0];
      p[3 * i + 1] += s * w * d[1];
      p[3 * i + 2] += s * w * d[2];
    }
  }
  // 2) Genişlik araçları: x yönünde ölçekleme; çekirdekte her yan s/2 → toplam genişlik s
  for (const id of ["tipWidth", "alarBase", "dorsumWidth", "alarFlare"]) {
    const v = values[id] ?? 0;
    if (!v) continue;
    const f = fields[id];
    const half = (v * MM) / 2;
    for (let i = 0; i < n; i++) {
      const w = f.w[i];
      if (!w) continue;
      const rel = (base[3 * i] - A.midX) / f.halfWidth!;
      const k = Math.max(-1, Math.min(1, rel));
      p[3 * i] += half * w * k;
    }
  }
  // 3) Uç kalkıklığı: pivot etrafında x ekseninde dönme (+ = uç yukarı)
  {
    const deg = values.tipRotation ?? 0;
    if (deg) {
      const f = fields.tipRotation;
      const [, py, pz] = f.pivot!;
      for (let i = 0; i < n; i++) {
        const w = f.w[i];
        if (!w) continue;
        const th = (deg * Math.PI / 180) * w;
        const y = p[3 * i + 1] - py, z = p[3 * i + 2] - pz;
        // atan2(y, z) açısı θ kadar artar → uç yukarı kalkar
        const c = Math.cos(th), s = Math.sin(th);
        p[3 * i + 1] = py + y * c + z * s;
        p[3 * i + 2] = pz - y * s + z * c;
      }
    }
  }
  // 4) Eğrilik düzeltme: p → lerp(p, simetrik(p), t)
  {
    const t = (values.deviation ?? 0) / 100;
    if (t) {
      const f = fields.deviation;
      const src = p.slice();
      for (let i = 0; i < n; i++) {
        const j = f.mirror![i];
        if (j < 0 || !f.w[i]) continue;
        const sx = (src[3 * i] + (2 * A.midX - src[3 * j])) / 2;
        const sy = (src[3 * i + 1] + src[3 * j + 1]) / 2;
        const sz = (src[3 * i + 2] + src[3 * j + 2]) / 2;
        const k = t * f.w[i];
        p[3 * i] += (sx - src[3 * i]) * k;
        p[3 * i + 1] += (sy - src[3 * i + 1]) * k;
        p[3 * i + 2] += (sz - src[3 * i + 2]) * k;
      }
    }
  }
  return p;
}

/** Bir aracın çekirdekte ölçülen etkisi (mm veya derece) — arayüzde "ölçülen" doğrulaması için. */
export function measuredEffect(rig: NoseRig, id: string, value: number): number {
  const vals = zeroValues();
  vals[id] = value;
  const p = applyTools(rig, vals);
  const A = rig.anchors;
  const g = (arr: Float32Array, i: number) => get(arr, i);
  switch (id) {
    case "hump": return (p[3 * A.rhinion + 2] - rig.base[3 * A.rhinion + 2]) / MM;
    case "tipProjection": return (p[3 * A.tip + 2] - rig.base[3 * A.tip + 2]) / MM;
    case "radix": return (p[3 * A.nasion + 2] - rig.base[3 * A.nasion + 2]) / MM;
    case "supratip": return -(p[3 * A.supratip + 2] - rig.base[3 * A.supratip + 2]) / MM;
    case "columella": return -(p[3 * A.columella + 1] - rig.base[3 * A.columella + 1]) / MM;
    case "length": return (dist(g(p, A.tip), g(p, A.nasion)) - dist(g(rig.base, A.tip), g(rig.base, A.nasion))) / MM;
    case "tipWidth": case "alarBase": case "dorsumWidth": case "alarFlare": {
      // çekirdeğin en dış iki vertex'i arasındaki genişlik değişimi
      const [li, ri] = rig.fields[id].core!;
      if (li < 0 || ri < 0) return 0;
      return ((p[3 * li] - p[3 * ri]) - (rig.base[3 * li] - rig.base[3 * ri])) / MM;
    }
    case "tipRotation": {
      const pv = rig.fields.tipRotation.pivot!;
      const ang = (q: Vec3) => Math.atan2(q[1] - pv[1], q[2] - pv[2]);
      return ((ang(g(p, A.tip)) - ang(g(rig.base, A.tip))) * 180) / Math.PI;
    }
    default: return value;
  }
}

/** Vertex başına yer değiştirme büyüklüğü (mm) — fark haritası için. */
export function displacementMm(rig: NoseRig, deformed: Float32Array): Float32Array {
  const d = new Float32Array(rig.n);
  for (let i = 0; i < rig.n; i++) d[i] = dist(get(deformed, i), get(rig.base, i)) / MM;
  return d;
}

/** Değişiklik listesi (JSON dışa aktarma). */
export function changeList(values: ToolValues) {
  return TOOLS.filter((t) => Math.abs(values[t.id] ?? 0) > 1e-9).map((t) => ({
    tool: t.id, label: t.label, value: Number((values[t.id] ?? 0).toFixed(2)), unit: t.unit,
  }));
}

export function formatValue(v: number, unit: string): string {
  const s = Math.abs(v) < 0.05 && unit !== "%" ? "0,0" : (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(unit === "%" ? 0 : 1).replace(".", ",");
  return `${s} ${unit}`;
}
