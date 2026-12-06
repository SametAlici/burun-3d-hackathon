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

/** Float32Array ön diliminin medyanını yerinde sıralayarak hesaplar. */
function medianOf(buf: Float32Array, len: number): number {
  if (len <= 0) return 0;
  const sub = buf.subarray(0, len);
  sub.sort();
  const mid = len >> 1;
  return len % 2 === 1 ? sub[mid] : (sub[mid - 1] + sub[mid]) / 2;
}

/**
 * Burun çapa noktalarını kanonik kafadan geometriyle bulur. `noseMask` (FLAME_masks "nose") varsa onu kullanır;
 * yoksa uca 35 mm'den yakın ve yeterince öndeki vertex'leri burun sayar.
 */
export function computeAnchors(pos: Float32Array, noseMask?: ArrayLike<number> | null): { anchors: Anchors; mask: Uint8Array } {
  const n = pos.length / 3;
  let mask = new Uint8Array(n);
  if (noseMask && noseMask.length > 0) for (let k = 0; k < noseMask.length; k++) mask[noseMask[k]] = 1;

  // Öne bakan yüz noktalarını ayırmak için tüm kafanın z-medyanı (kulaklar ve yan/arka saçlar dışlanır).
  const zBuf = new Float32Array(n);
  let zLen = 0, zMin = Infinity, zMax = -Infinity;
  for (let i = 0; i < n; i++) {
    const z = pos[3 * i + 2];
    if (!Number.isFinite(z)) continue;
    zBuf[zLen++] = z;
    if (z < zMin) zMin = z;
    if (z > zMax) zMax = z;
  }
  const zMedian = medianOf(zBuf, zLen);
  // z = zMedian ekvatorundaki kayan nokta asimetrisini ve kulak şeridini geçmek için küçük ileri pay
  const zCut = zMedian + (Number.isFinite(zMax - zMin) ? (zMax - zMin) * 0.05 : 0);

  // Dayanıklı yüz orta düzlemi: (min+max)/2 yerine öne bakan burun dışı noktaların x-medyanı.
  // Kulak hizalama (15 mm'ye kadar) veya asimetrik saç hacmi uçlarda kaldığı için orta hattı kaydırmaz.
  const hasMask = Boolean(noseMask && noseMask.length > 0);
  const xBuf = new Float32Array(n);
  const headCenter = (excludeMask: boolean) => {
    let xLen = 0;
    for (let i = 0; i < n; i++) {
      if (excludeMask && mask[i] === 1) continue;
      const x = pos[3 * i];
      const z = pos[3 * i + 2];
      if (Number.isFinite(x) && Number.isFinite(z) && z > zCut) xBuf[xLen++] = x;
    }
    if (xLen === 0) {
      for (let i = 0; i < n; i++) {
        if (excludeMask && mask[i] === 1) continue;
        const x = pos[3 * i];
        const z = pos[3 * i + 2];
        if (Number.isFinite(x) && Number.isFinite(z) && z > zMedian) xBuf[xLen++] = x;
      }
    }
    if (xLen === 0) {
      for (let i = 0; i < n; i++) {
        if (excludeMask && mask[i] === 1) continue;
        const x = pos[3 * i];
        if (Number.isFinite(x)) xBuf[xLen++] = x;
      }
    }
    return medianOf(xBuf, xLen);
  };
  let headMidX = headCenter(hasMask);
  // Uç: maskede (yoksa yüz orta hattı çevresinde) en öndeki nokta
  const tip = argBest(n, (i) => (hasMask ? mask[i] === 1 : Math.abs(pos[3 * i] - headMidX) < 0.015), (i) => pos[3 * i + 2]);
  const T = get(pos, tip);

  if (!hasMask) {
    mask = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      const p = get(pos, i);
      if (dist(p, T) < 0.035 && p[2] > T[2] - 0.03 && p[1] < T[1] + 0.045 && p[1] > T[1] - 0.025) mask[i] = 1;
    }
    headMidX = headCenter(true);
  }

  const faceMidline = (i: number, tol = 0.004) => Math.abs(pos[3 * i] - headMidX) < tol;
  // Nasion: yüz orta hattında, ucun 25–60 mm üstünde aşağıdan yukarı çıkarken kaş kemeri (glabella)
  // yükselmeden önceki ilk en gerideki (z minimum) çukur nokta. Küresel z-minimum alınırsa geriye
  // eğimli alın (T.y + 55–60 mm) yanlışlıkla nasion seçilebiliyordu.
  const findNasion = (tol: number): number => {
    const cands: number[] = [];
    for (let i = 0; i < n; i++) {
      if (
        faceMidline(i, tol) &&
        pos[3 * i + 1] > T[1] + 0.025 &&
        pos[3 * i + 1] < T[1] + 0.06 &&
        pos[3 * i + 2] > T[2] - 0.05
      ) {
        cands.push(i);
      }
    }
    if (cands.length === 0) return -1;
    cands.sort((a, b) => pos[3 * a + 1] - pos[3 * b + 1]);
    let best = cands[0];
    let bestY = pos[3 * best + 1];
    let bestZ = pos[3 * best + 2];
    for (let k = 1; k < cands.length; k++) {
      const idx = cands[k];
      const y = pos[3 * idx + 1];
      const z = pos[3 * idx + 2];
      if (z < bestZ) {
        best = idx;
        bestY = y;
        bestZ = z;
      } else if (y > bestY + 0.002 && z > bestZ + 0.001 && bestY > T[1] + 0.028) {
        // Profil glabellaya doğru ≥ 1 mm öne yükseldi → burun kökü çukuru geçildi, alına atlama.
        // Yalnız kök yüksekliğinde (ucun ≥ 28 mm üstü): belirgin kemerli burunda kemerin tepesi
        // aramanın alt ucuna denk gelirse kemer "kaş kemeri" sanılıp sırt ortası kök seçilmesin.
        break;
      }
    }
    return best;
  };
  const nTight = findNasion(0.0015);
  const nasion = nTight >= 0 ? nTight : findNasion(0.004);
  // Subnasale: ucun 5–25 mm altında, yüz orta hattında en geride kalan nokta (kolumella–dudak birleşimi)
  const findSubnasale = (tol: number) => argBest(n,
    (i) => faceMidline(i, tol) && pos[3 * i + 1] < T[1] - 0.004 && pos[3 * i + 1] > T[1] - 0.025 && pos[3 * i + 2] > T[2] - 0.035,
    (i) => -pos[3 * i + 2]);
  const subnasale = findSubnasale(0.0015) >= 0 ? findSubnasale(0.0015) : findSubnasale(0.004);
  const N = get(pos, nasion);
  const S = get(pos, subnasale);

  // Belirli yükseklik bandında (ve istenirse yeterince önde) referans eksenden en uzak maske noktası
  const side = (sgn: number, yLo: number, yHi: number, zMin = -Infinity, refX = headMidX) => {
    const best = argBest(n, (i) => mask[i] === 1 && pos[3 * i + 1] >= yLo && pos[3 * i + 1] <= yHi &&
      pos[3 * i + 2] >= zMin && sgn * (pos[3 * i] - refX) > 0, (i) => sgn * (pos[3 * i] - refX));
    return best >= 0 ? best : argBest(n, (i) => mask[i] === 1 && pos[3 * i + 1] >= yLo && pos[3 * i + 1] <= yHi &&
      sgn * (pos[3 * i] - refX) > 0, (i) => sgn * (pos[3 * i] - refX));
  };
  const alarBaseL = side(1, S[1] - 0.004, S[1] + 0.008);
  const alarBaseR = side(-1, S[1] - 0.004, S[1] + 0.008);

  // Simetri düzlemi: kanonik yüz merkezi + nasion + kanat tabanları ortalaması (eğri uçtan bağımsız)
  const midSamples: number[] = [headMidX];
  if (nasion >= 0 && Math.abs(N[0] - headMidX) < 0.003) midSamples.push(N[0]);
  if (alarBaseL >= 0 && alarBaseR >= 0) midSamples.push((pos[3 * alarBaseL] + pos[3 * alarBaseR]) / 2);
  const midX = midSamples.reduce((acc, v) => acc + v, 0) / midSamples.length;

  // Sırt ve kolumella çapaları: burun eğriyse gerçek sırt çizgisi (N→T) boyunca aranır
  const onLine = (t: number) => {
    const rx = N[0] + (T[0] - N[0]) * t;
    return nearest(pos, n, [rx, N[1] + (T[1] - N[1]) * t, N[2] + (T[2] - N[2]) * t + 0.002],
      (i) => Math.abs(pos[3 * i] - rx) < 0.005 && pos[3 * i + 2] > Math.min(N[2], T[2]) - 0.01);
  };
  // Sırt noktalarını yüzeyde bulmak için: N→T sırt eğimine dik (sagittal) dış normal boyunca en çıkıntılı vertex.
  // Ham z kullanıldığında y'de 2–3 mm daha aşağıda ve yana kaymış vertex'ler eğim yüzünden orta hattı yenebiliyordu.
  const dyNT = N[1] - T[1];
  const dzNT = T[2] - N[2];
  const lNT = Math.hypot(dyNT, dzNT) || 1;
  const nyOut = dzNT / lNT;
  const nzOut = dyNT / lNT;
  const dorsalAt = (t: number) => {
    const rx = N[0] + (T[0] - N[0]) * t;
    const y = N[1] + (T[1] - N[1]) * t;
    const tz = N[2] + (T[2] - N[2]) * t;
    return argBest(
      n,
      (i) => Math.abs(pos[3 * i] - rx) < 0.005 && Math.abs(pos[3 * i + 1] - y) < 0.003,
      (i) => (pos[3 * i + 1] - y) * nyOut + (pos[3 * i + 2] - tz) * nzOut,
    );
  };
  const rhinion = dorsalAt(0.5) >= 0 ? dorsalAt(0.5) : onLine(0.5);
  const supratip = dorsalAt(0.82) >= 0 ? dorsalAt(0.82) : onLine(0.82);
  const colX = (T[0] + S[0]) / 2;
  const colTarget: Vec3 = [colX, (T[1] + S[1]) / 2, (T[2] + S[2]) / 2 - 0.002];
  const colTight = nearest(pos, n, colTarget, (i) => Math.abs(pos[3 * i] - colX) < 0.002);
  const columella = colTight >= 0 ? colTight : nearest(pos, n, colTarget, (i) => Math.abs(pos[3 * i] - colX) < 0.005);

  // Kanat kenarı (lobül): kanat tabanından daha önde kalan en dış nokta
  const alarRimL = side(1, S[1] + 0.002, T[1], S[2] - 0.004, midX);
  const alarRimR = side(-1, S[1] + 0.002, T[1], S[2] - 0.004, midX);
  const Rh = get(pos, rhinion);
  // Sırt çizgileri: sırtın üst yüzeyi (rhinion'un en çok 4 mm gerisi). FLAME burun maskesi yan duvarları da
  // kapsadığından bu filtre olmadan "sırt" yanaklara yakın çıkıyordu (gerçek kafada ±15 mm).
  const dorsumL = side(1, Rh[1] - 0.003, Rh[1] + 0.003, Rh[2] - 0.004, Rh[0]);
  const dorsumR = side(-1, Rh[1] - 0.003, Rh[1] + 0.003, Rh[2] - 0.004, Rh[0]);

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
  shiftX?: Float32Array;    // symmetry: eğri burun eksenini yüz orta düzlemine çekme ofseti
}

/** Taban topolojisinde Taubin yumuşatma için sıkıştırılmış komşuluk grafiği (yalnız maskSoft > 0). */
export interface SmoothGraph {
  activeCount: number;
  ring: Int32Array;         // [0..activeCount-1] aktif vertex'ler, devamı 1-halka sınır komşuları
  weights: Float32Array;    // aktif vertex'lerin maskSoft değerleri
  adjOff: Int32Array;       // CSR ofsetleri (uzunluk: activeCount + 1)
  adjIdx: Int32Array;       // ring içindeki yerel komşu indeksleri
}

export type BaseTopology =
  | ArrayLike<number>
  | { index?: ArrayLike<number> | null; parents?: ArrayLike<number> | null };

export interface NoseRig {
  n: number;
  base: Float32Array;
  anchors: Anchors;
  mask: Uint8Array;
  maskSoft: Float32Array;   // maske içinde 1, dışında 3 mm'de 0'a iner
  fields: Record<string, ToolField>;
  smoothGraph: SmoothGraph | null;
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

/** Taban topolojisinden yalnız maskSoft > 0 vertex'ler için CSR komşuluk grafiği kurar. */
function buildSmoothGraph(
  n: number,
  maskSoft: Float32Array,
  topology?: BaseTopology | null,
): SmoothGraph | null {
  if (!topology) return null;
  let index: ArrayLike<number> | null = null;
  let parents: ArrayLike<number> | null = null;
  if (typeof (topology as ArrayLike<number>).length === "number") {
    index = topology as ArrayLike<number>;
  } else {
    const t = topology as { index?: ArrayLike<number> | null; parents?: ArrayLike<number> | null };
    index = t.index ?? null;
    parents = t.parents ?? null;
  }
  if (!index && !parents) return null;

  const active: number[] = [];
  const localId = new Int32Array(n).fill(-1);
  for (let i = 0; i < n; i++) {
    if (maskSoft[i] > 0) {
      localId[i] = active.length;
      active.push(i);
    }
  }
  const activeCount = active.length;
  if (activeCount === 0) return null;

  const adjSets: Set<number>[] = Array.from({ length: activeCount }, () => new Set<number>());
  const addEdge = (u: number, v: number) => {
    if (u === v || u < 0 || v < 0 || u >= n || v >= n) return;
    const lu = localId[u];
    const lv = localId[v];
    if (lu >= 0) adjSets[lu].add(v);
    if (lv >= 0) adjSets[lv].add(u);
  };

  // Alt bölümlenmiş FLAME mesh'inde her kenar orta noktası (s >= n) iki FLAME taban ucunu verir
  if (parents && parents.length >= 2 * n) {
    const nSub = Math.floor(parents.length / 2);
    for (let s = n; s < nSub; s++) {
      addEdge(parents[2 * s], parents[2 * s + 1]);
    }
  }
  // Doğrudan taban üçgenleri (alt bölümleme yoksa tüm üçgenler)
  if (index) {
    for (let f = 0; f + 2 < index.length; f += 3) {
      const a = index[f], b = index[f + 1], c = index[f + 2];
      if (a < n && b < n && c < n) {
        addEdge(a, b);
        addEdge(b, c);
        addEdge(c, a);
      }
    }
  }

  const ring = active.slice();
  let totalEdges = 0;
  for (let k = 0; k < activeCount; k++) {
    for (const v of adjSets[k]) {
      if (localId[v] < 0) {
        localId[v] = ring.length;
        ring.push(v);
      }
      totalEdges++;
    }
  }
  if (totalEdges === 0) return null;

  const adjOff = new Int32Array(activeCount + 1);
  const adjIdx = new Int32Array(totalEdges);
  const weights = new Float32Array(activeCount);
  let ptr = 0;
  for (let k = 0; k < activeCount; k++) {
    weights[k] = maskSoft[ring[k]];
    adjOff[k] = ptr;
    for (const v of adjSets[k]) adjIdx[ptr++] = localId[v];
  }
  adjOff[activeCount] = ptr;

  return { activeCount, ring: Int32Array.from(ring), weights, adjOff, adjIdx };
}

export function buildRig(
  base: Float32Array,
  noseMask?: ArrayLike<number> | null,
  topology?: BaseTopology | null,
): NoseRig {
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
  // 7) Kök: nasion çevresi, ileri — yukarıda (glabella/alın) dar, aşağıda (sırt) yumuşak geçişli anizotropik alan
  {
    const w = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const p = P(i);
      const dx = p[0] - N[0];
      const dy = p[1] - N[1];
      const dz = p[2] - N[2];
      // Yukarı (kaş arası/glabella) 6,2 mm'de 0'a iner; aşağı (burun sırtı) 12 mm'de; yan (göz pınarı) 10 mm'de
      const ry = dy > 0 ? 0.0062 : 0.012;
      const u = Math.hypot(dx / 0.01, dy / ry, dz / 0.012);
      w[i] = falloff(u, 1, 0.12);
    }
    normalizeAt(w, A.nasion);
    fields.radix = { def: def("radix"), w, dir: [0, 0, 1] };
  }
  // 8) Uzunluk: alt yarı (uç tarafı) kök→uç yönünde; üst dudak (subnasale altı) ve maske dışı sabit kalır
  {
    const w = new Float32Array(n);
    const axis = sub(T, N);
    const L2 = axis[0] ** 2 + axis[1] ** 2 + axis[2] ** 2;
    for (let i = 0; i < n; i++) {
      if (maskSoft[i] <= 0) continue;
      const p = P(i);
      const d = sub(p, N);
      const t = (d[0] * axis[0] + d[1] * axis[1] + d[2] * axis[2]) / L2;
      const aboveLip = smooth((p[1] - S[1] + 0.0015) / 0.009);
      w[i] = smooth((t - 0.2) / 0.75) * falloff(dist(p, T), 0.03, 0.004) * aboveLip * maskSoft[i];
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
  // 11) Eğrilik: burun eksenini yüz simetri düzlemine (A.midX) çekme + ayna simetrileştirme
  {
    const w = new Float32Array(n);
    const mirror = new Int32Array(n).fill(-1);
    const shiftX = new Float32Array(n);
    const cand: number[] = [];
    for (let i = 0; i < n; i++) if (maskSoft[i] > 0) cand.push(i);

    // Burun sırtı çapalarının yüz orta düzleminden yanal sapması (nasion ve subnasale yüz orta hattında 0 kabul edilir)
    const ridgePts = [
      { y: N[1], dx: 0 },
      { y: Rh[1], dx: Rh[0] - A.midX },
      { y: St[1], dx: St[0] - A.midX },
      { y: T[1], dx: T[0] - A.midX },
      { y: S[1], dx: 0 },
    ].sort((a, b) => a.y - b.y);
    const centerShift = (y: number): number => {
      if (ridgePts.length === 0) return 0;
      if (y <= ridgePts[0].y) return ridgePts[0].dx;
      const last = ridgePts[ridgePts.length - 1];
      if (y >= last.y) return last.dx;
      for (let k = 0; k < ridgePts.length - 1; k++) {
        const a = ridgePts[k], b = ridgePts[k + 1];
        if (y >= a.y && y <= b.y) {
          const dy = b.y - a.y;
          if (dy < 1e-6) return (a.dx + b.dx) / 2;
          return a.dx + (b.dx - a.dx) * smooth((y - a.y) / dy);
        }
      }
      return 0;
    };

    const centeredX = new Float32Array(n);
    for (const i of cand) {
      w[i] = maskSoft[i];
      shiftX[i] = -centerShift(base[3 * i + 1]);
      centeredX[i] = base[3 * i] + shiftX[i] * maskSoft[i];
    }
    for (const i of cand) {
      const r: Vec3 = [2 * A.midX - centeredX[i], base[3 * i + 1], base[3 * i + 2]];
      let best = -1, bd = Infinity;
      for (const j of cand) {
        const d = Math.hypot(r[0] - centeredX[j], r[1] - base[3 * j + 1], r[2] - base[3 * j + 2]);
        if (d < bd) { bd = d; best = j; }
      }
      if (bd < 0.006) mirror[i] = best;
    }
    fields.deviation = { def: def("deviation"), w, mirror, shiftX };
  }
  // 12) Uç üstü çukurluğu: supratip, geri (+ = daha derin çukur)
  {
    const w = radial(base, n, St, 0.007, maskSoft, 0.0015);
    normalizeAt(w, A.supratip);
    fields.supratip = { def: def("supratip"), w, dir: [0, 0, -1] };
  }

  const smoothGraph = buildSmoothGraph(n, maskSoft, topology);
  const rig: NoseRig = { n, base, anchors: A, mask, maskSoft, fields, smoothGraph };

  // Taubin yumuşatma dar çekirdekli araçlarda (ör. uç genişliği, kolumella) tepe genliğini hafifçe
  // düşürebilir; doğrusal ön-ölçekleme ile çekirdekte ölçülen etki kaydırıcı değerine birebir tutulur.
  if (smoothGraph) {
    for (const t of TOOLS) {
      if (t.kind === "symmetry") continue;
      const probe = t.kind === "rotate" ? 10 : 1;
      const measured = measuredEffect(rig, t.id, probe);
      if (Math.abs(measured) > 0.5 * probe) {
        const gain = probe / measured;
        if (Math.abs(gain - 1) > 0.005) {
          const clamped = Math.max(0.85, Math.min(1.2, gain));
          const w = fields[t.id].w;
          for (let i = 0; i < n; i++) w[i] *= clamped;
        }
      }
    }
  }

  void noseLen;
  return rig;
}

function normalizeAt(w: Float32Array, core: number) {
  const m = w[core] > 1e-6 ? w[core] : Math.max(...w);
  if (m > 0) for (let i = 0; i < w.length; i++) w[i] = Math.min(1, w[i] / m);
}

// ------------------------------------------------------------------ uygula

const TAUBIN_ITERS = 2;
const TAUBIN_LAMBDA = 0.3;
const TAUBIN_MU = -0.31;

/**
 * Yer değiştirme alanına (p - base) hacim koruyucu Taubin yumuşatma uygular.
 * Yalnız maskSoft > 0 vertex'ler maskSoft ağırlığıyla güncellenir; temel anatomi detayları bozulmaz.
 */
function taubinSmoothDisplacements(base: Float32Array, p: Float32Array, g: SmoothGraph): void {
  const { activeCount, ring, weights, adjOff, adjIdx } = g;
  const ringLen = ring.length;
  const dA = new Float32Array(ringLen * 3);
  const dB = new Float32Array(ringLen * 3);

  for (let k = 0; k < ringLen; k++) {
    const v = 3 * ring[k], o = 3 * k;
    dA[o] = p[v] - base[v];
    dA[o + 1] = p[v + 1] - base[v + 1];
    dA[o + 2] = p[v + 2] - base[v + 2];
  }
  // Sınır (maskSoft = 0) komşuları sabit kalır
  if (ringLen > activeCount) {
    dB.set(dA.subarray(activeCount * 3), activeCount * 3);
  }

  const pass = (src: Float32Array, dst: Float32Array, factor: number) => {
    for (let k = 0; k < activeCount; k++) {
      const start = adjOff[k], end = adjOff[k + 1];
      const deg = end - start;
      const o = 3 * k;
      if (deg === 0) {
        dst[o] = src[o];
        dst[o + 1] = src[o + 1];
        dst[o + 2] = src[o + 2];
        continue;
      }
      let ax = 0, ay = 0, az = 0;
      for (let e = start; e < end; e++) {
        const no = 3 * adjIdx[e];
        ax += src[no];
        ay += src[no + 1];
        az += src[no + 2];
      }
      const inv = 1 / deg;
      const f = factor * weights[k];
      dst[o] = src[o] + f * (ax * inv - src[o]);
      dst[o + 1] = src[o + 1] + f * (ay * inv - src[o + 1]);
      dst[o + 2] = src[o + 2] + f * (az * inv - src[o + 2]);
    }
  };

  for (let it = 0; it < TAUBIN_ITERS; it++) {
    pass(dA, dB, TAUBIN_LAMBDA);
    pass(dB, dA, TAUBIN_MU);
  }

  for (let k = 0; k < activeCount; k++) {
    const v = 3 * ring[k], o = 3 * k;
    p[v] = base[v] + dA[o];
    p[v + 1] = base[v + 1] + dA[o + 1];
    p[v + 2] = base[v + 2] + dA[o + 2];
  }
}

/** Araç değerlerini uygula → yeni konumlar (Float32Array, base ile aynı uzunlukta). */
export function applyTools(rig: NoseRig, values: ToolValues, out?: Float32Array): Float32Array {
  const { n, base, fields, anchors: A } = rig;
  const p = out ?? new Float32Array(base.length);
  p.set(base);
  let changed = false;

  // 1) Öteleme türü araçlar (orijinal konumdan hesaplanır, toplanır)
  for (const id of ["hump", "tipProjection", "radix", "length", "columella", "supratip"]) {
    const v = values[id] ?? 0;
    if (!v) continue;
    changed = true;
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
    changed = true;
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
      changed = true;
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
  // 4) Eğrilik düzeltme: önce yüz orta düzlemine (A.midX) çek, sonra simetrileştir
  {
    const t = (values.deviation ?? 0) / 100;
    if (t) {
      changed = true;
      const f = fields.deviation;
      const src = p.slice();
      const cen = src.slice();
      if (f.shiftX) {
        for (let i = 0; i < n; i++) {
          const wi = f.w[i];
          if (wi) cen[3 * i] = src[3 * i] + f.shiftX[i] * wi;
        }
      }
      for (let i = 0; i < n; i++) {
        const wi = f.w[i];
        if (!wi) continue;
        const j = f.mirror![i];
        let tx = cen[3 * i], ty = cen[3 * i + 1], tz = cen[3 * i + 2];
        if (j >= 0) {
          tx = (cen[3 * i] + (2 * A.midX - cen[3 * j])) / 2;
          ty = (cen[3 * i + 1] + cen[3 * j + 1]) / 2;
          tz = (cen[3 * i + 2] + cen[3 * j + 2]) / 2;
        }
        const k = t * wi;
        p[3 * i] = src[3 * i] + (tx - src[3 * i]) * k;
        p[3 * i + 1] = src[3 * i + 1] + (ty - src[3 * i + 1]) * k;
        p[3 * i + 2] = src[3 * i + 2] + (tz - src[3 * i + 2]) * k;
      }
    }
  }
  // 5) Taubin yumuşatma (2 yineleme, λ=0.3, μ=-0.31, yalnız maskSoft > 0)
  if (changed && rig.smoothGraph) {
    taubinSmoothDisplacements(base, p, rig.smoothGraph);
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
