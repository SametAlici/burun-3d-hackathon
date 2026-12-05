// Kafa verisi: render geometrisi (GLB vertex sırası) + kaynaklı (welded) ince mesh + FLAME taban noktaları.
//
// GLB vertex i → vmap[i] = ince (alt bölümlenmiş) mesh vertex'i. İnce mesh'in ilk nBase vertex'i FLAME
// noktalarıdır (burun araçları bunlarda hesaplanır); sonrakiler kenar noktalarıdır ve deformasyonu iki
// ebeveyninin (parents) ortalamasından alır. Alt bölümleme yoksa ince mesh = FLAME, parents = null.
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { absUrl, metaUrl, type JobMeta, type ReconResponse } from "./api";
import { makeDemoHead } from "./demoHead";
import { computeAnchors } from "./nose";
import { computePhotoDistance, frontTarget } from "./views";

export interface HeadData {
  geometry: THREE.BufferGeometry;   // render geometrisi (GLB sırası)
  material: THREE.Material;
  vmap: Int32Array;                 // GLB vertex → ince mesh vertex
  base: Float32Array;               // FLAME taban konumları (nBase*3), metre — araçlar burada hesaplanır
  subPos: Float32Array;             // ince mesh konumları (nSub*3)
  subIndex: Uint32Array;            // ince mesh üçgenleri
  parents: Int32Array | null;       // (2*nSub) kenar noktasının iki FLAME ebeveyni; null = alt bölümleme yok
  noseMask: number[] | null;
  source: "demo" | "server";
  glbUrl?: string;
  resp?: ReconResponse;
  /** Sunucu işinin meta.json kamerasından hesaplanan fotoğraf mesafesi (metre, [0,25, 0,6] aralığında). */
  photoDistance?: number;
}

export function skinMaterial(vertexColors = false): THREE.MeshStandardMaterial {
  return new THREE.MeshStandardMaterial({ color: vertexColors ? 0xffffff : 0xd9b4a2, vertexColors, roughness: 0.72, metalness: 0 });
}

export interface PhotoMaterialOptions {
  /** Model uzayında (metre, y yukarı) boyun alt sınırı; verilmezse boyun geçişi devre dışı kalır. */
  neckMinY?: number;
  /** Boyun yumuşak geçiş yüksekliği (metre; varsayılan ~1,8 cm). */
  neckFadeHeight?: number;
  /** Boyun geçişinin eriyeceği stüdyo arka plan rengi. */
  neckFadeColor?: THREE.ColorRepresentation;
}

export const STUDIO_BG_CENTER = "#ffffff";
export const STUDIO_BG_EDGE = "#eef2f6";
export const NECK_FADE_DEFAULT_COLOR = "#f6f8fa";
export const NECK_FADE_DEFAULT_HEIGHT = 0.018;

/** Geometrinin model uzayındaki en düşük y koordinatını (metre) döndürür. */
export function geometryMinY(geometry: THREE.BufferGeometry): number {
  if (!geometry.boundingBox) geometry.computeBoundingBox();
  const y = geometry.boundingBox?.min.y;
  return typeof y === "number" && Number.isFinite(y) ? y : -1e6;
}

/** Stüdyo radyal arka plan dokusu üretir (merkez #ffffff → kenarlar #eef2f6). */
export function createStudioBackgroundTexture(size = 256): THREE.CanvasTexture | null {
  if (typeof document === "undefined") return null;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  const cx = size * 0.5;
  const cy = size * 0.48;
  const grad = ctx.createRadialGradient(cx, cy, size * 0.08, cx, cy, size * 0.72);
  grad.addColorStop(0, STUDIO_BG_CENTER);
  grad.addColorStop(0.55, "#f9fbfd");
  grad.addColorStop(1, STUDIO_BG_EDGE);
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

/**
 * "Fotoğraf + derinlik" malzemesi. Doku fotoğrafın kendi ışığını taşır; ışıksız (emissive) gösterilince kamera
 * dönse de yüzeyde gölge değişmez ve yandan "karton maske" gibi görünür. Burada sahne ışıkları yok sayılır;
 * renk = doku × RGB sarmalı sıcak anahtar ışık (ön-bütünleşik SSS yaklaşımı) × sıcak kenar kararması
 * + çok hafif siluet kenar ışığı (rim) + alt ~1,8 cm boyun geçişi.
 * Kameraya bakan yüzeylerde parlaklık ≈ eski değerle aynı kalır (~%2 içinde); yatık ve gölgeli yüzeylerde
 * gri yerine sıcak cilt tonu oluşur. `depth` 0 = eski düz görünüm, 1 = varsayılan.
 */
export function photoMaterial(
  src: THREE.MeshStandardMaterial,
  depth = 1,
  gain = 1.18,
  options: PhotoMaterialOptions = {},
): THREE.MeshStandardMaterial {
  const m = src.clone();
  m.emissive = new THREE.Color(0, 0, 0);
  m.emissiveMap = null;
  m.roughness = 1;
  m.metalness = 0;
  const uDepth = { value: depth };
  const uGain = { value: gain };
  const uNeckMinY = {
    value: typeof options.neckMinY === "number" && Number.isFinite(options.neckMinY) ? options.neckMinY : -1e6,
  };
  const uNeckFadeHeight = { value: options.neckFadeHeight ?? NECK_FADE_DEFAULT_HEIGHT };
  const uNeckFadeColor = { value: new THREE.Color(options.neckFadeColor ?? NECK_FADE_DEFAULT_COLOR) };

  // Düzenleyici veya klonlar geometri değişimi sonrası uniform değerlerini güncelleyebilsin diye userData'da saklanır
  m.userData.photoDepth = uDepth;
  m.userData.photoGain = uGain;
  m.userData.neckMinY = uNeckMinY;
  m.userData.neckFadeHeight = uNeckFadeHeight;
  m.userData.neckFadeColor = uNeckFadeColor;
  m.userData.photoUniforms = {
    uPhotoDepth: uDepth,
    uPhotoGain: uGain,
    uNeckMinY,
    uNeckFadeHeight,
    uNeckFadeColor,
  };

  m.onBeforeCompile = (sh) => {
    sh.uniforms.uPhotoDepth = uDepth;
    sh.uniforms.uPhotoGain = uGain;
    sh.uniforms.uNeckMinY = uNeckMinY;
    sh.uniforms.uNeckFadeHeight = uNeckFadeHeight;
    sh.uniforms.uNeckFadeColor = uNeckFadeColor;

    sh.vertexShader = sh.vertexShader
      .replace("#include <common>", "#include <common>\nvarying float vPhotoLocalY;")
      .replace("#include <begin_vertex>", "#include <begin_vertex>\nvPhotoLocalY = position.y;");

    sh.fragmentShader = sh.fragmentShader
      .replace(
        "#include <common>",
        `#include <common>
uniform float uPhotoDepth;
uniform float uPhotoGain;
uniform float uNeckMinY;
uniform float uNeckFadeHeight;
uniform vec3 uNeckFadeColor;
varying float vPhotoLocalY;`,
      )
      .replace(
        "#include <opaque_fragment>",
        `{
          vec3 pn = normalize(normal);
          vec3 pv = normalize(vViewPosition);
          float ndv = clamp(dot(pn, pv), 0.0, 1.0);
          vec3 pl = normalize(vec3(-0.45, 0.55, 0.70));
          float ndl = dot(pn, pl);
          // Aşağı bakan yüzeyler (çene altı): dokuda gerçek gölge zaten var; üstten ışık bir kat daha karartınca
          // "çift çene" bandı oluşuyordu → yapay gölgeyi frenle
          float underChin = smoothstep(-0.15, -0.55, pn.y);
          ndl = mix(ndl, max(ndl, -0.10), underChin * 0.75);
          // RGB sarmalı gölgeleme (ön-bütünleşik SSS yaklaşımı): gölgeler gri yerine sıcak kırmızımsı tona gider
          vec3 wrapOff = vec3(0.50, 0.32, 0.20);
          vec3 wrapRgb = clamp((vec3(ndl) + wrapOff) / (vec3(1.0) + wrapOff), 0.0, 1.0);
          // Kameraya bakan yüzeyin parlaklığını önceki kalibrasyonla aynı tutacak şekilde yeniden normalize et
          vec3 wrapFront = clamp((vec3(pl.z) + wrapOff) / (vec3(1.0) + wrapOff), 0.0, 1.0);
          vec3 keyFrontRgb = vec3(0.70) + 0.38 * wrapFront;
          float frontLum = dot(keyFrontRgb, vec3(0.2126, 0.7152, 0.0722));
          float refKey = 0.70 + 0.38 * clamp((pl.z + 0.35) / 1.35, 0.0, 1.0);
          vec3 keyRgb = (vec3(0.70) + 0.38 * wrapRgb) * (refKey / max(frontLum, 1e-4));
          vec3 key = mix(vec3(1.0), keyRgb, uPhotoDepth);
          // Sıcak kenar kararması (gri 0.78 yerine sıcak ten gölgesi)
          float side = 1.0 - smoothstep(0.20, 0.85, ndv);
          vec3 edge = mix(vec3(1.0), vec3(0.82, 0.78, 0.76), side * uPhotoDepth);
          // Siluette çok hafif kenar (rim) ışığı: profili arka plandan ayırır, yukarı bakan yüzeyde biraz daha güçlü
          float upBias = mix(0.85, 1.25, clamp(pn.y * 0.5 + 0.5, 0.0, 1.0));
          float rim = pow(max(1.0 - ndv, 1e-4), 3.0) * 0.05 * upBias * uPhotoDepth;
          outgoingLight = diffuseColor.rgb * uPhotoGain * key * edge + vec3(rim);
          // Yumuşak üst sınır: 0.8 üstü tonlar sıkıştırılır → açık ten / parlak alın beyaza patlamaz
          vec3 hiPart = max(outgoingLight - 0.8, 0.0);
          outgoingLight = min(outgoingLight, vec3(0.8)) + hiPart / (1.0 + hiPart / 0.2);
          // Boyun yumuşak geçişi: en alt ~1,8 cm stüdyo arka planına erir (kesilmiş kenar yerine büst görünümü)
          float neckFade = uNeckFadeHeight > 0.0
            ? smoothstep(uNeckMinY, uNeckMinY + uNeckFadeHeight, vPhotoLocalY)
            : 1.0;
          outgoingLight = mix(uNeckFadeColor, outgoingLight, neckFade);
        }
        #include <opaque_fragment>`,
      );
  };
  m.customProgramCacheKey = () => "photo-depth-v2";
  return m;
}

/** Taban topolojisinde vertex normalleri (UV dikişlerinde gölge kırığı olmaması için). */
export function baseNormals(pos: Float32Array, index: Uint32Array, out?: Float32Array): Float32Array {
  const n = out ?? new Float32Array(pos.length);
  n.fill(0);
  for (let f = 0; f < index.length; f += 3) {
    const a = index[f] * 3, b = index[f + 1] * 3, c = index[f + 2] * 3;
    const e1x = pos[b] - pos[a], e1y = pos[b + 1] - pos[a + 1], e1z = pos[b + 2] - pos[a + 2];
    const e2x = pos[c] - pos[a], e2y = pos[c + 1] - pos[a + 1], e2z = pos[c + 2] - pos[a + 2];
    const nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
    for (const v of [a, b, c]) { n[v] += nx; n[v + 1] += ny; n[v + 2] += nz; }
  }
  for (let i = 0; i < n.length; i += 3) {
    const l = Math.hypot(n[i], n[i + 1], n[i + 2]) || 1;
    n[i] /= l; n[i + 1] /= l; n[i + 2] /= l;
  }
  return n;
}

/** FLAME noktalarındaki deformasyonu ince mesh'e taşır → ince mesh konumları. */
export function subPositions(head: HeadData, basePos: Float32Array): Float32Array {
  const nb = head.base.length / 3;
  const out = head.subPos.slice();
  for (let s = 0; s < nb; s++) {
    out[3 * s] += basePos[3 * s] - head.base[3 * s];
    out[3 * s + 1] += basePos[3 * s + 1] - head.base[3 * s + 1];
    out[3 * s + 2] += basePos[3 * s + 2] - head.base[3 * s + 2];
  }
  const par = head.parents;
  if (par) {
    const ns = head.subPos.length / 3;
    for (let s = nb; s < ns; s++) {
      const a = 3 * par[2 * s], b = 3 * par[2 * s + 1];
      for (let k = 0; k < 3; k++) {
        out[3 * s + k] += 0.5 * (basePos[a + k] - head.base[a + k] + basePos[b + k] - head.base[b + k]);
      }
    }
  }
  return out;
}

/** FLAME noktası başına skaler değeri (ör. mm fark) ince mesh'e taşır. */
export function subScalar(head: HeadData, perBase: Float32Array): Float32Array {
  const ns = head.subPos.length / 3, nb = head.base.length / 3;
  const out = new Float32Array(ns);
  out.set(perBase.subarray(0, Math.min(nb, ns)));
  const par = head.parents;
  if (par) for (let s = nb; s < ns; s++) out[s] = 0.5 * (perBase[par[2 * s]] + perBase[par[2 * s + 1]]);
  return out;
}

/** Taban konumlarını (deforme edilmiş) render geometrisine yazar, normalleri ince mesh'te günceller. */
export function writeToGeometry(head: HeadData, geom: THREE.BufferGeometry, basePos: Float32Array) {
  const pos = geom.getAttribute("position") as THREE.BufferAttribute;
  const nrm = geom.getAttribute("normal") as THREE.BufferAttribute;
  const sp = subPositions(head, basePos);
  const bn = baseNormals(sp, head.subIndex);
  const P = pos.array as Float32Array, N = nrm.array as Float32Array;
  const vm = head.vmap;
  for (let i = 0; i < vm.length; i++) {
    const j = vm[i] * 3;
    P[3 * i] = sp[j]; P[3 * i + 1] = sp[j + 1]; P[3 * i + 2] = sp[j + 2];
    N[3 * i] = bn[j]; N[3 * i + 1] = bn[j + 1]; N[3 * i + 2] = bn[j + 2];
  }
  pos.needsUpdate = true;
  nrm.needsUpdate = true;
  geom.computeBoundingSphere();
}

export function demoHead(): HeadData {
  const d = makeDemoHead();
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(d.positions.slice(), 3));
  geometry.setAttribute("normal", new THREE.BufferAttribute(new Float32Array(d.positions.length), 3));
  geometry.setAttribute("color", new THREE.BufferAttribute(d.colors, 3));
  geometry.setIndex(new THREE.BufferAttribute(d.index, 1));
  const n = d.positions.length / 3;
  const head: HeadData = {
    geometry, material: skinMaterial(true), vmap: Int32Array.from({ length: n }, (_, i) => i),
    base: d.positions, subPos: d.positions, subIndex: d.index, parents: null, noseMask: d.noseMask, source: "demo",
  };
  writeToGeometry(head, geometry, d.positions);
  return head;
}

async function fetchJson<T>(url: string, fallback: T): Promise<T> {
  try {
    const r = await fetch(url);
    return r.ok ? ((await r.json()) as T) : fallback;
  } catch {
    return fallback;
  }
}

export async function loadServerHead(apiBase: string, resp: ReconResponse): Promise<HeadData> {
  const glbUrl = absUrl(apiBase, resp.glb_url);
  const buf = await (await fetch(glbUrl)).arrayBuffer();
  const gltf = await new GLTFLoader().parseAsync(buf, "");
  let mesh: THREE.Mesh | null = null;
  gltf.scene.updateMatrixWorld(true);
  gltf.scene.traverse((o) => { if (!mesh && (o as THREE.Mesh).isMesh) mesh = o as THREE.Mesh; });
  if (!mesh) throw new Error("GLB içinde mesh yok");
  const m = mesh as THREE.Mesh;
  const geometry = (m.geometry as THREE.BufferGeometry).clone();
  geometry.applyMatrix4(m.matrixWorld);
  if (!geometry.getAttribute("normal")) geometry.computeVertexNormals();
  if (!geometry.index) {
    const cnt = geometry.getAttribute("position").count;
    geometry.setIndex(Array.from({ length: cnt }, (_, i) => i));
  }
  const nGlb = geometry.getAttribute("position").count;
  const vmapRaw = await fetchJson<number[]>(absUrl(apiBase, resp.vmap_url), []);
  const vmap = vmapRaw.length === nGlb ? Int32Array.from(vmapRaw) : Int32Array.from({ length: nGlb }, (_, i) => i);
  let nSub = 0;
  for (let i = 0; i < vmap.length; i++) nSub = Math.max(nSub, vmap[i] + 1);
  const P = geometry.getAttribute("position").array as Float32Array;
  const subPos = new Float32Array(nSub * 3);
  for (let i = 0; i < vmap.length; i++) {
    subPos[3 * vmap[i]] = P[3 * i]; subPos[3 * vmap[i] + 1] = P[3 * i + 1]; subPos[3 * vmap[i] + 2] = P[3 * i + 2];
  }
  const gi = geometry.index!.array;
  const subIndex = new Uint32Array(gi.length);
  for (let k = 0; k < gi.length; k++) subIndex[k] = vmap[gi[k]];
  // Alt bölümleme bilgisi (yoksa ince mesh = FLAME)
  const subdivUrl = absUrl(apiBase, resp.subdiv_url ?? resp.glb_url.replace(/head\.glb$/, "subdiv.json"));
  const sd = await fetchJson<{ n_base?: number; parents?: number[] }>(subdivUrl, {});
  let parents: Int32Array | null = null;
  let nBase = nSub;
  if (sd.parents && sd.n_base && sd.parents.length === 2 * nSub) {
    parents = Int32Array.from(sd.parents);
    nBase = sd.n_base;
  }
  const base = subPos.slice(0, nBase * 3);
  // İsteğe bağlı meta.json (kamera perspektifi için) regions.json ile paralel çekilir; hata yok sayılır
  const metaPath = resp.job_id
    ? metaUrl(apiBase, resp.job_id)
    : absUrl(apiBase, resp.glb_url.replace(/head\.glb$/, "meta.json"));
  const [regions, meta] = await Promise.all([
    fetchJson<{ nose_mask?: number[] }>(absUrl(apiBase, resp.regions_url), {}),
    fetchJson<JobMeta>(metaPath, {}),
  ]);
  const noseMask = regions.nose_mask ?? null;
  let photoDistance: number | undefined;
  if (meta.cameras && base.length >= 3) {
    try {
      const { anchors } = computeAnchors(base, noseMask);
      photoDistance = computePhotoDistance(meta.cameras, frontTarget(base, anchors));
    } catch {
      /* çapa bulunamazsa varsayılan mesafede kal */
    }
  }
  let material = m.material as THREE.Material;
  if (Array.isArray(material)) material = material[0];
  const std = material as THREE.MeshStandardMaterial;
  if (std.isMeshStandardMaterial) { std.metalness = 0; std.roughness = Math.max(std.roughness ?? 0.8, 0.6); }
  const head: HeadData = {
    geometry, material, vmap, base, subPos, subIndex, parents, noseMask,
    source: "server", glbUrl, resp, photoDistance,
  };
  writeToGeometry(head, geometry, base);
  return head;
}

// ------------------------------------------------------------------ son yüklenen kişiler (localStorage)

export interface RecentPerson {
  jobId: string;
  apiBase: string;
  createdAt: number;
  label: string;
}

export const RECENT_PERSONS_KEY = "burun3d.recentPersons";
export const MAX_RECENT_PERSONS = 6;

function normalizeBase(base: string): string {
  return base.trim().replace(/\/+$/, "");
}

function nextPersonLabel(list: readonly RecentPerson[]): string {
  let maxNum = 0;
  for (const item of list) {
    const m = /^Kişi\s+(\d+)$/i.exec(item.label.trim());
    if (m) {
      const n = Number(m[1]);
      if (Number.isFinite(n) && n > maxNum) maxNum = n;
    }
  }
  return `Kişi ${maxNum + 1}`;
}

/** Kayıtlı son kişileri localStorage'dan okur (en yeni en sonda, en fazla 6). */
export function loadRecentPersons(storage?: Pick<Storage, "getItem"> | null): RecentPerson[] {
  try {
    const s = storage ?? (typeof localStorage !== "undefined" ? localStorage : null);
    if (!s) return [];
    const raw = s.getItem(RECENT_PERSONS_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    const valid: RecentPerson[] = [];
    const seen = new Set<string>();
    for (const item of parsed) {
      if (!item || typeof item !== "object") continue;
      const jobId = typeof item.jobId === "string" ? item.jobId.trim() : "";
      if (!jobId || seen.has(jobId)) continue;
      seen.add(jobId);
      const apiBase = typeof item.apiBase === "string" ? normalizeBase(item.apiBase) : "";
      const createdAt = typeof item.createdAt === "number" && Number.isFinite(item.createdAt) ? item.createdAt : 0;
      const label =
        typeof item.label === "string" && item.label.trim() ? item.label.trim() : `Kişi ${valid.length + 1}`;
      valid.push({ jobId, apiBase, createdAt, label });
    }
    return valid.slice(-MAX_RECENT_PERSONS);
  } catch {
    return [];
  }
}

/** Son kişileri localStorage'a kaydeder (hataları sessizce yutar). */
export function saveRecentPersons(
  list: readonly RecentPerson[],
  storage?: Pick<Storage, "setItem"> | null,
): void {
  try {
    const s = storage ?? (typeof localStorage !== "undefined" ? localStorage : null);
    if (!s) return;
    s.setItem(RECENT_PERSONS_KEY, JSON.stringify(list.slice(-MAX_RECENT_PERSONS)));
  } catch {
    /* gizli sekme veya kota sınırı */
  }
}

/**
 * Başarıyla yüklenen bir işi listeye ekler veya günceller (en fazla 6, en yeni en sonda).
 * Aynı job_id zaten varsa konumu ve kullanıcı etiketi korunur.
 */
export function upsertRecentPerson(
  list: readonly RecentPerson[],
  entry: { jobId: string; apiBase: string; createdAt?: number },
): RecentPerson[] {
  const jobId = entry.jobId.trim();
  if (!jobId) return [...list];
  const apiBase = normalizeBase(entry.apiBase);
  const idx = list.findIndex((p) => p.jobId === jobId);
  if (idx >= 0) {
    const next = list.slice();
    next[idx] = { ...next[idx], apiBase };
    return next;
  }
  const created: RecentPerson = {
    jobId,
    apiBase,
    createdAt: entry.createdAt ?? Date.now(),
    label: nextPersonLabel(list),
  };
  return [...list, created].slice(-MAX_RECENT_PERSONS);
}

/** Kişi etiketini günceller; boş metin verilirse listeyi değiştirmez. */
export function renameRecentPerson(
  list: readonly RecentPerson[],
  jobId: string,
  newLabel: string,
): RecentPerson[] {
  const trimmed = newLabel.trim();
  if (!trimmed) return [...list];
  return list.map((p) => (p.jobId === jobId ? { ...p, label: trimmed } : p));
}

/** Verilen job_id kaydını listeden kaldırır. */
export function removeRecentPerson(list: readonly RecentPerson[], jobId: string): RecentPerson[] {
  return list.filter((p) => p.jobId !== jobId);
}
