// Kafa verisi: render geometrisi (GLB vertex sırası) + kaynaklı (welded) ince mesh + FLAME taban noktaları.
//
// GLB vertex i → vmap[i] = ince (alt bölümlenmiş) mesh vertex'i. İnce mesh'in ilk nBase vertex'i FLAME
// noktalarıdır (burun araçları bunlarda hesaplanır); sonrakiler kenar noktalarıdır ve deformasyonu iki
// ebeveyninin (parents) ortalamasından alır. Alt bölümleme yoksa ince mesh = FLAME, parents = null.
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { absUrl, metaUrl, type JobMeta, type ReconResponse } from "./api";
import { computeAnchors } from "./nose";
import { SCULPTURE_COLOR, SCULPTURE_ROUGHNESS, SCULPTURE_URL } from "./sculpture";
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
  /** FLAME taban noktası başına saç ofseti (metre, normal yönünde); yoksa/demo kafada null. */
  hairOffsets?: Float32Array | null;
  regionMatMap?: THREE.Texture | null;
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
  /** Sadece yüz modu: kulak düzleminin arkasını model uzayı z boyunca saydamlaştırır. */
  faceOnly?: boolean;
  /** Model uzayında (metre, z ileri) kulak düzlemi z koordinatı. */
  earZ?: number;
  regionMatMap?: THREE.Texture | null;
}

export const STUDIO_BG_CENTER = "#ffffff";
export const STUDIO_BG_EDGE = "#eef2f6";
export const NECK_FADE_DEFAULT_COLOR = "#f6f8fa";
export const NECK_FADE_DEFAULT_HEIGHT = 0.018;
export const FACE_FADE_BACK_MARGIN = 0.01;  // ear_z − 1 cm: tam saydam
export const FACE_FADE_FRONT_MARGIN = 0.02; // ear_z + 2 cm: tam görünür

export type HeadDisplayMode = "full" | "hairless" | "face";
export const HEAD_DISPLAY_KEY = "burun3d.headDisplay";

/** Kayıtlı kafa görünümü tercihini localStorage'dan okur; varsayılan "full" (Tam). */
export function loadHeadDisplay(storage?: Pick<Storage, "getItem"> | null): HeadDisplayMode {
  try {
    const s = storage ?? (typeof localStorage !== "undefined" ? localStorage : null);
    const raw = s?.getItem(HEAD_DISPLAY_KEY);
    if (raw === "hairless" || raw === "face") return raw;
    return "full";
  } catch {
    return "full";
  }
}

/** Kafa görünümü tercihini localStorage'a kaydeder (hataları sessizce yutar). */
export function saveHeadDisplay(mode: HeadDisplayMode, storage?: Pick<Storage, "setItem"> | null): void {
  try {
    const s = storage ?? (typeof localStorage !== "undefined" ? localStorage : null);
    s?.setItem(HEAD_DISPLAY_KEY, mode);
  } catch {
    /* gizli sekme veya depolama kısıtı */
  }
}

/** Geometrinin model uzayındaki en düşük y koordinatını (metre) döndürür. */
export function geometryMinY(geometry: THREE.BufferGeometry): number {
  if (!geometry.boundingBox) geometry.computeBoundingBox();
  const y = geometry.boundingBox?.min.y;
  return typeof y === "number" && Number.isFinite(y) ? y : -1e6;
}

/**
 * Model uzayında (FLAME çerçevesi: z ileri, y yukarı) kulak düzleminin tahmini z koordinatını (metre) döndürür.
 * Yanal uç noktaların (kulaklar) orta dikey banttaki ortalama z değerini kullanır; yetersizse sınırlayıcı kutuya düşer.
 */
export function geometryEarZ(geometry: THREE.BufferGeometry): number {
  if (!geometry.boundingBox) geometry.computeBoundingBox();
  const box = geometry.boundingBox;
  if (!box) return 0;
  const zMin = box.min.z;
  const zMax = box.max.z;
  const depth = zMax - zMin;
  if (!Number.isFinite(depth) || depth <= 1e-6) return 0;
  const fallback = zMin + 0.48 * depth;

  const pos = geometry.getAttribute("position");
  if (!pos || pos.count < 10) return fallback;

  const cx = 0.5 * (box.min.x + box.max.x);
  const halfW = 0.5 * (box.max.x - box.min.x);
  const yLo = box.min.y + 0.3 * (box.max.y - box.min.y);
  const yHi = box.min.y + 0.72 * (box.max.y - box.min.y);
  if (halfW <= 1e-6) return fallback;

  const xThresh = 0.85 * halfW;
  let sumZ = 0;
  let count = 0;
  for (let i = 0; i < pos.count; i++) {
    const y = pos.getY(i);
    if (y < yLo || y > yHi) continue;
    const dx = Math.abs(pos.getX(i) - cx);
    if (dx >= xThresh) {
      sumZ += pos.getZ(i);
      count++;
    }
  }
  if (count < 6) return fallback;
  const meanZ = sumZ / count;
  // Güvenli aralık: kulak düzlemi burun ucuna fazla yaklaşmasın veya kafanın çok arkasına kaçmasın
  const lo = zMin + 0.3 * depth;
  const hi = Math.max(lo, zMax - 0.06);
  return Math.max(lo, Math.min(hi, meanZ));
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
  const faceOnly = !!options.faceOnly;
  const earZ = typeof options.earZ === "number" && Number.isFinite(options.earZ) ? options.earZ : 0;
  const uFaceFadeEnabled = { value: faceOnly ? 1 : 0 };
  const uFaceFadeMinZ = { value: earZ - FACE_FADE_BACK_MARGIN };
  const uFaceFadeMaxZ = { value: earZ + FACE_FADE_FRONT_MARGIN };
  const uRegionMatMap = { value: options.regionMatMap ?? null };
  const uHasRegionMat = { value: options.regionMatMap ? 1 : 0 };
  m.transparent = faceOnly;
  m.depthWrite = true;

  // Düzenleyici veya klonlar geometri değişimi sonrası uniform değerlerini güncelleyebilsin diye userData'da saklanır
  m.userData.photoDepth = uDepth;
  m.userData.photoGain = uGain;
  m.userData.neckMinY = uNeckMinY;
  m.userData.neckFadeHeight = uNeckFadeHeight;
  m.userData.neckFadeColor = uNeckFadeColor;
  m.userData.faceFadeEnabled = uFaceFadeEnabled;
  m.userData.faceFadeMinZ = uFaceFadeMinZ;
  m.userData.faceFadeMaxZ = uFaceFadeMaxZ;
  m.userData.photoUniforms = {
    uPhotoDepth: uDepth,
    uPhotoGain: uGain,
    uNeckMinY,
    uNeckFadeHeight,
    uNeckFadeColor,
    uFaceFadeEnabled,
    uFaceFadeMinZ,
    uFaceFadeMaxZ,
    uRegionMatMap,
    uHasRegionMat,
  };

  m.onBeforeCompile = (sh) => {
    sh.uniforms.uPhotoDepth = uDepth;
    sh.uniforms.uPhotoGain = uGain;
    sh.uniforms.uNeckMinY = uNeckMinY;
    sh.uniforms.uNeckFadeHeight = uNeckFadeHeight;
    sh.uniforms.uNeckFadeColor = uNeckFadeColor;
    sh.uniforms.uFaceFadeEnabled = uFaceFadeEnabled;
    sh.uniforms.uFaceFadeMinZ = uFaceFadeMinZ;
    sh.uniforms.uFaceFadeMaxZ = uFaceFadeMaxZ;
    sh.uniforms.uRegionMatMap = uRegionMatMap;
    sh.uniforms.uHasRegionMat = uHasRegionMat;

    sh.vertexShader = sh.vertexShader
      .replace("#include <common>", "#include <common>\nvarying float vPhotoLocalY;\nvarying float vPhotoLocalZ;")
      .replace("#include <begin_vertex>", "#include <begin_vertex>\nvPhotoLocalY = position.y;\nvPhotoLocalZ = position.z;");

    sh.fragmentShader = sh.fragmentShader
      .replace(
        "#include <common>",
        `#include <common>
uniform float uPhotoDepth;
uniform float uPhotoGain;
uniform float uNeckMinY;
uniform float uNeckFadeHeight;
uniform vec3 uNeckFadeColor;
uniform float uFaceFadeEnabled;
uniform float uFaceFadeMinZ;
uniform float uFaceFadeMaxZ;
uniform sampler2D uRegionMatMap;
uniform float uHasRegionMat;
varying float vPhotoLocalY;
varying float vPhotoLocalZ;`,
      )
      .replace(
        "#include <opaque_fragment>",
        `{
          vec3 pn = normalize(normal);
          vec3 pv = normalize(vViewPosition);
          float ndv = clamp(dot(pn, pv), 0.0, 1.0);
          vec3 pl = normalize(vec3(-0.45, 0.55, 0.70));
          float rough = 0.68;
          float specStr = 0.0;
          float eyeMask = 0.0;
          float sss = 1.0;
          #ifdef USE_MAP
          if (uHasRegionMat > 0.5) {
            vec3 rm = texture2D(uRegionMatMap, vMapUv).rgb;
            rough = rm.r;
            specStr = rm.g;
            eyeMask = rm.b;
            sss = (1.0 - eyeMask) * (1.0 - smoothstep(0.76, 0.86, rough));
          }
          #endif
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
          if (uHasRegionMat > 0.5) {
            wrapRgb = mix(vec3(clamp((ndl + 0.35) / 1.35, 0.0, 1.0)), wrapRgb, sss);
            wrapFront = mix(vec3(clamp((pl.z + 0.35) / 1.35, 0.0, 1.0)), wrapFront, sss);
          }
          vec3 keyFrontRgb = vec3(0.70) + 0.38 * wrapFront;
          float frontLum = dot(keyFrontRgb, vec3(0.2126, 0.7152, 0.0722));
          float refKey = 0.70 + 0.38 * clamp((pl.z + 0.35) / 1.35, 0.0, 1.0);
          vec3 keyRgb = (vec3(0.70) + 0.38 * wrapRgb) * (refKey / max(frontLum, 1e-4));
          vec3 key = mix(vec3(1.0), keyRgb, uPhotoDepth);
          // Sıcak kenar kararması (gri 0.78 yerine sıcak ten gölgesi)
          float side = 1.0 - smoothstep(0.20, 0.85, ndv);
          vec3 edge = mix(vec3(1.0), vec3(0.82, 0.78, 0.76), side * uPhotoDepth);
          if (uHasRegionMat > 0.5) {
            edge = mix(vec3(1.0), mix(vec3(0.78), vec3(0.82, 0.78, 0.76), sss), side * uPhotoDepth);
          }
          // Siluette çok hafif kenar (rim) ışığı: profili arka plandan ayırır, yukarı bakan yüzeyde biraz daha güçlü
          float upBias = mix(0.85, 1.25, clamp(pn.y * 0.5 + 0.5, 0.0, 1.0));
          float rim = pow(max(1.0 - ndv, 1e-4), 3.0) * 0.05 * upBias * uPhotoDepth;
          outgoingLight = diffuseColor.rgb * uPhotoGain * key * edge + vec3(rim);
          vec3 pl2 = normalize(vec3(0.48, 0.36, 0.80));
          float ndh = max(dot(pn, normalize(pl + pv)), 0.0);
          float ndh2 = max(dot(pn, normalize(pl2 + pv)), 0.0);
          float specBroad = pow(ndh, mix(18.0, 64.0, 1.0 - rough)) * specStr * (1.0 - eyeMask) * 0.55 * uPhotoDepth;
          outgoingLight += vec3(specBroad);
          // Yumuşak üst sınır: 0.8 üstü tonlar sıkıştırılır → açık ten / parlak alın beyaza patlamaz
          vec3 hiPart = max(outgoingLight - 0.8, 0.0);
          outgoingLight = min(outgoingLight, vec3(0.8)) + hiPart / (1.0 + hiPart / 0.2);
          if (eyeMask > 0.0) {
            float catchlight = (pow(ndh, 180.0) + 0.42 * pow(ndh2, 160.0)) * eyeMask * 0.58 * uPhotoDepth;
            outgoingLight = min(outgoingLight + vec3(catchlight), vec3(1.0));
          }
          // Boyun yumuşak geçişi: en alt ~1,8 cm stüdyo arka planına erir (kesilmiş kenar yerine büst görünümü)
          float neckFade = uNeckFadeHeight > 0.0
            ? smoothstep(uNeckMinY, uNeckMinY + uNeckFadeHeight, vPhotoLocalY)
            : 1.0;
          outgoingLight = mix(uNeckFadeColor, outgoingLight, neckFade);
          if (uFaceFadeEnabled > 0.5) {
            float faceAlpha = smoothstep(uFaceFadeMinZ, uFaceFadeMaxZ, vPhotoLocalZ) * neckFade;
            if (faceAlpha < 0.02) discard;
            diffuseColor.a *= faceAlpha;
          }
        }
        #include <opaque_fragment>`,
      );
  };
  m.customProgramCacheKey = () => `photo-depth-v4-${faceOnly ? "face" : "full"}-${uHasRegionMat.value ? "region" : "legacy"}`;
  return m;
}

/**
 * Standart (stüdyo / demo / fark haritası) malzemeye "Sadece yüz" z-ekseni ve boyun altı yumuşak
 * saydamlık geçişi ekler; görünen kısım için depthWrite=true kalır, yüz üzerinde sıralama bozulması oluşmaz.
 */
export function faceFadeMaterial(
  src: THREE.MeshStandardMaterial,
  options: Pick<PhotoMaterialOptions, "earZ" | "neckMinY" | "neckFadeHeight"> = {},
): THREE.MeshStandardMaterial {
  const m = src.clone();
  const earZ = typeof options.earZ === "number" && Number.isFinite(options.earZ) ? options.earZ : 0;
  const uFaceFadeMinZ = { value: earZ - FACE_FADE_BACK_MARGIN };
  const uFaceFadeMaxZ = { value: earZ + FACE_FADE_FRONT_MARGIN };
  const uNeckMinY = {
    value: typeof options.neckMinY === "number" && Number.isFinite(options.neckMinY) ? options.neckMinY : -1e6,
  };
  const uNeckFadeHeight = { value: options.neckFadeHeight ?? NECK_FADE_DEFAULT_HEIGHT };
  m.transparent = true;
  m.depthWrite = true;
  m.userData.faceFadeMinZ = uFaceFadeMinZ;
  m.userData.faceFadeMaxZ = uFaceFadeMaxZ;
  m.userData.neckMinY = uNeckMinY;
  m.userData.neckFadeHeight = uNeckFadeHeight;
  m.onBeforeCompile = (sh) => {
    sh.uniforms.uFaceFadeMinZ = uFaceFadeMinZ;
    sh.uniforms.uFaceFadeMaxZ = uFaceFadeMaxZ;
    sh.uniforms.uNeckMinY = uNeckMinY;
    sh.uniforms.uNeckFadeHeight = uNeckFadeHeight;
    sh.vertexShader = sh.vertexShader
      .replace("#include <common>", "#include <common>\nvarying float vFaceFadeLocalY;\nvarying float vFaceFadeLocalZ;")
      .replace(
        "#include <begin_vertex>",
        "#include <begin_vertex>\nvFaceFadeLocalY = position.y;\nvFaceFadeLocalZ = position.z;",
      );
    sh.fragmentShader = sh.fragmentShader
      .replace(
        "#include <common>",
        `#include <common>
uniform float uFaceFadeMinZ;
uniform float uFaceFadeMaxZ;
uniform float uNeckMinY;
uniform float uNeckFadeHeight;
varying float vFaceFadeLocalY;
varying float vFaceFadeLocalZ;`,
      )
      .replace(
        "#include <opaque_fragment>",
        `{
          float faceNeckFade = uNeckFadeHeight > 0.0
            ? smoothstep(uNeckMinY, uNeckMinY + uNeckFadeHeight, vFaceFadeLocalY)
            : 1.0;
          float faceAlpha = smoothstep(uFaceFadeMinZ, uFaceFadeMaxZ, vFaceFadeLocalZ) * faceNeckFade;
          if (faceAlpha < 0.02) discard;
          diffuseColor.a *= faceAlpha;
        }
        #include <opaque_fragment>`,
      );
  };
  m.customProgramCacheKey = () => "face-fade-v1";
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
export function subPositions(
  head: Pick<HeadData, "base" | "subPos" | "parents">,
  basePos: Float32Array,
): Float32Array {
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

/**
 * Taban FLAME konumlarından saç ofsetini (normal × ofset) çıkarır.
 * Burun aracı deformasyonlarıyla birleşir (saç kafa derisinde, araçlar burunda etkilidir).
 * hairOffsets yoksa (ör. demo kafa veya eski iş) konumları aynen döndürür.
 */
export function removeHairFromBase(
  head: Pick<HeadData, "base" | "subPos" | "subIndex" | "hairOffsets">,
  basePos: Float32Array = head.base,
): Float32Array {
  const offsets = head.hairOffsets;
  const nb = head.base.length / 3;
  if (!offsets || offsets.length !== nb || basePos.length !== head.base.length) {
    return basePos.slice();
  }
  const normals = baseNormals(head.subPos, head.subIndex);
  const out = basePos.slice();
  for (let i = 0; i < nb; i++) {
    const h = offsets[i];
    if (h === 0 || !Number.isFinite(h)) continue;
    const j = 3 * i;
    out[j] -= normals[j] * h;
    out[j + 1] -= normals[j + 1] * h;
    out[j + 2] -= normals[j + 2] * h;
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

/** The landing sculpture in the editor's metre-based, forward-facing frame. */
export function prepareDemoHead(source: THREE.BufferGeometry): HeadData {
  const geometry = source.clone().rotateY(Math.PI / 4);
  geometry.computeBoundingBox();
  const bounds = geometry.boundingBox!;
  const center = bounds.getCenter(new THREE.Vector3());
  const scale = .24 / bounds.getSize(new THREE.Vector3()).y;
  geometry.translate(-center.x, -center.y, -center.z).scale(scale, scale, scale);
  if (!geometry.getAttribute("normal")) geometry.computeVertexNormals();
  const positions = Float32Array.from(geometry.getAttribute("position").array);
  const n = positions.length / 3;
  const index = geometry.index ? Uint32Array.from(geometry.index.array) : Uint32Array.from({ length: n }, (_, i) => i);
  geometry.setIndex(new THREE.BufferAttribute(index, 1));
  // The cast's curls protrude farther than its nose. Restrict the nose search to the face.
  const noseMask: number[] = [];
  for (let i = 0; i < n; i++) {
    const x = positions[3 * i], y = positions[3 * i + 1], z = positions[3 * i + 2];
    if (y > .01 || y < -.065 || z < .045) continue;
    if (((x + .009) / .027) ** 2 + ((y + .025) / .045) ** 2 + ((z - .074) / .038) ** 2 < 1) noseMask.push(i);
  }
  const head: HeadData = {
    geometry, material: new THREE.MeshStandardMaterial({ color: SCULPTURE_COLOR, roughness: SCULPTURE_ROUGHNESS, metalness: 0 }),
    vmap: Int32Array.from({ length: n }, (_, i) => i), base: positions, subPos: positions,
    subIndex: index, parents: null, noseMask, hairOffsets: null, source: "demo",
  };
  return head;
}

export async function demoHead(signal?: AbortSignal): Promise<HeadData> {
  const response = await fetch(SCULPTURE_URL, { signal });
  if (!response.ok) throw new Error("Örnek heykel yüklenemedi. Lütfen yeniden deneyin.");
  const gltf = await new GLTFLoader().parseAsync(await response.arrayBuffer(), "");
  try {
    signal?.throwIfAborted();
    gltf.scene.updateMatrixWorld(true);
    let first: THREE.Mesh | undefined;
    gltf.scene.traverse(object => { if (!first && object instanceof THREE.Mesh) first = object; });
    if (!first) throw new Error("Örnek heykel açılamadı. Lütfen yeniden deneyin.");
    const geometry = first.geometry.clone().applyMatrix4(first.matrixWorld);
    try { return prepareDemoHead(geometry); }
    finally { geometry.dispose(); }
  } finally {
    gltf.scene.traverse(object => {
      if (!(object instanceof THREE.Mesh)) return;
      object.geometry.dispose();
      (Array.isArray(object.material) ? object.material : [object.material]).forEach(material => material.dispose());
    });
  }
}

async function fetchJson<T>(url: string, fallback: T): Promise<T> {
  try {
    const r = await fetch(url);
    return r.ok ? ((await r.json()) as T) : fallback;
  } catch {
    return fallback;
  }
}

/** No speculative request for old jobs; material data stays in GLB UV orientation and linear space. */
export async function loadRegionMatMap(apiBase: string, resp: ReconResponse, meta: JobMeta): Promise<THREE.Texture | null> {
  const path = resp.region_mat_url || (meta.region_mat_file === true ? resp.glb_url.replace(/head\.glb$/, "region_mat.png") : null);
  if (!path) return null;
  try {
    const texture = await new THREE.TextureLoader().loadAsync(absUrl(apiBase, path));
    texture.flipY = false;
    texture.colorSpace = THREE.NoColorSpace;
    texture.minFilter = texture.magFilter = THREE.LinearFilter;
    texture.wrapS = texture.wrapT = THREE.ClampToEdgeWrapping;
    texture.generateMipmaps = false;
    return texture;
  } catch {
    return null;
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
  // İsteğe bağlı meta.json (kamera perspektifi) ve hair.json (saç ofseti) regions.json ile paralel çekilir; hata yok sayılır
  const metaPath = resp.job_id
    ? metaUrl(apiBase, resp.job_id)
    : absUrl(apiBase, resp.glb_url.replace(/head\.glb$/, "meta.json"));
  const [regions, meta] = await Promise.all([
    fetchJson<{ nose_mask?: number[] }>(absUrl(apiBase, resp.regions_url), {}),
    fetchJson<JobMeta>(metaPath, {}),
  ]);
  // hair.json: sunucu yoksa açıkça söyler (meta.hair_file=false) → istenmez; bayrak yoksa (bayraktan önceki
  // modeller) denenir — sunucu eksik katman için boş {} döner, 404 üretmez
  const hairUrl = resp.hair_url
    ? absUrl(apiBase, resp.hair_url)
    : meta.hair_file !== false
      ? absUrl(apiBase, resp.glb_url.replace(/head\.glb$/, "hair.json"))
      : null;
  const [hairJson, regionMatMap] = await Promise.all([
    hairUrl ? fetchJson<{ n_base?: number; offset?: number[] }>(hairUrl, {}) : Promise.resolve({} as { n_base?: number; offset?: number[] }),
    loadRegionMatMap(apiBase, resp, meta),
  ]);
  let hairOffsets: Float32Array | null = null;
  if (
    Array.isArray(hairJson.offset) &&
    hairJson.offset.length === nBase &&
    (hairJson.n_base === undefined || hairJson.n_base === nBase)
  ) {
    const arr = new Float32Array(nBase);
    for (let i = 0; i < nBase; i++) {
      const v = hairJson.offset[i];
      arr[i] = typeof v === "number" && Number.isFinite(v) ? v : 0;
    }
    hairOffsets = arr;
  }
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
    geometry, material, vmap, base, subPos, subIndex, parents, noseMask, hairOffsets, regionMatMap,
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
export const MAX_RECENT_PERSONS = 200;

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

/**
 * Kayıtlı kişileri localStorage'dan okur ve eski biçimdeki kayıtları yeni yapıya geçirir.
 * En fazla MAX_RECENT_PERSONS (200) benzersiz kayıt tutulur.
 */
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
      const rec = item as Record<string, unknown>;
      const rawId = typeof rec.jobId === "string" ? rec.jobId : typeof rec.job_id === "string" ? rec.job_id : "";
      const jobId = rawId.trim();
      if (!jobId || seen.has(jobId)) continue;
      seen.add(jobId);
      const rawBase = typeof rec.apiBase === "string" ? rec.apiBase : typeof rec.api_base === "string" ? rec.api_base : "";
      const apiBase = normalizeBase(rawBase);
      const rawCreated = rec.createdAt ?? rec.created_at;
      const createdAt = typeof rawCreated === "number" && Number.isFinite(rawCreated) ? rawCreated : 0;
      const rawLabel = typeof rec.label === "string" ? rec.label : typeof rec.name === "string" ? rec.name : "";
      const label = rawLabel.trim() ? rawLabel.trim() : `Kişi ${valid.length + 1}`;
      valid.push({ jobId, apiBase, createdAt, label });
    }
    return valid.slice(-MAX_RECENT_PERSONS);
  } catch {
    return [];
  }
}

/** Kayıtlı kişileri localStorage'a kaydeder (hataları sessizce yutar). */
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

/** Tüm kayıtlı kişi listesini temizler (localStorage hatalarını sessizce yutar). */
export function clearRecentPersons(storage?: Pick<Storage, "setItem"> | null): RecentPerson[] {
  saveRecentPersons([], storage);
  return [];
}

/**
 * Başarıyla yüklenen bir işi listeye ekler veya günceller (en fazla 200, en yeni en sonda).
 * Aynı job_id zaten varsa çoğaltılmaz; kullanıcı etiketi ve konumu korunur.
 */
export function upsertRecentPerson(
  list: readonly RecentPerson[],
  entry: { jobId: string; apiBase: string; createdAt?: number; label?: string },
): RecentPerson[] {
  const jobId = entry.jobId.trim();
  if (!jobId) return [...list];
  const apiBase = normalizeBase(entry.apiBase);
  // Linkteki ad (?name=Kişi 3): verilmişse etiket onu kullanır (var olan kaydın adını da günceller)
  const given = (entry.label ?? "").trim().slice(0, 60);
  const idx = list.findIndex((p) => p.jobId === jobId);
  if (idx >= 0) {
    const next = list.slice();
    next[idx] = { ...next[idx], apiBase, ...(given ? { label: given } : {}) };
    return next;
  }
  const created: RecentPerson = {
    jobId,
    apiBase,
    createdAt: entry.createdAt ?? Date.now(),
    label: given || nextPersonLabel(list),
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

/** Kayıtlı kişileri en yeniden en eskiye sıralar (eşit tarihte son eklenen üstte). */
export function sortRecentPersonsNewestFirst(list: readonly RecentPerson[]): RecentPerson[] {
  return list
    .map((item, idx) => ({ item, idx }))
    .sort((a, b) => (b.item.createdAt - a.item.createdAt) || (b.idx - a.idx))
    .map((entry) => entry.item);
}

/** Kişi listesini ad veya iş kimliğine göre (Türkçe büyük/küçük harf duyarsız) süzer. */
export function filterRecentPersons(list: readonly RecentPerson[], query: string): RecentPerson[] {
  const q = query.trim().toLocaleLowerCase("tr-TR");
  if (!q) return [...list];
  return list.filter(
    (p) =>
      p.label.toLocaleLowerCase("tr-TR").includes(q) ||
      p.jobId.toLocaleLowerCase("tr-TR").includes(q),
  );
}
