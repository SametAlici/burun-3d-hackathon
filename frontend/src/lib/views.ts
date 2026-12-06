// 6 standart görünüm (şartname 6.1) — kamera konumu yüz merkezine göre.
import * as THREE from "three";
import type { MetaCamera } from "./api";
import type { Anchors, ViewId } from "./nose";

export const VIEWS: { id: ViewId; label: string; short: string }[] = [
  { id: "front", label: "Ön", short: "Ön" },
  { id: "right45", label: "Sağ çapraz", short: "Sağ 45°" },
  { id: "left45", label: "Sol çapraz", short: "Sol 45°" },
  { id: "right90", label: "Sağ profil", short: "Sağ 90°" },
  { id: "left90", label: "Sol profil", short: "Sol 90°" },
  { id: "bottom", label: "Alt", short: "Alt" },
];

const S = Math.SQRT1_2;
// Kişinin sağı = −x. "Sağ çapraz/profil" = kişinin sağ yüzü kameraya dönük.
const DIRS: Record<ViewId, [number, number, number]> = {
  front: [0, 0, 1],
  right45: [-S, 0, S],
  left45: [S, 0, S],
  right90: [-1, 0, 0],
  left90: [1, 0, 0],
  bottom: [0, -0.8, 0.6],
};

export const FOV = 24;
export const DISTANCE = 0.5;
export const PHOTO_DIST_MIN = 0.25;
export const PHOTO_DIST_MAX = 0.6;

export type PerspectiveMode = "photo" | "clinical";
export const PERSPECTIVE_KEY = "burun3d.perspective";

/** Kayıtlı perspektif tercihini localStorage'dan okur; varsayılan "photo" (Fotoğraf gibi). */
export function loadPerspective(storage?: Pick<Storage, "getItem"> | null): PerspectiveMode {
  try {
    const s = storage ?? (typeof localStorage !== "undefined" ? localStorage : null);
    const raw = s?.getItem(PERSPECTIVE_KEY);
    return raw === "clinical" ? "clinical" : "photo";
  } catch {
    return "photo";
  }
}

/** Perspektif tercihini localStorage'a kaydeder (hataları sessizce yutar). */
export function savePerspective(mode: PerspectiveMode, storage?: Pick<Storage, "setItem"> | null): void {
  try {
    const s = storage ?? (typeof localStorage !== "undefined" ? localStorage : null);
    s?.setItem(PERSPECTIVE_KEY, mode);
  } catch {
    /* gizli sekme veya depolama kısıtı */
  }
}

/**
 * Verilen kamera mesafesi (metre) için çerçevelenen yüksekliği klinik görünümle (0,5 m'de 24°)
 * aynı tutan dikey görüş açısını (derece) hesaplar: 2 · atan(tan(12°) · 0,5 / d).
 */
export function fovForDistance(distance: number): number {
  const d = Number.isFinite(distance) && distance > 0 ? distance : DISTANCE;
  const halfRef = Math.tan(((FOV / 2) * Math.PI) / 180) * DISTANCE;
  return (2 * Math.atan(halfRef / d) * 180) / Math.PI;
}

/** Aktif kafa ve perspektif moduna göre kullanılacak kamera mesafesini (metre) döndürür. */
export function effectiveDistance(
  photoDistance: number | undefined,
  perspective: PerspectiveMode,
): number {
  if (perspective === "photo" && typeof photoDistance === "number" && Number.isFinite(photoDistance) && photoDistance > 0) {
    return photoDistance;
  }
  return DISTANCE;
}

/** Ön görünümün baktığı hedef noktası (burun ucunun ~4,5 cm arkası, FLAME metre). */
export function frontTarget(base: Float32Array, a: Anchors): THREE.Vector3 {
  const tip = new THREE.Vector3(base[3 * a.tip], base[3 * a.tip + 1], base[3 * a.tip + 2]);
  return new THREE.Vector3(a.midX, tip.y + 0.004, tip.z - 0.045);
}

/**
 * X_cam = R·X + t biçimindeki kameranın model uzayındaki merkezini hesaplar: C = −Rᵀ·t.
 * Geçersiz veri varsa null döner.
 */
export function cameraCenter(cam: Partial<MetaCamera> | null | undefined): THREE.Vector3 | null {
  if (!cam || !Array.isArray(cam.R) || cam.R.length !== 3 || !Array.isArray(cam.t) || cam.t.length !== 3) {
    return null;
  }
  const R = cam.R;
  const t = cam.t;
  for (let r = 0; r < 3; r++) {
    if (!Array.isArray(R[r]) || R[r].length !== 3) return null;
    for (let c = 0; c < 3; c++) {
      if (typeof R[r][c] !== "number" || !Number.isFinite(R[r][c])) return null;
    }
    if (typeof t[r] !== "number" || !Number.isFinite(t[r])) return null;
  }
  // C = −Rᵀ·t
  const cx = -(R[0][0] * t[0] + R[1][0] * t[1] + R[2][0] * t[2]);
  const cy = -(R[0][1] * t[0] + R[1][1] * t[1] + R[2][1] * t[2]);
  const cz = -(R[0][2] * t[0] + R[1][2] * t[1] + R[2][2] * t[2]);
  return new THREE.Vector3(cx, cy, cz);
}

function clampPhotoDistance(d: number): number {
  return Math.max(PHOTO_DIST_MIN, Math.min(PHOTO_DIST_MAX, d));
}

function median(values: number[]): number {
  const sorted = values.slice().sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 === 1 ? sorted[mid] : 0.5 * (sorted[mid - 1] + sorted[mid]);
}

/**
 * meta.json içindeki kameralardan fotoğraf çekim mesafesini (|C − hedef|, metre) hesaplar.
 * Öncelik `front` kamerasındadır; yoksa diğer kameraların medyanı alınır. Sonuç [0,25, 0,6] m aralığına kırpılır.
 */
export function computePhotoDistance(
  cameras: Record<string, MetaCamera> | null | undefined,
  target: THREE.Vector3 | [number, number, number],
): number | undefined {
  if (!cameras || typeof cameras !== "object") return undefined;
  const tgt = Array.isArray(target) ? new THREE.Vector3(target[0], target[1], target[2]) : target;

  const frontC = cameraCenter(cameras.front);
  if (frontC) {
    return clampPhotoDistance(frontC.distanceTo(tgt));
  }

  const dists: number[] = [];
  for (const [key, cam] of Object.entries(cameras)) {
    if (key === "front") continue;
    const c = cameraCenter(cam);
    if (c) dists.push(c.distanceTo(tgt));
  }
  if (dists.length === 0) return undefined;
  return clampPhotoDistance(median(dists));
}

export interface CamPose { pos: THREE.Vector3; target: THREE.Vector3 }

/** Tüm kafayı ortalar ve heykel bukleleri dâhil silüet için pay bırakır. */
export function frameHeadPose(
  pose: CamPose,
  geometry: THREE.BufferGeometry,
  margin = 1.2,
  fov = FOV,
): CamPose {
  geometry.computeBoundingBox();
  const bounds = geometry.boundingBox!;
  const direction = pose.pos.clone().sub(pose.target);
  const fitDistance = ((bounds.max.y - bounds.min.y) * margin) / (2 * Math.tan((fov * Math.PI) / 360));
  const target = bounds.getCenter(new THREE.Vector3());
  return { target, pos: target.clone().add(direction.setLength(Math.max(direction.length(), fitDistance))) };
}

export function viewPose(view: ViewId, base: Float32Array, a: Anchors, distance = DISTANCE): CamPose {
  const tip = new THREE.Vector3(base[3 * a.tip], base[3 * a.tip + 1], base[3 * a.tip + 2]);
  const target = frontTarget(base, a);
  if (view === "bottom") target.set(a.midX, tip.y - 0.008, tip.z - 0.03);
  const d = new THREE.Vector3(...DIRS[view]).normalize();
  const baseDist = Number.isFinite(distance) && distance > 0 ? distance : DISTANCE;
  const dist = view === "bottom" ? baseDist * 0.62 : baseDist;
  return { pos: target.clone().addScaledVector(d, dist), target };
}

/** İki poz arasında hedef etrafında küresel geçiş (t ∈ [0,1]). */
export function lerpPose(a: CamPose, b: CamPose, t: number, out: CamPose): CamPose {
  const e = t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2; // easeInOutCubic
  out.target.lerpVectors(a.target, b.target, e);
  const da = a.pos.clone().sub(a.target), db = b.pos.clone().sub(b.target);
  const la = da.length(), lb = db.length();
  const qa = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 0, 1), da.normalize());
  const qb = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 0, 1), db.normalize());
  const q = qa.slerp(qb, e);
  const dir = new THREE.Vector3(0, 0, 1).applyQuaternion(q).multiplyScalar(la + (lb - la) * e);
  out.pos.copy(out.target).add(dir);
  return out;
}
