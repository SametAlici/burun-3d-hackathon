// 6 standart görünüm (şartname 6.1) — kamera konumu yüz merkezine göre.
import * as THREE from "three";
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

export interface CamPose { pos: THREE.Vector3; target: THREE.Vector3 }

/** Centre the whole head and leave room for its silhouette, including a sculpture's curls. */
export function frameHeadPose(pose: CamPose, geometry: THREE.BufferGeometry, margin = 1.2): CamPose {
  geometry.computeBoundingBox();
  const bounds = geometry.boundingBox!;
  const direction = pose.pos.clone().sub(pose.target);
  const fitDistance = (bounds.max.y - bounds.min.y) * margin / (2 * Math.tan(FOV * Math.PI / 360));
  const target = bounds.getCenter(new THREE.Vector3());
  return { target, pos: target.clone().add(direction.setLength(Math.max(direction.length(), fitDistance))) };
}

export function viewPose(view: ViewId, base: Float32Array, a: Anchors): CamPose {
  const tip = new THREE.Vector3(base[3 * a.tip], base[3 * a.tip + 1], base[3 * a.tip + 2]);
  const target = new THREE.Vector3(a.midX, tip.y + 0.004, tip.z - 0.045);
  if (view === "bottom") target.set(a.midX, tip.y - 0.008, tip.z - 0.03);
  const d = new THREE.Vector3(...DIRS[view]).normalize();
  const dist = view === "bottom" ? DISTANCE * 0.62 : DISTANCE;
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
