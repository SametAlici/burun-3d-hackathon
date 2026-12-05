// Kafa verisi: render geometrisi (GLB vertex sırası) + FLAME taban topolojisi (vmap ile).
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { absUrl, type ReconResponse } from "./api";
import { makeDemoHead } from "./demoHead";

export interface HeadData {
  geometry: THREE.BufferGeometry;   // render geometrisi (GLB sırası)
  material: THREE.Material;
  vmap: Int32Array;                 // GLB vertex → taban vertex
  base: Float32Array;               // taban konumlar (nBase*3), metre
  baseIndex: Uint32Array;           // taban üçgenleri
  noseMask: number[] | null;
  source: "demo" | "server";
  glbUrl?: string;
  resp?: ReconResponse;
}

export function skinMaterial(vertexColors = false): THREE.MeshStandardMaterial {
  return new THREE.MeshStandardMaterial({ color: vertexColors ? 0xffffff : 0xd9b4a2, vertexColors, roughness: 0.72, metalness: 0 });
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

/** Taban konumlarını (deforme edilmiş) render geometrisine yazar, normalleri günceller. */
export function writeToGeometry(head: HeadData, geom: THREE.BufferGeometry, basePos: Float32Array) {
  const pos = geom.getAttribute("position") as THREE.BufferAttribute;
  const nrm = geom.getAttribute("normal") as THREE.BufferAttribute;
  const bn = baseNormals(basePos, head.baseIndex);
  const P = pos.array as Float32Array, N = nrm.array as Float32Array;
  const vm = head.vmap;
  for (let i = 0; i < vm.length; i++) {
    const j = vm[i] * 3;
    P[3 * i] = basePos[j]; P[3 * i + 1] = basePos[j + 1]; P[3 * i + 2] = basePos[j + 2];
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
    base: d.positions, baseIndex: d.index, noseMask: d.noseMask, source: "demo",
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
  let nBase = 0;
  for (let i = 0; i < vmap.length; i++) nBase = Math.max(nBase, vmap[i] + 1);
  const P = geometry.getAttribute("position").array as Float32Array;
  const base = new Float32Array(nBase * 3);
  for (let i = 0; i < vmap.length; i++) {
    base[3 * vmap[i]] = P[3 * i]; base[3 * vmap[i] + 1] = P[3 * i + 1]; base[3 * vmap[i] + 2] = P[3 * i + 2];
  }
  const gi = geometry.index!.array;
  const baseIndex = new Uint32Array(gi.length);
  for (let k = 0; k < gi.length; k++) baseIndex[k] = vmap[gi[k]];
  const regions = await fetchJson<{ nose_mask?: number[] }>(absUrl(apiBase, resp.regions_url), {});
  let material = m.material as THREE.Material;
  if (Array.isArray(material)) material = material[0];
  const std = material as THREE.MeshStandardMaterial;
  if (std.isMeshStandardMaterial) { std.metalness = 0; std.roughness = Math.max(std.roughness ?? 0.8, 0.6); }
  const head: HeadData = {
    geometry, material, vmap, base, baseIndex, noseMask: regions.nose_mask ?? null, source: "server", glbUrl, resp,
  };
  writeToGeometry(head, geometry, base);
  return head;
}
