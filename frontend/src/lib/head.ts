// Kafa verisi: render geometrisi (GLB vertex sırası) + kaynaklı (welded) ince mesh + FLAME taban noktaları.
//
// GLB vertex i → vmap[i] = ince (alt bölümlenmiş) mesh vertex'i. İnce mesh'in ilk nBase vertex'i FLAME
// noktalarıdır (burun araçları bunlarda hesaplanır); sonrakiler kenar noktalarıdır ve deformasyonu iki
// ebeveyninin (parents) ortalamasından alır. Alt bölümleme yoksa ince mesh = FLAME, parents = null.
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { absUrl, type ReconResponse } from "./api";
import { SCULPTURE_COLOR, SCULPTURE_ROUGHNESS, SCULPTURE_URL } from "./sculpture";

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
    subIndex: index, parents: null, noseMask, source: "demo",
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
  const regions = await fetchJson<{ nose_mask?: number[] }>(absUrl(apiBase, resp.regions_url), {});
  let material = m.material as THREE.Material;
  if (Array.isArray(material)) material = material[0];
  const std = material as THREE.MeshStandardMaterial;
  if (std.isMeshStandardMaterial) { std.metalness = 0; std.roughness = Math.max(std.roughness ?? 0.8, 0.6); }
  const head: HeadData = {
    geometry, material, vmap, base, subPos, subIndex, parents, noseMask: regions.nose_mask ?? null,
    source: "server", glbUrl, resp,
  };
  writeToGeometry(head, geometry, base);
  return head;
}
