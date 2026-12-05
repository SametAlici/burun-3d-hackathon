// Kafa verisi: render geometrisi (GLB vertex sırası) + kaynaklı (welded) ince mesh + FLAME taban noktaları.
//
// GLB vertex i → vmap[i] = ince (alt bölümlenmiş) mesh vertex'i. İnce mesh'in ilk nBase vertex'i FLAME
// noktalarıdır (burun araçları bunlarda hesaplanır); sonrakiler kenar noktalarıdır ve deformasyonu iki
// ebeveyninin (parents) ortalamasından alır. Alt bölümleme yoksa ince mesh = FLAME, parents = null.
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { absUrl, type ReconResponse } from "./api";
import { makeDemoHead } from "./demoHead";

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

/**
 * "Fotoğraf + derinlik" malzemesi. Doku fotoğrafın kendi ışığını taşır; ışıksız (emissive) gösterilince kamera
 * dönse de yüzeyde gölge değişmez ve yandan "karton maske" gibi görünür. Burada sahne ışıkları yok sayılır;
 * renk = doku × kameraya bağlı yumuşak anahtar ışık (sol üstten, sarmalı Lambert) × kenar kararması.
 * Kameraya bakan yüzeylerde çarpan ≈ 1 → önden renk fotoğraftaki gibi kalır; yanak, çene, burun yan duvarı
 * gibi yatık yüzeylerde gölge oluşur → hacim okunur. `depth` 0 = eski düz görünüm, 1 = varsayılan.
 */
export function photoMaterial(src: THREE.MeshStandardMaterial, depth = 1, gain = 1.18): THREE.MeshStandardMaterial {
  const m = src.clone();
  m.emissive = new THREE.Color(0, 0, 0);
  m.emissiveMap = null;
  m.roughness = 1;
  m.metalness = 0;
  const uDepth = { value: depth };
  const uGain = { value: gain };
  m.userData.photoDepth = uDepth;
  m.onBeforeCompile = (sh) => {
    sh.uniforms.uPhotoDepth = uDepth;
    sh.uniforms.uPhotoGain = uGain;
    sh.fragmentShader = sh.fragmentShader
      .replace("#include <common>", "#include <common>\nuniform float uPhotoDepth;\nuniform float uPhotoGain;")
      .replace(
        "#include <opaque_fragment>",
        `{
          vec3 pn = normalize(normal);
          vec3 pv = normalize(vViewPosition);
          float ndv = clamp(dot(pn, pv), 0.0, 1.0);
          vec3 pl = normalize(vec3(-0.45, 0.55, 0.70));
          float wrap = clamp((dot(pn, pl) + 0.35) / 1.35, 0.0, 1.0);
          float key = mix(1.0, 0.70 + 0.38 * wrap, uPhotoDepth);
          float side = 1.0 - smoothstep(0.20, 0.85, ndv);
          float edge = mix(1.0, 0.78, side * uPhotoDepth);
          outgoingLight = diffuseColor.rgb * uPhotoGain * key * edge;
          // Yumuşak üst sınır: 0.8 üstü tonlar sıkıştırılır → açık ten / parlak alın beyaza patlamaz
          vec3 hiPart = max(outgoingLight - 0.8, 0.0);
          outgoingLight = min(outgoingLight, vec3(0.8)) + hiPart / (1.0 + hiPart / 0.2);
        }
        #include <opaque_fragment>`,
      );
  };
  m.customProgramCacheKey = () => "photo-depth-v1";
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
