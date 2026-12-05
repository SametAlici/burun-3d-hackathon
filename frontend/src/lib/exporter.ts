// Dışa aktarma (F12): düzenlenmemiş + düzenlenmiş GLB (dokusuyla) ve değişiklik JSON'u, tek ZIP.
import JSZip from "jszip";
import * as THREE from "three";
import { GLTFExporter } from "three/examples/jsm/exporters/GLTFExporter.js";
import type { HeadData } from "./head";
import { changeList, type ToolValues } from "./nose";

async function meshToGlb(geometry: THREE.BufferGeometry, material: THREE.Material, name: string): Promise<ArrayBuffer> {
  const mesh = new THREE.Mesh(geometry, material);
  mesh.name = name;
  const scene = new THREE.Scene();
  scene.add(mesh);
  const out = await new GLTFExporter().parseAsync(scene, { binary: true });
  return out as ArrayBuffer;
}

export function download(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

export async function exportZip(head: HeadData, before: THREE.BufferGeometry, after: THREE.BufferGeometry,
                                values: ToolValues, extra: Record<string, unknown> = {}) {
  const zip = new JSZip();
  let original: ArrayBuffer | null = null;
  if (head.glbUrl) {
    try { original = await (await fetch(head.glbUrl)).arrayBuffer(); } catch { original = null; }
  }
  zip.file("model_oncesi.glb", original ?? (await meshToGlb(before, head.material, "oncesi")));
  zip.file("model_sonrasi.glb", await meshToGlb(after, head.material, "sonrasi"));
  const changes = {
    olusturma: new Date().toISOString(),
    birim_notu: "mm: milimetre; °: derece; %: yüzde. Genişlik araçlarında değer toplam genişlik değişimidir (her yan yarısı).",
    degisiklikler: changeList(values),
    ...extra,
  };
  zip.file("degisiklikler.json", JSON.stringify(changes, null, 2));
  const blob = await zip.generateAsync({ type: "blob" });
  const stamp = new Date().toISOString().slice(0, 16).replace(/[:T]/g, "-");
  download(blob, `burun3d_${stamp}.zip`);
}
