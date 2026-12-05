// Pafta (F17): 6 standart görünümün öncesi/sonrası tek sayfada PNG ya da PDF.
// (Geçici iskelet — tam sürüm ayrı yazılacak.)
import type * as THREE from "three";
import type { HeadData } from "./head";
import type { NoseRig, ToolValues } from "./nose";

export interface PaftaInput {
  head: HeadData;
  before: THREE.BufferGeometry;
  after: THREE.BufferGeometry;
  rig: NoseRig;
  values: ToolValues;
  title?: string;
}

export async function makePafta(_input: PaftaInput, _format: "png" | "pdf"): Promise<void> {
  alert("Pafta yakında eklenecek.");
}
