import { readFile } from "node:fs/promises";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { prepareDemoHead, writeToGeometry, type HeadData } from "../src/lib/head";
import { applyTools, buildRig, TOOLS, zeroValues, type NoseRig } from "../src/lib/nose";
import { computeMeasurements, findExtraAnchors } from "../src/lib/measure";

let head: HeadData;
let rig: NoseRig;

beforeAll(async () => {
  // Exercise the actual landing asset: the old procedural head cannot satisfy these checks.
  const bytes = await readFile(new URL("../public/models/david-head.glb", import.meta.url));
  const gltf = await new GLTFLoader().parseAsync(new Uint8Array(bytes).buffer, "");
  const mesh = gltf.scene.children[0] as THREE.Mesh;
  head = prepareDemoHead(mesh.geometry);
  mesh.geometry.dispose();
  (mesh.material as THREE.Material).dispose();
  rig = buildRig(head.base, head.noseMask);
}, 20000);

afterAll(() => { head?.geometry.dispose(); head?.material.dispose(); });

describe("David heykeli üzerinde gerçek demo düzenlemesi", () => {
  it("aynı ayrıntılı geometriyi metre ölçeğinde ve saçtan ayrı burun çapalarıyla açar", () => {
    expect(head.base.length / 3).toBeGreaterThan(50000);
    expect(head.subIndex.length / 3).toBe(119999);
    expect(head.geometry.boundingBox!.getSize(new THREE.Vector3()).y).toBeCloseTo(.24, 5);
    expect(head.noseMask!.length).toBeGreaterThan(500);
    for (const [name, index] of Object.entries(rig.anchors)) {
      if (name === "midX") continue;
      expect(index, name).toBeGreaterThanOrEqual(0);
      expect(index, name).toBeLessThan(rig.n);
    }
    expect(head.base[rig.anchors.tip * 3 + 1]).toBeLessThan(0);
    expect(head.base[rig.anchors.nasion * 3 + 1]).toBeGreaterThan(head.base[rig.anchors.tip * 3 + 1] + .025);
  });

  it.each(TOOLS)("$label heykelde yerel, sonlu bir değişiklik yapar", tool => {
    const changed = applyTools(rig, { ...zeroValues(), [tool.id]: tool.max });
    let moved = 0;
    let finite = true;
    let protectedUnchanged = true;
    for (let i = 0; i < changed.length; i += 3) {
      for (let axis = 0; axis < 3; axis++) finite &&= Number.isFinite(changed[i + axis]);
      if (Math.hypot(changed[i] - head.base[i], changed[i + 1] - head.base[i + 1], changed[i + 2] - head.base[i + 2]) > 1e-7) moved++;
      // Hair, forehead, ears and the outer cheeks must remain untouched by nose tools.
      if (head.base[i + 1] > .04 || Math.abs(head.base[i] - rig.anchors.midX) > .05) {
        protectedUnchanged &&= changed[i] === head.base[i] && changed[i + 1] === head.base[i + 1] && changed[i + 2] === head.base[i + 2];
      }
    }
    expect(moved).toBeGreaterThan(5);
    expect(moved).toBeLessThan(rig.n * .1);
    expect(finite).toBe(true);
    expect(protectedUnchanged).toBe(true);
  });

  it("4 mm uç değişimini render geometrisine taşır, başlangıcı korur ve sıfırlanır", () => {
    const original = head.base.slice();
    const geometry = head.geometry.clone();
    const changed = applyTools(rig, { ...zeroValues(), tipProjection: 4 });
    writeToGeometry(head, geometry, changed);
    expect(geometry.getAttribute("position").getZ(rig.anchors.tip) - original[rig.anchors.tip * 3 + 2]).toBeCloseTo(.004, 6);
    expect(head.base.every((value, i) => value === original[i])).toBe(true);
    writeToGeometry(head, geometry, applyTools(rig, zeroValues()));
    expect(geometry.getAttribute("position").array.every((value, i) => value === original[i])).toBe(true);
    geometry.dispose();
  });

  it("heykeldeki ölçümleri ve 3 mm uzunluk değişimini doğru izler", () => {
    const extra = findExtraAnchors(head.base, rig.anchors);
    const before = computeMeasurements(head.base, rig.anchors, extra);
    const after = computeMeasurements(applyTools(rig, { ...zeroValues(), length: 3 }), rig.anchors, extra);
    expect(Number.isFinite(before.nasofrontal)).toBe(true);
    expect(Number.isFinite(before.nasolabial)).toBe(true);
    expect(before.alarWidth).toBeGreaterThan(10);
    expect(after.length - before.length).toBeCloseTo(3, 1);
  });
});
