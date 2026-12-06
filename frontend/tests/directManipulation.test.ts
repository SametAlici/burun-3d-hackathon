import { readFile } from "node:fs/promises";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { createHandleBinding, dragHandleValues, handlePosition, isProfileDirection, stepHandleValues, type HandleBinding } from "../src/lib/directManipulation";
import { prepareDemoHead, type HeadData } from "../src/lib/head";
import { applyTools, buildRig, zeroValues, type NoseRig, type Vec3 } from "../src/lib/nose";
import { newCamState, setCameraEditing } from "../src/ui/HeadCanvas";

let head: HeadData;
let rig: NoseRig;
beforeAll(async () => {
  const bytes = await readFile(new URL("../public/models/david-head.glb", import.meta.url));
  const gltf = await new GLTFLoader().parseAsync(new Uint8Array(bytes).buffer, "");
  const mesh = gltf.scene.children[0] as THREE.Mesh;
  head = prepareDemoHead(mesh.geometry);
  mesh.geometry.dispose(); (mesh.material as THREE.Material).dispose();
  rig = buildRig(head.base, head.noseMask);
}, 20000);
afterAll(() => { head?.geometry.dispose(); head?.material.dispose(); });

function delta(binding: HandleBinding, projection: number, rotation = 0): Vec3 {
  const a = binding.columns[binding.kind === "hump" ? "hump" : "tipProjection"]!;
  const b = binding.columns.tipRotation ?? [0, 0, 0];
  return [a[0] * projection + b[0] * rotation, a[1] * projection + b[1] * rotation, a[2] * projection + b[2] * rotation];
}

describe("profilde doğrudan burun düzenlemesi", () => {
  it("kamera kilidi iki görünümü kare beklemeden kapatır ve iptal/bırakmada serbest bırakır", () => {
    const cam = newCamState({ pos: new THREE.Vector3(0.5, 0, 0), target: new THREE.Vector3() });
    const before = { enabled: true }, after = { enabled: true };
    cam.controls.add(before); cam.controls.add(after);
    setCameraEditing(cam, true);
    expect(before.enabled || after.enabled).toBe(false);
    setCameraEditing(cam, false);
    expect(before.enabled && after.enabled).toBe(true);
    expect(cam.editing).toBe(false);
  });
  it("iki profili kabul eder; ön, 45 derece ve alttan tutamaçları gizler", () => {
    expect(isProfileDirection([1, 0, 0])).toBe(true);
    expect(isProfileDirection([-10, 1, 1])).toBe(true);
    for (const direction of [[0, 0, 1], [1, 0, 1], [0, 1, 0], [0, 0, 0]] as Vec3[]) expect(isProfileDirection(direction)).toBe(false);
  });
  it("tutamaçlar değişmiş yüzeydeki rhinion ve tip çapalarına bağlanır", () => {
    const positions = applyTools(rig, { ...zeroValues(), hump: -2, tipRotation: 5 });
    for (const [kind, anchor] of [["hump", "rhinion"], ["tip", "tip"]] as const) {
      const i = rig.anchors[anchor] * 3;
      expect(handlePosition(rig, positions, kind)).toEqual(Array.from(positions.slice(i, i + 3)));
    }
  });
  it("kemer sürüklemesi gerçek deformasyonla kalibre edilir ve yalnız kemer aracını değiştirir", () => {
    const values = { ...zeroValues(), hump: -1, radix: 0.8, tipRotation: 4 };
    const binding = createHandleBinding(rig, "hump", values);
    const next = dragHandleValues(binding, delta(binding, -1.5));
    expect(next).toEqual({ ...values, hump: -2.5 });
    expect(values.hump).toBe(-1);
  });
  it("çapraz uç sürüklemesi çıkıklık ve kalkıklığı birlikte günceller", () => {
    const values = { ...zeroValues(), tipProjection: 1, tipRotation: 4, tipWidth: -0.7 };
    const binding = createHandleBinding(rig, "tip", values);
    const movement = delta(binding, 1, 2);
    const next = dragHandleValues(binding, movement);
    expect(next).toEqual({ ...values, tipProjection: 2, tipRotation: 6 });
    const before = handlePosition(rig, applyTools(rig, values), "tip");
    const after = handlePosition(rig, applyTools(rig, next), "tip");
    expect(Math.hypot(after[1] - before[1] - movement[1], after[2] - before[2] - movement[2])).toBeLessThan(0.0002);
  });
  it("uzun sürükleme sınırları aşmaz, ters hareket ve en üst değerde kalibrasyon çalışır", () => {
    const binding = createHandleBinding(rig, "tip", { ...zeroValues(), tipProjection: 4, tipRotation: 15 });
    expect(dragHandleValues(binding, delta(binding, 99, 99))).toMatchObject({ tipProjection: 4, tipRotation: 15 });
    expect(dragHandleValues(binding, delta(binding, -99, -99))).toMatchObject({ tipProjection: -4, tipRotation: -15 });
    const hump = createHandleBinding(rig, "hump", zeroValues());
    expect(dragHandleValues(hump, delta(hump, 99)).hump).toBe(2);
    expect(dragHandleValues(hump, delta(hump, -99)).hump).toBe(-4);
  });
  it("aynı başlangıçtan hesaplar; durma, geri dönüş veya geçersiz ışın değerleri birikme yapmaz", () => {
    const binding = createHandleBinding(rig, "hump", { ...zeroValues(), hump: -1 });
    expect(dragHandleValues(binding, delta(binding, 1)).hump).toBe(0);
    expect(dragHandleValues(binding, delta(binding, -1)).hump).toBe(-2);
    expect(dragHandleValues(binding, [0, 0, 0])).toEqual(binding.initial);
    expect(dragHandleValues(binding, [Number.NaN, 1, 0])).toEqual(binding.initial);
  });
  it("tekil kalibrasyon matrisi geometriye NaN/Infinity göndermez", () => {
    const binding: HandleBinding = { kind: "tip", initial: zeroValues(), columns: { tipProjection: [0, 0, 0], tipRotation: [0, 0, 0] } };
    expect(dragHandleValues(binding, [0, 0.1, 0.1])).toEqual(zeroValues());
  });
  it("ok tuşları mevcut slider adımlarını ve Shift çarpanını kullanır", () => {
    expect(stepHandleValues("hump", zeroValues(), "ArrowLeft", false)?.hump).toBe(-0.1);
    expect(stepHandleValues("hump", zeroValues(), "ArrowRight", true)?.hump).toBe(1);
    expect(stepHandleValues("tip", zeroValues(), "ArrowUp", false)?.tipRotation).toBe(0.5);
    expect(stepHandleValues("tip", zeroValues(), "ArrowDown", true)?.tipRotation).toBe(-5);
    expect(stepHandleValues("tip", zeroValues(), "ArrowRight", false)?.tipProjection).toBe(0.1);
    expect(stepHandleValues("hump", zeroValues(), "ArrowUp", false)).toBeNull();
    expect(stepHandleValues("tip", zeroValues(), "Enter", false)).toBeNull();
  });
});
