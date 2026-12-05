import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { metaUrl, type MetaCamera } from "./api";
import { makeDemoHead } from "./demoHead";
import { computeAnchors } from "./nose";
import {
  cameraCenter,
  computePhotoDistance,
  DISTANCE,
  effectiveDistance,
  FOV,
  fovForDistance,
  frontTarget,
  loadPerspective,
  PERSPECTIVE_KEY,
  PHOTO_DIST_MAX,
  PHOTO_DIST_MIN,
  savePerspective,
  VIEWS,
  viewPose,
} from "./views";

/** Y ekseni etrafında theta radyan döndüren 3x3 matris (OpenCV kamera yönüyle uyumlu). */
function rotY(theta: number): number[][] {
  const c = Math.cos(theta);
  const s = Math.sin(theta);
  return [
    [c, 0, s],
    [0, 1, 0],
    [-s, 0, c],
  ];
}

/** Bilinen kamera merkezi C ve dönme matrisi R için t = −R·C üretir (X_cam = R·X + t). */
function makeCamera(R: number[][], C: [number, number, number]): MetaCamera {
  const t = [
    -(R[0][0] * C[0] + R[0][1] * C[1] + R[0][2] * C[2]),
    -(R[1][0] * C[0] + R[1][1] * C[1] + R[1][2] * C[2]),
    -(R[2][0] * C[0] + R[2][1] * C[1] + R[2][2] * C[2]),
  ];
  return { R, t, f: 1200, cx: 512, cy: 512 };
}

describe("meta kamera mesafe hesabı (C = −Rᵀ·t)", () => {
  it("bilinen R ve t için kamera merkezini ve hedef mesafesini tam hesaplar", () => {
    // OpenCV ön kamera: R = diag(1, -1, -1), t = [0, 0, 0.35] → C = (0, 0, 0.35)
    const frontOpenCv: MetaCamera = {
      R: [
        [1, 0, 0],
        [0, -1, 0],
        [0, 0, -1],
      ],
      t: [0, 0, 0.35],
    };
    const c1 = cameraCenter(frontOpenCv);
    expect(c1).not.toBeNull();
    expect(c1!.x).toBeCloseTo(0, 6);
    expect(c1!.y).toBeCloseTo(0, 6);
    expect(c1!.z).toBeCloseTo(0.35, 6);

    // 45° dönük kamera: bilinen C = (-0.24, 0.02, 0.24), hedef = (0, 0.02, 0.04)
    const R45 = rotY(Math.PI / 4);
    const cam45 = makeCamera(R45, [-0.24, 0.02, 0.24]);
    const c2 = cameraCenter(cam45);
    expect(c2).not.toBeNull();
    expect(c2!.x).toBeCloseTo(-0.24, 6);
    expect(c2!.y).toBeCloseTo(0.02, 6);
    expect(c2!.z).toBeCloseTo(0.24, 6);

    // Mesafe |C − hedef| = hypot(-0.24, 0, 0.20) = sqrt(0.0976) ≈ 0.31241 m
    const target = new THREE.Vector3(0, 0.02, 0.04);
    const d = computePhotoDistance({ front: cam45 }, target);
    expect(d).toBeCloseTo(Math.hypot(0.24, 0.2), 6);
  });

  it("front kamerası varsa diğer kameralara öncelik verir; yoksa diğer kameraların medyanını alır", () => {
    const target = new THREE.Vector3(0, 0, 0);
    const R = [
      [1, 0, 0],
      [0, -1, 0],
      [0, 0, -1],
    ];

    // front mevcut: 0.31 m kullanılmalı (diğerleri 0.45 ve 0.50 olsa bile)
    const withFront = computePhotoDistance(
      {
        front: makeCamera(R, [0, 0, 0.31]),
        right45: makeCamera(rotY(-Math.PI / 4), [-0.32, 0, 0.32]),
        left45: makeCamera(rotY(Math.PI / 4), [0.35, 0, 0.35]),
      },
      target,
    );
    expect(withFront).toBeCloseTo(0.31, 6);

    // front yok, tek sayıda kamera (0.28, 0.36, 0.48) → medyan 0.36
    const oddFallback = computePhotoDistance(
      {
        right45: makeCamera(R, [0, 0, 0.48]),
        left45: makeCamera(R, [0, 0, 0.28]),
        right90: makeCamera(R, [-0.36, 0, 0]),
      },
      target,
    );
    expect(oddFallback).toBeCloseTo(0.36, 6);

    // front yok, çift sayıda kamera (0.30, 0.40) → medyan 0.35
    const evenFallback = computePhotoDistance(
      {
        right45: makeCamera(R, [0, 0, 0.3]),
        left45: makeCamera(R, [0, 0, 0.4]),
      },
      target,
    );
    expect(evenFallback).toBeCloseTo(0.35, 6);
  });

  it("mesafeyi [0,25, 0,6] m aralığına kırpar ve geçersiz veride undefined döner", () => {
    const target: [number, number, number] = [0, 0, 0];
    const I = [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
    ];

    expect(computePhotoDistance({ front: makeCamera(I, [0, 0, 0.12]) }, target)).toBe(PHOTO_DIST_MIN);
    expect(computePhotoDistance({ front: makeCamera(I, [0, 0, 1.4]) }, target)).toBe(PHOTO_DIST_MAX);
    expect(computePhotoDistance({}, target)).toBeUndefined();
    expect(computePhotoDistance(undefined, target)).toBeUndefined();
    expect(cameraCenter({ R: [[1, 0]], t: [0, 0, 0.3] })).toBeNull();
    expect(cameraCenter({ R: I, t: [0, Number.NaN, 0.3] })).toBeNull();
  });
});

describe("FOV formülü ve görünüm pozları", () => {
  it("0,5 m'de 24° verir ve tüm mesafelerde çerçevelenen yüksekliği sabit tutar", () => {
    expect(fovForDistance(DISTANCE)).toBeCloseTo(FOV, 6);

    // 0,3 m'de beklenen değer: 2 · atan(tan(12°) · 0.5 / 0.3) derece
    const expected03 = (2 * Math.atan((Math.tan((12 * Math.PI) / 180) * 0.5) / 0.3) * 180) / Math.PI;
    expect(fovForDistance(0.3)).toBeCloseTo(expected03, 6);

    // Her mesafede d · tan(fov/2) = 0,5 · tan(12°) sabitliği
    const refHalfHeight = DISTANCE * Math.tan(((FOV / 2) * Math.PI) / 180);
    for (const d of [0.25, 0.3, 0.35, 0.42, 0.5, 0.6]) {
      const fov = fovForDistance(d);
      const halfHeight = d * Math.tan(((fov / 2) * Math.PI) / 180);
      expect(halfHeight).toBeCloseTo(refHalfHeight, 6);
    }

    // Geçersiz mesafe varsayılan FOV'a düşer
    expect(fovForDistance(0)).toBeCloseTo(FOV, 6);
    expect(fovForDistance(-0.2)).toBeCloseTo(FOV, 6);
    expect(fovForDistance(Number.NaN)).toBeCloseTo(FOV, 6);
  });

  it("viewPose verilen mesafeyi tüm görünümlere uygular ve alt görünümde 0,62 çarpanını korur", () => {
    const demo = makeDemoHead();
    const { anchors } = computeAnchors(demo.positions, demo.noseMask);
    const customDist = 0.32;

    const frontPose = viewPose("front", demo.positions, anchors, customDist);
    expect(frontPose.target.distanceTo(frontTarget(demo.positions, anchors))).toBeCloseTo(0, 6);

    for (const v of VIEWS) {
      const pDefault = viewPose(v.id, demo.positions, anchors);
      const expectedDefault = v.id === "bottom" ? DISTANCE * 0.62 : DISTANCE;
      expect(pDefault.pos.distanceTo(pDefault.target)).toBeCloseTo(expectedDefault, 6);

      const pCustom = viewPose(v.id, demo.positions, anchors, customDist);
      const expectedCustom = v.id === "bottom" ? customDist * 0.62 : customDist;
      expect(pCustom.pos.distanceTo(pCustom.target)).toBeCloseTo(expectedCustom, 6);
    }
  });
});

describe("perspektif tercihi ve metaUrl", () => {
  it("demo kafada her zaman 0,5 m, sunucu kafasında moda göre fotoğraf veya klinik mesafe seçer", () => {
    expect(effectiveDistance(undefined, "photo")).toBe(DISTANCE);
    expect(effectiveDistance(undefined, "clinical")).toBe(DISTANCE);
    expect(effectiveDistance(0.33, "photo")).toBe(0.33);
    expect(effectiveDistance(0.33, "clinical")).toBe(DISTANCE);
  });

  it("perspektif seçimini localStorage'da saklar ve hataları güvenle yok sayar", () => {
    const store = new Map<string, string>();
    const fakeStorage = {
      getItem: (k: string) => store.get(k) ?? null,
      setItem: (k: string, v: string) => {
        store.set(k, v);
      },
    };

    expect(loadPerspective(fakeStorage)).toBe("photo");
    savePerspective("clinical", fakeStorage);
    expect(store.get(PERSPECTIVE_KEY)).toBe("clinical");
    expect(loadPerspective(fakeStorage)).toBe("clinical");

    savePerspective("photo", fakeStorage);
    expect(loadPerspective(fakeStorage)).toBe("photo");

    const brokenStorage = {
      getItem: () => {
        throw new Error("denied");
      },
      setItem: () => {
        throw new Error("quota");
      },
    };
    expect(() => savePerspective("clinical", brokenStorage)).not.toThrow();
    expect(loadPerspective(brokenStorage)).toBe("photo");
  });

  it("metaUrl iş kimliği için doğru adresi üretir", () => {
    expect(metaUrl("http://127.0.0.1:8000/", "abc123def456")).toBe(
      "http://127.0.0.1:8000/files/abc123def456/meta.json",
    );
    expect(metaUrl("", "abc123def456")).toBe("/files/abc123def456/meta.json");
  });
});
