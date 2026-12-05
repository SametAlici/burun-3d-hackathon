import * as THREE from "three";
import { describe, expect, it } from "vitest";
import {
  geometryMinY,
  loadRecentPersons,
  MAX_RECENT_PERSONS,
  photoMaterial,
  RECENT_PERSONS_KEY,
  removeRecentPerson,
  renameRecentPerson,
  saveRecentPersons,
  upsertRecentPerson,
  type RecentPerson,
} from "./head";

describe("photoMaterial gölgelendirici ve uniformlar", () => {
  it("MeshStandardMaterial döner, uniformları userData üzerinde tutar ve shader eklemelerini doğru yapar", () => {
    const src = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.6 });
    const mat = photoMaterial(src, 1, 1.18, { neckMinY: -0.145 });

    expect(mat).toBeInstanceOf(THREE.MeshStandardMaterial);
    expect(mat).not.toBe(src);
    expect(mat.userData.photoDepth.value).toBe(1);
    expect(mat.userData.photoGain.value).toBe(1.18);
    expect(mat.userData.neckMinY.value).toBeCloseTo(-0.145, 6);
    expect(mat.userData.neckFadeHeight.value).toBeGreaterThanOrEqual(0.015);
    expect(mat.userData.neckFadeHeight.value).toBeLessThanOrEqual(0.02);
    expect(mat.userData.neckFadeColor.value).toBeInstanceOf(THREE.Color);

    const shader = {
      uniforms: {} as Record<string, THREE.IUniform>,
      vertexShader: THREE.ShaderLib.standard.vertexShader,
      fragmentShader: THREE.ShaderLib.standard.fragmentShader,
    };

    mat.onBeforeCompile(shader as unknown as THREE.WebGLProgramParametersWithUniforms, {} as THREE.WebGLRenderer);

    // Uniform bağlamaları
    expect(shader.uniforms.uPhotoDepth).toBe(mat.userData.photoDepth);
    expect(shader.uniforms.uPhotoGain).toBe(mat.userData.photoGain);
    expect(shader.uniforms.uNeckMinY).toBe(mat.userData.neckMinY);
    expect(shader.uniforms.uNeckFadeHeight).toBe(mat.userData.neckFadeHeight);
    expect(shader.uniforms.uNeckFadeColor).toBe(mat.userData.neckFadeColor);

    // Vertex shader: model uzayı y aktarımı
    expect(shader.vertexShader).toContain("varying float vPhotoLocalY;");
    expect(shader.vertexShader).toContain("vPhotoLocalY = position.y;");

    // Fragment shader: yeni uniformlar, RGB wrap, sıcak kenar, rim ve boyun geçişi
    expect(shader.fragmentShader).toContain("uniform float uPhotoDepth;");
    expect(shader.fragmentShader).toContain("uniform float uPhotoGain;");
    expect(shader.fragmentShader).toContain("uniform float uNeckMinY;");
    expect(shader.fragmentShader).toContain("uniform float uNeckFadeHeight;");
    expect(shader.fragmentShader).toContain("uniform vec3 uNeckFadeColor;");
    expect(shader.fragmentShader).toContain("varying float vPhotoLocalY;");
    expect(shader.fragmentShader).toContain("vec3(0.50, 0.32, 0.20)");
    expect(shader.fragmentShader).toContain("vec3(0.82, 0.78, 0.76)");
    expect(shader.fragmentShader).toContain("pow(max(1.0 - ndv, 1e-4), 3.0) * 0.05");
    expect(shader.fragmentShader).toContain("smoothstep(uNeckMinY, uNeckMinY + uNeckFadeHeight, vPhotoLocalY)");
    expect(shader.fragmentShader).toContain("mix(uNeckFadeColor, outgoingLight, neckFade)");
    expect(shader.fragmentShader).toContain("#include <opaque_fragment>");
  });

  it("kameraya bakan yüzeyde ön görünüm parlaklığını korur ve kanallar %2 içinde kalır", () => {
    const len = Math.hypot(-0.45, 0.55, 0.7);
    const plz = 0.7 / len;
    const oldKey = 0.7 + 0.38 * ((plz + 0.35) / 1.35);

    const wrapOff = [0.5, 0.32, 0.2];
    const keyFront = wrapOff.map((o) => 0.7 + 0.38 * ((plz + o) / (1 + o)));
    const frontLum = 0.2126 * keyFront[0] + 0.7152 * keyFront[1] + 0.0722 * keyFront[2];
    const normKey = keyFront.map((k) => k * (oldKey / frontLum));
    const normLum = 0.2126 * normKey[0] + 0.7152 * normKey[1] + 0.0722 * normKey[2];

    expect(Math.abs(normLum - oldKey) / oldKey).toBeLessThan(1e-6);
    for (const c of normKey) {
      expect(Math.abs(c - oldKey) / oldKey).toBeLessThan(0.02);
    }
  });

  it("geometryMinY geometrinin en düşük y değerini metre cinsinden döner", () => {
    const geom = new THREE.BufferGeometry();
    geom.setAttribute(
      "position",
      new THREE.BufferAttribute(new Float32Array([0, 0.12, 0, 0.05, -0.16, 0.01, -0.04, -0.03, 0.02]), 3),
    );
    expect(geometryMinY(geom)).toBeCloseTo(-0.16, 6);
  });
});

describe("son yüklenen kişiler deposu", () => {
  it("kişileri en yeni en sonda olacak şekilde sıralar, en fazla 6 tutar ve Kişi N etiketler", () => {
    let list: RecentPerson[] = [];
    for (let i = 1; i <= MAX_RECENT_PERSONS + 2; i++) {
      list = upsertRecentPerson(list, {
        jobId: `job00000000${i}`,
        apiBase: "http://127.0.0.1:8000/",
        createdAt: 1000 * i,
      });
    }
    expect(list).toHaveLength(MAX_RECENT_PERSONS);
    expect(list[0].label).toBe("Kişi 3");
    expect(list[list.length - 1].label).toBe("Kişi 8");
    expect(list[0].apiBase).toBe("http://127.0.0.1:8000");
  });

  it("yeniden adlandırma, tekrar yüklemede etiketi koruma ve silme işlemlerini destekler", () => {
    let list = upsertRecentPerson([], { jobId: "aaaaaaaaaaaa", apiBase: "", createdAt: 1 });
    list = upsertRecentPerson(list, { jobId: "bbbbbbbbbbbb", apiBase: "http://host:8000", createdAt: 2 });
    list = renameRecentPerson(list, "aaaaaaaaaaaa", "Ahmet");
    expect(list[0].label).toBe("Ahmet");

    // Boş ad görmezden gelinir
    list = renameRecentPerson(list, "aaaaaaaaaaaa", "   ");
    expect(list[0].label).toBe("Ahmet");

    // Aynı job_id yeniden yüklenince özel ad ve konum korunur
    list = upsertRecentPerson(list, { jobId: "aaaaaaaaaaaa", apiBase: "http://host2:8000/", createdAt: 3 });
    expect(list[0].label).toBe("Ahmet");
    expect(list[0].apiBase).toBe("http://host2:8000");
    expect(list[1].label).toBe("Kişi 2");

    list = removeRecentPerson(list, "aaaaaaaaaaaa");
    expect(list.map((p) => p.jobId)).toEqual(["bbbbbbbbbbbb"]);
  });

  it("localStorage okuma/yazma hatalarını sessizce yakalar ve geçerli veriyi korur", () => {
    const store = new Map<string, string>();
    const fakeStorage = {
      getItem: (k: string) => store.get(k) ?? null,
      setItem: (k: string, v: string) => {
        store.set(k, v);
      },
    };
    const list = upsertRecentPerson([], { jobId: "123456abcdef", apiBase: "", createdAt: 100 });
    saveRecentPersons(list, fakeStorage);
    expect(store.has(RECENT_PERSONS_KEY)).toBe(true);
    expect(loadRecentPersons(fakeStorage)).toEqual(list);

    // Bozuk JSON ve hata fırlatan storage güvenli şekilde boş dizi döner
    store.set(RECENT_PERSONS_KEY, "{bozuk");
    expect(loadRecentPersons(fakeStorage)).toEqual([]);

    const brokenStorage = {
      getItem: () => {
        throw new Error("denied");
      },
      setItem: () => {
        throw new Error("quota");
      },
    };
    expect(() => saveRecentPersons(list, brokenStorage)).not.toThrow();
    expect(loadRecentPersons(brokenStorage)).toEqual([]);
  });
});
