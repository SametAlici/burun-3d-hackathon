import * as THREE from "three";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  baseNormals,
  clearRecentPersons,
  FACE_FADE_BACK_MARGIN,
  FACE_FADE_FRONT_MARGIN,
  faceFadeMaterial,
  filterRecentPersons,
  geometryEarZ,
  geometryMinY,
  HEAD_DISPLAY_KEY,
  loadHeadDisplay,
  loadRecentPersons,
  MAX_RECENT_PERSONS,
  photoMaterial,
  loadRegionMatMap,
  RECENT_PERSONS_KEY,
  removeHairFromBase,
  removeRecentPerson,
  renameRecentPerson,
  saveHeadDisplay,
  saveRecentPersons,
  sortRecentPersonsNewestFirst,
  subPositions,
  upsertRecentPerson,
  writeToGeometry,
  type HeadData,
  type RecentPerson,
} from "./head";
import type { ReconResponse } from "./api";

describe("isteğe bağlı bölge malzeme haritası", () => {
  const response: ReconResponse = { job_id: "aaaaaaaaaaaa", mode_used: "fast", glb_url: "/files/aaaaaaaaaaaa/head.glb",
    vmap_url: "/files/aaaaaaaaaaaa/vmap.json", regions_url: "/files/aaaaaaaaaaaa/regions.json", timings: {}, warnings: [], errors_px: {} };
  afterEach(() => vi.restoreAllMocks());

  it("eski işlerde hiç doku isteği yapmaz", async () => {
    const load = vi.spyOn(THREE.TextureLoader.prototype, "loadAsync");
    expect(await loadRegionMatMap("", response, {})).toBeNull();
    expect(await loadRegionMatMap("", { ...response, region_mat_url: null }, { region_mat_file: false })).toBeNull();
    expect(load).not.toHaveBeenCalled();
  });

  it.each(["response", "meta"])("%s açıkça bildirdiğinde doğrusal GLB yönünde yükler", async source => {
    const texture = new THREE.Texture();
    const load = vi.spyOn(THREE.TextureLoader.prototype, "loadAsync").mockResolvedValue(texture);
    const resp = source === "response" ? { ...response, region_mat_url: "/files/aaaaaaaaaaaa/region_mat.png" } : response;
    expect(await loadRegionMatMap("https://gpu", resp, { region_mat_file: source === "meta" })).toBe(texture);
    expect(load).toHaveBeenCalledWith("https://gpu/files/aaaaaaaaaaaa/region_mat.png");
    expect(texture.flipY).toBe(false);
    expect(texture.colorSpace).toBe(THREE.NoColorSpace);
    expect(texture.minFilter).toBe(THREE.LinearFilter);
    expect(texture.magFilter).toBe(THREE.LinearFilter);
    expect(texture.wrapS).toBe(THREE.ClampToEdgeWrapping);
    expect(texture.wrapT).toBe(THREE.ClampToEdgeWrapping);
    expect(texture.generateMipmaps).toBe(false);
  });

  it("yükleme veya çözme hatasında haritasız devam eder", async () => {
    vi.spyOn(THREE.TextureLoader.prototype, "loadAsync").mockRejectedValue(new Error("decode failed"));
    expect(await loadRegionMatMap("", response, { region_mat_file: true })).toBeNull();
  });

  it("harita ve yüz modlarına göre shader önbelleğini ayırır; parıltı boyun geçişinden önce kalır", () => {
    const keys = new Set<string>();
    for (const faceOnly of [false, true]) for (const enabled of [false, true]) {
      const texture = enabled ? new THREE.Texture() : null;
      const source = new THREE.MeshStandardMaterial({ map: new THREE.Texture() });
      const material = photoMaterial(source, 1, 1.18, { faceOnly, regionMatMap: texture });
      const shader = { uniforms: {} as Record<string, THREE.IUniform>, vertexShader: THREE.ShaderLib.standard.vertexShader,
        fragmentShader: THREE.ShaderLib.standard.fragmentShader };
      material.onBeforeCompile(shader as unknown as THREE.WebGLProgramParametersWithUniforms, {} as THREE.WebGLRenderer);
      expect(shader.uniforms.uRegionMatMap.value).toBe(texture);
      expect(shader.uniforms.uHasRegionMat.value).toBe(enabled ? 1 : 0);
      expect(shader.uniforms.uRegionMatMap).toBe(material.userData.photoUniforms.uRegionMatMap);
      expect(shader.fragmentShader).toContain("#ifdef USE_MAP");
      expect(shader.fragmentShader).toContain("texture2D(uRegionMatMap, vMapUv)");
      expect(shader.fragmentShader).toContain("float specStr = 0.0;");
      expect(shader.fragmentShader).toContain("float eyeMask = 0.0;");
      expect(shader.fragmentShader).toContain("float sss = 1.0;");
      const broad = shader.fragmentShader.indexOf("outgoingLight += vec3(specBroad)");
      const shoulder = shader.fragmentShader.indexOf("vec3 hiPart");
      const eye = shader.fragmentShader.indexOf("float catchlight");
      const neck = shader.fragmentShader.indexOf("float neckFade");
      expect(broad).toBeLessThan(shoulder);
      expect(shoulder).toBeLessThan(eye);
      expect(eye).toBeLessThan(neck);
      keys.add(material.customProgramCacheKey());
    }
    expect(keys.size).toBe(4);
  });
});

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
  it("kişileri en yeni en sonda olacak şekilde sıralar, en fazla 200 tutar ve Kişi N etiketler", () => {
    expect(MAX_RECENT_PERSONS).toBe(200);
    let list: RecentPerson[] = [];
    for (let i = 1; i <= MAX_RECENT_PERSONS + 2; i++) {
      list = upsertRecentPerson(list, {
        jobId: `job${String(i).padStart(9, "0")}`,
        apiBase: "http://127.0.0.1:8000/",
        createdAt: 1000 * i,
      });
    }
    expect(list).toHaveLength(MAX_RECENT_PERSONS);
    expect(list[0].label).toBe("Kişi 3");
    expect(list[list.length - 1].label).toBe(`Kişi ${MAX_RECENT_PERSONS + 2}`);
    expect(list[0].apiBase).toBe("http://127.0.0.1:8000");

    // En yeniden en eskiye sıralama ve arama filtresi
    const newestFirst = sortRecentPersonsNewestFirst(list);
    expect(newestFirst[0].label).toBe(`Kişi ${MAX_RECENT_PERSONS + 2}`);
    expect(newestFirst[newestFirst.length - 1].label).toBe("Kişi 3");

    expect(filterRecentPersons(newestFirst, "Kişi 15")).toEqual(
      expect.arrayContaining([expect.objectContaining({ label: "Kişi 15" })]),
    );
    expect(filterRecentPersons(newestFirst, "job000000042")).toHaveLength(1);
  });

  it("yeniden adlandırma, tekrar yüklemede etiketi koruma, silme ve tümünü temizleme işlemlerini destekler", () => {
    let list = upsertRecentPerson([], { jobId: "aaaaaaaaaaaa", apiBase: "", createdAt: 1 });
    list = upsertRecentPerson(list, { jobId: "bbbbbbbbbbbb", apiBase: "http://host:8000", createdAt: 2 });
    list = renameRecentPerson(list, "aaaaaaaaaaaa", "Ahmet");
    expect(list[0].label).toBe("Ahmet");

    // Boş ad görmezden gelinir
    list = renameRecentPerson(list, "aaaaaaaaaaaa", "   ");
    expect(list[0].label).toBe("Ahmet");

    // Aynı job_id yeniden yüklenince özel ad ve konum korunur, çoğaltılmaz
    list = upsertRecentPerson(list, { jobId: "aaaaaaaaaaaa", apiBase: "http://host2:8000/", createdAt: 3 });
    expect(list).toHaveLength(2);
    expect(list[0].label).toBe("Ahmet");
    expect(list[0].apiBase).toBe("http://host2:8000");
    expect(list[1].label).toBe("Kişi 2");

    list = removeRecentPerson(list, "aaaaaaaaaaaa");
    expect(list.map((p) => p.jobId)).toEqual(["bbbbbbbbbbbb"]);

    const store = new Map<string, string>();
    const fakeStorage = {
      getItem: (k: string) => store.get(k) ?? null,
      setItem: (k: string, v: string) => {
        store.set(k, v);
      },
    };
    saveRecentPersons(list, fakeStorage);
    expect(loadRecentPersons(fakeStorage)).toHaveLength(1);
    expect(clearRecentPersons(fakeStorage)).toEqual([]);
    expect(loadRecentPersons(fakeStorage)).toEqual([]);
  });

  it("localStorage okuma/yazma hatalarını sessizce yakalar ve eski biçim kayıtları sorunsuz geçirir", () => {
    const store = new Map<string, string>();
    const fakeStorage = {
      getItem: (k: string) => store.get(k) ?? null,
      setItem: (k: string, v: string) => {
        store.set(k, v);
      },
    };
    // Eski kayıtların göçü (eksik alanlar veya snake_case alanlar + 6'dan fazla kayıt)
    const legacy = [
      { jobId: "111111111111", apiBase: "http://host:8000/", createdAt: 100, label: "Kişi 1" },
      { job_id: "222222222222", api_base: "", created_at: 200, name: "Ayşe" },
      { jobId: "111111111111", apiBase: "", createdAt: 300, label: "Tekrar" }, // yinelenen atlanmalı
      { jobId: "333333333333" }, // eksik label → Kişi 3
    ];
    store.set(RECENT_PERSONS_KEY, JSON.stringify(legacy));
    const migrated = loadRecentPersons(fakeStorage);
    expect(migrated).toEqual([
      { jobId: "111111111111", apiBase: "http://host:8000", createdAt: 100, label: "Kişi 1" },
      { jobId: "222222222222", apiBase: "", createdAt: 200, label: "Ayşe" },
      { jobId: "333333333333", apiBase: "", createdAt: 0, label: "Kişi 3" },
    ]);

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


describe("upsertRecentPerson ad parametresi", () => {
  it("linkteki adı kullanır ve var olan kaydın adını günceller", () => {
    let list = upsertRecentPerson([], { jobId: "aaaaaaaaaaaa", apiBase: "", createdAt: 1, label: "Kişi 3" });
    expect(list[0].label).toBe("Kişi 3");
    list = upsertRecentPerson(list, { jobId: "aaaaaaaaaaaa", apiBase: "", label: "Kişi 4" });
    expect(list).toHaveLength(1);
    expect(list[0].label).toBe("Kişi 4");
  });
});

describe("saçsız kafa eşlemesi (taban → ince mesh) ve Kafa görünümü kalıcılığı", () => {
  function makeSubdividedPatch(hairOffsets: Float32Array | null): HeadData {
    // 3 taban noktası (0, 1: kafa derisi; 2: yüz/burun) + 3 kenar noktası (3=(0,1), 4=(1,2), 5=(2,0))
    // Düzlem z = 0 üzerinde, normaller +z yönünde (0, 0, 1)
    const base = new Float32Array([
      0, 0, 0,       // 0 (kafa derisi)
      0.1, 0, 0,     // 1 (kafa derisi)
      0, 0.1, 0,     // 2 (yüz/burun)
    ]);
    const subPos = new Float32Array([
      0, 0, 0,         // 0
      0.1, 0, 0,       // 1
      0, 0.1, 0,       // 2
      0.05, 0, 0,      // 3 (ebeveynler: 0, 1)
      0.05, 0.05, 0,   // 4 (ebeveynler: 1, 2)
      0, 0.05, 0,      // 5 (ebeveynler: 2, 0)
    ]);
    // 4 alt üçgen (saat yönünün tersi → normal +z)
    const subIndex = new Uint32Array([
      0, 3, 5,
      3, 1, 4,
      5, 4, 2,
      3, 4, 5,
    ]);
    const parents = new Int32Array([
      0, 0,
      1, 1,
      2, 2,
      0, 1,
      1, 2,
      2, 0,
    ]);
    const vmap = Int32Array.from({ length: 6 }, (_, i) => i);
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(subPos.slice(), 3));
    geometry.setAttribute("normal", new THREE.BufferAttribute(baseNormals(subPos, subIndex), 3));
    geometry.setIndex(new THREE.BufferAttribute(subIndex.slice(), 1));
    return {
      geometry,
      material: new THREE.MeshStandardMaterial(),
      vmap,
      base,
      subPos,
      subIndex,
      parents,
      noseMask: null,
      hairOffsets,
      source: "server",
    };
  }

  it("taban saç ofsetlerini normal boyunca çıkarır, ince kenar noktalarına parents ile taşır ve burun aracıyla birleşir", () => {
    // 0: 0.020 m saç, 1: 0.010 m saç, 2: 0 m (yüz/burun)
    const head = makeSubdividedPatch(new Float32Array([0.02, 0.01, 0]));

    // Burun aracı yalnız 2. noktayı +0.004 m öne (+z) iter
    const noseMoved = head.base.slice();
    noseMoved[3 * 2 + 2] += 0.004;

    const hairlessAfter = removeHairFromBase(head, noseMoved);
    // Taban: kafa derisi -z yönünde çekilir, burun noktası araç hareketini korur
    expect(hairlessAfter[3 * 0 + 2]).toBeCloseTo(-0.02, 5);
    expect(hairlessAfter[3 * 1 + 2]).toBeCloseTo(-0.01, 5);
    expect(hairlessAfter[3 * 2 + 2]).toBeCloseTo(0.004, 5);

    // İnce (subdivided) mesh: kenar noktaları iki ebeveyninin delta ortalamasını alır
    const fine = subPositions(head, hairlessAfter);
    expect(fine[3 * 3 + 2]).toBeCloseTo(0.5 * (-0.02 + -0.01), 5); // kenar (0,1)
    expect(fine[3 * 4 + 2]).toBeCloseTo(0.5 * (-0.01 + 0.004), 5); // kenar (1,2)
    expect(fine[3 * 5 + 2]).toBeCloseTo(0.5 * (0.004 + -0.02), 5); // kenar (2,0)

    // writeToGeometry konumları yazar ve birim normalleri yeniden hesaplar
    const geom = head.geometry.clone();
    writeToGeometry(head, geom, hairlessAfter);
    const posAttr = geom.getAttribute("position") as THREE.BufferAttribute;
    const nrmAttr = geom.getAttribute("normal") as THREE.BufferAttribute;
    expect(posAttr.getZ(3)).toBeCloseTo(-0.015, 5);
    expect(posAttr.getZ(4)).toBeCloseTo(-0.003, 5);
    // Eğilen üçgen nedeniyle normaller hâlâ birim vektör ve artık (0, 0, 1) değil
    const nx = nrmAttr.getX(0), ny = nrmAttr.getY(0), nz = nrmAttr.getZ(0);
    expect(Math.hypot(nx, ny, nz)).toBeCloseTo(1, 5);
    expect(Math.abs(nx) + Math.abs(ny)).toBeGreaterThan(0.05);
    geom.dispose();
  });

  it("hairOffsets yoksa (demo kafa / eski iş) Saçsız konumu Tam ile birebir aynı kalır", () => {
    const head = makeSubdividedPatch(null);
    const out = removeHairFromBase(head, head.base);
    expect(Array.from(out)).toEqual(Array.from(head.base));
  });

  it("Kafa görünümü ayarını localStorage'da saklar ve hataları güvenle yok sayar", () => {
    const store = new Map<string, string>();
    const fakeStorage = {
      getItem: (k: string) => store.get(k) ?? null,
      setItem: (k: string, v: string) => {
        store.set(k, v);
      },
    };

    expect(loadHeadDisplay(fakeStorage)).toBe("full");
    saveHeadDisplay("hairless", fakeStorage);
    expect(store.get(HEAD_DISPLAY_KEY)).toBe("hairless");
    expect(loadHeadDisplay(fakeStorage)).toBe("hairless");

    saveHeadDisplay("face", fakeStorage);
    expect(loadHeadDisplay(fakeStorage)).toBe("face");

    // Bilinmeyen değer varsayılana düşer
    store.set(HEAD_DISPLAY_KEY, "gecersiz");
    expect(loadHeadDisplay(fakeStorage)).toBe("full");

    const brokenStorage = {
      getItem: () => {
        throw new Error("denied");
      },
      setItem: () => {
        throw new Error("quota");
      },
    };
    expect(() => saveHeadDisplay("face", brokenStorage)).not.toThrow();
    expect(loadHeadDisplay(brokenStorage)).toBe("full");
  });

  it("Sadece yüz modunda photoMaterial ve faceFadeMaterial saydamlık + depthWrite + z geçişi kurar", () => {
    const src = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.6 });
    const earZ = -0.015;
    const pMat = photoMaterial(src, 1, 1.18, { neckMinY: -0.14, earZ, faceOnly: true });
    expect(pMat.transparent).toBe(true);
    expect(pMat.depthWrite).toBe(true);
    expect(pMat.userData.faceFadeEnabled.value).toBe(1);
    expect(pMat.userData.faceFadeMinZ.value).toBeCloseTo(earZ - FACE_FADE_BACK_MARGIN, 6);
    expect(pMat.userData.faceFadeMaxZ.value).toBeCloseTo(earZ + FACE_FADE_FRONT_MARGIN, 6);

    const sh = {
      uniforms: {} as Record<string, THREE.IUniform>,
      vertexShader: THREE.ShaderLib.standard.vertexShader,
      fragmentShader: THREE.ShaderLib.standard.fragmentShader,
    };
    pMat.onBeforeCompile(sh as unknown as THREE.WebGLProgramParametersWithUniforms, {} as THREE.WebGLRenderer);
    expect(sh.vertexShader).toContain("vPhotoLocalZ = position.z;");
    expect(sh.fragmentShader).toContain("smoothstep(uFaceFadeMinZ, uFaceFadeMaxZ, vPhotoLocalZ)");
    expect(sh.fragmentShader).toContain("discard;");

    const fMat = faceFadeMaterial(src, { earZ, neckMinY: -0.14 });
    expect(fMat.transparent).toBe(true);
    expect(fMat.depthWrite).toBe(true);
    expect(fMat.userData.faceFadeMinZ.value).toBeCloseTo(earZ - FACE_FADE_BACK_MARGIN, 6);
    expect(fMat.userData.faceFadeMaxZ.value).toBeCloseTo(earZ + FACE_FADE_FRONT_MARGIN, 6);

    // geometryEarZ kulak bölgesindeki yanal uçların z ortalamasını verir
    const pts: number[] = [
      0, 0.12, 0.0,     // tepe
      0, -0.14, 0.0,    // boyun altı
      0, 0.0, 0.11,     // burun ucu
      0, 0.0, -0.12,    // kafa arkası
    ];
    for (let i = 0; i < 8; i++) {
      const side = i % 2 === 0 ? 1 : -1;
      pts.push(side * 0.082, -0.01 + (i % 3) * 0.005, -0.018);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(pts), 3));
    expect(geometryEarZ(g)).toBeCloseTo(-0.018, 4);
    g.dispose();
  });
});
