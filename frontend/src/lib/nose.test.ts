import { describe, expect, it } from "vitest";
import { makeDemoHead } from "./demoHead";
import { applyTools, buildRig, computeAnchors, measuredEffect, TOOLS, zeroValues, formatValue } from "./nose";

const demo = makeDemoHead();
const rig = buildRig(demo.positions, demo.noseMask, demo.index);
const A = rig.anchors;
const y = (i: number) => demo.positions[3 * i + 1];
const x = (i: number) => demo.positions[3 * i];
const z = (i: number) => demo.positions[3 * i + 2];

describe("çapa noktaları", () => {
  it("anatomik olarak doğru sırada", () => {
    expect(y(A.nasion)).toBeGreaterThan(y(A.rhinion));
    expect(y(A.rhinion)).toBeGreaterThan(y(A.supratip));
    expect(y(A.supratip)).toBeGreaterThan(y(A.subnasale));
    expect(y(A.tip)).toBeGreaterThan(y(A.subnasale));
    expect(z(A.tip)).toBeGreaterThan(z(A.nasion));
    expect(x(A.alarBaseL)).toBeGreaterThan(A.midX + 0.008);
    expect(x(A.alarBaseR)).toBeLessThan(A.midX - 0.008);
    expect(x(A.dorsumL)).toBeGreaterThan(A.midX);
    expect(x(A.dorsumR)).toBeLessThan(A.midX);
  });
});

describe("araçlar: çekirdekte ölçülen = kaydırıcı değeri", () => {
  for (const t of TOOLS) {
    if (t.kind === "symmetry") continue;
    for (const v of [t.min, t.max]) {
      if (v === 0) continue;
      it(`${t.label} = ${v} ${t.unit}`, () => {
        const m = measuredEffect(rig, t.id, v);
        const tol = Math.max(0.03 * Math.abs(v), t.unit === "°" ? 0.3 : 0.05);
        expect(Math.abs(m - v)).toBeLessThanOrEqual(tol);
      });
    }
  }
});

describe("davranış kuralları", () => {
  it("sıfır değerler modeli değiştirmez", () => {
    const p = applyTools(rig, zeroValues());
    expect(p).toEqual(rig.base);
  });

  it("değişiklik burun bölgesinin dışına taşmaz (alın/çene/kulak sabit)", () => {
    const vals = zeroValues();
    for (const t of TOOLS) vals[t.id] = t.kind === "symmetry" ? 100 : t.max;
    const p = applyTools(rig, vals);
    const tip = [x(A.tip), y(A.tip), z(A.tip)];
    const nas = [x(A.nasion), y(A.nasion), z(A.nasion)];
    let maxFar = 0;
    for (let i = 0; i < rig.n; i++) {
      const d = Math.hypot(x(i) - tip[0], y(i) - tip[1], z(i) - tip[2]);
      const dn = Math.hypot(x(i) - nas[0], y(i) - nas[1], z(i) - nas[2]);
      if (d < 0.075 || dn < 0.02) continue; // burun + kök çevresi
      maxFar = Math.max(maxFar, Math.hypot(p[3 * i] - x(i), p[3 * i + 1] - y(i), p[3 * i + 2] - z(i)));
    }
    expect(maxFar).toBeLessThan(1e-6);
  });

  it("genişlik araçları simetrik (iki yan eşit kayar)", () => {
    for (const id of ["tipWidth", "alarBase", "dorsumWidth", "alarFlare"]) {
      const vals = zeroValues();
      vals[id] = -2;
      const p = applyTools(rig, vals);
      const [l, r] = rig.fields[id].core!;
      const dl = p[3 * l] - x(l), dr = p[3 * r] - x(r);
      expect(Math.abs(dl + dr)).toBeLessThan(2e-4);
    }
  });

  for (const t of TOOLS) {
    it(`geçiş yumuşak: ${t.label} (komşu vertex'ler arasında basamak yok)`, () => {
      const vals = zeroValues();
      const v = t.kind === "symmetry" ? 100 : Math.abs(t.min) > Math.abs(t.max) ? t.min : t.max;
      vals[t.id] = v;
      const p = applyTools(rig, vals);
      // Gerinim: komşu iki vertex'in yer değiştirme farkı / aralarındaki mesafe. < 0.9 → yüzey katlanmaz, basamak yok.
      let maxStrain = 0;
      const idx = demo.index;
      for (let f = 0; f < idx.length; f += 3) {
        for (const [a, b] of [[idx[f], idx[f + 1]], [idx[f + 1], idx[f + 2]], [idx[f], idx[f + 2]]]) {
          const dx = (p[3 * a] - x(a)) - (p[3 * b] - x(b));
          const dy = (p[3 * a + 1] - y(a)) - (p[3 * b + 1] - y(b));
          const dz = (p[3 * a + 2] - z(a)) - (p[3 * b + 2] - z(b));
          const len = Math.hypot(x(a) - x(b), y(a) - y(b), z(a) - z(b));
          maxStrain = Math.max(maxStrain, Math.hypot(dx, dy, dz) / Math.max(len, 1e-4));
        }
      }
      expect(maxStrain).toBeLessThan(0.9);
    });
  }

  it("eğrilik düzeltme: yana kaymış burun ucu yüz orta düzlemine yaklaşır", () => {
    const shifted = demo.positions.slice();
    const tipIdx = rig.anchors.tip;
    const tx = shifted[3 * tipIdx], ty = shifted[3 * tipIdx + 1], tz = shifted[3 * tipIdx + 2];
    const shiftMm = 0.005; // +5 mm yanal eğrilik
    for (let i = 0; i < shifted.length / 3; i++) {
      const dx = shifted[3 * i] - tx;
      const dy = shifted[3 * i + 1] - ty;
      const dz = shifted[3 * i + 2] - tz;
      const d2 = dx * dx + dy * dy + dz * dz;
      // Uç çevresini yumuşakça yana kaydır (yüz simetrisi bozulmaz)
      shifted[3 * i] += shiftMm * Math.exp(-d2 / (2 * 0.014 * 0.014));
    }
    const crookedRig = buildRig(shifted, demo.noseMask, demo.index);
    const crookedTip = crookedRig.anchors.tip;
    const faceMidX = crookedRig.anchors.midX;
    const beforeDist = Math.abs(shifted[3 * crookedTip] - faceMidX);

    // Simetri düzlemi eğri uca değil yüz orta hattına (≈ 0) oturmalı
    expect(Math.abs(faceMidX)).toBeLessThan(0.001);
    expect(beforeDist).toBeGreaterThan(0.003);

    const fixed = applyTools(crookedRig, { ...zeroValues(), deviation: 100 });
    const afterDist = Math.abs(fixed[3 * crookedTip] - faceMidX);
    expect(afterDist).toBeLessThan(beforeDist * 0.25);
    expect(afterDist).toBeLessThan(0.001);
  });

  it("Taubin yumuşatma FLAME boyutunda (< 2 ms) ve yalnızca maskSoft > 0 üzerinde çalışır", () => {
    // FLAME ≈ 5023 vertex boyutunda mesh
    const flameLike = makeDemoHead(60, 85);
    const flameRig = buildRig(flameLike.positions, flameLike.noseMask, flameLike.index);
    expect(flameRig.smoothGraph).not.toBeNull();
    const vals = { ...zeroValues(), hump: -2.5, tipProjection: 1.5, tipRotation: 6 };
    const out = new Float32Array(flameRig.base.length);
    // Isınma
    applyTools(flameRig, vals, out);
    const runs = 20;
    const t0 = performance.now();
    for (let k = 0; k < runs; k++) applyTools(flameRig, vals, out);
    const avgMs = (performance.now() - t0) / runs;
    expect(avgMs).toBeLessThan(2);

    // Alt bölümlenmiş mesh'te (parents) taban kenar topolojisinin de kurulduğunu doğrula
    const nBase = flameLike.positions.length / 3;
    const edgePairs: number[] = [];
    for (let f = 0; f < flameLike.index.length; f += 3) {
      edgePairs.push(flameLike.index[f], flameLike.index[f + 1]);
    }
    const parents = new Int32Array((nBase + edgePairs.length / 2) * 2);
    for (let k = 0; k < edgePairs.length; k++) parents[nBase * 2 + k] = edgePairs[k];
    const subRig = buildRig(flameLike.positions, flameLike.noseMask, { parents });
    expect(subRig.smoothGraph).not.toBeNull();
    expect(subRig.smoothGraph!.activeCount).toBe(flameRig.smoothGraph!.activeCount);
  });

  it("dayanıklı orta hat: bir kulak kümesi 15 mm yana kayınca midX < 0,3 mm oynar", () => {
    const shifted = demo.positions.slice();
    const earShift = 0.015; // +15 mm yanal kulak kayması
    let moved = 0;
    for (let i = 0; i < shifted.length / 3; i++) {
      const px = shifted[3 * i];
      const py = shifted[3 * i + 1];
      const pz = shifted[3 * i + 2];
      // Tek taraflı (+x) kulak bölgesi kümesi
      if (px > 0.06 && Math.abs(py) < 0.03 && pz > -0.03 && pz < 0.03) {
        shifted[3 * i] = px + earShift;
        moved++;
      }
    }
    expect(moved).toBeGreaterThan(20);

    // Maskeli ve maskesiz durumda yüz orta hattı < 0,3 mm sapmalı
    const withMask = computeAnchors(shifted, demo.noseMask).anchors;
    expect(Math.abs(withMask.midX - A.midX)).toBeLessThan(0.0003);
    expect(Math.abs(shifted[3 * withMask.nasion] - A.midX)).toBeLessThan(0.0015);
    expect(Math.abs(shifted[3 * withMask.subnasale] - A.midX)).toBeLessThan(0.0015);

    const noMaskRef = computeAnchors(demo.positions, null).anchors;
    const noMaskShifted = computeAnchors(shifted, null).anchors;
    expect(Math.abs(noMaskShifted.midX - noMaskRef.midX)).toBeLessThan(0.0003);
  });

  it("burun kökü (radix): eğimli alın nasion'u kandırmaz ve glabella/alın sabit kalır", () => {
    // Alnı (kaş üstü) nasion'dan daha geriye iterek eğimli alın senaryosu oluştur (Kişi 3 / Kişi 8 durumu)
    const sloped = demo.positions.slice();
    const nasY = y(A.nasion);
    for (let i = 0; i < sloped.length / 3; i++) {
      const py = sloped[3 * i + 1];
      if (py > nasY + 0.015) {
        sloped[3 * i + 2] -= (py - (nasY + 0.015)) * 0.45;
      }
    }
    const slopedRig = buildRig(sloped, demo.noseMask, demo.index);
    // Nasion alına atlamamalı; orijinal nasion yüksekliğinin ±3 mm içinde kalmalı
    expect(Math.abs(sloped[3 * slopedRig.anchors.nasion + 1] - nasY)).toBeLessThan(0.003);

    const moved = applyTools(slopedRig, { ...zeroValues(), radix: 3 });
    const nY = sloped[3 * slopedRig.anchors.nasion + 1];
    let maxGlabForehead = 0;
    for (let i = 0; i < slopedRig.n; i++) {
      if (sloped[3 * i + 1] >= nY + 0.0065) {
        const d = Math.hypot(
          moved[3 * i] - sloped[3 * i],
          moved[3 * i + 1] - sloped[3 * i + 1],
          moved[3 * i + 2] - sloped[3 * i + 2],
        );
        if (d > maxGlabForehead) maxGlabForehead = d;
      }
    }
    expect(maxGlabForehead).toBeLessThan(0.0003); // < 0,3 mm
  });

  it("burun uzunluğu (length ±5 mm): üst dudağa (subnasale altına) > 0,3 mm sızmaz", () => {
    const subY = y(A.subnasale);
    for (const v of [-5, 5]) {
      const moved = applyTools(rig, { ...zeroValues(), length: v });
      let maxLip = 0;
      for (let i = 0; i < rig.n; i++) {
        if (rig.mask[i] === 0 && y(i) < subY - 0.001) {
          const d = Math.hypot(
            moved[3 * i] - x(i),
            moved[3 * i + 1] - y(i),
            moved[3 * i + 2] - z(i),
          );
          if (d > maxLip) maxLip = d;
        }
      }
      expect(maxLip).toBeLessThan(0.0003); // < 0,3 mm
    }
  });

  it("biçimlendirme Türkçe ondalık virgül", () => {
    expect(formatValue(-2, "mm")).toBe("−2,0 mm");
    expect(formatValue(1.25, "mm")).toBe("+1,3 mm");
    expect(formatValue(0, "mm")).toBe("0,0 mm");
  });
});
