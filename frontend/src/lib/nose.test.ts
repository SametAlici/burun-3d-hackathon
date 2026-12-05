import { describe, expect, it } from "vitest";
import { makeDemoHead } from "./demoHead";
import { applyTools, buildRig, measuredEffect, TOOLS, zeroValues, formatValue } from "./nose";

const demo = makeDemoHead();
const rig = buildRig(demo.positions, demo.noseMask);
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

  it("biçimlendirme Türkçe ondalık virgül", () => {
    expect(formatValue(-2, "mm")).toBe("−2,0 mm");
    expect(formatValue(1.25, "mm")).toBe("+1,3 mm");
    expect(formatValue(0, "mm")).toBe("0,0 mm");
  });
});
