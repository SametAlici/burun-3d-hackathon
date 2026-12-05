import { describe, expect, it } from "vitest";
import { makeDemoHead } from "./demoHead";
import {
  computeMeasurements,
  evaluateMeasure,
  findExtraAnchors,
  hasSurgicalLimitWarning,
  SURGICAL_LIMIT_WARNING,
} from "./measure";
import { applyTools, buildRig, zeroValues } from "./nose";

const demo = makeDemoHead();
const rig = buildRig(demo.positions, demo.noseMask, demo.index);
const extra = findExtraAnchors(rig.base, rig.anchors);
const base = computeMeasurements(rig.base, rig.anchors, extra);

describe("burun ölçümleri", () => {
  it("açılar sonlu ve (60°, 179°) aralığında", () => {
    expect(Number.isFinite(base.nasofrontal)).toBe(true);
    expect(base.nasofrontal).toBeGreaterThan(60);
    expect(base.nasofrontal).toBeLessThan(179);

    expect(Number.isFinite(base.nasolabial)).toBe(true);
    expect(base.nasolabial).toBeGreaterThan(60);
    expect(base.nasolabial).toBeLessThan(179);
  });

  it("uzunluk, uç projeksiyonu, Goode oranı ve anatomik konumlar tutarlı", () => {
    expect(base.length).toBeGreaterThanOrEqual(30);
    expect(base.length).toBeLessThanOrEqual(80);
    expect(base.tipProjection).toBeGreaterThan(0);
    expect(base.alarWidth).toBeGreaterThan(0);
    expect(base.goodeRatio).toBeCloseTo(base.tipProjection / base.length, 6);
    expect(base.goodeRatio).toBeGreaterThan(0.2);
    expect(base.goodeRatio).toBeLessThan(1.0);
    expect(base.points.nasion[1]).toBeGreaterThan(base.points.tip[1]);
    expect(base.points.glabella[1]).toBeGreaterThan(base.points.nasion[1]);
    expect(base.points.lip[1]).toBeLessThan(base.points.subnasale[1]);
  });

  it("length: 3 uygulaması burun uzunluğunu yaklaşık 3 mm (±0,4 mm) artırır", () => {
    const deformed = applyTools(rig, { ...zeroValues(), length: 3 });
    const next = computeMeasurements(deformed, rig.anchors, extra);
    expect(Math.abs((next.length - base.length) - 3)).toBeLessThanOrEqual(0.4);
  });

  it("tipRotation: 10 uygulaması nazolabial açıyı artırır", () => {
    const deformed = applyTools(rig, { ...zeroValues(), tipRotation: 10 });
    const next = computeMeasurements(deformed, rig.anchors, extra);
    expect(next.nasolabial).toBeGreaterThan(base.nasolabial);
    expect(next.points.tip[1]).toBeGreaterThan(base.points.tip[1]);
  });

  it("klinik ideal aralıklar ve cerrahi sınır uyarısı doğru değerlendirilir", () => {
    expect(evaluateMeasure("goodeRatio", 0.57)).toBe("ideal");
    expect(evaluateMeasure("goodeRatio", 0.50)).toBe("warn");
    expect(evaluateMeasure("goodeRatio", 0.35)).toBe("extreme");
    expect(evaluateMeasure("nasofrontal", 122)).toBe("ideal");
    expect(evaluateMeasure("nasofrontal", 136)).toBe("warn");
    expect(evaluateMeasure("nasofrontal", 150)).toBe("extreme");
    expect(evaluateMeasure("nasolabial", 98)).toBe("ideal");
    expect(evaluateMeasure("nasolabial", 112)).toBe("warn");
    expect(evaluateMeasure("nasolabial", 119)).toBe("extreme");

    const idealM = { ...base, nasofrontal: 122, nasolabial: 98, goodeRatio: 0.57, tipProjection: 26, length: 46, alarWidth: 32 };
    expect(hasSurgicalLimitWarning(idealM)).toBe(false);
    expect(hasSurgicalLimitWarning({ ...idealM, nasolabial: 119 })).toBe(true);
    expect(hasSurgicalLimitWarning({ ...idealM, nasofrontal: 148 })).toBe(true);
    expect(hasSurgicalLimitWarning({ ...idealM, goodeRatio: 0.76 })).toBe(true);
    expect(SURGICAL_LIMIT_WARNING).toBe("Cerrahi sınırları zorluyor — hekim değerlendirmesi gerekir");
  });
});

describe("uç kalkıklığı = nazolabial açı değişimi (şartname 6)", () => {
  it("kaydırıcıdaki derece kadar nazolabial açı değişir (±3°)", async () => {
    const { makeDemoHead } = await import("./demoHead");
    const { buildRig, applyTools, zeroValues } = await import("./nose");
    const { findExtraAnchors, computeMeasurements } = await import("./measure");
    const d = makeDemoHead();
    const rig2 = buildRig(d.positions, d.noseMask, d.index);
    const extra2 = findExtraAnchors(d.positions, rig2.anchors);
    const m0 = computeMeasurements(d.positions, rig2.anchors, extra2);
    for (const deg of [-10, 10, 15]) {
      const m1 = computeMeasurements(applyTools(rig2, { ...zeroValues(), tipRotation: deg }), rig2.anchors, extra2);
      expect(Math.abs(m1.nasolabial - m0.nasolabial - deg)).toBeLessThan(3);
    }
  });
});
