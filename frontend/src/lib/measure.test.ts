import { describe, expect, it } from "vitest";
import { makeDemoHead } from "./demoHead";
import { computeMeasurements, findExtraAnchors } from "./measure";
import { applyTools, buildRig, zeroValues } from "./nose";

const demo = makeDemoHead();
const rig = buildRig(demo.positions, demo.noseMask);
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

  it("uzunluk, uç projeksiyonu ve anatomik konumlar tutarlı", () => {
    expect(base.length).toBeGreaterThanOrEqual(30);
    expect(base.length).toBeLessThanOrEqual(80);
    expect(base.tipProjection).toBeGreaterThan(0);
    expect(base.alarWidth).toBeGreaterThan(0);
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
});

describe("uç kalkıklığı = nazolabial açı değişimi (şartname 6)", () => {
  it("kaydırıcıdaki derece kadar nazolabial açı değişir (±3°)", async () => {
    const { makeDemoHead } = await import("./demoHead");
    const { buildRig, applyTools, zeroValues } = await import("./nose");
    const { findExtraAnchors, computeMeasurements } = await import("./measure");
    const d = makeDemoHead();
    const rig = buildRig(d.positions, d.noseMask);
    const extra = findExtraAnchors(d.positions, rig.anchors);
    const m0 = computeMeasurements(d.positions, rig.anchors, extra);
    for (const deg of [-10, 10, 15]) {
      const m1 = computeMeasurements(applyTools(rig, { ...zeroValues(), tipRotation: deg }), rig.anchors, extra);
      expect(Math.abs(m1.nasolabial - m0.nasolabial - deg)).toBeLessThan(3);
    }
  });
});
