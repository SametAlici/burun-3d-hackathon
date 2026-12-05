import { describe, expect, it } from "vitest";
import { makeDemoHead } from "./demoHead";
import { computeMeasurements, findExtraAnchors } from "./measure";
import { applyTools, buildRig, zeroValues } from "./nose";
import { paftaMeasureRows } from "./pafta";

describe("pafta ölçüm şeridi", () => {
  it("6 ölçümü öncesi → sonrası biçiminde ve doğru değişim bayrağıyla üretir", () => {
    const demo = makeDemoHead();
    const rig = buildRig(demo.positions, demo.noseMask, demo.index);
    const extra = findExtraAnchors(rig.base, rig.anchors);
    const before = computeMeasurements(rig.base, rig.anchors, extra);
    const afterPos = applyTools(rig, { ...zeroValues(), tipProjection: 2.5, tipRotation: 8, alarBase: -2 });
    const after = computeMeasurements(afterPos, rig.anchors, extra);

    const rows = paftaMeasureRows(before, after);
    expect(rows).toHaveLength(6);
    expect(rows.map((r) => r.label)).toEqual([
      "Nazofrontal açı",
      "Nazolabial açı",
      "Burun uzunluğu",
      "Uç projeksiyonu",
      "Kanat tabanı",
      "Goode oranı",
    ]);

    const byLabel = Object.fromEntries(rows.map((r) => [r.label, r]));
    expect(byLabel["Nazolabial açı"].changed).toBe(true);
    expect(byLabel["Uç projeksiyonu"].changed).toBe(true);
    expect(byLabel["Kanat tabanı"].changed).toBe(true);
    expect(byLabel["Goode oranı"].changed).toBe(true);
    expect(byLabel["Uç projeksiyonu"].afterText).toMatch(/,\d mm$/);
    expect(byLabel["Goode oranı"].afterText).toMatch(/^\d,\d{2}$/);
    expect(byLabel["Nazofrontal açı"].beforeText).toMatch(/°$/);

    // Değişiklik yoksa tüm satırlar changed = false olmalı
    const unchanged = paftaMeasureRows(before, before);
    expect(unchanged.every((r) => !r.changed)).toBe(true);
  });
});
