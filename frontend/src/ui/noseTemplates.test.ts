import { describe, expect, it } from "vitest";
import { makeDemoHead } from "../lib/demoHead";
import { findExtraAnchors } from "../lib/measure";
import { applyTools, buildRig, TOOLS } from "../lib/nose";
import { dorsalConvexityMm, fitTemplate } from "../lib/templateFit";
import { NOSE_TEMPLATES } from "./noseTemplates";

const demo = makeDemoHead();
const rig = buildRig(demo.positions, demo.noseMask, demo.index);
const extra = findExtraAnchors(demo.positions, rig.anchors);
const dist = (v: number, r?: [number, number]) => (!r ? 0 : v < r[0] ? r[0] - v : v > r[1] ? v - r[1] : 0);

describe("burun şablonları (kişiye göre hedef aralık)", () => {
  it("6 şablon; hesaplanan değerler geçerli araçlar ve aralık içi", () => {
    expect(NOSE_TEMPLATES).toHaveLength(6);
    for (const t of NOSE_TEMPLATES) {
      const v = fitTemplate(rig, demo.positions, extra, t.target);
      for (const tool of TOOLS) {
        expect(v[tool.id]).toBeGreaterThanOrEqual(tool.min);
        expect(v[tool.id]).toBeLessThanOrEqual(tool.max);
      }
    }
  });

  it("sırt kemeri hedef aralığa yaklaşır (uzaklaşmaz)", () => {
    const c0 = dorsalConvexityMm(demo.positions, rig.anchors);
    for (const t of NOSE_TEMPLATES) {
      const v = fitTemplate(rig, demo.positions, extra, t.target);
      const c1 = dorsalConvexityMm(applyTools(rig, v), rig.anchors);
      expect(dist(c1, t.target.convexityMm), `${t.id} kemer`).toBeLessThanOrEqual(dist(c0, t.target.convexityMm) + 0.15);
    }
  });

  it("kemerli ve çukur şablonlar sırtı zıt yönde değiştirir", () => {
    const get = (id: string) => {
      const t = NOSE_TEMPLATES.find((x) => x.id === id)!;
      return dorsalConvexityMm(applyTools(rig, fitTemplate(rig, demo.positions, extra, t.target)), rig.anchors);
    };
    expect(get("defined")).toBeGreaterThan(get("soft-curve") + 0.5);
  });
});
