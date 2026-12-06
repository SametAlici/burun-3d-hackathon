import { describe, expect, it } from "vitest";
import { TOOLS } from "../lib/nose";
import { NOSE_TEMPLATES } from "./noseTemplates";

describe("burun şablonları", () => {
  it("6 şablon, her biri geçerli araç kimlikleri ve aralık içi değerler", () => {
    expect(NOSE_TEMPLATES).toHaveLength(6);
    for (const t of NOSE_TEMPLATES) {
      const keys = Object.keys(t.values);
      expect(keys.length).toBeGreaterThan(0);
      for (const k of keys) {
        const tool = TOOLS.find((x) => x.id === k);
        expect(tool, `${t.id}: bilinmeyen araç ${k}`).toBeDefined();
        expect(t.values[k]).toBeGreaterThanOrEqual(tool!.min);
        expect(t.values[k]).toBeLessThanOrEqual(tool!.max);
      }
    }
  });
});
