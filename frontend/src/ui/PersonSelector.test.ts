import { describe, expect, it } from "vitest";
import { formatPersonDate, shortJobId } from "./PersonSelector";

describe("PersonSelector yardımcıları", () => {
  it("iş kimliğini en fazla 8 karaktere kısaltır", () => {
    expect(shortJobId("abcdef123456")).toBe("abcdef12");
    expect(shortJobId("  short  ")).toBe("short");
  });

  it("tarih değerini Türkçe biçimler, geçersiz değerde tire döner", () => {
    expect(formatPersonDate(0)).toBe("—");
    expect(formatPersonDate(-10)).toBe("—");
    expect(formatPersonDate(Number.NaN)).toBe("—");
    const formatted = formatPersonDate(Date.UTC(2026, 11, 6, 10, 30));
    expect(formatted).toMatch(/\d{2}\.\d{2}\.2026/);
  });
});
