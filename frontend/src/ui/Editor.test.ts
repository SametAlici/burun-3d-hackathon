import { describe, expect, it } from "vitest";
import { zeroValues } from "../lib/nose";
import {
  buildTimingBreakdown,
  commitHistory,
  formatModeUsed,
  HISTORY_LIMIT,
  redoHistory,
  resetSingleTool,
  undoHistory,
  type HistorySnapshot,
} from "./Editor";

function initialHistory(): HistorySnapshot {
  return { past: [], present: zeroValues(), future: [] };
}

describe("Editor geçmişi ve çift tıklama sıfırlaması", () => {
  it("çift tıklama sıfırlaması yeni değeri geçmişe kaydeder ve geri alma önceki değeri getirir", () => {
    let state = initialHistory();
    // 1. Kullanıcı kaydırıcıyı oynatıp bırakır
    const dragged = { ...state.present, hump: -2.5 };
    state = commitHistory(state, dragged);
    expect(state.past).toHaveLength(1);
    expect(state.present.hump).toBe(-2.5);

    // 2. Çift tıklama ile tek kaydırıcıyı 0'a sıfırlar
    const afterReset = resetSingleTool(state.present, "hump");
    expect(afterReset.hump).toBe(0);
    state = commitHistory(state, afterReset);
    expect(state.past).toHaveLength(2);
    expect(state.present.hump).toBe(0);
    expect(state.future).toHaveLength(0);

    // 3. Geri al → sıfırlama öncesi değer (-2.5) geri gelir
    state = undoHistory(state);
    expect(state.present.hump).toBe(-2.5);
    expect(state.future).toHaveLength(1);
    expect(state.future[0].hump).toBe(0);

    // 4. İleri al → tekrar 0 olur
    state = redoHistory(state);
    expect(state.present.hump).toBe(0);
    expect(state.future).toHaveLength(0);
  });

  it("zaten 0 olan kaydırıcıya çift tıklama veya tümünü sıfırlama boş geçmiş girdisi eklemez", () => {
    const start = initialHistory();
    const afterDoubleClick = commitHistory(start, resetSingleTool(start.present, "tipUp"));
    expect(afterDoubleClick).toBe(start);
    expect(afterDoubleClick.past).toHaveLength(0);

    const afterResetAll = commitHistory(start, zeroValues());
    expect(afterResetAll).toBe(start);
    expect(afterResetAll.past).toHaveLength(0);
  });

  it("tümünü sıfırla mevcut durumu geçmişe ekler ve ileri alma yığınını temizler", () => {
    let state = initialHistory();
    state = commitHistory(state, { ...state.present, hump: -2, length: 3 });
    state = commitHistory(state, { ...state.present, hump: -2, length: 3, tipRotation: 5 });
    state = undoHistory(state);
    expect(state.future).toHaveLength(1);

    state = commitHistory(state, zeroValues());
    expect(state.present.hump).toBe(0);
    expect(state.present.length).toBe(0);
    expect(state.future).toHaveLength(0);

    state = undoHistory(state);
    expect(state.present.hump).toBe(-2);
    expect(state.present.length).toBe(3);
  });

  it("geçmiş yığını üst sınırda (HISTORY_LIMIT) tutulur", () => {
    let state = initialHistory();
    for (let i = 1; i <= HISTORY_LIMIT + 10; i++) {
      state = commitHistory(state, { ...state.present, hump: i });
    }
    expect(state.past).toHaveLength(HISTORY_LIMIT);
    expect(state.present.hump).toBe(HISTORY_LIMIT + 10);
  });
});

describe("Editor süre dökümü ve mod etiketi", () => {
  it("boru hattı sırasına göre sıralar, Türkçe etiketler ve 1 ondalık saniye biçimler", () => {
    const rows = buildTimingBreakdown({
      export: 0.94,
      total: 18.76,
      hair: 2.34,
      custom_step: 0.45,
      texture: 4.12,
      fit: 3.0,
      ears: 1.25,
      refine: 5.51,
      landmarks: 0.82,
    });

    expect(rows.map((r) => r.key)).toEqual([
      "landmarks",
      "fit",
      "refine",
      "ears",
      "hair",
      "texture",
      "export",
      "custom_step",
      "total",
    ]);

    expect(rows.map((r) => [r.label, r.formatted])).toEqual([
      ["Yüz noktaları", "0,8 sn"],
      ["Model uydurma", "3,0 sn"],
      ["Profil ince ayar", "5,5 sn"],
      ["Kulak", "1,3 sn"],
      ["Saç", "2,3 sn"],
      ["Doku", "4,1 sn"],
      ["Dışa aktarma", "0,9 sn"],
      ["custom_step", "0,5 sn"],
      ["Toplam", "18,8 sn"],
    ]);
  });

  it("geçersiz veya boş süre verilerini güvenle ayıklar", () => {
    expect(buildTimingBreakdown(null)).toEqual([]);
    expect(buildTimingBreakdown(undefined)).toEqual([]);
    expect(buildTimingBreakdown({})).toEqual([]);
    expect(
      buildTimingBreakdown({
        fit: 1.2,
        bad_nan: Number.NaN,
        bad_inf: Number.POSITIVE_INFINITY,
        bad_neg: -1,
      }),
    ).toEqual([{ key: "fit", label: "Model uydurma", seconds: 1.2, formatted: "1,2 sn" }]);
  });

  it("mode_used değerini Türkçe kısa etikete dönüştürür", () => {
    expect(formatModeUsed("full")).toBe("tam");
    expect(formatModeUsed("fast")).toBe("hızlı");
    expect(formatModeUsed(undefined)).toBeNull();
  });
});
