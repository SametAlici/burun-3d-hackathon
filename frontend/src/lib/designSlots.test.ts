import { describe, expect, it } from "vitest";
import { zeroValues } from "./nose";
import { designReducer, designStorageKey, emptyDesigns, loadDesigns, saveDesigns } from "./designSlots";

function memoryStorage() {
  const records = new Map<string, string>();
  return { records, getItem: (key: string) => records.get(key) ?? null, setItem: (key: string, value: string) => { records.set(key, value); } };
}

describe("A/B/C tasarım seçenekleri", () => {
  it("A sıfırdan başlar; boş B mevcut görünümü bağımsız kopyalar, A ve B ayrı düzenlenir", () => {
    let state = emptyDesigns();
    state = designReducer(state, { type: "commit", values: { ...zeroValues(), hump: -1 } });
    state = designReducer(state, { type: "select", selection: "B" });
    expect(state.slots.B?.values.hump).toBe(-1);
    expect(state.slots.B?.values).not.toBe(state.slots.A?.values);
    state = designReducer(state, { type: "commit", values: { ...zeroValues(), hump: -3, tipRotation: 6 } });
    state = designReducer(state, { type: "select", selection: "A" });
    expect(state.slots.A?.values.hump).toBe(-1);
    expect(state.slots.B?.values.hump).toBe(-3);
    expect(state.slots.B?.values.tipRotation).toBe(6);
    expect(state.slots.C).toBeNull();
  });

  it("geri/ileri alma yalnız seçilen tasarımı değiştirir; slot geçişleri geri alınmaz", () => {
    let state = designReducer(emptyDesigns(), { type: "commit", values: { ...zeroValues(), hump: -1 } });
    state = designReducer(state, { type: "select", selection: "B" });
    state = designReducer(state, { type: "commit", values: { ...zeroValues(), hump: -2 } });
    state = designReducer(state, { type: "undo" });
    expect(state.selection).toBe("B");
    expect(state.slots.B?.values.hump).toBe(-1);
    state = designReducer(state, { type: "redo" });
    expect(state.slots.B?.values.hump).toBe(-2);
    state = designReducer(state, { type: "select", selection: "A" });
    state = designReducer(state, { type: "undo" });
    expect(state.slots.A?.values.hump).toBe(0);
    expect(state.slots.B?.values.hump).toBe(-2);
  });

  it("Öncesi araç, sıfırlama ve geçmiş eylemlerine kapalıdır, kayıtları değiştirmez", () => {
    let state = designReducer(emptyDesigns(), { type: "commit", values: { ...zeroValues(), hump: -2 } });
    state = designReducer(state, { type: "select", selection: "before" });
    const original = state;
    state = designReducer(state, { type: "preview", values: zeroValues() });
    state = designReducer(state, { type: "commit", values: zeroValues() });
    state = designReducer(state, { type: "undo" });
    state = designReducer(state, { type: "redo" });
    expect(state).toBe(original);
    state = designReducer(state, { type: "select", selection: "A" });
    expect(state.slots.A?.values.hump).toBe(-2);
  });

  it("kaydırıcı bırakılmadan geçiş yapılırsa son değer ve geri alma korunur", () => {
    let state = designReducer(emptyDesigns(), { type: "preview", values: { ...zeroValues(), hump: -1.3 } });
    state = designReducer(state, { type: "select", selection: "C" });
    expect(state.slots.C?.values.hump).toBe(-1.3);
    state = designReducer(state, { type: "select", selection: "A" });
    state = designReducer(state, { type: "undo" });
    expect(state.slots.A?.values.hump).toBe(0);
    expect(state.slots.C?.values.hump).toBe(-1.3);
  });

  it("sıfırlama sadece seçilen slotta yapılır ve geri alınabilir", () => {
    let state = designReducer(emptyDesigns(), { type: "commit", values: { ...zeroValues(), hump: -2 } });
    state = designReducer(state, { type: "select", selection: "B" });
    state = designReducer(state, { type: "commit", values: zeroValues() });
    expect(state.slots.A?.values.hump).toBe(-2);
    expect(state.slots.B?.values.hump).toBe(0);
    state = designReducer(state, { type: "undo" });
    expect(state.slots.B?.values.hump).toBe(-2);
  });
});

describe("işe özel otomatik kayıt", () => {
  it("özel isimleri slot ve iş bazında saklar, eski isimsiz kayıtları da açar", () => {
    const storage = memoryStorage();
    let state = designReducer(emptyDesigns(), { type: "rename", id: "A", name: "  Doğal   görünüm  " });
    state = designReducer(state, { type: "rename", id: "B", name: "İkinci tasarım" });
    saveDesigns("kişi-1", state, storage);
    saveDesigns("kişi-2", emptyDesigns(), storage);
    expect(loadDesigns("kişi-1", storage).names).toEqual({ A: "Doğal görünüm", B: "İkinci tasarım", C: "Belirgin" });
    expect(loadDesigns("kişi-2", storage).names.A).toBe("Minimal");
    storage.records.set(designStorageKey("legacy"), JSON.stringify({ version: 1, selection: "A", slots: { A: { hump: -2 } } }));
    expect(loadDesigns("legacy", storage).names.A).toBe("Minimal");
    expect(loadDesigns("legacy", storage).slots.A?.values.hump).toBe(-2);
  });

  it("boş ismi kabul etmez, uzun ismi sınırlar, isim değiştirmek ayarlara ve geçmişe dokunmaz", () => {
    const start = designReducer(emptyDesigns(), { type: "commit", values: { ...zeroValues(), hump: -2 } });
    expect(designReducer(start, { type: "rename", id: "A", name: "  " })).toBe(start);
    const renamed = designReducer(start, { type: "rename", id: "A", name: "uzun".repeat(20) });
    expect(renamed.names.A).toHaveLength(40);
    expect(renamed.slots).toBe(start.slots);
  });

  it("üç tasarımı, son seçimi ve bırakılmamış sürgü değerini yenilemede geri yükler", () => {
    const storage = memoryStorage();
    let state = designReducer(emptyDesigns(), { type: "commit", values: { ...zeroValues(), hump: -1 } });
    state = designReducer(state, { type: "select", selection: "B" });
    state = designReducer(state, { type: "commit", values: { ...zeroValues(), hump: -2 } });
    state = designReducer(state, { type: "select", selection: "C" });
    state = designReducer(state, { type: "preview", values: { ...zeroValues(), hump: -3 } });
    expect(saveDesigns("job-1", state, storage)).toBe(true);
    const restored = loadDesigns("job-1", storage);
    expect(restored.selection).toBe("C");
    expect([restored.slots.A?.values.hump, restored.slots.B?.values.hump, restored.slots.C?.values.hump]).toEqual([-1, -2, -3]);
    expect(restored.slots.C?.history.past).toEqual([]);
    expect(JSON.parse(storage.records.get(designStorageKey("job-1"))!).slots.C.history).toBeUndefined();
    state = designReducer(state, { type: "select", selection: "before" });
    saveDesigns("job-1", state, storage);
    expect(loadDesigns("job-1", storage).selection).toBe("before");
  });

  it("farklı işler ve heykel demosu birbirinin kayıtlarını değiştirmez", () => {
    const storage = memoryStorage();
    saveDesigns("job-1", designReducer(emptyDesigns(), { type: "commit", values: { ...zeroValues(), hump: -2 } }), storage);
    saveDesigns("job-2", emptyDesigns(), storage);
    saveDesigns("demo:david-v1", emptyDesigns(), storage);
    expect(loadDesigns("job-1", storage).slots.A?.values.hump).toBe(-2);
    expect(loadDesigns("job-2", storage).slots.A?.values.hump).toBe(0);
    expect(loadDesigns("unknown", storage)).toEqual(emptyDesigns());
    expect(storage.records.size).toBe(3);
  });

  it("bozuk JSON veya farklı sürüm güvenli başlangıca döner", () => {
    const storage = memoryStorage();
    for (const raw of ["{bad", "null", '{"version":2,"slots":{}}', '[]']) {
      storage.records.set(designStorageKey("job"), raw);
      expect(loadDesigns("job", storage)).toEqual(emptyDesigns());
    }
  });

  it("geçersiz slotu ayırır; sayıları sınırlar, eksik araçları tamamlar, bilinmeyen alanları eler", () => {
    const storage = memoryStorage();
    storage.records.set(designStorageKey("job"), JSON.stringify({ version: 1, selection: "B", slots: { A: { hump: -99, injected: 99 }, B: { hump: "wrong" }, C: { tipRotation: 999 } } }));
    const result = loadDesigns("job", storage);
    expect(result.selection).toBe("A");
    expect(result.slots.A?.values.hump).toBe(-4);
    expect(result.slots.A?.values.tipWidth).toBe(0);
    expect(result.slots.A?.values.injected).toBeUndefined();
    expect(result.slots.B).toBeNull();
    expect(result.slots.C?.values.tipRotation).toBe(15);
  });

  it("erişim veya kota hatasında düzenleyiciyi çökertmez ve kaydı başarılı göstermez", () => {
    const denied = { getItem: () => { throw new Error("denied"); }, setItem: () => { throw new Error("quota"); } };
    expect(loadDesigns("job", denied)).toEqual(emptyDesigns());
    expect(saveDesigns("job", emptyDesigns(), denied)).toBe(false);
    expect(saveDesigns(null, emptyDesigns(), memoryStorage())).toBe(false);
  });
});
