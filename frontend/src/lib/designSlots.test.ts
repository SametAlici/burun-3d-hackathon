import { describe, expect, it, vi } from "vitest";
import { zeroValues } from "./nose";
import { currentDesignValues, designReducer, designStorageKey, emptyDesigns, loadDesigns, newDesignId, saveDesigns } from "./designSlots";

function memoryStorage() {
  const records = new Map<string, string>();
  return { records, getItem: (key: string) => records.get(key) ?? null, setItem: (key: string, value: string) => { records.set(key, value); } };
}
const values = (hump: number) => ({ ...zeroValues(), hump });

describe("isim verilen sabit tasarım kayıtları", () => {
  it("HTTP LAN ortamında randomUUID olmadan benzersiz kimlik üretir", () => {
    let counter = 0;
    vi.stubGlobal("crypto", { getRandomValues: (buffer: Uint32Array) => { buffer.fill(++counter); return buffer; } });
    try {
      const first = newDesignId();
      expect(first).toMatch(/^design-[0-9a-f]{32}$/);
      expect(newDesignId()).not.toBe(first);
    } finally { vi.unstubAllGlobals(); }
  });
  it("düzenleme listeye eklenmez; Kaydet anındaki görünüm ismiyle kopyalanır", () => {
    let state = designReducer(emptyDesigns(), { type: "preview", values: values(-1) });
    expect(state.saved).toHaveLength(0);
    const snapshot = values(-1);
    state = designReducer(state, { type: "save", id: "one", name: "  Doğal   görünüm  ", values: snapshot });
    snapshot.hump = -3;
    expect(state.saved[0]).toEqual({ id: "one", name: "Doğal görünüm", values: values(-1) });
  });
  it("sonraki düzenleme kaydı değiştirmez; yeni isimli kayıt ayrı eklenir", () => {
    let state = designReducer(emptyDesigns(), { type: "save", id: "one", name: "Hafif", values: values(-1) });
    state = designReducer(state, { type: "commit", values: values(-2) });
    expect(state.selection).toBe("draft");
    expect(state.saved[0].values.hump).toBe(-1);
    state = designReducer(state, { type: "save", id: "two", name: "Belirgin", values: currentDesignValues(state) });
    expect(state.saved.map((item) => item.values.hump)).toEqual([-1, -2]);
    state = designReducer(state, { type: "select", selection: "one" });
    expect(currentDesignValues(state).hump).toBe(-1);
    state = designReducer(state, { type: "select", selection: "two" });
    expect(currentDesignValues(state).hump).toBe(-2);
  });
  it("üç slot sınırı yok; aynı isimli kayıtlar kimlikleriyle ayrıdır", () => {
    let state = emptyDesigns();
    for (let i = 0; i < 6; i++) state = designReducer(state, { type: "save", id: `id-${i}`, name: "Deneme", values: values(-i / 2) });
    expect(state.saved).toHaveLength(6);
    expect(designReducer(state, { type: "save", id: "id-1", name: "Başka", values: values(0) })).toBe(state);
  });
  it("Öncesi salt okunur; kayıtlara bakmak çalışma taslağını kaybettirmez", () => {
    let state = designReducer(emptyDesigns(), { type: "save", id: "one", name: "Kayıt", values: values(-1) });
    state = designReducer(state, { type: "preview", values: values(-2.2) });
    state = designReducer(state, { type: "select", selection: "one" });
    expect(currentDesignValues(state).hump).toBe(-1);
    state = designReducer(state, { type: "select", selection: "before" });
    expect(currentDesignValues(state)).toEqual(zeroValues());
    const before = state;
    for (const type of ["preview", "commit"] as const) state = designReducer(state, { type, values: values(-3) });
    state = designReducer(state, { type: "undo" });
    expect(state).toBe(before);
    state = designReducer(state, { type: "select", selection: "draft" });
    expect(currentDesignValues(state).hump).toBe(-2.2);
    expect(designReducer(state, { type: "select", selection: "missing" })).toBe(state);
  });
  it("kayıttan düzenleme, undo/redo ve sıfırlama anlık kaydı değiştirmez", () => {
    let state = designReducer(emptyDesigns(), { type: "save", id: "one", name: "Başlangıç", values: values(-1) });
    state = designReducer(state, { type: "preview", values: values(-2) });
    state = designReducer(state, { type: "undo" });
    expect(currentDesignValues(state).hump).toBe(-1);
    state = designReducer(state, { type: "redo" });
    expect(currentDesignValues(state).hump).toBe(-2);
    state = designReducer(state, { type: "commit", values: zeroValues() });
    state = designReducer(state, { type: "undo" });
    expect(currentDesignValues(state).hump).toBe(-2);
    expect(state.saved[0].values.hump).toBe(-1);
  });
  it("isim değişikliği yalnız adı etkiler; boş isim reddedilir, uzun isim sınırlanır", () => {
    let state = designReducer(emptyDesigns(), { type: "save", id: "one", name: "Kayıt", values: values(-1) });
    expect(designReducer(state, { type: "save", id: "empty", name: "  ", values: values(0) })).toBe(state);
    expect(designReducer(state, { type: "rename", id: "one", name: "  " })).toBe(state);
    const snapshot = state.saved[0].values;
    state = designReducer(state, { type: "rename", id: "one", name: "uzun".repeat(20) });
    expect(state.saved[0].name).toHaveLength(40); expect(state.saved[0].values).toBe(snapshot);
  });
});

describe("kişiye özel kalıcı tasarımlar", () => {
  it("kayıtlar, taslak ve son seçim geri gelir; undo yığını saklanmaz", () => {
    const storage = memoryStorage();
    let state = designReducer(emptyDesigns(), { type: "save", id: "one", name: "Doğal", values: values(-1) });
    state = designReducer(state, { type: "preview", values: values(-2.3) });
    state = designReducer(state, { type: "select", selection: "one" });
    expect(saveDesigns("job1", state, storage)).toBe(true);
    const restored = loadDesigns("job1", storage);
    expect(restored.selection).toBe("one"); expect(restored.saved[0].name).toBe("Doğal");
    expect(restored.saved[0].values.hump).toBe(-1); expect(restored.draft.values.hump).toBe(-2.3);
    expect(restored.draft.history.past).toEqual([]);
    expect(JSON.parse(storage.records.get(designStorageKey("job1"))!).draft.history).toBeUndefined();
  });
  it("işler ve demo birbirinin isimlerini ve değerlerini almaz", () => {
    const storage = memoryStorage();
    saveDesigns("job1", designReducer(emptyDesigns(), { type: "save", id: "one", name: "Kişi bir", values: values(-1) }), storage);
    saveDesigns("job2", designReducer(emptyDesigns(), { type: "save", id: "two", name: "Kişi iki", values: values(-2) }), storage);
    saveDesigns("demo:david-v1", emptyDesigns(), storage);
    expect(loadDesigns("job1", storage).saved[0].name).toBe("Kişi bir");
    expect(loadDesigns("job2", storage).saved[0].values.hump).toBe(-2);
    expect(loadDesigns("demo:david-v1", storage).saved).toEqual([]);
  });
  it("önceki A/B/C verileri özel adları ve değerleriyle korunur", () => {
    const storage = memoryStorage();
    storage.records.set(designStorageKey("job"), JSON.stringify({ version: 1, selection: "B", names: { A: "Özel ad" }, slots: { A: values(-1), B: values(-2), C: null } }));
    const state = loadDesigns("job", storage);
    expect(state.saved.map((item) => item.name)).toEqual(["Özel ad", "Dengeli"]);
    expect(currentDesignValues(state).hump).toBe(-2);
    saveDesigns("job", state, storage); expect(loadDesigns("job", storage).saved).toEqual(state.saved);
  });
  it("boş eski A/B/C profilleri isimleri değişmiş olsa da başlangıç listesine eklenmez", () => {
    const storage = memoryStorage();
    storage.records.set(designStorageKey("job"), JSON.stringify({ version: 1, selection: "A", names: { A: "dene" }, slots: { A: zeroValues(), B: zeroValues(), C: zeroValues() } }));
    const state = loadDesigns("job", storage);
    expect(state.saved).toEqual([]);
    expect(state.selection).toBe("draft");
    expect(loadDesigns("new-job", storage).saved).toEqual([]);
  });
  it("daha önce taşınmış boş profilleri temizler; yeni kullanıcı kaydı sıfır olsa bile korunur", () => {
    const storage = memoryStorage();
    storage.records.set(designStorageKey("job"), JSON.stringify({ version: 2, selection: "legacy-A", draft: values(-1.5), saved: [
      { id: "legacy-A", name: "dene", values: zeroValues() },
      { id: "legacy-B", name: "Dengeli", values: zeroValues() },
      { id: "legacy-C", name: "Belirgin", values: zeroValues() },
      { id: "design-user", name: "deneme", values: zeroValues() },
      { id: "legacy-ABC", name: "Benim kaydım", values: zeroValues() },
    ] }));
    const state = loadDesigns("job", storage);
    expect(state.saved.map((item) => item.name)).toEqual(["deneme", "Benim kaydım"]);
    expect(state.selection).toBe("draft");
    expect(state.draft.values.hump).toBe(-1.5);
    saveDesigns("job", state, storage);
    expect(loadDesigns("job", storage).saved).toEqual(state.saved);
  });
  it("bozuk JSON/sürüm güvenli başlangıca döner", () => {
    const storage = memoryStorage();
    for (const raw of ["{bad", "null", '{"version":99,"saved":[]}', '[]']) {
      storage.records.set(designStorageKey("job"), raw); expect(loadDesigns("job", storage)).toEqual(emptyDesigns());
    }
  });
  it("geçersiz/tekrarlı kayıtları eler ve sayıları aralığa sınırlar", () => {
    const storage = memoryStorage();
    storage.records.set(designStorageKey("job"), JSON.stringify({ version: 2, selection: "bad", draft: { hump: -99 }, saved: [
      { id: "one", name: "Sağlam", values: { tipRotation: 999 } }, { id: "one", name: "Tekrar", values: {} },
      { id: "bad", name: "Bozuk", values: { hump: "wrong" } }, { id: "draft", name: "Ayrılmış", values: {} }, { id: "empty", name: " ", values: {} },
    ] }));
    const state = loadDesigns("job", storage);
    expect(state.saved).toHaveLength(1); expect(state.saved[0].values.tipRotation).toBe(15);
    expect(state.selection).toBe("draft"); expect(state.draft.values.hump).toBe(-4);
  });
  it("depolama erişim/kota hatasını başarı gibi raporlamaz, çökmez", () => {
    const denied = { getItem: () => { throw new Error("denied"); }, setItem: () => { throw new Error("quota"); } };
    expect(loadDesigns("job", denied)).toEqual(emptyDesigns()); expect(saveDesigns("job", emptyDesigns(), denied)).toBe(false);
    expect(saveDesigns(null, emptyDesigns(), memoryStorage())).toBe(false);
  });
});
