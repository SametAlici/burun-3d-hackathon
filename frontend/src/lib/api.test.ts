import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, health, isServerError, reconstruct, type ReconResponse } from "./api";

const SAMPLE_RESP: ReconResponse = {
  job_id: "abc123def456",
  mode_used: "full",
  glb_url: "/files/abc123def456/head.glb",
  regions_url: "/files/abc123def456/regions.json",
  vmap_url: "/files/abc123def456/vmap.json",
  timings: { landmarks: 0.5, fit: 2.1, total: 2.6 },
  warnings: [],
  errors_px: { front: 1.2 },
};

describe("ApiError ve isServerError", () => {
  it("durum kodu 5xx olan ApiError hatalarını sunucu hatası olarak tanır", () => {
    expect(isServerError(new ApiError("hata", [], 500))).toBe(true);
    expect(isServerError(new ApiError("hata", [], 502))).toBe(true);
    expect(isServerError(new ApiError("hata", [], 503))).toBe(true);
    expect(isServerError(new ApiError("hata", [], 599))).toBe(true);
  });

  it("4xx, ağ hataları ve diğer hata türlerini 5xx olarak işaretlemez", () => {
    expect(isServerError(new ApiError("doğrulama hatası", ["uyarı"], 422))).toBe(false);
    expect(isServerError(new ApiError("geçersiz istek", [], 400))).toBe(false);
    expect(isServerError(new ApiError("bulunamadı", [], 404))).toBe(false);
    expect(isServerError(new ApiError("Sunucuya bağlanılamadı."))).toBe(false);
    expect(isServerError(new ApiError("En az 500 piksel genişlik gerekir."))).toBe(false);
    expect(isServerError(new Error("sunucu hatası 500"))).toBe(false);
    expect(isServerError(null)).toBe(false);
  });

  it("status alanı eksik olsa bile 5xx sunucu hatası mesajını yakalar", () => {
    expect(isServerError(new ApiError("Model oluşturulamadı (sunucu hatası 503)."))).toBe(true);
    expect(isServerError(new ApiError("Model oluşturulamadı (sunucu hatası 400)."))).toBe(false);
  });
});

describe("reconstruct ve health durum kodları", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("5xx yanıtında status alanıyla ApiError fırlatır", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(new Response("sunucu hatası", { status: 503 })),
    );

    await expect(reconstruct("http://localhost:8000", {}, "full")).rejects.toMatchObject({
      name: "ApiError",
      status: 503,
    });
  });

  it("422 yanıtında status ve uyarılarla ApiError fırlatır", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify({ error: "Yüz bulunamadı", warnings: ["Ön fotoğraf bulanık"] }), {
          status: 422,
          headers: { "Content-Type": "application/json" },
        }),
      ),
    );

    try {
      await reconstruct("http://localhost:8000", {}, "full");
      expect.unreachable("422 hata fırlatmalı");
    } catch (err) {
      expect(err).toBeInstanceOf(ApiError);
      expect((err as ApiError).status).toBe(422);
      expect((err as ApiError).warnings).toEqual(["Ön fotoğraf bulanık"]);
      expect(isServerError(err)).toBe(false);
    }
  });

  it("ağ hatasında status olmadan ApiError fırlatır", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));

    try {
      await reconstruct("http://localhost:8000", {}, "full");
      expect.unreachable("ağ hatası fırlatmalı");
    } catch (err) {
      expect(err).toBeInstanceOf(ApiError);
      expect((err as ApiError).status).toBeUndefined();
      expect(isServerError(err)).toBe(false);
    }
  });

  it("AbortError hatasını sarmalamadan doğrudan fırlatır", async () => {
    const abortErr = new DOMException("İptal edildi", "AbortError");
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(abortErr));

    await expect(reconstruct("http://localhost:8000", {}, "full")).rejects.toBe(abortErr);
  });

  it("başarılı yanıtta ReconResponse döner", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify(SAMPLE_RESP), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      ),
    );

    const res = await reconstruct("http://localhost:8000", {}, "full");
    expect(res.job_id).toBe(SAMPLE_RESP.job_id);
  });

  it("health 5xx yanıtında status ile ApiError fırlatır", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response("", { status: 502 })));

    await expect(health("http://localhost:8000")).rejects.toMatchObject({
      name: "ApiError",
      status: 502,
    });
  });
});
