import { afterEach, describe, expect, it, vi } from "vitest";
import {
  ApiError,
  buildReconstructFormData,
  health,
  isServerError,
  reconstruct,
  type ReconResponse,
} from "./api";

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

  it("reconstruct birden çok ek fotoğrafı tekrarlı 'extra' alanı olarak FormData'ya ekler", async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify(SAMPLE_RESP), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );
    vi.stubGlobal("fetch", fetchMock);

    const front = new File(["f"], "front.jpg", { type: "image/jpeg" });
    const right45 = new File(["r"], "right45.jpg", { type: "image/jpeg" });
    const left45 = new File(["l"], "left45.jpg", { type: "image/jpeg" });
    const extra1 = new File(["e1"], "ek1.jpg", { type: "image/jpeg" });
    const extra2 = new File(["e2"], "ek2.heic", { type: "image/heic" });
    const extra3 = new File(["e3"], "ek3.webp", { type: "image/webp" });

    await reconstruct(
      "http://localhost:8000",
      { front, right45, left45 },
      "full",
      undefined,
      [extra1, extra2, extra3],
    );

    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [, init] = fetchMock.mock.calls[0];
    const body = init.body as FormData;
    expect(body).toBeInstanceOf(FormData);
    expect((body.get("front") as File).name).toBe("front.jpg");
    expect((body.get("right45") as File).name).toBe("right45.jpg");
    expect((body.get("left45") as File).name).toBe("left45.jpg");

    const extras = body.getAll("extra") as File[];
    expect(extras).toHaveLength(3);
    expect(extras.map((f) => f.name)).toEqual(["ek1.jpg", "ek2.heic", "ek3.webp"]);
  });

  it("buildReconstructFormData ek fotoğraf verilmediğinde 'extra' alanı eklemez", () => {
    const front = new File(["f"], "front.jpg", { type: "image/jpeg" });
    const form = buildReconstructFormData({ front });
    expect(form.getAll("extra")).toEqual([]);
    expect((form.get("front") as File).name).toBe("front.jpg");
  });
});
