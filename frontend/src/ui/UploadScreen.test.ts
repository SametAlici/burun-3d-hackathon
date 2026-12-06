import { describe, expect, it, vi } from "vitest";
import { ApiError, type ReconResponse } from "../lib/api";
import { FAST_FALLBACK_NOTICE, computeSubmitState, reconstructWithFallback } from "./UploadScreen";

function makeResp(mode_used: "full" | "fast"): ReconResponse {
  return {
    job_id: "123456abcdef",
    mode_used,
    glb_url: "/files/123456abcdef/head.glb",
    regions_url: "/files/123456abcdef/regions.json",
    vmap_url: "/files/123456abcdef/vmap.json",
    timings: { landmarks: 0.4, fit: 1.8, total: 2.2 },
    warnings: [],
    errors_px: { front: 1.0 },
  };
}

describe("UploadScreen 5xx hızlı mod yedekleme", () => {
  it("tam kalite 5xx hatası verirse hızlı modla bir kez yeniden dener ve fellBack=true döner", async () => {
    const fastResp = makeResp("fast");
    const runner = vi
      .fn()
      .mockRejectedValueOnce(new ApiError("Sunucu hatası", [], 500))
      .mockResolvedValueOnce(fastResp);
    const onFallbackStart = vi.fn();
    const controller = new AbortController();

    const result = await reconstructWithFallback(
      runner,
      "http://localhost:8000",
      {},
      "full",
      controller.signal,
      onFallbackStart,
    );

    expect(result).toEqual({ resp: fastResp, fellBack: true });
    expect(onFallbackStart).toHaveBeenCalledTimes(1);
    expect(runner).toHaveBeenCalledTimes(2);
    expect(runner).toHaveBeenNthCalledWith(1, "http://localhost:8000", {}, "full", controller.signal);
    expect(runner).toHaveBeenNthCalledWith(2, "http://localhost:8000", {}, "fast", controller.signal);
    expect(FAST_FALLBACK_NOTICE).toBe("Tam kalite başarısız oldu, hızlı modla üretildi");
  });

  it("hızlı mod denemesi de 5xx verirse ikinci kez denemez", async () => {
    const secondErr = new ApiError("Hızlı mod da başarısız", [], 503);
    const runner = vi
      .fn()
      .mockRejectedValueOnce(new ApiError("Tam mod hatası", [], 502))
      .mockRejectedValueOnce(secondErr);

    await expect(
      reconstructWithFallback(runner, "http://localhost:8000", {}, "full"),
    ).rejects.toBe(secondErr);
    expect(runner).toHaveBeenCalledTimes(2);
  });

  it("zaten hızlı moddayken 5xx hatasında yeniden denemez", async () => {
    const err = new ApiError("Sunucu hatası", [], 500);
    const runner = vi.fn().mockRejectedValue(err);
    const onFallbackStart = vi.fn();

    await expect(
      reconstructWithFallback(runner, "http://localhost:8000", {}, "fast", undefined, onFallbackStart),
    ).rejects.toBe(err);
    expect(runner).toHaveBeenCalledTimes(1);
    expect(onFallbackStart).not.toHaveBeenCalled();
  });

  it("4xx hatalarında yeniden denemez", async () => {
    const err422 = new ApiError("Yüz bulunamadı", ["Ön fotoğraf eksik"], 422);
    const runner = vi.fn().mockRejectedValue(err422);

    await expect(
      reconstructWithFallback(runner, "http://localhost:8000", {}, "full"),
    ).rejects.toBe(err422);
    expect(runner).toHaveBeenCalledTimes(1);
  });

  it("ağ hatalarında yeniden denemez", async () => {
    const netErr = new ApiError("Sunucuya bağlanılamadı.");
    const runner = vi.fn().mockRejectedValue(netErr);

    await expect(
      reconstructWithFallback(runner, "http://localhost:8000", {}, "full"),
    ).rejects.toBe(netErr);
    expect(runner).toHaveBeenCalledTimes(1);
  });

  it("ilk istek iptal edildiyse yeniden denemez", async () => {
    const controller = new AbortController();
    const abortErr = new DOMException("İptal", "AbortError");
    const runner = vi.fn().mockImplementation(async () => {
      controller.abort();
      throw abortErr;
    });

    await expect(
      reconstructWithFallback(runner, "http://localhost:8000", {}, "full", controller.signal),
    ).rejects.toBe(abortErr);
    expect(runner).toHaveBeenCalledTimes(1);
  });

  it("sinyal 5xx hatası gelmeden önce iptal edildiyse hızlı moda geçmez", async () => {
    const controller = new AbortController();
    const err500 = new ApiError("Sunucu hatası", [], 500);
    const runner = vi.fn().mockImplementation(async () => {
      controller.abort();
      throw err500;
    });

    await expect(
      reconstructWithFallback(runner, "http://localhost:8000", {}, "full", controller.signal),
    ).rejects.toBe(err500);
    expect(runner).toHaveBeenCalledTimes(1);
  });

  it("hızlı mod denemesi sırasında iptal edilirse AbortError fırlatır", async () => {
    const controller = new AbortController();
    const abortErr = new DOMException("İptal", "AbortError");
    const runner = vi
      .fn()
      .mockRejectedValueOnce(new ApiError("Sunucu hatası", [], 500))
      .mockImplementationOnce(async (_base, _files, _mode, signal?: AbortSignal) => {
        controller.abort();
        expect(signal?.aborted).toBe(true);
        throw abortErr;
      });

    await expect(
      reconstructWithFallback(runner, "http://localhost:8000", {}, "full", controller.signal),
    ).rejects.toBe(abortErr);
    expect(runner).toHaveBeenCalledTimes(2);
  });

  it("ek fotoğrafları ilk tam kalite isteğinde ve 5xx hızlı mod denemesinde iletir", async () => {
    const fastResp = makeResp("fast");
    const extras = [
      new File(["e1"], "ek1.jpg", { type: "image/jpeg" }),
      new File(["e2"], "ek2.png", { type: "image/png" }),
    ];
    const runner = vi
      .fn()
      .mockRejectedValueOnce(new ApiError("Sunucu hatası", [], 500))
      .mockResolvedValueOnce(fastResp);

    const result = await reconstructWithFallback(
      runner,
      "http://localhost:8000",
      {},
      "full",
      undefined,
      undefined,
      extras,
    );

    expect(result).toEqual({ resp: fastResp, fellBack: true });
    expect(runner).toHaveBeenNthCalledWith(1, "http://localhost:8000", {}, "full", undefined, extras);
    expect(runner).toHaveBeenNthCalledWith(2, "http://localhost:8000", {}, "fast", undefined, extras);
  });
});

describe("UploadScreen gönderme koşulu", () => {
  const f = (n: string) => new File(["x"], n);
  it("yalnız video ile gönderilebilir", () => {
    const s = computeSubmitState({ video: f("v.mp4") });
    expect(s.canSubmit).toBe(true);
    expect(s.videoOnly).toBe(true);
  });
  it("video yok ve fotoğraf eksikse gönderilemez", () => {
    expect(computeSubmitState({ front: f("a.jpg"), right45: f("b.jpg") }).canSubmit).toBe(false);
    expect(computeSubmitState({}).canSubmit).toBe(false);
  });
  it("3 fotoğraf ile gönderilebilir, üretim sürerken gönderilemez", () => {
    const p = { front: f("a"), right45: f("b"), left45: f("c") };
    expect(computeSubmitState(p).canSubmit).toBe(true);
    expect(computeSubmitState(p, true).canSubmit).toBe(false);
  });
});
