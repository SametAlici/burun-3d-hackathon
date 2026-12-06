// Backend (GPU laptop) API istemcisi. Sözleşme: CLAUDE.md → "API sözleşmesi".

export interface ReconResponse {
  job_id: string;
  mode_used: "full" | "fast";
  glb_url: string;
  regions_url: string;
  vmap_url: string;
  subdiv_url?: string | null;
  hair_url?: string | null;
  region_mat_url?: string | null;
  timings: Record<string, number>;
  warnings: string[];
  errors_px: Record<string, number>;
  /** Tam kalite 5xx hatası sonrası hızlı moda düşüldüğünde istemci tarafında eklenir. */
  fallback_notice?: string;
}

/** Sunucunun meta.json dosyasında döndürdüğü tek bir kamera (X_cam = R·X + t, FLAME metre). */
export interface MetaCamera {
  R: number[][];
  t: number[];
  f?: number;
  cx?: number;
  cy?: number;
}

/** GET /files/{job_id}/meta.json içeriğinin istemci tarafından kullanılan alanları. */
export interface JobMeta {
  cameras?: Record<string, MetaCamera>;
  timings?: Record<string, number>;
  warnings?: string[];
  mode_used?: "full" | "fast";
  errors_px?: Record<string, number>;
  hair_file?: boolean;   // sunucu hair.json yazdıysa true (eski modellerde yok → istenmez, 404 olmaz)
  region_mat_file?: boolean;
}

export type Slot = "front" | "right45" | "left45" | "right90" | "left90" | "bottom" | "video";

export const SLOT_LABELS: Record<Slot, string> = {
  front: "Ön",
  right45: "Sağ çapraz (~45°)",
  left45: "Sol çapraz (~45°)",
  right90: "Sağ profil (90°)",
  left90: "Sol profil (90°)",
  bottom: "Alttan (çene altı)",
  video: "Kısa video (5–10 sn)",
};

export const REQUIRED_SLOTS: Slot[] = ["front", "right45", "left45"];
export const OPTIONAL_SLOTS: Slot[] = ["right90", "left90", "bottom", "video"];
export const MAX_EXTRA_FILES = 12;

export class ApiError extends Error {
  warnings: string[];
  status?: number;
  constructor(message: string, warnings: string[] = [], status?: number) {
    super(message);
    this.name = "ApiError";
    this.warnings = warnings;
    this.status = status;
  }
}

/** Hatanın 5xx sunucu hatası olup olmadığını döndürür (ağ ve 4xx hataları hariç). */
export function isServerError(err: unknown): boolean {
  if (!(err instanceof ApiError)) return false;
  if (typeof err.status === "number") return err.status >= 500 && err.status < 600;
  return /(?:sunucu hatası|HTTP|status)\s*[:(]?\s*5\d{2}\b/i.test(err.message);
}

const KEY = "burun3d.apiBase";

/** Boş string = arayüzü sunan aynı adres (laptopta FastAPI arayüzü de sunar). */
export function getApiBase(): string {
  try {
    const saved = localStorage.getItem(KEY);
    if (saved !== null) return saved;
  } catch {
    /* gizli sekme vb. */
  }
  return (import.meta.env.VITE_API_URL as string | undefined) ?? "";
}

export function setApiBase(url: string) {
  const clean = url.trim().replace(/\/+$/, "");
  try {
    localStorage.setItem(KEY, clean);
  } catch {
    /* yok say */
  }
}

export function absUrl(base: string, path: string): string {
  return path.startsWith("http") ? path : `${base}${path}`;
}

/** Verilen iş kimliği için meta.json adresini oluşturur. */
export function metaUrl(base: string, jobId: string): string {
  const clean = base.trim().replace(/\/+$/, "");
  return absUrl(clean, `/files/${jobId}/meta.json`);
}

export async function health(base: string): Promise<{ ok: boolean; gpu?: string; device?: string }> {
  const r = await fetch(`${base}/health`, { cache: "no-store" });
  if (!r.ok) throw new ApiError(`Sunucu yanıt vermedi (${r.status})`, [], r.status);
  return r.json();
}

/** Sabit slotlar ve tekrarlı ek fotoğraflardan POST /reconstruct için FormData oluşturur. */
export function buildReconstructFormData(
  files: Partial<Record<Slot, File>>,
  extra?: File[],
): FormData {
  const form = new FormData();
  for (const [slot, file] of Object.entries(files)) if (file) form.append(slot, file, file.name);
  if (extra) {
    for (const file of extra) {
      if (file) form.append("extra", file, file.name);
    }
  }
  return form;
}

export async function reconstruct(
  base: string,
  files: Partial<Record<Slot, File>>,
  mode: "full" | "fast" = "full",
  signal?: AbortSignal,
  extra?: File[],
): Promise<ReconResponse> {
  const form = buildReconstructFormData(files, extra);
  let r: Response;
  try {
    r = await fetch(`${base}/reconstruct?mode=${mode}`, { method: "POST", body: form, signal });
  } catch (e) {
    if ((e as Error).name === "AbortError") throw e;
    throw new ApiError("Sunucuya bağlanılamadı. Sunucu adresini ve laptopun açık olduğunu kontrol edin.");
  }
  if (r.status === 422) {
    const body = await r.json().catch(() => ({}));
    throw new ApiError(body.error ?? "Fotoğraflar işlenemedi.", body.warnings ?? [], r.status);
  }
  if (!r.ok) throw new ApiError(`Model oluşturulamadı (sunucu hatası ${r.status}).`, [], r.status);
  return r.json();
}
