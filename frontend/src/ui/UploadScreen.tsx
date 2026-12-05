import {
  useEffect,
  useRef,
  useState,
  type ChangeEvent,
  type DragEvent,
  type KeyboardEvent,
} from "react";
import {
  ApiError,
  MAX_EXTRA_FILES,
  OPTIONAL_SLOTS,
  REQUIRED_SLOTS,
  SLOT_LABELS,
  getApiBase,
  health,
  isServerError,
  reconstruct,
  setApiBase,
  type ReconResponse,
  type Slot,
} from "../lib/api";
import type { RecentPerson } from "../lib/head";
import PoseIcon from "./PoseIcon";

export interface UploadScreenProps {
  onResult: (resp: ReconResponse, apiBase: string, elapsedMs: number) => void;
  onDemo: () => void;
  recentPersons?: RecentPerson[];
  onSelectPerson?: (person: RecentPerson) => void;
  onRenamePerson?: (jobId: string, label: string) => void;
  onRemovePerson?: (jobId: string) => void;
}

type ReconMode = "full" | "fast";

type HealthState =
  | { status: "idle" }
  | { status: "testing" }
  | { status: "ok"; label: string }
  | { status: "error"; message: string };

interface ErrorState {
  message: string;
  warnings: string[];
}

const PHOTO_SLOT_ORDER: Slot[] = ["front", "right45", "left45", "right90", "left90"];

export const FAST_FALLBACK_NOTICE = "Tam kalite başarısız oldu, hızlı modla üretildi";
export const FAST_FALLBACK_RETRYING_NOTICE = "Tam kalite başarısız oldu, hızlı modla yeniden deneniyor…";

/**
 * Tam kalite isteği 5xx sunucu hatası verirse hızlı modla bir kez yeniden dener.
 * Ağ hataları, 4xx hataları, iptal sinyali ve zaten hızlı moddaki istekler yeniden denenmez.
 */
export async function reconstructWithFallback(
  runner: typeof reconstruct,
  base: string,
  files: Partial<Record<Slot, File>>,
  mode: ReconMode,
  signal?: AbortSignal,
  onFallbackStart?: () => void,
  extra?: File[],
): Promise<{ resp: ReconResponse; fellBack: boolean }> {
  const hasExtra = Boolean(extra && extra.length > 0);
  try {
    const resp = hasExtra
      ? await runner(base, files, mode, signal, extra)
      : await runner(base, files, mode, signal);
    return { resp, fellBack: false };
  } catch (err) {
    if (signal?.aborted || mode !== "full" || !isServerError(err)) {
      throw err;
    }
    onFallbackStart?.();
    const resp = hasExtra
      ? await runner(base, files, "fast", signal, extra)
      : await runner(base, files, "fast", signal);
    return { resp, fellBack: true };
  }
}

function normalizeBase(url: string): string {
  return url.trim().replace(/\/+$/, "");
}

function isImageFile(file: File): boolean {
  if (file.type) return file.type.startsWith("image/");
  return /\.(jpe?g|png|webp|heic|heif|bmp|gif)$/i.test(file.name);
}

/** Ek fotoğraflar alanı yalnızca JPG, PNG, HEIC ve WEBP görsellerini kabul eder. */
function isExtraImageFile(file: File): boolean {
  if (/\.(jpe?g|png|webp|heic|heif)$/i.test(file.name)) return true;
  return /^image\/(jpeg|png|webp|heic|heif)$/i.test(file.type);
}

interface ExtraPhotoItem {
  id: string;
  file: File;
  previewUrl: string;
}

function isVideoFile(file: File): boolean {
  if (file.type) return file.type.startsWith("video/");
  return /\.(mp4|mov|webm|m4v|avi|mkv)$/i.test(file.name);
}

function formatFileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  const kb = bytes / 1024;
  if (kb < 1024) return `${kb.toFixed(0)} KB`;
  return `${(kb / 1024).toFixed(1).replace(".", ",")} MB`;
}

function formatElapsed(ms: number): string {
  const clamped = Math.max(0, ms);
  const totalTenths = Math.floor(clamped / 100);
  const tenths = totalTenths % 10;
  const totalSeconds = Math.floor(totalTenths / 10);
  const seconds = totalSeconds % 60;
  const minutes = Math.floor(totalSeconds / 60);
  return `${String(minutes).padStart(2, "0")}:${String(seconds).padStart(2, "0")},${tenths}`;
}

function getStageHint(elapsedMs: number): string {
  const seconds = elapsedMs / 1000;
  if (seconds < 3) return "Fotoğraflar kontrol ediliyor";
  if (seconds < 10) return "Yüz noktaları bulunuyor";
  if (seconds < 30) return "3D kafa oturtuluyor";
  return "Doku hazırlanıyor";
}

interface SlotTileProps {
  slot: Slot;
  required: boolean;
  file?: File;
  disabled: boolean;
  onSelect: (slot: Slot, file: File) => void;
  onRemove: (slot: Slot) => void;
  onInvalidFile: (message: string) => void;
}

function SlotTile({
  slot,
  required,
  file,
  disabled,
  onSelect,
  onRemove,
  onInvalidFile,
}: SlotTileProps): JSX.Element {
  const isVideo = slot === "video";
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);

  useEffect(() => {
    if (!file || isVideo) {
      setPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => {
      URL.revokeObjectURL(url);
    };
  }, [file, isVideo]);

  const handleFileCandidate = (candidate: File | undefined) => {
    if (!candidate || disabled) return;
    if (isVideo && !isVideoFile(candidate)) {
      onInvalidFile("Video alanı yalnızca video dosyalarını kabul eder.");
      return;
    }
    if (!isVideo && !isImageFile(candidate)) {
      onInvalidFile(`"${SLOT_LABELS[slot]}" alanı yalnızca görsel dosyalarını kabul eder.`);
      return;
    }
    onSelect(slot, candidate);
  };

  const handleInputChange = (e: ChangeEvent<HTMLInputElement>) => {
    const selected = e.target.files?.[0];
    handleFileCandidate(selected);
    e.target.value = "";
  };

  const handleDragOver = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    if (disabled) return;
    e.dataTransfer.dropEffect = "copy";
    if (!isDragging) setIsDragging(true);
  };

  const handleDragLeave = (e: DragEvent<HTMLDivElement>) => {
    if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
      setIsDragging(false);
    }
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    if (disabled) return;
    const dropped = e.dataTransfer.files?.[0];
    handleFileCandidate(dropped);
  };

  const openPicker = () => {
    if (!disabled) inputRef.current?.click();
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (disabled) return;
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      openPicker();
    }
  };

  return (
    <div
      role="button"
      tabIndex={disabled ? -1 : 0}
      aria-label={`${SLOT_LABELS[slot]} ${required ? "(Zorunlu)" : "(İsteğe bağlı)"} ${file ? "değiştir" : "yükle"}`}
      aria-disabled={disabled}
      onClick={openPicker}
      onKeyDown={handleKeyDown}
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
      className={[
        "card group relative flex flex-col p-3.5 transition-all select-none outline-none",
        disabled
          ? "opacity-60 cursor-not-allowed"
          : "cursor-pointer hover:border-teal/60 hover:shadow-sm focus-visible:ring-2 focus-visible:ring-teal",
        isDragging ? "border-teal bg-teal-light/40 ring-2 ring-teal/30" : "",
        file ? "border-teal/40" : "",
      ].join(" ")}
    >
      <input
        ref={inputRef}
        type="file"
        accept={isVideo ? "video/*" : "image/*"}
        disabled={disabled}
        onChange={handleInputChange}
        className="hidden"
        aria-label={`${SLOT_LABELS[slot]} dosya seçici`}
      />

      {/* Top row: label + badge */}
      <div className="flex items-start justify-between gap-2 mb-3">
        <span className="text-sm font-semibold text-ink leading-snug">
          {SLOT_LABELS[slot]}
        </span>
        <span
          className={[
            "shrink-0 font-mono text-[10px] uppercase tracking-[0.08em] px-2 py-0.5 rounded-full border",
            required
              ? "bg-teal-light text-teal-dark border-teal/20"
              : "bg-mist text-slate-500 border-line",
          ].join(" ")}
        >
          {required ? "Zorunlu" : "İsteğe bağlı"}
        </span>
      </div>

      {/* Preview area */}
      <div
        className={[
          "relative w-full aspect-[4/3] rounded-xl overflow-hidden flex flex-col items-center justify-center transition-colors",
          file
            ? "bg-slate-900/5 border border-line"
            : "bg-mist/70 border border-dashed border-line group-hover:border-teal/50 group-hover:bg-teal-light/20",
        ].join(" ")}
      >
        {file && !isVideo && previewUrl ? (
          <img
            src={previewUrl}
            alt={SLOT_LABELS[slot]}
            className="w-full h-full object-cover"
          />
        ) : file && isVideo ? (
          <div className="flex flex-col items-center justify-center text-center px-3 gap-2">
            <div className="w-12 h-12 rounded-full bg-teal-light text-teal flex items-center justify-center">
              <PoseIcon slot="video" className="w-8 h-8" />
            </div>
            <p className="text-xs font-medium text-ink break-all line-clamp-2">
              {file.name}
            </p>
            <span className="font-mono text-[11px] text-slate-500">
              {formatFileSize(file.size)}
            </span>
          </div>
        ) : (
          <div className="flex flex-col items-center justify-center gap-1.5 text-slate-400 group-hover:text-teal transition-colors px-3 text-center">
            <PoseIcon slot={slot} className="w-16 h-16" />
            <span className="text-xs text-slate-500">
              {isVideo ? "Video seç veya bırak" : "Fotoğraf seç veya bırak"}
            </span>
          </div>
        )}
      </div>

      {/* Bottom row: file name / status + remove button */}
      <div className="mt-2.5 flex items-center justify-between gap-2 min-h-[24px]">
        {file ? (
          <>
            <span
              className="text-xs text-slate-500 truncate"
              title={file.name}
            >
              {isVideo ? "Video seçildi" : file.name}
            </span>
            <button
              type="button"
              disabled={disabled}
              aria-label={`${SLOT_LABELS[slot]} dosyasını kaldır`}
              onClick={(e) => {
                e.stopPropagation();
                onRemove(slot);
              }}
              className="shrink-0 text-xs font-medium text-slate-500 hover:text-red-600 px-2 py-0.5 rounded-md hover:bg-red-50 transition-colors disabled:opacity-40 disabled:pointer-events-none"
            >
              Kaldır
            </button>
          </>
        ) : (
          <span className="text-[11px] text-slate-400">
            {isVideo ? "MP4, MOV · 5–10 sn" : "JPG, PNG, HEIC"}
          </span>
        )}
      </div>
    </div>
  );
}

export default function UploadScreen(props: UploadScreenProps): JSX.Element {
  const [files, setFiles] = useState<Partial<Record<Slot, File>>>({});
  const [extraPhotos, setExtraPhotos] = useState<ExtraPhotoItem[]>([]);
  const [mode, setMode] = useState<ReconMode>("full");
  const [apiBase, setApiBaseState] = useState<string>(() => getApiBase());
  const [healthState, setHealthState] = useState<HealthState>({ status: "idle" });

  const [isBulkDragging, setIsBulkDragging] = useState(false);
  const [isExtraDragging, setIsExtraDragging] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<ErrorState | null>(null);

  const [isGenerating, setIsGenerating] = useState(false);
  const [elapsedMs, setElapsedMs] = useState(0);

  const bulkInputRef = useRef<HTMLInputElement | null>(null);
  const extraInputRef = useRef<HTMLInputElement | null>(null);
  const extraPhotosRef = useRef<ExtraPhotoItem[]>([]);
  const extraIdSeqRef = useRef(0);
  const abortRef = useRef<AbortController | null>(null);
  const timerRef = useRef<number | null>(null);
  const personClickTimerRef = useRef<number | null>(null);

  extraPhotosRef.current = extraPhotos;

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
      if (timerRef.current !== null) {
        window.clearInterval(timerRef.current);
      }
      if (personClickTimerRef.current !== null) {
        window.clearTimeout(personClickTimerRef.current);
      }
      for (const item of extraPhotosRef.current) {
        URL.revokeObjectURL(item.previewUrl);
      }
    };
  }, []);

  const recentPersons = props.recentPersons ?? [];
  const cancelPersonClick = () => {
    if (personClickTimerRef.current !== null) {
      window.clearTimeout(personClickTimerRef.current);
      personClickTimerRef.current = null;
    }
  };
  const handlePersonClick = (person: RecentPerson) => {
    if (isGenerating || !props.onSelectPerson) return;
    cancelPersonClick();
    personClickTimerRef.current = window.setTimeout(() => {
      personClickTimerRef.current = null;
      props.onSelectPerson?.(person);
    }, 220);
  };
  const handlePersonDoubleClick = (person: RecentPerson) => {
    cancelPersonClick();
    if (!props.onRenamePerson) return;
    const next = window.prompt("Kişi adını düzenle:", person.label);
    if (next && next.trim()) props.onRenamePerson(person.jobId, next.trim());
  };

  // Ön fotoğraf yoksa video yüklendiğinde ön kare backend tarafından videodan alınır
  const hasFrontOrVideo = Boolean(files.front || files.video);
  const frontFromVideo = !files.front && Boolean(files.video);
  const missingRequired = REQUIRED_SLOTS.filter((slot) =>
    slot === "front" ? !hasFrontOrVideo : !files[slot]
  );
  const uploadedCount = Object.values(files).filter(Boolean).length;
  const canSubmit =
    Boolean(files.right45 && files.left45) && hasFrontOrVideo && !isGenerating;

  const handleSelectFile = (slot: Slot, file: File) => {
    setFiles((prev) => ({ ...prev, [slot]: file }));
    setNotice(null);
    setError(null);
  };

  const handleRemoveFile = (slot: Slot) => {
    setFiles((prev) => {
      const next = { ...prev };
      delete next[slot];
      return next;
    });
    setNotice(null);
  };

  const handleBulkFiles = (incoming: File[]) => {
    if (incoming.length === 0 || isGenerating) return;

    const imageFiles: File[] = [];
    const videoFiles: File[] = [];
    let unsupportedCount = 0;

    for (const f of incoming) {
      if (isImageFile(f)) imageFiles.push(f);
      else if (isVideoFile(f)) videoFiles.push(f);
      else unsupportedCount += 1;
    }

    const next: Partial<Record<Slot, File>> = { ...files };
    let assignedPhotos = 0;

    for (const img of imageFiles) {
      const targetSlot = PHOTO_SLOT_ORDER.find((slot) => !next[slot]);
      if (!targetSlot) break;
      next[targetSlot] = img;
      assignedPhotos += 1;
    }

    let assignedVideo = false;
    if (videoFiles.length > 0 && !next.video) {
      next.video = videoFiles[0];
      assignedVideo = true;
    }

    setFiles(next);
    setError(null);

    const extraPhotos = imageFiles.length - assignedPhotos;
    if (unsupportedCount > 0 && assignedPhotos === 0 && !assignedVideo) {
      setNotice("Yalnızca görsel (JPG, PNG, HEIC) veya video dosyaları yükleyebilirsiniz.");
    } else if (extraPhotos > 0) {
      setNotice(
        `Tüm fotoğraf alanları dolduğu için ${extraPhotos} fazla görsel eklenmedi.`
      );
    } else if (unsupportedCount > 0) {
      setNotice(`${unsupportedCount} desteklenmeyen dosya atlandı.`);
    } else {
      setNotice(null);
    }
  };

  const handleBulkDragOver = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    if (isGenerating) return;
    e.dataTransfer.dropEffect = "copy";
    if (!isBulkDragging) setIsBulkDragging(true);
  };

  const handleBulkDragLeave = (e: DragEvent<HTMLDivElement>) => {
    if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
      setIsBulkDragging(false);
    }
  };

  const handleBulkDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsBulkDragging(false);
    if (isGenerating) return;
    handleBulkFiles(Array.from(e.dataTransfer.files));
  };

  const handleBulkInputChange = (e: ChangeEvent<HTMLInputElement>) => {
    handleBulkFiles(Array.from(e.target.files ?? []));
    e.target.value = "";
  };

  // Ek fotoğraflar: birden çok görseli kabul eder, 12 fotoğraf sınırını korur
  const handleAddExtraFiles = (incoming: File[]) => {
    if (incoming.length === 0 || isGenerating) return;
    const valid: File[] = [];
    let unsupportedCount = 0;
    for (const f of incoming) {
      if (isExtraImageFile(f)) valid.push(f);
      else unsupportedCount += 1;
    }

    const remaining = Math.max(0, MAX_EXTRA_FILES - extraPhotos.length);
    const toAdd = valid.slice(0, remaining);
    const overflowCount = valid.length - toAdd.length;

    if (toAdd.length > 0) {
      const items: ExtraPhotoItem[] = toAdd.map((file) => {
        extraIdSeqRef.current += 1;
        return {
          id: `extra-${extraIdSeqRef.current}`,
          file,
          previewUrl: URL.createObjectURL(file),
        };
      });
      setExtraPhotos((prev) => [...prev, ...items]);
      setError(null);
    }

    if (unsupportedCount > 0 && toAdd.length === 0 && overflowCount === 0) {
      setNotice("Ek fotoğraflar alanı yalnızca JPG, PNG, HEIC veya WEBP dosyalarını kabul eder.");
    } else if (overflowCount > 0 && unsupportedCount > 0) {
      setNotice(
        `En fazla ${MAX_EXTRA_FILES} ek fotoğraf yüklenebilir; ${overflowCount} fazla görsel ve ${unsupportedCount} desteklenmeyen dosya eklenmedi.`
      );
    } else if (overflowCount > 0) {
      setNotice(
        `En fazla ${MAX_EXTRA_FILES} ek fotoğraf yüklenebilir; ${overflowCount} fazla görsel eklenmedi.`
      );
    } else if (unsupportedCount > 0) {
      setNotice(`${unsupportedCount} desteklenmeyen dosya eklenmedi (JPG, PNG, HEIC, WEBP desteklenir).`);
    } else {
      setNotice(null);
    }
  };

  const handleRemoveExtraPhoto = (id: string) => {
    setExtraPhotos((prev) => {
      const target = prev.find((item) => item.id === id);
      if (target) URL.revokeObjectURL(target.previewUrl);
      return prev.filter((item) => item.id !== id);
    });
    setNotice(null);
  };

  const handleClearExtraPhotos = () => {
    setExtraPhotos((prev) => {
      for (const item of prev) URL.revokeObjectURL(item.previewUrl);
      return [];
    });
    setNotice(null);
  };

  const handleExtraDragOver = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    if (isGenerating) return;
    e.dataTransfer.dropEffect = "copy";
    if (!isExtraDragging) setIsExtraDragging(true);
  };

  const handleExtraDragLeave = (e: DragEvent<HTMLDivElement>) => {
    if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
      setIsExtraDragging(false);
    }
  };

  const handleExtraDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsExtraDragging(false);
    if (isGenerating) return;
    handleAddExtraFiles(Array.from(e.dataTransfer.files));
  };

  const handleExtraInputChange = (e: ChangeEvent<HTMLInputElement>) => {
    handleAddExtraFiles(Array.from(e.target.files ?? []));
    e.target.value = "";
  };

  const handleApiBaseBlur = () => {
    const clean = normalizeBase(apiBase);
    setApiBaseState(clean);
    setApiBase(clean);
  };

  const handleTestConnection = async () => {
    const clean = normalizeBase(apiBase);
    setApiBaseState(clean);
    setApiBase(clean);
    setHealthState({ status: "testing" });

    try {
      const res = await health(clean);
      if (res.ok) {
        const gpuLabel = res.gpu || res.device || "Hazır";
        setHealthState({ status: "ok", label: `Bağlandı · ${gpuLabel}` });
      } else {
        setHealthState({ status: "error", message: "Sunucu hazır değil." });
      }
    } catch (err) {
      if (err instanceof ApiError) {
        setHealthState({ status: "error", message: err.message });
      } else {
        setHealthState({
          status: "error",
          message: "Sunucuya bağlanılamadı. Adresi kontrol edin.",
        });
      }
    }
  };

  const stopTimer = () => {
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
  };

  const handleGenerate = async () => {
    if (!canSubmit) return;

    const cleanBase = normalizeBase(apiBase);
    setApiBaseState(cleanBase);
    setApiBase(cleanBase);
    setError(null);
    setNotice(null);

    const controller = new AbortController();
    abortRef.current = controller;

    const startedAt = performance.now();
    setElapsedMs(0);
    setIsGenerating(true);

    stopTimer();
    timerRef.current = window.setInterval(() => {
      setElapsedMs(performance.now() - startedAt);
    }, 100);

    try {
      const { resp, fellBack } = await reconstructWithFallback(
        reconstruct,
        cleanBase,
        files,
        mode,
        controller.signal,
        () => setNotice(FAST_FALLBACK_RETRYING_NOTICE),
        extraPhotos.map((item) => item.file),
      );
      const totalElapsed = Math.round(performance.now() - startedAt);
      stopTimer();
      abortRef.current = null;
      setElapsedMs(totalElapsed);
      setIsGenerating(false);
      if (fellBack) {
        setNotice(FAST_FALLBACK_NOTICE);
      }
      const finalResp = fellBack
        ? { ...resp, fallback_notice: FAST_FALLBACK_NOTICE }
        : resp;
      props.onResult(finalResp, cleanBase, totalElapsed);
    } catch (err) {
      stopTimer();
      abortRef.current = null;
      setIsGenerating(false);
      setNotice(null);

      const isAbort =
        controller.signal.aborted ||
        (err instanceof Error && err.name === "AbortError");
      if (isAbort) {
        return;
      }

      if (err instanceof ApiError) {
        setError({ message: err.message, warnings: err.warnings });
      } else {
        setError({
          message:
            err instanceof Error
              ? err.message
              : "Model oluşturulurken beklenmeyen bir hata oluştu.",
          warnings: [],
        });
      }
    }
  };

  const handleCancel = () => {
    abortRef.current?.abort();
  };

  const statusText =
    uploadedCount === 0
      ? "Henüz fotoğraf yüklenmedi. Model oluşturmak için ön (veya video), sağ çapraz ve sol çapraz gerekli."
      : missingRequired.length > 0
        ? `Model oluşturmak için zorunlu alanlar eksik (${missingRequired
            .map((s) => (s === "front" ? `${SLOT_LABELS[s]} (veya video)` : SLOT_LABELS[s]))
            .join(", ")}).`
        : frontFromVideo
          ? "Sağ/sol çapraz ve video hazır. Ön fotoğraf videodan alınır; model oluşturabilirsiniz."
          : "3 zorunlu fotoğraf hazır. Model oluşturabilirsiniz.";

  return (
    <div className="min-h-full bg-mist text-ink">
      {/* Keyframes for smooth indeterminate progress bar */}
      <style>{`
        @keyframes burun3d-indeterminate {
          0% { transform: translateX(-100%); }
          100% { transform: translateX(350%); }
        }
      `}</style>

      <main className="max-w-5xl mx-auto px-4 sm:px-6 lg:px-8 py-8 sm:py-12 space-y-8">
        {recentPersons.length > 0 && (
          <nav
            aria-label="Son yüklenen kişiler"
            className="card px-4 py-2.5 flex flex-wrap items-center gap-x-1.5 gap-y-1.5 text-xs"
          >
            <span className="label mr-1.5">Son kişiler</span>
            {recentPersons.map((person, idx) => (
              <span key={person.jobId} className="inline-flex items-center gap-1.5">
                {idx > 0 && <span className="text-slate-300 select-none" aria-hidden="true">·</span>}
                <span className="inline-flex items-center gap-1 rounded-full border border-line bg-mist/60 pl-2.5 pr-1 py-0.5 text-slate-700 hover:border-teal/60 hover:text-teal-dark transition">
                  <button
                    type="button"
                    disabled={isGenerating}
                    onClick={() => handlePersonClick(person)}
                    onDoubleClick={() => handlePersonDoubleClick(person)}
                    title="Yüklemek için tıkla · yeniden adlandırmak için çift tıkla"
                    className="leading-tight focus:outline-none disabled:opacity-50"
                  >
                    {person.label}
                  </button>
                  {props.onRemovePerson && (
                    <button
                      type="button"
                      disabled={isGenerating}
                      onClick={(e) => {
                        e.stopPropagation();
                        cancelPersonClick();
                        props.onRemovePerson?.(person.jobId);
                      }}
                      aria-label={`${person.label} kaydını kaldır`}
                      title="Listeden kaldır"
                      className="w-4 h-4 rounded-full inline-flex items-center justify-center text-slate-400 hover:text-red-600 hover:bg-red-50 transition disabled:opacity-40"
                    >
                      ×
                    </button>
                  )}
                </span>
              </span>
            ))}
          </nav>
        )}
        {/* Header */}
        <header className="space-y-3">
          <p className="label">01 — Fotoğraf yükleme</p>
          <h1 className="text-3xl sm:text-5xl font-bold tracking-tight text-ink">
            Üç fotoğraf, bir <span className="text-teal">dakika</span>.
          </h1>
          <p className="text-sm sm:text-base text-slate-600 max-w-3xl">
            Ön, sağ çapraz ve sol çapraz fotoğrafları yükleyin. Profil fotoğrafları ve kısa video sonucu iyileştirir.
          </p>
        </header>

        {/* Bulk multi-image drop area */}
        <section aria-label="Toplu fotoğraf yükleme">
          <div
            role="button"
            tabIndex={isGenerating ? -1 : 0}
            aria-label="Birden fazla fotoğrafı sürükleyip bırakın veya seçin"
            aria-disabled={isGenerating}
            onClick={() => {
              if (!isGenerating) bulkInputRef.current?.click();
            }}
            onKeyDown={(e) => {
              if (isGenerating) return;
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                bulkInputRef.current?.click();
              }
            }}
            onDragOver={handleBulkDragOver}
            onDragLeave={handleBulkDragLeave}
            onDrop={handleBulkDrop}
            className={[
              "card border-dashed border-2 px-5 py-6 sm:px-8 sm:py-7 flex flex-col sm:flex-row items-center justify-between gap-4 transition-all outline-none",
              isGenerating
                ? "opacity-60 cursor-not-allowed"
                : "cursor-pointer hover:border-teal/70 hover:bg-teal-light/20 focus-visible:ring-2 focus-visible:ring-teal",
              isBulkDragging
                ? "border-teal bg-teal-light/40"
                : "border-line bg-white",
            ].join(" ")}
          >
            <input
              ref={bulkInputRef}
              type="file"
              accept="image/*"
              multiple
              disabled={isGenerating}
              onChange={handleBulkInputChange}
              className="hidden"
              aria-label="Toplu fotoğraf seçici"
            />
            <div className="flex items-center gap-4 text-center sm:text-left">
              <div className="hidden sm:flex w-11 h-11 rounded-2xl bg-teal-light text-teal items-center justify-center shrink-0">
                <svg
                  viewBox="0 0 24 24"
                  width={22}
                  height={22}
                  fill="none"
                  stroke="currentColor"
                  strokeWidth={1.8}
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                >
                  <path d="M12 16V4" />
                  <path d="M7 9l5-5 5 5" />
                  <path d="M4 16v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2" />
                </svg>
              </div>
              <div>
                <p className="text-sm sm:text-base font-semibold text-ink">
                  Birden fazla fotoğrafı buraya sürükleyip bırakın
                </p>
                <p className="text-xs sm:text-sm text-slate-500 mt-0.5">
                  Fotoğraflar sırayla boş alanlara atanır: Ön → Sağ çapraz → Sol çapraz → Profil fotoğrafları.
                </p>
              </div>
            </div>
            <span className="pill shrink-0 text-teal-dark border-teal/30 bg-teal-light/60">
              Toplu seç
            </span>
          </div>

          {notice && !isGenerating && (
            <div
              role="status"
              className="mt-3 flex items-center justify-between gap-3 rounded-xl bg-amber-50 border border-amber-200 px-4 py-2.5 text-xs sm:text-sm text-amber-900"
            >
              <span>{notice}</span>
              <button
                type="button"
                aria-label="Uyarıyı kapat"
                onClick={() => setNotice(null)}
                className="text-xs font-medium text-amber-700 hover:text-amber-950"
              >
                Kapat
              </button>
            </div>
          )}
        </section>

        {/* Upload tiles grid: REQUIRED_SLOTS first, then OPTIONAL_SLOTS */}
        <section aria-label="Fotoğraf ve video alanları" className="space-y-4">
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
            {REQUIRED_SLOTS.map((slot) => (
              <SlotTile
                key={slot}
                slot={slot}
                required={slot === "front" ? !frontFromVideo : true}
                file={files[slot]}
                disabled={isGenerating}
                onSelect={handleSelectFile}
                onRemove={handleRemoveFile}
                onInvalidFile={(msg) => setNotice(msg)}
              />
            ))}
            {OPTIONAL_SLOTS.map((slot) => (
              <SlotTile
                key={slot}
                slot={slot}
                required={false}
                file={files[slot]}
                disabled={isGenerating}
                onSelect={handleSelectFile}
                onRemove={handleRemoveFile}
                onInvalidFile={(msg) => setNotice(msg)}
              />
            ))}
          </div>
          <p className="text-xs text-slate-500">
            Ön fotoğraf yoksa videodan alınır
          </p>
        </section>

        {/* Ek fotoğraflar (isteğe bağlı, birden çok) */}
        <section
          aria-label="Ek fotoğraflar (isteğe bağlı, birden çok)"
          className="card p-4 sm:p-5 space-y-3.5"
        >
          <div className="flex items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-ink">
                Ek fotoğraflar (isteğe bağlı, birden çok)
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Farklı açılardan fazladan fotoğraf ekleyerek şekil ve doku kalitesini artırabilirsiniz.
              </p>
            </div>
            <div className="flex items-center gap-2 shrink-0">
              <span className="font-mono text-[10px] uppercase tracking-[0.08em] px-2 py-0.5 rounded-full border bg-mist text-slate-500 border-line">
                {extraPhotos.length} / {MAX_EXTRA_FILES}
              </span>
              {extraPhotos.length > 0 && (
                <button
                  type="button"
                  disabled={isGenerating}
                  onClick={handleClearExtraPhotos}
                  className="text-xs font-medium text-slate-500 hover:text-red-600 px-2 py-0.5 rounded-md hover:bg-red-50 transition-colors disabled:opacity-40 disabled:pointer-events-none"
                >
                  Tümünü kaldır
                </button>
              )}
            </div>
          </div>

          <div
            role="button"
            tabIndex={isGenerating ? -1 : 0}
            aria-label="Ek fotoğraflar yükle (isteğe bağlı, birden çok)"
            aria-disabled={isGenerating}
            onClick={() => {
              if (!isGenerating) extraInputRef.current?.click();
            }}
            onKeyDown={(e) => {
              if (isGenerating) return;
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                extraInputRef.current?.click();
              }
            }}
            onDragOver={handleExtraDragOver}
            onDragLeave={handleExtraDragLeave}
            onDrop={handleExtraDrop}
            className={[
              "rounded-xl border border-dashed px-4 py-4 flex flex-col sm:flex-row items-center justify-between gap-3 transition-all outline-none",
              isGenerating
                ? "opacity-60 cursor-not-allowed border-line bg-mist/50"
                : "cursor-pointer hover:border-teal/60 hover:bg-teal-light/20 focus-visible:ring-2 focus-visible:ring-teal",
              isExtraDragging
                ? "border-teal bg-teal-light/40"
                : "border-line bg-mist/60",
            ].join(" ")}
          >
            <input
              ref={extraInputRef}
              type="file"
              accept=".jpg,.jpeg,.png,.heic,.heif,.webp,image/jpeg,image/png,image/heic,image/heif,image/webp"
              multiple
              disabled={isGenerating}
              onChange={handleExtraInputChange}
              className="hidden"
              aria-label="Ek fotoğraf seçici"
            />
            <div className="text-center sm:text-left">
              <p className="text-xs sm:text-sm font-medium text-ink">
                Ek fotoğrafları sürükleyip bırakın veya seçin
              </p>
              <p className="text-[11px] text-slate-500 mt-0.5">
                JPG, PNG, HEIC, WEBP · En fazla {MAX_EXTRA_FILES} fotoğraf
              </p>
            </div>
            <span className="pill shrink-0 text-teal-dark border-teal/30 bg-white">
              Fotoğraf ekle
            </span>
          </div>

          {extraPhotos.length > 0 && (
            <ul
              aria-label="Seçilen ek fotoğraflar"
              className="grid grid-cols-3 sm:grid-cols-4 md:grid-cols-6 gap-2.5"
            >
              {extraPhotos.map((item) => (
                <li
                  key={item.id}
                  className="group relative rounded-lg border border-line bg-mist/40 overflow-hidden"
                >
                  <div className="aspect-square w-full overflow-hidden bg-slate-900/5">
                    <img
                      src={item.previewUrl}
                      alt={item.file.name}
                      className="w-full h-full object-cover"
                    />
                  </div>
                  <button
                    type="button"
                    disabled={isGenerating}
                    aria-label={`${item.file.name} ek fotoğrafını kaldır`}
                    title="Kaldır"
                    onClick={() => handleRemoveExtraPhoto(item.id)}
                    className="absolute top-1 right-1 w-5 h-5 rounded-full bg-slate-900/70 hover:bg-red-600 text-white text-xs leading-none inline-flex items-center justify-center transition-colors disabled:opacity-40"
                  >
                    ×
                  </button>
                  <p
                    className="px-1.5 py-1 text-[10px] text-slate-600 truncate"
                    title={item.file.name}
                  >
                    {item.file.name}
                  </p>
                </li>
              ))}
            </ul>
          )}
        </section>

        {/* Shooting tips collapsible box */}
        <details className="card group">
          <summary className="list-none cursor-pointer px-5 py-4 flex items-center justify-between gap-3 select-none">
            <div className="flex items-center gap-2.5">
              <span className="w-2 h-2 rounded-full bg-teal" aria-hidden="true" />
              <span className="text-sm font-semibold text-ink">Çekim önerileri</span>
            </div>
            <svg
              viewBox="0 0 20 20"
              width={18}
              height={18}
              fill="none"
              stroke="currentColor"
              strokeWidth={1.8}
              strokeLinecap="round"
              strokeLinejoin="round"
              className="text-slate-400 transition-transform duration-200 group-open:rotate-180"
              aria-hidden="true"
            >
              <path d="M5 7.5l5 5 5-5" />
            </svg>
          </summary>
          <div className="px-5 pb-5 pt-1 border-t border-line/70">
            <ul className="mt-3 space-y-2 text-sm text-slate-600 list-disc pl-5">
              <li>Aynı telefon, iyi ve eşit ışık kullanın.</li>
              <li>Nötr ifade, alın açık ve gözlüksüz çekim yapın.</li>
              <li>Yüz kadrajın büyük kısmını kaplasın.</li>
              <li>Baş ~45° çevrilsin (çapraz), 90° çevrilsin (profil).</li>
              <li>"Sağ" fotoğrafta kişinin sağ yanağı kameraya dönüktür; burun fotoğrafta sağa bakar. Karışırsa sorun değil, sistem açıyı kendisi bulur.</li>
            </ul>
          </div>
        </details>

        {/* Server address row */}
        <section className="card p-5 space-y-3" aria-label="Sunucu bağlantısı">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <div>
              <p className="label">Sunucu adresi</p>
              <p className="text-xs text-slate-500 mt-0.5">
                Boş bırakılırsa arayüzün sunulduğu adres kullanılır (örnek: http://192.168.137.1:8000).
              </p>
            </div>
            {healthState.status === "ok" && (
              <span className="inline-flex items-center gap-1.5 text-xs font-medium text-emerald-700 bg-emerald-50 border border-emerald-200 px-3 py-1 rounded-full self-start sm:self-center">
                <span className="w-1.5 h-1.5 rounded-full bg-emerald-500" aria-hidden="true" />
                {healthState.label}
              </span>
            )}
            {healthState.status === "error" && (
              <span className="inline-flex items-center gap-1.5 text-xs font-medium text-red-700 bg-red-50 border border-red-200 px-3 py-1 rounded-full self-start sm:self-center">
                <span className="w-1.5 h-1.5 rounded-full bg-red-500" aria-hidden="true" />
                {healthState.message}
              </span>
            )}
          </div>

          <div className="flex flex-col sm:flex-row gap-2.5">
            <input
              type="text"
              value={apiBase}
              disabled={isGenerating}
              placeholder="Aynı adres (laptop)"
              aria-label="Sunucu adresi"
              onChange={(e) => {
                setApiBaseState(e.target.value);
                if (healthState.status !== "idle") {
                  setHealthState({ status: "idle" });
                }
              }}
              onBlur={handleApiBaseBlur}
              className="flex-1 rounded-xl border border-line bg-mist/40 px-3.5 py-2.5 text-sm font-mono text-ink placeholder:text-slate-400 focus:bg-white focus:border-teal focus:outline-none focus:ring-2 focus:ring-teal/20 disabled:opacity-60"
            />
            <button
              type="button"
              disabled={isGenerating || healthState.status === "testing"}
              onClick={handleTestConnection}
              aria-label="Bağlantıyı test et"
              className="shrink-0 rounded-xl border border-line bg-white hover:bg-mist px-4 py-2.5 text-sm font-medium text-ink transition-colors disabled:opacity-50 disabled:cursor-not-allowed"
            >
              {healthState.status === "testing" ? "Test ediliyor…" : "Bağlantıyı test et"}
            </button>
          </div>
        </section>

        {/* Error card */}
        {error && (
          <div
            role="alert"
            className="rounded-card border border-red-200 bg-red-50 p-5 text-red-900 space-y-2.5"
          >
            <div className="flex items-start justify-between gap-3">
              <div className="space-y-1">
                <p className="text-sm font-semibold text-red-800">{error.message}</p>
                {error.warnings.length > 0 && (
                  <ul className="list-disc pl-5 text-xs sm:text-sm text-red-700 space-y-1 pt-1">
                    {error.warnings.map((warning, idx) => (
                      <li key={`${idx}-${warning}`}>{warning}</li>
                    ))}
                  </ul>
                )}
              </div>
              <button
                type="button"
                aria-label="Hata mesajını kapat"
                onClick={() => setError(null)}
                className="shrink-0 text-xs font-medium text-red-700 hover:text-red-950 px-2 py-1 rounded-md hover:bg-red-100"
              >
                Kapat
              </button>
            </div>
          </div>
        )}

        {/* Progress panel while generating */}
        {isGenerating && (
          <section
            aria-live="polite"
            aria-label="Model oluşturma ilerleme durumu"
            className="card p-5 sm:p-6 border-teal/40 space-y-4"
          >
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
              <div className="space-y-0.5">
                <p className="text-base font-semibold text-ink">
                  Model oluşturuluyor…
                </p>
                <p className="text-sm text-teal-dark">{getStageHint(elapsedMs)}</p>
              </div>
              <div className="flex items-center gap-3 self-start sm:self-center">
                <span
                  className="font-mono text-lg font-semibold text-ink tabular-nums"
                  aria-label="Geçen süre"
                >
                  {formatElapsed(elapsedMs)}
                </span>
                <button
                  type="button"
                  onClick={handleCancel}
                  aria-label="Model oluşturmayı iptal et"
                  className="rounded-xl border border-line bg-white hover:bg-red-50 hover:text-red-700 hover:border-red-200 px-3.5 py-1.5 text-sm font-medium text-slate-700 transition-colors"
                >
                  İptal
                </button>
              </div>
            </div>

            <div className="w-full h-2 rounded-full bg-teal-light overflow-hidden">
              <div
                className="h-full w-1/3 rounded-full bg-teal"
                style={{
                  animation: "burun3d-indeterminate 1.4s ease-in-out infinite",
                }}
              />
            </div>

            {notice && (
              <p
                role="status"
                className="rounded-xl bg-amber-50 border border-amber-200 px-3.5 py-2 text-xs text-amber-900"
              >
                {notice}
              </p>
            )}
          </section>
        )}

        {/* Bottom action bar */}
        <section className="card p-5 sm:p-6 flex flex-col gap-4">
          <p
            className={[
              "text-xs sm:text-sm",
              missingRequired.length === 0 ? "text-teal-dark font-medium" : "text-slate-500",
            ].join(" ")}
          >
            {statusText}
          </p>

          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
            {/* Mode toggle (segmented buttons) */}
            <div className="flex items-center gap-3">
              <span className="label">Mod</span>
              <div
                role="group"
                aria-label="Model oluşturma modu"
                className="inline-flex rounded-xl bg-mist p-1 border border-line"
              >
                <button
                  type="button"
                  disabled={isGenerating}
                  aria-pressed={mode === "full"}
                  aria-label="Tam kalite modu"
                  onClick={() => setMode("full")}
                  className={[
                    "px-3.5 py-1.5 rounded-lg text-xs sm:text-sm font-medium transition-all disabled:opacity-50",
                    mode === "full"
                      ? "bg-white text-ink shadow-sm"
                      : "text-slate-500 hover:text-ink",
                  ].join(" ")}
                >
                  Tam kalite
                </button>
                <button
                  type="button"
                  disabled={isGenerating}
                  aria-pressed={mode === "fast"}
                  aria-label="Hızlı mod"
                  onClick={() => setMode("fast")}
                  className={[
                    "px-3.5 py-1.5 rounded-lg text-xs sm:text-sm font-medium transition-all disabled:opacity-50",
                    mode === "fast"
                      ? "bg-white text-ink shadow-sm"
                      : "text-slate-500 hover:text-ink",
                  ].join(" ")}
                >
                  Hızlı
                </button>
              </div>
            </div>

            {/* Primary & secondary actions */}
            <div className="flex flex-col sm:flex-row items-stretch sm:items-center gap-3 sm:gap-5">
              <button
                type="button"
                disabled={isGenerating}
                onClick={props.onDemo}
                aria-label="Demo kafayla dene"
                className="text-sm font-medium text-teal hover:text-teal-dark underline-offset-4 hover:underline py-2 px-2 transition-colors disabled:opacity-45 disabled:pointer-events-none text-center"
              >
                Demo kafayla dene
              </button>

              <button
                type="button"
                disabled={!canSubmit}
                onClick={handleGenerate}
                aria-label="Model oluştur"
                className="rounded-xl bg-teal hover:bg-teal-dark text-white font-semibold px-7 py-3.5 text-sm sm:text-base shadow-sm transition-colors disabled:opacity-45 disabled:cursor-not-allowed"
              >
                Model oluştur
              </button>
            </div>
          </div>
        </section>
      </main>
    </div>
  );
}
