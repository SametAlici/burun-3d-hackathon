"""Görüntü yükleme, MediaPipe yüz noktaları ve kalite kontrolü.

Adlandırma (tıbbi fotoğraf standardı, şartnamedeki simgelerle aynı): "sağ çapraz/profil" = kişinin SAĞ yanı kameraya
dönük, burun görüntüde SAĞA bakar. Fitting yön işaretine bağlı değildir (kamera pozu PnP ile bulunur); bu yüzden
sağ/sol karışsa bile model doğru çıkar ve kullanıcıyı yersiz uyarılarla durdurmayız. Uyarılar yalnız açı büyüklüğüne bakar.
yaw işareti (bilgi amaçlı): + = burun görüntüde sola bakıyor.
"""
from __future__ import annotations

import math
import sys
import threading
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import ExifTags, Image, ImageOps

try:  # iPhone HEIC fotoğrafları: PIL eklentisiz tanımaz (pip install pillow-heif)
    from pillow_heif import register_heif_opener

    register_heif_opener()
except Exception:  # paket yoksa HEIC açılamaz → pipeline anlaşılır 422 mesajı verir
    pass

from . import config

SLOTS = ["front", "right45", "left45", "right90", "left90", "bottom"]
REQUIRED = ["front", "right45", "left45"]
SLOT_TR = {"front": "Ön fotoğraf", "right45": "Sağ çapraz", "left45": "Sol çapraz",
           "right90": "Sağ profil", "left90": "Sol profil", "bottom": "Alttan"}
EXPECTED_YAW = {"front": 0.0, "right45": 45.0, "left45": -45.0, "right90": 90.0, "left90": -90.0}

BLUR_MIN = float(__import__("os").environ.get("NOSE_BLUR_MIN", 25.0))
FACE_FRAC_MIN = 0.30

# MediaPipe burun noktaları (fitting'de ek ağırlık için)
NOSE_MP_IDX = {1, 2, 4, 5, 6, 19, 20, 44, 45, 48, 49, 51, 59, 60, 64, 75, 79, 94, 97, 98, 99, 102, 115, 122, 125,
               131, 134, 141, 166, 168, 174, 188, 195, 196, 197, 198, 209, 217, 218, 219, 220, 235, 236, 237, 238,
               239, 240, 241, 242, 248, 250, 274, 275, 278, 279, 281, 289, 290, 294, 305, 309, 326, 327, 328, 331,
               344, 351, 354, 358, 360, 363, 370, 399, 412, 419, 420, 437, 438, 439, 440, 455, 456, 457, 458, 459,
               460, 461, 462}


# MediaPipe göz konturu noktaları (iki göz) — göz açıklığının modele oturması için ek ağırlık
EYE_MP_IDX = {33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
              263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466}


@dataclass
class View:
    slot: str
    image: np.ndarray                 # RGB uint8, uzun kenar IMAGE_LONG_SIDE
    lmk: np.ndarray | None = None     # (478,2) piksel
    yaw: float = 0.0
    pitch: float = 0.0
    face_frac: float = 0.0
    sharpness: float = 0.0
    warnings: list[str] = field(default_factory=list)
    weight: float = 1.0               # dokudaki katkı çarpanı (video kareleri < 1)
    image_hi: np.ndarray | None = None  # doku için tam çözünürlük (≤ TEX_IMAGE_LONG_SIDE), aynı kadraj
    seg: np.ndarray | None = None       # segmentasyon sınıf maskesi (image çözünürlüğünde)
    f_ratio: float | None = None        # EXIF 35mm odak oranı (f35 / 36, uzun kenara göre); yoksa None

    @property
    def size(self) -> tuple[int, int]:
        h, w = self.image.shape[:2]
        return w, h


_EXIF_IFD_TAG = int(getattr(ExifTags.IFD, "Exif", 0x8769))
_EXIF_FOCAL_35MM_TAG = int(getattr(ExifTags.Base, "FocalLengthIn35mmFilm", 41989))
_EXIF_F35_MIN_MM = 5.0
_EXIF_F35_MAX_MM = 500.0
_EXIF_CACHE_LOCK = threading.Lock()
# Son yüklenen fotoğrafların EXIF odak oranlarını (pipeline'da yeniden boyutlandırma sonrası da) View'e taşır
_EXIF_CACHE: deque[tuple[int, tuple[int, int], float, np.ndarray, float | None]] = deque(maxlen=24)


def _image_thumb(image: np.ndarray) -> np.ndarray:
    return cv2.resize(image, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32)


def _record_exif_f_ratio(image: np.ndarray, f_ratio: float | None) -> None:
    if image.ndim < 2 or image.size == 0:
        return
    h, w = image.shape[:2]
    entry = (id(image), (h, w), w / max(h, 1), _image_thumb(image), f_ratio)
    with _EXIF_CACHE_LOCK:
        _EXIF_CACHE.append(entry)


def _lookup_exif_f_ratio(image: np.ndarray) -> float | None:
    if image.ndim < 2 or image.size == 0:
        return None
    with _EXIF_CACHE_LOCK:
        entries = list(reversed(_EXIF_CACHE))
    if not entries:
        return None
    h, w = image.shape[:2]
    ar = w / max(h, 1)
    thumb = _image_thumb(image)
    img_id = id(image)
    # Önce yeniden boyutlandırılmamış aynı dizi eşleşmesi
    for eid, eshape, _, ethumb, fr in entries:
        if eid == img_id and eshape == (h, w) and float(np.abs(ethumb - thumb).mean()) < 1e-3:
            return fr
    # Pipeline içindeki cv2.resize sonrası eşleşme (en-boy oranı ve 16x16 özet)
    best_diff = 2.0
    best_fr: float | None = None
    for _, _, ear, ethumb, fr in entries:
        if abs(ear - ar) > 0.02:
            continue
        diff = np.abs(ethumb - thumb)
        mean_d = float(diff.mean())
        if mean_d < best_diff and float(diff.max()) < 15.0:
            best_diff = mean_d
            best_fr = fr
    return best_fr


def _parse_focal_35mm(val: object) -> float | None:
    """EXIF FocalLengthIn35mmFilm değerini geçerli pozitif mm sayısına çevirir."""
    if val is None:
        return None
    if isinstance(val, tuple) and len(val) == 2:
        num, den = val
        if not den:
            return None
        val = num / den
    try:
        f35 = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    if not math.isfinite(f35) or f35 < _EXIF_F35_MIN_MM or f35 > _EXIF_F35_MAX_MM:
        return None
    return f35


def read_exif_f_ratio(source: Image.Image | str | Path) -> float | None:
    """EXIF FocalLengthIn35mmFilm etiketinden uzun kenara normalize odak oranı (f35 / 36) okur."""
    try:
        if isinstance(source, Image.Image):
            exif = source.getexif()
        else:
            with Image.open(source) as img:
                exif = img.getexif()
    except Exception:
        return None
    if not exif:
        return None
    raw: object = None
    try:
        exif_ifd = exif.get_ifd(_EXIF_IFD_TAG)
        if exif_ifd:
            raw = exif_ifd.get(_EXIF_FOCAL_35MM_TAG)
    except Exception:
        raw = None
    if raw is None:
        raw = exif.get(_EXIF_FOCAL_35MM_TAG)
    f35 = _parse_focal_35mm(raw)
    return (f35 / 36.0) if f35 is not None else None


def load_image(path: str | Path, long_side: int | None = None) -> np.ndarray:
    """EXIF yönünü uygular (telefon fotoğrafları!), EXIF odak oranını okur, RGB'ye çevirir, küçültür."""
    long_side = long_side or config.IMAGE_LONG_SIDE
    with Image.open(path) as raw_img:
        f_ratio = read_exif_f_ratio(raw_img)
        img = ImageOps.exif_transpose(raw_img).convert("RGB")
    w, h = img.size
    s = long_side / max(w, h)
    if s < 1.0:
        img = img.resize((round(w * s), round(h * s)), Image.LANCZOS)
    arr = np.asarray(img)
    _record_exif_f_ratio(arr, f_ratio)
    return arr


_LANDMARKER = None


def _model_path() -> Path:
    p = config.WEIGHTS_DIR / "face_landmarker.task"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        print(f"MediaPipe modeli indiriliyor → {p}")
        urllib.request.urlretrieve(config.MEDIAPIPE_MODEL_URL, p)
    return p


def get_landmarker():
    global _LANDMARKER
    if _LANDMARKER is None:
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        opts = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(_model_path())),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.3,
            min_face_presence_confidence=0.3,
            output_facial_transformation_matrixes=True,
        )
        _LANDMARKER = vision.FaceLandmarker.create_from_options(opts)
    return _LANDMARKER


def detect(image: np.ndarray):
    """→ (lmk (478,2) piksel, 4x4 dönüşüm matrisi) ya da (None, None)."""
    import mediapipe as mp

    res = get_landmarker().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(image)))
    if not res.face_landmarks:
        return None, None
    h, w = image.shape[:2]
    pts = np.array([[p.x * w, p.y * h] for p in res.face_landmarks[0]], np.float32)
    mat = np.asarray(res.facial_transformation_matrixes[0]) if res.facial_transformation_matrixes else None
    return pts, mat


def estimate_yaw_pitch(lmk: np.ndarray, mat: np.ndarray | None) -> tuple[float, float]:
    """Büyüklük dönüşüm matrisinden, işaret yüz geometrisinden (ayna/kamera kurallarından bağımsız)."""
    nose, r_cheek, l_cheek = lmk[1], lmk[234], lmk[454]
    mid = 0.5 * (r_cheek[0] + l_cheek[0])
    width = max(abs(l_cheek[0] - r_cheek[0]), 1.0)
    offset = (nose[0] - mid) / width            # burun görüntüde sola kaydıysa negatif
    if mat is not None:
        R = mat[:3, :3] / np.linalg.norm(mat[:3, 0])
        mag = abs(math.degrees(math.atan2(R[0, 2], R[2, 2])))
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, -R[1, 2]))))
    else:
        mag = min(90.0, abs(offset) * 180.0)
        pitch = 0.0
    yaw = mag if offset < 0 else -mag
    return yaw, pitch


def analyze(slot: str, image: np.ndarray, f_ratio: float | None = None) -> View:
    if f_ratio is None and not slot.startswith("video_"):
        f_ratio = _lookup_exif_f_ratio(image)
    v = View(slot=slot, image=image, f_ratio=f_ratio)
    name = SLOT_TR.get(slot, slot)
    lmk, mat = detect(image)
    if lmk is None:
        if slot in REQUIRED:
            v.warnings.append(f"{name}: Yüz bulunamadı. Yüzün net göründüğü, iyi ışıklı bir fotoğraf yükleyin.")
        return v
    v.lmk = lmk
    v.yaw, v.pitch = estimate_yaw_pitch(lmk, mat)
    h, w = image.shape[:2]
    x0, y0 = lmk.min(0)
    x1, y1 = lmk.max(0)
    v.face_frac = float((y1 - y0) / h)
    crop = cv2.cvtColor(image[max(0, int(y0)):int(y1), max(0, int(x0)):int(x1)], cv2.COLOR_RGB2GRAY)
    if crop.size:
        crop = cv2.resize(crop, (256, int(256 * crop.shape[0] / max(crop.shape[1], 1)) or 256))
        v.sharpness = float(cv2.Laplacian(crop, cv2.CV_64F).var())
    if v.face_frac < FACE_FRAC_MIN:
        v.warnings.append(f"{name}: Yüz kadrajda küçük kalmış; telefonu biraz yaklaştırın.")
    if v.sharpness < BLUR_MIN:
        v.warnings.append(f"{name}: Fotoğraf bulanık görünüyor; telefonu sabit tutup yeniden çekin.")
    exp = EXPECTED_YAW.get(slot)
    if exp is not None:
        tol = 15.0 if slot == "front" else 25.0
        if abs(v.yaw - exp) > tol and abs(-v.yaw - exp) > tol:
            v.warnings.append(f"{name}: Baş açısı beklenenden farklı (ölçülen {abs(v.yaw):.0f}°, beklenen ~{abs(exp):.0f}°).")
    if slot == "front" and abs(v.pitch) > 20:
        v.warnings.append(f"{name}: Baş öne veya arkaya eğik; kameraya düz bakın.")
    return v


def analyze_set(
    images: dict[str, np.ndarray],
    f_ratios: dict[str, float | None] | None = None,
) -> tuple[dict[str, View], list[str]]:
    """Tüm görünümleri analiz eder; sağ/sol yer değiştirmişse düzeltir. → (views, genel uyarılar)"""
    views = {
        s: analyze(s, img, f_ratio=None if f_ratios is None else f_ratios.get(s))
        for s, img in images.items()
    }
    notes: list[str] = []
    # İki çapraz da aynı yöne dönükse (kullanıcı aynı tarafı iki kez çekmiş) yüzün bir yanı hiç görülmez → uyar.
    for a, b in (("right45", "left45"), ("right90", "left90")):
        va, vb = views.get(a), views.get(b)
        if va is not None and vb is not None and va.lmk is not None and vb.lmk is not None:
            if abs(va.yaw) > 15 and abs(vb.yaw) > 15 and (va.yaw > 0) == (vb.yaw > 0):
                notes.append(f"{SLOT_TR[a]} ve {SLOT_TR[b]} aynı yöne dönük görünüyor; yüzün bir yanı eksik kalabilir.")
    return views, notes


def draw_overlay(view: View, pts: np.ndarray | None = None, color=(0, 255, 0)) -> np.ndarray:
    img = cv2.cvtColor(view.image, cv2.COLOR_RGB2BGR).copy()
    if view.lmk is not None:
        for x, y in view.lmk:
            cv2.circle(img, (int(x), int(y)), 1, (0, 200, 255), -1)
    if pts is not None:
        for x, y in pts:
            cv2.circle(img, (int(x), int(y)), 2, color, -1)
    cv2.putText(img, f"{view.slot} yaw={view.yaw:+.0f} pitch={view.pitch:+.0f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return img


def load_folder(folder: Path) -> dict[str, np.ndarray]:
    out = {}
    for slot in SLOTS:
        for ext in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG", ".heic"):
            p = folder / f"{slot}{ext}"
            if p.exists():
                out[slot] = load_image(p)
                break
    return out


if __name__ == "__main__":
    # Kullanım: python -m nose3d.landmarks samples/kisi1
    folder = Path(sys.argv[1])
    imgs = load_folder(folder)
    if not imgs:
        sys.exit(f"{folder} içinde front.jpg / right45.jpg / left45.jpg bulunamadı")
    views, notes = analyze_set(imgs)
    out = config.OUT_DIR / "landmarks" / folder.name
    out.mkdir(parents=True, exist_ok=True)
    print(f"{'görünüm':10s} {'yüz':>4s} {'yaw':>6s} {'pitch':>6s} {'yüz%':>5s} {'netlik':>7s}")
    for s, v in views.items():
        ok = "var" if v.lmk is not None else "YOK"
        print(f"{s:10s} {ok:>4s} {v.yaw:+6.1f} {v.pitch:+6.1f} {v.face_frac * 100:5.0f} {v.sharpness:7.1f}")
        cv2.imwrite(str(out / f"{s}.jpg"), draw_overlay(v))
    for n in notes:
        print("NOT:", n)
    for v in views.values():
        for w in v.warnings:
            print("UYARI:", w)
    print(f"Overlay görüntüleri: {out}")
