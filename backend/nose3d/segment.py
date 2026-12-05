"""Kişi segmentasyonu (MediaPipe selfie_multiclass, Apache 2.0) ve profil siluetinin ön kenarı.

Sınıflar: 0 arka plan, 1 saç, 2 vücut cildi, 3 yüz cildi, 4 kıyafet, 5 diğer (aksesuar).

Profil fotoğraflarında yüz noktası bulunamaz; ama kişinin silueti nettir. Siluetin yüzün baktığı yöndeki kenarı
(alın → burun → dudak → çene) gerçek profil çizgisidir. Saçın öne düştüğü satırlar (perçem) atlanır.
"""
from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import config

SEG_URL = ("https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/"
           "float32/latest/selfie_multiclass_256x256.tflite")
BG, HAIR, BODY_SKIN, FACE_SKIN, CLOTHES, OTHER = range(6)

_SEG = None


def _model_path() -> Path:
    p = config.WEIGHTS_DIR / "selfie_multiclass_256x256.tflite"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        print(f"Segmentasyon modeli indiriliyor → {p}")
        urllib.request.urlretrieve(SEG_URL, p)
    return p


def get_segmenter():
    global _SEG
    if _SEG is None:
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        opts = vision.ImageSegmenterOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(_model_path())),
            running_mode=vision.RunningMode.IMAGE,
            output_category_mask=True,
            output_confidence_masks=False,
        )
        _SEG = vision.ImageSegmenter.create_from_options(opts)
    return _SEG


def segment(image: np.ndarray) -> np.ndarray:
    """RGB → (H,W) uint8 sınıf maskesi."""
    import mediapipe as mp

    res = get_segmenter().segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(image)))
    cat = res.category_mask.numpy_view().copy()
    if cat.shape != image.shape[:2]:
        cat = cv2.resize(cat, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
    return cat


@dataclass
class ProfileEdge:
    points: np.ndarray     # (N,2) piksel (x, y) — yüzün ön kenarı, yukarıdan aşağı
    facing: int            # +1: burun görüntüde sağa bakıyor, −1: sola
    face_top: float        # yüz cildinin en üst satırı
    face_bottom: float     # yüz cildinin en alt satırı (çene)
    mask: np.ndarray       # sınıf maskesi


def snap_profile_points(
    pts: np.ndarray,
    facing: int,
    image: np.ndarray,
    image_hi: np.ndarray | None = None,
    grad_thresh: float = 8.0,
) -> np.ndarray:
    """Profil kenar noktalarını cilt→arka plan yönündeki en güçlü yatay görüntü gradyanına oturtur.

    256×256 MediaPipe maskesi görüntü boyutuna büyütüldüğünde 3–5 px yumuşak kalır; bu adım her noktayı
    ±max(6 px, 0.006×uzun kenar) penceresi içinde yüksek çözünürlüklü (varsa) görüntünün Sobel-x
    tepesine kaydırır. Gradyan eşiği aşılmazsa orijinal maske noktası korunur.
    """
    out = np.asarray(pts, dtype=np.float32).copy()
    if len(out) == 0 or image is None or image.size == 0:
        return out

    H, W = image.shape[:2]
    src = image_hi if (image_hi is not None and image_hi.size > 0) else image
    H_s, W_s = src.shape[:2]
    if H < 2 or W < 2 or H_s < 3 or W_s < 3:
        return out

    gray = cv2.cvtColor(src, cv2.COLOR_RGB2GRAY) if src.ndim == 3 else src
    gray_blur = cv2.GaussianBlur(gray.astype(np.float32), (3, 3), 0.8)
    # Sobel-x (ksize=3) dikey [1,2,1] toplamı 4'tür → 0.25 ölçeğiyle piksel-başı kontrast birimine çevir
    gx = cv2.Sobel(gray_blur, cv2.CV_32F, 1, 0, ksize=3) * 0.25

    sx = W_s / float(W)
    sy = H_s / float(H)
    # Arama yarıçapı: fit görüntüsünde en az ±6 px; büyük görüntülerde 0.006×uzun kenar ile ölçeklenir
    radius_img = max(6.0, 0.006 * max(H, W))
    radius_s = max(1, min(int(round(radius_img * sx)), max(1, W_s // 4)))
    span_in = max(6, radius_s)
    span_out = max(10, 2 * radius_s)

    ys_s = np.clip(np.round(out[:, 1] * sy - 0.5).astype(np.int32), 0, H_s - 1)
    xs_s_f = out[:, 0] * sx - 0.5
    xs_c = np.clip(np.round(xs_s_f).astype(np.int32), 0, W_s - 1)

    # 1. geçiş: her satır için cilt–arka plan parlaklık farkı (beklenen gradyan işareti için)
    diffs = np.zeros(len(out), dtype=np.float32)
    has_diff = np.zeros(len(out), dtype=bool)
    for i in range(len(out)):
        y_s = int(ys_s[i])
        x_c = int(xs_c[i])
        lo = max(1, x_c - radius_s)
        hi = min(W_s - 2, x_c + radius_s)
        if lo > hi:
            continue
        if facing > 0:
            in_lo, in_hi = max(0, lo - span_in), lo
            out_lo, out_hi = hi + 1, min(W_s, hi + 1 + span_out)
        else:
            in_lo, in_hi = hi + 1, min(W_s, hi + 1 + span_in)
            out_lo, out_hi = max(0, lo - span_out), lo
        if in_hi <= in_lo or out_hi <= out_lo:
            continue
        skin_val = float(np.median(gray_blur[y_s, in_lo:in_hi]))
        bg_val = float(np.median(gray_blur[y_s, out_lo:out_hi]))
        diffs[i] = bg_val - skin_val
        has_diff[i] = True

    valid_diffs = diffs[has_diff & (np.abs(diffs) >= 5.0)]
    global_diff = float(np.median(valid_diffs)) if len(valid_diffs) else 0.0

    # 2. geçiş: cilt→arka plan işaretli, maske kenarına yakın en güçlü yatay gradyana oturt
    sigma_d = float(radius_s)
    for i in range(len(out)):
        d = float(diffs[i]) if has_diff[i] and abs(float(diffs[i])) >= 5.0 else global_diff
        if abs(d) < 5.0:
            continue
        expected_sign = 1.0 if (facing * d) > 0.0 else -1.0

        y_s = int(ys_s[i])
        x_c = int(xs_c[i])
        lo = max(1, x_c - radius_s)
        hi = min(W_s - 2, x_c + radius_s)
        if lo > hi:
            continue

        row_gx = gx[y_s]
        g_win = row_gx[lo:hi + 1] * expected_sign
        ok = g_win > grad_thresh
        if not np.any(ok):
            continue

        # Benzer güçteki iki gradyanda maske kenarına daha yakın olanı yeğle (arka plan gürültüsüne dayanıklı)
        xs = np.arange(lo, hi + 1, dtype=np.float32)
        prox = np.exp(-0.5 * ((xs - float(xs_s_f[i])) / sigma_d) ** 2)
        scores = np.where(ok, g_win * prox, -1.0)
        best_k = lo + int(np.argmax(scores))

        # Yerel tepede parabolik alt-piksel iyileştirme
        gm = float(row_gx[best_k - 1] * expected_sign)
        g0 = float(row_gx[best_k] * expected_sign)
        gp = float(row_gx[best_k + 1] * expected_sign)
        denom = gm - 2.0 * g0 + gp
        if g0 >= gm and g0 >= gp and denom < -1e-6:
            delta = float(np.clip(0.5 * (gm - gp) / denom, -0.5, 0.5))
        else:
            delta = 0.0

        x_s_new = best_k + delta + 0.5
        out[i, 0] = float(np.clip(x_s_new / sx, 0.5, W - 0.5))

    return out


def profile_edge(
    image: np.ndarray,
    cat: np.ndarray | None = None,
    image_hi: np.ndarray | None = None,
) -> ProfileEdge | None:
    cat = segment(image) if cat is None else cat
    person = (cat != BG).astype(np.uint8)
    # En büyük bileşen (kişi) — gürültüyü at
    n, lab, stats, _ = cv2.connectedComponentsWithStats(person, 8)
    if n <= 1:
        return None
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    person = (lab == big)
    face = (cat == FACE_SKIN) & person
    if face.sum() < 500:
        return None
    ys, xs = np.nonzero(face)
    hy, hx = np.nonzero((cat == HAIR) & person)
    # Yön: yüz cildinin ağırlık merkezi saçınkine göre hangi taraftaysa yüz o yöne bakar
    if len(hx) > 200:
        facing = 1 if xs.mean() > hx.mean() else -1
    else:
        facing = 1 if xs.mean() > np.nonzero(person)[1].mean() else -1
    top, bottom = float(ys.min()), float(ys.max())
    pts = []
    H, W = cat.shape
    for y in range(int(top), int(bottom) + 1):
        row = np.nonzero(person[y])[0]
        if len(row) == 0:
            continue
        x = int(row.max()) if facing > 0 else int(row.min())
        # Kenarın hemen içi cilt değilse (saç/perçem, kıyafet) bu satırı atla
        x_in = np.clip(x - facing * np.arange(2, 7), 0, W - 1)
        inner = cat[y, x_in]
        if not np.isin(inner, (FACE_SKIN, BODY_SKIN)).mean() >= 0.6:
            continue
        pts.append((x + 0.5, y + 0.5))
    if len(pts) < 20:
        return None
    pts = np.array(pts, np.float32)
    # Ani sıçramaları (segmentasyon gürültüsü) ayıkla: komşu satırlara göre medyan filtresi
    if len(pts) > 7:
        xm = cv2.medianBlur(pts[:, 0].reshape(-1, 1).astype(np.float32), 5).reshape(-1)
        keep = np.abs(pts[:, 0] - xm) < 0.02 * W
        pts = pts[keep]
    # 256×256 maske kenarını yüksek çözünürlüklü görüntü gradyanına oturt (burun sırtı/kemeri netleşir)
    if len(pts) > 0:
        pts = snap_profile_points(pts, facing, image, image_hi=image_hi)
    return ProfileEdge(points=pts, facing=facing, face_top=top, face_bottom=bottom, mask=cat)


def draw_edge(image: np.ndarray, edge: ProfileEdge, model_pts: np.ndarray | None = None) -> np.ndarray:
    img = cv2.cvtColor(image, cv2.COLOR_RGB2BGR).copy()
    tint = np.zeros_like(img)
    tint[edge.mask == FACE_SKIN] = (0, 160, 255)
    tint[edge.mask == HAIR] = (255, 80, 80)
    img = cv2.addWeighted(img, 1.0, tint, 0.25, 0)
    for x, y in edge.points.astype(int):
        cv2.circle(img, (x, y), 1, (0, 255, 0), -1)
    if model_pts is not None:
        for x, y in model_pts.astype(int):
            cv2.circle(img, (x, y), 2, (255, 0, 255), -1)
    return img
