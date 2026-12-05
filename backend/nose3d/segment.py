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


def profile_edge(image: np.ndarray, cat: np.ndarray | None = None) -> ProfileEdge | None:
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
