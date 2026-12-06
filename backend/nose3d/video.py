"""Video (Görev 9, +5 bonus): telefon videosundan farklı açılarda net kareler seçer.

- Telefon videoları çoğu zaman yan kaydedilip "dik göster" (rotation) etiketi taşır; OpenCV bunu her sürümde
  uygulamaz → etiketi okuyup kareyi kendimiz döndürürüz (gerçek WhatsApp videosunda 90° görüldü).
- Kareler yaw açısına göre kovalara ayrılır; her kovadan en net kare alınır. Fotoğraflarla zaten kapsanan açılar atlanır.
- Ön fotoğraf yoksa en düz + en net kare "front" olarak kullanılabilir.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import config
from .landmarks import View, analyze

YAW_BINS = [-60.0, -45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0, 60.0]


def _rotation_deg(cap: cv2.VideoCapture) -> int:
    meta = getattr(cv2, "CAP_PROP_ORIENTATION_META", 48)
    auto = getattr(cv2, "CAP_PROP_ORIENTATION_AUTO", 49)
    try:
        if cap.get(auto) == 1.0:  # OpenCV zaten döndürüyor
            return 0
        return int(round(cap.get(meta))) % 360
    except Exception:
        return 0


def _rotate(frame: np.ndarray, deg: int) -> np.ndarray:
    if deg == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if deg == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if deg == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def read_frames(path: str | Path, n_samples: int = 36) -> list[tuple[int, np.ndarray]]:
    """Videodan eşit aralıklı n kare (RGB, dik, uzun kenar IMAGE_LONG_SIDE)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return []
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    rot = _rotation_deg(cap)
    idxs = np.linspace(0, max(n - 1, 0), num=min(n_samples, max(n, 1))).astype(int) if n else []
    out = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if not ok:
            continue
        fr = _rotate(fr, rot)
        h, w = fr.shape[:2]
        s = config.IMAGE_LONG_SIDE / max(h, w)
        if s < 1:
            fr = cv2.resize(fr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        out.append((int(i), cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
    cap.release()
    return out


@dataclass
class VideoPick:
    views: list[View]          # ek görünümler (slot = "video_<kare>")
    front: View | None         # ön fotoğraf yoksa kullanılacak en iyi düz kare
    right45: View | None = None  # sağ çapraz fotoğraf yoksa: yaw ≈ −40° (−65…−25) en iyi kare
    left45: View | None = None   # sol çapraz fotoğraf yoksa: yaw ≈ +40° (25…65) en iyi kare
    n_frames: int
    n_faces: int


def select_video_views(path: str | Path, existing_yaws: list[float] | None = None, max_views: int = 6,
                       n_samples: int = 36) -> VideoPick:
    frames = read_frames(path, n_samples)
    existing_yaws = existing_yaws or []
    analyzed: list[View] = []
    for i, rgb in frames:
        v = analyze(f"video_{i}", rgb)
        if v.lmk is None or abs(v.pitch) > 25:
            continue
        v.warnings = []  # video karelerinin kalite uyarıları kullanıcıya gösterilmez
        analyzed.append(v)
    # En iyi ön kare: |yaw| küçük, net
    front = None
    flat = [v for v in analyzed if abs(v.yaw) < 10]
    if flat:
        front = max(flat, key=lambda v: v.sharpness - 4.0 * abs(v.yaw))
    # Yalnız videodan üretim: çapraz (≈45°) kareler. İşaret fotoğraflı işlerle aynı: sağ çapraz yaw < 0, sol > 0
    def _diag(sign: float):
        c = [v for v in analyzed if 25.0 <= sign * v.yaw <= 65.0]
        return max(c, key=lambda v: v.sharpness - 3.0 * abs(sign * v.yaw - 40.0)) if c else None

    right45, left45 = _diag(-1.0), _diag(1.0)
    # Açı kovaları: her kovada en net kare; fotoğrafların zaten kapsadığı açılar (±10°) atlanır
    picks: list[View] = []
    for b in YAW_BINS:
        if any(abs(b - y) < 10 for y in existing_yaws):
            continue
        cands = [v for v in analyzed if abs(v.yaw - b) < 7.5]
        if cands:
            picks.append(max(cands, key=lambda v: v.sharpness))
    # Çok fazlaysa en uç açılara öncelik (profil/çapraz bilgisini en çok onlar katar)
    picks.sort(key=lambda v: -abs(v.yaw))
    picks = picks[:max_views]
    for v in picks:
        v.weight = 0.5  # video kareleri fotoğraflardan düşük çözünürlüklü: dokuda daha az ağırlık
    return VideoPick(views=picks, front=front, n_frames=len(frames), n_faces=len(analyzed),
                     right45=right45, left45=left45)
