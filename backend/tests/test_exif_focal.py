"""EXIF odak uzaklığı (FocalLengthIn35mmFilm) okuma, yön döndürme ve fit_fast testleri.

Çalıştırma (backend klasöründen):  python -m pytest -q tests/test_exif_focal.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from PIL import ExifTags, Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nose3d import config  # noqa: E402
from nose3d.fit_fast import C_FLIP, fit_fast, project_points  # noqa: E402
from nose3d.flame import FLAME, LandmarkEmbedding, landmarks_3d, make_synthetic_arrays  # noqa: E402
from nose3d.landmarks import (  # noqa: E402
    View,
    analyze,
    analyze_set,
    load_image,
    read_exif_f_ratio,
)


def _save_jpeg_with_exif(
    path: Path,
    arr: np.ndarray,
    *,
    focal_35mm: int | None = None,
    orientation: int | None = None,
    top_level_ifd: bool = False,
) -> Path:
    img = Image.fromarray(arr, mode="RGB")
    exif = Image.Exif()
    if orientation is not None:
        exif[ExifTags.Base.Orientation] = orientation
    if focal_35mm is not None:
        if top_level_ifd:
            exif[ExifTags.Base.FocalLengthIn35mmFilm] = focal_35mm
        else:
            exif.get_ifd(ExifTags.IFD.Exif)[ExifTags.Base.FocalLengthIn35mmFilm] = focal_35mm
    if orientation is not None or focal_35mm is not None:
        img.save(path, format="JPEG", quality=95, exif=exif.tobytes())
    else:
        img.save(path, format="JPEG", quality=95)
    return path


def _pattern_image(h: int, w: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(20, 235, size=(h, w, 3), dtype=np.uint8)


def test_exif_focal_35mm_subifd_and_top_level(tmp_path: Path):
    """Hem standart Exif SubIFD hem de IFD0 üzerine yazılmış FocalLengthIn35mmFilm okunmalı."""
    p_sub = _save_jpeg_with_exif(tmp_path / "sub.jpg", _pattern_image(64, 48, seed=1), focal_35mm=26)
    p_top = _save_jpeg_with_exif(
        tmp_path / "top.jpg", _pattern_image(64, 48, seed=2), focal_35mm=50, top_level_ifd=True
    )
    p_none = _save_jpeg_with_exif(tmp_path / "none.jpg", _pattern_image(64, 48, seed=3))
    p_zero = _save_jpeg_with_exif(tmp_path / "zero.jpg", _pattern_image(64, 48, seed=4), focal_35mm=0)

    assert read_exif_f_ratio(p_sub) == pytest.approx(26.0 / 36.0, rel=1e-5)
    assert read_exif_f_ratio(p_top) == pytest.approx(50.0 / 36.0, rel=1e-5)
    assert read_exif_f_ratio(p_none) is None
    assert read_exif_f_ratio(p_zero) is None


def test_load_image_preserves_exif_orientation_and_f_ratio(tmp_path: Path, monkeypatch):
    """EXIF yön etiketi (Orientation=6 → 90° saat yönü) ile FocalLengthIn35mmFilm birlikte çalışmalı."""
    # Yatay (40x80) görüntü: sol yarı kırmızı, sağ yarı mavi.
    # Orientation=6 uygulandığında dikey (80x40) olmalı; üst yarı kırmızı, alt yarı mavi kalmalı.
    raw = np.zeros((40, 80, 3), dtype=np.uint8)
    raw[:, :40] = (230, 20, 20)
    raw[:, 40:] = (20, 20, 230)
    p = _save_jpeg_with_exif(tmp_path / "rot.jpg", raw, focal_35mm=36, orientation=6)

    arr = load_image(p, long_side=512)
    assert arr.shape == (80, 40, 3)
    # Üst bölge kırmızıya, alt bölge maviye yakın olmalı
    assert arr[:20, :, 0].mean() > 180 and arr[:20, :, 2].mean() < 60
    assert arr[60:, :, 2].mean() > 180 and arr[60:, :, 0].mean() < 60

    monkeypatch.setattr("nose3d.landmarks.detect", lambda _im: (None, None))
    view = analyze("front", arr)
    assert view.f_ratio == pytest.approx(1.0, rel=1e-5)


def test_load_image_propagates_f_ratio_through_pipeline_resize_and_skips_video(tmp_path: Path, monkeypatch):
    """pipeline.py'deki cv2.resize sonrasında da View.f_ratio korunmalı; video kareleri None kalmalı."""
    p_exif = _save_jpeg_with_exif(tmp_path / "front.jpg", _pattern_image(400, 300, seed=10), focal_35mm=28)
    p_plain = _save_jpeg_with_exif(tmp_path / "right45.jpg", _pattern_image(400, 300, seed=11))

    im_hi_exif = load_image(p_exif, long_side=400)
    im_hi_plain = load_image(p_plain, long_side=400)
    im_lo_exif = cv2.resize(im_hi_exif, (150, 200), interpolation=cv2.INTER_AREA)
    im_lo_plain = cv2.resize(im_hi_plain, (150, 200), interpolation=cv2.INTER_AREA)

    monkeypatch.setattr("nose3d.landmarks.detect", lambda _im: (None, None))
    views, _ = analyze_set({"front": im_lo_exif, "right45": im_lo_plain})
    assert views["front"].f_ratio == pytest.approx(28.0 / 36.0, rel=1e-5)
    assert views["right45"].f_ratio is None

    # Video karesi (aynı piksel içeriği olsa bile) EXIF almamalı
    vid_view = analyze("video_12", im_lo_exif)
    assert vid_view.f_ratio is None
    assert View(slot="front", image=im_lo_plain).f_ratio is None


def _synthetic_scene():
    arr = make_synthetic_arrays(n_verts=600, seed=7)
    flame = FLAME(arr)
    rng = np.random.default_rng(8)
    faces = arr["f"]
    v = arr["v_template"]
    front = np.where(v[faces].mean(1)[:, 2] > 0.02)[0]
    fi = rng.choice(front, 80, replace=False)
    b = rng.dirichlet([2, 2, 2], 80).astype(np.float32)
    emb = LandmarkEmbedding(fi.astype(np.int64), b, np.arange(80, dtype=np.int64) * 5)
    return flame, emb


def _render_views(flame: FLAME, emb: LandmarkEmbedding, f_ratios_true: list[float], f_ratios_exif: list[float | None]):
    true_shape = torch.zeros(1, 100)
    true_shape[0, :3] = torch.tensor([0.7, -0.5, 0.4])
    with torch.no_grad():
        verts = flame(shape=true_shape)
        lm = landmarks_3d(verts, flame.faces, torch.as_tensor(emb.face_idx), torch.as_tensor(emb.bary))[0].numpy()
    w, h = 768, 1024
    yaws = (0.0, 40.0, -40.0)
    slots = ("front", "right45", "left45")
    views: list[View] = []
    for i, (slot, yaw, fr_true, fr_exif) in enumerate(zip(slots, yaws, f_ratios_true, f_ratios_exif)):
        th = math.radians(-yaw)
        Ry = np.array([[math.cos(th), 0, math.sin(th)], [0, 1, 0], [-math.sin(th), 0, math.cos(th)]])
        cam = {
            "R": (C_FLIP @ Ry).tolist(),
            "t": [0.003 * i, -0.01, 0.45],
            "f": fr_true * max(w, h),
            "cx": w / 2.0,
            "cy": h / 2.0,
        }
        uv = project_points(lm, cam)
        full = np.zeros((478 * 5, 2), np.float32)
        full[emb.mp_idx] = uv
        views.append(View(slot=slot, image=np.zeros((h, w, 3), np.uint8), lmk=full, yaw=yaw, f_ratio=fr_exif))
    return views


def test_fit_fast_no_exif_keeps_shared_focal(monkeypatch):
    """EXIF yoksa tüm görünümler tek ortak f oranını kullanır (önceki davranış birebir korunur)."""
    flame, emb = _synthetic_scene()
    views = _render_views(flame, emb, [0.8, 0.8, 0.8], [None, None, None])
    monkeypatch.setattr(config, "FAST_POSE_ITERS", 60)
    monkeypatch.setattr(config, "FAST_FULL_ITERS", 80)
    res = fit_fast(views, flame, emb, log=lambda *a: None)
    ratios = [res.cameras[v.slot]["f"] / max(v.size) for v in views]
    assert ratios[0] == pytest.approx(ratios[1], rel=1e-6)
    assert ratios[1] == pytest.approx(ratios[2], rel=1e-6)
    assert max(res.errors_px.values()) < 2.0


def test_fit_fast_uses_exif_focal_and_per_view_delta(monkeypatch):
    """EXIF f_ratio verildiğinde başlangıç odağı buradan alınır ve görünüm başına fark korunabilir."""
    flame, emb = _synthetic_scene()
    # İki görünüm 26mm (~0.72), üçüncü görünüm 50mm (~1.39) telefoto lens
    f_true = [26.0 / 36.0, 26.0 / 36.0, 50.0 / 36.0]
    views = _render_views(flame, emb, f_true, f_true)
    monkeypatch.setattr(config, "FAST_POSE_ITERS", 80)
    monkeypatch.setattr(config, "FAST_FULL_ITERS", 100)
    res = fit_fast(views, flame, emb, log=lambda *a: None)
    assert max(res.errors_px.values()) < 2.0, res.errors_px
    r_front = res.cameras["front"]["f"] / max(views[0].size)
    r_left = res.cameras["left45"]["f"] / max(views[2].size)
    # 50mm görünümünün odak oranı 26mm görünümünden belirgin biçimde büyük kalmalı
    assert r_left > r_front * 1.5
    assert r_front == pytest.approx(26.0 / 36.0, rel=0.15)
    assert r_left == pytest.approx(50.0 / 36.0, rel=0.15)
