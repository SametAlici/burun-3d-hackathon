"""refine_with_profiles görünüm başına odak ofseti (karışık lens / EXIF) testleri.

Gerçek FLAME dosyası gerektirmez. Çalıştırma (backend klasöründen):
    python -m pytest -q tests/test_focal_refine.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nose3d import config  # noqa: E402
from nose3d.fit_fast import C_FLIP, FitResult, project_points  # noqa: E402
from nose3d.fit_profile import (  # noqa: E402
    ProfileView,
    compute_focal_deltas,
    midline_indices,
    refine_with_profiles,
)
from nose3d.flame import FLAME, LandmarkEmbedding, landmarks_3d, make_synthetic_arrays  # noqa: E402
from nose3d.landmarks import View  # noqa: E402
from nose3d.segment import ProfileEdge  # noqa: E402


def _make_cam(yaw_deg: float, w: int, h: int, f_ratio: float, z: float = 0.45) -> dict:
    th = math.radians(-yaw_deg)
    Ry = np.array([[math.cos(th), 0.0, math.sin(th)], [0.0, 1.0, 0.0], [-math.sin(th), 0.0, math.cos(th)]])
    return {
        "R": (C_FLIP @ Ry).tolist(),
        "t": [0.0, 0.0, z],
        "f": float(f_ratio * max(w, h)),
        "cx": w / 2.0,
        "cy": h / 2.0,
    }


def _make_synthetic_setup():
    arr = make_synthetic_arrays(n_verts=600, seed=1)
    flame = FLAME(arr)
    v0 = arr["v_template"].copy()
    faces = arr["f"]

    # Ön yarıküredeki üçgenlerden landmark gömülümü
    fc = v0[faces].mean(1)
    front = np.nonzero((fc[:, 2] > 0.03) & (np.abs(fc[:, 1]) < 0.06))[0]
    rng = np.random.default_rng(11)
    n_lm = min(35, len(front))
    fi = rng.choice(front, n_lm, replace=False)
    bary = rng.dirichlet([2, 2, 2], n_lm).astype(np.float32)
    emb = LandmarkEmbedding(fi.astype(np.int64), bary, np.arange(n_lm, dtype=np.int64) * 5)

    masks = {
        "face": np.nonzero((v0[:, 2] > -0.04) & (v0[:, 1] > -0.08) & (v0[:, 1] < 0.065))[0],
        "forehead": np.nonzero((v0[:, 2] > -0.01) & (v0[:, 1] >= 0.055) & (v0[:, 1] < 0.09))[0],
        "nose": np.nonzero((v0[:, 2] > 0.075) & (np.abs(v0[:, 0]) < 0.016) & (np.abs(v0[:, 1]) < 0.018))[0],
    }
    return arr, flame, v0, emb, masks


def _build_lm_views_and_fit(flame: FLAME, v0: np.ndarray, emb: LandmarkEmbedding, f_ratios: dict[str, float]):
    w, h = 600, 600
    with torch.no_grad():
        lm3d = landmarks_3d(
            torch.as_tensor(v0)[None],
            flame.faces,
            torch.as_tensor(emb.face_idx),
            torch.as_tensor(emb.bary),
        )[0].numpy()

    yaws = {"front": 0.0, "right45": 40.0}
    views: list[View] = []
    cams: dict[str, dict] = {}
    for slot, fr in f_ratios.items():
        # Perspektif etkisini dengeli tutmak için kamera mesafesini f_ratio ile orantıla
        cam = _make_cam(yaws[slot], w, h, f_ratio=fr, z=0.45 * fr)
        cams[slot] = cam
        uv = project_points(lm3d, cam)
        full = np.zeros((int(emb.mp_idx.max()) + 1, 2), np.float32)
        full[emb.mp_idx] = uv
        views.append(View(slot=slot, image=np.zeros((h, w, 3), np.uint8), lmk=full, yaw=yaws[slot], f_ratio=fr))

    fit0 = FitResult(
        shape=np.zeros(config.FAST_N_SHAPE, np.float32),
        expr=np.zeros(config.FAST_N_EXPR, np.float32),
        jaw=np.zeros(3, np.float32),
        verts=v0.copy(),
        cameras=cams,
        errors_px={v.slot: 0.0 for v in views},
    )
    return views, fit0


def _make_profile_view(v0: np.ndarray, masks: dict[str, np.ndarray], f_ratio_true: float,
                       pv_f_ratio: float | None = None) -> ProfileView:
    w, h = 600, 600
    mid = midline_indices(v0, masks)
    cam_pr = _make_cam(90.0, w, h, f_ratio=f_ratio_true, z=0.45 * f_ratio_true)
    pts = project_points(v0[mid], cam_pr).astype(np.float32)
    tip_i = int(np.argmax(v0[mid, 2]))
    facing = 1 if pts[tip_i, 0] >= float(np.median(pts[:, 0])) else -1
    edge = ProfileEdge(
        points=pts,
        facing=facing,
        face_top=float(pts[:, 1].min()),
        face_bottom=float(pts[:, 1].max()),
        mask=np.zeros((h, w), np.uint8),
    )
    return ProfileView(slot="right90", image=np.zeros((h, w, 3), np.uint8), edge=edge, f_ratio=pv_f_ratio)


def test_compute_focal_deltas_pure():
    """Saf odak ofseti hesabı: eşit odaklarda tam 0, karışık lenste oran log_f değişse de korunur."""
    f_eq, d_lm_eq, d_pr_eq = compute_focal_deltas([0.8, 0.8, 0.8], [None])
    assert f_eq == 0.8
    assert d_lm_eq == [0.0, 0.0, 0.0]
    assert d_pr_eq == [0.0]

    # 2x farklı iki lens + kendi odağı olmayan ve olan iki profil görünümü
    f_sh, d_lm, d_pr = compute_focal_deltas([1.6, 0.8], [None, 1.6])
    assert math.isclose(f_sh, 1.2, rel_tol=1e-9)
    assert d_pr[0] == 0.0
    for shift in (-0.25, 0.0, 0.35):
        log_f = math.log(f_sh) + shift
        f0 = math.exp(log_f + d_lm[0])
        f1 = math.exp(log_f + d_lm[1])
        fp_shared = math.exp(log_f + d_pr[0])
        fp_own = math.exp(log_f + d_pr[1])
        assert math.isclose(f0 / f1, 2.0, rel_tol=1e-9)
        assert math.isclose(fp_shared / f1, f_sh / 0.8, rel_tol=1e-9)
        assert math.isclose(fp_own / f1, 2.0, rel_tol=1e-9)


def test_refine_preserves_mixed_focal_ratio_without_profiles(monkeypatch):
    """İki landmark görünümünün gelen f değerleri 2x farklıyken refine sonrası oran %1 içinde korunur."""
    monkeypatch.setattr(config, "FACE_SIL", 0)
    _, flame, v0, emb, masks = _make_synthetic_setup()
    views, fit0 = _build_lm_views_and_fit(flame, v0, emb, {"front": 1.5, "right45": 0.75})

    res = refine_with_profiles(fit0, views, [], flame, emb, masks, iters=30, log=lambda *a: None)
    ratio = res.fit.cameras["front"]["f"] / res.fit.cameras["right45"]["f"]
    assert math.isclose(ratio, 2.0, rel_tol=0.01), f"beklenen 2.0, ölçülen {ratio:.4f}"
    # İzdüşümler bozulmamalı (landmark hatası küçük kalmalı)
    assert max(res.fit.errors_px.values()) < 0.5, res.fit.errors_px


def test_refine_preserves_mixed_focal_ratio_with_profile_log_f_opt(monkeypatch):
    """Profil görünümüyle log_f optimize edilirken dahi 2x landmark odak oranı korunur."""
    monkeypatch.setattr(config, "FACE_SIL", 0)
    _, flame, v0, emb, masks = _make_synthetic_setup()
    views, fit0 = _build_lm_views_and_fit(flame, v0, emb, {"front": 1.5, "right45": 0.75})
    # Profil görünümü gelen f_ratio olmadan → ortak log_f kullanır
    pv_shared = _make_profile_view(v0, masks, f_ratio_true=1.125, pv_f_ratio=None)

    res = refine_with_profiles(fit0, views, [pv_shared], flame, emb, masks, iters=30, log=lambda *a: None)
    ratio = res.fit.cameras["front"]["f"] / res.fit.cameras["right45"]["f"]
    assert math.isclose(ratio, 2.0, rel_tol=0.01), f"beklenen 2.0, ölçülen {ratio:.4f}"
    # Paylaşılan profil odağı, iki landmark görünümünün medyan oranıyla uyumlu kalmalı (1.125 / 0.75 = 1.5)
    pr_ratio = res.fit.cameras["right90"]["f"] / res.fit.cameras["right45"]["f"]
    assert math.isclose(pr_ratio, 1.5, rel_tol=0.01), f"beklenen 1.5, ölçülen {pr_ratio:.4f}"

    # Profil görünümünün kendi gelen f_ratio'su varsa aynı delta şeması uygulanır
    pv_own = _make_profile_view(v0, masks, f_ratio_true=1.5, pv_f_ratio=1.5)
    res_own = refine_with_profiles(fit0, views, [pv_own], flame, emb, masks, iters=30, log=lambda *a: None)
    pr_own_ratio = res_own.fit.cameras["right90"]["f"] / res_own.fit.cameras["right45"]["f"]
    assert math.isclose(pr_own_ratio, 2.0, rel_tol=0.01), f"beklenen 2.0, ölçülen {pr_own_ratio:.4f}"


def test_refine_equal_focal_ratio_stays_one(monkeypatch):
    """Tüm görünümlerin odağı eşitse (EXIF yok) oran tam 1.0 kalır."""
    monkeypatch.setattr(config, "FACE_SIL", 0)
    _, flame, v0, emb, masks = _make_synthetic_setup()
    views, fit0 = _build_lm_views_and_fit(flame, v0, emb, {"front": 0.8, "right45": 0.8})
    pv = _make_profile_view(v0, masks, f_ratio_true=0.8, pv_f_ratio=None)

    res = refine_with_profiles(fit0, views, [pv], flame, emb, masks, iters=30, log=lambda *a: None)
    ratio = res.fit.cameras["front"]["f"] / res.fit.cameras["right45"]["f"]
    assert math.isclose(ratio, 1.0, rel_tol=1e-5), f"beklenen 1.0, ölçülen {ratio:.6f}"
    pr_ratio = res.fit.cameras["right90"]["f"] / res.fit.cameras["front"]["f"]
    assert math.isclose(pr_ratio, 1.0, rel_tol=1e-5), f"beklenen 1.0, ölçülen {pr_ratio:.6f}"
