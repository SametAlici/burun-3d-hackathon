"""Profil kenarı gradyan oturtma (edge snapping) ve refine sonrası landmark hatası testleri.

Gerçek MediaPipe ağırlığı ve FLAME dosyası gerektirmez. Çalıştırma (backend klasöründen):
    python -m pytest -q tests/test_edge_snap.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nose3d import config  # noqa: E402
from nose3d.fit_fast import C_FLIP, FitResult, project_points, vertex_normals  # noqa: E402
from nose3d.fit_profile import refine_with_profiles  # noqa: E402
from nose3d.flame import FLAME, LandmarkEmbedding, landmarks_3d, make_synthetic_arrays  # noqa: E402
from nose3d.landmarks import View  # noqa: E402
from nose3d.segment import BG, FACE_SKIN, HAIR, profile_edge  # noqa: E402


def _make_right_facing_mask(h: int, w: int, mask_edge_x: int) -> np.ndarray:
    """Sağa bakan profil için sentetik segmentasyon maskesi (saç solda, yüz cildi x=mask_edge_x'e kadar)."""
    cat = np.full((h, w), BG, dtype=np.uint8)
    cat[40:h - 46, 30:60] = HAIR
    cat[40:h - 46, 60:mask_edge_x + 1] = FACE_SKIN
    return cat


def test_profile_edge_snaps_to_sharp_vertical_edge():
    """x=100'de keskin dikey kenar, x=104'te maske kenarı → oturtulan noktalar 100'ün 1 px içine oturmalı."""
    h, w = 256, 256
    img = np.full((h, w, 3), 40, dtype=np.uint8)
    img[:, :100] = 200
    cat = _make_right_facing_mask(h, w, mask_edge_x=104)

    edge = profile_edge(img, cat=cat)
    assert edge is not None
    assert edge.facing == 1
    assert len(edge.points) >= 100
    err = np.abs(edge.points[:, 0] - 100.0)
    assert float(err.max()) < 1.0, f"en büyük sapma: {err.max():.3f} px"


def test_profile_edge_no_gradient_keeps_mask_edge():
    """Gradyan olmayan düz görüntüde orijinal maske kenarı korunmalı."""
    h, w = 256, 256
    img = np.full((h, w, 3), 128, dtype=np.uint8)
    cat = _make_right_facing_mask(h, w, mask_edge_x=104)

    edge = profile_edge(img, cat=cat)
    assert edge is not None
    assert edge.facing == 1
    assert np.allclose(edge.points[:, 0], 104.5, atol=1e-4)


def test_profile_edge_left_facing_and_bright_background():
    """Sola bakan yüz + parlak beyaz duvar arka planında (ters işaretli kontrast) x=100'e oturmalı."""
    h, w = 256, 256
    img = np.full((h, w, 3), 240, dtype=np.uint8)
    img[:, 100:] = 130
    cat = np.full((h, w), BG, dtype=np.uint8)
    cat[40:210, 96:140] = FACE_SKIN
    cat[40:210, 140:170] = HAIR

    edge = profile_edge(img, cat=cat)
    assert edge is not None
    assert edge.facing == -1
    assert float(np.max(np.abs(edge.points[:, 0] - 100.0))) < 1.0


def test_profile_edge_robust_to_background_clutter():
    """Benzer güçte iki gradyanda maske kenarına yakın olanı, zıt işaretli arka plan nesnesini ise elemeli."""
    h, w = 256, 256

    # 1) Aynı işaretli ve eşit güçlü iki kenar: gerçek yüz x=100 (uzaklık 3.5), arka plan kenarı x=109 (uzaklık 5.5)
    img_same = np.full((h, w, 3), 40, dtype=np.uint8)
    img_same[:, :100] = 200
    img_same[:, 100:109] = 120
    cat_same = _make_right_facing_mask(h, w, mask_edge_x=103)

    edge_same = profile_edge(img_same, cat=cat_same)
    assert edge_same is not None
    assert float(np.max(np.abs(edge_same.points[:, 0] - 100.0))) < 1.0

    # 2) Maske kenarına daha yakın (x=106) ama ters işaretli (40→240) arka plan nesnesi elenmeli
    img_opp = np.full((h, w, 3), 40, dtype=np.uint8)
    img_opp[:, :100] = 200
    img_opp[:, 106:112] = 240
    cat_opp = _make_right_facing_mask(h, w, mask_edge_x=104)

    edge_opp = profile_edge(img_opp, cat=cat_opp)
    assert edge_opp is not None
    assert float(np.max(np.abs(edge_opp.points[:, 0] - 100.0))) < 1.0


def test_profile_edge_uses_high_res_image_hi():
    """Yüksek çözünürlüklü image_hi verildiğinde gradyan oradan hesaplanıp fit koordinatına dönmeli."""
    h, w = 256, 256
    # Fit görüntüsü düz (gradyansız), yüksek çözünürlüklü görüntüde x_hi=200 (fit x=100) keskin kenar
    img_lo = np.full((h, w, 3), 128, dtype=np.uint8)
    img_hi = np.full((h * 2, w * 2, 3), 40, dtype=np.uint8)
    img_hi[:, :200] = 200
    cat = _make_right_facing_mask(h, w, mask_edge_x=104)

    edge = profile_edge(img_lo, cat=cat, image_hi=img_hi)
    assert edge is not None
    assert float(np.max(np.abs(edge.points[:, 0] - 100.0))) < 1.0


def test_refine_with_profiles_recomputes_errors_px(monkeypatch):
    """refine_with_profiles sonrası errors_px eski fit_fast değerlerini değil güncel hataları döndürmeli."""
    arr = make_synthetic_arrays(n_verts=600, seed=1)
    flame = FLAME(arr)
    v0 = arr["v_template"].copy()
    faces = arr["f"]

    fc = v0[faces].mean(1)
    front_tris = np.nonzero(fc[:, 2] > 0.03)[0]
    rng = np.random.default_rng(11)
    n_lm = min(35, len(front_tris))
    fi = rng.choice(front_tris, n_lm, replace=False)
    bary = rng.dirichlet([2, 2, 2], n_lm).astype(np.float32)
    emb = LandmarkEmbedding(fi.astype(np.int64), bary, np.arange(n_lm, dtype=np.int64) * 5)

    nose_idx = np.nonzero((v0[:, 2] > 0.06) & (np.abs(v0[:, 0]) < 0.025) & (np.abs(v0[:, 1]) < 0.025))[0]
    v_true = v0.copy()
    v_true[nose_idx, 2] += 0.003

    with torch.no_grad():
        lm3d_true = landmarks_3d(
            torch.as_tensor(v_true)[None],
            flame.faces,
            torch.as_tensor(emb.face_idx),
            torch.as_tensor(emb.bary),
        )[0].numpy()

    w, h = 600, 600
    views, cams = [], {}
    for slot, yaw in (("front", 0.0), ("right45", 45.0), ("left45", -45.0)):
        th = math.radians(-yaw)
        Ry = np.array([[math.cos(th), 0.0, math.sin(th)], [0.0, 1.0, 0.0], [-math.sin(th), 0.0, math.cos(th)]])
        cam = {"R": (C_FLIP @ Ry).tolist(), "t": [0.0, 0.0, 0.42], "f": 0.9 * max(w, h), "cx": w / 2.0, "cy": h / 2.0}
        cams[slot] = cam
        uv = project_points(lm3d_true, cam)
        full = np.zeros((int(emb.mp_idx.max()) + 1, 2), np.float32)
        full[emb.mp_idx] = uv
        views.append(View(slot=slot, image=np.zeros((h, w, 3), np.uint8), lmk=full, yaw=yaw))

    stale_errs = {"front": 99.0, "right45": 88.0, "left45": 77.0}
    fit0 = FitResult(
        shape=np.zeros(config.FAST_N_SHAPE, np.float32),
        expr=np.zeros(config.FAST_N_EXPR, np.float32),
        jaw=np.zeros(3, np.float32),
        verts=v0.copy(),
        cameras=cams,
        errors_px=dict(stale_errs),
    )

    monkeypatch.setattr(config, "FACE_SIL", 0)
    res = refine_with_profiles(fit0, views, [], flame, emb, {"nose": nose_idx}, iters=40, log=lambda *a: None)

    # Girdi FitResult yerinden değiştirilmemeli
    assert fit0.errors_px == stale_errs
    assert set(res.fit.errors_px.keys()) == {"front", "right45", "left45"}

    # fit_fast ile aynı görünürlük ağırlıklı landmark hatasını bağımsız doğrula
    with torch.no_grad():
        vt = torch.as_tensor(res.fit.verts, dtype=torch.float32)[None]
        ft = flame.faces
        fi_t = torch.as_tensor(emb.face_idx, dtype=torch.long)
        bary_t = torch.as_tensor(emb.bary, dtype=torch.float32)
        lm3d_ref = landmarks_3d(vt, ft, fi_t, bary_t)[0]
        vn = vertex_normals(vt, ft)[0]
        n = (vn[ft[fi_t]] * bary_t[..., None]).sum(1)
        for v in views:
            c = res.fit.cameras[v.slot]
            R = torch.as_tensor(c["R"], dtype=torch.float32)
            t = torch.as_tensor(c["t"], dtype=torch.float32)
            Xc = lm3d_ref @ R.T + t
            uv = Xc[:, :2] / Xc[:, 2:3].clamp(min=1e-3) * float(c["f"]) + torch.tensor([c["cx"], c["cy"]])
            cos = -(n @ R.T)[:, 2]
            vis = ((cos - 0.05) / 0.3).clamp(0, 1)
            tgt = torch.as_tensor(v.lmk[emb.mp_idx], dtype=torch.float32)
            expected = float(((uv - tgt).norm(dim=-1) * vis).sum() / vis.sum().clamp(min=1))
            assert res.fit.errors_px[v.slot] < 10.0, res.fit.errors_px
            assert abs(res.fit.errors_px[v.slot] - expected) < 1e-4, (v.slot, res.fit.errors_px[v.slot], expected)
