"""Tüm yüz siluet iyileştirmesi (face_offset_weights, contour_loss, refine_with_profiles) testleri.

Gerçek FLAME dosyası gerektirmez. Çalıştırma (backend klasöründen):
    python -m pytest -q tests/test_face_silhouette.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nose3d import config  # noqa: E402
from nose3d.fit_fast import C_FLIP, FitResult, project_points, vertex_normals  # noqa: E402
from nose3d.fit_profile import (  # noqa: E402
    _clamp_face_offset,
    build_contour_fields,
    contour_loss,
    face_offset_weights,
    refine_with_profiles,
    uniform_laplacian,
)
from nose3d.flame import FLAME, LandmarkEmbedding, landmarks_3d, make_synthetic_arrays  # noqa: E402
from nose3d.landmarks import View  # noqa: E402
from nose3d.segment import BG, BODY_SKIN, FACE_SKIN, HAIR  # noqa: E402


def _icosphere(level: int = 3, rx: float = 0.08, ry: float = 0.105, rz: float = 0.09):
    t = (1.0 + 5.0 ** 0.5) / 2.0
    v = [
        [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
        [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
        [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1],
    ]
    f = [
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ]
    v = [np.array(p, np.float64) / np.linalg.norm(p) for p in v]
    for _ in range(level):
        cache: dict[tuple[int, int], int] = {}
        nf = []

        def mid(a: int, b: int) -> int:
            k = (min(a, b), max(a, b))
            if k not in cache:
                m = v[a] + v[b]
                v.append(m / np.linalg.norm(m))
                cache[k] = len(v) - 1
            return cache[k]

        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        f = nf
    verts = np.array(v, np.float32) * np.array([rx, ry, rz], np.float32)
    faces = np.array(f, np.int64)
    # Normaller dışa baksın
    c = verts[faces].mean(1)
    n = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
    flip = (n * c).sum(1) < 0
    faces[flip] = faces[flip][:, ::-1]
    return verts, faces


def _cam(yaw_deg: float, w: int = 600, h: int = 600, z: float = 0.42) -> dict:
    th = math.radians(-yaw_deg)
    Ry = np.array([[math.cos(th), 0.0, math.sin(th)], [0.0, 1.0, 0.0], [-math.sin(th), 0.0, math.cos(th)]])
    return {
        "R": (C_FLIP @ Ry).tolist(),
        "t": [0.0, 0.0, z],
        "f": 0.9 * max(w, h),
        "cx": w / 2.0,
        "cy": h / 2.0,
    }


def _render_mesh_seg(verts: np.ndarray, faces: np.ndarray, cam: dict, w: int, h: int,
                     label: int = FACE_SKIN, seg: np.ndarray | None = None) -> np.ndarray:
    if seg is None:
        seg = np.full((h, w), BG, np.uint8)
    uv = project_points(verts, cam)
    tris = np.round(uv[faces]).astype(np.int32)
    for tri in tris:
        cv2.fillConvexPoly(seg, tri, int(label))
    return seg


def _to_field_tensors(fld: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
    dt_p = torch.as_tensor(fld["dt_person"], dtype=torch.float32)[None, None]
    dt_j = torch.as_tensor(fld["dt_jaw"], dtype=torch.float32)[None, None]
    return {
        "dt_person": dt_p,
        "dt_jaw": dt_j,
        "dt_both": torch.cat([dt_p, dt_j], dim=1),
        "hair": torch.as_tensor(fld["hair"], dtype=torch.bool),
    }


def test_face_offset_weights_falloff_and_exclusions():
    v, f = _icosphere(level=3)
    masks = {
        "face": np.nonzero((v[:, 2] > -0.04) & (v[:, 1] > -0.08) & (v[:, 1] < 0.055))[0],
        "forehead": np.nonzero((v[:, 2] > -0.01) & (v[:, 1] >= 0.045) & (v[:, 1] < 0.085))[0],
        "nose": np.nonzero((v[:, 2] > 0.075) & (np.abs(v[:, 0]) < 0.018) & (np.abs(v[:, 1]) < 0.02))[0],
        "left_eye_region": np.nonzero((v[:, 2] > 0.055) & (v[:, 0] > 0.018) & (v[:, 0] < 0.045)
                                      & (v[:, 1] > 0.015) & (v[:, 1] < 0.038))[0],
        "right_eye_region": np.nonzero((v[:, 2] > 0.055) & (v[:, 0] < -0.018) & (v[:, 0] > -0.045)
                                       & (v[:, 1] > 0.015) & (v[:, 1] < 0.038))[0],
        "left_eyeball": np.nonzero((v[:, 2] > 0.068) & (v[:, 0] > 0.025) & (v[:, 0] < 0.036)
                                   & (v[:, 1] > 0.020) & (v[:, 1] < 0.032))[0],
        "lips_inner": np.nonzero((v[:, 2] > 0.072) & (np.abs(v[:, 0]) < 0.018)
                                 & (v[:, 1] > -0.042) & (v[:, 1] < -0.028))[0],
        "scalp": np.nonzero((v[:, 2] <= -0.04) | (v[:, 1] >= 0.085))[0],
        "neck": np.nonzero(v[:, 1] <= -0.08)[0],
        "left_ear": np.nonzero((v[:, 0] > 0.068) & (v[:, 2] < -0.02) & (np.abs(v[:, 1]) < 0.025))[0],
        "right_ear": np.nonzero((v[:, 0] < -0.068) & (v[:, 2] < -0.02) & (np.abs(v[:, 1]) < 0.025))[0],
    }
    w = face_offset_weights(len(v), f, masks, falloff_hops=3)
    assert w.shape == (len(v),)
    assert float(w.min()) >= 0.0 and float(w.max()) <= 1.0
    # Dışlanan ve sabit bölgeler sıfır kalmalı
    for k in ("nose", "left_eye_region", "right_eye_region", "left_eyeball", "lips_inner",
              "scalp", "neck", "left_ear", "right_ear"):
        if len(masks[k]):
            assert np.allclose(w[masks[k]], 0.0), k
    # Yanak içi tam ağırlık almalı ve sınıra doğru yumuşak geçiş (0 < w < 1) bulunmalı
    cheeks = np.nonzero((np.abs(v[:, 0]) > 0.045) & (np.abs(v[:, 1]) < 0.02) & (v[:, 2] > 0.02))[0]
    assert len(cheeks) > 0 and float(w[cheeks].max()) > 0.9
    assert ((w > 0.05) & (w < 0.95)).any()


def test_contour_loss_widened_cheeks_optimization():
    """Hedefin yanakları +4 mm geniş; kontur iyileştirmesi hatayı >%40 düşürmeli ve ofset pürüzsüz kalmalı."""
    v0, f = _icosphere(level=3, rx=0.08, ry=0.105, rz=0.09)
    masks = {
        "face": np.nonzero((v0[:, 2] > -0.045) & (v0[:, 1] > -0.085) & (v0[:, 1] < 0.06))[0],
        "forehead": np.nonzero((v0[:, 2] > -0.01) & (v0[:, 1] >= 0.05) & (v0[:, 1] < 0.09))[0],
        "scalp": np.nonzero((v0[:, 2] <= -0.045) | (v0[:, 1] >= 0.09))[0],
        "neck": np.nonzero(v0[:, 1] <= -0.085)[0],
    }
    fw = face_offset_weights(len(v0), f, masks, falloff_hops=3)
    assert fw.max() > 0.9

    # Hedef: yanaklar x ekseninde +4 mm daha geniş (scale x = 1.05)
    v_tgt = v0.copy()
    v_tgt[:, 0] *= (0.08 + 0.004) / 0.08

    w, h = 600, 600
    cams = [_cam(yaw, w, h) for yaw in (0.0, 45.0, -45.0)]
    fields = []
    for c in cams:
        seg = _render_mesh_seg(v_tgt, f, c, w, h, label=FACE_SKIN)
        fld = build_contour_fields(seg)
        assert fld is not None
        fields.append(_to_field_tensors(fld))

    verts0_t = torch.as_tensor(v0, dtype=torch.float32)
    faces_t = torch.as_tensor(f, dtype=torch.long)
    face_w_t = torch.as_tensor(fw[:, None], dtype=torch.float32)
    face_sel_t = torch.as_tensor(np.nonzero(fw > 0.05)[0], dtype=torch.long)
    L = uniform_laplacian(len(v0), f, verts0_t.device)
    max_m = config.FACE_MAX_OFFSET_MM / 1000.0
    face_off_scale = min(1.0, 200.0 / max(float(fw.sum()), 1.0))

    def eval_err(verts_t):
        errs = []
        with torch.no_grad():
            vn = vertex_normals(verts_t[None], faces_t)[0]
            for c, ft in zip(cams, fields):
                _, epx, npts = contour_loss(verts_t, faces_t, c, ft, face_sel_t, normals=vn, return_err=True)
                assert npts > 10
                errs.append(epx)
        return float(np.mean(errs))

    err_before = eval_err(verts0_t)
    assert err_before > 1.5, f"beklenen başlangıç kontur hatası > 1.5 px, ölçülen {err_before:.2f}"

    D_face = torch.zeros_like(verts0_t, requires_grad=True)
    opt = torch.optim.Adam([D_face], lr=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=120, eta_min=2e-5)

    for _ in range(120):
        opt.zero_grad()
        d_face = _clamp_face_offset(D_face, face_w_t, max_m)
        verts_t = verts0_t + d_face
        with torch.no_grad():
            vn = vertex_normals(verts_t[None], faces_t)[0]
        loss = torch.zeros(())
        for c, ft in zip(cams, fields):
            loss = loss + contour_loss(verts_t, faces_t, c, ft, face_sel_t, normals=vn)
        LD = torch.sparse.mm(L, d_face)
        loss = (
            config.W_FACE_SIL * loss
            + config.W_FACE_LAP * LD.pow(2).sum()
            + (config.W_FACE_OFF * face_off_scale) * d_face.pow(2).sum()
        )
        loss.backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        d_final = _clamp_face_offset(D_face, face_w_t, max_m)
        verts_final = verts0_t + d_final
        err_after = eval_err(verts_final)
        max_off_mm = float(d_final.norm(dim=1).max()) * 1000.0
        lap_rms_mm = float(torch.sparse.mm(L, d_final).norm(dim=1).pow(2).mean().sqrt()) * 1000.0

    drop = (err_before - err_after) / err_before
    assert drop > 0.40, f"kontur hatası yeterince düşmedi: {err_before:.2f} -> {err_after:.2f} ({drop * 100:.1f}%)"
    assert 1.0 < max_off_mm <= config.FACE_MAX_OFFSET_MM + 1e-3, max_off_mm
    assert lap_rms_mm < 0.5, f"ofset Laplacian düzgün değil: {lap_rms_mm:.3f} mm"
    # Kafa derisi ve boyun hiç oynamamalı
    assert float(d_final[masks["scalp"]].abs().max()) < 1e-9
    assert float(d_final[masks["neck"]].abs().max()) < 1e-9


def test_contour_loss_ignores_hair_pixels():
    """Saç pikseline düşen kontur noktaları dışlanmalı ve gradyan üretmemeli."""
    v0, f = _icosphere(level=3, rx=0.08, ry=0.105, rz=0.09)
    w, h = 600, 600
    c = _cam(0.0, w, h)
    seg = _render_mesh_seg(v0, f, c, w, h, label=FACE_SKIN)
    # Üst yarıya kafa sınırını 30 px aşan kalın bir saç kapağı ekle
    hair_blob = np.zeros((h, w), np.uint8)
    cv2.circle(hair_blob, (w // 2, h // 2 - 40), 170, 1, -1)
    seg[(hair_blob == 1) & (np.arange(h)[:, None] < h // 2)] = HAIR

    fld = build_contour_fields(seg)
    assert fld is not None
    ft = _to_field_tensors(fld)

    verts_t = torch.tensor(v0, dtype=torch.float32, requires_grad=True)
    faces_t = torch.as_tensor(f, dtype=torch.long)
    upper_sel = torch.as_tensor(np.nonzero(v0[:, 1] > 0.025)[0], dtype=torch.long)

    loss_up, epx_up, npts_up = contour_loss(verts_t, faces_t, c, ft, upper_sel, return_err=True)
    assert npts_up == 0
    assert float(loss_up) == 0.0
    assert math.isnan(epx_up)

    # Tüm yüzde saç altındaki noktaların gradyanı sıfır olmalı
    all_face = torch.as_tensor(np.nonzero(v0[:, 2] > -0.04)[0], dtype=torch.long)
    loss_all = contour_loss(verts_t, faces_t, c, ft, all_face)
    loss_all.backward()
    assert verts_t.grad is not None
    assert float(verts_t.grad[upper_sel].abs().max()) == 0.0


def test_contour_loss_jaw_uses_face_skin_boundary():
    """Çene/jawline altında BODY_SKIN boyun varken dt_jaw, FACE_SKIN–BODY_SKIN sınırına oturmalı."""
    h, w = 400, 400
    seg = np.full((h, w), BG, np.uint8)
    # Geniş boyun (BODY_SKIN) çenenin arkasında/altında
    seg[200:380, 60:340] = BODY_SKIN
    # Yüz cildi (FACE_SKIN): merkez (200, 200), yarıçap 80 → çene alt ucu y = 280
    cv2.circle(seg, (200, 200), 80, int(FACE_SKIN), -1)
    # Üstte saç (HAIR) — alın saç çizgisi sınır oluşturmamalı
    seg[80:145, 110:290] = HAIR

    fld = build_contour_fields(seg)
    assert fld is not None
    # Çene alt sınırında (200, 280) dt_jaw ≈ 0 px iken dt_person çok uzak (boyun aşağı kadar devam ediyor)
    assert fld["dt_jaw"][279, 200] <= 1.5
    assert fld["dt_person"][279, 200] > 40.0
    # Saç–yüz çizgisinin ortasında (200, 145) sahte çene sınırı olmamalı
    assert fld["dt_jaw"][146, 200] > 20.0


def test_refine_with_profiles_whole_face_and_gate(monkeypatch):
    """refine_with_profiles: kontur hatası >%40 düşer, landmark hatası <=0.3 px kalır, FACE_SIL=0 kapatır."""
    arr = make_synthetic_arrays(n_verts=600, seed=1)
    flame = FLAME(arr)
    v0 = arr["v_template"].copy()
    faces = arr["f"]

    # Merkez yüz üçgenlerinde landmark'lar (tüm köşeleri |x| < 0.036 → yanak genişletmesinden etkilenmez)
    fc = v0[faces].mean(1)
    max_x = np.abs(v0[faces, 0]).max(1)
    central = np.nonzero((fc[:, 2] > 0.04) & (max_x < 0.036) & (np.abs(fc[:, 1]) < 0.055))[0]
    rng = np.random.default_rng(7)
    n_lm = min(35, len(central))
    assert n_lm >= 10
    fi = rng.choice(central, n_lm, replace=False)
    bary = rng.dirichlet([2, 2, 2], n_lm).astype(np.float32)
    emb = LandmarkEmbedding(fi.astype(np.int64), bary, np.arange(n_lm, dtype=np.int64) * 5)

    masks = {
        "face": np.nonzero((v0[:, 2] > -0.045) & (v0[:, 1] > -0.085) & (v0[:, 1] < 0.065))[0],
        "forehead": np.nonzero((v0[:, 2] > -0.01) & (v0[:, 1] >= 0.055) & (v0[:, 1] < 0.09))[0],
        "nose": np.nonzero((v0[:, 2] > 0.075) & (np.abs(v0[:, 0]) < 0.016) & (np.abs(v0[:, 1]) < 0.018))[0],
        "scalp": np.nonzero((v0[:, 2] <= -0.045) | (v0[:, 1] >= 0.09))[0],
        "neck": np.nonzero(v0[:, 1] <= -0.085)[0],
    }

    # Yanakları +4 mm genişlet (iç landmark bölgesi |x| <= 0.036 tamamen sabit)
    cheek_w = np.clip((np.abs(v0[:, 0]) - 0.036) / 0.024, 0.0, 1.0)
    v_true = v0.copy()
    v_true[:, 0] = v0[:, 0] + np.sign(v0[:, 0]) * 0.004 * cheek_w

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
        c = _cam(yaw, w, h)
        cams[slot] = c
        uv = project_points(lm3d_true, c)
        full = np.zeros((int(emb.mp_idx.max()) + 1, 2), np.float32)
        full[emb.mp_idx] = uv
        seg = _render_mesh_seg(v_true, faces, c, w, h, label=FACE_SKIN)
        views.append(View(slot=slot, image=np.zeros((h, w, 3), np.uint8), lmk=full, yaw=yaw, seg=seg))

    fit0 = FitResult(
        shape=np.zeros(config.FAST_N_SHAPE, np.float32),
        expr=np.zeros(config.FAST_N_EXPR, np.float32),
        jaw=np.zeros(3, np.float32),
        verts=v0.copy(),
        cameras=cams,
        errors_px={v.slot: 0.0 for v in views},
    )

    monkeypatch.setattr(config, "FACE_SIL", 1)
    logs: list[str] = []
    res = refine_with_profiles(fit0, views, [], flame, emb, masks, iters=160, log=logs.append)

    assert set(res.contour_err_before_px.keys()) == {"front", "right45", "left45"}
    assert set(res.contour_err_after_px.keys()) == {"front", "right45", "left45"}
    mean_before = float(np.mean(list(res.contour_err_before_px.values())))
    mean_after = float(np.mean(list(res.contour_err_after_px.values())))
    drop = (mean_before - mean_after) / max(mean_before, 1e-6)
    assert drop > 0.40, f"refine kontur hatası yeterince düşmedi: {mean_before:.2f} -> {mean_after:.2f}"
    assert 0.5 < res.face_offset_max_mm <= config.FACE_MAX_OFFSET_MM + 1e-3
    assert any("kontur(px)" in line and "yüz ofseti maks" in line for line in logs)

    # Landmark hatası 0.3 px'den fazla artmamalı
    with torch.no_grad():
        lm3d_after = landmarks_3d(
            torch.as_tensor(res.fit.verts)[None],
            flame.faces,
            torch.as_tensor(emb.face_idx),
            torch.as_tensor(emb.bary),
        )[0].numpy()
    lm_errs = []
    for v in views:
        uv_pred = project_points(lm3d_after, res.fit.cameras[v.slot])
        lm_errs.append(float(np.linalg.norm(uv_pred - v.lmk[emb.mp_idx], axis=1).mean()))
    assert float(np.mean(lm_errs)) < 0.3, f"landmark hatası yükseldi: {lm_errs}"

    # FACE_SIL = 0 kapısı: kontur/yüz ofseti devre dışı
    monkeypatch.setattr(config, "FACE_SIL", 0)
    res_off = refine_with_profiles(fit0, views, [], flame, emb, masks, iters=30, log=lambda *a: None)
    assert res_off.face_offset_max_mm == 0.0
    assert res_off.contour_err_before_px == {}
    assert res_off.contour_err_after_px == {}

    # Boş/bozuk seg maskesi: sessizce yedek davranışa düşmeli, hata fırlatmamalı
    monkeypatch.setattr(config, "FACE_SIL", 1)
    bad_views = [
        View(slot=v.slot, image=v.image, lmk=v.lmk, yaw=v.yaw, seg=np.zeros((16, 16), np.uint8))
        for v in views
    ]
    res_bad = refine_with_profiles(fit0, bad_views, [], flame, emb, masks, iters=20, log=lambda *a: None)
    assert res_bad.face_offset_max_mm == 0.0
