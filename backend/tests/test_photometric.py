"""Fotometrik geometri iyileştirme (nose3d.photometric) birim ve uçtan uca testleri.

CPU-yalnız birim testleri: SH tabanı/gölgeleme, tanh sıkıştırma, normal ofseti uygulaması,
bölge ağırlıkları + yumuşak geçiş, clip izdüşümü, cilt maskesi ve güvenlik geri dönüşü.

Uçtan uca GPU testi (nvdiffrast + CUDA gerektirir): tümsekli sentetik elipsoid "yüz"
render'larından tümseğin kısmen geri kazanılması (hata > %30 düşmeli).

Çalıştırma (backend klasöründen):
    python -m pytest -q tests/test_photometric.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nose3d.fit_fast import C_FLIP, project_points  # noqa: E402
from nose3d.flame import LandmarkEmbedding, UVLayout  # noqa: E402
from nose3d.landmarks import View  # noqa: E402
from nose3d.photometric import (  # noqa: E402
    ALBEDO_SIZE,
    W_ALB_LAP,
    W_ALB_TV,
    _select_views,
    albedo_regularization_terms,
    apply_normal_offsets,
    build_view_skin_mask,
    clamp_normal_offsets,
    compute_offset_weights,
    compute_vertex_normals,
    decide_acceptance,
    project_to_clip,
    refine_photometric,
    sh_basis,
    sh_shading,
    split_stage_iters,
)
from nose3d.segment import BG, FACE_SKIN  # noqa: E402


# ---------------------------------------------------------------- sentetik mesh / kamera yardımcıları

def _uv_ellipsoid(
    n_lat: int = 32,
    n_lon: int = 48,
    rx: float = 0.085,
    ry: float = 0.105,
    rz: float = 0.090,
) -> tuple[np.ndarray, np.ndarray, UVLayout]:
    """UV dikişi kafa arkasında (-z) olacak biçimde elipsoid kafa + UV haritası üretir."""
    verts, vts = [], []
    for i in range(n_lat + 1):
        # Kutuplarda dejenere sıfır-alan üçgen olmaması için çok küçük iç pay bırak
        th = math.pi * (0.02 + 0.96 * i / n_lat)
        for j in range(n_lon + 1):
            # ph = 0 (+z, ön yüz) → u = 0.5 (UV ortası); dikiş ph = ±pi (-z, arka)
            ph = -math.pi + 2.0 * math.pi * j / n_lon
            x = rx * math.sin(th) * math.sin(ph)
            y = ry * math.cos(th)
            z = rz * math.sin(th) * math.cos(ph)
            verts.append([x, y, z])
            vts.append([j / n_lon, i / n_lat])
    faces = []
    for i in range(n_lat):
        for j in range(n_lon):
            a = i * (n_lon + 1) + j
            b = a + n_lon + 1
            faces.append([a, b, a + 1])
            faces.append([a + 1, b, b + 1])
    v = np.asarray(verts, dtype=np.float32)
    f = np.asarray(faces, dtype=np.int64)
    # Üçgen sarım yönünü dışa bakan normalle hizala
    c = v[f].mean(axis=1)
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    flip = (n * c).sum(axis=1) < 0
    f[flip] = f[flip][:, ::-1]
    uv = UVLayout(vt=np.asarray(vts, dtype=np.float32), ft=f.copy())
    return v, f, uv


def _make_cam(yaw_deg: float, w: int = 256, h: int = 256, z: float = 0.42) -> dict:
    th = math.radians(-yaw_deg)
    Ry = np.array(
        [[math.cos(th), 0.0, math.sin(th)], [0.0, 1.0, 0.0], [-math.sin(th), 0.0, math.cos(th)]],
        dtype=np.float64,
    )
    return {
        "R": (C_FLIP @ Ry).tolist(),
        "t": [0.0, 0.0, z],
        "f": 0.95 * max(w, h),
        "cx": w / 2.0,
        "cy": h / 2.0,
    }


def _make_embedding_for_verts(faces: np.ndarray, vert_ids: np.ndarray) -> LandmarkEmbedding:
    """Seçilen köşeler için barisentrik köşe gömmesi (1,0,0) oluşturur."""
    face_idx, bary, mp_idx = [], [], []
    for k, vid in enumerate(vert_ids.tolist()):
        hits = np.argwhere(faces == vid)
        if len(hits) == 0:
            continue
        fi, corner = int(hits[0, 0]), int(hits[0, 1])
        b = [0.0, 0.0, 0.0]
        b[corner] = 1.0
        face_idx.append(fi)
        bary.append(b)
        mp_idx.append(k)
    return LandmarkEmbedding(
        face_idx=np.asarray(face_idx, dtype=np.int64),
        bary=np.asarray(bary, dtype=np.float32),
        mp_idx=np.asarray(mp_idx, dtype=np.int64),
    )


# ---------------------------------------------------------------- CPU birim testleri

def test_sh_basis_and_shading_values():
    """SH taban değerleri, birim-küre ortogonalliği, ortam ışığı ve yönlü gölgeleme doğrulaması."""
    axes = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=torch.float32,
    )
    B = sh_basis(axes)
    assert B.shape == (6, 9)

    s3 = math.sqrt(3.0)
    s5 = math.sqrt(5.0)
    s15 = math.sqrt(15.0)

    # B_0 tüm yönlerde 1
    assert torch.allclose(B[:, 0], torch.ones(6), atol=1e-6)
    # B_1 = sqrt(3)*y, B_2 = sqrt(3)*z, B_3 = sqrt(3)*x
    assert math.isclose(float(B[2, 1]), s3, rel_tol=1e-5)
    assert math.isclose(float(B[3, 1]), -s3, rel_tol=1e-5)
    assert math.isclose(float(B[4, 2]), s3, rel_tol=1e-5)
    assert math.isclose(float(B[5, 2]), -s3, rel_tol=1e-5)
    assert math.isclose(float(B[0, 3]), s3, rel_tol=1e-5)
    assert math.isclose(float(B[1, 3]), -s3, rel_tol=1e-5)
    # 2. derece terimler: B_6(+z) = sqrt(5), B_6(+x) = -0.5*sqrt(5), B_8(+x) = +0.5*sqrt(15)
    assert math.isclose(float(B[4, 6]), s5, rel_tol=1e-5)
    assert math.isclose(float(B[0, 6]), -0.5 * s5, rel_tol=1e-5)
    assert math.isclose(float(B[0, 8]), 0.5 * s15, rel_tol=1e-5)
    assert math.isclose(float(B[2, 8]), -0.5 * s15, rel_tol=1e-5)

    # Fibonacci küresi üzerinde ortogonallik ve birim RMS kontrolü
    n_pts = 4096
    i = np.arange(n_pts, dtype=np.float64) + 0.5
    z_f = 1.0 - 2.0 * i / n_pts
    r_f = np.sqrt(np.maximum(0.0, 1.0 - z_f * z_f))
    phi = np.pi * (1.0 + 5.0 ** 0.5) * i
    pts = np.stack([r_f * np.cos(phi), r_f * np.sin(phi), z_f], axis=1).astype(np.float32)
    Bs = sh_basis(torch.from_numpy(pts))
    gram = (Bs.T @ Bs) / float(n_pts)
    assert torch.allclose(gram, torch.eye(9), atol=2e-2), f"SH Gram sapması: {(gram - torch.eye(9)).abs().max()}"

    # Saf ortam ışığı: yön ne olursa olsun sabit renk
    sh_amb = torch.zeros(9, 3, dtype=torch.float32)
    sh_amb[0] = torch.tensor([0.8, 0.6, 0.5])
    shade_amb = sh_shading(axes, sh_amb)
    assert shade_amb.shape == (6, 3)
    assert torch.allclose(shade_amb, sh_amb[0][None].expand(6, 3), atol=1e-6)

    # Yönlü +z ışığı: +z yüzeyi parlak, -z yüzeyi koyu (alt sınırdan kırpılır)
    sh_dir = torch.zeros(9, 3, dtype=torch.float32)
    sh_dir[0] = 0.5
    sh_dir[2] = 0.4  # +z yönlü terim
    shade_dir = sh_shading(axes, sh_dir, min_val=0.05, max_val=2.5)
    assert float(shade_dir[4, 0]) > float(shade_dir[0, 0]) > float(shade_dir[5, 0])
    assert math.isclose(float(shade_dir[4, 0]), 0.5 + 0.4 * s3, rel_tol=1e-5)
    assert math.isclose(float(shade_dir[5, 0]), 0.05, abs_tol=1e-6)  # 0.5 - 0.4*sqrt(3) < 0 → 0.05 kırpma


def test_tanh_clamp_and_normal_offset_application():
    """Tanh sıkıştırma sınırları (3 mm yüz, 4 mm burun) ve normal boyunca köşe kaydırma testi."""
    d_raw = torch.tensor([0.0, 1e-4, 0.5, -0.5, 0.5, 0.5], dtype=torch.float32, requires_grad=True)
    weights = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 0.0], dtype=torch.float32)
    max_m = torch.tensor([0.003, 0.003, 0.003, 0.003, 0.004, 0.003], dtype=torch.float32)

    clamped = clamp_normal_offsets(d_raw, weights, max_m)
    clamped_d = clamped.detach()
    assert abs(float(clamped_d[0])) < 1e-9
    # Küçük değerlerde yaklaşık doğrusal (tanh(x) ≈ x)
    assert math.isclose(float(clamped_d[1]), 1e-4, rel_tol=1e-2)
    # Aşırı büyük girdilerde sıkı sınırlar (yüz ≤ 3 mm, burun ≤ 4 mm)
    assert 0.00299 < float(clamped_d[2]) <= 0.003 + 1e-7
    assert -0.003 - 1e-7 <= float(clamped_d[3]) < -0.00299
    assert 0.00399 < float(clamped_d[4]) <= 0.004 + 1e-7
    # Ağırlığı 0 olan köşe hiç kıpırdamaz
    assert float(clamped_d[5]) == 0.0

    # Normal boyunca uygulama ve gradyan akışı
    verts = torch.zeros(6, 3, dtype=torch.float32)
    normals = torch.tensor(
        [
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.6, 0.8, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    verts_new, d_out = apply_normal_offsets(verts, normals, d_raw, weights, max_m)
    assert torch.allclose(verts_new - verts, d_out[:, None] * normals, atol=1e-7)
    assert torch.allclose(verts_new[5], verts[5], atol=1e-9)

    loss = verts_new.sum()
    loss.backward()
    assert d_raw.grad is not None and torch.isfinite(d_raw.grad).all()
    assert float(d_raw.grad[1]) > 0.5   # aktif + doğrusal bölgede güçlü gradyan
    assert float(d_raw.grad[5]) == 0.0  # maske dışı köşede sıfır gradyan

    # max_offset_m = 0 kenar durumu NaN üretmemeli
    z_out = clamp_normal_offsets(torch.tensor([0.01, -0.01]), torch.ones(2), 0.0)
    assert torch.isfinite(z_out).all() and torch.allclose(z_out, torch.zeros(2))


def test_compute_offset_weights_regions_and_smooth_ramp(monkeypatch):
    import nose3d.photometric as _pm
    monkeypatch.setattr(_pm, 'PROTECT_NOSE_LIPS', False)
    """Yüz/burun/alın aktif, göz küresi/iç dudak/boyun/kulak/saçlı deri 0 ve sınırda yumuşak geçiş."""
    v, f, _ = _uv_ellipsoid(n_lat=24, n_lon=36)
    masks = {
        "face": np.nonzero((v[:, 2] > 0.0) & (v[:, 1] > -0.065) & (v[:, 1] < 0.045))[0],
        "forehead": np.nonzero((v[:, 2] > 0.01) & (v[:, 1] >= 0.045) & (v[:, 1] < 0.075))[0],
        "nose": np.nonzero((v[:, 2] > 0.080) & (np.abs(v[:, 0]) < 0.018) & (np.abs(v[:, 1]) < 0.020))[0],
        "left_eyeball": np.nonzero((v[:, 2] > 0.065) & (v[:, 0] > 0.022) & (v[:, 0] < 0.038)
                                   & (v[:, 1] > 0.015) & (v[:, 1] < 0.032))[0],
        "lips_inner": np.nonzero((v[:, 2] > 0.075) & (np.abs(v[:, 0]) < 0.018)
                                 & (v[:, 1] > -0.040) & (v[:, 1] < -0.025))[0],
        "neck": np.nonzero(v[:, 1] <= -0.065)[0],
        "scalp": np.nonzero((v[:, 1] >= 0.075) | (v[:, 2] <= -0.02))[0],
    }
    w, max_m = compute_offset_weights(len(v), f, masks, falloff_hops=4, face_max_mm=3.0, nose_max_mm=4.0)
    assert w.shape == (len(v),) and max_m.shape == (len(v),)
    assert (w >= 0.0).all() and (w <= 1.0).all()

    # Dışlanan bölgeler kesinlikle 0
    for k in ("left_eyeball", "lips_inner", "neck", "scalp"):
        assert np.all(w[masks[k]] == 0.0), f"{k} sıfır değil"

    # Burun içi tam ağırlık ve 4 mm üst sınır
    # Kaba sentetik elipsoitte bazı burun noktaları iç dudağa 4 adımdan yakın → geçişte kalabilir
    assert np.median(w[masks["nose"]]) > 0.99 and np.all(w[masks["nose"]] > 0.3)
    assert np.allclose(max_m[masks["nose"]], 0.004, atol=1e-6)

    # Sınır geçişinde ara ağırlıklar (0 < w < 1) bulunmalı
    mid = (w > 0.01) & (w < 0.99)
    assert mid.sum() > 20

    # Burundan uzak köşelerde 3 mm sınır
    far_from_nose = masks["neck"]
    assert np.allclose(max_m[far_from_nose], 0.003, atol=1e-6)


def test_project_to_clip_matches_pixel_center_convention():
    """project_to_clip, texture._raster_depth NDC kuralıyla (i ↔ 2(i+0.5)/W − 1) birebir örtüşmeli."""
    H, W = 480, 640
    cam = _make_cam(yaw_deg=15.0, w=W, h=H, z=0.45)
    pts_np = np.array([[0.0, 0.0, 0.09], [0.03, 0.02, 0.07], [-0.02, -0.03, 0.08]], dtype=np.float32)
    uv_ref = project_points(pts_np, cam)

    clip, z = project_to_clip(
        torch.from_numpy(pts_np),
        torch.tensor(cam["R"], dtype=torch.float32),
        torch.tensor(cam["t"], dtype=torch.float32),
        float(cam["f"]),
        float(cam["cx"]),
        float(cam["cy"]),
        H,
        W,
    )
    assert clip.shape == (1, 3, 4)
    ndc_x = (clip[0, :, 0] / clip[0, :, 3]).numpy()
    ndc_y = (clip[0, :, 1] / clip[0, :, 3]).numpy()
    ndc_z = (clip[0, :, 2] / clip[0, :, 3]).numpy()

    exp_x = 2.0 * (uv_ref[:, 0] + 0.5) / W - 1.0
    exp_y = 2.0 * (uv_ref[:, 1] + 0.5) / H - 1.0
    assert np.allclose(ndc_x, exp_x, atol=1e-5)
    assert np.allclose(ndc_y, exp_y, atol=1e-5)
    assert np.all((ndc_z > -1.0) & (ndc_z < 1.0))
    assert np.all(z.numpy() > 0.1)


def test_build_view_skin_mask_erodes_face_skin_and_excludes_eyes():
    """build_view_skin_mask FACE_SKIN'i 3 px daraltmalı ve MediaPipe göz çokgenlerini dışlamalı."""
    H, W = 200, 200
    seg = np.full((H, W), BG, dtype=np.uint8)
    seg[40:160, 40:160] = FACE_SKIN

    # Sahte 478 noktalı lmk: sol göz konturu (80..100, 80..95) içine yerleştirilir
    lmk = np.zeros((478, 2), dtype=np.float32)
    eye_pts = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7]
    for k, idx in enumerate(eye_pts):
        ang = 2.0 * math.pi * k / len(eye_pts)
        lmk[idx] = [90.0 + 10.0 * math.cos(ang), 88.0 + 6.0 * math.sin(ang)]

    view = View(slot="front", image=np.zeros((H, W, 3), dtype=np.uint8), lmk=lmk, seg=seg)
    mask = build_view_skin_mask(view, H, W, erode_px=3)
    assert mask.shape == (H, W)
    # 3 px daraltma: kenar (40, 100) sıfırlanmalı, iç (130, 130) aktif kalmalı
    assert mask[40, 100] == 0.0
    assert mask[42, 100] == 0.0
    assert mask[130, 130] == 1.0
    # Göz merkezi dışlanmış olmalı
    assert mask[88, 90] == 0.0


def test_safety_fallback_returns_input_when_no_usable_views_or_bad_inputs():
    """Kullanılabilir görünüm yoksa veya hatalı/CPU girdisinde girdi köşeleri aynen ok=False ile dönmeli."""
    v, f, uv = _uv_ellipsoid(n_lat=12, n_lon=16)
    v_orig = v.copy()
    cam = {"front": _make_cam(0.0, 128, 128)}
    masks = {"face": np.arange(len(v), dtype=np.int64)}
    emb = _make_embedding_for_verts(f, np.arange(8, dtype=np.int64))

    required_keys = {
        "ok", "reason", "seconds", "iters", "stage_a_iters", "stage_b_iters",
        "views_used", "L_A", "L_B",
        "photo_loss_before", "photo_loss_after",
        "lmk_err_before", "lmk_err_after",
        "max_offset_mm", "mean_abs_offset_mm",
    }

    # 1) Boş görünüm listesi
    out, info = refine_photometric(v, f, uv, [], cam, masks, emb, device=torch.device("cpu"), iters=20, log=None)
    assert required_keys.issubset(info.keys())
    assert info["ok"] is False
    assert info["views_used"] == 0
    assert info["reason"] != ""
    assert np.array_equal(out, v_orig)
    assert out is not v  # girdi kopyalanarak korunmalı

    # 2) Kamerası eşleşmeyen ve ne lmk ne seg içeren görünüm
    bad_view = View(slot="unknown", image=np.zeros((128, 128, 3), dtype=np.uint8), lmk=None, seg=None)
    no_sig_view = View(slot="front", image=np.zeros((128, 128, 3), dtype=np.uint8), lmk=None, seg=None)
    out2, info2 = refine_photometric(v, f, uv, [bad_view, no_sig_view], cam, masks, emb, device="cpu", iters=20, log=None)
    assert info2["ok"] is False
    assert info2["views_used"] == 0
    assert np.array_equal(out2, v_orig)

    # 3) Geçerli görünüm ama CPU cihazı → güvenli geri dönüş (asla istisna yok)
    good_view = View(
        slot="front",
        image=np.full((128, 128, 3), 140, dtype=np.uint8),
        lmk=np.zeros((8, 2), dtype=np.float32),
        seg=np.full((128, 128), FACE_SKIN, dtype=np.uint8),
    )
    out3, info3 = refine_photometric(v, f, uv, [good_view], cam, masks, emb, device="cpu", iters=20, log=None)
    assert info3["ok"] is False
    assert "CUDA" in info3["reason"] or "nvdiffrast" in info3["reason"]
    assert np.array_equal(out3, v_orig)

    # 4) UV=None veya NaN köşeler → istisna atmadan girdi döner
    out4, info4 = refine_photometric(v, f, None, [good_view], cam, masks, emb, device="cpu", iters=20, log=None)
    assert info4["ok"] is False and np.array_equal(out4, v_orig)

    v_nan = v.copy()
    v_nan[0, 0] = np.nan
    out5, info5 = refine_photometric(v_nan, f, uv, [good_view], cam, masks, emb, device="cpu", iters=20, log=None)
    assert info5["ok"] is False and np.isnan(out5[0, 0])


def test_albedo_lowfreq_regularization_suppresses_shading_blobs():
    """Düşük frekanslı albedo ızgarası (≤64) için TV + 2B Laplacian + önsel düzenlileştirme doğrulaması."""
    assert 16 <= ALBEDO_SIZE <= 64
    S = ALBEDO_SIZE
    prior = torch.full((1, S, S, 3), 0.60, dtype=torch.float32)
    valid = torch.zeros((1, S, S, 1), dtype=torch.float32)
    valid[:, 4:S - 4, 4:S - 4, :] = 1.0

    # 1) Önsel ile birebir aynı sabit albedo → tüm cezalar 0
    tv0, lap0, pr0 = albedo_regularization_terms(prior.clone(), prior, valid)
    assert float(tv0) == 0.0 and float(lap0) == 0.0 and float(pr0) == 0.0

    # 2) Düzgün doğrusal renk geçişi → Laplacian = 0, TV küçük ama > 0
    xs = torch.linspace(-0.04, 0.04, S, dtype=torch.float32).view(1, 1, S, 1).expand(1, S, S, 3)
    alb_lin = prior + xs
    tv_lin, lap_lin, pr_lin = albedo_regularization_terms(alb_lin, prior, valid)
    assert float(lap_lin) < 1e-10
    assert float(tv_lin) > 0.0 and float(pr_lin) > 0.0

    # 3) Yerel gölgeleme tümseği (burun vurgusu taklidi) → güçlü 2B Laplacian ve TV cezası + sonlu gradyan
    alb_blob = prior.clone().requires_grad_(True)
    yy, xx = torch.meshgrid(torch.arange(S, dtype=torch.float32), torch.arange(S, dtype=torch.float32), indexing="ij")
    bump = 0.12 * torch.exp(-0.5 * ((yy - S / 2.0) ** 2 + (xx - S / 2.0) ** 2) / (1.5 ** 2))
    alb_with_bump = alb_blob + bump.view(1, S, S, 1)
    tv_b, lap_b, pr_b = albedo_regularization_terms(alb_with_bump, prior, valid)
    assert float(lap_b.detach()) > 1e-5
    assert W_ALB_LAP * float(lap_b.detach()) > 5e-3  # Yerel gölge tümseği ağırlıklı kayıpta güçlü biçimde cezalandırılmalı
    assert W_ALB_TV * float(tv_b.detach()) > 0.0
    (tv_b + lap_b + pr_b).backward()
    assert alb_blob.grad is not None and torch.isfinite(alb_blob.grad).all()
    # Merkez texel'deki pozitif tümseği aşağı çeken pozitif gradyan oluşmalı
    assert float(alb_blob.grad[0, S // 2, S // 2, 0]) > 0.0

    # 4) Geçersiz UV maskesi dışındaki bozulma kaybı etkilememeli
    alb_edge_noise = prior.clone()
    alb_edge_noise[:, :3, :3, :] = 0.95
    tv_e, lap_e, pr_e = albedo_regularization_terms(alb_edge_noise, prior, valid)
    assert float(tv_e) == 0.0 and float(lap_e) == 0.0 and float(pr_e) == 0.0


def test_split_stage_iters_and_profile_view_weights():
    """Aşama A/B adım bölüşümü (200 → 60+140) ve profil görünümlerinin daima 0.5× ağırlık alması."""
    assert split_stage_iters(200) == (60, 140)
    assert split_stage_iters(120) == (36, 84)
    for n in (2, 5, 10, 50, 200, 300):
        na, nb = split_stage_iters(n)
        assert na >= 1 and nb >= 1 and na + nb == n
    assert split_stage_iters(1) == (1, 1)

    H, W = 64, 64
    img = np.full((H, W, 3), 128, dtype=np.uint8)
    seg = np.full((H, W), FACE_SKIN, dtype=np.uint8)
    lmk = np.zeros((10, 2), dtype=np.float32)

    views = [
        View(slot="front", image=img, lmk=lmk, seg=seg, weight=1.0),
        View(slot="right45", image=img, lmk=lmk, seg=seg, weight=1.0),
        # Profil görünümü: landmark yok (yalnız seg) → 0.5×
        View(slot="right90", image=img, lmk=None, seg=seg, weight=1.0),
        # Profil görünümü: MediaPipe tesadüfen landmark bulmuş olsa bile slot profil → yine 0.5×
        View(slot="left90", image=img, lmk=lmk, seg=seg, weight=1.0),
    ]
    cams = {
        "front": _make_cam(0.0, W, H),
        "right45": _make_cam(45.0, W, H),
        "right90": _make_cam(90.0, W, H),
        "left90": _make_cam(-90.0, W, H),
    }
    chosen = _select_views(views, cams)
    w_by_slot = {v.slot: pw for v, _, pw, _ in chosen}
    assert math.isclose(w_by_slot["front"], 1.0, rel_tol=1e-6)
    assert math.isclose(w_by_slot["right45"], 1.0, rel_tol=1e-6)
    assert math.isclose(w_by_slot["right90"], 0.5, rel_tol=1e-6)
    assert math.isclose(w_by_slot["left90"], 0.5, rel_tol=1e-6)


def test_decide_acceptance_photometric_and_landmark_gates():
    """Adil L_A/L_B kabul kapısı: 'photometric' ve 'landmark' kabul kuralları ile tüm red sınırları."""
    # 1) Fotometrik kabul: L_B ≤ L_A·0.98 ve landmark artışı ≤ 0.2 px
    ok, reason = decide_acceptance(0.0400, 0.0392, 4.00, 4.20)
    assert ok is True and reason == "photometric"

    # 2) Fotometrik iyileşme var ama landmark artışı > 0.2 px → red
    ok, reason = decide_acceptance(0.0400, 0.0350, 4.00, 4.25)
    assert ok is False and "landmark" in reason

    # 3) Ayrı 'landmark' kabulü: lmk ≥ 0.3 px iyileşir ve L_B ≤ L_A·1.01 (fotometrik zarar yok)
    ok, reason = decide_acceptance(0.0400, 0.0404, 4.30, 4.00)
    assert ok is True and reason == "landmark"

    # 4) Gerçek veri benzeri durum: lmk 0.52 px iyileşir, L_B hafifçe iyi (-%1 < %2) → 'landmark' kabul
    ok, reason = decide_acceptance(0.0400, 0.0396, 4.28, 3.76)
    assert ok is True and reason == "landmark"

    # 5) Landmark ≥ 0.3 px iyileşse bile fotometrik kayıp > %1 kötüleşirse → red
    ok, reason = decide_acceptance(0.0400, 0.0408, 4.30, 3.75)
    assert ok is False and "fotometrik" in reason

    # 6) Ne %2 fotometrik iyileşme ne 0.3 px landmark iyileşmesi var → red
    ok, reason = decide_acceptance(0.0400, 0.0396, 4.00, 3.80)
    assert ok is False and reason != ""

    # 7) Landmark'sız durum: yalnız L_B ≤ L_A·0.98 ile kabul
    ok_nolmk, reason_nolmk = decide_acceptance(0.0500, 0.0485, None, None)
    assert ok_nolmk is True and reason_nolmk == "photometric"
    bad_nolmk, _ = decide_acceptance(0.0500, 0.0495, None, None)
    assert bad_nolmk is False

    # 8) NaN / sıfır taban kaybı → güvenli red
    assert decide_acceptance(float("nan"), 0.03, 4.0, 3.5)[0] is False
    assert decide_acceptance(0.04, float("inf"), 4.0, 3.5)[0] is False
    assert decide_acceptance(0.0, 0.0, 4.0, 3.5)[0] is False
    assert decide_acceptance(0.04, 0.03, 4.0, float("nan"))[0] is False


# ---------------------------------------------------------------- uçtan uca GPU / nvdiffrast testi

@pytest.mark.xfail(reason="Tümsek burun bölgesinde; 3b39698'den beri burun/dudak fotometrik ofsetten bilerek korunuyor "
                          "(burun sırtı çöküyordu). Test tümseği burun dışına taşınınca yeniden açılmalı.", strict=False)
def test_refine_photometric_recovers_synthetic_bump():
    """Sentetik elipsoid yüz üzerindeki 3 mm tümseği gölgeli render'lardan geri kazanma (hata > %30 düşmeli)."""
    dr = pytest.importorskip("nvdiffrast.torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA kullanılamıyor")

    dev = torch.device("cuda")
    W, H = 256, 256
    verts_base, faces, uv = _uv_ellipsoid(n_lat=32, n_lon=48)
    n_verts = len(verts_base)

    # Taban köşe normalleri
    V_base_t = torch.as_tensor(verts_base, dtype=torch.float32, device=dev)
    F_t = torch.as_tensor(faces, dtype=torch.long, device=dev)
    N_base = compute_vertex_normals(V_base_t, F_t).cpu().numpy()

    # Maskeler: ön yüz + merkezde burun bölgesi; boyun/saçlı deri sabit
    face_idx = np.nonzero((verts_base[:, 2] > 0.005) & (np.abs(verts_base[:, 1]) < 0.075))[0]
    nose_idx = np.nonzero(
        (verts_base[:, 2] > 0.070) & (np.abs(verts_base[:, 0]) < 0.032) & (np.abs(verts_base[:, 1] - 0.005) < 0.032)
    )[0]
    scalp_idx = np.nonzero((verts_base[:, 1] >= 0.075) | (verts_base[:, 2] <= -0.015))[0]
    neck_idx = np.nonzero(verts_base[:, 1] <= -0.075)[0]
    masks = {
        "face": face_idx,
        "nose": nose_idx,
        "scalp": scalp_idx,
        "neck": neck_idx,
    }

    # Gerçek (ground-truth) tümsek: burun merkezinde 3.0 mm dışa doğru Gauss kabarıklığı
    center = np.array([0.0, 0.005, 0.090], dtype=np.float32)
    dist2 = np.sum((verts_base - center[None]) ** 2, axis=1)
    true_offset = (0.0030 * np.exp(-0.5 * dist2 / (0.018 ** 2))).astype(np.float32)
    true_offset[verts_base[:, 2] < 0.04] = 0.0
    verts_gt = (verts_base + true_offset[:, None] * N_base).astype(np.float32)

    # Landmark'lar tümseğin dışındaki yüz çevresinde (yalnız gölgeleme tümseği görebilsin)
    ring_cand = np.nonzero(
        (verts_base[:, 2] > 0.030)
        & (np.abs(verts_base[:, 1]) < 0.062)
        & (true_offset < 5e-5)
    )[0]
    step = max(1, len(ring_cand) // 24)
    lmk_vids = ring_cand[::step][:24]
    emb = _make_embedding_for_verts(faces, lmk_vids)

    # 3 görünüm için farklı yönlü + ortam SH aydınlatması (kafa oda ışığına göre dönerken gerçekçi)
    sh_list = []
    light_specs = [
        ([0.52, 0.50, 0.48], 0.32, 0.22, 0.30),   # ön: üst-sağdan ana ışık
        ([0.50, 0.49, 0.48], 0.28, 0.25, -0.32),  # sağ çapraz: üst-soldan ana ışık
        ([0.51, 0.50, 0.47], -0.22, 0.30, 0.26),  # sol çapraz: alt/yan dolgu
    ]
    for amb, cy_l, cz_l, cx_l in light_specs:
        sh_v = torch.zeros((9, 3), dtype=torch.float32, device=dev)
        sh_v[0] = torch.tensor(amb, device=dev)
        sh_v[1] = cy_l
        sh_v[2] = cz_l
        sh_v[3] = cx_l
        sh_list.append(sh_v)

    skin_albedo = torch.tensor([0.74, 0.56, 0.47], dtype=torch.float32, device=dev).view(1, 1, 1, 3)

    # Gerçek tümsekli mesh'i nvdiffrast ile render ederek hedef fotoğrafları üret
    ctx = dr.RasterizeCudaContext()
    V_gt_t = torch.as_tensor(verts_gt, dtype=torch.float32, device=dev)
    N_gt_t = compute_vertex_normals(V_gt_t, F_t)
    tri_t = torch.as_tensor(faces, dtype=torch.int32, device=dev).contiguous()

    views, cameras = [], {}
    for (slot, yaw), sh_v in zip((("front", 0.0), ("right45", 35.0), ("left45", -35.0)), sh_list):
        cam = _make_cam(yaw, w=W, h=H, z=0.42)
        cameras[slot] = cam
        with torch.no_grad():
            clip, _ = project_to_clip(
                V_gt_t,
                torch.tensor(cam["R"], dtype=torch.float32, device=dev),
                torch.tensor(cam["t"], dtype=torch.float32, device=dev),
                float(cam["f"]),
                float(cam["cx"]),
                float(cam["cy"]),
                H,
                W,
            )
            rast, _ = dr.rasterize(ctx, clip, tri_t, resolution=[H, W])
            cover = rast[0, ..., 3] > 0
            n_pix, _ = dr.interpolate(N_gt_t[None].contiguous(), rast, tri_t)
            dummy_n = torch.zeros_like(n_pix)
            dummy_n[..., 2] = 1.0
            n_safe = torch.where(cover[None, ..., None], n_pix, dummy_n)
            shade = sh_shading(n_safe, sh_v)
            rgb = (skin_albedo * shade).clamp(0.0, 1.0)
            rgb = torch.where(cover[None, ..., None], rgb, torch.zeros_like(rgb)).contiguous()
            rgb_aa = dr.antialias(rgb, rast, clip, tri_t)
            img_u8 = (rgb_aa[0].clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)
            seg = np.where(cover.cpu().numpy(), FACE_SKIN, BG).astype(np.uint8)
        lmk_2d = project_points(verts_gt[lmk_vids], cam).astype(np.float32)
        views.append(View(slot=slot, image=img_u8, lmk=lmk_2d, yaw=yaw, seg=seg))

    verts_out, info = refine_photometric(
        verts_base,
        faces,
        uv,
        views,
        cameras,
        masks,
        emb,
        device=dev,
        iters=120,
        log=lambda *a, **k: None,
    )

    assert info["ok"] is True, f"photometric başarısız: {info}"
    assert info["reason"] == "photometric"
    assert info["views_used"] == 3
    assert info["stage_a_iters"] > 0 and info["stage_b_iters"] > 0
    assert info["L_A"] == info["photo_loss_before"]
    assert info["L_B"] == info["photo_loss_after"]
    assert info["L_B"] < info["L_A"] * 0.95
    assert info["lmk_err_before"] is not None and info["lmk_err_after"] is not None
    assert info["lmk_err_after"] - info["lmk_err_before"] <= 0.2
    assert info["max_offset_mm"] <= 4.05

    # Tümsek bölgesinde 3B şekil hatası > %30 düşmeli
    bump_mask = true_offset > 0.0005
    assert bump_mask.sum() >= 10
    err_before = float(np.sqrt(np.mean(np.sum((verts_base[bump_mask] - verts_gt[bump_mask]) ** 2, axis=1))))
    err_after = float(np.sqrt(np.mean(np.sum((verts_out[bump_mask] - verts_gt[bump_mask]) ** 2, axis=1))))
    drop = 1.0 - err_after / max(err_before, 1e-9)
    assert drop > 0.30, f"Tümsek geri kazanımı yetersiz: {drop * 100:.1f}% (öncesi={err_before*1000:.2f} mm, sonrası={err_after*1000:.2f} mm)"

    # Maske dışı sabit bölgeler (saçlı deri, boyun) hiç değişmemeli
    frozen = np.unique(np.concatenate([scalp_idx, neck_idx]))
    assert np.allclose(verts_out[frozen], verts_base[frozen], atol=1e-7)


def test_nose_and_lips_protected_from_photometric_offsets():
    """Burun ve dudak şekli profil siluetinden gelir: fotometrik ağırlık orada sıfır olmalı."""
    import nose3d.photometric as _pm
    assert _pm.PROTECT_NOSE_LIPS
    v, f, _ = _uv_ellipsoid(n_lat=24, n_lon=36)
    masks = {
        "face": np.nonzero((v[:, 2] > 0.0) & (v[:, 1] > -0.065) & (v[:, 1] < 0.045))[0],
        "nose": np.nonzero((v[:, 2] > 0.080) & (np.abs(v[:, 0]) < 0.018) & (np.abs(v[:, 1]) < 0.020))[0],
    }
    w, _ = _pm.compute_offset_weights(len(v), f, masks, falloff_hops=4, face_max_mm=3.0, nose_max_mm=4.0)
    assert np.all(w[masks["nose"]] == 0.0)
    assert w[masks["face"]].max() > 0.5
