"""Doku pişirme testi: sentetik küre + üç tek renkli görünüm (ön kırmızı, sağ yeşil, sol mavi)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nose3d.texture import clean_nostril_blobs, shade_nostril_cavity, winner_take_all_weights  # noqa: E402

try:
    import torch as _torch  # noqa: F401
    from nose3d.fit_fast import C_FLIP  # noqa: E402
    from nose3d.flame import UVLayout  # noqa: E402
    from nose3d.landmarks import View  # noqa: E402
    from nose3d.mesh_io import export_glb  # noqa: E402
    from nose3d.texture import bake_texture, rasterize_uv  # noqa: E402

    _HAS_TORCH = True
except ImportError:  # Mac'te torch yoksa saf NumPy testleri yine de çalışır
    _HAS_TORCH = False

_needs_torch = pytest.mark.skipif(not _HAS_TORCH, reason="torch kurulu değil")


def uv_sphere(n_lat=40, n_lon=64, r=0.09):
    verts, vts = [], []
    for i in range(n_lat + 1):
        th = math.pi * i / n_lat
        for j in range(n_lon + 1):
            ph = 2 * math.pi * j / n_lon
            verts.append([r * math.sin(th) * math.sin(ph), r * math.cos(th), r * math.sin(th) * math.cos(ph)])
            vts.append([j / n_lon, 1 - i / n_lat])
    faces = []
    for i in range(n_lat):
        for j in range(n_lon):
            a = i * (n_lon + 1) + j
            b = a + n_lon + 1
            faces += [[a, b, a + 1], [a + 1, b, b + 1]]
    f = np.array(faces, np.int64)
    return np.array(verts, np.float32), f, UVLayout(np.array(vts, np.float32), f.copy())


def cam(yaw_deg, w, h):
    th = math.radians(-yaw_deg)
    Ry = np.array([[math.cos(th), 0, math.sin(th)], [0, 1, 0], [-math.sin(th), 0, math.cos(th)]])
    return {"R": (C_FLIP @ Ry).tolist(), "t": [0, 0, 0.45], "f": 0.9 * max(w, h), "cx": w / 2, "cy": h / 2}


@_needs_torch
def test_bake_texture_assigns_view_colors(tmp_path):
    v, f, uv = uv_sphere()
    raster = rasterize_uv(uv, size=256, cache_dir=tmp_path)
    assert (raster.face_id >= 0).mean() > 0.9
    w, h = 300, 400
    views, cams = [], {}
    for slot, yaw, color in (("front", 0, (255, 0, 0)), ("right45", 45, (0, 255, 0)), ("left45", -45, (0, 0, 255))):
        img = np.zeros((h, w, 3), np.uint8)
        img[:] = color
        views.append(View(slot=slot, image=img, lmk=np.zeros((478, 2), np.float32), yaw=yaw))
        cams[slot] = cam(yaw, w, h)
    res = bake_texture(v, f, uv, views, cams, raster=raster)
    tex = res.image.astype(np.float32)
    assert tex.shape == (256, 256, 3)

    # Texel normal yönlerine göre bölgeleri seç: ön (z), kişinin sağı (−x), solu (+x), arka (−z)
    valid = raster.face_id >= 0
    tri = f[raster.face_id[valid]]
    P = (v[tri] * raster.bary[valid][..., None]).sum(1)
    n = P / np.linalg.norm(P, axis=1, keepdims=True)
    cols = tex[valid]
    front = cols[n[:, 2] > 0.97].mean(0)
    right = cols[(n[:, 0] < -0.85) & (np.abs(n[:, 1]) < 0.3)].mean(0)
    left = cols[(n[:, 0] > 0.85) & (np.abs(n[:, 1]) < 0.3)].mean(0)
    assert front[0] > 150 and front[0] > 2 * max(front[1], front[2]), front
    # Yan bölgeler ön (kırmızı) rengini değil, kendilerini gören yan görünümün rengini almalı:
    # yaw=+45 kamerası (yeşil) +x yanını, yaw=−45 kamerası (mavi) −x yanını görür.
    assert left[1] > 2 * max(left[0], left[2]), left
    assert right[2] > 2 * max(right[0], right[1]), right
    assert set(res.coverage) == {"front", "right45", "left45"}

    # Dokulu GLB yazılabiliyor
    from PIL import Image

    vmap = export_glb(tmp_path / "t.glb", v, f, uv=uv, texture=Image.fromarray(res.image))
    assert (tmp_path / "t.glb").stat().st_size > 10_000
    assert vmap.max() < len(v)


@_needs_torch
def test_hires_sampling_matches_lowres(tmp_path):
    """Tam çözünürlükten örnekleme, düşük çözünürlükle aynı dokuyu vermeli (renk geçişli görüntü)."""
    import cv2

    v, f, uv = uv_sphere()
    raster = rasterize_uv(uv, size=128, cache_dir=tmp_path)
    w, h = 300, 400
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.stack([xx * 255 / w, yy * 255 / h, np.full_like(xx, 128)], -1).astype(np.uint8)
    out = []
    for hi in (False, True):
        view = View(slot="front", image=img, lmk=np.zeros((478, 2), np.float32), yaw=0)
        if hi:
            view.image_hi = cv2.resize(img, (w * 3, h * 3), interpolation=cv2.INTER_LINEAR)
        res = bake_texture(v, f, uv, [view], {"front": cam(0, w, h)}, raster=raster)
        out.append(res.image.astype(np.float32))
    seen = (raster.face_id >= 0)
    diff = np.abs(out[0] - out[1])[seen].mean()
    assert diff < 4.0, diff


@_needs_torch
def test_hair_detail_adds_texture_to_unseen_scalp(tmp_path):
    """Görünmeyen kafa tepesine fotoğraftaki saç parçasından yüksek frekanslı ayrıntı eklenmeli (düz 'kask' olmasın)."""
    from nose3d.segment import BG, HAIR

    v, f, uv = uv_sphere()
    raster = rasterize_uv(uv, size=256, cache_dir=tmp_path)
    w, h = 300, 400
    rng = np.random.default_rng(0)
    img = np.full((h, w, 3), 120, np.uint8)
    img[:200] = np.clip(60 + rng.normal(0, 40, (200, w, 3)), 0, 255).astype(np.uint8)  # üst yarı: "saç" gürültüsü
    seg = np.full((h, w), BG, np.uint8)
    seg[:200] = HAIR
    view = View(slot="front", image=img, lmk=np.zeros((478, 2), np.float32), yaw=0, seg=seg)
    scalp = np.nonzero(v[:, 1] > 0.05)[0]
    cams = {"front": cam(0, w, h)}
    plain = bake_texture(v, f, uv, [view], cams, raster=raster).image.astype(np.float32)
    rich = bake_texture(v, f, uv, [view], cams, raster=raster, masks={"scalp": scalp}).image.astype(np.float32)
    valid = raster.face_id >= 0
    tri = f[raster.face_id[valid]]
    P = (v[tri] * raster.bary[valid][..., None]).sum(1)
    back_top = (P[:, 1] > 0.07) & (P[:, 2] < -0.02)          # tepe-arka: ön kameradan görünmez
    assert back_top.sum() > 50
    s_plain = plain[valid][back_top].std(0).mean()
    s_rich = rich[valid][back_top].std(0).mean()
    assert s_rich > s_plain + 3.0, (s_plain, s_rich)


@_needs_torch
def test_two_band_blend_rejects_ghost_from_secondary_view():
    """İkincil görünümün taşıdığı koyu leke (hizası kaymış gölge), en iyi görünümle çelişiyorsa dokuya sızmamalı."""
    import torch
    from nose3d.texture import _two_band_blend
    S = 256
    vi_idx = np.argwhere(np.ones((S, S), bool))
    T = len(vi_idx)
    C = torch.full((2, T, 3), 0.6)
    blob = torch.as_tensor(((vi_idx[:, 0] - 128) ** 2 + (vi_idx[:, 1] - 128) ** 2) < 64)
    C[1, blob] = 0.3                         # ikinci görünümde koyu leke
    Wt = torch.stack([torch.full((T,), 0.9), torch.full((T,), 0.6)])
    out, seen = _two_band_blend(C, Wt, vi_idx, S, torch.device("cpu"))
    assert seen.all()
    assert abs(float(out[128, 128].mean()) - 0.6) < 0.04


@_needs_torch
def test_vertex_ao_open_vs_enclosed():
    """Kürenin dışı açık (ao≈1), içe bakan yüzü kapalı (ao≈0) olmalı — burun deliği içi gölgesinin temeli."""
    import trimesh
    from nose3d.texture import vertex_ao
    s = trimesh.creation.icosphere(subdivisions=2, radius=0.01)
    v, f = np.asarray(s.vertices, np.float64), np.asarray(s.faces)
    sel = np.arange(0, len(v), 7)
    ao_out = vertex_ao(v, f, sel)[sel]
    ao_in = vertex_ao(v, f[:, ::-1].copy(), sel)[sel]          # normaller içe → her ışın küreye çarpar
    assert ao_out.min() > 0.95
    assert ao_in.max() < 0.05


@_needs_torch
def test_two_band_blend_low_weights_not_dropped():
    """Yatık bölgede tüm ağırlıklar küçükken (Wt**8 float32 altı) texel'ler atılmamalı, renk korunmalı."""
    import torch
    from nose3d.texture import _two_band_blend
    S = 256
    vi_idx = np.argwhere(np.ones((S, S), bool))
    T = len(vi_idx)
    C = torch.full((2, T, 3), 0.55)
    Wt = torch.stack([torch.full((T,), 0.02), torch.full((T,), 0.01)])
    out, seen = _two_band_blend(C, Wt, vi_idx, S, torch.device("cpu"))
    assert seen.all()
    assert abs(float(out[128, 128].mean()) - 0.55) < 0.02


def test_clean_nostril_blobs_replaces_open_dark_blob_keeps_low_ao_nostril():
    """Sentetik burun tabanı yamasında: açık yüzeydeki yanlış koyu leke ten rengine döner,
    düşük AO geometrik delik koyu kalır; burun ucu üstü / dik yüzey dokunulmaz."""
    H, W = 96, 96
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    # Hafif aydınlatma gradyanlı sentetik ten rengi
    skin = np.zeros((H, W, 3), np.float32)
    grad = 0.08 * (xx / W - 0.5)
    skin[..., 0] = 0.72 + grad
    skin[..., 1] = 0.54 + grad * 0.8
    skin[..., 2] = 0.44 + grad * 0.7

    tex = skin.copy()
    nose_mask = np.ones((H, W), np.float32)
    # Üst şerit (y < 20): burun ucu üstü ve öne bakan yüzey → dokunulmamalı
    tip_y = 0.0
    ny_grid = np.full((H, W), -0.65, np.float32)
    ny_grid[:20, :] = 0.15
    y_grid = np.full((H, W), -0.012, np.float32)
    y_grid[:20, :] = 0.010

    ao_grid = np.full((H, W), 0.92, np.float32)

    # 1) Fotoğraf kaynaklı yanlış konumlu koyu delik lekesi (açık yüzey, yüksek AO)
    false_blob = ((yy - 56) ** 2 + (xx - 28) ** 2) <= 7 ** 2
    tex[false_blob] = np.array([0.08, 0.05, 0.05], np.float32)

    # 2) Gerçek geometrik burun deliği (düşük AO = 0.30) → koyu kalmalı
    true_nostril = ((yy - 56) ** 2 + (xx - 68) ** 2) <= 7 ** 2
    tex[true_nostril] = np.array([0.09, 0.06, 0.05], np.float32)
    ao_grid[true_nostril] = 0.30

    # 3) Burun ucu üstünde koyu ben / gölge (burun tabanı dışı) → dokunulmamalı
    upper_spot = ((yy - 10) ** 2 + (xx - 48) ** 2) <= 4 ** 2
    tex[upper_spot] = np.array([0.10, 0.08, 0.07], np.float32)

    out = clean_nostril_blobs(tex, nose_mask, ny_grid, y_grid, ao_grid, tip_y)
    assert out.shape == tex.shape and out.dtype == np.float32

    # Yanlış koyu lekenin merkezi yerel ten rengine yakınlaşmış olmalı
    assert np.allclose(out[56, 28], skin[56, 28], atol=0.04), (out[56, 28], skin[56, 28])
    # Gerçek düşük AO burun deliği koyu kalmalı
    assert np.allclose(out[56, 68], tex[56, 68], atol=1e-4), (out[56, 68], tex[56, 68])
    # Burun ucu üstündeki koyu nokta hiç değişmemeli
    assert np.allclose(out[upper_spot], tex[upper_spot], atol=1e-5)
    # Normal açık ten (lekelerden uzak) değişmemeli
    assert np.allclose(out[82, 48], skin[82, 48], atol=1e-4)
    # Yumuşak geçiş kontrolü: değiştirilen bölgede ani renk sıçraması olmamalı
    patch_diff = np.abs(np.diff(out[56, 15:42, 0]))
    assert float(patch_diff.max()) < 0.06, float(patch_diff.max())


def test_clean_nostril_blobs_noop_when_no_dark_blobs():
    """Koyu leke olmayan burun tabanında doku değişmeden dönmeli."""
    H, W = 48, 48
    tex = np.full((H, W, 3), [0.70, 0.52, 0.42], np.float32)
    nose_mask = np.ones((H, W), np.float32)
    ny_grid = np.full((H, W), -0.6, np.float32)
    y_grid = np.full((H, W), -0.01, np.float32)
    ao_grid = np.full((H, W), 0.9, np.float32)
    out = clean_nostril_blobs(tex, nose_mask, ny_grid, y_grid, ao_grid, tip_y=0.0)
    assert np.allclose(out, tex, atol=1e-6)


def test_winner_take_all_weights_prefers_highest_cos_and_soft_boundary():
    """Kulak bölgesinde en yüksek cos (profil) görünümü kazanmalı, görünüm sınırında ~3 texel
    yumuşak geçiş olmalı, bölge dışında özgün ağırlıklar korunmalı."""
    H, W = 48, 64
    weights = np.zeros((3, H, W), np.float32)
    # Görünüm 1 ham ağırlıkta daha yüksek olsa bile, cos skoru yüksek olan (profil) görünüm 0 kazanmalı
    weights[0] = 0.45
    weights[1] = 0.65
    weights[2] = 0.30

    cos_scores = np.zeros((3, H, W), np.float32)
    cos_scores[0, :, :32] = 0.92   # sol yarı: görünüm 0 (profil) en yüksek cos
    cos_scores[0, :, 32:] = 0.60
    cos_scores[1, :, :32] = 0.65
    cos_scores[1, :, 32:] = 0.90   # sağ yarı: görünüm 1 en yüksek cos
    cos_scores[2, :, :] = 0.55

    ear_mask = np.zeros((H, W), bool)
    ear_mask[10:38, 8:56] = True

    out = winner_take_all_weights(weights, ear_mask, scores=cos_scores, transition_px=3.0)
    assert out.shape == weights.shape and out.dtype == np.float32

    # Kulak sol içi (sınırdan uzak): yalnızca görünüm 0 (en yüksek cos) baskın, diğerleri tam 0
    assert out[0, 24, 18] > 0.40
    assert out[1, 24, 18] == 0.0
    assert out[2, 24, 18] == 0.0

    # Kulak sağ içi (sınırdan uzak): yalnızca görünüm 1 baskın, diğerleri tam 0
    assert out[1, 24, 46] > 0.60
    assert out[0, 24, 46] == 0.0
    assert out[2, 24, 46] == 0.0

    # Görünüm sınırında (x=31..32) ~3 texel yumuşak ve tekdüze (monoton) geçiş
    row0 = out[0, 24, 28:36] / np.maximum(out[:, 24, 28:36].sum(axis=0), 1e-8)
    assert 0.25 < row0[3] < 0.75 or 0.25 < row0[4] < 0.75, row0
    assert np.all(np.diff(row0) <= 1e-5), row0        # soldan sağa azalan yumuşak geçiş
    assert row0[0] > 0.90 and row0[-1] < 0.10, row0

    # Kulak bölgesi dışında özgün ağırlıklar aynen korunmalı
    assert np.allclose(out[:, 2, 2], weights[:, 2, 2], atol=1e-6)


def test_winner_take_all_weights_respects_seg_zero_mask():
    """Segmentasyon ten kuralıyla elenen (weight=0) görünüm yüksek cos'a sahip olsa bile
    kulakta kazanamamalı ve sınır boyunca seg-dışı piksellere sızmamalı."""
    H, W = 32, 48
    weights = np.zeros((2, H, W), np.float32)
    weights[0, :, :24] = 0.70   # görünüm 0 yalnız sol yarıda ten; sağ yarıda seg=saç/arka plan → 0
    weights[1, :, :] = 0.50     # görünüm 1 her yerde ten

    cos_scores = np.zeros((2, H, W), np.float32)
    cos_scores[0] = 0.95        # görünüm 0 her yerde daha yüksek cos'a sahip
    cos_scores[1] = 0.75

    ear_mask = np.ones((H, W), bool)
    out = winner_take_all_weights(weights, ear_mask, scores=cos_scores, transition_px=3.0)

    # Sağ yarıda görünüm 0'ın ağırlığı (sınırın hemen yanı dahil) kesinlikle 0 kalmalı
    assert np.all(out[0, :, 24:] == 0.0)
    # Sağ yarıda geçerli olan görünüm 1 kazanmalı
    assert np.all(out[1, :, 26:] > 0.45)
    # Sol yarıda (sınırdan uzak) yüksek cos'lu görünüm 0 kazanmalı
    assert out[0, 16, 10] > 0.65 and out[1, 16, 10] == 0.0


@_needs_torch
def test_bake_texture_ear_wta_prefers_profile_and_skin_seg(tmp_path):
    """Kulak bölgesinde profil görünümü (yüksek cos) tek baskın görünüm olmalı;
    profilde seg ten-dışıysa (ör. saç) diğer ten gören görünüm devreye girmeli."""
    v, f, uv = uv_sphere()
    raster = rasterize_uv(uv, size=128, cache_dir=tmp_path)
    w, h = 240, 320

    # +x tarafını kulak maskesi olarak işaretle (yaw=+90 profil kamerası buraya dik bakar)
    ear_verts = np.nonzero((v[:, 0] > 0.07) & (np.abs(v[:, 1]) < 0.03) & (np.abs(v[:, 2]) < 0.03))[0]
    assert len(ear_verts) > 10

    img_45 = np.full((h, w, 3), (220, 40, 40), np.uint8)     # kırmızımsı (45°)
    img_90 = np.full((h, w, 3), (40, 210, 40), np.uint8)     # yeşil (90° profil)
    seg_skin = np.full((h, w), 3, np.uint8)                  # sınıf 3 = yüz/kulak teni

    views = [
        View(slot="right45", image=img_45, lmk=np.zeros((478, 2), np.float32), yaw=45, seg=seg_skin),
        View(slot="right90", image=img_90, lmk=np.zeros((478, 2), np.float32), yaw=90, seg=seg_skin),
    ]
    cams = {"right45": cam(45, w, h), "right90": cam(90, w, h)}
    res = bake_texture(v, f, uv, views, cams, raster=raster, masks={"left_ear": ear_verts})

    valid = raster.face_id >= 0
    tri = f[raster.face_id[valid]]
    P = (v[tri] * raster.bary[valid][..., None]).sum(1)
    n = P / np.linalg.norm(P, axis=1, keepdims=True)
    ear_center = (n[:, 0] > 0.96) & (np.abs(n[:, 1]) < 0.15)
    cols = res.image[valid][ear_center].astype(np.float32).mean(0)
    # Profil (yeşil) baskın olmalı, 45° (kırmızı) hayalet/karışım yapmamalı
    assert cols[1] > 160 and cols[1] > 3.0 * cols[0], cols


def test_shade_nostril_cavity_warm_gradient_rim_skin_vestibule_pinkish():
    """Burun deliği gölgesi: kenar ten kalmalı, vestibül sıcak pembe-ten, en derin merkez 0.25–0.35 parlaklıkta sıcak kahve."""
    H, W = 96, 96
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.hypot(yy - 48.0, xx - 48.0)
    # 0 (dış/rim, r >= 18) → 1 (en derin merkez, r <= 5)
    cw = np.clip((18.0 - r) / 13.0, 0.0, 1.0).astype(np.float32)

    for skin in (np.array([0.68, 0.48, 0.39], np.float32), np.array([0.46, 0.31, 0.24], np.float32)):
        skin_l = float(0.2126 * skin[0] + 0.7152 * skin[1] + 0.0722 * skin[2])
        # Hem açık ten hem de fotoğraftan kapkara gelmiş delik içi üzerinde doğrula
        for base_inner in (skin, np.array([0.04, 0.02, 0.02], np.float32)):
            tex = np.broadcast_to(skin[None, None, :], (H, W, 3)).copy()
            tex[r <= 6.0] = base_inner
            out = shade_nostril_cavity(tex, cw, skin, blur_sigma=1.5)
            # 1) Kenar (r >= 22) tamamen ten kalmalı
            assert np.allclose(out[48, 72], skin, atol=1e-4)
            # 2) Vestibül (r ≈ 14, cw ≈ 0.30): sıcak pembe/gölgeli ten (0.55..0.90 × L_skin, R > G > B)
            vest = out[48, 62]
            vest_l = float(0.2126 * vest[0] + 0.7152 * vest[1] + 0.0722 * vest[2])
            assert 0.50 <= vest_l / skin_l <= 0.92, (vest, vest_l / skin_l)
            assert vest[0] > vest[1] > vest[2], vest
            # 3) En derin merkez (r = 0): kapkara değil, 0.25–0.35 × L_skin sıcak kırmızımsı-kahve
            deep = out[48, 48]
            deep_l = float(0.2126 * deep[0] + 0.7152 * deep[1] + 0.0722 * deep[2])
            assert 0.23 <= deep_l / skin_l <= 0.36, (deep, deep_l / skin_l)
            assert deep[0] > deep[1] > deep[2], deep


@_needs_torch
def test_bake_texture_ear_halo_blocks_pink_ear_bleed_on_hairy_scalp(tmp_path):
    """Saçlı kafada kulak çevresindeki (arka/üst) kafa derisine taşan pembe kulak teni boyanmamalı, saç dolmalı."""
    from nose3d.segment import FACE_SKIN, HAIR

    v, f, uv = uv_sphere()
    raster = rasterize_uv(uv, size=256, cache_dir=tmp_path)
    w, h = 240, 320

    # +x yanını kulak, arkasındaki/üstündeki bölgeyi saçlı kafa derisi olarak işaretle
    ear_verts = np.nonzero((v[:, 0] > 0.07) & (np.abs(v[:, 1]) < 0.025) & (np.abs(v[:, 2]) < 0.025))[0]
    scalp_verts = np.nonzero((v[:, 0] > 0.0) & ((v[:, 1] > -0.02) | (v[:, 2] < -0.01)))[0]
    scalp_verts = np.setdiff1d(scalp_verts, ear_verts)

    # Profil görüntüsünde kafa saçı koyu kahve (HAIR), ancak gerçek kulak biraz geriye taşıp pembe (FACE_SKIN) düşmüş
    img = np.full((h, w, 3), (45, 38, 32), np.uint8)
    seg = np.full((h, w), HAIR, np.uint8)
    # Gerçek kulak kutusu (kulak u∈[106,134], v∈[143,177]) + arkasına sızan pembe kenar (u∈[134,154])
    img[142:178, 106:154] = (230, 140, 130)
    seg[142:178, 106:154] = FACE_SKIN

    views = [View(slot="left90", image=img, lmk=np.zeros((478, 2), np.float32), yaw=90, seg=seg)]
    cams = {"left90": cam(90, w, h)}
    res = bake_texture(v, f, uv, views, cams, raster=raster, masks={"left_ear": ear_verts, "scalp": scalp_verts})

    valid = raster.face_id >= 0
    tri = f[raster.face_id[valid]]
    P = (v[tri] * raster.bary[valid][..., None]).sum(1)
    # Kulağın hemen arkasındaki kafa derisi (z < -0.025, kulak memesi üstü): pembe (230,140,130) DEĞİL koyu saç olmalı
    behind_ear = (P[:, 0] > 0.06) & (P[:, 1] > -0.014) & (P[:, 1] < 0.020) & (P[:, 2] < -0.024) & (P[:, 2] > -0.044)
    assert behind_ear.sum() > 10
    col_b = res.image[valid][behind_ear].astype(np.float32).mean(0)
    assert col_b[0] < 110, f"Kafa derisine pembe kulak sızdı: {col_b}"


@_needs_torch
def test_bake_texture_eyelash_ghost_suppressed_with_low_weight_front(tmp_path):
    """Burun yan duvarında yüksek ağırlıklı yan görünüm koyu kirpik hayaleti taşısa bile, düşük ağırlıklı temiz ön ten baskın olmalı."""
    v, f, uv = uv_sphere()
    raster = rasterize_uv(uv, size=128, cache_dir=tmp_path)
    w, h = 240, 320

    # Burun sırtı (+z ön üst) maskesi
    nose_verts = np.nonzero((v[:, 2] > 0.05) & (np.abs(v[:, 0]) < 0.035) & (v[:, 1] > -0.03) & (v[:, 1] < 0.045))[0]
    skin_col = (195, 145, 120)
    img_front = np.full((h, w, 3), skin_col, np.uint8)
    img_side = np.full((h, w, 3), skin_col, np.uint8)
    # Yan görünümde burun üst yan duvarına düşen koyu kirpik şeridi (siyah-kahve)
    img_side[90:155, :] = (30, 22, 20)

    v_front = View(slot="front", image=img_front, lmk=np.zeros((478, 2), np.float32), yaw=0, weight=0.45)
    v_side = View(slot="left45", image=img_side, lmk=np.zeros((478, 2), np.float32), yaw=45, weight=1.0)
    cams = {"front": cam(0, w, h), "left45": cam(45, w, h)}
    res = bake_texture(v, f, uv, [v_front, v_side], cams, raster=raster, masks={"nose": nose_verts})

    valid = raster.face_id >= 0
    tri = f[raster.face_id[valid]]
    P = (v[tri] * raster.bary[valid][..., None]).sum(1)
    # Burun sırtı üst yan duvarı (y > tip_y + 0.008)
    bridge_side = (P[:, 2] > 0.065) & (P[:, 0] > 0.012) & (P[:, 0] < 0.030) & (P[:, 1] > 0.014) & (P[:, 1] < 0.036)
    assert bridge_side.sum() > 10
    col = res.image[valid][bridge_side].astype(np.float32).mean(0)
    assert col[0] > 140, f"Kirpik hayaleti bastırılmadı: {col}"
