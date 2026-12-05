"""Doku pişirme testi: sentetik küre + üç tek renkli görünüm (ön kırmızı, sağ yeşil, sol mavi)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nose3d.fit_fast import C_FLIP  # noqa: E402
from nose3d.flame import UVLayout  # noqa: E402
from nose3d.landmarks import View  # noqa: E402
from nose3d.mesh_io import export_glb  # noqa: E402
from nose3d.texture import bake_texture, rasterize_uv  # noqa: E402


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
