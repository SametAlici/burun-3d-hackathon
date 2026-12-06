"""Saç hacmi testi: 9 cm yarıçaplı küre, fotoğraflarda 11 cm yarıçaplı saç silueti → beklenen kalınlık ≈ 2 cm."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from nose3d.hair import (  # noqa: E402
    CAP_BACK,
    CAP_TOP,
    _vertex_normals,
    apply_hair,
    estimate_hair,
    export_hair_json,
    silhouette_samples,
)
from nose3d.landmarks import View  # noqa: E402
from nose3d.segment import BG, FACE_SKIN, HAIR  # noqa: E402
from test_texture import cam  # noqa: E402


def icosphere(level=3, r=0.09):
    t = (1 + 5 ** 0.5) / 2
    v = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
         [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]]
    f = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6],
         [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10],
         [8, 6, 7], [9, 8, 1]]
    v = [np.array(p, float) / np.linalg.norm(p) for p in v]
    for _ in range(level):
        cache, nf = {}, []

        def mid(a, b):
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
    return np.array(v) * r, np.array(f, np.int64)


def hair_seg(c, w, h, R_hair, r_skin):
    """Küre merkezinin izdüşümü etrafında: R_hair yarıçaplı saç diski (alt yarısı cilt)."""
    seg = np.full((h, w), BG, np.uint8)
    z = c["t"][2]
    rad = lambda R: c["f"] * R / math.sqrt(z * z - R * R)
    cxy = (int(round(c["cx"])), int(round(c["cy"])))
    cv2.circle(seg, cxy, int(round(rad(R_hair))), int(HAIR), -1)
    # alt yarıda cilt (yüz) — saç yalnız üst yarıda
    lower = np.zeros_like(seg)
    cv2.circle(lower, cxy, int(round(rad(r_skin))), 1, -1)
    rows = np.arange(h)[:, None] > c["cy"]
    seg[(lower == 1) & rows] = FACE_SKIN
    seg[(seg == HAIR) & rows] = BG
    return seg


def test_hair_thickness_from_silhouettes():
    r, R_hair = 0.09, 0.11
    v, f = icosphere(3, r)
    masks = {"scalp": np.nonzero(v[:, 1] > 0.0)[0], "face": np.nonzero(v[:, 1] < -0.02)[0]}
    w, h = 600, 800
    views, cams = [], {}
    for slot, yaw in (("front", 0), ("right90", 90), ("left90", -90), ("right45", 45)):
        c = cam(yaw, w, h)
        views.append(View(slot=slot, image=np.zeros((h, w, 3), np.uint8), seg=hair_seg(c, w, h, R_hair, r)))
        cams[slot] = c
    res = estimate_hair(v, f, views, cams, masks)
    assert res.n_samples > 50
    top = int(np.argmax(v[:, 1]))
    assert 0.015 < res.offsets[top] < 0.025, res.offsets[top]
    # yüz (alt yarı) hiç oynamamalı
    assert np.abs(res.offsets[masks["face"]]).max() < 1e-9
    v2 = apply_hair(v, f, res.offsets)
    assert v2[top, 1] > v[top, 1] + 0.015


def test_hair_default_caps():
    assert CAP_TOP == 0.022
    assert CAP_BACK == 0.012


def _add_back_bun(seg: np.ndarray, c: dict, back_offset_m: float = 0.120, radius_m: float = 0.032,
                  detached_offset_m: float = 0.175) -> np.ndarray:
    """Profil görünümünde kafa arkasına (-z) taşkın topuz + ayrık saç kütlesi ekler."""
    out = seg.copy()
    R, t, f = np.asarray(c["R"]), np.asarray(c["t"]), float(c["f"])
    cx, cy = float(c["cx"]), float(c["cy"])
    for off, rad in ((back_offset_m, radius_m), (detached_offset_m, 0.020)):
        # 3D topuz merkezi: kafa arkası (-z), hafif yukarı (+y)
        p3 = np.array([0.0, 0.02, -off])
        X = p3 @ R.T + t
        u = int(round(f * X[0] / X[2] + cx))
        v = int(round(f * X[1] / X[2] + cy))
        r_px = int(round(f * rad / X[2]))
        cv2.circle(out, (u, v), r_px, int(HAIR), -1)
    return out


def test_hair_bun_rejection():
    """Kafa arkasındaki topuz / ayrık saç kütlesi sıçramaları reddedilmeli ve arkayı şişirmemeli."""
    r, R_hair = 0.09, 0.097  # normal saç kalınlığı ≈ 7 mm (< CAP_BACK = 12 mm)
    v, f = icosphere(3, r)
    masks = {"scalp": np.nonzero(v[:, 1] > 0.0)[0], "face": np.nonzero(v[:, 1] < -0.02)[0]}
    w, h = 600, 800

    clean_views, bun_views, cams = [], [], {}
    for slot, yaw in (("front", 0), ("right90", 90), ("left90", -90), ("right45", 45)):
        c = cam(yaw, w, h)
        base_seg = hair_seg(c, w, h, R_hair, r)
        clean_views.append(View(slot=slot, image=np.zeros((h, w, 3), np.uint8), seg=base_seg))
        seg_bun = _add_back_bun(base_seg, c) if slot in ("right90", "left90") else base_seg
        bun_views.append(View(slot=slot, image=np.zeros((h, w, 3), np.uint8), seg=seg_bun))
        cams[slot] = c

    # 1. Doğrudan silhouette_samples: profildeki topuz sıçraması (~5 cm) elenmeli
    normals = _vertex_normals(v, f)
    cand = np.array(sorted(set(masks["scalp"].tolist()) - set(masks["face"].tolist())), np.int64)
    _, hs_bun = silhouette_samples(v, normals, cand, cams["right90"], bun_views[1].seg)
    assert len(hs_bun) > 10
    assert float(hs_bun.max()) < 0.015, f"Topuz sıçraması elenmedi: max={hs_bun.max():.4f} m"

    # 2. Tam estimate_hair: kafa arkası ofsetleri <= CAP_BACK kalmalı ve temiz temel değere yakın olmalı
    res_clean = estimate_hair(v, f, clean_views, cams, masks)
    res_bun = estimate_hair(v, f, bun_views, cams, masks)

    back = np.nonzero((v[:, 2] < -0.04) & (v[:, 1] > 0.0))[0]
    assert len(back) > 10
    assert float(res_bun.offsets[back].max()) <= CAP_BACK + 1e-6, res_bun.offsets[back].max()
    diff_back = float(np.abs(res_bun.offsets[back] - res_clean.offsets[back]).max())
    assert diff_back < 0.003, f"Topuz kafa arkasını şişirdi: fark={diff_back*1000:.2f} mm"


def test_export_hair_json_and_synthetic_pipeline(tmp_path, monkeypatch):
    """hair.json yardımcısı 0,1 mm yuvarlamalı doğru şema yazar; sentetik pipeline ve app /files servisi uyumludur."""
    offsets = np.array([0.0, -0.00001, 0.01234, -0.00567, float("nan")], dtype=np.float32)
    out_file = tmp_path / "unit" / "hair.json"
    payload = export_hair_json(out_file, offsets)
    loaded = json.loads(out_file.read_text())
    assert loaded == payload
    assert loaded["n_base"] == 5
    assert loaded["offset"] == [0, 0, 0.0123, -0.0057, 0]

    # Sentetik pipeline yolu: hair.json doğru uzunlukta yazılır ve app.py beyaz listesinde sunulur
    import app as app_module
    from nose3d import config, pipeline as pipeline_mod
    from nose3d.flame import FLAME, make_synthetic_arrays
    from test_synthetic import _embedding, _make_views
    import torch

    arr = make_synthetic_arrays(n_verts=600, seed=1)
    flame = FLAME(arr)
    emb = _embedding(arr)
    syn_views, _ = _make_views(arr, flame, emb, torch.zeros(1, 100), noise_px=0.0)
    view_map = {v.slot: v for v in syn_views}

    monkeypatch.setattr("nose3d.landmarks.get_landmarker", lambda: None)
    monkeypatch.setattr("nose3d.segment.get_segmenter", lambda: None)
    eng = pipeline_mod.Engine(arrays=arr, emb=emb, uv=None, masks={})

    dummy_img = np.zeros((1024, 768, 3), np.uint8)
    monkeypatch.setattr(pipeline_mod, "load_image", lambda p, long_side=0: dummy_img)
    monkeypatch.setattr(pipeline_mod, "analyze_set", lambda imgs: ({s: view_map[s] for s in imgs}, []))

    job_id = "abcdef012345"
    monkeypatch.setattr(config, "JOBS_DIR", tmp_path / "jobs")
    job_dir = config.JOBS_DIR / job_id
    inputs = {s: tmp_path / f"{s}.jpg" for s in ("front", "right45", "left45")}
    eng.reconstruct(inputs, job_dir, mode="fast")

    hair_path = job_dir / "hair.json"
    assert hair_path.exists()
    hair_data = json.loads(hair_path.read_text())
    assert hair_data["n_base"] == 600
    assert len(hair_data["offset"]) == 600
    assert app_module.FILES.get("hair.json") == "application/json"

    from fastapi.testclient import TestClient

    client = TestClient(app_module.app)
    resp = client.get(f"/files/{job_id}/hair.json")
    assert resp.status_code == 200
    assert resp.json()["n_base"] == 600
    assert len(resp.json()["offset"]) == 600
