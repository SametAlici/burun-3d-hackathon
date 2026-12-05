"""Gerçek FLAME dosyası ve yüz fotoğrafı olmadan çalışan testler (sentetik model).

Çalıştırma (backend klasöründen):  python -m pytest -q tests
"""
from __future__ import annotations

import io
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nose3d import config  # noqa: E402
from nose3d.fit_fast import C_FLIP, fit_fast, project_points  # noqa: E402
from nose3d.flame import FLAME, LandmarkEmbedding, UVLayout, batch_rodrigues, landmarks_3d, make_synthetic_arrays  # noqa: E402
from nose3d.landmarks import View  # noqa: E402
from nose3d.mesh_io import export_glb  # noqa: E402


@pytest.fixture(scope="module")
def model():
    arr = make_synthetic_arrays(n_verts=600, seed=1)
    return arr, FLAME(arr)


def _embedding(arr, n=80, seed=2):
    rng = np.random.default_rng(seed)
    faces = arr["f"]
    v = arr["v_template"]
    # Ön yarıküredeki (z>0) üçgenler — gerçek yüz noktaları gibi
    front = np.where(v[faces].mean(1)[:, 2] > 0.02)[0]
    fi = rng.choice(front, n, replace=False)
    b = rng.dirichlet([2, 2, 2], n).astype(np.float32)
    return LandmarkEmbedding(fi.astype(np.int64), b, np.arange(n, dtype=np.int64) * 5)


def test_flame_zero_params_is_template(model):
    arr, flame = model
    v = flame()[0].numpy()
    assert v.shape == arr["v_template"].shape
    assert np.allclose(v, arr["v_template"], atol=1e-5)


def test_rodrigues_matches_cv2():
    import cv2

    r = torch.tensor([[0.3, -0.5, 0.2]])
    R = batch_rodrigues(r)[0].numpy()
    R2, _ = cv2.Rodrigues(r.numpy().reshape(3, 1).astype(np.float64))
    assert np.allclose(R, R2, atol=1e-5)


def test_jaw_pose_moves_mesh(model):
    _, flame = model
    pose = torch.zeros(1, 15)
    pose[0, 6] = 0.3
    assert not torch.allclose(flame(pose=pose), flame())


def _make_views(arr, flame, emb, true_shape, yaws=(0.0, 40.0, -40.0), noise_px=0.0):
    with torch.no_grad():
        verts = flame(shape=true_shape)
        lm = landmarks_3d(verts, flame.faces, torch.as_tensor(emb.face_idx), torch.as_tensor(emb.bary))[0].numpy()
    views = []
    w, h = 768, 1024
    rng = np.random.default_rng(0)
    for i, yaw in enumerate(yaws):
        th = math.radians(-yaw)
        Ry = np.array([[math.cos(th), 0, math.sin(th)], [0, 1, 0], [-math.sin(th), 0, math.cos(th)]])
        cam = {"R": (C_FLIP @ Ry).tolist(), "t": [0.004 * i, -0.01, 0.42], "f": 0.8 * max(w, h),
               "cx": w / 2, "cy": h / 2}
        uv = project_points(lm, cam) + rng.normal(0, noise_px, (len(lm), 2))
        full = np.zeros((478 * 5, 2), np.float32)
        full[emb.mp_idx] = uv
        slot = ["front", "right45", "left45"][i]
        views.append(View(slot=slot, image=np.zeros((h, w, 3), np.uint8), lmk=full, yaw=yaw))
    return views, verts[0].numpy()


def test_fit_fast_recovers_synthetic(model, monkeypatch):
    arr, flame = model
    emb = _embedding(arr)
    true_shape = torch.zeros(1, 100)
    true_shape[0, :3] = torch.tensor([1.0, -0.8, 0.6])   # ölçek benzeri bileşenler
    true_shape[0, 3:10] = torch.randn(7, generator=torch.Generator().manual_seed(0)) * 0.8
    views, true_verts = _make_views(arr, flame, emb, true_shape, noise_px=0.5)
    monkeypatch.setattr(config, "W_SHAPE", 0.002)
    res = fit_fast(views, flame, emb, log=lambda *a: None)
    errs = list(res.errors_px.values())
    assert max(errs) < 2.0, res.errors_px
    assert res.losses[-1] < res.losses[0]
    # Şekil (ölçek/derinlik belirsizliği hariç) gerçeğe yakın olmalı
    rel = np.linalg.norm(res.verts - true_verts) / np.linalg.norm(true_verts)
    assert rel < 0.08, rel


def test_export_glb_with_uv_keeps_mapping(model, tmp_path):
    arr, flame = model
    v = arr["v_template"]
    f = arr["f"]
    rng = np.random.default_rng(3)
    # Her üçgene kendi UV'si (dikişli) → vertex'ler çoğalır
    vt = rng.uniform(0, 1, (len(f) * 3, 2)).astype(np.float32)
    ft = np.arange(len(f) * 3).reshape(-1, 3)
    vmap = export_glb(tmp_path / "h.glb", v, f, uv=UVLayout(vt, ft))
    assert len(vmap) == len(f) * 3
    import trimesh

    m = trimesh.load(tmp_path / "h.glb", force="mesh", process=False)
    assert len(m.vertices) == len(vmap)
    assert np.allclose(m.vertices, v[vmap], atol=1e-6)
    # UV'siz: sıra birebir korunur
    vmap2 = export_glb(tmp_path / "g.glb", v, f)
    m2 = trimesh.load(tmp_path / "g.glb", force="mesh", process=False)
    assert np.array_equal(vmap2, np.arange(len(v)))
    assert np.allclose(m2.vertices, v, atol=1e-6)


def test_api_rejects_faceless_images(model, tmp_path, monkeypatch):
    """HTTP katmanı: yüz olmayan görüntüler 422 + Türkçe mesaj, giriş klasörü silinir."""
    pytest.importorskip("mediapipe")
    from fastapi.testclient import TestClient
    from PIL import Image

    import app as app_module
    from nose3d.pipeline import Engine

    arr, _ = model
    monkeypatch.setattr(config, "JOBS_DIR", tmp_path / "jobs")
    try:
        eng = Engine(arrays=arr, emb=_embedding(arr), uv=None, masks={})
    except Exception as e:  # MediaPipe modeli indirilemezse
        pytest.skip(f"MediaPipe yüklenemedi: {e}")
    monkeypatch.setattr(app_module, "ENGINE", eng)
    monkeypatch.setattr(app_module, "_startup", lambda: None)
    app_module.app.router.on_startup.clear()
    client = TestClient(app_module.app)
    assert client.get("/health").json()["ok"] is True

    def img():
        buf = io.BytesIO()
        Image.fromarray((np.random.rand(400, 300, 3) * 255).astype(np.uint8)).save(buf, "JPEG")
        return buf.getvalue()

    r = client.post("/reconstruct?mode=fast", files={s: (f"{s}.jpg", img(), "image/jpeg")
                                                     for s in ("front", "right45", "left45")})
    assert r.status_code == 422, r.text
    body = r.json()
    assert "Yüz bulunamadı" in body["error"]
    assert not any((tmp_path / "jobs").glob("*/in")), "giriş fotoğrafları silinmemiş"
    assert client.get("/files/../meta.json").status_code == 404
