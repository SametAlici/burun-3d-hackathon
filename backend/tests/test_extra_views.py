"""Ek fotoğraflar ('extra') için birim, sentetik pipeline, API ve bench_all testleri.

Çalıştırma (backend klasöründen):  python -m pytest -q tests/test_extra_views.py
"""
from __future__ import annotations

import io
import json
import math
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))
sys.path.insert(0, str(BACKEND_DIR / "scripts"))

from nose3d import config  # noqa: E402
from nose3d.fit_fast import C_FLIP, project_points  # noqa: E402
from nose3d.flame import FLAME, LandmarkEmbedding, landmarks_3d, make_synthetic_arrays  # noqa: E402
from nose3d.landmarks import View  # noqa: E402
from nose3d.pipeline import (  # noqa: E402
    MAX_EXTRA_VIEWS,
    Engine,
    UserError,
    assign_extra_landmark_views,
    assign_extra_profile_views,
    filter_duplicate_extra_views,
)


def _dummy_img(h: int = 128, w: int = 96, val: int = 120) -> np.ndarray:
    return np.full((h, w, 3), val, dtype=np.uint8)


def _dummy_view(
    slot: str,
    yaw: float = 0.0,
    pitch: float = 0.0,
    sharpness: float = 100.0,
    has_lmk: bool = True,
    warnings: list[str] | None = None,
) -> View:
    lmk = np.zeros((478, 2), dtype=np.float32) if has_lmk else None
    return View(
        slot=slot,
        image=_dummy_img(),
        lmk=lmk,
        yaw=yaw,
        pitch=pitch,
        sharpness=sharpness,
        warnings=list(warnings or []),
    )


def _save_jpeg(path: Path, size: tuple[int, int] = (120, 160), color: tuple[int, int, int] = (140, 120, 110)) -> Path:
    Image.new("RGB", size, color).save(path, format="JPEG")
    return path


def test_filter_duplicate_extra_views_drops_lower_sharpness_within_4deg():
    existing = [
        _dummy_view("front", yaw=0.0, pitch=0.0, sharpness=100.0),
        _dummy_view("right45", yaw=45.0, pitch=2.0, sharpness=90.0),
    ]
    extras = [
        # Ön fotoğrafa 4° içinde ve daha düşük netlik → elenmeli
        _dummy_view("extra_1", yaw=3.5, pitch=-3.0, sharpness=80.0),
        # Ön fotoğrafa 4° içinde ama aynı netlik (birebir kopya) → elenmeli
        _dummy_view("extra_2", yaw=0.0, pitch=0.0, sharpness=100.0),
        # Ön fotoğrafa 4° içinde ama DAHA NET → korunmalı
        _dummy_view("extra_3", yaw=1.0, pitch=1.0, sharpness=150.0),
        # Yaw farkı > 4° (hem front hem extra_3'ten uzak) → korunmalı
        _dummy_view("extra_4", yaw=-4.5, pitch=0.0, sharpness=40.0),
        # Pitch farkı > 4° (hem front hem extra_3'ten uzak) → korunmalı
        _dummy_view("extra_5", yaw=0.0, pitch=-4.5, sharpness=40.0),
        # İki ek fotoğraf birbirine 4° içinde: önce bulanık, sonra net → net olan (extra_7) kalmalı
        _dummy_view("extra_6", yaw=-20.0, pitch=0.0, sharpness=60.0),
        _dummy_view("extra_7", yaw=-22.0, pitch=2.0, sharpness=130.0),
        # Ters sırada da net olan (extra_8) kalmalı
        _dummy_view("extra_8", yaw=25.0, pitch=-1.0, sharpness=140.0),
        _dummy_view("extra_9", yaw=27.0, pitch=1.0, sharpness=70.0),
    ]

    kept = filter_duplicate_extra_views(existing, extras)
    assert [v.slot for v in kept] == ["extra_3", "extra_4", "extra_5", "extra_7", "extra_8"]


def test_assign_extra_landmark_views_front_fallback_and_formatting():
    slot_views = {
        "right45": _dummy_view("right45", yaw=42.0, pitch=0.0, sharpness=100.0),
        "left45": _dummy_view("left45", yaw=-42.0, pitch=0.0, sharpness=100.0),
    }
    extras = [
        _dummy_view("extra_1", yaw=20.0, pitch=0.0, sharpness=120.0, warnings=["extra_1: Yüz kadrajda küçük kalmış; telefonu biraz yaklaştırın."]),
        _dummy_view("extra_2", yaw=8.0, pitch=1.0, sharpness=110.0),
        _dummy_view("extra_3", yaw=-2.0, pitch=0.0, sharpness=150.0),  # |yaw| < 15° ve en yüksek skor → front olmalı
        _dummy_view("extra_4", has_lmk=False),
    ]

    front_rep, accepted, faceless, meta, warns = assign_extra_landmark_views(slot_views, extras)

    assert front_rep is not None
    assert front_rep.slot == "front"
    assert front_rep.weight == 1.0
    assert any("Ek fotoğraf 3" in w and "Ön fotoğraf" in w for w in warns)
    assert any(w.startswith("Ek fotoğraf 1:") for w in warns)
    # extra_3 ön olduğu için accepted içinde tekrar yer almamalı
    assert [v.slot for v in accepted] == ["extra_1", "extra_2"]
    assert [v.slot for v in faceless] == ["extra_4"]
    assert meta == [
        {"name": "extra_3", "used_as": "front", "yaw": -2.0, "pitch": 0.0},
        {"name": "extra_1", "used_as": "fit", "yaw": 20.0, "pitch": 0.0},
        {"name": "extra_2", "used_as": "fit", "yaw": 8.0, "pitch": 1.0},
    ]


def test_assign_extra_landmark_views_skips_front_fallback_when_front_valid_or_yaw_too_large():
    # Geçerli ön fotoğraf varken |yaw|<15° ek fotoğraf ön yerine geçmez
    slot_views = {"front": _dummy_view("front", yaw=0.0, pitch=0.0, sharpness=100.0)}
    extras = [_dummy_view("extra_1", yaw=6.0, pitch=0.0, sharpness=120.0)]
    front_rep, accepted, _, meta, _ = assign_extra_landmark_views(slot_views, extras)
    assert front_rep is None
    assert [v.slot for v in accepted] == ["extra_1"]
    assert meta[0]["used_as"] == "fit"

    # Ön fotoğraf yok ama tek ek fotoğraf |yaw| >= 15° → ön olmaz
    front_rep2, accepted2, _, meta2, _ = assign_extra_landmark_views({}, [_dummy_view("extra_1", yaw=15.0, sharpness=120.0)])
    assert front_rep2 is None
    assert [v.slot for v in accepted2] == ["extra_1"]
    assert meta2[0]["used_as"] == "fit"


def test_assign_extra_profile_views_empty_occupied_and_unusable():
    e_right = _dummy_view("extra_1", has_lmk=False)
    e_right_dup = _dummy_view("extra_2", has_lmk=False)
    e_left = _dummy_view("extra_3", has_lmk=False)
    e_back = _dummy_view("extra_4", has_lmk=False)
    e_err = _dummy_view("extra_5", has_lmk=False)

    # Her görüntüyü benzersiz piksel değeriyle ayır
    for idx, v in enumerate((e_right, e_right_dup, e_left, e_back, e_err), start=1):
        v.image = _dummy_img(val=idx * 20)

    def fake_profile_edge(image: np.ndarray, image_hi=None):
        val = int(image[0, 0, 0])
        if val in (20, 40):
            return SimpleNamespace(facing=1, points=np.zeros((25, 2), np.float32), mask=np.zeros((16, 16), np.uint8))
        if val == 60:
            return SimpleNamespace(facing=-1, points=np.zeros((25, 2), np.float32), mask=np.zeros((16, 16), np.uint8))
        if val == 80:
            return None
        raise RuntimeError("segmentasyon başarısız")

    # left90 zaten dolu, right90 boş olsun
    assigned, meta, warns = assign_extra_profile_views(
        [e_right, e_right_dup, e_left, e_back, e_err],
        occupied_profiles={"left90"},
        profile_edge_fn=fake_profile_edge,
    )

    assert [(slot, v.slot) for slot, v, _ in assigned] == [("right90", "extra_1")]
    assert meta == [{"name": "extra_1", "used_as": "right90", "yaw": 90.0, "pitch": 0.0}]
    assert warns == [
        "Ek fotoğraf 2: yüz bulunamadı; kullanılmadı.",
        "Ek fotoğraf 3: yüz bulunamadı; kullanılmadı.",
        "Ek fotoğraf 4: yüz bulunamadı; kullanılmadı.",
        "Ek fotoğraf 5: yüz bulunamadı; kullanılmadı.",
    ]


def _make_synthetic_engine():
    arr = make_synthetic_arrays(n_verts=300, seed=7)
    flame = FLAME(arr)
    rng = np.random.default_rng(11)
    faces = arr["f"]
    v = arr["v_template"]
    front_faces = np.where(v[faces].mean(1)[:, 2] > 0.02)[0]
    n = min(60, len(front_faces))
    fi = rng.choice(front_faces, n, replace=False)
    b = rng.dirichlet([2, 2, 2], n).astype(np.float32)
    emb = LandmarkEmbedding(fi.astype(np.int64), b, np.arange(n, dtype=np.int64) * 5)

    eng = Engine.__new__(Engine)
    eng.device = torch.device("cpu")
    eng.flame = flame
    eng.emb = emb
    eng.uv = None
    eng.masks = {"nose": np.arange(20, dtype=np.int64)}
    eng.lock = threading.Lock()
    eng.raster = None
    eng.info = {"device": "cpu", "gpu": "cpu"}
    return eng


def _project_synthetic_lmk(eng: Engine, yaw: float, w: int = 120, h: int = 160) -> np.ndarray:
    with torch.no_grad():
        verts = eng.flame()
        lm = landmarks_3d(
            verts,
            eng.flame.faces,
            torch.as_tensor(eng.emb.face_idx),
            torch.as_tensor(eng.emb.bary),
        )[0].numpy()
    th = math.radians(-yaw)
    Ry = np.array([[math.cos(th), 0, math.sin(th)], [0, 1, 0], [-math.sin(th), 0, math.cos(th)]])
    cam = {"R": (C_FLIP @ Ry).tolist(), "t": [0.0, 0.0, 0.42], "f": 0.8 * max(w, h), "cx": w / 2, "cy": h / 2}
    uv = project_points(lm, cam)
    full = np.zeros((478, 2), np.float32)
    full[eng.emb.mp_idx] = uv
    return full


def test_engine_reconstruct_uses_extras_in_full_pipeline(tmp_path, monkeypatch):
    """Sentetik FLAME ile Engine._reconstruct: ek landmark, yakın-kopya eleme, profil ve meta.json."""
    eng = _make_synthetic_engine()
    monkeypatch.setattr(config, "FAST_POSE_ITERS", 10)
    monkeypatch.setattr(config, "FAST_FULL_ITERS", 10)
    monkeypatch.setattr(config, "EAR_FIT", False)
    monkeypatch.setattr(config, "HAIR", False)
    monkeypatch.setattr(config, "PHOTOMETRIC", 0)
    monkeypatch.setattr(config, "SUBDIV", 0)

    specs = {
        "front": (0.0, 0.0, 120.0, True),
        "right45": (40.0, 0.0, 110.0, True),
        "left45": (-40.0, 0.0, 110.0, True),
        "extra_1": (20.0, 0.0, 130.0, True),     # yeni açı → fit_views'e eklenmeli
        "extra_2": (1.5, -1.0, 80.0, True),      # front'a 4° içinde + düşük netlik → elenmeli
        "extra_3": (0.0, 0.0, 0.0, False),       # yüzsüz sağ profil → right90 boş → kullanılmalı
        "extra_4": (0.0, 0.0, 0.0, False),       # yüzsüz kafa arkası → uyarı ile atlanmalı
    }

    def fake_analyze_set(images):
        out = {}
        for slot, im in images.items():
            yaw, pitch, sharp, has_lmk = specs[slot]
            h, w = im.shape[:2]
            lmk = _project_synthetic_lmk(eng, yaw, w=w, h=h) if has_lmk else None
            out[slot] = View(slot=slot, image=im, lmk=lmk, yaw=yaw, pitch=pitch, sharpness=sharp)
        return out, []

    import nose3d.fit_profile as fit_profile_mod
    import nose3d.pipeline as pipeline_mod
    import nose3d.segment as segment_mod

    monkeypatch.setattr(pipeline_mod, "analyze_set", fake_analyze_set)

    # extra_3 rengi (10,20,30) → sağ profil (facing=+1); extra_4 rengi (90,90,90) → None
    def fake_profile_edge(image, image_hi=None):
        if int(image[0, 0, 0]) < 50:
            return SimpleNamespace(facing=1, points=np.zeros((24, 2), np.float32), mask=np.zeros(image.shape[:2], np.uint8))
        return None

    captured_refine: dict[str, list[str]] = {}

    def fake_refine_with_profiles(fit, lm_views, profiles, flame, emb, masks, **kwargs):
        captured_refine["lm_slots"] = [v.slot for v in lm_views]
        captured_refine["pr_slots"] = [pv.slot for pv in profiles]
        return fit_profile_mod.RefineResult(
            fit=fit,
            profile_err_px={pv.slot: 1.5 for pv in profiles},
        )

    monkeypatch.setattr(segment_mod, "profile_edge", fake_profile_edge)
    monkeypatch.setattr(segment_mod, "segment", lambda im: np.zeros(im.shape[:2], np.uint8))
    monkeypatch.setattr(fit_profile_mod, "refine_with_profiles", fake_refine_with_profiles)

    in_dir = tmp_path / "in"
    in_dir.mkdir()
    inputs = {
        "front": _save_jpeg(in_dir / "front.jpg", color=(150, 150, 150)),
        "right45": _save_jpeg(in_dir / "right45.jpg", color=(150, 150, 150)),
        "left45": _save_jpeg(in_dir / "left45.jpg", color=(150, 150, 150)),
        "extra": [
            _save_jpeg(in_dir / "e1.jpg", color=(160, 160, 160)),
            _save_jpeg(in_dir / "e2.jpg", color=(170, 170, 170)),
            _save_jpeg(in_dir / "e3.jpg", color=(10, 20, 30)),
            _save_jpeg(in_dir / "e4.jpg", color=(90, 90, 90)),
        ],
    }
    job_dir = tmp_path / "job1"
    meta = eng.reconstruct(inputs, job_dir, mode="full")

    assert meta["mode_used"] == "full"
    assert "extra_1" in captured_refine["lm_slots"]
    assert "extra_2" not in captured_refine["lm_slots"]
    assert captured_refine["pr_slots"] == ["right90"]
    assert "extra_1" in meta["errors_px"]
    assert "extra_1" in meta["cameras"]
    assert "extra_2" not in meta["errors_px"]
    assert "Ek fotoğraf 4: yüz bulunamadı; kullanılmadı." in meta["warnings"]

    saved_meta = json.loads((job_dir / "meta.json").read_text())
    assert saved_meta["extra_views"] == [
        {"name": "extra_1", "used_as": "fit", "yaw": 20.0, "pitch": 0.0},
        {"name": "extra_3", "used_as": "right90", "yaw": 90.0, "pitch": 0.0},
    ]


def test_engine_reconstruct_missing_front_rescued_by_extra_and_unreadable_raises_user_error(tmp_path, monkeypatch):
    eng = _make_synthetic_engine()
    monkeypatch.setattr(config, "FAST_POSE_ITERS", 5)
    monkeypatch.setattr(config, "FAST_FULL_ITERS", 5)

    import nose3d.pipeline as pipeline_mod

    # 1) Okunamayan ek fotoğraf → UserError (HTTP 422)
    bad = tmp_path / "corrupt.jpg"
    bad.write_bytes(b"bozuk-gorsel")
    f_ok = _save_jpeg(tmp_path / "front.jpg")
    r_ok = _save_jpeg(tmp_path / "right45.jpg")
    l_ok = _save_jpeg(tmp_path / "left45.jpg")
    with pytest.raises(UserError) as exc_info:
        eng.reconstruct({"front": f_ok, "right45": r_ok, "left45": l_ok, "extra": [bad]}, tmp_path / "job_bad", mode="fast")
    assert "Ek fotoğraf 1" in exc_info.value.messages[0]

    # 2) Ön fotoğraf eksik ama extra_1 |yaw|<15° → ön olarak kullanılır
    def fake_analyze_set(images):
        yaws = {"right45": 40.0, "left45": -40.0, "extra_1": 5.0}
        out = {}
        for slot, im in images.items():
            h, w = im.shape[:2]
            out[slot] = View(
                slot=slot,
                image=im,
                lmk=_project_synthetic_lmk(eng, yaws[slot], w=w, h=h),
                yaw=yaws[slot],
                pitch=0.0,
                sharpness=120.0,
            )
        return out, []

    monkeypatch.setattr(pipeline_mod, "analyze_set", fake_analyze_set)
    e_front = _save_jpeg(tmp_path / "extra_front.jpg")
    meta = eng.reconstruct({"right45": r_ok, "left45": l_ok, "extra": [e_front]}, tmp_path / "job_front", mode="fast")
    assert "front" in meta["errors_px"]
    assert any("Ön fotoğraf ek fotoğraftan" in w for w in meta["warnings"])
    assert meta["extra_views"] == [{"name": "extra_1", "used_as": "front", "yaw": 5.0, "pitch": 0.0}]


def test_api_reconstruct_accepts_repeated_extra_field(tmp_path, monkeypatch):
    """FastAPI katmanı: tekrarlı 'extra' alanı, 12 sınırı ve geriye dönük uyumluluk."""
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    import app as app_module

    recorded: list[dict] = []

    class FakeEngine:
        info = {"gpu": "fake"}
        photometric_override = None

        def reconstruct(self, inputs, job_dir: Path, mode: str = "full", save_overlays: bool = False):
            job_dir.mkdir(parents=True, exist_ok=True)
            extra_list = inputs.get("extra", [])
            recorded.append({
                "keys": sorted(inputs.keys()),
                "extra_names": [p.name for p in extra_list],
                "extra_exist": [p.exists() for p in extra_list],
            })
            meta = {
                "mode_used": mode,
                "timings": {"total": 0.1},
                "warnings": [],
                "errors_px": {"front": 1.0},
                "extra_views": [],
            }
            (job_dir / "meta.json").write_text(json.dumps(meta))
            return meta

    monkeypatch.setattr(config, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(app_module, "ENGINE", FakeEngine())
    app_module.app.router.on_startup.clear()
    client = TestClient(app_module.app)

    def jpeg_bytes() -> bytes:
        buf = io.BytesIO()
        Image.new("RGB", (32, 32), (100, 110, 120)).save(buf, "JPEG")
        return buf.getvalue()

    # 1) extra olmadan (geriye dönük uyumlu)
    r0 = client.post(
        "/reconstruct?mode=fast",
        files=[
            ("front", ("front.jpg", jpeg_bytes(), "image/jpeg")),
            ("right45", ("right45.jpg", jpeg_bytes(), "image/jpeg")),
            ("left45", ("left45.jpg", jpeg_bytes(), "image/jpeg")),
        ],
    )
    assert r0.status_code == 200, r0.text
    assert "extra" not in recorded[-1]["keys"]

    # 2) Birden çok tekrarlı extra dosyası
    r2 = client.post(
        "/reconstruct?mode=fast",
        files=[
            ("front", ("front.jpg", jpeg_bytes(), "image/jpeg")),
            ("right45", ("right45.jpg", jpeg_bytes(), "image/jpeg")),
            ("left45", ("left45.jpg", jpeg_bytes(), "image/jpeg")),
            ("extra", ("a.jpg", jpeg_bytes(), "image/jpeg")),
            ("extra", ("b.png", jpeg_bytes(), "image/png")),
        ],
    )
    assert r2.status_code == 200, r2.text
    assert recorded[-1]["extra_names"] == ["extra_1.jpg", "extra_2.png"]
    assert recorded[-1]["extra_exist"] == [True, True]
    assert not any((tmp_path / "jobs").glob("*/in")), "giriş klasörü temizlenmedi"

    # 3) 12'den fazla extra → 12 ile sınırlanır ve Türkçe uyarı eklenir
    many = [
        ("front", ("front.jpg", jpeg_bytes(), "image/jpeg")),
        ("right45", ("right45.jpg", jpeg_bytes(), "image/jpeg")),
        ("left45", ("left45.jpg", jpeg_bytes(), "image/jpeg")),
    ] + [("extra", (f"x{i}.jpg", jpeg_bytes(), "image/jpeg")) for i in range(MAX_EXTRA_VIEWS + 2)]
    r_many = client.post("/reconstruct?mode=fast", files=many)
    assert r_many.status_code == 200, r_many.text
    assert len(recorded[-1]["extra_names"]) == MAX_EXTRA_VIEWS
    assert any("En fazla 12 ek fotoğraf" in w for w in r_many.json()["warnings"])


def test_bench_all_sends_non_slot_images_as_extra(tmp_path):
    import bench_all

    person = tmp_path / "kisi1"
    person.mkdir()
    for name in ("front.jpg", "right45.jpg", "left45.jpg", "right90.jpg", "bottom.jpg", "IMG_01.HEIC", "angle2.png", "notes.txt"):
        (person / name).write_bytes(b"data")
    (person / "video.mp4").write_bytes(b"vid")

    found = bench_all.discover_slot_files(person)
    assert "extra" in found
    assert [p.name for p in found["extra"]] == ["IMG_01.HEIC", "angle2.png"]

    scenarios = dict(bench_all.build_scenarios(found))
    assert "extra" in scenarios["tümü"]
    assert "extra" not in scenarios["3-foto"]

    body, content_type = bench_all.encode_multipart(scenarios["tümü"])
    assert "multipart/form-data; boundary=" in content_type
    assert body.count(b'name="extra"') == 2
    assert b'filename="IMG_01.HEIC"' in body
    assert b'filename="angle2.png"' in body
