"""Kulak hizalama (ear_fit) birim testleri: sentetik küre kafa + disk kulak."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nose3d.ear_fit import (  # noqa: E402
    MAX_APPLY_SHIFT_MM,
    SCALE_MAX,
    _hops_from,
    _neighbors,
    fit_ears,
)
from nose3d.fit_fast import C_FLIP, project_points  # noqa: E402
from nose3d.landmarks import View  # noqa: E402
from nose3d.segment import BG, BODY_SKIN, FACE_SKIN, HAIR  # noqa: E402


def _icosphere(level: int = 4, r: float = 0.09) -> tuple[np.ndarray, np.ndarray]:
    """Dışa dönük üçgen sargılı deterministik ikoküre (yarıçap r metre)."""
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
    v = [np.array(p, dtype=np.float64) / np.linalg.norm(p) for p in v]
    for _ in range(level):
        cache: dict[tuple[int, int], int] = {}
        nf: list[list[int]] = []

        def mid(a: int, b: int) -> int:
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = v[a] + v[b]
                v.append(m / np.linalg.norm(m))
                cache[key] = len(v) - 1
            return cache[key]

        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        f = nf
    return (np.array(v, dtype=np.float32) * r), np.array(f, dtype=np.int64)


def _cam(yaw_deg: float, w: int = 600, h: int = 800, tz: float = 0.45) -> dict:
    """fit_fast kamera konvansiyonunda deterministik kamera sözlüğü."""
    th = math.radians(-yaw_deg)
    Ry = np.array(
        [[math.cos(th), 0.0, math.sin(th)], [0.0, 1.0, 0.0], [-math.sin(th), 0.0, math.cos(th)]],
        dtype=np.float64,
    )
    return {
        "R": (C_FLIP @ Ry).tolist(),
        "t": [0.0, 0.0, tz],
        "f": 0.9 * max(w, h),
        "cx": w / 2.0,
        "cy": h / 2.0,
    }


def _make_head_with_ears(r_head: float = 0.09, r_ear: float = 0.022):
    """Sentetik küre 'kafa' + iki yanda küçük kabartmalı disk 'kulak' üretir."""
    v, f = _icosphere(level=4, r=r_head)
    v = v.copy()
    d_yz = np.hypot(v[:, 1], v[:, 2])
    left_ear = np.nonzero((v[:, 0] > 0.0) & (d_yz <= r_ear))[0]
    right_ear = np.nonzero((v[:, 0] < 0.0) & (d_yz <= r_ear))[0]
    # Kulağa hafif dışa çıkıntılı disk formu ver (normal yönü ±x kalır)
    bump_l = 0.003 * (1.0 - (d_yz[left_ear] / (r_ear + 0.002)) ** 2)
    bump_r = 0.003 * (1.0 - (d_yz[right_ear] / (r_ear + 0.002)) ** 2)
    v[left_ear, 0] += bump_l.astype(np.float32)
    v[right_ear, 0] -= bump_r.astype(np.float32)

    nose = np.nonzero((v[:, 2] > 0.082) & (np.hypot(v[:, 0], v[:, 1]) <= 0.015))[0]
    masks = {
        "left_ear": left_ear,
        "right_ear": right_ear,
        "nose": nose,
        "scalp": np.nonzero(v[:, 1] > 0.03)[0],
    }
    return v, f, masks


def _render_head_and_ear_seg(
    verts: np.ndarray,
    faces: np.ndarray,
    ear_idx: np.ndarray,
    cam: dict,
    w: int,
    h: int,
    shift_m: np.ndarray | None = None,
    scale: float = 1.0,
    ear_cls: int = FACE_SKIN,
    draw_ear: bool = True,
    r_head: float = 0.09,
) -> np.ndarray:
    """Kafa (HAIR) + kaydırılmış/ölçeklenmiş kulak (ear_cls) segmentasyon görüntüsü üretir."""
    seg = np.full((h, w), BG, dtype=np.uint8)
    tz = float(cam["t"][2])
    rad_px = int(round(float(cam["f"]) * r_head / math.sqrt(tz * tz - r_head * r_head)))
    cxy = (int(round(float(cam["cx"]))), int(round(float(cam["cy"]))))
    cv2.circle(seg, cxy, rad_px, int(HAIR), -1)

    if draw_ear:
        v_tgt = verts.astype(np.float64).copy()
        ear_c = v_tgt[ear_idx].mean(axis=0)
        sh = np.zeros(3, dtype=np.float64) if shift_m is None else np.asarray(shift_m, dtype=np.float64)
        v_tgt[ear_idx] = ear_c + scale * (v_tgt[ear_idx] - ear_c) + sh[None, :]

        in_ear = np.zeros(len(verts), dtype=bool)
        in_ear[ear_idx] = True
        ear_faces = faces[in_ear[faces].all(axis=1)]
        uv = project_points(v_tgt, cam)
        polys = [np.round(uv[tri]).astype(np.int32) for tri in ear_faces]
        cv2.fillPoly(seg, polys, int(ear_cls))

    return seg


def test_left_ear_shift_and_scale_profile():
    """Profil kamerasından 6 mm kaymış ve 1.1× ölçeklenmiş sol kulak doğru geri kazanılmalı."""
    w, h = 600, 800
    v, f, masks = _make_head_with_ears()
    left_ear = masks["left_ear"]

    # yaw=+90° kamerası +x yüzüne (left_ear) doğrudan bakar; görüntü düzlemi (y, z) düzlemidir
    c_prof = _cam(90.0, w, h)
    # 6.0 mm toplam kayma: +4.8 mm yukarı (+y), +3.6 mm ileri (+z)
    shift_true_m = np.array([0.0, 0.0048, 0.0036], dtype=np.float64)
    scale_true = 1.10

    seg = _render_head_and_ear_seg(v, f, left_ear, c_prof, w, h, shift_m=shift_true_m, scale=scale_true)
    # Ön yüz derisi (burun tarafında, kulaktan saç ile ayrık) — gerçekçi sahne
    seg_front_strip = (seg == HAIR) & (np.arange(w)[None, :] < int(c_prof["cx"]) - 75)
    seg[seg_front_strip] = FACE_SKIN

    view = View(slot="left90", image=np.zeros((h, w, 3), dtype=np.uint8), seg=seg)
    v_out, info = fit_ears(v, f, [view], {"left90": c_prof}, masks, log=None)

    assert info["left"]["ok"] is True
    assert info["right"]["ok"] is False
    assert info["left"]["used_views"] == ["left90"]

    shift_rec_mm = np.array(info["left"]["shift_mm"], dtype=np.float64)
    shift_true_mm = shift_true_m * 1000.0
    assert float(np.linalg.norm(shift_rec_mm - shift_true_mm)) < 1.5, (shift_rec_mm, shift_true_mm)
    assert abs(info["left"]["shift_norm_mm"] - 6.0) < 1.5, info["left"]
    assert abs(info["left"]["scale"] - scale_true) < 0.05, info["left"]

    # Gerçek köşe geometrisi kontrolü: kulak merkezi 6 mm kaymalı, yarıçapı 1.1× büyümeli
    c_before = v[left_ear].astype(np.float64).mean(axis=0)
    c_after = v_out[left_ear].astype(np.float64).mean(axis=0)
    assert float(np.linalg.norm((c_after - c_before) * 1000.0 - shift_true_mm)) < 1.5

    r_before = float(np.linalg.norm(v[left_ear].astype(np.float64) - c_before, axis=1).mean())
    r_after = float(np.linalg.norm(v_out[left_ear].astype(np.float64) - c_after, axis=1).mean())
    assert abs((r_after / r_before) - scale_true) < 0.05

    # 3 komşuluk adımı yumuşak geçiş: 4+ adım uzaktaki hiçbir köşe oynamamalı
    hops = _hops_from(len(v), _neighbors(len(v), f), left_ear, 4)
    disp = np.linalg.norm((v_out - v).astype(np.float64), axis=1)
    assert np.allclose(disp[hops >= 4], 0.0, atol=1e-7)
    d_h = [float(disp[hops == k].mean()) for k in range(4)]
    assert d_h[0] > d_h[1] > d_h[2] > d_h[3] > 0.0, d_h


def test_geometric_visibility_ignores_slot_name():
    """Hangi kulağın göründüğü slot adına göre değil, normal·kameraya_yön > 0.5 ile seçilmeli."""
    w, h = 600, 800
    v, f, masks = _make_head_with_ears()
    left_ear = masks["left_ear"]

    c_left_face = _cam(90.0, w, h)   # +x (left_ear) görür — kasıtlı olarak "right90" adıyla veriyoruz
    c_front = _cam(0.0, w, h)        # cos ≈ 0 → atlanmalı
    c_opp = _cam(-90.0, w, h)        # cos ≈ -1 (left_ear için) → atlanmalı

    shift_true_m = np.array([0.0, -0.005, 0.0], dtype=np.float64)
    seg_good = _render_head_and_ear_seg(
        v, f, left_ear, c_left_face, w, h, shift_m=shift_true_m, scale=1.05, ear_cls=BODY_SKIN
    )
    seg_empty = np.full((h, w), HAIR, dtype=np.uint8)

    # ProfileView benzeri (lmk/yaw olmayan, yalnız slot/image/seg olan) nesne desteği de sınanır
    v_prof = SimpleNamespace(slot="right90", image=np.zeros((h, w, 3), dtype=np.uint8), seg=seg_good)
    v_front = View(slot="front", image=np.zeros((h, w, 3), dtype=np.uint8), seg=seg_empty)
    v_opp = View(slot="left90", image=np.zeros((h, w, 3), dtype=np.uint8), seg=seg_empty)

    cams = {"right90": c_left_face, "front": c_front, "left90": c_opp}
    _, info = fit_ears(v, f, [v_front, v_opp, v_prof], cams, masks, log=None)

    assert info["left"]["ok"] is True
    assert info["left"]["used_views"] == ["right90"]
    assert info["right"]["ok"] is False
    assert float(np.linalg.norm(np.array(info["left"]["shift_mm"]) - shift_true_m * 1000.0)) < 1.5
    assert abs(info["left"]["scale"] - 1.05) < 0.05


def test_ambiguous_and_no_ear_cases_return_unchanged():
    """Kulak yok, tüm kafa cilt (kel/belirsiz), alan oranı aşırı veya kayma > 25 mm → değişiklik yok."""
    w, h = 600, 800
    v, f, masks = _make_head_with_ears()
    left_ear = masks["left_ear"]
    c_prof = _cam(90.0, w, h)
    blank_img = np.zeros((h, w, 3), dtype=np.uint8)

    # 1) Kulak saçla tamamen örtülü (cilt yok)
    seg_no_ear = _render_head_and_ear_seg(v, f, left_ear, c_prof, w, h, draw_ear=False)
    v1, info1 = fit_ears(v, f, [View(slot="left90", image=blank_img, seg=seg_no_ear)], {"left90": c_prof}, masks, log=None)
    assert info1["left"]["ok"] is False
    assert np.array_equal(v1, v)

    # 2) Belirsiz: bütün kafa cilt (arka plan/saç ayrımı yok)
    seg_all_skin = np.full((h, w), FACE_SKIN, dtype=np.uint8)
    v2, info2 = fit_ears(v, f, [View(slot="left90", image=blank_img, seg=seg_all_skin)], {"left90": c_prof}, masks, log=None)
    assert info2["left"]["ok"] is False
    assert np.array_equal(v2, v)

    # 3) Alan oranı > 2.0 (ölçek 1.6 → alan oranı ~2.56)
    seg_huge = _render_head_and_ear_seg(v, f, left_ear, c_prof, w, h, scale=1.60)
    v3, info3 = fit_ears(v, f, [View(slot="left90", image=blank_img, seg=seg_huge)], {"left90": c_prof}, masks, log=None)
    assert info3["left"]["ok"] is False
    assert np.array_equal(v3, v)

    # 4) Kayma > 25 mm (35 mm yukarı)
    seg_far = _render_head_and_ear_seg(
        v, f, left_ear, c_prof, w, h, shift_m=np.array([0.0, 0.035, 0.0]), scale=1.0
    )
    v4, info4 = fit_ears(v, f, [View(slot="left90", image=blank_img, seg=seg_far)], {"left90": c_prof}, masks, log=None)
    assert info4["left"]["ok"] is False
    assert np.array_equal(v4, v)


def test_shift_and_scale_clamping():
    """20 mm kayma (≤ 25 mm tespit, > 15 mm sınır) ve 1.32× ölçek (alan ~1.74) sınırlara sıkıştırılmalı."""
    w, h = 600, 800
    v, f, masks = _make_head_with_ears()
    left_ear = masks["left_ear"]
    c_prof = _cam(90.0, w, h)

    seg = _render_head_and_ear_seg(
        v, f, left_ear, c_prof, w, h, shift_m=np.array([0.0, 0.020, 0.0]), scale=1.32
    )
    view = View(slot="left90", image=np.zeros((h, w, 3), dtype=np.uint8), seg=seg)
    _, info = fit_ears(v, f, [view], {"left90": c_prof}, masks, log=None)

    assert info["left"]["ok"] is True
    assert info["left"]["shift_norm_mm"] <= MAX_APPLY_SHIFT_MM + 1e-3
    assert info["left"]["shift_norm_mm"] >= MAX_APPLY_SHIFT_MM - 0.1
    assert info["left"]["scale"] <= SCALE_MAX + 1e-6
    assert info["left"]["scale"] >= SCALE_MAX - 1e-3


def test_cheek_connected_peninsula_ear():
    """Kulak yanak cildine bitişikken arka saç içine uzanan kulak yarımadası ayrıştırılmalı."""
    w, h = 600, 800
    v, f, masks = _make_head_with_ears()
    left_ear = masks["left_ear"]
    c_prof = _cam(90.0, w, h)

    # Kulağı 5 mm arkaya (-z → görüntüde +u sağa) kaydır
    shift_true_m = np.array([0.0, 0.0, -0.005], dtype=np.float64)
    seg = _render_head_and_ear_seg(v, f, left_ear, c_prof, w, h, shift_m=shift_true_m, scale=1.0)

    # Yanak/yüz cildini kulağın ön kenarına değecek şekilde bağla (tek bağlı FACE_SKIN bileşeni oluşsun)
    ear_xs = np.nonzero(seg == FACE_SKIN)[1]
    u_front = int(ear_xs.min()) + 4  # kulak ön köküyle 4 px örtüşür
    cheek = (seg == HAIR) & (np.arange(w)[None, :] <= u_front)
    seg[cheek] = FACE_SKIN

    view = View(slot="left90", image=np.zeros((h, w, 3), dtype=np.uint8), seg=seg)
    _, info = fit_ears(v, f, [view], {"left90": c_prof}, masks, log=None)

    assert info["left"]["ok"] is True
    shift_rec_mm = np.array(info["left"]["shift_mm"], dtype=np.float64)
    assert float(np.linalg.norm(shift_rec_mm - shift_true_m * 1000.0)) < 2.5, shift_rec_mm


def test_never_raises_on_invalid_inputs():
    """Eksik/bozuk girdilerde asla istisna fırlatmamalı, ok=False ve girdi köşelerini döndürmeli."""
    v, f, masks = _make_head_with_ears()

    out1, info1 = fit_ears(v, f, [], {}, masks, log=None)
    assert info1["left"]["ok"] is False and info1["right"]["ok"] is False
    assert np.array_equal(out1, v)

    bad_view = View(slot="left90", image=np.zeros((64, 64, 3), dtype=np.uint8), seg=None)
    out2, info2 = fit_ears(v, f, [bad_view], {"left90": {"R": "bad"}}, {}, log=None)
    assert info2["left"]["ok"] is False and info2["right"]["ok"] is False
    assert np.array_equal(out2, v)

    out3, info3 = fit_ears(v, np.zeros((0, 3), dtype=np.int64), [bad_view], {"left90": _cam(90.0)}, masks, log=None)
    assert info3["left"]["ok"] is False and info3["right"]["ok"] is False
    assert np.array_equal(out3, v)


def test_sideburn_detection_on_connected_ear():
    """Kulak yanakla tek parça (kısa saç): favori çizgisinin arkasındaki ten kulak olarak bulunmalı."""
    import numpy as np
    from nose3d.ear_fit import _detect_ear_behind_sideburn
    H = W = 200
    skin = np.zeros((H, W), np.uint8)
    skin[40:200, 120:200] = 1          # yüz teni (burun sağda → ön = +x), favori çizgisi x=120
    skin[100:150, 80:125] = 1          # kulak: çizginin arkasında, yanakla bitişik
    flame = np.zeros((H, W), np.uint8)
    flame[90:140, 85:130] = 1          # FLAME kulağı 10 px yukarıda
    fy, fx = np.nonzero(flame)
    det = _detect_ear_behind_sideburn(skin.astype(bool), flame, (0, 0, W, H), float(fx.mean()), float(fy.mean()),
                                      np.array([1.0, 0.0]), np.array([0.0, -1.0]), float(flame.sum()))
    assert det is not None
    cu, cv, _ = det
    assert abs((cv - fy.mean()) - 10) < 4      # aşağı kayma ≈ 10 px
