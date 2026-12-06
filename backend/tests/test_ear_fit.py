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
    EAR_SYM_MAX_DY_MM,
    EAR_SYM_MAX_DZ_MM,
    MAX_APPLY_SHIFT_MM,
    MAX_APPLY_SHIFT_Y_MM,
    PROTRUSION_MAX_DEG,
    SCALE_MAX,
    SCALE_MIN,
    _ear_root_pivot,
    _hops_from,
    _neighbors,
    _rotate_ear_points,
    fit_ears,
)
try:
    from nose3d.fit_fast import C_FLIP, project_points  # noqa: E402
except ImportError:
    C_FLIP = np.diag([1.0, -1.0, -1.0])
    from nose3d.ear_fit import project_points  # noqa: E402
try:
    from nose3d.landmarks import View  # noqa: E402
except ImportError:
    from dataclasses import dataclass

    @dataclass
    class View:  # type: ignore[no-redef]
        slot: str
        image: np.ndarray
        seg: np.ndarray | None = None
try:
    from nose3d.segment import BG, BODY_SKIN, FACE_SKIN, HAIR  # noqa: E402
except ImportError:
    BG, HAIR, BODY_SKIN, FACE_SKIN = 0, 1, 2, 3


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


def test_left_ear_shift_and_scale_profile(monkeypatch):
    import nose3d.ear_fit as _ef
    monkeypatch.setattr(_ef, 'EAR_MIRROR', False)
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
    """20 mm Z kayması (≤ 25 mm tespit, > 15 mm sınır) ve 1.32× ölçek (alan ~1.74) sınırlara sıkıştırılmalı."""
    w, h = 600, 800
    v, f, masks = _make_head_with_ears()
    left_ear = masks["left_ear"]
    c_prof = _cam(90.0, w, h)

    seg = _render_head_and_ear_seg(
        v, f, left_ear, c_prof, w, h, shift_m=np.array([0.0, 0.0, 0.020]), scale=1.32
    )
    view = View(slot="left90", image=np.zeros((h, w, 3), dtype=np.uint8), seg=seg)
    _, info = fit_ears(v, f, [view], {"left90": c_prof}, masks, log=None)

    assert info["left"]["ok"] is True
    assert info["left"]["prof_ok"] is True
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


def _make_head_with_pinna_ears(r_head: float = 0.09, r_ear: float = 0.024):
    """Ön kökten kafaya bağlı, arkaya doğru hafif dışa açılan gerçekçi sentetik kulaklı kafa üretir."""
    v, f = _icosphere(level=4, r=r_head)
    v = v.copy().astype(np.float64)
    z_center = -0.012
    d_yz = np.hypot(v[:, 1], v[:, 2] - z_center)
    left_ear = np.nonzero((v[:, 0] > 0.0) & (d_yz <= r_ear))[0]
    right_ear = np.nonzero((v[:, 0] < 0.0) & (d_yz <= r_ear))[0]

    # Kulak kepçesi: ön kenarda (büyük z) kafaya yapışık, arkaya (-z) doğru dışa (±x) açılır
    for side_sign, idx in ((1.0, left_ear), (-1.0, right_ear)):
        z_front = float(v[idx, 2].max())
        z_back = float(v[idx, 2].min())
        back_frac = np.clip((z_front - v[idx, 2]) / max(z_front - z_back, 1e-6), 0.0, 1.0)
        y_taper = np.clip(1.0 - 0.35 * (v[idx, 1] / max(r_ear, 1e-6)) ** 2, 0.5, 1.0)
        # Ön kökte 0 mm, arka dış kenarda ~10 mm yanal çıkıntı (FLAME temel kulağı benzeri)
        out_m = 0.010 * back_frac * y_taper
        v[idx, 0] += side_sign * out_m

    nose = np.nonzero((v[:, 2] > 0.082) & (np.hypot(v[:, 0], v[:, 1]) <= 0.015))[0]
    masks = {
        "left_ear": left_ear,
        "right_ear": right_ear,
        "nose": nose,
        "scalp": np.nonzero(v[:, 1] > 0.03)[0],
    }
    return v.astype(np.float32), f, masks


def _render_front_head_with_rotated_ears(
    verts: np.ndarray,
    faces: np.ndarray,
    masks: dict[str, np.ndarray],
    cam: dict,
    w: int,
    h: int,
    left_rot_deg: float = 0.0,
    right_rot_deg: float = 0.0,
    head_cls: int = FACE_SKIN,
    hair_top: bool = True,
    ear_cls: int = FACE_SKIN,
    draw_left: bool = True,
    draw_right: bool = True,
    r_head: float = 0.09,
) -> np.ndarray:
    """Ön görünüm segmentasyonu üretir: kafa + istenen açıyla dışa döndürülmüş kulaklar."""
    seg = np.full((h, w), BG, dtype=np.uint8)
    tz = float(cam["t"][2])
    rad_px = int(round(float(cam["f"]) * r_head / math.sqrt(tz * tz - r_head * r_head)))
    cx_i = int(round(float(cam["cx"])))
    cy_i = int(round(float(cam["cy"])))
    cv2.circle(seg, (cx_i, cy_i), rad_px, int(head_cls), -1)
    if hair_top:
        # Kafa üstünde saç (kulak üstü gerçekçi saç sınırı)
        ys = np.arange(h)[:, None]
        seg[(seg == head_cls) & (ys < cy_i - int(0.45 * rad_px))] = HAIR

    v_base = verts.astype(np.float64)
    for side_sign, key, rot_deg, draw in (
        (1.0, "left_ear", left_rot_deg, draw_left),
        (-1.0, "right_ear", right_rot_deg, draw_right),
    ):
        if not draw:
            continue
        ear_idx = masks[key]
        v_rot = v_base.copy()
        # Bağımsız referans dönüşü: en küçük |x| (kafaya en yakın) kulak kökü etrafında R_y
        p_root = _ear_root_pivot(v_base, ear_idx)
        v_rot[ear_idx] = _rotate_ear_points(v_base[ear_idx], p_root, side_sign, rot_deg)
        in_ear = np.zeros(len(verts), dtype=bool)
        in_ear[ear_idx] = True
        ear_faces = faces[in_ear[faces].all(axis=1)]
        uv = project_points(v_rot, cam)
        polys = [np.round(uv[tri]).astype(np.int32) for tri in ear_faces]
        cv2.fillPoly(seg, polys, int(ear_cls))

    return seg


def test_front_protrusion_recovers_12deg_rotation():
    """Ön görünümde 12° dışa döndürülmüş sentetik kulak 3° hata içinde geri kazanılmalı."""
    w, h = 600, 800
    v, f, masks = _make_head_with_pinna_ears()
    c_front = _cam(0.0, w, h)

    seg = _render_front_head_with_rotated_ears(
        v, f, masks, c_front, w, h, left_rot_deg=12.0, right_rot_deg=12.0, head_cls=FACE_SKIN, ear_cls=FACE_SKIN
    )
    view = View(slot="front", image=np.zeros((h, w, 3), dtype=np.uint8), seg=seg)
    v_out, info = fit_ears(v, f, [view], {"front": c_front}, masks, log=None)

    for side, key in (("left", "left_ear"), ("right", "right_ear")):
        assert info[side]["ok"] is True, info[side]
        assert abs(info[side]["rotation_deg"] - 12.0) <= 3.0, info[side]
        assert "front" in info[side]["used_views"], info[side]
        # Yumuşak 3-hop geçiş kontrolü: 4+ adım ötedeki köşeler (ve burun) hiç oynamamalı
        hops = _hops_from(len(v), _neighbors(len(v), f), masks[key], 4)
        other = masks["right_ear"] if key == "left_ear" else masks["left_ear"]
        hops_o = _hops_from(len(v), _neighbors(len(v), f), other, 4)
        disp = np.linalg.norm((v_out - v).astype(np.float64), axis=1)
        far = (hops >= 4) & (hops_o >= 4)
        assert np.allclose(disp[far], 0.0, atol=1e-7)
        # Kulak dışa (+x sol / -x sağ) açılmış olmalı
        sign = 1.0 if side == "left" else -1.0
        assert float(sign * (v_out[masks[key], 0].mean() - v[masks[key], 0].mean())) > 0.0015


def test_front_protrusion_ambiguous_cases_unchanged():
    """Ön görünümde belirsiz durumlar (saç örtülü, tüm cilt, kopuk leke, dikey duvar) değişiklik yapmamalı."""
    w, h = 600, 800
    v, f, masks = _make_head_with_pinna_ears()
    c_front = _cam(0.0, w, h)
    blank = np.zeros((h, w, 3), dtype=np.uint8)

    # 1) Kulaklar tamamen saçla örtülü (kulak yüksekliğinde yanlarda HAIR var, cilt yok)
    seg_hair = _render_front_head_with_rotated_ears(
        v, f, masks, c_front, w, h, head_cls=HAIR, hair_top=False, draw_left=False, draw_right=False
    )
    v1, info1 = fit_ears(v, f, [View(slot="front", image=blank, seg=seg_hair)], {"front": c_front}, masks, log=None)
    assert info1["left"]["ok"] is False and info1["right"]["ok"] is False
    assert info1["left"]["rotation_deg"] == 0.0
    assert np.array_equal(v1, v)
    assert len(info1["left"]["reasons"]) > 0

    # 2) Tüm görüntü FACE_SKIN (arka plan ayrımı yok)
    seg_all = np.full((h, w), FACE_SKIN, dtype=np.uint8)
    v2, info2 = fit_ears(v, f, [View(slot="front", image=blank, seg=seg_all)], {"front": c_front}, masks, log=None)
    assert info2["left"]["ok"] is False and info2["right"]["ok"] is False
    assert np.array_equal(v2, v)

    # 3) Arka planda kafadan kopuk yüzen cilt lekesi (kulak yok)
    seg_float = _render_front_head_with_rotated_ears(
        v, f, masks, c_front, w, h, head_cls=HAIR, hair_top=False, draw_left=False, draw_right=False
    )
    cx_i, cy_i = int(c_front["cx"]), int(c_front["cy"])
    seg_float[cy_i - 30 : cy_i + 30, cx_i + 175 : cx_i + 195] = FACE_SKIN
    v3, info3 = fit_ears(v, f, [View(slot="front", image=blank, seg=seg_float)], {"front": c_front}, masks, log=None)
    assert info3["left"]["ok"] is False
    assert np.array_equal(v3, v)

    # 4) Kafa yanında kulak üstünden altına uzanan tekdüze dikey cilt duvarı (kulak çıkıntısı değil)
    seg_wall = np.full((h, w), BG, dtype=np.uint8)
    seg_wall[cy_i - 160 : cy_i + 160, cx_i - 175 : cx_i + 175] = FACE_SKIN
    v4, info4 = fit_ears(v, f, [View(slot="front", image=blank, seg=seg_wall)], {"front": c_front}, masks, log=None)
    assert info4["left"]["ok"] is False and info4["right"]["ok"] is False
    assert np.array_equal(v4, v)


def test_front_protrusion_clamps_to_20deg():
    """20° üstündeki (ör. 24°) dışa açılma PROTRUSION_MAX_DEG (20°) sınırına sıkıştırılmalı."""
    w, h = 600, 800
    v, f, masks = _make_head_with_pinna_ears()
    c_front = _cam(0.0, w, h)

    seg = _render_front_head_with_rotated_ears(
        v, f, masks, c_front, w, h, left_rot_deg=24.0, right_rot_deg=0.0, head_cls=FACE_SKIN, ear_cls=FACE_SKIN
    )
    view = View(slot="front", image=np.zeros((h, w, 3), dtype=np.uint8), seg=seg)
    _, info = fit_ears(v, f, [view], {"front": c_front}, masks, log=None)

    assert info["left"]["ok"] is True
    assert info["left"]["rotation_deg"] <= PROTRUSION_MAX_DEG + 1e-6
    assert info["left"]["rotation_deg"] >= PROTRUSION_MAX_DEG - 1.5


def test_non_uniform_scale_profile_height_and_width():
    """Profil görünümünde farklı yükseklik (1.20×) ve genişlik (0.90×) ölçekleri ayrı geri kazanılmalı."""
    w, h = 600, 800
    v, f, masks = _make_head_with_ears()
    left_ear = masks["left_ear"]
    c_prof = _cam(90.0, w, h)

    # Kafa (HAIR) + (y: 1.20×, z: 0.90×) tekbiçimli olmayan ölçekli sol kulak (FACE_SKIN)
    seg = np.full((h, w), BG, dtype=np.uint8)
    tz = float(c_prof["t"][2])
    r_head = 0.09
    rad_px = int(round(float(c_prof["f"]) * r_head / math.sqrt(tz * tz - r_head * r_head)))
    cv2.circle(seg, (int(c_prof["cx"]), int(c_prof["cy"])), rad_px, int(HAIR), -1)

    v_tgt = v.astype(np.float64).copy()
    ec = v_tgt[left_ear].mean(axis=0)
    sh_true, sw_true = 1.20, 0.90
    v_tgt[left_ear, 1] = ec[1] + sh_true * (v_tgt[left_ear, 1] - ec[1])
    v_tgt[left_ear, 2] = ec[2] + sw_true * (v_tgt[left_ear, 2] - ec[2])

    in_ear = np.zeros(len(v), dtype=bool)
    in_ear[left_ear] = True
    ear_faces = f[in_ear[f].all(axis=1)]
    uv = project_points(v_tgt, c_prof)
    cv2.fillPoly(seg, [np.round(uv[tri]).astype(np.int32) for tri in ear_faces], int(FACE_SKIN))

    view = View(slot="left90", image=np.zeros((h, w, 3), dtype=np.uint8), seg=seg)
    v_out, info = fit_ears(v, f, [view], {"left90": c_prof}, masks, log=None)

    assert info["left"]["ok"] is True
    assert SCALE_MIN <= info["left"]["scale_h"] <= SCALE_MAX
    assert SCALE_MIN <= info["left"]["scale_w"] <= SCALE_MAX
    assert abs(info["left"]["scale_h"] - sh_true) < 0.06, info["left"]
    assert abs(info["left"]["scale_w"] - sw_true) < 0.06, info["left"]

    # 3B mesh gerçekten y ekseninde ~1.20×, z ekseninde ~0.90× ölçeklenmiş olmalı
    y_span_0 = float(v[left_ear, 1].max() - v[left_ear, 1].min())
    y_span_1 = float(v_out[left_ear, 1].max() - v_out[left_ear, 1].min())
    z_span_0 = float(v[left_ear, 2].max() - v[left_ear, 2].min())
    z_span_1 = float(v_out[left_ear, 2].max() - v_out[left_ear, 2].min())
    assert abs((y_span_1 / y_span_0) - sh_true) < 0.06
    assert abs((z_span_1 / z_span_0) - sw_true) < 0.06


def test_sideburn_non_uniform_scale_and_unreliable_bottom():
    """Favori arkası tespitte alt kenar temizse scale_h kestirilmeli; alt kenar boyna bağlıysa scale_h=1 kalmalı."""
    from nose3d.ear_fit import _detect_ear_behind_sideburn

    H = W = 220
    flame = np.zeros((H, W), np.uint8)
    flame[90:140, 85:130] = 1  # h ≈ 49, w ≈ 44
    fy, fx = np.nonzero(flame)
    cu_f, cv_f = float(fx.mean()), float(fy.mean())
    d_ant, d_up = np.array([1.0, 0.0]), np.array([0.0, -1.0])

    # Durum 1: Hem üst hem alt kenar temiz, kulak %20 daha uzun ve arka kenardan %15 daha geniş
    skin_clean = np.zeros((H, W), np.uint8)
    skin_clean[20:210, 125:210] = 1
    skin_clean[85:145, 78:130] = 1  # yükseklik 60 (~1.20×), arka kenar 78 (genişlik ~52 → ~1.16×)
    det1 = _detect_ear_behind_sideburn(
        skin_clean.astype(bool), flame, (0, 0, W, H), cu_f, cv_f, d_ant, d_up, float(flame.sum()), return_dims=True
    )
    assert det1 is not None
    _, _, _, sh1, sw1 = det1
    assert 1.12 <= sh1 <= SCALE_MAX, det1
    assert 1.08 <= sw1 <= SCALE_MAX, det1

    # Durum 2: Alt kenar aşağı doğru boyun/çeneyle birleşik → yükseklik ölçeği güvenilmez (1.0 kalmalı)
    skin_neck = np.zeros((H, W), np.uint8)
    skin_neck[20:210, 125:210] = 1
    skin_neck[90:195, 78:130] = 1  # kulak aşağıya kesintisiz akıyor
    det2 = _detect_ear_behind_sideburn(
        skin_neck.astype(bool), flame, (0, 0, W, H), cu_f, cv_f, d_ant, d_up, float(flame.sum()), return_dims=True
    )
    assert det2 is not None
    _, _, _, sh2, sw2 = det2
    assert abs(sh2 - 1.0) < 1e-6, det2
    assert 1.08 <= sw2 <= SCALE_MAX, det2


def test_combined_front_protrusion_and_profile_shift_scale():
    """Ön (12° dışa açılma) + profil (+5 mm yukarı, h=1.18, w=1.10) birlikte çift sayım olmadan geri kazanılmalı."""
    w, h = 600, 800
    v, f, masks = _make_head_with_pinna_ears()
    ear_idx = masks["left_ear"]
    c_front = _cam(0.0, w, h)
    c_l90 = _cam(90.0, w, h)

    sh_true, sw_true, dy_true, rot_true = 1.18, 1.10, 0.005, 12.0
    v_gt = v.astype(np.float64).copy()
    ec = v_gt[ear_idx].mean(axis=0)
    sx_gt = math.sqrt(sh_true * sw_true)
    v_gt[ear_idx] = ec + (v_gt[ear_idx] - ec) * np.array([sx_gt, sh_true, sw_true]) + np.array([0.0, dy_true, 0.0])
    p_root = _ear_root_pivot(v_gt, ear_idx)
    v_gt[ear_idx] = _rotate_ear_points(v_gt[ear_idx], p_root, 1.0, rot_true)

    def _render(v_src: np.ndarray, cam: dict, head_cls: int, hair_top: bool) -> np.ndarray:
        seg = np.full((h, w), BG, dtype=np.uint8)
        tz = float(cam["t"][2])
        r_head = 0.09
        rad_px = int(round(float(cam["f"]) * r_head / math.sqrt(tz * tz - r_head * r_head)))
        cx_i, cy_i = int(round(float(cam["cx"]))), int(round(float(cam["cy"])))
        cv2.circle(seg, (cx_i, cy_i), rad_px, int(head_cls), -1)
        if hair_top:
            seg[(seg == head_cls) & (np.arange(h)[:, None] < cy_i - int(0.45 * rad_px))] = HAIR
        in_ear = np.zeros(len(v), dtype=bool)
        in_ear[ear_idx] = True
        uv = project_points(v_src, cam)
        cv2.fillPoly(seg, [np.round(uv[tri]).astype(np.int32) for tri in f[in_ear[f].all(axis=1)]], int(FACE_SKIN))
        return seg

    blank = np.zeros((h, w, 3), dtype=np.uint8)
    views = [
        View(slot="front", image=blank, seg=_render(v_gt, c_front, FACE_SKIN, True)),
        View(slot="left90", image=blank, seg=_render(v_gt, c_l90, HAIR, False)),
    ]
    _, info = fit_ears(v, f, views, {"front": c_front, "left90": c_l90}, masks, log=None)

    assert info["left"]["ok"] is True, info["left"]
    assert abs(info["left"]["shift_mm"][1] - 5.0) < 1.5, info["left"]
    assert abs(info["left"]["scale_h"] - sh_true) < 0.06, info["left"]
    assert abs(info["left"]["scale_w"] - sw_true) < 0.06, info["left"]
    assert abs(info["left"]["rotation_deg"] - rot_true) <= 3.0, info["left"]
    assert "left90" in info["left"]["used_views"] and "front" in info["left"]["used_views"]


def test_symmetrize_mirrors_and_limits_vertical_gap():
    """Bir kulak yukarıda kalmasın: tek tarafta prof_ok varsa aynalanır; iki tarafta varsa dikey fark ≤ 3 mm."""
    import numpy as np
    from nose3d.ear_fit import _symmetrize_ears
    v = np.zeros((6, 3)); f = np.array([[0, 1, 2], [3, 4, 5]])
    masks = {"left_ear": np.array([0, 1, 2]), "right_ear": np.array([3, 4, 5])}
    info = {
        "left": {"ok": True, "prof_ok": True, "shift_mm": [2.0, 6.0, -3.0]},
        "right": {"ok": False, "prof_ok": False, "shift_mm": [0, 0, 0]},
    }
    out, info = _symmetrize_ears(v, v.copy(), f, masks, info)
    assert np.allclose(out[3:] * 1000, [-2.0, 6.0, -3.0])
    assert np.allclose(out[:3], 0.0)
    info2 = {
        "left": {"ok": True, "prof_ok": True, "shift_mm": [0, 7.0, 0]},
        "right": {"ok": True, "prof_ok": True, "shift_mm": [0, -3.0, 0]},
    }
    out2, _ = _symmetrize_ears(v, v.copy(), f, masks, info2)
    gap = (7.0 + out2[0, 1] * 1000) - (-3.0 + out2[3, 1] * 1000)
    assert abs(gap - EAR_SYM_MAX_DY_MM) < 1e-6


def test_symmetrize_prof_ok_mirroring_and_scale():
    """prof_ok tabanlı aynalama: karşı tarafta yalnız çıkıntı (ok=True, prof_ok=False) olsa da kayma+ölçek aynalanmalı."""
    from nose3d.ear_fit import _symmetrize_ears

    v, f, masks = _make_head_with_pinna_ears()
    l_idx, r_idx = masks["left_ear"], masks["right_ear"]

    # Durum 1: Sol prof_ok=True, sağda yalnız çıkıntı çalıştı (ok=True, prof_ok=False)
    info = {
        "left": {"ok": True, "prof_ok": True, "shift_mm": [2.0, -4.0, -6.0], "scale_h": 1.18, "scale_w": 0.90},
        "right": {"ok": True, "prof_ok": False, "shift_mm": [0.0, 0.0, 0.0], "scale_h": 1.0, "scale_w": 1.0},
    }
    out, info_out = _symmetrize_ears(v, v.copy(), f, masks, info)

    # Sağ kulak merkezi (-2, -4, -6) mm kaymalı; sol kulak değişmemeli
    r_shift_mm = (out[r_idx].mean(axis=0) - v[r_idx].mean(axis=0)) * 1000.0
    assert np.allclose(r_shift_mm, [-2.0, -4.0, -6.0], atol=1e-2), r_shift_mm
    assert np.allclose(out[l_idx], v[l_idx], atol=1e-7)

    # Sağ kulağın Y (scale_h=1.18) ve Z (scale_w=0.90) ölçekleri aynalanmış olmalı
    y_ratio = float((out[r_idx, 1].max() - out[r_idx, 1].min()) / (v[r_idx, 1].max() - v[r_idx, 1].min()))
    z_ratio = float((out[r_idx, 2].max() - out[r_idx, 2].min()) / (v[r_idx, 2].max() - v[r_idx, 2].min()))
    assert abs(y_ratio - 1.18) < 1e-3, y_ratio
    assert abs(z_ratio - 0.90) < 1e-3, z_ratio
    assert info_out["right"]["mirrored_from_other_side"] is True
    assert info_out["right"]["prof_ok"] is False

    # Durum 2: İki tarafta da prof_ok=False (yalnız ok=True) → hiçbir kayma uygulanmamalı
    info_none = {
        "left": {"ok": True, "prof_ok": False, "shift_mm": [0.0, 5.0, 0.0], "scale_h": 1.15, "scale_w": 1.10},
        "right": {"ok": True, "prof_ok": False, "shift_mm": [0.0, 0.0, 0.0], "scale_h": 1.0, "scale_w": 1.0},
    }
    out_none, _ = _symmetrize_ears(v, v.copy(), f, masks, info_none)
    assert np.array_equal(out_none, v)

    # Durum 3: Uçtan uca fit_ears — solda profil + ön, sağda yalnız ön çıkıntı (ok=True, prof_ok=False)
    w, h = 600, 800
    c_front = _cam(0.0, w, h)
    c_l90 = _cam(90.0, w, h)
    seg_front = _render_front_head_with_rotated_ears(
        v, f, masks, c_front, w, h, left_rot_deg=10.0, right_rot_deg=10.0, head_cls=FACE_SKIN, ear_cls=FACE_SKIN
    )
    seg_l90 = _render_head_and_ear_seg(
        v, f, l_idx, c_l90, w, h, shift_m=np.array([0.0, -0.004, -0.006]), scale=1.12
    )
    blank = np.zeros((h, w, 3), dtype=np.uint8)
    views = [View(slot="front", image=blank, seg=seg_front), View(slot="left90", image=blank, seg=seg_l90)]
    _, info_e2e = fit_ears(v, f, views, {"front": c_front, "left90": c_l90}, masks, log=None)
    assert info_e2e["left"]["prof_ok"] is True
    assert info_e2e["right"]["ok"] is True
    assert info_e2e["right"]["prof_ok"] is False
    assert info_e2e["right"].get("mirrored_from_other_side") is True
    assert abs(info_e2e["right"]["shift_mm"][2] - info_e2e["left"]["shift_mm"][2]) < 0.1


def test_symmetrize_limits_dy_and_dz_to_midpoint():
    """İki taraf da prof_ok ise |dy| ≤ 3 mm ve |dz| ≤ 4 mm olacak biçimde orta noktaya çekilmeli."""
    from nose3d.ear_fit import _symmetrize_ears

    v = np.zeros((6, 3), dtype=np.float64)
    f = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    masks = {"left_ear": np.array([0, 1, 2]), "right_ear": np.array([3, 4, 5])}
    info = {
        "left": {"ok": True, "prof_ok": True, "shift_mm": [0.0, 6.0, -8.0]},
        "right": {"ok": True, "prof_ok": True, "shift_mm": [0.0, -4.0, 2.0]},
    }
    out, info_out = _symmetrize_ears(v, v.copy(), f, masks, info)

    y_l = 6.0 + out[0, 1] * 1000.0
    y_r = -4.0 + out[3, 1] * 1000.0
    z_l = -8.0 + out[0, 2] * 1000.0
    z_r = 2.0 + out[3, 2] * 1000.0

    # Orta noktalar korunmalı (y_mid = 1.0, z_mid = -3.0) ve farklar sınırlara çekilmeli
    assert abs((y_l - y_r) - EAR_SYM_MAX_DY_MM) < 1e-6, (y_l, y_r)
    assert abs(0.5 * (y_l + y_r) - 1.0) < 1e-6, (y_l, y_r)
    assert abs(abs(z_l - z_r) - EAR_SYM_MAX_DZ_MM) < 1e-6, (z_l, z_r)
    assert abs(0.5 * (z_l + z_r) - (-3.0)) < 1e-6, (z_l, z_r)
    assert abs(info_out["left"]["shift_mm"][2] - info_out["right"]["shift_mm"][2]) <= EAR_SYM_MAX_DZ_MM + 1e-6


def test_vertical_shift_clamp_and_front_verification():
    """Dikey kayma |shift_y| ≤ 7 mm ile sınırlandırılmalı; ön görünümde BG/HAIR'a taşan yukarı kayma azaltılmalı."""
    w, h = 600, 800
    v, f, masks = _make_head_with_pinna_ears()
    left_ear = masks["left_ear"]
    c_prof = _cam(90.0, w, h)
    c_front = _cam(0.0, w, h)
    blank = np.zeros((h, w, 3), dtype=np.uint8)

    # 1) Profilde +20 mm yukarı ve -20 mm aşağı kayma |shift_y| ≤ 7 mm sınırına sıkıştırılmalı
    for sign in (1.0, -1.0):
        seg_p = _render_head_and_ear_seg(
            v, f, left_ear, c_prof, w, h, shift_m=np.array([0.0, sign * 0.020, 0.0]), scale=1.0
        )
        _, info_c = fit_ears(v, f, [View(slot="left90", image=blank, seg=seg_p)], {"left90": c_prof}, masks, log=None)
        assert info_c["left"]["prof_ok"] is True
        assert abs(info_c["left"]["shift_mm"][1]) <= MAX_APPLY_SHIFT_Y_MM + 1e-3, info_c["left"]
        assert abs(info_c["left"]["shift_mm"][1] - sign * MAX_APPLY_SHIFT_Y_MM) < 0.2, info_c["left"]

    # 2) Ön görünüm doğrulaması (BG): profil +6.5 mm yukarı diyor ama ön fotoğrafta gerçek kulak dy=0'da (üstü BG)
    seg_p_up = _render_head_and_ear_seg(
        v, f, left_ear, c_prof, w, h, shift_m=np.array([0.0, 0.0065, 0.0]), scale=1.0
    )
    seg_front_bg = _render_front_head_with_rotated_ears(
        v, f, masks, c_front, w, h, left_rot_deg=0.0, right_rot_deg=0.0, head_cls=FACE_SKIN, ear_cls=FACE_SKIN
    )
    views_bg = [
        View(slot="front", image=blank, seg=seg_front_bg),
        View(slot="left90", image=blank, seg=seg_p_up),
    ]
    _, info_bg = fit_ears(v, f, views_bg, {"front": c_front, "left90": c_prof}, masks, log=None)
    assert info_bg["left"]["prof_ok"] is True
    assert info_bg["left"]["shift_mm"][1] <= 2.0, info_bg["left"]
    assert any(r.startswith("front-y:") for r in info_bg["left"]["reasons"]), info_bg["left"]

    # 3) Ön görünüm doğrulaması (HAIR): gerçek kulağın hemen üstünde saç (HAIR) varken yukarı kayma azaltılmalı
    seg_front_hair = _render_front_head_with_rotated_ears(
        v, f, masks, c_front, w, h, left_rot_deg=0.0, right_rot_deg=0.0, head_cls=HAIR, hair_top=False, ear_cls=FACE_SKIN
    )
    views_hair = [
        View(slot="front", image=blank, seg=seg_front_hair),
        View(slot="left90", image=blank, seg=seg_p_up),
    ]
    _, info_hair = fit_ears(v, f, views_hair, {"front": c_front, "left90": c_prof}, masks, log=None)
    assert info_hair["left"]["prof_ok"] is True
    assert info_hair["left"]["shift_mm"][1] <= 2.0, info_hair["left"]
    assert any(r.startswith("front-y:") for r in info_hair["left"]["reasons"]), info_hair["left"]


def test_sideburn_relaxed_band_and_min_pixels():
    """Şakakta saç nedeniyle dar bantta (0.20h–0.90h, ~20 px) kalan ten favori çizgisi olarak algılanmalı."""
    from nose3d.ear_fit import _detect_ear_behind_sideburn

    H = W = 200
    flame = np.zeros((H, W), np.uint8)
    flame[90:140, 85:130] = 1  # h ≈ 48, b_hi ≈ 24
    fy, fx = np.nonzero(flame)
    cu_f, cv_f = float(fx.mean()), float(fy.mean())

    # Şakakta saç yüzünden yalnız b_hi + 0.25h..0.40h (y=72..78) aralığında ~21 ten pikseli kalıyor
    # (eski 0.45h–1.1h bandı ve 30 px eşiği bunu 'yan4' ile eliyordu)
    skin = np.zeros((H, W), np.uint8)
    skin[72:79, 120:123] = 1   # şakak şeridinde 7×3 = 21 piksel (≥ 15, < 30)
    skin[85:190, 120:195] = 1  # yanak teni
    skin[95:145, 80:125] = 1   # kulak teni (5 px aşağıda)

    det = _detect_ear_behind_sideburn(
        skin.astype(bool), flame, (0, 0, W, H), cu_f, cv_f, np.array([1.0, 0.0]), np.array([0.0, -1.0]), float(flame.sum())
    )
    assert det is not None
    _, cv, _ = det
    assert abs((cv - cv_f) - 5.0) < 4.0


def test_face_skin_ear_with_body_skin_neck_detected_cleanly():
    """Kulak+yanak FACE_SKIN iken kulak arkasında/altında BODY_SKIN boyun bulunması yarımada tespitini bozmamalı."""
    w, h = 600, 800
    v, f, masks = _make_head_with_ears()
    left_ear = masks["left_ear"]
    c_prof = _cam(90.0, w, h)

    shift_true_m = np.array([0.0, 0.003, -0.004], dtype=np.float64)
    seg = _render_head_and_ear_seg(v, f, left_ear, c_prof, w, h, shift_m=shift_true_m, scale=1.0)
    ys_e, xs_e = np.nonzero(seg == FACE_SKIN)
    u_front = int(xs_e.min()) + 4
    v_mid = int(ys_e.mean())
    # Ön yanak FACE_SKIN (kulağa bitişik), kulağın arka-altında ise BODY_SKIN boyun (kisi3/kisi12 profil maskesi)
    seg[(seg == HAIR) & (np.arange(w)[None, :] <= u_front)] = FACE_SKIN
    neck_zone = (seg == HAIR) & (np.arange(h)[:, None] >= v_mid) & (np.arange(w)[None, :] > u_front)
    seg[neck_zone] = BODY_SKIN

    view = View(slot="left90", image=np.zeros((h, w, 3), dtype=np.uint8), seg=seg)
    _, info = fit_ears(v, f, [view], {"left90": c_prof}, masks, log=None)

    assert info["left"]["prof_ok"] is True, info["left"]
    shift_rec_mm = np.array(info["left"]["shift_mm"], dtype=np.float64)
    assert float(np.linalg.norm(shift_rec_mm - shift_true_m * 1000.0)) < 3.0, (shift_rec_mm, shift_true_m * 1000.0)


def test_profile_failed_rejects_oblique_45_fallback():
    """90° profil görünümü varken kulak bulunamadıysa (saç örtülü), kısaltılmış 45° görünüm kulağı fırlatmamalı."""
    w, h = 600, 800
    v, f, masks = _make_head_with_ears()
    left_ear = masks["left_ear"]
    c_90 = _cam(90.0, w, h)
    c_50 = _cam(50.0, w, h)  # cos ≈ 0.76 < 0.78 (eğik görünüm)
    blank = np.zeros((h, w, 3), dtype=np.uint8)

    # 90° profilde kulak saçla örtülü (tespit başarısız); 50° eğik görünümde kayık cilt yaması var
    seg_90 = _render_head_and_ear_seg(v, f, left_ear, c_90, w, h, draw_ear=False)
    seg_50 = _render_head_and_ear_seg(
        v, f, left_ear, c_50, w, h, shift_m=np.array([0.0, 0.008, -0.008]), scale=1.0
    )
    views = [View(slot="left90", image=blank, seg=seg_90), View(slot="left45", image=blank, seg=seg_50)]
    v_out, info = fit_ears(v, f, views, {"left90": c_90, "left45": c_50}, masks, log=None)

    assert info["left"]["prof_ok"] is False, info["left"]
    assert "profil-basarisiz-egik-atlandi" in info["left"]["reasons"], info["left"]
    assert np.array_equal(v_out, v)


def test_sideburn_ignores_disconnected_temple_blob():
    """Favori arkası tespitte kulağın üstündeki kopuk şakak/alın ten parçası kulağı yukarı çekmemeli."""
    from nose3d.ear_fit import _detect_ear_behind_sideburn

    H = W = 220
    flame = np.zeros((H, W), np.uint8)
    flame[95:145, 85:130] = 1
    fy, fx = np.nonzero(flame)
    cu_f, cv_f = float(fx.mean()), float(fy.mean())

    skin = np.zeros((H, W), np.uint8)
    skin[20:200, 125:205] = 1   # yüz/şakak teni (favori x=125)
    skin[95:145, 85:130] = 1    # gerçek kulak (FLAME ile aynı yükseklikte, kayma ≈ 0)
    skin[74:82, 95:115] = 1     # kulağın üstünde saçla ayrılmış kopuk şakak teni lekesi

    det = _detect_ear_behind_sideburn(
        skin.astype(bool), flame, (0, 0, W, H), cu_f, cv_f, np.array([1.0, 0.0]), np.array([0.0, -1.0]), float(flame.sum())
    )
    assert det is not None
    _, cv, _ = det
    assert abs(cv - cv_f) < 3.0, (cv, cv_f)
