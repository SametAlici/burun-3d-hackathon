"""Boyun daraltma (taper_neck) birim testleri.

Sentetik genişleyen silindir / eliptik boyun mesh'leri ve sahte FLAME/MediaPipe maskeleriyle:
- Alt halkaların ≤ 1.05× referans yarıçapa çekildiğini,
- Üst halkaların ve korunan bölgelerin (face/lips/ears/scalp) hiç oynamadığını,
- Hiçbir köşenin y koordinatının değişmediğini,
- İsteğe bağlı ön görünüm .seg (BODY_SKIN=2) ölçümünün ihtiyatlı min() davranışını,
- Geçersiz girdilerde asla istisna fırlatılmadığını doğrular.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nose3d.neck import (  # noqa: E402
    BLEND_SPAN_M,
    BLEND_START_M,
    MAX_FLARE_RATIO,
    SUBMENTAL_MAX_PULL_M,
    taper_neck,
    trim_submental_from_profiles,
)

# MediaPipe segmentasyon sınıfları (torch bağımlılığı olmadan doğrudan sabitlerle uyumlu)
BG = 0
HAIR = 1
BODY_SKIN = 2
FACE_SKIN = 3
CLOTHES = 4

_C_FLIP = np.diag([1.0, -1.0, -1.0])


def _make_cam(yaw_deg: float = 0.0, w: int = 600, h: int = 800, tz: float = 0.55, ty: float = 0.14) -> dict:
    """fit_fast kamera konvansiyonunda deterministik iğne-deliği kamera sözlüğü."""
    th = math.radians(-yaw_deg)
    Ry = np.array(
        [
            [math.cos(th), 0.0, math.sin(th)],
            [0.0, 1.0, 0.0],
            [-math.sin(th), 0.0, math.cos(th)],
        ],
        dtype=np.float64,
    )
    return {
        "R": (_C_FLIP @ Ry).tolist(),
        "t": [0.0, ty, tz],
        "f": 0.9 * max(w, h),
        "cx": w / 2.0,
        "cy": h / 2.0,
    }


def _project_np(pts: np.ndarray, cam: dict) -> np.ndarray:
    Xc = pts @ np.asarray(cam["R"], dtype=np.float64).T + np.asarray(cam["t"], dtype=np.float64)
    z = np.clip(Xc[:, 2], 1e-3, None)
    return np.stack([cam["f"] * Xc[:, 0] / z + cam["cx"], cam["f"] * Xc[:, 1] / z + cam["cy"]], axis=1)


def _make_flared_cylinder_mesh(
    chin_y: float = -0.10,
    rx_ref: float = 0.055,
    rz_ref: float = 0.055,
    rx_bot: float = 0.115,
    rz_bot: float = 0.105,
    n_seg: int = 48,
    step_y: float = 0.005,
    neck_len: float = 0.120,
    center_fn=None,
    dtype=np.float32,
):
    """Üstte baş/yüz/kulak/saç, altta omuzlara doğru genişleyen boyun silindir mesh'i üretir.

    Dönüş: (verts, faces, masks, ring_meta)
    """
    if center_fn is None:
        center_fn = lambda d: (0.0, 0.0)

    angles = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    # Üst korunan halkalar (scalp, kulak, face, lips — çene hizası chin_y ve üstü)
    y_upper = [chin_y + 0.10, chin_y + 0.06, chin_y + 0.03, chin_y]
    # Boyun halkaları (çeneden aşağı step_y adımlarla neck_len'e kadar)
    n_neck_rings = int(round(neck_len / step_y))
    depths_neck = [step_y * (k + 1) for k in range(n_neck_rings)]

    verts_list: list[np.ndarray] = []
    ring_meta: list[dict] = []

    def add_ring(y_val: float, rx: float, rz: float, cx: float, cz: float, tag: str, depth: float):
        start = len(verts_list) * n_seg
        ring = np.stack([cx + rx * cos_a, np.full(n_seg, y_val), cz + rz * sin_a], axis=1)
        verts_list.append(ring)
        ring_meta.append(
            {
                "tag": tag,
                "y": y_val,
                "depth": depth,
                "cx": cx,
                "cz": cz,
                "rx": rx,
                "rz": rz,
                "idx": np.arange(start, start + n_seg, dtype=np.int64),
            }
        )

    # Baş/yüz halkaları
    for idx_u, y_u in enumerate(y_upper):
        tag = ("scalp", "face_ear", "lips", "chin")[idx_u]
        cx0, cz0 = center_fn(0.0)
        add_ring(y_u, rx_ref * 1.15, rz_ref * 1.15, cx0, cz0, tag, chin_y - y_u)

    # Boyun halkaları: d <= 0.030 m sabit (rx_ref, rz_ref); aşağıda doğrusal genişleme (flare)
    for d in depths_neck:
        cx, cz = center_fn(d)
        if d <= 0.030 + 1e-9:
            rx, rz = rx_ref, rz_ref
        else:
            frac = (d - 0.030) / max(neck_len - 0.030, 1e-6)
            rx = rx_ref + (rx_bot - rx_ref) * frac
            rz = rz_ref + (rz_bot - rz_ref) * frac
        add_ring(chin_y - d, rx, rz, cx, cz, "neck", d)

    verts = np.concatenate(verts_list, axis=0).astype(dtype)

    # Ardışık halkaları üçgen şeritlerle bağla
    faces_list: list[list[int]] = []
    total_rings = len(ring_meta)
    for r in range(total_rings - 1):
        base0 = r * n_seg
        base1 = (r + 1) * n_seg
        for k in range(n_seg):
            kn = (k + 1) % n_seg
            a, b = base0 + k, base0 + kn
            c, d_v = base1 + k, base1 + kn
            faces_list.append([a, c, b])
            faces_list.append([b, c, d_v])
    faces = np.asarray(faces_list, dtype=np.int64)

    # Sahte FLAME maskeleri
    scalp_idx = ring_meta[0]["idx"]
    mid_ring = ring_meta[1]["idx"]
    left_ear_idx = mid_ring[verts[mid_ring, 0] > rx_ref * 0.8]
    right_ear_idx = mid_ring[verts[mid_ring, 0] < -rx_ref * 0.8]
    lips_idx = ring_meta[2]["idx"][verts[ring_meta[2]["idx"], 2] > 0.0]
    face_idx = np.unique(
        np.concatenate(
            [
                ring_meta[1]["idx"][verts[ring_meta[1]["idx"], 2] >= 0.0],
                ring_meta[2]["idx"],
                ring_meta[3]["idx"],
            ]
        )
    )
    # Son halka yalnız boundary'de olsun (boundary'nin de boyunla birlikte daraldığını test etmek için)
    neck_idx = np.concatenate([m["idx"] for m in ring_meta[4:-1]])
    boundary_idx = ring_meta[-1]["idx"]

    masks = {
        "scalp": scalp_idx,
        "left_ear": left_ear_idx,
        "right_ear": right_ear_idx,
        "lips": lips_idx,
        "face": face_idx,
        "neck": neck_idx,
        "boundary": boundary_idx,
    }
    return verts, faces, masks, ring_meta


def test_flared_cylinder_clamped_upper_unchanged_y_preserved():
    """Genişleyen silindir: alt yarıçap ≤ 1.05× ref, üst halkalar ve y koordinatı değişmez."""
    r_ref = 0.055
    verts, faces, masks, ring_meta = _make_flared_cylinder_mesh(
        rx_ref=r_ref, rz_ref=r_ref, rx_bot=0.115, rz_bot=0.115, dtype=np.float32
    )
    verts_orig = verts.copy()

    new_v, info = taper_neck(verts, faces, masks, log=None)

    # Girdi dizisi yerinde değiştirilmemeli ve dtype korunmalı
    assert np.array_equal(verts, verts_orig)
    assert new_v.dtype == np.float32
    assert new_v.shape == verts.shape

    # Dönüş bilgisi sözleşmesi
    assert info["applied"] is True
    assert info["rings"] >= 10
    assert info["max_shrink_mm"] > 45.0

    # Hiçbir köşenin y koordinatı değişmemeli
    assert np.array_equal(new_v[:, 1], verts[:, 1])

    # Korunan bölgeler (face, lips, kulaklar, scalp) sıfır hareket
    for key in ("face", "lips", "left_ear", "right_ear", "scalp"):
        assert np.array_equal(new_v[masks[key]], verts[masks[key]]), f"{key} hareket etti"

    # Üst boyun halkaları (çeneden ≤ 1.5 cm aşağı) birebir sabit kalmalı
    assert abs(BLEND_START_M - 0.015) < 1e-9
    for m in ring_meta:
        if m["tag"] == "neck" and m["depth"] <= BLEND_START_M + 1e-6:
            assert np.allclose(new_v[m["idx"]], verts[m["idx"]], atol=1e-7), f"Üst halka {m['depth']} değişti"

    # Smoothstep geçiş bölgesi (1.5–3.0 cm arası): yumuşak geçiş bandında en az 1 halka olmalı
    trans_rings = [
        m for m in ring_meta
        if m["tag"] == "neck" and (BLEND_START_M + 0.002) < m["depth"] < (BLEND_START_M + BLEND_SPAN_M - 0.002)
    ]
    assert len(trans_rings) >= 1
    for m in trans_rings:
        r_old = np.hypot(verts[m["idx"], 0], verts[m["idx"], 2]).mean()
        r_new = np.hypot(new_v[m["idx"], 0], new_v[m["idx"], 2]).mean()
        if r_old > MAX_FLARE_RATIO * r_ref + 1e-4:
            assert MAX_FLARE_RATIO * r_ref < r_new < r_old

    # Alt halkalar (≥ 3.0 cm aşağı, en alttaki boundary dahil): yarıçap ≤ 1.05× referans
    lower_rings = [
        m for m in ring_meta
        if m["tag"] == "neck" and m["depth"] >= BLEND_START_M + BLEND_SPAN_M - 1e-6
    ]
    assert len(lower_rings) >= 5
    for m in lower_rings:
        r_after = np.hypot(new_v[m["idx"], 0], new_v[m["idx"], 2])
        assert float(r_after.max()) <= MAX_FLARE_RATIO * r_ref + 1e-5, (
            f"depth={m['depth']:.3f}: max r={r_after.max():.5f} > {MAX_FLARE_RATIO * r_ref:.5f}"
        )


def test_elliptical_and_tilted_neck_separate_rx_rz():
    """Eliptik ve eğimli boyun: x ve z yarıçapları halka merkezi etrafında ayrı kısıtlanır."""
    rx_ref, rz_ref = 0.050, 0.068
    center_fn = lambda d: (0.012 + 0.05 * d, -0.025 + 0.08 * d)
    verts, faces, masks, ring_meta = _make_flared_cylinder_mesh(
        rx_ref=rx_ref,
        rz_ref=rz_ref,
        rx_bot=0.110,
        rz_bot=0.115,
        center_fn=center_fn,
        dtype=np.float64,
    )

    new_v, info = taper_neck(verts, faces, masks, log=None)

    assert info["applied"] is True
    assert np.array_equal(new_v[:, 1], verts[:, 1])

    rx_lim = MAX_FLARE_RATIO * rx_ref
    rz_lim = MAX_FLARE_RATIO * rz_ref

    lower = [m for m in ring_meta if m["tag"] == "neck" and m["depth"] >= BLEND_START_M + BLEND_SPAN_M]
    assert len(lower) >= 5
    for m in lower:
        pts = new_v[m["idx"]]
        dx = pts[:, 0] - m["cx"]
        dz = pts[:, 2] - m["cz"]
        ell = np.hypot(dx / rx_lim, dz / rz_lim)
        assert float(ell.max()) <= 1.0 + 5e-3
        assert float(np.abs(dx).max()) <= rx_lim + 5e-4
        assert float(np.abs(dz).max()) <= rz_lim + 5e-4
        # z yarıçapı x yarıçapından ayrı korunduğunu doğrula (dairesel kısıt yapılsaydı z de rx_lim'e düşerdi)
        assert float(np.abs(dz).max()) > rx_lim + 0.010


def test_straight_cylinder_not_modified():
    """Genişlemeyen düz silindirde hiçbir köşe daraltılmaz ve applied=False döner."""
    r = 0.055
    verts, faces, masks, _ = _make_flared_cylinder_mesh(
        rx_ref=r, rz_ref=r, rx_bot=r, rz_bot=r, dtype=np.float32
    )
    new_v, info = taper_neck(verts, faces, masks, log=None)

    assert info["applied"] is False
    assert info["max_shrink_mm"] == 0.0
    assert info["rings"] >= 10
    assert np.array_equal(new_v, verts)


def _render_front_neck_seg(
    cam: dict,
    w: int,
    h: int,
    chin_y: float,
    rx_photo: float,
    side_cls: int = BG,
) -> np.ndarray:
    """Ön görünüm için sentetik MediaPipe segmentasyon maskesi üretir (BODY_SKIN=2 boyun şeridi)."""
    seg = np.full((h, w), BG, dtype=np.uint8)
    # Çeneden 0.5 cm – 11 cm aşağısına kadar boyun şeridi çiz
    pts = np.array(
        [
            [-rx_photo, chin_y - 0.005, 0.0],
            [rx_photo, chin_y - 0.005, 0.0],
            [-rx_photo, chin_y - 0.110, 0.0],
            [rx_photo, chin_y - 0.110, 0.0],
        ],
        dtype=np.float64,
    )
    uv = _project_np(pts, cam)
    x0 = max(0, int(round(min(uv[0, 0], uv[2, 0]))))
    x1 = min(w - 1, int(round(max(uv[1, 0], uv[3, 0]))))
    y0 = max(0, int(round(min(uv[0, 1], uv[1, 1]))))
    y1 = min(h - 1, int(round(max(uv[2, 1], uv[3, 1]))))

    if side_cls != BG:
        # Boyun yanlarına saç/kıyafet örtüsü ekle
        seg[y0 : y1 + 1, max(0, x0 - 40) : min(w, x1 + 41)] = side_cls
    seg[y0 : y1 + 1, x0 : x1 + 1] = BODY_SKIN
    # Üstüne yüz cildi yerleştir
    seg[max(0, y0 - 120) : y0, max(0, x0 - 20) : min(w, x1 + 21)] = FACE_SKIN
    return seg


def test_front_view_seg_narrower_neck_uses_min_radius():
    """Ön görünümde gerçek boyun FLAME'den darsa min(referans, ölçülen) kullanılır."""
    chin_y = -0.10
    rx_geom, rz_geom = 0.060, 0.060
    rx_real = 0.048
    verts, faces, masks, ring_meta = _make_flared_cylinder_mesh(
        chin_y=chin_y, rx_ref=rx_geom, rz_ref=rz_geom, rx_bot=0.115, rz_bot=0.115
    )

    w, h = 600, 800
    cam = _make_cam(yaw_deg=0.0, w=w, h=h)
    seg = _render_front_neck_seg(cam, w, h, chin_y, rx_photo=rx_real, side_cls=BG)
    view = SimpleNamespace(slot="front", seg=seg, image=np.zeros((h, w, 3), dtype=np.uint8), yaw=0.0)

    new_v, info = taper_neck(verts, faces, masks, views=[view], cameras={"front": cam}, log=None)

    assert info["applied"] is True
    assert info["used_photo"] is True
    assert info["measured_rx_mm"] is not None
    assert abs(info["measured_rx_mm"] - rx_real * 1000.0) < 2.0
    assert np.array_equal(new_v[:, 1], verts[:, 1])

    # Alt halkaların x yarıçapı ölçülen dar boyna göre ≤ 1.05 * rx_real olmalı; z yarıçapı geometrik ref'te kalmalı
    bot = ring_meta[-1]["idx"]
    rx_after = float(np.abs(new_v[bot, 0]).max())
    rz_after = float(np.abs(new_v[bot, 2]).max())
    assert rx_after <= MAX_FLARE_RATIO * rx_real + 0.002
    assert rx_after < rx_geom - 0.005
    assert abs(rz_after - MAX_FLARE_RATIO * rz_geom) < 0.002

    # Üst halkalar (≤ 1.5 cm) hâlâ değişmemiş olmalı
    for m in ring_meta:
        if m["tag"] == "neck" and m["depth"] <= BLEND_START_M + 1e-6:
            assert np.allclose(new_v[m["idx"]], verts[m["idx"]], atol=1e-7)


def test_front_view_seg_conservative_guards():
    """Ön fotoğrafta geniş boyun, saç örtmesi veya yan profil güvenle atlanır."""
    chin_y = -0.10
    rx_geom = 0.055
    verts, faces, masks, ring_meta = _make_flared_cylinder_mesh(
        chin_y=chin_y, rx_ref=rx_geom, rz_ref=rx_geom, rx_bot=0.110, rz_bot=0.110
    )
    w, h = 600, 800
    cam_front = _make_cam(yaw_deg=0.0, w=w, h=h)

    # 1) Fotoğraftaki boyun FLAME'den daha geniş → min() gereği geometrik referans korunur, genişletilmez
    seg_wide = _render_front_neck_seg(cam_front, w, h, chin_y, rx_photo=0.072, side_cls=BG)
    v_wide = SimpleNamespace(slot="front", seg=seg_wide, yaw=0.0)
    out_w, info_w = taper_neck(verts, faces, masks, views=[v_wide], cameras={"front": cam_front}, log=None)
    assert info_w["applied"] is True
    assert info_w["used_photo"] is False
    assert float(np.abs(out_w[ring_meta[-1]["idx"], 0]).max()) <= MAX_FLARE_RATIO * rx_geom + 1e-4

    # 2) Uzun saç boyun kenarlarını örtüyor (BG yerine HAIR komşuluğu) → ölçüm güvenilmez, atlanır
    seg_hair = _render_front_neck_seg(cam_front, w, h, chin_y, rx_photo=0.042, side_cls=HAIR)
    v_hair = SimpleNamespace(slot="front", seg=seg_hair, yaw=0.0)
    out_h, info_h = taper_neck(verts, faces, masks, views=[v_hair], cameras={"front": cam_front}, log=None)
    assert info_h["applied"] is True
    assert info_h["measured_rx_mm"] is None
    assert info_h["used_photo"] is False
    assert abs(float(np.abs(out_h[ring_meta[-1]["idx"], 0]).max()) - MAX_FLARE_RATIO * rx_geom) < 1e-3

    # 3) Yan profil kamerası yanlışlıkla "front" slotuna verilse bile geometrik cos kontrolü reddeder
    cam_side = _make_cam(yaw_deg=90.0, w=w, h=h)
    seg_narrow = _render_front_neck_seg(cam_front, w, h, chin_y, rx_photo=0.045, side_cls=BG)
    v_side = SimpleNamespace(slot="front", seg=seg_narrow, yaw=0.0)
    _, info_s = taper_neck(verts, faces, masks, views=[v_side], cameras={"front": cam_side}, log=None)
    assert info_s["measured_rx_mm"] is None
    assert info_s["used_photo"] is False


def test_overlapping_protected_masks_never_move():
    """Korunan maske köşeleri neck/boundary içine karışmış olsa bile asla hareket etmez."""
    verts, faces, masks, ring_meta = _make_flared_cylinder_mesh(
        rx_ref=0.055, rz_ref=0.055, rx_bot=0.115, rz_bot=0.115
    )
    # Alt boyun halkasından birkaç köşeyi kasıtlı olarak scalp ve left_ear içine ekle
    bot_idx = ring_meta[-1]["idx"]
    locked = bot_idx[:6]
    masks = dict(masks)
    masks["scalp"] = np.concatenate([masks["scalp"], locked[:3]])
    masks["left_ear"] = np.concatenate([masks["left_ear"], locked[3:]])

    new_v, info = taper_neck(verts, faces, masks, log=None)
    assert info["applied"] is True
    assert np.array_equal(new_v[locked], verts[locked])
    # Aynı halkadaki korunmayan köşeler daraltılmış olmalı
    unlocked = bot_idx[6:]
    assert float(np.hypot(new_v[unlocked, 0], new_v[unlocked, 2]).max()) <= MAX_FLARE_RATIO * 0.055 + 1e-4


def test_invalid_inputs_never_raise():
    """Eksik, bozuk, NaN veya boş girdilerde istisna fırlatılmaz."""
    verts, faces, masks, _ = _make_flared_cylinder_mesh()

    def bad_log(_msg):
        raise RuntimeError("log arızası")

    cases = [
        (None, faces, masks, None, None),
        (np.zeros((0, 3), dtype=np.float32), faces, masks, None, None),
        (np.zeros((10, 2), dtype=np.float32), faces, masks, None, None),
        (np.full_like(verts, np.nan), faces, masks, None, None),
        (verts, faces, None, None, None),
        (verts, faces, {}, None, None),
        (verts, faces, {"neck": masks["neck"]}, None, None),  # face/lips yok → çene bulunamaz
        (verts, faces, {"face": masks["face"]}, None, None),  # neck yok
    ]
    for v_c, f_c, m_c, views_c, cams_c in cases:
        out, info = taper_neck(v_c, f_c, m_c, views=views_c, cameras=cams_c, log=bad_log)
        assert info["applied"] is False
        assert info["max_shrink_mm"] == 0.0
        assert isinstance(info["rings"], int)
        if v_c is None:
            assert out is None
        else:
            assert out.shape == v_c.shape

    # Bozuk görüş / kamera nesneleri geometrik daraltmayı bozmamalı
    bad_views = [SimpleNamespace(slot="front", seg="gecersiz"), object()]
    bad_cams = {"front": {"R": "bozuk"}}
    out_ok, info_ok = taper_neck(verts, faces, masks, views=bad_views, cameras=bad_cams, log=bad_log)
    assert info_ok["applied"] is True
    assert info_ok["used_photo"] is False
    assert np.array_equal(out_ok[:, 1], verts[:, 1])


def test_jittered_irregular_rings_and_lowres_seg():
    """Düzensiz (FLAME benzeri) y-salınımlı mesh ve 256×256 ölçekli .seg maskesi ile kararlılık testi."""
    rng = np.random.default_rng(42)
    chin_y = -0.11
    rx_ref, rz_ref = 0.058, 0.062
    verts, faces, masks, ring_meta = _make_flared_cylinder_mesh(
        chin_y=chin_y,
        rx_ref=rx_ref,
        rz_ref=rz_ref,
        rx_bot=0.120,
        rz_bot=0.110,
        step_y=0.008,
        dtype=np.float32,
    )
    # Boyun köşelerine FLAME benzeri ±2 mm dikey salınım ekle (yine çene altında kalacak biçimde)
    neck_all = np.unique(np.concatenate([masks["neck"], masks["boundary"]]))
    verts = verts.copy()
    jitter = rng.uniform(-0.002, 0.002, size=len(neck_all)).astype(np.float32)
    verts[neck_all, 1] = np.minimum(verts[neck_all, 1] + jitter, np.float32(chin_y - 0.002))

    # 256×256 ham MediaPipe çözünürlüğünde .seg + 600×800 kalibreli kamera
    w, h = 600, 800
    cam = _make_cam(yaw_deg=0.0, w=w, h=h)
    rx_real = 0.049
    seg_hi = _render_front_neck_seg(cam, w, h, chin_y, rx_photo=rx_real, side_cls=BG)
    import cv2

    seg_256 = cv2.resize(seg_hi, (256, 256), interpolation=cv2.INTER_NEAREST)
    view = SimpleNamespace(slot="front", seg=seg_256, image=np.zeros((h, w, 3), dtype=np.uint8), yaw=0.0)

    new_v, info = taper_neck(verts, faces, masks, views=[view], cameras={"front": cam}, log=None)

    assert info["applied"] is True
    assert info["used_photo"] is True
    assert info["rings"] >= 8
    assert np.array_equal(new_v[:, 1], verts[:, 1])

    # Alt köşeler (çeneden ≥ 5 cm aşağı) ölçülen dar x yarıçapına ve geometrik z yarıçapına uymalı
    deep = neck_all[(chin_y - verts[neck_all, 1]) >= 0.050]
    assert len(deep) > 0
    assert float(np.abs(new_v[deep, 0]).max()) <= MAX_FLARE_RATIO * rx_real + 0.003
    assert float(np.abs(new_v[deep, 2]).max()) <= MAX_FLARE_RATIO * rz_ref + 0.003


def test_front_view_seg_accepts_clothes_collar_sides():
    """Ön görünümde boyun yanlarında CLOTHES (yaka/kıyafet) komşuluğu kabul edilip used_photo=True olur."""
    chin_y = -0.10
    rx_geom, rz_geom = 0.062, 0.062
    rx_real = 0.048
    verts, faces, masks, ring_meta = _make_flared_cylinder_mesh(
        chin_y=chin_y, rx_ref=rx_geom, rz_ref=rz_geom, rx_bot=0.115, rz_bot=0.115
    )

    w, h = 600, 800
    cam = _make_cam(yaw_deg=0.0, w=w, h=h)
    seg_clothes = _render_front_neck_seg(cam, w, h, chin_y, rx_photo=rx_real, side_cls=CLOTHES)
    view = SimpleNamespace(slot="front", seg=seg_clothes, image=np.zeros((h, w, 3), dtype=np.uint8), yaw=0.0)

    new_v, info = taper_neck(verts, faces, masks, views=[view], cameras={"front": cam}, log=None)

    assert info["applied"] is True
    assert info["used_photo"] is True
    assert info["measured_rx_mm"] is not None
    assert abs(info["measured_rx_mm"] - rx_real * 1000.0) < 2.0
    assert np.array_equal(new_v[:, 1], verts[:, 1])

    # Alt halka ölçülen dar boyna çekilmiş olmalı
    bot = ring_meta[-1]["idx"]
    assert float(np.abs(new_v[bot, 0]).max()) <= MAX_FLARE_RATIO * rx_real + 0.002


def _make_head_neck_submental_mesh(
    chin_y: float = -0.10,
    bulge_m: float = 0.006,
    n_seg: int = 48,
    dtype=np.float32,
):
    """Gerçek (gıdısız) ve çene altı gıdılı sentetik kafa+boyun mesh çifti üretir.

    - Üst kafa/yüz (chin_y ve üstü) çene ucu z ≈ +0.082 m'ye uzanır.
    - Gerçek boyun ön sınırı z ≈ +0.046 m'dedir (çene ucundan ~36 mm geride).
    - Gıdılı modelde çene altındaki ön boyun köşeleri (-y aşağı, +z ileri) yönünde ``bulge_m``
      kadar dışarı şişirilmiştir.
    """
    angles = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    # Halka tanımları: (y, rx, rz, cz, tag)
    ring_specs = [
        (chin_y + 0.110, 0.072, 0.082, 0.000, "scalp"),
        (chin_y + 0.070, 0.074, 0.086, 0.004, "face_ear"),
        (chin_y + 0.042, 0.068, 0.084, 0.006, "nose"),
        (chin_y + 0.022, 0.064, 0.080, 0.005, "lips"),
        (chin_y + 0.000, 0.060, 0.077, 0.005, "chin"),  # çene ucu z = 0.005 + 0.077 = +0.082 m
    ]
    # Çene altı (submental) geçiş halkaları: çene altından boğaza doğru eğik raf (y ve z birlikte daralır)
    # Ardından düz silindirik gerçek boğaz (cz=-0.004, rz=0.050 -> ön z=+0.046)
    submental_steps = [
        (chin_y - 0.002, 0.058, 0.070, 0.003, "neck"),  # ön z = +0.073
        (chin_y - 0.004, 0.056, 0.063, 0.001, "neck"),  # ön z = +0.064
        (chin_y - 0.006, 0.054, 0.056, -0.001, "neck"), # ön z = +0.055
        (chin_y - 0.008, 0.052, 0.052, -0.003, "neck"), # ön z = +0.049
    ]
    ring_specs.extend(submental_steps)
    neck_depths = [0.012 + 0.004 * k for k in range(23)]
    for d in neck_depths:
        ring_specs.append((chin_y - d, 0.050, 0.050, -0.004, "neck"))

    verts_list: list[np.ndarray] = []
    ring_idx: list[np.ndarray] = []
    ring_tags: list[str] = []
    for y_v, rx, rz, cz, tag in ring_specs:
        start = len(verts_list) * n_seg
        ring = np.stack([rx * cos_a, np.full(n_seg, y_v), cz + rz * sin_a], axis=1)
        verts_list.append(ring)
        ring_idx.append(np.arange(start, start + n_seg, dtype=np.int64))
        ring_tags.append(tag)

    verts_real = np.concatenate(verts_list, axis=0).astype(np.float64)

    faces_list: list[list[int]] = []
    for r in range(len(ring_specs) - 1):
        b0 = r * n_seg
        b1 = (r + 1) * n_seg
        for k in range(n_seg):
            kn = (k + 1) % n_seg
            faces_list.append([b0 + k, b0 + kn, b1 + k])
            faces_list.append([b0 + kn, b1 + kn, b1 + k])
    faces = np.asarray(faces_list, dtype=np.int64)

    # FLAME benzeri maskeler
    scalp_idx = ring_idx[0]
    ear_ring = ring_idx[1]
    left_ear_idx = ear_ring[verts_real[ear_ring, 0] > 0.055]
    right_ear_idx = ear_ring[verts_real[ear_ring, 0] < -0.055]
    nose_idx = ring_idx[2][verts_real[ring_idx[2], 2] > 0.045]
    lips_idx = ring_idx[3][verts_real[ring_idx[3], 2] > 0.040]
    face_idx = np.unique(
        np.concatenate(
            [
                ring_idx[1][verts_real[ring_idx[1], 2] >= 0.0],
                ring_idx[2],
                ring_idx[3],
                ring_idx[4],
            ]
        )
    )
    neck_idx = np.concatenate(ring_idx[5:-1])
    boundary_idx = ring_idx[-1]

    masks = {
        "scalp": scalp_idx,
        "left_ear": left_ear_idx,
        "right_ear": right_ear_idx,
        "nose": nose_idx,
        "lips": lips_idx,
        "face": face_idx,
        "neck": neck_idx,
        "boundary": boundary_idx,
    }

    # Çene ucu köşe indeksi (chin halkasının en öndeki noktası)
    chin_ring = ring_idx[4]
    chin_tip_idx = int(chin_ring[int(np.argmax(verts_real[chin_ring, 2]))])

    # Gıdı (submental bulge): üst ön boyunda (-y aşağı, +z ileri) 45° yönde düzgün şişkinlik ekle
    verts_bulge = verts_real.copy()
    sub_center_y = chin_y - 0.022
    dy_s = (verts_real[neck_idx, 1] - sub_center_y) / 0.016
    front_w = np.clip((verts_real[neck_idx, 2] - 0.010) / 0.036, 0.0, 1.0)
    gauss_y = np.exp(-0.5 * dy_s * dy_s)
    # Üst sınıra yumuşak iniş (y > chin_y - 0.003 sıfır, y < chin_y - 0.055 sıfır)
    band_w = np.where((verts_real[neck_idx, 1] <= chin_y - 0.003) & (verts_real[neck_idx, 1] >= chin_y - 0.055), 1.0, 0.0)
    w_bulge = gauss_y * (front_w ** 2) * band_w
    inv_s2 = 1.0 / math.sqrt(2.0)
    verts_bulge[neck_idx, 1] -= bulge_m * inv_s2 * w_bulge
    verts_bulge[neck_idx, 2] += bulge_m * inv_s2 * w_bulge

    bulge_core_idx = neck_idx[w_bulge > 0.7]
    meta = {
        "chin_tip_idx": chin_tip_idx,
        "bulge_core_idx": bulge_core_idx,
        "neck_idx": neck_idx,
    }
    return verts_real.astype(dtype), verts_bulge.astype(dtype), faces, masks, meta


def _render_profile_seg_from_mesh(
    verts: np.ndarray,
    faces: np.ndarray,
    masks: dict[str, np.ndarray],
    cam: dict,
    w: int = 600,
    h: int = 800,
    bg_cls: int = BG,
) -> np.ndarray:
    """Verilen 3B mesh'i profil kamerasından 2B segmentasyon maskesine (FACE_SKIN/BODY_SKIN) rasterize eder."""
    seg = np.full((h, w), bg_cls, dtype=np.uint8)
    uv = _project_np(verts.astype(np.float64), cam)
    pts_i = np.rint(uv).astype(np.int32)

    is_neck = np.zeros(len(verts), dtype=bool)
    is_neck[masks["neck"]] = True
    is_neck[masks["boundary"]] = True

    # Önce boyun (BODY_SKIN), sonra baş/yüz (FACE_SKIN) üçgenlerini doldur
    for f in faces:
        tri = pts_i[f]
        cls = BODY_SKIN if np.all(is_neck[f]) else FACE_SKIN
        cv2.fillConvexPoly(seg, tri, int(cls))
    return seg


def test_submental_bulge_trimmed_to_profile_skin_chin_and_face_unchanged():
    """6 mm çene altı gıdısı profil siluetine çekilir: over_px ≈ 0, çene ucu ve yüz değişmez."""
    verts_real, verts_bulge, faces, masks, meta = _make_head_neck_submental_mesh(bulge_m=0.006, dtype=np.float32)
    verts_orig = verts_bulge.copy()

    w, h = 600, 800
    cam_r = _make_cam(yaw_deg=90.0, w=w, h=h, tz=0.50, ty=-0.05)
    cam_l = _make_cam(yaw_deg=-90.0, w=w, h=h, tz=0.50, ty=-0.05)
    seg_r = _render_profile_seg_from_mesh(verts_real, faces, masks, cam_r, w=w, h=h, bg_cls=BG)
    seg_l = _render_profile_seg_from_mesh(verts_real, faces, masks, cam_l, w=w, h=h, bg_cls=BG)

    views = [
        SimpleNamespace(slot="right90", seg=seg_r, image=np.zeros((h, w, 3), dtype=np.uint8), yaw=90.0),
        SimpleNamespace(slot="left90", seg=seg_l, image=np.zeros((h, w, 3), dtype=np.uint8), yaw=-90.0),
    ]
    cameras = {"right90": cam_r, "left90": cam_l}

    # 1) Doğrudan trim_submental_from_profiles çağrısı
    trimmed, info = trim_submental_from_profiles(verts_bulge, faces, masks, views, cameras, log=None)

    assert np.array_equal(verts_bulge, verts_orig)
    assert trimmed.dtype == np.float32
    assert trimmed.shape == verts_bulge.shape
    assert info["submental_applied"] is True
    assert 4.0 <= info["max_pull_mm"] <= 10.0

    for slot in ("right90", "left90"):
        assert slot in info["over_px"]
        assert info["over_px"][slot]["before"] >= 6.0
        assert info["over_px"][slot]["after"] <= 1.0

    # Gıdı çekirdeği artık her iki profilde de cilt (BODY_SKIN/FACE_SKIN) içine izdüşmeli
    core = meta["bulge_core_idx"]
    for cam, seg in ((cam_r, seg_r), (cam_l, seg_l)):
        skin = (seg == BODY_SKIN) | (seg == FACE_SKIN)
        dt = cv2.distanceTransform((~skin).astype(np.uint8), cv2.DIST_L2, 5)
        uv_after = _project_np(trimmed[core].astype(np.float64), cam)
        ui = np.clip(np.rint(uv_after[:, 0]).astype(int), 0, w - 1)
        vi = np.clip(np.rint(uv_after[:, 1]).astype(int), 0, h - 1)
        assert float(dt[vi, ui].max()) <= 1.0

    # Çene ucu ve korunan yüz/dudak/burun/kulak/saç bölgeleri birebir sabit kalmalı
    assert np.array_equal(trimmed[meta["chin_tip_idx"]], verts_bulge[meta["chin_tip_idx"]])
    for key in ("face", "lips", "nose", "left_ear", "right_ear", "scalp"):
        assert np.array_equal(trimmed[masks[key]], verts_bulge[masks[key]]), f"{key} hareket etti"

    # Yalnız (+y yukarı, -z geri) yönünde çekme uygulanmış olmalı (x simetrisi korunur)
    disp = trimmed.astype(np.float64) - verts_bulge.astype(np.float64)
    assert float(np.abs(disp[:, 0]).max()) < 1e-6
    assert float(disp[:, 1].min()) >= -1e-6
    assert float(disp[:, 1].max()) >= 0.002
    assert float(disp[:, 2].max()) <= 1e-6
    assert float(disp[:, 2].min()) <= -0.003

    # 2) taper_neck üzerinden entegre çağrı (boru hattı değişikliği gerekmeden çalışır)
    tapered, t_info = taper_neck(verts_bulge, faces, masks, views=views, cameras=cameras, log=None)
    assert t_info["applied"] is True
    assert t_info["submental_applied"] is True
    assert 4.0 <= t_info["max_pull_mm"] <= 10.0
    assert t_info["over_px"]["right90"]["after"] <= 1.0
    assert t_info["over_px"]["left90"]["after"] <= 1.0
    assert np.array_equal(tapered[meta["chin_tip_idx"]], verts_bulge[meta["chin_tip_idx"]])
    assert np.array_equal(tapered[masks["face"]], verts_bulge[masks["face"]])


def test_submental_trims_non_skin_classes_and_caps_at_10mm():
    """CLOTHES/HAIR dışına taşan gıdı da kırpılır; 18 mm taşma en fazla 10 mm ile sınırlanır."""
    verts_real, verts_big, faces, masks, meta = _make_head_neck_submental_mesh(bulge_m=0.018, dtype=np.float32)

    w, h = 600, 800
    cam_r = _make_cam(yaw_deg=90.0, w=w, h=h, tz=0.50, ty=-0.05)
    # Arka plan yerine CLOTHES (kıyafet/yaka) sınıfıyla doldur: cilt dışı sayılmalı
    seg_clothes = _render_profile_seg_from_mesh(verts_real, faces, masks, cam_r, w=w, h=h, bg_cls=CLOTHES)
    view_r = SimpleNamespace(slot="right90", seg=seg_clothes, yaw=90.0)

    trimmed, info = trim_submental_from_profiles(verts_big, faces, masks, [view_r], {"right90": cam_r}, log=None)

    assert info["submental_applied"] is True
    assert info["max_pull_mm"] <= 10.0 + 1e-2
    disp_norm = np.linalg.norm(trimmed.astype(np.float64) - verts_big.astype(np.float64), axis=1)
    assert float(disp_norm.max()) <= SUBMENTAL_MAX_PULL_M + 1e-5
    assert info["over_px"]["right90"]["after"] < info["over_px"]["right90"]["before"] - 10.0
    assert np.array_equal(trimmed[masks["face"]], verts_big[masks["face"]])


def test_submental_clean_profile_no_op_and_invalid_inputs_safe():
    """Gıdısız temiz profilde köşeler oynamaz; bozuk girdilerde istisna fırlatılmaz."""
    verts_real, _, faces, masks, _ = _make_head_neck_submental_mesh(bulge_m=0.0, dtype=np.float32)

    w, h = 600, 800
    cam_r = _make_cam(yaw_deg=90.0, w=w, h=h, tz=0.50, ty=-0.05)
    seg_r = _render_profile_seg_from_mesh(verts_real, faces, masks, cam_r, w=w, h=h, bg_cls=BG)
    view_r = SimpleNamespace(slot="right90", seg=seg_r, yaw=90.0)

    out, info = trim_submental_from_profiles(verts_real, faces, masks, [view_r], {"right90": cam_r}, log=None)
    assert info["submental_applied"] is False
    assert info["max_pull_mm"] == 0.0
    assert np.array_equal(out, verts_real)

    def bad_log(_msg):
        raise RuntimeError("log arızası")

    for v_c, f_c, m_c, vw_c, cm_c in (
        (None, faces, masks, [view_r], {"right90": cam_r}),
        (np.full_like(verts_real, np.nan), faces, masks, [view_r], {"right90": cam_r}),
        (verts_real, None, {}, [view_r], {"right90": cam_r}),
        (verts_real, faces, masks, [SimpleNamespace(slot="right90", seg="bozuk")], {"right90": {"R": "x"}}),
    ):
        res, inf = trim_submental_from_profiles(v_c, f_c, m_c, vw_c, cm_c, log=bad_log)
        assert inf["submental_applied"] is False
        assert inf["max_pull_mm"] == 0.0
        if v_c is None:
            assert res is None
        else:
            assert res.shape == v_c.shape


