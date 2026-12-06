"""Kulak hizalama: FLAME'in genel kulağını fotoğraflardaki gerçek kulak konumuna, boyutuna ve açılma açısına oturtur.

Sorun:
    FLAME'in standart kulağı kişinin gerçek kulağından birkaç mm kayık, daha küçük/dar veya kafaya
    daha yapışık (daha küçük dışa açılma açısı) olabilir. Doku pişirme (texture baking) aşamasında
    ±90° ve ±45° fotoğraflardaki gerçek kulak, FLAME kulağının arkasındaki/çevresindeki kafa derisine
    boyanarak "çift kulak" hayaletine yol açar; ön fotoğrafta ise kulak silueti içeride kalır.

Yöntem:
    1. Sol ve sağ kulak ayrı ayrı işlenir; hangi görünümde hangi kulağın göründüğü slot adına göre değil,
       geometrik olarak belirlenir (profilde kulak yüzey normali · kameraya yön > 0.5).
    2. Her uygun profil/çapraz görünümde FLAME kulağı 2B görüntüye izdüşürülür; çevresinde ~2× kulak kutusu
       boyutunda arama penceresi açılır ve gerçek kulak bölgesi (ayrık bileşen, yarımada veya favori arkası)
       tespit edilir.
    3. İhtiyatlı doğrulama: alan oranı [0.5, 2.0] dışındaysa veya merkez kayması > 25 mm ise görünüm atlanır.
    4. Konum + tekbiçimli olmayan boyut (non-uniform scale): profil üst ve alt kenarları güvenilirse
       yükseklik ölçeği (scale_h), arka kenardan genişlik ölçeği (scale_w) kestirilir; her ikisi
       [0.85, 1.25] aralığına, |kayma_y| ≤ 7 mm ve |kayma| ≤ 15 mm sınırına sıkıştırılır; ön görünümde
       yukarı kaydırılmış kulak tepesi BG/HAIR üzerine taşıyorsa yukarı kayma azaltılır.
    5. Dışa açılma (protrusion): ön görünümde (ve uygun ±45° arka-yüzey siluet bilgisinde) kulak
       yüksekliğinde kafa/saç siluetinin dışına taşan, yüze/kafaya bağlı cilt piksellerinin yanal uzanımı
       izdüşen FLAME kulağıyla karşılaştırılır; kulak köşeleri kulak kökü ekseni (kafaya en yakın,
       en küçük |x| kulak köşelerinden geçen dikey eksen) etrafında [0°, 20°] aralığında dışa döndürülür.
    6. Yalnız kulak köşeleri + kulak kökünde 3 komşuluk adımlı yumuşak (smoothstep) geçiş halkası hareket
       ettirilir; başka hiçbir bölge oynamaz. Hata durumunda girdi köşeleri değiştirilmeden döner.
"""
from __future__ import annotations

import math
from typing import Any, Callable

import cv2
import numpy as np

try:
    from .fit_fast import project_points
except ImportError:
    def project_points(points: np.ndarray, cam: dict) -> np.ndarray:
        """FLAME çerçevesindeki noktaları (N,3) görüntüye izdüşürür → (N,2) px (torch'suz yedek)."""
        Xc = np.asarray(points, dtype=np.float64) @ np.asarray(cam["R"], dtype=np.float64).T + np.asarray(
            cam["t"], dtype=np.float64
        )
        z = np.clip(Xc[:, 2], 1e-3, None)
        return np.stack([cam["f"] * Xc[:, 0] / z + cam["cx"], cam["f"] * Xc[:, 1] / z + cam["cy"]], 1)

try:
    from .segment import BG, BODY_SKIN, FACE_SKIN, HAIR
except ImportError:
    BG, HAIR, BODY_SKIN, FACE_SKIN = 0, 1, 2, 3

# Geometrik görünürlük ve ihtiyatlı filtre eşikleri
_DIAG: list[str] = []   # görünüm bazında ret nedenleri (meta.json'a yazılır)
COS_MIN: float = 0.50              # Kulak kameraya en az cos > 0.5 ile bakmalı (±90° en iyi, ±45° uygun)
AREA_RATIO_MIN: float = 0.50       # Gerçek kulak alanı / izdüşen FLAME kulak alanı alt sınırı
AREA_RATIO_MAX: float = 2.00       # Alan oranı üst sınırı (belirsiz eşleşmeleri ele)
MAX_DETECT_SHIFT_MM: float = 25.0  # Görünüm başına kabul edilen azami merkez kayması (mm)
MAX_APPLY_SHIFT_MM: float = 15.0   # 3B uygulamada öteleme büyüklüğü üst sınırı (mm)
MAX_APPLY_SHIFT_Y_MM: float = 7.0  # Dikey (Y) öteleme üst sınırı (mm) — kulak yukarı/aşağı fırlamasın
SCALE_MIN: float = 0.85            # Kulak ölçeği alt sınırı (yükseklik ve genişlik için)
SCALE_MAX: float = 1.25            # Kulak ölçeği üst sınırı (yükseklik ve genişlik için)
PROTRUSION_MIN_DEG: float = 0.0    # Dışa açılma açısı alt sınırı (derece)
PROTRUSION_MAX_DEG: float = 20.0   # Dışa açılma açısı üst sınırı (derece)
PROTRUSION_MIN_APPLY_DEG: float = 0.5   # Yalnız dışa açılma varken anlamlı uygulama eşiği (derece)
PROTRUSION_MIN_SENS_MM: float = 2.5     # 0°→20° arası yanal yer değiştirme duyarlılığı alt sınırı (mm)
FALLOFF_HOPS: int = 3              # Kulak kökünde smoothstep geçiş adım sayısı
MIN_EAR_AREA_PX: float = 16.0      # Geçerli kulak maskesi için asgari piksel alanı

_EAR_SIDES: tuple[tuple[str, str], ...] = (("left", "left_ear"), ("right", "right_ear"))


def _empty_ear_info() -> dict[str, Any]:
    return {
        "ok": False,
        "prof_ok": False,
        "shift_mm": [0.0, 0.0, 0.0],
        "shift_norm_mm": 0.0,
        "scale": 1.0,
        "scale_h": 1.0,
        "scale_w": 1.0,
        "rotation_deg": 0.0,
        "used_views": [],
    }


def _safe_log(log: Callable[..., Any] | None, msg: str) -> None:
    if log is None:
        return
    try:
        log(msg)
    except Exception:
        pass


def _vertex_normals_raw(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Alan ağırlıklı (normalize edilmemiş) köşe normalleri (V, 3).

    Not: Açık bir yüzey yaması (FLAME kulağı gibi) üzerinde alan ağırlıklı üçgen normallerinin
    toplamı, Stokes/Gauss teoremi gereği kıvrımlardan bağımsız olarak kulak kökünün dış normalini verir.
    """
    v = np.asarray(verts, dtype=np.float64)
    vn = np.zeros_like(v)
    if faces is None or len(faces) == 0:
        return vn
    f = np.asarray(faces, dtype=np.int64)
    if f.ndim != 2 or f.shape[1] != 3:
        return vn
    valid = (f >= 0).all(axis=1) & (f < len(v)).all(axis=1)
    f = f[valid]
    if len(f) == 0:
        return vn
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for k in range(3):
        np.add.at(vn, f[:, k], fn)
    return vn


def _neighbors(n: int, faces: np.ndarray) -> list[np.ndarray]:
    """Mesh köşe komşuluk listesi."""
    nb: list[list[int]] = [[] for _ in range(n)]
    if faces is None or len(faces) == 0:
        return [np.zeros(0, dtype=np.int64) for _ in range(n)]
    f = np.asarray(faces, dtype=np.int64)
    if f.ndim != 2 or f.shape[1] != 3:
        return [np.zeros(0, dtype=np.int64) for _ in range(n)]
    valid = (f >= 0).all(axis=1) & (f < n).all(axis=1)
    f = f[valid]
    if len(f) == 0:
        return [np.zeros(0, dtype=np.int64) for _ in range(n)]
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], axis=0)
    e = np.unique(np.sort(e, axis=1), axis=0)
    for a, b in e:
        ia, ib = int(a), int(b)
        if ia != ib:
            nb[ia].append(ib)
            nb[ib].append(ia)
    return [np.array(x, dtype=np.int64) for x in nb]


def _hops_from(n: int, nb: list[np.ndarray], seeds: np.ndarray, max_hops: int) -> np.ndarray:
    """Tohum kümesinden çizge komşuluk adımı uzaklığı (max_hops değerinde kesilir)."""
    d = np.full(n, max_hops, dtype=np.int64)
    if len(seeds) == 0 or max_hops <= 0:
        return d
    s = np.unique(np.asarray(seeds, dtype=np.int64))
    s = s[(s >= 0) & (s < n)]
    if len(s) == 0:
        return d
    d[s] = 0
    frontier = s.tolist()
    h = 0
    while frontier and h < max_hops:
        h += 1
        nxt: list[int] = []
        for i in frontier:
            for j in nb[i]:
                ij = int(j)
                if d[ij] > h:
                    d[ij] = h
                    nxt.append(ij)
        frontier = nxt
    return d


def _clean_index_array(arr: Any, n_verts: int) -> np.ndarray:
    """Maske indeks dizisini geçerli, benzersiz int64 diziye dönüştürür."""
    if arr is None:
        return np.zeros(0, dtype=np.int64)
    idx = np.asarray(arr, dtype=np.int64).reshape(-1)
    idx = idx[(idx >= 0) & (idx < n_verts)]
    if len(idx) == 0:
        return np.zeros(0, dtype=np.int64)
    return np.unique(idx)


def _ear_outward_normal(
    verts: np.ndarray,
    vn_raw: np.ndarray,
    ear_idx: np.ndarray,
) -> np.ndarray:
    """Kulağın ortalama dışa bakan birim normalini (FLAME çerçevesinde) hesaplar."""
    n_sum = vn_raw[ear_idx].sum(axis=0)
    norm = float(np.linalg.norm(n_sum))
    if norm > 1e-10:
        return n_sum / norm

    # Yedek 1: birimleştirilmiş köşe normallerinin ortalaması
    v_norms = np.linalg.norm(vn_raw[ear_idx], axis=1, keepdims=True)
    good = v_norms[:, 0] > 1e-12
    if np.any(good):
        n_mean = (vn_raw[ear_idx][good] / v_norms[good]).mean(axis=0)
        nm = float(np.linalg.norm(n_mean))
        if nm > 1e-8:
            return n_mean / nm

    # Yedek 2: kafa merkezinden kulak merkezine dış yön
    radial = verts[ear_idx].mean(axis=0) - verts.mean(axis=0)
    nr = float(np.linalg.norm(radial))
    if nr > 1e-8:
        return radial / nr
    return np.array([1.0, 0.0, 0.0], dtype=np.float64)


def _parse_camera(cam: Any) -> tuple[np.ndarray, np.ndarray, float, float, float] | None:
    """Kamera sözlüğünü doğrular ve (R, t, f, cx, cy) döndürür."""
    if not isinstance(cam, dict):
        return None
    try:
        R = np.asarray(cam["R"], dtype=np.float64)
        t = np.asarray(cam["t"], dtype=np.float64).reshape(3)
        f = float(cam["f"])
        cx = float(cam["cx"])
        cy = float(cam["cy"])
    except (KeyError, TypeError, ValueError):
        return None
    if R.shape != (3, 3) or not (np.all(np.isfinite(R)) and np.all(np.isfinite(t))):
        return None
    if not (math.isfinite(f) and f > 1e-3 and math.isfinite(cx) and math.isfinite(cy)):
        return None
    return R, t, f, cx, cy


def _get_view_seg_and_image(view: Any) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Görünümden segmentasyon maskesini ve RGB görüntüyü (uyumlu çözünürlükte) çıkarır."""
    seg = getattr(view, "seg", None)
    if seg is None:
        edge = getattr(view, "edge", None)
        if edge is not None:
            seg = getattr(edge, "mask", None)
    if seg is None:
        return None, None
    seg_arr = np.asarray(seg, dtype=np.uint8)
    if seg_arr.ndim != 2 or seg_arr.size == 0:
        return None, None

    img = getattr(view, "image", None)
    img_arr: np.ndarray | None = None
    if img is not None:
        cand = np.asarray(img)
        if cand.ndim in (2, 3) and cand.size > 0:
            img_arr = cand
            h_i, w_i = img_arr.shape[:2]
            if seg_arr.shape[:2] != (h_i, w_i):
                seg_arr = cv2.resize(seg_arr, (w_i, h_i), interpolation=cv2.INTER_NEAREST)
    return seg_arr, img_arr


def _anterior_and_up_2d(
    verts: np.ndarray,
    masks: dict[str, np.ndarray],
    ear_centroid: np.ndarray,
    cam: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Görüntü düzleminde kulaktan buruna (d_ant) ve kafa tepesine (d_up) birim 2B vektörler."""
    uv_ear = project_points(ear_centroid[None, :], cam)[0].astype(np.float64)

    p_front = None
    for key in ("nose", "face"):
        idx = _clean_index_array(masks.get(key), len(verts))
        if len(idx) > 0:
            p_front = verts[idx].mean(axis=0)
            break
    if p_front is None:
        # Burun/yüz maskesi yoksa FLAME +z ileri yönünü kullan
        p_front = ear_centroid + np.array([0.0, 0.0, 0.08], dtype=np.float64)

    d_ant = project_points(p_front[None, :], cam)[0].astype(np.float64) - uv_ear
    n_ant = float(np.linalg.norm(d_ant))
    if n_ant < 1e-6:
        p_fwd = ear_centroid + np.array([0.0, 0.0, 0.08], dtype=np.float64)
        d_ant = project_points(p_fwd[None, :], cam)[0].astype(np.float64) - uv_ear
        n_ant = float(np.linalg.norm(d_ant))
    if n_ant < 1e-6:
        d_ant = np.array([1.0, 0.0], dtype=np.float64)
    else:
        d_ant = d_ant / n_ant

    # Yukarı yön (FLAME +y), d_ant'a dikleştirilmiş
    p_up = ear_centroid + np.array([0.0, 0.05, 0.0], dtype=np.float64)
    d_up_raw = project_points(p_up[None, :], cam)[0].astype(np.float64) - uv_ear
    d_up = d_up_raw - float(np.dot(d_up_raw, d_ant)) * d_ant
    n_up = float(np.linalg.norm(d_up))
    if n_up < 1e-6:
        d_up = np.array([-d_ant[1], d_ant[0]], dtype=np.float64)
        if d_up[1] > 0.0:
            d_up = -d_up
    else:
        d_up = d_up / n_up
    return d_ant, d_up


def _rasterize_flame_ear(
    verts: np.ndarray,
    faces: np.ndarray,
    ear_idx: np.ndarray,
    cam: dict,
    W: int,
    H: int,
    px_per_m: float,
) -> tuple[np.ndarray, tuple[int, int, int, int], float, float, float] | None:
    """FLAME kulağını görüntüye izdüşürür; arama penceresi ve rasterize kulak maskesini döndürür.

    Dönüş: (flame_mask, (x0, y0, x1, y1), cu_flame, cv_flame, A_flame) veya None.
    """
    R = np.asarray(cam["R"], dtype=np.float64)
    t = np.asarray(cam["t"], dtype=np.float64).reshape(3)

    X_ear = verts[ear_idx] @ R.T + t
    if float((X_ear[:, 2] > 0.05).mean()) < 0.80:
        return None

    uv_ear = project_points(verts[ear_idx], cam).astype(np.float64)
    in_bounds = (
        (uv_ear[:, 0] >= 0.0) & (uv_ear[:, 0] < W) & (uv_ear[:, 1] >= 0.0) & (uv_ear[:, 1] < H)
    )
    if float(in_bounds.mean()) < 0.60:
        return None

    u_min, v_min = float(uv_ear[:, 0].min()), float(uv_ear[:, 1].min())
    u_max, v_max = float(uv_ear[:, 0].max()), float(uv_ear[:, 1].max())
    bw = u_max - u_min
    bh = v_max - v_min
    if bw < 4.0 or bh < 4.0:
        return None

    uc_box = 0.5 * (u_min + u_max)
    vc_box = 0.5 * (v_min + v_max)
    # Arama penceresi ≈ 2× kulak kutusu (kaymış ve büyümüş kulak kenarda kesilmesin diye en az ~28 mm pay)
    half_w = max(1.20 * bw, 0.5 * bw + 0.028 * px_per_m)
    half_h = max(1.20 * bh, 0.5 * bh + 0.028 * px_per_m)

    x0 = max(0, int(math.floor(uc_box - half_w)))
    x1 = min(W, int(math.ceil(uc_box + half_w)) + 1)
    y0 = max(0, int(math.floor(vc_box - half_h)))
    y1 = min(H, int(math.ceil(vc_box + half_h)) + 1)
    win_w, win_h = x1 - x0, y1 - y0
    if win_w < 8 or win_h < 8:
        return None

    flame_mask = np.zeros((win_h, win_w), dtype=np.uint8)
    filled = False
    if faces is not None and len(faces) > 0:
        f = np.asarray(faces, dtype=np.int64)
        in_ear = np.zeros(len(verts), dtype=bool)
        in_ear[ear_idx] = True
        valid_f = (f >= 0).all(axis=1) & (f < len(verts)).all(axis=1)
        f = f[valid_f]
        ear_faces = f[in_ear[f].all(axis=1)]
        if len(ear_faces) == 0:
            ear_faces = f[in_ear[f].sum(axis=1) >= 2]
        if len(ear_faces) > 0:
            uniq_v, inv = np.unique(ear_faces, return_inverse=True)
            uv_u = project_points(verts[uniq_v], cam).astype(np.float64)
            tri_uv = uv_u[inv.reshape(-1, 3)] - np.array([x0, y0], dtype=np.float64)
            polys = [np.round(tri).astype(np.int32) for tri in tri_uv]
            cv2.fillPoly(flame_mask, polys, 1)
            filled = True

    if not filled:
        pts_loc = np.round(uv_ear - np.array([x0, y0], dtype=np.float64)).astype(np.int32)
        hull = cv2.convexHull(pts_loc)
        if hull is not None and len(hull) >= 3:
            cv2.fillConvexPoly(flame_mask, hull, 1)

    ys_f, xs_f = np.nonzero(flame_mask)
    A_flame = float(len(xs_f))
    if A_flame < MIN_EAR_AREA_PX:
        return None
    cu_flame = float(xs_f.mean()) + x0
    cv_flame = float(ys_f.mean()) + y0
    return flame_mask, (x0, y0, x1, y1), cu_flame, cv_flame, A_flame


def _measure_component_scales(
    comp_win: np.ndarray,
    flame_mask: np.ndarray | None,
    seg_win: np.ndarray,
    win_box: tuple[int, int, int, int],
    cu_flame: float,
    cv_flame: float,
    A_det: float,
    A_flame: float,
    d_ant: np.ndarray | None,
    d_up: np.ndarray | None,
    s_cut: float | None = None,
    step: float = 1.0,
    allow_body_as_outer: bool = False,
) -> tuple[float, float]:
    """Ayrık veya yarımada kulak bileşeninden (scale_h, scale_w) ölçer; belirsiz eksende ihtiyatlı yedeğe düşer."""
    iso = math.sqrt(max(A_det, 1.0) / max(A_flame, 1.0))
    if flame_mask is None or d_ant is None or d_up is None:
        return iso, iso

    comp_b = comp_win.astype(bool)
    ys_c, xs_c = np.nonzero(comp_b)
    ys_f, xs_f = np.nonzero(flame_mask > 0)
    if len(xs_c) < MIN_EAR_AREA_PX or len(xs_f) < MIN_EAR_AREA_PX:
        return iso, iso

    x0, y0, _, _ = win_box
    win_h, win_w = comp_b.shape
    da = np.asarray(d_ant, dtype=np.float64)
    du = np.asarray(d_up, dtype=np.float64)
    da = da / max(float(np.linalg.norm(da)), 1e-9)
    du = du / max(float(np.linalg.norm(du)), 1e-9)

    def _proj(xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        gx = xs.astype(np.float64) + x0 - cu_flame
        gy = ys.astype(np.float64) + y0 - cv_flame
        return gx * da[0] + gy * da[1], gx * du[0] + gy * du[1]

    fa, fb = _proj(xs_f, ys_f)
    ca, cb = _proj(xs_c, ys_c)
    f_w = float(np.percentile(fa, 98) - np.percentile(fa, 2))
    f_h = float(np.percentile(fb, 98) - np.percentile(fb, 2))
    c_a_lo, c_a_hi = float(np.percentile(ca, 2)), float(np.percentile(ca, 98))
    c_b_lo, c_b_hi = float(np.percentile(cb, 2)), float(np.percentile(cb, 98))
    c_w = c_a_hi - c_a_lo
    c_h = c_b_hi - c_b_lo

    hair_or_bg = (seg_win == HAIR) | (seg_win == BG)
    if allow_body_as_outer:
        # Kulak FACE_SKIN iken kulak memesi/arkasındaki boyun BODY_SKIN dış sınır sayılır
        hair_or_bg = hair_or_bg | (seg_win == BODY_SKIN)
    k3 = np.ones((3, 3), dtype=np.uint8)
    ring = (cv2.dilate(comp_b.astype(np.uint8), k3) > 0) & (~comp_b)
    ry, rx = np.nonzero(ring)
    if len(rx) == 0:
        return iso, iso
    ra, rb = _proj(rx, ry)
    r_ok = hair_or_bg[ry, rx]
    if s_cut is not None:
        uncut = ra <= (s_cut - max(2.0, step))
    else:
        uncut = np.ones(len(rx), dtype=bool)

    # Üst ve alt kenar güvenilirliği: pencere kenarına değmemeli ve saç/arka planla ayrılmış olmalı
    top_sel = uncut & (rb >= c_b_hi - 0.20 * max(c_h, 1.0))
    bot_sel = uncut & (rb <= c_b_lo + 0.20 * max(c_h, 1.0))
    top_ok = (ys_c.min() > 1) and np.any(top_sel) and float(r_ok[top_sel].mean()) >= 0.40
    bot_ok = (ys_c.max() < win_h - 2) and np.any(bot_sel) and float(r_ok[bot_sel].mean()) >= 0.40

    if top_ok and bot_ok and f_h >= 6.0 and 0.65 <= (c_h / f_h) <= 1.55:
        scale_h = c_h / f_h
    else:
        # Yarımadada üst/alt kenar güvenilir değilse yüksekliği sabit (1.0) bırak; ayrıkta alan yedeği kullan
        scale_h = 1.0 if s_cut is not None else iso

    # Genişlik: arka kenar saç/arka planla temiz ayrılmışsa ön-arka eksen oranını kullan
    post_sel = uncut & (ra <= c_a_lo + 0.25 * max(c_w, 1.0))
    post_ok = (
        (xs_c.min() > 1)
        and (xs_c.max() < win_w - 2)
        and np.any(post_sel)
        and float(r_ok[post_sel].mean()) >= 0.40
    )
    if post_ok and f_w >= 6.0 and 0.65 <= (c_w / f_w) <= 1.55:
        scale_w = c_w / f_w
    else:
        scale_w = 1.0 if s_cut is not None else iso

    return float(scale_h), float(scale_w)


def _detect_isolated_ear(
    skin_full: np.ndarray,
    seg_win: np.ndarray,
    win_box: tuple[int, int, int, int],
    cu_flame: float,
    cv_flame: float,
    A_flame: float,
    px_per_m: float,
    max_shift_mm: float = MAX_DETECT_SHIFT_MM,
    min_in_win_frac: float = 0.70,
    min_hair_bg_ring: float = 0.45,
    flame_mask: np.ndarray | None = None,
    d_ant: np.ndarray | None = None,
    d_up: np.ndarray | None = None,
    return_dims: bool = False,
) -> tuple[float, ...] | None:
    """Ana yüz cildinden kopuk (saç/arka planla çevrili) kulak bileşenini tespit eder."""
    x0, y0, x1, y1 = win_box
    n_cc, labels_full, stats_full, centroids_full = cv2.connectedComponentsWithStats(
        skin_full.astype(np.uint8), connectivity=8
    )
    if n_cc <= 1:
        return None

    labels_win = labels_full[y0:y1, x0:x1]
    win_labels = np.unique(labels_win[labels_win > 0])
    if len(win_labels) == 0:
        return None

    hair_or_bg = (seg_win == HAIR) | (seg_win == BG)
    k3 = np.ones((3, 3), dtype=np.uint8)

    best: tuple[float, float, float, float, np.ndarray] | None = None
    small_pieces: list[tuple[int, float, float, float]] = []

    for lab in win_labels:
        lab_i = int(lab)
        total_area = float(stats_full[lab_i, cv2.CC_STAT_AREA])
        if total_area < MIN_EAR_AREA_PX:
            continue
        win_area = float(np.count_nonzero(labels_win == lab_i))
        in_win_frac = win_area / max(total_area, 1.0)
        if in_win_frac < min_in_win_frac:
            continue

        u_c = float(centroids_full[lab_i, 0])
        v_c = float(centroids_full[lab_i, 1])
        shift_mm = math.hypot(u_c - cu_flame, v_c - cv_flame) / px_per_m * 1000.0
        if shift_mm > max_shift_mm:
            continue

        ratio = total_area / A_flame
        if AREA_RATIO_MIN <= ratio <= AREA_RATIO_MAX:
            bw_c = float(stats_full[lab_i, cv2.CC_STAT_WIDTH])
            bh_c = float(stats_full[lab_i, cv2.CC_STAT_HEIGHT])
            fill = total_area / max(bw_c * bh_c, 1.0)
            if fill < 0.20:
                continue

            comp_win = (labels_win == lab_i).astype(np.uint8)
            ring = (cv2.dilate(comp_win, k3) > 0) & (comp_win == 0)
            if np.any(ring) and float(hair_or_bg[ring].mean()) < min_hair_bg_ring:
                continue

            score = (shift_mm / max_shift_mm) + 0.5 * abs(math.log(ratio))
            if best is None or score < best[0]:
                best = (score, u_c, v_c, total_area, comp_win > 0)
        elif 0.12 <= ratio < AREA_RATIO_MIN and in_win_frac >= 0.85:
            # İnce bir saç teli kulağı iki küçük parçaya bölmüş olabilir
            small_pieces.append((lab_i, total_area, u_c, v_c))

    if best is not None:
        if return_dims:
            sh, sw = _measure_component_scales(
                best[4], flame_mask, seg_win, win_box, cu_flame, cv_flame, best[3], A_flame, d_ant, d_up
            )
            return best[1], best[2], best[3], sh, sw
        return best[1], best[2], best[3]

    # İki veya daha fazla küçük ayrık parçanın birleşimi kompakt bir kulak oluşturuyorsa kabul et
    if len(small_pieces) >= 2:
        comb_win = np.isin(labels_win, [p[0] for p in small_pieces])
        ys_u, xs_u = np.nonzero(comb_win)
        A_u = float(len(xs_u))
        ratio_u = A_u / A_flame
        if AREA_RATIO_MIN <= ratio_u <= AREA_RATIO_MAX and A_u >= MIN_EAR_AREA_PX:
            bw_u = float(xs_u.max() - xs_u.min() + 1)
            bh_u = float(ys_u.max() - ys_u.min() + 1)
            if A_u / max(bw_u * bh_u, 1.0) >= 0.30:
                u_c = float(xs_u.mean()) + x0
                v_c = float(ys_u.mean()) + y0
                shift_mm = math.hypot(u_c - cu_flame, v_c - cv_flame) / px_per_m * 1000.0
                if shift_mm <= max_shift_mm:
                    ring = (cv2.dilate(comb_win.astype(np.uint8), k3) > 0) & (~comb_win)
                    if not np.any(ring) or float(hair_or_bg[ring].mean()) >= min_hair_bg_ring:
                        if return_dims:
                            sh, sw = _measure_component_scales(
                                comb_win, flame_mask, seg_win, win_box, cu_flame, cv_flame, A_u, A_flame, d_ant, d_up
                            )
                            return u_c, v_c, A_u, sh, sw
                        return u_c, v_c, A_u
    return None


def _detect_peninsula_ear(
    skin_win: np.ndarray,
    seg_win: np.ndarray,
    image_win: np.ndarray | None,
    flame_mask: np.ndarray,
    win_box: tuple[int, int, int, int],
    cu_flame: float,
    cv_flame: float,
    A_flame: float,
    d_ant: np.ndarray,
    d_up: np.ndarray,
    px_per_m: float,
    allow_body_as_outer: bool = False,
) -> tuple[float, float, float, float, float] | None:
    """Yanak cildine bitişik kulakları (saç/arka plana uzanan yarımada) kesit profiliyle ayırır."""
    x0, y0, _, _ = win_box
    win_h, win_w = skin_win.shape
    skin_b = skin_win > 0
    if float(skin_b.mean()) > 0.80 or float(skin_b.sum()) < AREA_RATIO_MIN * A_flame:
        return None

    yy, xx = np.mgrid[0:win_h, 0:win_w]
    du_g = (xx + x0) - cu_flame
    dv_g = (yy + y0) - cv_flame
    s_ant = du_g * d_ant[0] + dv_g * d_ant[1]
    s_up = du_g * d_up[0] + dv_g * d_up[1]

    f_sel = flame_mask > 0
    f_ant = s_ant[f_sel]
    f_up = s_up[f_sel]
    if len(f_ant) < MIN_EAR_AREA_PX:
        return None
    f_ant_min, f_ant_max = float(np.percentile(f_ant, 2)), float(np.percentile(f_ant, 98))
    f_up_min, f_up_max = float(np.percentile(f_up, 2)), float(np.percentile(f_up, 98))
    ear_w = f_ant_max - f_ant_min
    ear_h = f_up_max - f_up_min
    if ear_w < 4.0 or ear_h < 4.0:
        return None

    # Arka kenar koruması: pencerenin en arka şeridi saç veya arka plan olmalı (kel kafada tüm arka cilt olur)
    # Kulak yalnız FACE_SKIN ile aranıyorsa kulak arkasındaki boyun (BODY_SKIN) de dış sınır kabul edilir
    hair_or_bg = (seg_win == HAIR) | (seg_win == BG)
    if allow_body_as_outer:
        hair_or_bg = hair_or_bg | (seg_win == BODY_SKIN)
    s_min_all, s_max_all = float(s_ant.min()), float(s_ant.max())
    strip_w = max(3.0, 0.14 * (s_max_all - s_min_all))
    back_strip = (s_ant <= s_min_all + strip_w) & (np.abs(s_up) <= 0.90 * ear_h)
    if not np.any(back_strip) or float(hair_or_bg[back_strip].mean()) < 0.45:
        return None

    # Ön kenar koruması: bu yöntem yalnız yanağa bitişik kulaklar içindir; ön şeritte cilt yoksa atla
    front_strip = (s_ant >= s_max_all - strip_w) & (np.abs(s_up) <= 1.10 * ear_h)
    if not np.any(front_strip) or float(skin_b[front_strip].mean()) < 0.20:
        return None

    # Ön-arka eksende (s_ant) dikey cilt profili çıkar
    step = max(1.0, ear_w / 30.0)
    s_vals = np.arange(s_min_all + 0.5 * step, s_max_all, step, dtype=np.float64)
    n_bins = len(s_vals)
    if n_bins < 6:
        return None

    cnt = np.zeros(n_bins, dtype=np.int32)
    span = np.zeros(n_bins, dtype=np.float64)
    touches_top = np.zeros(n_bins, dtype=bool)
    touches_bot = np.zeros(n_bins, dtype=bool)

    half_step = 0.55 * step
    for k in range(n_bins):
        sl = skin_b & (np.abs(s_ant - s_vals[k]) <= half_step)
        c = int(np.count_nonzero(sl))
        cnt[k] = c
        if c > 0:
            ys_sl = yy[sl]
            su = s_up[sl]
            span[k] = float(su.max() - su.min()) + 1.0
            touches_top[k] = bool(ys_sl.min() <= 1)
            touches_bot[k] = bool(ys_sl.max() >= win_h - 2)

    # Profil gürültüsünü 3'lü hareketli ortalama ile yumuşat
    kernel = np.array([0.25, 0.5, 0.25], dtype=np.float64)
    span_s = np.convolve(np.pad(span, 1, mode="edge"), kernel, mode="valid")

    # Arkadan öne doğru tarayarak kulağın arka ucunu (s_back) bul
    min_cnt = max(3, int(round(0.12 * ear_h)))
    hit_ks = np.nonzero((cnt >= min_cnt) & (span >= 0.15 * ear_h))[0]
    if len(hit_ks) == 0:
        return None
    k_back = int(hit_ks[0])
    if k_back <= 1:
        # Cilt pencerenin arka kenarına kadar dayanmış → izole kulak yarımadası yok
        return None
    s_back = float(s_vals[k_back])
    if s_back > f_ant_max - 0.10 * ear_w:
        # Kulak yerinde saç var, cilt ancak yanakta başlıyor
        return None

    # Kulak gövdesindeki tepe yüksekliği (üstten sınırlı kesitler içinde)
    body_mask = (s_vals >= s_back) & (s_vals <= s_back + 0.90 * ear_w) & (cnt >= min_cnt)
    body_bounded = body_mask & (~touches_top)
    if not np.any(body_bounded):
        return None
    body_ks = np.nonzero(body_bounded)[0]
    k_peak = int(body_ks[int(np.argmax(span_s[body_ks]))])
    h_peak = float(span_s[k_peak])
    if not (0.45 * ear_h <= h_peak <= 1.65 * ear_h):
        return None
    s_peak = float(s_vals[k_peak])

    # Yanak-kulak birleşim çizgisini (s_cut) ara
    cut_lo = max(s_peak + 0.15 * ear_w, s_back + 0.55 * ear_w)
    cut_hi = s_back + 1.50 * ear_w
    search_ks = np.nonzero((s_vals >= cut_lo) & (s_vals <= cut_hi) & (cnt > 0))[0]
    if len(search_ks) == 0:
        return None

    # Sinyal 1: Boğum / daralma (favori + çene çentiği nedeniyle dikey kalınlık yerel minimumu)
    s_pinch: float | None = None
    k_min = int(search_ks[int(np.argmin(span_s[search_ks]))])
    if span_s[k_min] < 0.80 * h_peak:
        after_ks = np.arange(k_min + 1, min(n_bins, k_min + max(3, int(round(0.45 * ear_w / step))) + 1))
        if len(after_ks) > 0 and (
            float(span_s[after_ks].max()) > span_s[k_min] + 0.15 * ear_h
            or bool(np.any(touches_top[after_ks] | touches_bot[after_ks]))
        ):
            s_pinch = float(s_vals[k_min])

    # Sinyal 2: Yanak genişlemesi (cilt aniden şakak/alın veya çene/boyna açılır)
    s_expand: float | None = None
    peak_top = bool(touches_top[k_peak])
    peak_bot = bool(touches_bot[k_peak])
    for k in search_ks:
        ki = int(k)
        flared = (
            span_s[ki] > 1.32 * h_peak
            or (bool(touches_top[ki]) and not peak_top)
            or (bool(touches_bot[ki]) and not peak_bot)
        )
        if flared:
            k_prev = ki - 1
            while k_prev > k_peak and (
                span_s[k_prev] > 1.32 * h_peak
                or (bool(touches_top[k_prev]) and not peak_top)
                or (bool(touches_bot[k_prev]) and not peak_bot)
            ):
                k_prev -= 1
            s_expand = float(s_vals[max(k_peak + 1, k_prev)])
            break

    # Sinyal 3: Görüntü gradyanı (kulak önü kıvrımındaki dikey kenar tepesi)
    s_edge: float | None = None
    if image_win is not None and image_win.size > 0 and float(np.std(image_win)) > 2.0:
        if image_win.ndim == 3 and image_win.shape[2] >= 3:
            gray = cv2.cvtColor(np.ascontiguousarray(image_win[:, :, :3], dtype=np.uint8), cv2.COLOR_RGB2GRAY)
        elif image_win.ndim == 2:
            gray = image_win
        else:
            gray = None
        if gray is not None:
            gray_f = cv2.GaussianBlur(gray.astype(np.float32), (3, 3), 0.8)
            gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3) * 0.25
            gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3) * 0.25
            g_ant = np.abs(gx * float(d_ant[0]) + gy * float(d_ant[1]))

            e_vals = np.zeros(len(search_ks), dtype=np.float64)
            for idx_e, k in enumerate(search_ks):
                sl = skin_b & (np.abs(s_ant - s_vals[int(k)]) <= half_step) & (np.abs(s_up) <= 0.90 * ear_h)
                if np.any(sl):
                    e_vals[idx_e] = float(g_ant[sl].mean())
            e_med = float(np.median(e_vals))
            k_best_e = int(np.argmax(e_vals))
            if e_vals[k_best_e] > max(12.0, 1.8 * e_med):
                s_edge = float(s_vals[int(search_ks[k_best_e])])

    if s_pinch is not None:
        s_cut = s_pinch
    elif s_expand is not None:
        if s_edge is not None and abs(s_edge - s_expand) <= 0.25 * ear_w:
            s_cut = 0.5 * (s_expand + s_edge)
        else:
            s_cut = s_expand
    elif s_edge is not None:
        s_cut = s_edge
    else:
        return None

    # Kesilmiş bölgeden kulak bileşenini çıkar
    cut_mask = (skin_b & (s_ant <= s_cut)).astype(np.uint8)
    n_cc, lab, _, _ = cv2.connectedComponentsWithStats(cut_mask, connectivity=8)
    if n_cc <= 1:
        return None

    ear_zone = (s_ant >= s_back) & (s_ant <= s_cut) & (np.abs(s_up) <= 1.20 * ear_h)
    best_id = 0
    best_ov = 0
    for cid in range(1, n_cc):
        ov = int(np.count_nonzero((lab == cid) & ear_zone))
        if ov > best_ov:
            best_ov = ov
            best_id = cid
    if best_id == 0 or best_ov < MIN_EAR_AREA_PX:
        return None

    comp = lab == best_id
    ys_c, xs_c = np.nonzero(comp)
    A_det = float(len(xs_c))
    if A_det < MIN_EAR_AREA_PX:
        return None
    ratio = A_det / A_flame
    if not (AREA_RATIO_MIN <= ratio <= AREA_RATIO_MAX):
        return None
    # Hem üst hem alt pencere kenarına değiyorsa kulak değil yanak şerididir
    if ys_c.min() <= 1 and ys_c.max() >= win_h - 2:
        return None

    u_c = float(xs_c.mean()) + x0
    v_c = float(ys_c.mean()) + y0
    shift_mm = math.hypot(u_c - cu_flame, v_c - cv_flame) / px_per_m * 1000.0
    if shift_mm > MAX_DETECT_SHIFT_MM:
        return None

    # Kesilmemiş dış çeperin önemli bir kısmı saç veya arka planla komşu olmalı
    k3 = np.ones((3, 3), dtype=np.uint8)
    ring = (cv2.dilate(comp.astype(np.uint8), k3) > 0) & (~comp)
    uncut_ring = ring & (s_ant <= s_cut - max(2.0, step))
    if not np.any(uncut_ring) or float(hair_or_bg[uncut_ring].mean()) < 0.45:
        return None

    sh, sw = _measure_component_scales(
        comp, flame_mask, seg_win, win_box, cu_flame, cv_flame, A_det, A_flame, d_ant, d_up,
        s_cut=s_cut, step=step, allow_body_as_outer=allow_body_as_outer,
    )
    return u_c, v_c, A_det, sh, sw


def _detect_ear_in_view(
    seg: np.ndarray,
    image: np.ndarray | None,
    flame_mask: np.ndarray,
    win_box: tuple[int, int, int, int],
    cu_flame: float,
    cv_flame: float,
    A_flame: float,
    d_ant: np.ndarray,
    d_up: np.ndarray,
    px_per_m: float,
    allow_body_as_outer: bool = False,
) -> tuple[float, float, float, float, float] | None:
    """Tek bir görünümde gerçek kulağın (cu_det, cv_det, A_det, scale_h, scale_w) değerlerini bulur; belirsizse None."""
    x0, y0, x1, y1 = win_box
    seg_win = seg[y0:y1, x0:x1]
    img_win = image[y0:y1, x0:x1] if image is not None else None

    skin_all = (seg == FACE_SKIN) | (seg == BODY_SKIN)
    if float(skin_all[y0:y1, x0:x1].sum()) < 0.25 * A_flame:
        return None

    # 1. Yöntem: Tüm cilt maskesinde (FACE_SKIN | BODY_SKIN) ana yüzden ayrık kulak bileşeni
    det = _detect_isolated_ear(
        skin_all, seg_win, win_box, cu_flame, cv_flame, A_flame, px_per_m,
        flame_mask=flame_mask, d_ant=d_ant, d_up=d_up, return_dims=True,
    )
    if det is not None:
        return det  # type: ignore[return-value]

    # 2. Yöntem: MediaPipe kulağı BODY_SKIN, yanağı FACE_SKIN (veya tersi) etiketlediyse tek sınıfta ayrık bileşen
    for cls in (BODY_SKIN, FACE_SKIN):
        cls_mask = seg == cls
        if float(cls_mask[y0:y1, x0:x1].sum()) < AREA_RATIO_MIN * A_flame:
            continue
        det = _detect_isolated_ear(
            cls_mask,
            seg_win,
            win_box,
            cu_flame,
            cv_flame,
            A_flame,
            px_per_m,
            max_shift_mm=min(MAX_DETECT_SHIFT_MM, 20.0),
            min_in_win_frac=0.80,
            min_hair_bg_ring=0.40,
            flame_mask=flame_mask,
            d_ant=d_ant,
            d_up=d_up,
            return_dims=True,
        )
        if det is not None:
            return det  # type: ignore[return-value]

    # 3. Yöntem: Kulak yanağa bitişikse arka saç/arka plan içine uzanan yarımadayı ayır
    # Boyun (BODY_SKIN) kulak memesine yapışıkken kulak FACE_SKIN ise önce yalnız FACE_SKIN dene
    face_win = seg_win == FACE_SKIN
    body_win = seg_win == BODY_SKIN
    near_ear = cv2.dilate(flame_mask, np.ones((7, 7), dtype=np.uint8)) > 0
    near_skin = float(skin_all[y0:y1, x0:x1][near_ear].sum())
    near_face = float(face_win[near_ear].sum())
    if near_skin > 0 and (near_face / near_skin) >= 0.70 and np.any(body_win):
        det = _detect_peninsula_ear(
            face_win, seg_win, img_win, flame_mask, win_box,
            cu_flame, cv_flame, A_flame, d_ant, d_up, px_per_m,
            allow_body_as_outer=True,
        )
        if det is not None:
            return det

    det = _detect_peninsula_ear(
        skin_all[y0:y1, x0:x1], seg_win, img_win, flame_mask, win_box,
        cu_flame, cv_flame, A_flame, d_ant, d_up, px_per_m,
    )
    if det is not None:
        return det
    # 4. Yöntem (kısa saç, kulak yanakla tek parça): kulağın hemen üstündeki satırlarda yüz teninin arka sınırı
    # (favori / saç çizgisi) belirgindir; o çizginin ARKASINDA kalan ten kulaktır.
    return _detect_ear_behind_sideburn(
        skin_all[y0:y1, x0:x1], flame_mask, win_box, cu_flame, cv_flame, d_ant, d_up,
        A_flame, face_win=face_win, seg_win=seg_win, return_dims=True,
    )


def _detect_ear_behind_sideburn(
    skin_win,
    flame_mask,
    win_box,
    cu_flame,
    cv_flame,
    d_ant,
    d_up,
    A_flame,
    face_win=None,
    seg_win=None,
    return_dims: bool = False,
):
    x0, y0, _, _ = win_box
    fy, fx = np.nonzero(flame_mask)
    if len(fx) < 20:
        _DIAG.append("yan1"); return None
    da = np.asarray(d_ant, np.float64)
    du = np.asarray(d_up, np.float64)
    da = da / max(np.linalg.norm(da), 1e-9)
    du = du / max(np.linalg.norm(du), 1e-9)

    def coords(xs, ys):
        px = xs + x0 - cu_flame
        py = ys + y0 - cv_flame
        return px * da[0] + py * da[1], px * du[0] + py * du[1]

    fa, fb = coords(fx.astype(np.float64), fy.astype(np.float64))
    a_lo, a_hi = np.percentile(fa, [3, 97])
    b_lo, b_hi = np.percentile(fb, [3, 97])
    w_f = float(a_hi - a_lo)
    h = float(b_hi - b_lo)
    if h < 8:
        _DIAG.append("yan2"); return None
    sy, sx = np.nonzero(skin_win)
    if len(sx) < 50:
        _DIAG.append("yan3"); return None
    sa, sb = coords(sx.astype(np.float64), sy.astype(np.float64))
    # Şakakta saç olan kişilerde de yeterli ten pikseli bulabilmek için gevşetilmiş şakak bandı
    band = (sb > b_hi + 0.20 * h) & (sb < b_hi + 0.90 * h)
    if band.sum() < 15:
        _DIAG.append("yan4"); return None
    a_line = float(np.percentile(sa[band], 3))            # favori çizgisi (yüz teninin arka sınırı)
    # Favori çizgisi kulağın arka kenarının önünde olmalı (dev ayrık leke / kel kafa yanlış eşleşmesini ele)
    if a_line <= a_lo + 0.15 * w_f:
        _DIAG.append("yan4b"); return None
    # Kulak satırları: teni favori çizgisinin belirgin arkasına uzanan satırlar (yanak bu satırlara katılmaz)
    rows = (sb > b_lo - 0.45 * h) & (sb < b_hi + 0.45 * h)
    post = rows & (sa < a_line - 0.12 * h)
    used_face_only = False
    if face_win is not None:
        # Kulak çoğu kez yüz teni, boyun vücut teni → önce yalnız yüz teni (boyun kulağa karışmasın)
        fs = face_win[sy, sx].astype(bool)
        if (post & fs).sum() >= 0.5 * post.sum() and (post & fs).sum() >= 30:
            post = post & fs
            used_face_only = True
    if post.sum() < 30:
        _DIAG.append(f"yan5 n={int(post.sum())} h={h:.0f}"); return None
    # Kopuk şakak/alın ten parçalarının b_top'u yukarı çekmesini engelle: FLAME kulağıyla en çok örtüşen bağlı bileşeni al
    Hw, Ww = skin_win.shape
    post_mask = np.zeros((Hw, Ww), dtype=np.uint8)
    post_mask[sy[post], sx[post]] = 1
    n_pcc, plab, pstats, _ = cv2.connectedComponentsWithStats(post_mask, connectivity=8)
    if n_pcc > 2:
        near_f = cv2.dilate((flame_mask > 0).astype(np.uint8), np.ones((7, 7), dtype=np.uint8)) > 0
        best_cid, best_ov, best_area = 0, -1, 0
        for cid in range(1, n_pcc):
            ov = int(np.count_nonzero((plab == cid) & near_f))
            ar = int(pstats[cid, cv2.CC_STAT_AREA])
            if ov > best_ov or (ov == best_ov and ar > best_area):
                best_cid, best_ov, best_area = cid, ov, ar
        if best_cid > 0:
            post = post & (plab[sy, sx] == best_cid)
    if post.sum() < 30:
        _DIAG.append(f"yan5b n={int(post.sum())} h={h:.0f}"); return None
    # Pencere kenarına dayanan bölge kırpılmış demektir (kulak penceredan büyük / yanlış bölge) → güvenme
    px_, py_ = sx[post], sy[post]
    edge_frac = float(np.mean((px_ <= 1) | (px_ >= Ww - 2) | (py_ <= 1) | (py_ >= Hw - 2)))
    if edge_frac > 0.01:
        _DIAG.append(f"yan6 kenar={edge_frac:.2f}"); return None

    b_top = float(np.percentile(sb[post], 98))
    b_bot = float(np.percentile(sb[post], 2))
    a_post = float(np.percentile(sa[post], 2))

    # Üst/alt/arka kenarların dışındaki şeritlerin saç/arka plan (veya yalnız FACE_SKIN seçildiyse boyun) olduğunu denetle
    yy_g, xx_g = np.mgrid[0:Hw, 0:Ww]
    ga, gb = coords(xx_g.astype(np.float64), yy_g.astype(np.float64))
    if seg_win is not None:
        non_skin = (seg_win != FACE_SKIN) if used_face_only else ((seg_win == HAIR) | (seg_win == BG))
    else:
        non_skin = ~(skin_win.astype(bool))

    col_band = (ga >= a_post) & (ga <= a_line - 0.12 * h)
    pad_h = max(4.0, 0.18 * h)
    above_strip = col_band & (gb > b_top + 1.5) & (gb <= b_top + pad_h)
    below_strip = col_band & (gb < b_bot - 1.5) & (gb >= b_bot - pad_h)

    # Her iki dikey kenar (üst ve alt) temizse yükseklik ölçeği kestir; alt kenar boyuna/çeneye karışıyorsa sabit tut
    top_clean = np.any(above_strip) and float(non_skin[above_strip].mean()) >= 0.55
    bot_clean = (
        (b_bot > b_lo - 0.36 * h)
        and np.any(below_strip)
        and float(non_skin[below_strip].mean()) >= 0.55
    )
    scale_h = 1.0
    if top_clean and bot_clean:
        sh_raw = (b_top - b_bot) / h
        if 0.70 <= sh_raw <= 1.45:
            scale_h = float(np.clip(sh_raw, SCALE_MIN, SCALE_MAX))
            cb = 0.5 * (b_top + b_bot) - 0.5 * (b_hi + b_lo)
        else:
            cb = b_top - b_hi
    else:
        cb = b_top - b_hi

    # Arka kenar güvenilirse ve ön kök FLAME'e ankrajlıysa genişlik ölçeğini (scale_w) kestir
    scale_w = 1.0
    pad_w = max(4.0, 0.18 * max(w_f, 4.0))
    back_strip = (gb >= b_bot) & (gb <= b_top) & (ga < a_post - 1.5) & (ga >= a_post - pad_w)
    post_clean = w_f >= 6.0 and np.any(back_strip) and float(non_skin[back_strip].mean()) >= 0.55
    if post_clean:
        sw_raw = (a_hi - a_post) / w_f
        if 0.70 <= sw_raw <= 1.45:
            scale_w = float(np.clip(sw_raw, SCALE_MIN, SCALE_MAX))
            # Ölçekleme sonrası arka kenarın tam a_post'a oturması için merkez kayması
            ca = (a_post - a_lo) + 0.5 * (scale_w - 1.0) * w_f
        else:
            ca = a_post - a_lo
    else:
        ca = a_post - a_lo

    if abs(ca) > 0.35 * h or abs(cb) > 0.35 * h or abs(a_post - a_lo) > 0.45 * h:
        _DIAG.append(f"yan8 ca={ca / h:.2f}h cb={cb / h:.2f}h"); return None
    cu = cu_flame + ca * da[0] + cb * du[0]
    cv = cv_flame + ca * da[1] + cb * du[1]
    A_det = float(A_flame) * scale_h * scale_w
    if return_dims:
        return float(cu), float(cv), float(A_det), float(scale_h), float(scale_w)
    return float(cu), float(cv), float(A_det)


def _fit_single_ear(
    verts: np.ndarray,
    faces: np.ndarray,
    vn_raw: np.ndarray,
    ear_idx: np.ndarray,
    views: list[Any],
    cameras: dict[str, dict],
    masks: dict[str, np.ndarray],
) -> tuple[np.ndarray, float, float, list[str], bool]:
    """Tek bir kulak için tüm uygun profil/çapraz görünümlerden 3B öteleme (m) ve (scale_h, scale_w) kestirir."""
    ear_centroid = verts[ear_idx].mean(axis=0)
    n_ear = _ear_outward_normal(verts, vn_raw, ear_idx)

    shifts_3d: list[np.ndarray] = []
    scales_h: list[float] = []
    scales_w: list[float] = []
    weights: list[float] = []
    used_views: list[str] = []
    # Tam profile yakın (cos ≥ 0.78, ~±90°) görünüm varsa eğik 45° tahminlere göre önceliklidir
    profile_cos_min = 0.78
    has_profile_candidate = False

    for view in views:
        try:
            slot = getattr(view, "slot", None)
            if not slot or slot not in cameras:
                continue
            cam_dict = cameras[slot]
            parsed = _parse_camera(cam_dict)
            if parsed is None:
                continue
            R, t, f, _, _ = parsed

            seg, image = _get_view_seg_and_image(view)
            if seg is None:
                _DIAG.append(f"{slot}:seg-yok")
                continue
            H, W = seg.shape[:2]
            if H < 16 or W < 16:
                continue

            # Geometrik görünürlük: kulak normali kameraya cos > 0.5 ile bakmalı
            ear_c_cam = ear_centroid @ R.T + t
            z_c = float(ear_c_cam[2])
            if z_c <= 0.05:
                continue
            to_cam = -ear_c_cam / max(float(np.linalg.norm(ear_c_cam)), 1e-12)
            n_ear_cam = n_ear @ R.T
            cos_val = float(np.dot(n_ear_cam, to_cam))
            if cos_val <= COS_MIN:
                _DIAG.append(f"{slot}:cos={cos_val:.2f}")
                continue
            if cos_val >= profile_cos_min:
                has_profile_candidate = True

            px_per_m = f / z_c
            if not math.isfinite(px_per_m) or px_per_m <= 10.0:
                continue

            proj = _rasterize_flame_ear(verts, faces, ear_idx, cam_dict, W, H, px_per_m)
            if proj is None:
                _DIAG.append(f"{slot}:izdusum-yok")
                continue
            flame_mask, win_box, cu_flame, cv_flame, A_flame = proj

            d_ant, d_up = _anterior_and_up_2d(verts, masks, ear_centroid, cam_dict)
            det = _detect_ear_in_view(
                seg, image, flame_mask, win_box, cu_flame, cv_flame, A_flame, d_ant, d_up, px_per_m
            )
            if det is None:
                _DIAG.append(f"{slot}:kulak-bulunamadi(A_flame={A_flame:.0f})")
                continue

            cu_det, cv_det, _A_det, scale_h_i, scale_w_i = det
            du = cu_det - cu_flame
            dv = cv_det - cv_flame

            # 2B merkez kaymasını kamera görüntü düzleminde (derinlik = kulak merkezi derinliği) 3B'ye yükselt
            delta_cam = np.array([du * z_c / f, dv * z_c / f, 0.0], dtype=np.float64)
            shift_3d_i = R.T @ delta_cam
            if not (
                np.all(np.isfinite(shift_3d_i))
                and math.isfinite(scale_h_i)
                and math.isfinite(scale_w_i)
            ):
                continue

            shifts_3d.append(shift_3d_i)
            scales_h.append(scale_h_i)
            scales_w.append(scale_w_i)
            weights.append(cos_val)
            used_views.append(str(slot))
        except Exception as e_v:
            _DIAG.append(f"{slot}:hata {e_v!r}"[:120])
            continue

    if not weights:
        return np.zeros(3, dtype=np.float64), 1.0, 1.0, [], False

    # Tam profile yakın (cos ≥ 0.78) en az bir görünüm başarılı olduysa yalnız onları kullan (45° kısaltması bozmasın)
    prof_idx = [i for i, wv in enumerate(weights) if wv >= profile_cos_min]
    oblique_only = False
    if prof_idx:
        shifts_3d = [shifts_3d[i] for i in prof_idx]
        scales_h = [scales_h[i] for i in prof_idx]
        scales_w = [scales_w[i] for i in prof_idx]
        weights = [weights[i] for i in prof_idx]
        used_views = [used_views[i] for i in prof_idx]
    else:
        # 90° profil görünümü mevcut olduğu halde kulak bulunamadıysa (saç örtülü / belirsiz),
        # kısaltılmış 45° görünüme güvenip kulağı şakağa fırlatma; karşı taraf varsa simetri aynalar.
        if has_profile_candidate:
            _DIAG.append("profil-basarisiz-egik-atlandi")
            return np.zeros(3, dtype=np.float64), 1.0, 1.0, [], False
        oblique_only = True

    w_arr = np.asarray(weights, dtype=np.float64)
    w_sum = float(w_arr.sum())
    if w_sum <= 1e-12:
        return np.zeros(3, dtype=np.float64), 1.0, 1.0, [], False

    shift_3d = (np.stack(shifts_3d, axis=0) * w_arr[:, None]).sum(axis=0) / w_sum
    scale_h = float(np.dot(np.asarray(scales_h, dtype=np.float64), w_arr) / w_sum)
    scale_w = 1.0 if oblique_only else float(np.dot(np.asarray(scales_w, dtype=np.float64), w_arr) / w_sum)

    # Sıkıştırma: profilde |shift_y| ≤ 7 mm, |shift| ≤ 15 mm; yalnız eğik 45° varsa daha ihtiyatlı (4 mm / 6 mm)
    max_shift_y_m = (4.0 if oblique_only else MAX_APPLY_SHIFT_Y_MM) / 1000.0
    shift_3d[1] = float(np.clip(shift_3d[1], -max_shift_y_m, max_shift_y_m))
    max_shift_m = (6.0 if oblique_only else MAX_APPLY_SHIFT_MM) / 1000.0
    shift_norm = float(np.linalg.norm(shift_3d))
    if shift_norm > max_shift_m and shift_norm > 1e-12:
        shift_3d = shift_3d * (max_shift_m / shift_norm)
    scale_h = float(np.clip(scale_h, SCALE_MIN, SCALE_MAX))
    scale_w = float(np.clip(scale_w, SCALE_MIN, SCALE_MAX))

    return shift_3d, scale_h, scale_w, used_views, True


def _find_front_view(views: list[Any], cameras: dict[str, dict]) -> tuple[Any, dict] | None:
    """Ön görünümü (önce slot=='front', yoksa kamerası doğrudan önden bakanı) bulur."""
    for v in views:
        slot = getattr(v, "slot", None)
        if slot == "front" and slot in cameras:
            if _parse_camera(cameras[slot]) is not None:
                return v, cameras[slot]
    best: tuple[float, Any, dict] | None = None
    for v in views:
        slot = getattr(v, "slot", None)
        if not slot or slot not in cameras:
            continue
        parsed = _parse_camera(cameras[slot])
        if parsed is None:
            continue
        R = parsed[0]
        vd = -R[2, :]
        vn = float(np.linalg.norm(vd))
        if vn > 1e-8:
            fz = float(vd[2] / vn)
            if fz >= 0.95 and (best is None or fz > best[0]):
                best = (fz, v, cameras[slot])
    return (best[1], best[2]) if best is not None else None


def _verify_front_ear_top(
    verts: np.ndarray,
    ear_idx: np.ndarray,
    shift_m: np.ndarray,
    scale_vec: np.ndarray,
    views: list[Any],
    cameras: dict[str, dict],
    rot_deg: float = 0.0,
) -> np.ndarray:
    """Ön görünüm segmentasyonunda yukarı kaydırılmış kulak tepesini doğrular.

    Yukarı kayma (shift_y > 0) sonrası kulak tepesi gerçek kulağın üstünde BG veya HAIR üzerine
    düşüyorsa, düşmeyene (veya 0'a) kadar yukarı kaymayı kademeli olarak azaltır.
    """
    sy_orig = float(shift_m[1])
    if sy_orig <= 1e-5:
        return shift_m
    front_pair = _find_front_view(views, cameras)
    if front_pair is None:
        return shift_m
    front_view, cam_dict = front_pair
    seg, _ = _get_view_seg_and_image(front_view)
    if seg is None:
        return shift_m
    H, W = seg.shape[:2]
    if H < 16 or W < 16:
        return shift_m

    ear_v = np.asarray(verts[ear_idx], dtype=np.float64)
    if len(ear_v) < 3:
        return shift_m
    centroid = ear_v.mean(axis=0)
    side_sign = 1.0 if float(centroid[0]) >= 0.0 else -1.0

    # Ölçeklenmiş, x/z kaydırılmış ve (varsa) 1. aşama dışa açılma uygulanmış temel kulak köşeleri
    base_xz = centroid[None, :] + (ear_v - centroid[None, :]) * scale_vec[None, :]
    base_xz[:, 0] += float(shift_m[0])
    base_xz[:, 2] += float(shift_m[2])
    if abs(rot_deg) >= PROTRUSION_MIN_APPLY_DEG:
        p_root_b = _ear_root_pivot(base_xz, np.arange(len(base_xz), dtype=np.int64))
        base_xz = _rotate_ear_points(base_xz, p_root_b, side_sign, rot_deg)

    # Ön görünüm 2B eksenleri: dışa doğru (d_out) ve yukarı (d_up)
    uv_c = project_points(centroid[None, :], cam_dict)[0].astype(np.float64)
    uv_lat = project_points(
        (centroid + np.array([side_sign * 0.03, 0.0, 0.0], dtype=np.float64))[None, :], cam_dict
    )[0].astype(np.float64)
    d_out_raw = uv_lat - uv_c
    n_out = float(np.linalg.norm(d_out_raw))
    if n_out < 1e-6:
        return shift_m
    d_out = d_out_raw / n_out

    uv_up_p = project_points(
        (centroid + np.array([0.0, 0.03, 0.0], dtype=np.float64))[None, :], cam_dict
    )[0].astype(np.float64)
    d_up_raw = uv_up_p - uv_c
    d_up_raw = d_up_raw - float(np.dot(d_up_raw, d_out)) * d_out
    n_up = float(np.linalg.norm(d_up_raw))
    if n_up < 1e-6:
        d_up = np.array([-d_out[1], d_out[0]], dtype=np.float64)
        if d_up[1] > 0.0:
            d_up = -d_up
    else:
        d_up = d_up_raw / n_up

    # Ön görünüm 2B izdüşümünde kulak tepesinin dış siluet köşelerini seç (perspektif etkisine duyarlı)
    uv0 = project_points(base_xz, cam_dict).astype(np.float64)
    rel0 = uv0 - uv_c[None, :]
    s_up0 = rel0 @ d_up
    s_out0 = rel0 @ d_out
    h_2d = float(s_up0.max() - s_up0.min())
    if h_2d < 4.0:
        return shift_m
    top_local = np.nonzero(s_up0 >= float(s_up0.max()) - 0.20 * h_2d)[0]
    if len(top_local) < 5:
        k_top = min(6, len(ear_v))
        top_local = np.argsort(s_up0)[-k_top:]
    if len(top_local) >= 4:
        out_vals = s_out0[top_local]
        outer = out_vals >= float(np.median(out_vals))
        if int(outer.sum()) >= 3:
            top_local = top_local[outer]

    # Ön görünümde gerçek kulak teninin görünür olup olmadığını sına (saçla tamamen örtülü kulakta HAIR yanlış alarm vermesin)
    def _ear_skin_frac(sy: float) -> float:
        pts = base_xz.copy()
        pts[:, 1] += sy
        uv_e = project_points(pts, cam_dict).astype(np.float64)
        ue = np.round(uv_e[:, 0]).astype(np.int32)
        ve = np.round(uv_e[:, 1]).astype(np.int32)
        in_e = (ue >= 0) & (ue < W) & (ve >= 0) & (ve < H)
        if not np.any(in_e):
            return 0.0
        c_e = seg[ve[in_e], ue[in_e]]
        return float(np.mean((c_e == FACE_SKIN) | (c_e == BODY_SKIN)))

    has_front_ear_skin = max(_ear_skin_frac(0.0), _ear_skin_frac(0.5 * sy_orig)) >= 0.10
    top_base = base_xz[top_local]

    def _top_on_bg_or_hair(sy: float) -> bool:
        pts = top_base.copy()
        pts[:, 1] += sy
        uv = project_points(pts, cam_dict).astype(np.float64)
        ui = np.round(uv[:, 0]).astype(np.int32)
        vi = np.round(uv[:, 1]).astype(np.int32)
        in_b = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
        bad = np.zeros(len(pts), dtype=bool)
        bad[~in_b] = True
        if np.any(in_b):
            c = seg[vi[in_b], ui[in_b]]
            is_bad = (c == BG) | ((c == HAIR) if has_front_ear_skin else False)
            bad[in_b] = is_bad
        return float(bad.mean()) >= 0.35

    if not _top_on_bg_or_hair(sy_orig):
        return shift_m

    # Kulak tepesi BG/HAIR üzerine düşmeyene kadar (veya 0'a dek) yukarı kaymayı 0.5 mm adımlarla azalt
    step_m = 0.0005
    n_steps = max(1, int(math.ceil(sy_orig / step_m)))
    sy_new = 0.0
    for k in range(1, n_steps + 1):
        cand = max(0.0, sy_orig - k * step_m)
        if not _top_on_bg_or_hair(cand):
            sy_new = cand
            break
    out = shift_m.copy()
    out[1] = sy_new
    _DIAG.append(f"front-y:{sy_orig * 1000.0:.1f}->{sy_new * 1000.0:.1f}mm")
    return out


def _ear_root_pivot(verts: np.ndarray, ear_idx: np.ndarray) -> np.ndarray:
    """Kulak kökü ekseni pivotu: kafaya en yakın (en küçük |x|) kulak köşelerinden geçen dikey eksen noktası.

    Not: Dönüş dikey (+y) eksen etrafında yapıldığından (x_root, z_root) menteşe konumunu belirler.
    Kafaya en yakın alt %20 |x| köşelerinin medyan x'i ve ön-orta (75. yüzdelik) z'si alınır.
    """
    ev = np.asarray(verts[ear_idx], dtype=np.float64)
    abs_x = np.abs(ev[:, 0])
    n_root = max(3, min(len(ev), int(round(0.20 * len(ev)))))
    if n_root < len(ev):
        part = np.argpartition(abs_x, n_root - 1)[:n_root]
        root_v = ev[part]
    else:
        root_v = ev
    return np.array(
        [
            float(np.median(root_v[:, 0])),
            float(np.mean(ev[:, 1])),
            float(np.percentile(root_v[:, 2], 75)),
        ],
        dtype=np.float64,
    )


def _rotate_ear_points(
    pts: np.ndarray,
    pivot: np.ndarray,
    side_sign: float,
    angle_deg: float,
) -> np.ndarray:
    """Noktaları dikey kulak kökü ekseni (+y) etrafında dışa doğru angle_deg derece döndürür.

    side_sign = +1.0 (sol kulak, x > 0) veya -1.0 (sağ kulak, x < 0).
    Pozitif açı kulak arkasını (-z) kafadan dışa (±x) açar: R_y(-side_sign * theta).
    """
    arr = np.asarray(pts, dtype=np.float64)
    if abs(angle_deg) < 1e-9:
        return arr.copy()
    th = math.radians(angle_deg)
    c, s = math.cos(th), math.sin(th)
    dp = arr - pivot[None, :]
    out = arr.copy()
    out[:, 0] = pivot[0] + dp[:, 0] * c - side_sign * dp[:, 2] * s
    out[:, 2] = pivot[2] + side_sign * dp[:, 0] * s + dp[:, 2] * c
    return out


def _ear_local_edges(
    faces: np.ndarray,
    ear_idx: np.ndarray,
    n_verts: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Kulak üçgenlerinin benzersiz köşe indekslerini ve yerel kenar çiftlerini döndürür."""
    if faces is not None and len(faces) > 0:
        f = np.asarray(faces, dtype=np.int64)
        if f.ndim == 2 and f.shape[1] == 3:
            valid = (f >= 0).all(axis=1) & (f < n_verts).all(axis=1)
            f = f[valid]
            in_ear = np.zeros(n_verts, dtype=bool)
            in_ear[ear_idx] = True
            ear_faces = f[in_ear[f].all(axis=1)]
            if len(ear_faces) == 0:
                ear_faces = f[in_ear[f].sum(axis=1) >= 2]
            if len(ear_faces) > 0:
                sub_v_idx, inv = np.unique(ear_faces, return_inverse=True)
                f_loc = inv.reshape(-1, 3)
                edges = np.concatenate([f_loc[:, [0, 1]], f_loc[:, [1, 2]], f_loc[:, [2, 0]]], axis=0)
                edges = np.unique(np.sort(edges, axis=1), axis=0)
                return sub_v_idx.astype(np.int64), edges.astype(np.int64)
    return ear_idx.astype(np.int64), np.zeros((0, 2), dtype=np.int64)


def _scanline_max_s_out(
    s_out_v: np.ndarray,
    s_up_v: np.ndarray,
    edges_loc: np.ndarray,
    ys_core: np.ndarray,
    band_half: float,
) -> np.ndarray:
    """Her dikey tarama satırında (ys_core) izdüşen kulak mesh'inin en dış s_out değerini döndürür."""
    K = len(ys_core)
    out = np.full(K, np.nan, dtype=np.float64)
    if len(edges_loc) > 0:
        y0 = s_up_v[edges_loc[:, 0]]
        y1 = s_up_v[edges_loc[:, 1]]
        x0 = s_out_v[edges_loc[:, 0]]
        x1 = s_out_v[edges_loc[:, 1]]
        dy = y1 - y0
        cross = ((y0[:, None] <= ys_core[None, :]) & (y1[:, None] > ys_core[None, :])) | (
            (y1[:, None] <= ys_core[None, :]) & (y0[:, None] > ys_core[None, :])
        )
        safe_dy = np.where(np.abs(dy) > 1e-9, dy, 1.0)
        t = (ys_core[None, :] - y0[:, None]) / safe_dy[:, None]
        x_int = x0[:, None] + t * (x1 - x0)[:, None]
        x_masked = np.where(cross, x_int, -np.inf)
        col_max = x_masked.max(axis=0)
        good = np.isfinite(col_max)
        out[good] = col_max[good]
        return out

    for k, yk in enumerate(ys_core):
        sel = np.abs(s_up_v - yk) <= band_half
        if np.any(sel):
            out[k] = float(s_out_v[sel].max())
    return out


def _scan_band_skin_outer(
    ys_band: np.ndarray,
    uv_root: np.ndarray,
    d_out: np.ndarray,
    d_up: np.ndarray,
    s_grid: np.ndarray,
    s_head_ext: float,
    person_main: np.ndarray,
    skin_main: np.ndarray,
) -> float:
    """Belirli bir dikey şeritte kafaya bağlı cildin en dış yanal uzanımını döndürür (yoksa -inf)."""
    H, W = skin_main.shape
    M = len(s_grid)
    inner_end = int(np.searchsorted(s_grid, max(s_head_ext, 0.0) + 2.0, side="right"))
    inner_end = max(1, min(inner_end, M))
    U = uv_root[0] + s_grid[None, :] * d_out[0] + ys_band[:, None] * d_up[0]
    V = uv_root[1] + s_grid[None, :] * d_out[1] + ys_band[:, None] * d_up[1]
    ui = np.round(U).astype(np.int32)
    vi = np.round(V).astype(np.int32)
    in_img = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    ui_c = np.clip(ui, 0, W - 1)
    vi_c = np.clip(vi, 0, H - 1)
    row_p = np.where(in_img, person_main[vi_c, ui_c], False)
    row_s = np.where(in_img, skin_main[vi_c, ui_c], False)

    vals: list[float] = []
    for k in range(len(ys_band)):
        p_in = np.nonzero(row_p[k, :inner_end])[0]
        if len(p_in) == 0:
            continue
        j_enter = int(p_in[0])
        j_end = M - 1
        for j in range(j_enter, M - 1):
            if (not row_p[k, j]) and (not row_p[k, j + 1]):
                j_end = j - 1
                break
        if j_end < j_enter:
            continue
        sk_idx = np.nonzero(row_s[k, j_enter : j_end + 1])[0]
        if len(sk_idx) > 0:
            vals.append(float(s_grid[j_enter + int(sk_idx[-1])]))
    if not vals:
        return -np.inf
    return float(np.percentile(vals, 85))


def _estimate_protrusion_in_view(
    verts: np.ndarray,
    ear_idx: np.ndarray,
    non_ear_idx: np.ndarray,
    sub_v_idx: np.ndarray,
    edges_loc: np.ndarray,
    p_root: np.ndarray,
    n_ear: np.ndarray,
    side_sign: float,
    view: Any,
    cam_dict: dict,
) -> tuple[float, float] | None:
    """Ön görünüm veya uygun ±45° arka-yüzey görünümünden kulak dışa açılma açısını (deg, ağırlık) kestirir."""
    slot = str(getattr(view, "slot", "?"))
    parsed = _parse_camera(cam_dict)
    if parsed is None:
        return None
    R, t, f, _, _ = parsed

    seg, _ = _get_view_seg_and_image(view)
    if seg is None:
        return None
    H, W = seg.shape[:2]
    if H < 16 or W < 16:
        return None

    ear_centroid = verts[ear_idx].mean(axis=0)
    ear_c_cam = ear_centroid @ R.T + t
    z_c = float(ear_c_cam[2])
    if z_c <= 0.05:
        return None
    px_per_m = f / z_c
    if not math.isfinite(px_per_m) or px_per_m <= 10.0:
        return None

    # Kamera ön yarımküreden bakmalı; tam profil (kulak doğrudan kameraya bakıyorsa) elenir
    view_dir = -R[2, :]
    vn = float(np.linalg.norm(view_dir))
    if vn < 1e-8 or float(view_dir[2] / vn) < 0.45:
        return None

    to_cam = -ear_c_cam / max(float(np.linalg.norm(ear_c_cam)), 1e-12)
    cos_val = float(np.dot(n_ear @ R.T, to_cam))
    if cos_val > 0.75:
        return None

    # 2B yanal dış (d_out) ve yukarı (d_up) birim vektörleri
    uv_root = project_points(p_root[None, :], cam_dict)[0].astype(np.float64)
    uv_lat = project_points(
        (p_root + np.array([side_sign * 0.03, 0.0, 0.0], dtype=np.float64))[None, :], cam_dict
    )[0].astype(np.float64)
    d_out_raw = uv_lat - uv_root
    lat_norm = float(np.linalg.norm(d_out_raw))
    if lat_norm < 0.45 * 0.03 * px_per_m:
        return None
    d_out = d_out_raw / lat_norm

    uv_up = project_points(
        (p_root + np.array([0.0, 0.03, 0.0], dtype=np.float64))[None, :], cam_dict
    )[0].astype(np.float64)
    d_up_raw = uv_up - uv_root
    d_up_raw = d_up_raw - float(np.dot(d_up_raw, d_out)) * d_out
    n_up = float(np.linalg.norm(d_up_raw))
    if n_up < 1e-6:
        d_up = np.array([-d_out[1], d_out[0]], dtype=np.float64)
        if d_up[1] > 0.0:
            d_up = -d_up
    else:
        d_up = d_up_raw / n_up

    # FLAME kulağı görüntü sınırları içinde olmalı
    uv_ear0 = project_points(verts[ear_idx], cam_dict).astype(np.float64)
    in_b = (uv_ear0[:, 0] >= 0.0) & (uv_ear0[:, 0] < W) & (uv_ear0[:, 1] >= 0.0) & (uv_ear0[:, 1] < H)
    if float(in_b.mean()) < 0.70:
        _DIAG.append(f"{slot}:cikinti-sinir-disi")
        return None

    ear0_up = (uv_ear0 - uv_root[None, :]) @ d_up
    b_lo, b_hi = float(np.percentile(ear0_up, 3)), float(np.percentile(ear0_up, 97))
    ear_h = b_hi - b_lo
    if ear_h < 8.0:
        _DIAG.append(f"{slot}:cikinti-kucuk-kulak")
        return None

    n_slices = int(np.clip(round(0.76 * ear_h), 9, 41))
    ys_core = np.linspace(b_lo + 0.12 * ear_h, b_hi - 0.12 * ear_h, n_slices)
    band_half = max(2.0, 0.10 * ear_h)
    sub_verts = verts[sub_v_idx]

    def _flame_profile(theta_deg: float) -> np.ndarray:
        pts_th = _rotate_ear_points(sub_verts, p_root, side_sign, theta_deg)
        uv_th = project_points(pts_th, cam_dict).astype(np.float64)
        rel = uv_th - uv_root[None, :]
        return _scanline_max_s_out(rel @ d_out, rel @ d_up, edges_loc, ys_core, band_half)

    prof_0 = _flame_profile(0.0)
    prof_max = _flame_profile(PROTRUSION_MAX_DEG)
    valid_f = np.isfinite(prof_0) & np.isfinite(prof_max)
    if int(valid_f.sum()) < 4:
        _DIAG.append(f"{slot}:cikinti-tarama-yok")
        return None

    s0_ext = float(np.percentile(prof_0[valid_f], 90))
    smax_ext = float(np.percentile(prof_max[valid_f], 90))
    sens_px = smax_ext - s0_ext
    sens_mm = sens_px / px_per_m * 1000.0
    if sens_mm < PROTRUSION_MIN_SENS_MM or sens_px < 2.0:
        _DIAG.append(f"{slot}:cikinti-duyarlilik({sens_mm:.1f}mm)")
        return None

    # Kulak dışındaki FLAME kafasının kulak yüksekliğindeki yanal sınırı
    if len(non_ear_idx) > 0:
        uv_head = project_points(verts[non_ear_idx], cam_dict).astype(np.float64)
        rel_h = uv_head - uv_root[None, :]
        h_out = rel_h @ d_out
        h_up = rel_h @ d_up
        in_band = (h_up >= b_lo - 0.15 * ear_h) & (h_up <= b_hi + 0.15 * ear_h)
        s_head_ext = float(np.percentile(h_out[in_band], 98)) if np.any(in_band) else s0_ext
    else:
        uv_head = uv_ear0
        s_head_ext = s0_ext

    # Ana kişi bileşeni (FLAME kafasıyla örtüşen bağlı ön-plan bileşeni)
    person_mask = (seg != BG).astype(np.uint8)
    n_cc, lab_p, _, _ = cv2.connectedComponentsWithStats(person_mask, connectivity=8)
    if n_cc <= 1:
        _DIAG.append(f"{slot}:cikinti-kisi-yok")
        return None

    hu = np.round(uv_head[:, 0]).astype(np.int32)
    hv = np.round(uv_head[:, 1]).astype(np.int32)
    h_in = (hu >= 0) & (hu < W) & (hv >= 0) & (hv < H)
    if not np.any(h_in):
        _DIAG.append(f"{slot}:cikinti-kafa-disarda")
        return None
    hit_labs = lab_p[hv[h_in], hu[h_in]]
    hit_labs = hit_labs[hit_labs > 0]
    if len(hit_labs) == 0:
        _DIAG.append(f"{slot}:cikinti-kisi-yok")
        return None
    uniq_l, cnt_l = np.unique(hit_labs, return_counts=True)
    main_lab = int(uniq_l[int(np.argmax(cnt_l))])
    person_main = lab_p == main_lab
    skin_main = ((seg == FACE_SKIN) | (seg == BODY_SKIN)) & person_main

    # Kafa içinden dışa doğru yatay tarama ızgarası
    s_in_start = min(s_head_ext, s0_ext, 0.0) - max(8.0, 0.015 * px_per_m)
    s_out_limit = max(smax_ext, s_head_ext) + max(14.0, 0.018 * px_per_m)
    s_grid = np.arange(s_in_start, s_out_limit + 1.0, 1.0, dtype=np.float64)
    M = len(s_grid)
    if M < 6:
        return None
    inner_end = int(np.searchsorted(s_grid, max(s_head_ext, 0.0) + 2.0, side="right"))
    inner_end = max(1, min(inner_end, M))

    U = uv_root[0] + s_grid[None, :] * d_out[0] + ys_core[:, None] * d_up[0]
    V = uv_root[1] + s_grid[None, :] * d_out[1] + ys_core[:, None] * d_up[1]
    ui = np.round(U).astype(np.int32)
    vi = np.round(V).astype(np.int32)
    in_img = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    ui_c = np.clip(ui, 0, W - 1)
    vi_c = np.clip(vi, 0, H - 1)

    row_p = np.where(in_img, person_main[vi_c, ui_c], False)
    row_s = np.where(in_img, skin_main[vi_c, ui_c], False)
    row_hair = np.where(in_img, (seg[vi_c, ui_c] == HAIR), False)

    s_real = np.full(n_slices, np.nan, dtype=np.float64)
    n_clipped = 0
    n_hair_covered = 0

    for k in range(n_slices):
        if not valid_f[k]:
            continue
        # Kafa tarafında kişi maskesine giriş noktası bulunmalı (kafaya/yüze bağlılık şartı)
        p_in = np.nonzero(row_p[k, :inner_end])[0]
        if len(p_in) == 0:
            continue
        j_enter = int(p_in[0])

        # Kafa/yüz tarafından kesintisiz (≥2 px arka plan boşluğu olmadan) dışa yürü
        j_end = M - 1
        for j in range(j_enter, M - 1):
            if (not row_p[k, j]) and (not row_p[k, j + 1]):
                j_end = j - 1
                break
        if j_end < j_enter:
            continue

        sk_rel = np.nonzero(row_s[k, j_enter : j_end + 1])[0]
        if len(sk_rel) == 0:
            if bool(row_hair[k, j_enter : j_end + 1].any()):
                n_hair_covered += 1
            continue
        j_last_skin = j_enter + int(sk_rel[-1])

        # Cilt arama sınırına veya görüntü kenarına kadar dayanmışsa belirsiz (tüm görüntü cilt / el / duvar)
        if j_last_skin >= M - 3 or not bool(in_img[k, min(M - 1, j_last_skin + 2)]):
            n_clipped += 1
            continue

        s_val = float(s_grid[j_last_skin])
        # FLAME kulağının belirgin içinde bitip dışında saç başlıyorsa kulak saçla örtülüdür
        if s_val < prof_0[k] - 2.0 and bool(row_hair[k, j_last_skin + 1 : min(M, j_last_skin + 6)].any()):
            n_hair_covered += 1
            continue

        s_real[k] = s_val

    n_tot = int(valid_f.sum())
    if n_clipped > 0.25 * n_tot:
        _DIAG.append(f"{slot}:cikinti-ten-tasmis({n_clipped}/{n_tot})")
        return None
    if n_hair_covered > 0.50 * n_tot:
        _DIAG.append(f"{slot}:cikinti-sac-ortulu({n_hair_covered}/{n_tot})")
        return None

    valid_both = valid_f & np.isfinite(s_real)
    if int(valid_both.sum()) < max(4, int(math.ceil(0.40 * n_tot))):
        _DIAG.append(f"{slot}:cikinti-yetersiz-satir({int(valid_both.sum())}/{n_tot})")
        return None

    s_real_ext = float(np.percentile(s_real[valid_both], 90))
    s0_match = float(np.percentile(prof_0[valid_both], 90))
    smax_match = float(np.percentile(prof_max[valid_both], 90))

    # Dikey belirsizlik koruması: kulağın HEM üstünde HEM altında aynı genişlikte cilt varsa kulak çıkıntısı değildir
    ys_above = np.linspace(b_hi + 0.20 * ear_h, b_hi + 0.70 * ear_h, 7)
    ys_below = np.linspace(b_lo - 0.70 * ear_h, b_lo - 0.20 * ear_h, 7)
    s_above = _scan_band_skin_outer(ys_above, uv_root, d_out, d_up, s_grid, s_head_ext, person_main, skin_main)
    s_below = _scan_band_skin_outer(ys_below, uv_root, d_out, d_up, s_grid, s_head_ext, person_main, skin_main)
    if s_above >= s_real_ext - 1.5 and s_below >= s_real_ext - 1.5:
        _DIAG.append(f"{slot}:cikinti-belirsiz-dikey")
        return None

    # Kafa/yanak arkasında gizli kulak koruması (±45° uzak kulak kafa siluetinin dışına çıkmıyorsa kullanma)
    if s_real_ext <= s_head_ext + 1.5 and s0_match <= s_head_ext + 1.5:
        _DIAG.append(f"{slot}:cikinti-kafa-arkasinda")
        return None

    # Aşırı geniş / aşırı içeride taşma koruması
    max_excess_px = max(10.0, 0.012 * px_per_m)
    if s_real_ext > smax_match + max_excess_px:
        _DIAG.append(f"{slot}:cikinti-asiri-genis")
        return None
    if s_real_ext < s0_match - max_excess_px:
        _DIAG.append(f"{slot}:cikinti-icerde")
        return None

    # 1B ikiye bölme ile s_flame(theta) == s_real_ext sağlayan açıyı [0°, 20°] içinde çöz
    if s_real_ext <= s0_match:
        theta_i = PROTRUSION_MIN_DEG
    elif s_real_ext >= smax_match:
        theta_i = PROTRUSION_MAX_DEG
    else:
        lo, hi = PROTRUSION_MIN_DEG, PROTRUSION_MAX_DEG
        for _ in range(10):
            mid = 0.5 * (lo + hi)
            p_mid = _flame_profile(mid)
            ok_m = valid_both & np.isfinite(p_mid)
            if not np.any(ok_m):
                break
            s_mid = float(np.percentile(p_mid[ok_m], 90))
            if s_mid < s_real_ext:
                lo = mid
            else:
                hi = mid
        theta_i = 0.5 * (lo + hi)

    theta_i = float(np.clip(theta_i, PROTRUSION_MIN_DEG, PROTRUSION_MAX_DEG))
    return theta_i, float(sens_mm)


def _fit_ear_protrusion(
    verts: np.ndarray,
    faces: np.ndarray,
    vn_raw: np.ndarray,
    ear_idx: np.ndarray,
    other_ear_idx: np.ndarray,
    side_sign: float,
    views: list[Any],
    cameras: dict[str, dict],
) -> tuple[float, list[str], bool]:
    """Ön ve uygun ±45° görünümlerden kulağın dışa açılma açısını (0–20°) kestirir."""
    n_verts = len(verts)
    p_root = _ear_root_pivot(verts, ear_idx)
    n_ear = _ear_outward_normal(verts, vn_raw, ear_idx)
    sub_v_idx, edges_loc = _ear_local_edges(faces, ear_idx, n_verts)

    non_ear_mask = np.ones(n_verts, dtype=bool)
    non_ear_mask[ear_idx] = False
    if len(other_ear_idx) > 0:
        non_ear_mask[other_ear_idx] = False
    non_ear_idx = np.nonzero(non_ear_mask)[0]

    angles: list[float] = []
    weights: list[float] = []
    used: list[str] = []

    for view in views:
        slot = getattr(view, "slot", None)
        if not slot or slot not in cameras:
            continue
        try:
            res = _estimate_protrusion_in_view(
                verts, ear_idx, non_ear_idx, sub_v_idx, edges_loc, p_root, n_ear, side_sign, view, cameras[slot]
            )
            if res is None:
                continue
            ang_i, w_i = res
            if math.isfinite(ang_i) and math.isfinite(w_i) and w_i > 0.0:
                angles.append(ang_i)
                weights.append(w_i)
                used.append(str(slot))
        except Exception as e_p:
            _DIAG.append(f"{slot}:cikinti-hata {e_p!r}"[:120])
            continue

    if not weights:
        return 0.0, [], False

    w_arr = np.asarray(weights, dtype=np.float64)
    w_sum = float(w_arr.sum())
    if w_sum <= 1e-12:
        return 0.0, [], False

    rot_deg = float(np.dot(np.asarray(angles, dtype=np.float64), w_arr) / w_sum)
    rot_deg = float(np.clip(rot_deg, PROTRUSION_MIN_DEG, PROTRUSION_MAX_DEG))
    return rot_deg, used, True


def _fit_ears_raw(
    verts: np.ndarray,
    faces: np.ndarray,
    views: list[Any],
    cameras: dict[str, dict],
    masks: dict[str, np.ndarray],
    log: Callable[..., Any] | None = print,
) -> tuple[np.ndarray, dict[str, dict[str, Any]]]:
    """FLAME sol/sağ kulaklarını gerçek kulaklara öteleme + tekbiçimli olmayan ölçek + dışa açılma açısıyla hizalar.

    Yalnız kulak köşeleri ve kulak kökünde 3 komşuluk adımlı yumuşak (smoothstep) geçiş halkası hareket
    eder. Hiçbir koşulda istisna fırlatmaz; başarısızlıkta girdi köşelerini ve ok=False döndürür.

    Args:
        verts: (V, 3) FLAME kanonik köşe koordinatları (metre).
        faces: (F, 3) üçgen indeksleri.
        views: .slot, .seg (veya .edge.mask) ve isteğe bağlı .image (RGB) içeren görünüm listesi.
        cameras: slot → {R, t, f, cx, cy} kamera sözlüğü.
        masks: FLAME bölge maskeleri (en azından left_ear / right_ear).
        log: Günlük yazdırma işlevi (varsayılan print; None verilebilir).

    Returns:
        (yeni_verts, info): info = {"left": {...}, "right": {...}}; her biri shift_mm,
        shift_norm_mm, scale, scale_h, scale_w, rotation_deg, used_views, ok, reasons alanlarını içerir.
    """
    info: dict[str, dict[str, Any]] = {"left": _empty_ear_info(), "right": _empty_ear_info()}
    try:
        if verts is None or views is None or cameras is None or masks is None:
            return verts, info
        v_in = np.asarray(verts)
        if v_in.ndim != 2 or v_in.shape[1] != 3 or len(v_in) == 0:
            return verts, info
        verts_f64 = v_in.astype(np.float64, copy=False)
        if not np.all(np.isfinite(verts_f64)):
            return verts, info
        if len(views) == 0 or len(cameras) == 0:
            return v_in.copy(), info

        n_verts = len(verts_f64)
        faces_arr = np.asarray(faces, dtype=np.int64) if faces is not None else np.zeros((0, 3), dtype=np.int64)
        vn_raw = _vertex_normals_raw(verts_f64, faces_arr)
        nb = _neighbors(n_verts, faces_arr)
        view_list = list(views)

        delta_total = np.zeros_like(verts_f64)
        any_ok = False

        # Karşı kulak ve kritik yüz/göz bölgelerinin yanlışlıkla oynamasını engelle
        base_protect: set[int] = set()
        for pk in ("nose", "lips", "left_eyeball", "right_eyeball"):
            p_idx = _clean_index_array(masks.get(pk), n_verts)
            if len(p_idx):
                base_protect.update(p_idx.tolist())

        for side, mask_key in _EAR_SIDES:
            _DIAG.clear()
            try:
                ear_idx = _clean_index_array(masks.get(mask_key), n_verts)
                if len(ear_idx) < 3:
                    continue

                other_key = "right_ear" if mask_key == "left_ear" else "left_ear"
                other_idx = _clean_index_array(masks.get(other_key), n_verts)

                # Kulak köşeleri (w=1) + 3 komşuluk adımlı smoothstep geçiş halkası (4. adımda 0)
                hops = _hops_from(n_verts, nb, ear_idx, FALLOFF_HOPS + 1)
                t_ramp = np.clip(1.0 - hops.astype(np.float64) / float(FALLOFF_HOPS + 1), 0.0, 1.0)
                w = t_ramp * t_ramp * (3.0 - 2.0 * t_ramp)

                ear_set = set(ear_idx.tolist())
                prot_side = (base_protect | set(other_idx.tolist())) - ear_set
                if prot_side:
                    w[np.array(sorted(prot_side), dtype=np.int64)] = 0.0

                # 1. Aşama: Ön ve uygun ±45° görünümlerden ilk dışa açılma açısı (0–20°) kestirimi.
                # Önce dışa açılmayı uygulamak, ±45° görünümlerde kulak çıkıntısının yanlışlıkla öteleme/genişlik
                # ölçeği olarak soğurulmasını önler.
                side_sign = 1.0 if float(verts_f64[ear_idx, 0].mean()) >= 0.0 else -1.0
                diag_p0_start = len(_DIAG)
                rot_deg, prot_views, prot_ok = _fit_ear_protrusion(
                    verts_f64, faces_arr, vn_raw, ear_idx, other_idx, side_sign, view_list, cameras
                )
                diag_p0_end = len(_DIAG)

                if prot_ok and rot_deg >= PROTRUSION_MIN_APPLY_DEG:
                    p_root_0 = _ear_root_pivot(verts_f64, ear_idx)
                    p_rot_0 = _rotate_ear_points(verts_f64, p_root_0, side_sign, rot_deg)
                    verts_rot0 = verts_f64 + (p_rot_0 - verts_f64) * w[:, None]
                else:
                    verts_rot0 = verts_f64

                # 2. Aşama: Profil/çapraz görünümlerden konum (shift) + tekbiçimli olmayan boyut (scale_h, scale_w)
                shift_m, scale_h, scale_w, prof_views, prof_ok = _fit_single_ear(
                    verts_rot0, faces_arr, vn_raw, ear_idx, view_list, cameras, masks
                )

                scale_x = math.sqrt(scale_h * scale_w)
                scale_vec = np.array([scale_x, scale_h, scale_w], dtype=np.float64)
                centroid = verts_f64[ear_idx].mean(axis=0)
                if prof_ok:
                    # Ön görünümde yukarı kaydırılmış kulak tepesinin BG/HAIR üstüne taşmadığını doğrula
                    rot_for_check = rot_deg if (prot_ok and rot_deg >= PROTRUSION_MIN_APPLY_DEG) else 0.0
                    shift_m = _verify_front_ear_top(
                        verts_f64, ear_idx, shift_m, scale_vec, view_list, cameras, rot_deg=rot_for_check
                    )
                    p_scaled = (
                        centroid[None, :]
                        + (verts_f64 - centroid[None, :]) * scale_vec[None, :]
                        + shift_m[None, :]
                    )
                    # 3. Aşama: Profil belirgin öteleme/ölçek ürettiyse dışa açılmayı ölçekli kulakta yeniden çöz
                    # (scale_x ile açılma açısının çift sayılmasını engeller)
                    need_refit = (
                        float(np.linalg.norm(shift_m)) > 0.0005
                        or abs(scale_h - 1.0) > 0.01
                        or abs(scale_w - 1.0) > 0.01
                    )
                    if need_refit:
                        del _DIAG[diag_p0_start:diag_p0_end]
                        verts_after_ss = verts_f64 + (p_scaled - verts_f64) * w[:, None]
                        side_sign = 1.0 if float(verts_after_ss[ear_idx, 0].mean()) >= 0.0 else -1.0
                        rot_deg, prot_views, prot_ok = _fit_ear_protrusion(
                            verts_after_ss, faces_arr, vn_raw, ear_idx, other_idx, side_sign, view_list, cameras
                        )
                else:
                    p_scaled = verts_f64

                apply_rot = prot_ok and rot_deg >= PROTRUSION_MIN_APPLY_DEG
                if not prof_ok and not apply_rot:
                    info[side] = dict(_empty_ear_info(), reasons=list(_DIAG))
                    continue

                if apply_rot:
                    p_root_rot = _ear_root_pivot(p_scaled, ear_idx)
                    p_final = _rotate_ear_points(p_scaled, p_root_rot, side_sign, rot_deg)
                else:
                    rot_deg = 0.0
                    p_final = p_scaled

                disp = p_final - verts_f64
                delta_total += disp * w[:, None]

                used_views = list(prof_views)
                if apply_rot:
                    for s_v in prot_views:
                        if s_v not in used_views:
                            used_views.append(s_v)

                shift_mm_vec = (shift_m * 1000.0).tolist()
                shift_norm_mm = float(np.linalg.norm(shift_m) * 1000.0)
                scale_iso = math.sqrt(scale_h * scale_w)
                info[side] = {
                    "ok": True,
                    "prof_ok": bool(prof_ok),
                    "shift_mm": [round(float(x), 2) for x in shift_mm_vec],
                    "shift_norm_mm": round(shift_norm_mm, 2),
                    "scale": round(float(scale_iso), 4),
                    "scale_h": round(float(scale_h), 4),
                    "scale_w": round(float(scale_w), 4),
                    "rotation_deg": round(float(rot_deg), 2),
                    "used_views": used_views,
                    "reasons": list(_DIAG),
                }
                any_ok = True
            except Exception as e_side:
                _safe_log(log, f"ear_fit ({side}) atlandı: {e_side!r}")
                info[side] = _empty_ear_info()

        out_dtype = v_in.dtype if np.issubdtype(v_in.dtype, np.floating) else np.float32
        out_verts = (verts_f64 + delta_total).astype(out_dtype) if any_ok else v_in.copy()

        def _fmt(d: dict[str, Any]) -> str:
            if not d["ok"]:
                return "ok=False"
            return (
                f"ok=True prof_ok={d.get('prof_ok', False)} kayma={d['shift_norm_mm']:.1f}mm {d['shift_mm']} "
                f"ölçek={d['scale']:.2f}(h={d['scale_h']:.2f},w={d['scale_w']:.2f}) "
                f"açı={d['rotation_deg']:.1f}° ({d['used_views']})"
            )

        _safe_log(log, f"ear_fit: sol {_fmt(info['left'])}, sağ {_fmt(info['right'])}")
        return out_verts, info
    except Exception as e:
        _safe_log(log, f"ear_fit hatası (girdi korundu): {e!r}")
        return verts, {"left": _empty_ear_info(), "right": _empty_ear_info()}


EAR_MIRROR = True         # yalnız bir kulakta profil tespiti (prof_ok) varsa kayma ve ölçeği diğerine aynala
EAR_SYM_MAX_DY_MM = 3.0   # iki kulağın dikey (Y) kayma farkı üst sınırı (mm)
EAR_SYM_MAX_DZ_MM = 4.0   # iki kulağın ön-arka (Z) kayma farkı üst sınırı (mm)


def _symmetrize_ears(verts_in: np.ndarray, verts_out: np.ndarray, faces: np.ndarray, masks: dict,
                     info: dict) -> tuple[np.ndarray, dict]:
    """Kulak simetrisi: kayma güvenilirliğinde yalnız prof_ok kullanılır (ok değil).

    - Yalnız bir tarafta prof_ok varsa: (−x, y, z) kayması ve (scale_h, scale_w) diğer kulağa aynalanır.
    - İki tarafta da prof_ok varsa: |dy| ≤ 3 mm ve |dz| ≤ 4 mm olacak biçimde orta noktaya çekilir.
    - İki tarafta da prof_ok yoksa: hiçbir kayma/ölçek değişikliği yapılmaz.
    """
    L, R = info.get("left", {}), info.get("right", {})
    sL = np.array(L.get("shift_mm", [0.0, 0.0, 0.0]), float) if L.get("prof_ok") else None
    sR = np.array(R.get("shift_mm", [0.0, 0.0, 0.0]), float) if R.get("prof_ok") else None
    corr = {"left": np.zeros(3, dtype=np.float64), "right": np.zeros(3, dtype=np.float64)}
    scale_mirror: dict[str, tuple[float, float] | None] = {"left": None, "right": None}

    if sL is not None and sR is not None:
        dy = float(sL[1] - sR[1])
        if abs(dy) > EAR_SYM_MAX_DY_MM:
            ex_y = (abs(dy) - EAR_SYM_MAX_DY_MM) / 2.0 * float(np.sign(dy))
            corr["left"][1] -= ex_y
            corr["right"][1] += ex_y
        dz = float(sL[2] - sR[2])
        if abs(dz) > EAR_SYM_MAX_DZ_MM:
            ex_z = (abs(dz) - EAR_SYM_MAX_DZ_MM) / 2.0 * float(np.sign(dz))
            corr["left"][2] -= ex_z
            corr["right"][2] += ex_z
    elif EAR_MIRROR and sL is not None and sR is None:
        corr["right"] = np.array([-sL[0], sL[1], sL[2]], dtype=np.float64)  # x aynalanır (FLAME: sol +x, sağ −x)
        sh_l = float(np.clip(float(L.get("scale_h", 1.0)), SCALE_MIN, SCALE_MAX))
        sw_l = float(np.clip(float(L.get("scale_w", 1.0)), SCALE_MIN, SCALE_MAX))
        scale_mirror["right"] = (sh_l, sw_l)
    elif EAR_MIRROR and sR is not None and sL is None:
        corr["left"] = np.array([-sR[0], sR[1], sR[2]], dtype=np.float64)
        sh_r = float(np.clip(float(R.get("scale_h", 1.0)), SCALE_MIN, SCALE_MAX))
        sw_r = float(np.clip(float(R.get("scale_w", 1.0)), SCALE_MIN, SCALE_MAX))
        scale_mirror["left"] = (sh_r, sw_r)

    def _side_has_change(side: str) -> bool:
        if float(np.abs(corr[side]).max()) > 1e-6:
            return True
        sm = scale_mirror[side]
        return sm is not None and (abs(sm[0] - 1.0) > 1e-4 or abs(sm[1] - 1.0) > 1e-4)

    if not (_side_has_change("left") or _side_has_change("right")):
        return verts_out, info

    n = len(verts_in)
    F = np.asarray(faces, dtype=np.int64)
    out = np.array(verts_out, np.float64, copy=True)
    for side, key in (("left", "left_ear"), ("right", "right_ear")):
        if not _side_has_change(side) or key not in masks:
            continue
        c = corr[side]
        sm = scale_mirror[side]
        ear_idx = _clean_index_array(masks[key], n)
        if len(ear_idx) == 0:
            continue
        ear = np.zeros(n, bool)
        ear[ear_idx] = True
        # 3 halka yumuşak geçiş (kulak kökünde çatlak olmasın), yüz/göz/burun/dudak/karşı kulak sabit
        w = ear.astype(np.float64)
        cur = ear.copy()
        if F.ndim == 2 and F.shape[1] == 3 and len(F) > 0:
            for ring in range(1, 4):
                touch = cur[F].any(1)
                nxt = np.zeros(n, bool)
                nxt[F[touch].ravel()] = True
                nxt &= ~cur
                t = 1.0 - ring / 4.0
                w[nxt] = t * t * (3.0 - 2.0 * t)
                cur |= nxt
        other_key = "right_ear" if key == "left_ear" else "left_ear"
        for k in ("face", "nose", "lips", "left_eyeball", "right_eyeball", "eye_region", other_key):
            if k in masks:
                p_idx = _clean_index_array(masks[k], n)
                if len(p_idx) > 0:
                    w[p_idx] = 0.0
        w[ear] = 1.0

        shift_m = c / 1000.0
        if sm is not None and (abs(sm[0] - 1.0) > 1e-4 or abs(sm[1] - 1.0) > 1e-4):
            sh, sw = sm
            sx = math.sqrt(sh * sw)
            scale_vec = np.array([sx, sh, sw], dtype=np.float64)
            c_ear = out[ear_idx].mean(axis=0)
            p_tgt = c_ear[None, :] + (out - c_ear[None, :]) * scale_vec[None, :] + shift_m[None, :]
            out += (p_tgt - out) * w[:, None]
        else:
            out += shift_m[None, :] * w[:, None]

        d = info.setdefault(side, {})
        d["sym_correction_mm"] = [round(float(x), 2) for x in c]
        if sm is not None:
            sh, sw = sm
            d["mirrored_from_other_side"] = True
            d["shift_mm"] = [round(float(x), 2) for x in c]
            d["shift_norm_mm"] = round(float(np.linalg.norm(c)), 2)
            d["scale_h"] = round(float(sh), 4)
            d["scale_w"] = round(float(sw), 4)
            d["scale"] = round(float(math.sqrt(sh * sw)), 4)
        else:
            cur_shift = np.array(d.get("shift_mm", [0.0, 0.0, 0.0]), dtype=np.float64) + c
            d["shift_mm"] = [round(float(x), 2) for x in cur_shift]
            d["shift_norm_mm"] = round(float(np.linalg.norm(cur_shift)), 2)
    return out.astype(np.asarray(verts_out).dtype), info


def fit_ears(verts, faces, views, cameras, masks, log=print):
    """Kulak hizalama + simetri koruması (bkz. _fit_ears_raw, _symmetrize_ears). Asla istisna fırlatmaz."""
    out, info = _fit_ears_raw(verts, faces, views, cameras, masks, log=log)
    try:
        out, info = _symmetrize_ears(np.asarray(verts), out, faces, masks, info)
    except Exception as e:  # simetri adımı başarısızsa ham sonuç
        _safe_log(log, f"ear_fit simetri atlandı: {e!r}")
    return out, info
