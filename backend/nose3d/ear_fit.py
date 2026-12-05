"""Kulak hizalama: FLAME'in genel kulağını fotoğraflardaki gerçek kulak konumuna ve boyutuna oturtur.

Sorun:
    FLAME'in standart kulağı kişinin gerçek kulağından birkaç mm kayık veya farklı boyutta olabilir.
    Doku pişirme (texture baking) aşamasında ±90° ve ±45° fotoğraflardaki gerçek kulak, FLAME kulağının
    arkasındaki/çevresindeki kafa derisine boyanarak "çift kulak" hayaletine yol açar.

Yöntem:
    1. Sol ve sağ kulak ayrı ayrı işlenir; hangi görünümde hangi kulağın göründüğü slot adına göre değil,
       geometrik olarak belirlenir (kulak yüzey normali · kameraya yön > 0.5).
    2. Her uygun görünümde FLAME kulağı 2B görüntüye izdüşürülür; çevresinde ~2× kulak kutusu boyutunda
       arama penceresi açılır.
    3. Pencere içindeki cilt piksellerinden (seg ∈ {BODY_SKIN, FACE_SKIN}) gerçek kulak bölgesi bulunur:
       - Önce ana yüz cildinden ayrık (saç veya arka planla çevrili) kulak bileşeni aranır.
       - Kulak yanak cildine bitişikse, kulak arkasından öne doğru dikey kesit profiliyle (saç/arka plan
         sınırı, daralma/boğum, yanak genişlemesi ve varsa RGB kulak önü kıvrım kenarı) yarımada ayrıştırılır.
    4. İhtiyatlı doğrulama: alan oranı [0.5, 2.0] dışındaysa veya merkez kayması > 25 mm ise görünüm atlanır.
    5. Görünüm başına 2B merkez kayması + ölçek (sqrt(A_gerçek / A_flame)) kamera görüntü düzleminde
       kulak merkezi derinliğinde 3B'ye yükseltilir; cos ağırlıklı ortalanır; |kayma| ≤ 15 mm ve
       ölçek ∈ [0.85, 1.20] aralığına sıkıştırılır.
    6. Yalnız kulak köşeleri + kulak kökünde 3 komşuluk adımlı yumuşak (smoothstep) geçiş halkası hareket
       ettirilir; başka hiçbir bölge oynamaz. Hata durumunda girdi köşeleri değiştirilmeden döner.
"""
from __future__ import annotations

import math
from typing import Any, Callable

import cv2
import numpy as np

from .fit_fast import project_points
from .segment import BG, BODY_SKIN, FACE_SKIN, HAIR

# Geometrik görünürlük ve ihtiyatlı filtre eşikleri
_DIAG: list[str] = []   # görünüm bazında ret nedenleri (meta.json'a yazılır)
COS_MIN: float = 0.50              # Kulak kameraya en az cos > 0.5 ile bakmalı (±90° en iyi, ±45° uygun)
AREA_RATIO_MIN: float = 0.50       # Gerçek kulak alanı / izdüşen FLAME kulak alanı alt sınırı
AREA_RATIO_MAX: float = 2.00       # Alan oranı üst sınırı (belirsiz eşleşmeleri ele)
MAX_DETECT_SHIFT_MM: float = 25.0  # Görünüm başına kabul edilen azami merkez kayması (mm)
MAX_APPLY_SHIFT_MM: float = 15.0   # 3B uygulamada öteleme büyüklüğü üst sınırı (mm)
SCALE_MIN: float = 0.85            # Kulak ölçeği alt sınırı
SCALE_MAX: float = 1.20            # Kulak ölçeği üst sınırı
FALLOFF_HOPS: int = 3              # Kulak kökünde smoothstep geçiş adım sayısı
MIN_EAR_AREA_PX: float = 16.0      # Geçerli kulak maskesi için asgari piksel alanı

_EAR_SIDES: tuple[tuple[str, str], ...] = (("left", "left_ear"), ("right", "right_ear"))


def _empty_ear_info() -> dict[str, Any]:
    return {
        "ok": False,
        "shift_mm": [0.0, 0.0, 0.0],
        "shift_norm_mm": 0.0,
        "scale": 1.0,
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
) -> tuple[float, float, float] | None:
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

    best: tuple[float, float, float, float] | None = None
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
                best = (score, u_c, v_c, total_area)
        elif 0.12 <= ratio < AREA_RATIO_MIN and in_win_frac >= 0.85:
            # İnce bir saç teli kulağı iki küçük parçaya bölmüş olabilir
            small_pieces.append((lab_i, total_area, u_c, v_c))

    if best is not None:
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
) -> tuple[float, float, float] | None:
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
    hair_or_bg = (seg_win == HAIR) | (seg_win == BG)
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

    return u_c, v_c, A_det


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
) -> tuple[float, float, float] | None:
    """Tek bir görünümde gerçek kulağın (cu_det, cv_det, A_det) değerlerini bulur; belirsizse None."""
    x0, y0, x1, y1 = win_box
    seg_win = seg[y0:y1, x0:x1]
    img_win = image[y0:y1, x0:x1] if image is not None else None

    skin_all = (seg == FACE_SKIN) | (seg == BODY_SKIN)
    if float(skin_all[y0:y1, x0:x1].sum()) < 0.25 * A_flame:
        return None

    # 1. Yöntem: Tüm cilt maskesinde (FACE_SKIN | BODY_SKIN) ana yüzden ayrık kulak bileşeni
    det = _detect_isolated_ear(
        skin_all, seg_win, win_box, cu_flame, cv_flame, A_flame, px_per_m
    )
    if det is not None:
        return det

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
        )
        if det is not None:
            return det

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
    return _detect_ear_behind_sideburn(skin_all[y0:y1, x0:x1], flame_mask, win_box, cu_flame, cv_flame, d_ant, d_up,
                                       A_flame, face_win=face_win)


def _detect_ear_behind_sideburn(skin_win, flame_mask, win_box, cu_flame, cv_flame, d_ant, d_up, A_flame,
                                face_win=None):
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
    h = b_hi - b_lo
    if h < 8:
        _DIAG.append("yan2"); return None
    sy, sx = np.nonzero(skin_win)
    if len(sx) < 50:
        _DIAG.append("yan3"); return None
    sa, sb = coords(sx.astype(np.float64), sy.astype(np.float64))
    # Model kulağı gerçek kulaktan ±%35 h kaymış olabilir → bant, gerçek kulağın da üstünde kalsın (şakak hizası)
    band = (sb > b_hi + 0.45 * h) & (sb < b_hi + 1.1 * h)
    if band.sum() < 30:
        _DIAG.append("yan4"); return None
    a_line = float(np.percentile(sa[band], 3))            # favori çizgisi (yüz teninin arka sınırı)
    # Kulak satırları: teni favori çizgisinin belirgin arkasına uzanan satırlar (yanak bu satırlara katılmaz)
    rows = (sb > b_lo - 0.45 * h) & (sb < b_hi + 0.45 * h)
    post = rows & (sa < a_line - 0.12 * h)
    if face_win is not None:
        # Kulak çoğu kez yüz teni, boyun vücut teni → önce yalnız yüz teni (boyun kulağa karışmasın)
        fs = face_win[sy, sx].astype(bool)
        if (post & fs).sum() >= 0.5 * post.sum() and (post & fs).sum() >= 30:
            post = post & fs
    if post.sum() < 30:
        _DIAG.append(f"yan5 n={int(post.sum())} h={h:.0f}"); return None
    # Pencere kenarına dayanan bölge kırpılmış demektir (kulak penceredan büyük / yanlış bölge) → güvenme
    Hw, Ww = skin_win.shape
    px_, py_ = sx[post], sy[post]
    edge_frac = float(np.mean((px_ <= 1) | (px_ >= Ww - 2) | (py_ <= 1) | (py_ >= Hw - 2)))
    if edge_frac > 0.01:
        _DIAG.append(f"yan6 kenar={edge_frac:.2f}"); return None
    b_top = float(np.percentile(sb[post], 98))
    b_bot = float(np.percentile(sb[post], 2))
    a_post = float(np.percentile(sa[post], 2))
    hd = b_top - b_bot
    ratio = (hd / h) ** 2
    if not (0.6 <= ratio <= 1.6):
        _DIAG.append(f"yan7 oran={ratio:.2f}"); return None
    sc = hd / h
    # Arka ve üst/alt kenarları eşle: dikey = orta nokta farkı; ön-arka = arka kenar farkı (ölçek payıyla)
    cb = 0.5 * (b_top + b_bot) - 0.5 * (b_hi + b_lo)
    a_mid_f = 0.5 * (a_lo + a_hi)
    ca = (a_post - (a_mid_f + sc * (a_lo - a_mid_f)))
    if abs(ca) > 0.35 * h or abs(cb) > 0.35 * h:      # kulak yüksekliğinin %35'inden büyük kayma → güvenme
        _DIAG.append(f"yan8 ca={ca / h:.2f}h cb={cb / h:.2f}h"); return None
    cu = cu_flame + ca * da[0] + cb * du[0]
    cv = cv_flame + ca * da[1] + cb * du[1]
    return float(cu), float(cv), float(A_flame * ratio)


def _fit_single_ear(
    verts: np.ndarray,
    faces: np.ndarray,
    vn_raw: np.ndarray,
    ear_idx: np.ndarray,
    views: list[Any],
    cameras: dict[str, dict],
    masks: dict[str, np.ndarray],
) -> tuple[np.ndarray, float, list[str], bool]:
    """Tek bir kulak için tüm uygun görünümlerden 3B öteleme (m) ve ölçek kestirir."""
    ear_centroid = verts[ear_idx].mean(axis=0)
    n_ear = _ear_outward_normal(verts, vn_raw, ear_idx)

    shifts_3d: list[np.ndarray] = []
    scales: list[float] = []
    weights: list[float] = []
    used_views: list[str] = []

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

            cu_det, cv_det, A_det = det
            du = cu_det - cu_flame
            dv = cv_det - cv_flame
            scale_i = math.sqrt(A_det / A_flame)

            # 2B merkez kaymasını kamera görüntü düzleminde (derinlik = kulak merkezi derinliği) 3B'ye yükselt
            delta_cam = np.array([du * z_c / f, dv * z_c / f, 0.0], dtype=np.float64)
            shift_3d_i = R.T @ delta_cam
            if not (np.all(np.isfinite(shift_3d_i)) and math.isfinite(scale_i)):
                continue

            shifts_3d.append(shift_3d_i)
            scales.append(scale_i)
            weights.append(cos_val)
            used_views.append(str(slot))
        except Exception as e_v:
            _DIAG.append(f"{slot}:hata {e_v!r}"[:120])
            continue

    if not weights:
        return np.zeros(3, dtype=np.float64), 1.0, [], False

    w_arr = np.asarray(weights, dtype=np.float64)
    w_sum = float(w_arr.sum())
    if w_sum <= 1e-12:
        return np.zeros(3, dtype=np.float64), 1.0, [], False

    shift_3d = (np.stack(shifts_3d, axis=0) * w_arr[:, None]).sum(axis=0) / w_sum
    scale = float(np.dot(np.asarray(scales, dtype=np.float64), w_arr) / w_sum)

    # Sıkıştırma: |shift| ≤ 15 mm, scale ∈ [0.85, 1.20]
    max_shift_m = MAX_APPLY_SHIFT_MM / 1000.0
    shift_norm = float(np.linalg.norm(shift_3d))
    if shift_norm > max_shift_m and shift_norm > 1e-12:
        shift_3d = shift_3d * (max_shift_m / shift_norm)
    scale = float(np.clip(scale, SCALE_MIN, SCALE_MAX))

    return shift_3d, scale, used_views, True


def fit_ears(
    verts: np.ndarray,
    faces: np.ndarray,
    views: list[Any],
    cameras: dict[str, dict],
    masks: dict[str, np.ndarray],
    log: Callable[..., Any] | None = print,
) -> tuple[np.ndarray, dict[str, dict[str, Any]]]:
    """FLAME sol/sağ kulaklarını görünümlerdeki gerçek kulaklara öteleme + ölçekle hizalar.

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
        shift_norm_mm, scale, used_views, ok alanlarını içerir.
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

                shift_m, scale, used_views, ok = _fit_single_ear(
                    verts_f64, faces_arr, vn_raw, ear_idx, list(views), cameras, masks
                )
                if not ok:
                    info[side] = dict(_empty_ear_info(), reasons=list(_DIAG))
                    continue

                # Kulak köşeleri (w=1) + 3 komşuluk adımlı smoothstep geçiş halkası (4. adımda 0)
                hops = _hops_from(n_verts, nb, ear_idx, FALLOFF_HOPS + 1)
                t_ramp = np.clip(1.0 - hops.astype(np.float64) / float(FALLOFF_HOPS + 1), 0.0, 1.0)
                w = t_ramp * t_ramp * (3.0 - 2.0 * t_ramp)

                other_key = "right_ear" if mask_key == "left_ear" else "left_ear"
                other_idx = _clean_index_array(masks.get(other_key), n_verts)
                ear_set = set(ear_idx.tolist())
                prot_side = (base_protect | set(other_idx.tolist())) - ear_set
                if prot_side:
                    w[np.array(sorted(prot_side), dtype=np.int64)] = 0.0

                centroid = verts_f64[ear_idx].mean(axis=0)
                disp = (scale - 1.0) * (verts_f64 - centroid[None, :]) + shift_m[None, :]
                delta_total += disp * w[:, None]

                shift_mm_vec = (shift_m * 1000.0).tolist()
                shift_norm_mm = float(np.linalg.norm(shift_m) * 1000.0)
                info[side] = {
                    "ok": True,
                    "shift_mm": [round(float(x), 2) for x in shift_mm_vec],
                    "shift_norm_mm": round(shift_norm_mm, 2),
                    "scale": round(float(scale), 4),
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
                f"ok=True kayma={d['shift_norm_mm']:.1f}mm {d['shift_mm']} "
                f"ölçek={d['scale']:.2f} ({d['used_views']})"
            )

        _safe_log(log, f"ear_fit: sol {_fmt(info['left'])}, sağ {_fmt(info['right'])}")
        return out_verts, info
    except Exception as e:
        _safe_log(log, f"ear_fit hatası (girdi korundu): {e!r}")
        return verts, {"left": _empty_ear_info(), "right": _empty_ear_info()}
