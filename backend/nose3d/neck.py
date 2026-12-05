"""Boyun daraltma (taper_neck): FLAME boynunun omuzlara doğru aşırı genişlemesini budar.

Sorun:
    FLAME kafa modelinde üst boyun ön ve 45° fotoğraflarla iyi örtüşür; ancak alt boyun
    omuzlara/köprücük kemiğine doğru belirgin biçimde dışa açılır (flare). Alttan bakıldığında
    bu alt şişkinlik çene altında fazladan bir gıdı / çift çene gibi algılanır.

Yöntem:
    1. FLAME maskelerinden (face, lips) çene/alt çene yüksekliği (chin_y = en düşük y) bulunur.
    2. Korunan bölgeler (face, lips, nose, kulaklar, gözler, scalp) tamamen dışarıda bırakılarak
       boyun (neck + çene altındaki boundary) köşeleri y ekseninde yatay halkalara bölünür.
    3. Her yatay halka için ayrı merkez (cx, cz) ve ayrı x/z yarıçapları (elips profili) çıkarılır.
    4. Çeneden ~2–3 cm aşağıdaki halkalardan referans elips yarıçapları (rx_ref, rz_ref) alınır.
    5. İsteğe bağlı: .seg (MediaPipe: 2 = BODY_SKIN) içeren ön görünüm ve kamera verilmişse,
       referans yükseklik görüntüye izdüşürülüp gerçek boyun genişliği ölçülür; güvenilirse
       rx_ref = min(rx_ref, rx_ölçülen) şeklinde ihtiyatlı olarak daraltılır.
    6. Çeneden 3 cm aşağıdan başlayıp 1.5 cm boyunca smoothstep ile harmanlanarak alt halkalardaki
       köşelerin eliptik radyal uzaklığı (x ve z ayrı ayrı) en fazla 1.05× referans ile sınırlanır.
       Köşeler asla yukarı/aşağı (y) hareket ettirilmez; yalnızca x ve z düzleminde daraltılır.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import cv2
import numpy as np

try:
    from .segment import BG, BODY_SKIN
except Exception:  # pragma: no cover - bağımsız/hafif kullanım yedeği
    BG, BODY_SKIN = 0, 2

# Referans, geçiş ve kısıtlama sabitleri (FLAME kanonik çerçeve: metre, y yukarı, z ileri)
REF_MIN_DEPTH_M: float = 0.020        # Referans halka bandı üst sınırı (çeneden 2.0 cm aşağı)
REF_MAX_DEPTH_M: float = 0.030        # Referans halka bandı alt sınırı (çeneden 3.0 cm aşağı)
REF_FALLBACK_MIN_M: float = 0.010     # Seyrek mesh'te yedek referans bandı üst sınırı
REF_FALLBACK_MAX_M: float = 0.045     # Seyrek mesh'te yedek referans bandı alt sınırı
BLEND_START_M: float = 0.030          # Smoothstep geçiş başlangıcı (çeneden 3.0 cm aşağı)
BLEND_SPAN_M: float = 0.015           # Smoothstep geçiş uzunluğu (1.5 cm → 4.5 cm'de tam kısıt)
MAX_FLARE_RATIO: float = 1.05         # Alt halkalarda izin verilen azami yarıçap oranı (%5 pay)
RING_HEIGHT_FINE_M: float = 0.005     # İnce yatay halka dilim kalınlığı (5 mm)
RING_HEIGHT_STD_M: float = 0.010      # Standart yatay halka dilim kalınlığı (10 mm)
RING_HEIGHT_COARSE_M: float = 0.015   # Seyrek mesh için yedek dilim kalınlığı (15 mm)
MIN_RING_VERTS: int = 6               # Geçerli yatay halka için asgari köşe sayısı
MIN_RADIUS_M: float = 0.005           # Geçerli boyun yarıçapı alt sınırı (5 mm)
MAX_RADIUS_M: float = 0.200           # Geçerli boyun yarıçapı üst sınırı (20 cm)

# Ön fotoğraf segmentasyon ölçümü için ihtiyatlı güvenlik eşikleri
FRONT_COS_MIN: float = 0.90           # Kamera ön bakış hizalama eşiği (~25° içi)
FRONT_RIGHT_COS_MIN: float = 0.85     # Kamera yatay eksen hizalama eşiği (aşırı roll ele)
MIN_FLAME_HALF_W_PX: float = 6.0      # Güvenilir piksel ölçümü için asgari yarı-genişlik
PHOTO_RATIO_MIN: float = 0.55         # Ölçülen / geometrik yarıçap alt sınırı (saç/gölge koruma)
PHOTO_RATIO_MAX: float = 1.60         # Ölçülen / geometrik yarıçap üst sınırı (omuz karışması)
PHOTO_CENTER_SHIFT_RATIO: float = 0.35  # Ölçülen orta noktanın izdüşümden azami sapma oranı
PHOTO_IQR_RATIO_MAX: float = 0.25     # Satırlar arası genişlik tutarlılık eşiği (IQR / medyan)

# Asla hareket ettirilmeyecek FLAME koruma maskeleri
_PROTECT_KEYS: tuple[str, ...] = (
    "face",
    "nose",
    "lips",
    "left_ear",
    "right_ear",
    "ears",
    "scalp",
    "left_eyeball",
    "right_eyeball",
    "eye_region",
    "left_eye_region",
    "right_eye_region",
    "forehead",
)

# fit_fast.project_points erişilemezse (ör. torch olmayan Mac ortamı) tekrar denememek için bayrak
_FIT_FAST_UNAVAILABLE: bool = False


@dataclass
class _NeckRing:
    """Tek bir yatay boyun halkasının merkez ve elips yarıçap özeti."""

    depth: float   # Çene altından uzaklık (chin_y - y_ort, metre)
    y_mean: float  # Halka ortalama y (metre)
    cx: float      # Halka x merkezi (metre)
    cz: float      # Halka z merkezi (metre)
    rx: float      # Halka x yarıçapı (metre)
    rz: float      # Halka z yarıçapı (metre)
    count: int     # Halkadaki köşe sayısı


def _empty_info(rings: int = 0) -> dict[str, Any]:
    return {
        "applied": False,
        "max_shrink_mm": 0.0,
        "rings": int(rings),
        "ref_rx_mm": None,
        "ref_rz_mm": None,
        "measured_rx_mm": None,
        "used_photo": False,
        "moved_verts": 0,
    }


def _safe_log(log: Callable[..., Any] | None, msg: str) -> None:
    if log is None:
        return
    try:
        log(msg)
    except Exception:
        pass


def _clean_index_array(arr: Any, n_verts: int) -> np.ndarray:
    """Maske indeks dizisini geçerli, benzersiz int64 diziye dönüştürür."""
    if arr is None:
        return np.zeros(0, dtype=np.int64)
    try:
        idx = np.asarray(arr, dtype=np.int64).reshape(-1)
    except (TypeError, ValueError):
        return np.zeros(0, dtype=np.int64)
    idx = idx[(idx >= 0) & (idx < n_verts)]
    if len(idx) == 0:
        return np.zeros(0, dtype=np.int64)
    return np.unique(idx)


def _project_points(points: np.ndarray, cam: dict) -> np.ndarray:
    """FLAME çerçevesindeki 3B noktaları (N,3) görüntüye izdüşürür → (N,2) piksel.

    Mümkünse ``fit_fast.project_points`` işlevini kullanır; ``torch`` kurulu olmayan
    ortamlarda birebir eşdeğer iğne-deliği numpy izdüşümüne düşer.
    """
    global _FIT_FAST_UNAVAILABLE
    if not _FIT_FAST_UNAVAILABLE:
        try:
            from .fit_fast import project_points as _ff_proj

            return np.asarray(_ff_proj(points, cam), dtype=np.float64)
        except Exception:
            _FIT_FAST_UNAVAILABLE = True

    pts = np.asarray(points, dtype=np.float64)
    R = np.asarray(cam["R"], dtype=np.float64)
    t = np.asarray(cam["t"], dtype=np.float64).reshape(3)
    Xc = pts @ R.T + t
    z = np.clip(Xc[:, 2], 1e-3, None)
    f = float(cam["f"])
    cx = float(cam["cx"])
    cy = float(cam["cy"])
    return np.stack([f * Xc[:, 0] / z + cx, f * Xc[:, 1] / z + cy], axis=1)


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


def _get_view_seg(view: Any) -> np.ndarray | None:
    """Görünümden segmentasyon maskesini (görüntü çözünürlüğüne uyumlu) çıkarır."""
    seg = getattr(view, "seg", None)
    if seg is None:
        edge = getattr(view, "edge", None)
        if edge is not None:
            seg = getattr(edge, "mask", None)
    if seg is None:
        return None
    try:
        seg_arr = np.asarray(seg, dtype=np.uint8)
    except (TypeError, ValueError):
        return None
    if seg_arr.ndim != 2 or seg_arr.size == 0:
        return None

    img = getattr(view, "image", None)
    if img is not None:
        try:
            img_arr = np.asarray(img)
            if img_arr.ndim in (2, 3) and img_arr.size > 0:
                h_i, w_i = img_arr.shape[:2]
                if seg_arr.shape[:2] != (h_i, w_i) and h_i > 0 and w_i > 0:
                    seg_arr = cv2.resize(seg_arr, (w_i, h_i), interpolation=cv2.INTER_NEAREST)
        except Exception:
            pass
    return seg_arr


def _find_chin_y(verts: np.ndarray, masks: dict[str, Any]) -> float | None:
    """Çene / alt çene seviyesini (lips ve face maskelerinin en düşük y değeri) bulur."""
    n = len(verts)
    mins: list[float] = []
    for key in ("face", "lips"):
        idx = _clean_index_array(masks.get(key), n)
        if len(idx) > 0:
            mins.append(float(verts[idx, 1].min()))
    if not mins:
        return None
    return min(mins)


def _collect_neck_and_protected(
    verts: np.ndarray,
    masks: dict[str, Any],
    chin_y: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Halka geometrisi köşelerini, hareket edebilecek boyun köşelerini ve koruma maskesini döndürür.

    Not: ``neck_geom`` halka merkez/yarıçap hesabında örtüşen koruma çentiklerinin merkezi kaydırmaması
    için tüm boyun + çene altı sınır köşelerini içerir; ``neck_move`` ise korunan tüm bölgeler
    (face/lips/ears/scalp vb.) çıkarıldıktan sonra yalnızca hareketine izin verilen köşelerdir.
    """
    n = len(verts)
    protected = np.zeros(n, dtype=bool)
    for key in _PROTECT_KEYS:
        idx = _clean_index_array(masks.get(key), n)
        if len(idx) > 0:
            protected[idx] = True

    neck_idx = _clean_index_array(masks.get("neck"), n)
    if len(neck_idx) == 0:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, protected

    # Alt boyun sınır halkası (boundary): çene altında kalanlar
    bnd_idx = _clean_index_array(masks.get("boundary"), n)
    if len(bnd_idx) > 0:
        bnd_neck = bnd_idx[verts[bnd_idx, 1] < chin_y]
        neck_geom = np.unique(np.concatenate([neck_idx, bnd_neck]))
    else:
        neck_geom = neck_idx

    # Korunan hiçbir köşe (face/lips/ears/scalp vb.) asla hareket listesine alınmaz
    neck_move = neck_geom[~protected[neck_geom]]
    return neck_geom, neck_move, protected


def _ring_quadrants(dx: np.ndarray, dz: np.ndarray) -> int:
    """Halkanın merkez etrafında kapsadığı çeyrek (quadrant) sayısını (0..4) hesaplar."""
    q0 = bool(np.any((dx >= 0.0) & (dz >= 0.0)))
    q1 = bool(np.any((dx < 0.0) & (dz >= 0.0)))
    q2 = bool(np.any((dx < 0.0) & (dz < 0.0)))
    q3 = bool(np.any((dx >= 0.0) & (dz < 0.0)))
    return int(q0) + int(q1) + int(q2) + int(q3)


def _slice_rings(
    verts_cand: np.ndarray,
    chin_y: float,
    bin_h: float,
    min_quadrants: int = 4,
) -> tuple[list[_NeckRing], int]:
    """Çene altındaki boyun köşelerini ``bin_h`` kalınlığında yatay halkalara böler.

    Dönüş: (geçerli_halkalar, toplam_dolu_dilim_sayısı).
    """
    depths = chin_y - verts_cand[:, 1]
    below = depths >= -1e-6
    if not np.any(below):
        return [], 0

    v_sub = verts_cand[below]
    d_sub = np.maximum(depths[below], 0.0)
    bin_ids = np.floor((d_sub + 1e-6) / bin_h).astype(np.int64)
    uniq_bins = np.unique(bin_ids)

    rings: list[_NeckRing] = []
    n_nonempty = 0
    for b in uniq_bins:
        sel = bin_ids == b
        cnt = int(np.count_nonzero(sel))
        if cnt == 0:
            continue
        n_nonempty += 1
        if cnt < MIN_RING_VERTS:
            continue

        pts = v_sub[sel]
        xs = pts[:, 0]
        zs = pts[:, 2]
        cx = 0.5 * (float(xs.min()) + float(xs.max()))
        cz = 0.5 * (float(zs.min()) + float(zs.max()))
        dx = xs - cx
        dz = zs - cz

        # Eksik yarım-yay (yalnız arka/ön parça) halkaları merkez/yarıçap hesabına katma
        if _ring_quadrants(dx, dz) < min_quadrants:
            continue

        # 98. yüzdelik: simetrik halkalarda tam yarıçapı verir, tekil aykırı köşeye dirençlidir
        rx = float(np.percentile(np.abs(dx), 98))
        rz = float(np.percentile(np.abs(dz), 98))
        if rx < MIN_RADIUS_M or rz < MIN_RADIUS_M or rx > MAX_RADIUS_M or rz > MAX_RADIUS_M:
            continue

        y_mean = float(pts[:, 1].mean())
        rings.append(
            _NeckRing(
                depth=float(chin_y - y_mean),
                y_mean=y_mean,
                cx=cx,
                cz=cz,
                rx=rx,
                rz=rz,
                count=cnt,
            )
        )

    rings.sort(key=lambda r: r.depth)
    return rings, n_nonempty


def _has_ref_ring(rings: list[_NeckRing]) -> bool:
    return any((REF_MIN_DEPTH_M - 1e-4) <= r.depth <= (REF_MAX_DEPTH_M + 1e-4) for r in rings)


def _build_neck_rings(verts_cand: np.ndarray, chin_y: float) -> list[_NeckRing]:
    """Yatay boyun halkalarını kurar; FLAME ve seyrek/düzensiz mesh'te dilim kalınlığını uyarlar.

    Önce standart 10 mm dilim ve tam 4 çeyrek kapsaması denenir (düzensiz/salınımlı mesh'lerde
    bölünmüş yarım-halka kaynaklı merkez kaymasını önler). Yetersizse 15 mm, ardından 5 mm ve
    3 çeyrek yedeklerine geçilir.
    """
    best: list[_NeckRing] = []
    for min_q in (4, 3):
        for bin_h in (RING_HEIGHT_STD_M, RING_HEIGHT_COARSE_M, RING_HEIGHT_FINE_M):
            rings, n_nonempty = _slice_rings(verts_cand, chin_y, bin_h, min_quadrants=min_q)
            if len(rings) > len(best):
                best = rings
            if len(rings) >= 2 and _has_ref_ring(rings) and (n_nonempty == 0 or len(rings) >= 0.5 * n_nonempty):
                return rings
    return best


def _select_reference_rings(rings: list[_NeckRing]) -> list[_NeckRing]:
    """Çeneden ~2–3 cm aşağıda yer alan referans halkalarını seçer."""
    ref = [r for r in rings if (REF_MIN_DEPTH_M - 1e-4) <= r.depth <= (REF_MAX_DEPTH_M + 1e-4)]
    if ref:
        return ref
    # Yedek: 1.0–4.5 cm bandında 2.5 cm hedefine en yakın halkayı seç
    target = 0.5 * (REF_MIN_DEPTH_M + REF_MAX_DEPTH_M)
    fb = [r for r in rings if REF_FALLBACK_MIN_M <= r.depth <= REF_FALLBACK_MAX_M]
    if not fb:
        return []
    min_dist = min(abs(r.depth - target) for r in fb)
    return [r for r in fb if abs(r.depth - target) <= min_dist + 0.004]


def _smooth_centerline(vals: np.ndarray) -> np.ndarray:
    """Halka merkez çizgisini uçları koruyarak hafifçe yumuşatır (düz silindirde birim işlem)."""
    if len(vals) < 3:
        return vals.copy()
    out = vals.copy()
    out[1:-1] = 0.25 * vals[:-2] + 0.50 * vals[1:-1] + 0.25 * vals[2:]
    return out


def _pick_front_view(views: Any, cameras: Any) -> tuple[Any, dict] | None:
    """Segmentasyonu ve geçerli kamerası olan ön görünümü seçer."""
    if not views or not isinstance(cameras, dict):
        return None
    try:
        view_list = list(views)
    except TypeError:
        return None

    # 1. öncelik: doğrudan "front" slotu
    for v in view_list:
        slot = getattr(v, "slot", None)
        if slot == "front" and slot in cameras:
            return v, cameras[slot]

    # 2. öncelik: düşük yaw'lı (≤ 15°) ön benzeri görünüm
    best: tuple[float, Any, dict] | None = None
    for v in view_list:
        slot = getattr(v, "slot", None)
        if not slot or slot not in cameras:
            continue
        yaw = getattr(v, "yaw", None)
        if yaw is None:
            continue
        try:
            ay = abs(float(yaw))
        except (TypeError, ValueError):
            continue
        if ay <= 15.0 and (best is None or ay < best[0]):
            best = (ay, v, cameras[slot])
    if best is not None:
        return best[1], best[2]
    return None


def _measure_front_neck_rx(
    chin_y: float,
    y_ref: float,
    cx_ref: float,
    cz_ref: float,
    rx_geom: float,
    views: Any,
    cameras: Any,
    log: Callable[..., Any] | None = None,
) -> float | None:
    """Ön görünümdeki MediaPipe BODY_SKIN (2) maskesinden referans yükseklikteki boyun yarıçapını ölçer.

    İhtiyatlıdır: saç/kıyafet örtmesi, kenar kırpılması, eksen kayması veya yüksek satır
    varyansı saptanırsa ``None`` döndürür (geometrik referansa güvenle dönülür).
    """
    try:
        picked = _pick_front_view(views, cameras)
        if picked is None:
            return None
        view, cam_dict = picked
        parsed = _parse_camera(cam_dict)
        if parsed is None:
            return None
        R, t, _, _, _ = parsed

        # Geometrik ön görünüm doğrulaması: yüz +z ekseni kameraya (-z_cam) bakmalı
        fwd_cam = R @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        right_cam = R @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if float(-fwd_cam[2]) < FRONT_COS_MIN or abs(float(right_cam[0])) < FRONT_RIGHT_COS_MIN:
            return None

        seg = _get_view_seg(view)
        if seg is None:
            return None
        H, W = seg.shape[:2]
        if H < 16 or W < 16:
            return None

        # Referans halka merkezi, sol/sağ kenar ve 2–3 cm bandı üst/alt noktalarını izdüşür
        probe_3d = np.array(
            [
                [cx_ref, y_ref, cz_ref],
                [cx_ref - rx_geom, y_ref, cz_ref],
                [cx_ref + rx_geom, y_ref, cz_ref],
                [cx_ref, chin_y - REF_MIN_DEPTH_M, cz_ref],
                [cx_ref, chin_y - REF_MAX_DEPTH_M, cz_ref],
            ],
            dtype=np.float64,
        )
        Xc = probe_3d @ R.T + t
        if np.any(Xc[:, 2] <= 0.05):
            return None

        uv = _project_points(probe_3d, cam_dict)
        if uv.shape != (5, 2) or not np.all(np.isfinite(uv)):
            return None

        u_c, v_c = float(uv[0, 0]), float(uv[0, 1])
        if not (0.0 <= u_c < W and 0.0 <= v_c < H):
            return None

        half_w_flame_px = 0.5 * abs(float(uv[2, 0] - uv[1, 0]))
        if half_w_flame_px < MIN_FLAME_HALF_W_PX:
            return None
        px_per_m = half_w_flame_px / max(rx_geom, 1e-6)
        if not math.isfinite(px_per_m) or px_per_m <= 10.0:
            return None

        # 2–3 cm referans bandına denk gelen görüntü satır aralığı
        v_lo = int(math.floor(min(float(uv[3, 1]), float(uv[4, 1]))))
        v_hi = int(math.ceil(max(float(uv[3, 1]), float(uv[4, 1]))))
        v_lo = max(1, min(H - 2, v_lo))
        v_hi = max(1, min(H - 2, v_hi))
        if v_hi < v_lo:
            v_lo = v_hi = max(1, min(H - 2, int(round(v_c))))
        if (v_hi - v_lo) < 2:
            v_lo = max(1, v_lo - 1)
            v_hi = min(H - 2, v_hi + 1)

        u_i = int(round(u_c))
        seed_win = max(2, int(round(0.15 * half_w_flame_px)))
        max_center_shift_px = max(PHOTO_CENTER_SHIFT_RATIO * half_w_flame_px, 4.0)

        valid_radii: list[float] = []
        n_rows = v_hi - v_lo + 1
        for row_v in range(v_lo, v_hi + 1):
            row_seg = seg[row_v]
            # Merkez yakınında BODY_SKIN tohum pikseli bul
            u_seed: int | None = None
            if row_seg[u_i] == BODY_SKIN:
                u_seed = u_i
            else:
                lo_s = max(1, u_i - seed_win)
                hi_s = min(W - 2, u_i + seed_win)
                hits = np.nonzero(row_seg[lo_s : hi_s + 1] == BODY_SKIN)[0]
                if len(hits) > 0:
                    xs_h = lo_s + hits
                    u_seed = int(xs_h[int(np.argmin(np.abs(xs_h - u_i)))])
            if u_seed is None:
                continue

            # Tohumdan sola ve sağa kesintisiz BODY_SKIN aralığını genişlet
            x_l = u_seed
            while x_l > 0 and row_seg[x_l - 1] == BODY_SKIN:
                x_l -= 1
            x_r = u_seed
            while x_r < W - 1 and row_seg[x_r + 1] == BODY_SKIN:
                x_r += 1

            # Görüntü kenarına dayanan (kırpılmış) satırları reddet
            if x_l <= 1 or x_r >= W - 2:
                continue

            # Saç/kıyafet örtmesi koruması: her iki dış kenar temiz arka plan (BG) olmalı
            if int(row_seg[x_l - 1]) != BG or int(row_seg[x_r + 1]) != BG:
                continue

            # Merkez hizalama ve makul yarıçap kontrolü
            u_mid = 0.5 * (x_l + x_r)
            if abs(u_mid - u_c) > max_center_shift_px:
                continue

            width_px = float(x_r - x_l + 1)
            r_row_m = 0.5 * width_px / px_per_m
            if not (PHOTO_RATIO_MIN * rx_geom <= r_row_m <= PHOTO_RATIO_MAX * rx_geom):
                continue

            valid_radii.append(r_row_m)

        min_valid_rows = max(3, int(math.ceil(0.40 * n_rows))) if n_rows >= 3 else n_rows
        if len(valid_radii) < max(1, min_valid_rows):
            return None

        arr = np.asarray(valid_radii, dtype=np.float64)
        med = float(np.median(arr))
        q25, q75 = np.percentile(arr, [25, 75])
        if med <= MIN_RADIUS_M or (float(q75 - q25) > PHOTO_IQR_RATIO_MAX * med):
            return None
        return med
    except Exception as e:
        _safe_log(log, f"taper_neck ön görünüm ölçümü atlandı: {e!r}")
        return None


def taper_neck(
    verts: np.ndarray,
    faces: np.ndarray | None,
    masks: dict[str, np.ndarray] | None,
    views: list[Any] | None = None,
    cameras: dict[str, dict] | None = None,
    log: Callable[..., Any] | None = print,
) -> tuple[np.ndarray, dict[str, Any]]:
    """FLAME boynundaki alt omuz genişlemesini (flare) yatay halkalarla yumuşakça daraltır.

    Hiçbir koşulda istisna fırlatmaz; eksik/geçersiz girdide orijinal köşeleri ve
    ``applied=False`` bilgisini döndürür.

    Args:
        verts: (V, 3) FLAME kanonik köşe koordinatları (metre, y yukarı, z ileri).
        faces: (F, 3) üçgen indeksleri (opsiyonel/uyumluluk için kabul edilir).
        masks: FLAME bölge maskeleri (``neck``, ``face``/``lips``, isteğe bağlı ``boundary``
            ve koruma maskeleri).
        views: İsteğe bağlı; ``.seg`` (MediaPipe: 2 = BODY_SKIN) içeren görünüm listesi.
        cameras: İsteğe bağlı; ``slot -> {R, t, f, cx, cy}`` kamera sözlüğü.
        log: Günlük yazdırma işlevi (varsayılan ``print``; ``None`` verilebilir).

    Returns:
        ``(new_verts, info)``:
            - ``new_verts``: (V, 3) girdiyle aynı veri tipinde yeni köşe dizisi (girdi değişmez).
            - ``info``: ``{"applied": bool, "max_shrink_mm": float, "rings": int, ...}``.
    """
    try:
        if verts is None or masks is None or not isinstance(masks, dict):
            return verts, _empty_info()

        v_in = np.asarray(verts)
        if v_in.ndim != 2 or v_in.shape[1] != 3 or len(v_in) == 0:
            return verts, _empty_info()

        verts_f64 = v_in.astype(np.float64, copy=False)
        if not np.all(np.isfinite(verts_f64)):
            return verts, _empty_info()

        out_dtype = v_in.dtype if np.issubdtype(v_in.dtype, np.floating) else np.float32

        # 1. Çene seviyesini (lips / face en düşük y) bul
        chin_y = _find_chin_y(verts_f64, masks)
        if chin_y is None or not math.isfinite(chin_y):
            return v_in.copy(), _empty_info()

        # 2. Korunan bölgeleri ayır ve halka/hareket boyun köşelerini topla
        neck_geom, neck_cand, _ = _collect_neck_and_protected(verts_f64, masks, chin_y)
        if len(neck_geom) < MIN_RING_VERTS or len(neck_cand) == 0:
            return v_in.copy(), _empty_info()

        # 3. Yatay boyun halkalarını oluştur (her halkanın kendi merkezi ve x/z yarıçapı)
        rings = _build_neck_rings(verts_f64[neck_geom], chin_y)
        n_rings = len(rings)
        if n_rings == 0:
            return v_in.copy(), _empty_info(rings=0)

        # 4. Çeneden ~2–3 cm aşağıdaki referans elips profilini çıkar
        ref_rings = _select_reference_rings(rings)
        if not ref_rings:
            return v_in.copy(), _empty_info(rings=n_rings)

        rx_geom = float(np.median([r.rx for r in ref_rings]))
        rz_geom = float(np.median([r.rz for r in ref_rings]))
        y_ref = float(np.median([r.y_mean for r in ref_rings]))
        cx_ref = float(np.median([r.cx for r in ref_rings]))
        cz_ref = float(np.median([r.cz for r in ref_rings]))

        if not (MIN_RADIUS_M <= rx_geom <= MAX_RADIUS_M and MIN_RADIUS_M <= rz_geom <= MAX_RADIUS_M):
            return v_in.copy(), _empty_info(rings=n_rings)

        # 5. İsteğe bağlı ön fotoğraf segmentasyon ölçümü (ihtiyatlı min)
        measured_rx: float | None = None
        if views is not None and cameras is not None:
            measured_rx = _measure_front_neck_rx(
                chin_y=chin_y,
                y_ref=y_ref,
                cx_ref=cx_ref,
                cz_ref=cz_ref,
                rx_geom=rx_geom,
                views=views,
                cameras=cameras,
                log=log,
            )

        used_photo = measured_rx is not None and measured_rx < rx_geom
        rx_ref = min(rx_geom, measured_rx) if measured_rx is not None else rx_geom
        rz_ref = rz_geom

        rx_max = rx_ref * MAX_FLARE_RATIO
        rz_max = rz_ref * MAX_FLARE_RATIO

        # 6. Halka merkez çizgisini yumuşatıp tüm aday köşeler için sürekli enterpole et
        ring_d = np.array([r.depth for r in rings], dtype=np.float64)
        ring_cx = _smooth_centerline(np.array([r.cx for r in rings], dtype=np.float64))
        ring_cz = _smooth_centerline(np.array([r.cz for r in rings], dtype=np.float64))

        v_cand = verts_f64[neck_cand]
        d_cand = chin_y - v_cand[:, 1]

        # Çeneden 3 cm aşağıdan başlayarak 1.5 cm boyunca smoothstep geçiş ağırlığı (üst halkalar 0)
        t_blend = np.clip((d_cand - BLEND_START_M) / BLEND_SPAN_M, 0.0, 1.0)
        w_blend = t_blend * t_blend * (3.0 - 2.0 * t_blend)

        cx_v = np.interp(d_cand, ring_d, ring_cx)
        cz_v = np.interp(d_cand, ring_d, ring_cz)
        dx = v_cand[:, 0] - cx_v
        dz = v_cand[:, 2] - cz_v

        # Eliptik radyal uzaklık (x ve z yarıçapları ayrı ayrı); yalnız taşan (e > 1) köşeleri çek
        ell_r = np.hypot(dx / rx_max, dz / rz_max)
        need_clamp = (ell_r > 1.0) & (w_blend > 0.0)
        scale_tgt = np.where(need_clamp, 1.0 / np.maximum(ell_r, 1e-12), 1.0)
        scale = 1.0 + w_blend * (scale_tgt - 1.0)

        new_x = cx_v + dx * scale
        new_z = cz_v + dz * scale

        disp_x = new_x - v_cand[:, 0]
        disp_z = new_z - v_cand[:, 2]
        disp_norm = np.hypot(disp_x, disp_z)
        max_shrink_m = float(disp_norm.max()) if len(disp_norm) > 0 else 0.0
        moved_verts = int(np.count_nonzero(disp_norm > 1e-7))
        applied = moved_verts > 0 and max_shrink_m > 1e-7

        out = verts_f64.copy()
        if applied:
            # Yalnız x ve z güncellenir; y koordinatına asla dokunulmaz
            out[neck_cand, 0] = new_x
            out[neck_cand, 2] = new_z

        info: dict[str, Any] = {
            "applied": bool(applied),
            "max_shrink_mm": round(max_shrink_m * 1000.0, 2),
            "rings": int(n_rings),
            "ref_rx_mm": round(rx_ref * 1000.0, 2),
            "ref_rz_mm": round(rz_ref * 1000.0, 2),
            "measured_rx_mm": None if measured_rx is None else round(measured_rx * 1000.0, 2),
            "used_photo": bool(used_photo),
            "moved_verts": int(moved_verts),
        }

        _safe_log(
            log,
            f"taper_neck: applied={info['applied']}, max_shrink={info['max_shrink_mm']:.1f}mm, "
            f"rings={info['rings']}, ref=({info['ref_rx_mm']:.1f}x{info['ref_rz_mm']:.1f}mm)"
            + (f", foto_rx={info['measured_rx_mm']:.1f}mm" if measured_rx is not None else ""),
        )
        return out.astype(out_dtype), info
    except Exception as e:
        _safe_log(log, f"taper_neck hatası (girdi korundu): {e!r}")
        return verts, _empty_info()
