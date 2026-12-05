"""Boyun daraltma (taper_neck) ve çene altı gıdı kırpma (trim_submental_from_profiles).

Sorun:
    1. FLAME kafa modelinde alt boyun omuzlara/köprücük kemiğine doğru belirgin biçimde dışa
       açılır (flare).
    2. Çene ucu arkasındaki çene altı (submental) ve ön boyun bölgesinde FLAME şablonunun
       dışbükey kesesi kalarak profil ve alttan bakışta "gıdı" / çift çene etkisi oluşturur.

Yöntem:
    1. FLAME maskelerinden (face, lips) çene yüksekliği ve çene ucu (chin_y, chin_z) bulunur.
    2. Korunan bölgeler (face, lips, nose, kulaklar, gözler, scalp) dışarıda bırakılarak boyun
       köşeleri y ekseninde yatay halkalara bölünür; çeneden ~2–3 cm aşağıdaki referans elips
       yarıçapları (rx_ref, rz_ref) çıkarılır.
    3. İsteğe bağlı: .seg (MediaPipe: 2 = BODY_SKIN) içeren ön görünüm ve kamera verilmişse,
       iki yanda BG veya CLOTHES komşuluğu kabul edilerek gerçek boyun genişliği ölçülür ve
       rx_ref = min(rx_ref, rx_ölçülen) olarak ihtiyatlı daraltılır.
    4. Çeneden 1.5 cm aşağıdan başlayıp 1.5 cm boyunca smoothstep ile harmanlanarak alt halkaların
       eliptik radyal uzaklığı en fazla 1.05× referans ile sınırlanır (yalnız x ve z).
    5. Profil görünümleri (right90/left90) ve .seg maskesi verilmişse ``trim_submental_from_profiles``
       ile çene altı/ön boyun siluetinden taşan köşeler en yakın cilt pikseline (+y yukarı, -z geri)
       doğrultusunda en fazla 10 mm çekilir ve 3-halkalı yumuşatma geçişiyle kırışıklık önlenir.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import cv2
import numpy as np

try:
    from .segment import BG, BODY_SKIN, CLOTHES, FACE_SKIN, HAIR
except Exception:  # pragma: no cover - bağımsız/hafif kullanım yedeği
    BG, HAIR, BODY_SKIN, FACE_SKIN, CLOTHES = 0, 1, 2, 3, 4

# Referans, geçiş ve kısıtlama sabitleri (FLAME kanonik çerçeve: metre, y yukarı, z ileri)
REF_MIN_DEPTH_M: float = 0.020        # Referans halka bandı üst sınırı (çeneden 2.0 cm aşağı)
REF_MAX_DEPTH_M: float = 0.030        # Referans halka bandı alt sınırı (çeneden 3.0 cm aşağı)
REF_FALLBACK_MIN_M: float = 0.010     # Seyrek mesh'te yedek referans bandı üst sınırı
REF_FALLBACK_MAX_M: float = 0.045     # Seyrek mesh'te yedek referans bandı alt sınırı
BLEND_START_M: float = 0.015          # Smoothstep geçiş başlangıcı (çeneden 1.5 cm aşağı)
BLEND_SPAN_M: float = 0.015           # Smoothstep geçiş uzunluğu (1.5 cm → 3.0 cm'de tam kısıt)
MAX_FLARE_RATIO: float = 1.05         # Alt halkalarda izin verilen azami yarıçap oranı (%5 pay)
RING_HEIGHT_FINE_M: float = 0.005     # İnce yatay halka dilim kalınlığı (5 mm)
RING_HEIGHT_STD_M: float = 0.010      # Standart yatay halka dilim kalınlığı (10 mm)
RING_HEIGHT_COARSE_M: float = 0.015   # Seyrek mesh için yedek dilim kalınlığı (15 mm)
MIN_RING_VERTS: int = 6               # Geçerli yatay halka için asgari köşe sayısı
MIN_RADIUS_M: float = 0.005           # Geçerli boyun yarıçapı alt sınırı (5 mm)
MAX_RADIUS_M: float = 0.200           # Geçerli boyun yarıçapı üst sınırı (20 cm)

# Çene altı (submental) profil silueti kırpma sabitleri
SUBMENTAL_Y_MARGIN_M: float = 0.005       # Çene alt sınırının üstüne izin verilen pay (+5 mm)
SUBMENTAL_Z_MARGIN_M: float = 0.006       # Çene ucunun gerisinden başlama payı (-6 mm)
SUBMENTAL_BOTTOM_MARGIN_M: float = 0.005  # Boyun alt kenarını koruma payı (5 mm)
SUBMENTAL_MAX_PULL_M: float = 0.010       # Köşe başına azami çekme mesafesi (10 mm)
SUBMENTAL_FALLOFF_HOPS: int = 3           # Yumuşatma geçiş halkası genişliği (3 komşuluk adımı)
SUBMENTAL_SMOOTH_ITERS: int = 5           # Laplacian yumuşatma yineleme sayısı
SUBMENTAL_SMOOTH_LAMBDA: float = 0.5      # Sönümlü Laplacian adım katsayısı
PROFILE_FWD_X_MIN: float = 0.65           # Profil kamerası yan bakış eşiği (|fwd_x| ≥ 0.65)
PROFILE_UP_Y_MAX: float = -0.50           # Profil kamerası dik duruş eşiği (up_y ≤ -0.50)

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

# Çene altı kırpmada daima sabit tutulan FLAME maskeleri (face-front ayrıca geometrik korunur)
_SUBMENTAL_PROTECT_KEYS: tuple[str, ...] = (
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


def _empty_submental_info() -> dict[str, Any]:
    return {
        "submental_applied": False,
        "max_pull_mm": 0.0,
        "moved_verts": 0,
        "over_px": {},
    }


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
        "submental_applied": False,
        "max_pull_mm": 0.0,
        "over_px": {},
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

            # Saç örtmesi koruması: her iki dış kenar temiz arka plan (BG) veya yaka/kıyafet (CLOTHES) olmalı
            if int(row_seg[x_l - 1]) not in (BG, CLOTHES) or int(row_seg[x_r + 1]) not in (BG, CLOTHES):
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


def _validate_faces(faces: Any, n_verts: int) -> np.ndarray | None:
    """Üçgen indeks dizisini (F, 3) int64 olarak doğrular; geçersizse None döndürür."""
    if faces is None:
        return None
    try:
        f_arr = np.asarray(faces, dtype=np.int64)
    except (TypeError, ValueError):
        return None
    if f_arr.ndim != 2 or f_arr.shape[1] != 3 or len(f_arr) == 0:
        return None
    if int(f_arr.min()) < 0 or int(f_arr.max()) >= n_verts:
        return None
    return f_arr


def _vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Üçgen mesh için dışa dönük, alan-ağırlıklı birim köşe normallerini (V, 3) hesaplar."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(verts, dtype=np.float64)
    for k in range(3):
        np.add.at(vn, faces[:, k], fn)
    norms = np.linalg.norm(vn, axis=1, keepdims=True)
    vn = vn / np.maximum(norms, 1e-12)
    # Ters üçgen sarımı olan mesh'lerde normalleri dışa çevir
    center = verts.mean(axis=0, keepdims=True)
    if float(np.sum((verts - center) * vn)) < 0.0:
        vn = -vn
    return vn


def _build_edges_and_neighbors(
    n_verts: int,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Yönsüz tekil kenarlardan vektörel (src, dst) çiftleri ve komşuluk listesi üretir."""
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0)
    e = np.unique(np.sort(e, axis=1), axis=0)
    e = e[e[:, 0] != e[:, 1]]
    src = np.concatenate([e[:, 0], e[:, 1]])
    dst = np.concatenate([e[:, 1], e[:, 0]])
    nb_lists: list[list[int]] = [[] for _ in range(n_verts)]
    for a, b in e.tolist():
        nb_lists[a].append(b)
        nb_lists[b].append(a)
    nb = [np.asarray(x, dtype=np.int64) for x in nb_lists]
    return src, dst, nb


def _hops_from(
    n_verts: int,
    nb: list[np.ndarray],
    seeds: np.ndarray,
    max_hops: int,
) -> np.ndarray:
    """Tohum kümesine komşuluk adımı uzaklığı (ulaşılamayanlar max_hops + 1 kalır)."""
    d = np.full(n_verts, max_hops + 1, dtype=np.int64)
    if len(seeds) == 0:
        return d
    d[seeds] = 0
    frontier = seeds.tolist()
    h = 0
    while frontier and h < max_hops:
        h += 1
        nxt: list[int] = []
        for i in frontier:
            for j in nb[i].tolist():
                if d[j] > h:
                    d[j] = h
                    nxt.append(j)
        frontier = nxt
    return d


def _find_chin_tip(verts: np.ndarray, masks: dict[str, Any]) -> tuple[float, float] | None:
    """Ön yüz/dudak bölgesinin en düşük noktası ve çene ucu derinliğini (chin_y, chin_z) bulur."""
    n = len(verts)
    face_idx = _clean_index_array(masks.get("face"), n)
    lips_idx = _clean_index_array(masks.get("lips"), n)
    if len(face_idx) == 0 and len(lips_idx) == 0:
        return None
    fl_idx = np.unique(np.concatenate([face_idx, lips_idx])) if (len(face_idx) > 0 and len(lips_idx) > 0) else (
        face_idx if len(face_idx) > 0 else lips_idx
    )

    # Ön yarıyı seç (arka boyun veya arka yüz kenarının chin_y/chin_z'yi bozmasını önle; gerideki çeneyi de kapsar)
    z_front_thr = float(np.percentile(verts[fl_idx, 2], 35))
    front_fl = fl_idx[verts[fl_idx, 2] >= z_front_thr - 1e-6]
    if len(front_fl) == 0:
        front_fl = fl_idx
    chin_y = float(verts[front_fl, 1].min())

    # Çene ucu z koordinatı: çene altından +12 mm bandındaki en öndeki yüz köşesi (lips/nose hariç)
    nose_idx = _clean_index_array(masks.get("nose"), n)
    excl = np.zeros(n, dtype=bool)
    if len(lips_idx) > 0:
        excl[lips_idx] = True
    if len(nose_idx) > 0:
        excl[nose_idx] = True

    chin_pool = face_idx[~excl[face_idx]] if len(face_idx) > 0 else fl_idx
    if len(chin_pool) == 0:
        chin_pool = fl_idx
    chin_band = chin_pool[
        (verts[chin_pool, 1] <= chin_y + 0.012) & (verts[chin_pool, 2] >= z_front_thr - 1e-6)
    ]
    if len(chin_band) == 0:
        chin_band = front_fl[verts[front_fl, 1] <= chin_y + 0.015]
    if len(chin_band) == 0:
        chin_band = front_fl
    chin_z = float(verts[chin_band, 2].max())
    return chin_y, chin_z


def _clean_skin_mask(seg: np.ndarray) -> np.ndarray:
    """Segmentasyondan (BODY_SKIN | FACE_SKIN) cilt maskesini çıkarır ve minik gürültüleri eler."""
    skin = (seg == BODY_SKIN) | (seg == FACE_SKIN)
    total = int(np.count_nonzero(skin))
    if total < 200:
        return skin
    try:
        n_cc, lab, stats, _ = cv2.connectedComponentsWithStats(skin.astype(np.uint8), connectivity=8)
        if n_cc <= 2:
            return skin
        min_area = max(16, int(0.01 * total))
        keep = np.zeros(n_cc, dtype=bool)
        for c in range(1, n_cc):
            if int(stats[c, cv2.CC_STAT_AREA]) >= min_area:
                keep[c] = True
        if np.any(keep):
            return keep[lab]
    except Exception:
        pass
    return skin


def _collect_profile_views(
    views: Any,
    cameras: Any,
) -> list[tuple[str, dict, tuple[np.ndarray, np.ndarray, float, float, float], np.ndarray]]:
    """Geçerli kamerası ve cilt segmentasyonu olan right90/left90 profil görünümlerini toplar."""
    if not views or not isinstance(cameras, dict):
        return []
    try:
        view_list = list(views)
    except TypeError:
        return []

    out: list[tuple[str, dict, tuple[np.ndarray, np.ndarray, float, float, float], np.ndarray]] = []
    seen: set[str] = set()
    for v in view_list:
        slot = getattr(v, "slot", None)
        if slot not in ("right90", "left90") or slot in seen or slot not in cameras:
            continue
        cam_dict = cameras[slot]
        parsed = _parse_camera(cam_dict)
        if parsed is None:
            continue
        R, _, _, _, _ = parsed
        # Profil kamerası doğrulaması: yüz +z yönü görüntüde yataya yakın, kafa dik durmalı
        fwd_cam = R @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        up_cam = R @ np.array([0.0, 1.0, 0.0], dtype=np.float64)
        if abs(float(fwd_cam[0])) < PROFILE_FWD_X_MIN or float(up_cam[1]) > PROFILE_UP_Y_MAX:
            continue
        seg = _get_view_seg(v)
        if seg is None or seg.shape[0] < 16 or seg.shape[1] < 16:
            continue
        skin = _clean_skin_mask(seg)
        if int(np.count_nonzero(skin)) < 16:
            continue
        seen.add(slot)
        out.append((slot, cam_dict, parsed, skin))
    return out


def trim_submental_from_profiles(
    verts: np.ndarray,
    faces: np.ndarray | None,
    masks: dict[str, np.ndarray] | None,
    views: list[Any] | None,
    cameras: dict[str, dict] | None,
    log: Callable[..., Any] | None = print,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Profil (right90/left90) cilt siluetine göre çene altı ("gıdı") sarkmasını yukarı/geriye çeker.

    Çene ucunun gerisindeki (z < chin_z - 6 mm), çene altındaki (y < chin_y + 5 mm) ve boyun alt
    kenarının üstündeki (dudak/burun/ön yüz hariç) köşeleri profil görünümlerine izdüşürür.
    Cilt (BODY_SKIN/FACE_SKIN) dışına (BG/CLOTHES/HAIR) taşan köşeler, mesafe dönüşümünden bulunan
    en yakın cilt pikselinin kamera düzleminden 3B'ye kaldırılmış (+y yukarı, -z geri) yönünde en
    fazla 10 mm çekilir. Çoklu profil medyanla birleştirilir; bölge + 3-halkalı geçiş bandında
    Laplacian yumuşatma uygulanır. Hiçbir koşulda istisna fırlatmaz.
    """
    try:
        if verts is None or masks is None or not isinstance(masks, dict):
            return verts, _empty_submental_info()

        v_in = np.asarray(verts)
        if v_in.ndim != 2 or v_in.shape[1] != 3 or len(v_in) == 0:
            return verts, _empty_submental_info()

        verts_f64 = v_in.astype(np.float64, copy=False)
        if not np.all(np.isfinite(verts_f64)):
            return verts, _empty_submental_info()

        out_dtype = v_in.dtype if np.issubdtype(v_in.dtype, np.floating) else np.float32
        prof_views = _collect_profile_views(views, cameras)
        if not prof_views:
            return v_in.copy(), _empty_submental_info()

        chin = _find_chin_tip(verts_f64, masks)
        if chin is None:
            return v_in.copy(), _empty_submental_info()
        chin_y, chin_z = chin
        if not (math.isfinite(chin_y) and math.isfinite(chin_z)):
            return v_in.copy(), _empty_submental_info()

        n = len(verts_f64)
        faces_arr = _validate_faces(faces, n)
        vn = _vertex_normals(verts_f64, faces_arr) if faces_arr is not None else None

        # Boyun alt kenarını ve merkez derinliğini (ense koruması için) belirle
        neck_idx = _clean_index_array(masks.get("neck"), n)
        bnd_idx = _clean_index_array(masks.get("boundary"), n)
        bnd_below = bnd_idx[verts_f64[bnd_idx, 1] < chin_y] if len(bnd_idx) > 0 else np.zeros(0, dtype=np.int64)
        if len(neck_idx) > 0 and len(bnd_below) > 0:
            neck_all = np.unique(np.concatenate([neck_idx, bnd_below]))
        elif len(neck_idx) > 0:
            neck_all = neck_idx
        elif len(bnd_below) > 0:
            neck_all = bnd_below
        else:
            neck_all = np.nonzero(verts_f64[:, 1] < chin_y)[0]

        if len(neck_all) == 0:
            return v_in.copy(), _empty_submental_info()

        neck_min_y = float(verts_f64[neck_all, 1].min())
        neck_span = chin_y - neck_min_y
        if neck_span <= 1e-4:
            return v_in.copy(), _empty_submental_info()
        neck_bottom_y = neck_min_y + (SUBMENTAL_BOTTOM_MARGIN_M if neck_span > 0.015 else 1e-4)
        neck_cx = 0.5 * (float(verts_f64[neck_all, 0].min()) + float(verts_f64[neck_all, 0].max()))
        neck_cz = 0.5 * (float(verts_f64[neck_all, 2].min()) + float(verts_f64[neck_all, 2].max()))
        neck_center = np.array([neck_cx, 0.5 * (chin_y + neck_min_y), neck_cz], dtype=np.float64)

        # Kesin korunan bölgeler (dudak, burun, kulak, göz, alın, kafa derisi, ön yüz, boyun alt kenarı)
        hard_protected = np.zeros(n, dtype=bool)
        for key in _SUBMENTAL_PROTECT_KEYS:
            idx = _clean_index_array(masks.get(key), n)
            if len(idx) > 0:
                hard_protected[idx] = True

        in_neck = np.zeros(n, dtype=bool)
        if len(neck_idx) > 0:
            in_neck[neck_idx] = True

        face_idx = _clean_index_array(masks.get("face"), n)
        if len(face_idx) > 0:
            in_face_only = np.zeros(n, dtype=bool)
            in_face_only[face_idx] = True
            in_face_only &= ~in_neck
            # Ön yüz / yanak / çene ucu korunur; yalnızca çene altında kesinlikle aşağı bakan yüzey serbest
            face_front = (
                (verts_f64[:, 1] >= chin_y + SUBMENTAL_Y_MARGIN_M)
                | (verts_f64[:, 2] >= chin_z - SUBMENTAL_Z_MARGIN_M)
            )
            if vn is not None:
                face_front = face_front | (vn[:, 1] > -0.35) | (vn[:, 2] > 0.25)
            else:
                face_front = np.ones(n, dtype=bool)
            hard_protected |= in_face_only & face_front

        # Boynun açık alt sınır halkasını sabit tut
        if len(bnd_below) > 0:
            bnd_bot = bnd_below[verts_f64[bnd_below, 1] <= neck_bottom_y + 1e-4]
            hard_protected[bnd_bot] = True

        # Ense (boynun arka yüzü) submental bölgeden dışlanır
        if vn is not None:
            nape = (verts_f64[:, 2] < neck_cz) & (vn[:, 2] < -0.25) & (vn[:, 1] > -0.25)
        else:
            nape = verts_f64[:, 2] < (neck_cz - 0.010)

        # Çene altı (submental) + ön boyun aday bölgesi
        sub_zone = (
            (verts_f64[:, 1] < chin_y + SUBMENTAL_Y_MARGIN_M)
            & (verts_f64[:, 2] < chin_z - SUBMENTAL_Z_MARGIN_M)
            & (verts_f64[:, 1] > neck_bottom_y)
            & (~hard_protected)
            & (~nape)
        )
        sub_idx = np.nonzero(sub_zone)[0]
        if len(sub_idx) == 0:
            return v_in.copy(), _empty_submental_info()

        # Her profil görünümünde cilt dışına taşan köşeler için en yakın cilt pikselini ve 3B çekmeyi hesapla
        m = len(sub_idx)
        k_views = len(prof_views)
        disp_views = np.zeros((k_views, m, 3), dtype=np.float64)
        valid_views = np.zeros((k_views, m), dtype=bool)
        facing_views = np.ones((k_views, m), dtype=bool)
        view_cache: list[dict[str, Any]] = []

        pts_sub = verts_f64[sub_idx]
        for vi, (slot, cam_dict, parsed, skin) in enumerate(prof_views):
            R, t, f, _, _ = parsed
            H, W = skin.shape[:2]
            non_skin = (~skin).astype(np.uint8)
            dist_px, labels = cv2.distanceTransformWithLabels(
                non_skin, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
            )
            zy, zx = np.nonzero(non_skin == 0)
            if len(zy) == 0:
                continue

            Xc = pts_sub @ R.T + t
            zc = Xc[:, 2]
            uv = _project_points(pts_sub, cam_dict)
            if uv.shape != (m, 2):
                continue

            in_b = (
                (zc > 0.05)
                & np.isfinite(uv[:, 0])
                & np.isfinite(uv[:, 1])
                & (uv[:, 0] >= 0.0)
                & (uv[:, 0] <= float(W - 1))
                & (uv[:, 1] >= 0.0)
                & (uv[:, 1] <= float(H - 1))
            )
            if not np.any(in_b):
                continue

            u_i = np.clip(np.rint(uv[:, 0]).astype(np.int64), 0, W - 1)
            v_i = np.clip(np.rint(uv[:, 1]).astype(np.int64), 0, H - 1)
            valid_views[vi] = in_b
            # Kamera tarafındaki yarım yüz + orta hat bandı (8 mm) görünür kabul edilir (karşı yüz örtülüdür)
            zc_mid = float((neck_center @ R.T + t)[2])
            facing_views[vi] = zc <= (zc_mid + 0.008)

            ov_before = dist_px[v_i[in_b], u_i[in_b]].astype(np.float64)
            view_cache.append(
                {
                    "slot": slot,
                    "cam": cam_dict,
                    "R": R,
                    "t": t,
                    "dist_px": dist_px,
                    "H": H,
                    "W": W,
                    "in_b": in_b,
                    "ov_before": ov_before,
                }
            )

            # Yalnız cilt dışında (BG / CLOTHES / HAIR / OTHER) kalan köşeleri çek
            out_sel = in_b & (~skin[v_i, u_i])
            out_pos = np.nonzero(out_sel)[0]
            if len(out_pos) == 0:
                continue

            lbl = labels[v_i[out_pos], u_i[out_pos]]
            good_lbl = (lbl > 0) & (lbl <= len(zy))
            if not np.any(good_lbl):
                continue
            out_pos = out_pos[good_lbl]
            lbl = lbl[good_lbl]

            u_near = zx[lbl - 1].astype(np.float64)
            v_near = zy[lbl - 1].astype(np.float64)
            du = u_near - uv[out_pos, 0]
            dv = v_near - uv[out_pos, 1]
            d_px = np.hypot(du, dv)
            has_dist = d_px > 1e-6
            if not np.any(has_dist):
                continue
            out_pos = out_pos[has_dist]
            du = du[has_dist]
            dv = dv[has_dist]
            d_px = d_px[has_dist]

            # Sınır pikselinde yuvarlama kenarında kalmamak için +0.5 px içe hedefle (maks 10 mm korunur)
            nudge = (d_px + 0.5) / d_px
            du_n = du * nudge
            dv_n = dv * nudge

            # 2B kamera düzlemi vektörünü 3B FLAME koordinatına kaldır: dX = (z/f) * (du*R0 + dv*R1)
            scale = zc[out_pos] / f
            dX = scale[:, None] * (du_n[:, None] * R[0:1, :] + dv_n[:, None] * R[1:2, :])

            # Yalnız (+y yukarı, -z geri) doğrultusundaki bileşeni al (x simetrisi korunur)
            dy = np.maximum(0.0, dX[:, 1])
            dz = np.minimum(0.0, dX[:, 2])
            mag_yz = np.hypot(dy, dz)
            mag_3d = np.linalg.norm(dX, axis=1)

            # Yanlış yöne (ör. ileri/aşağı) işaret eden vektörleri sıfırla
            aligned = (mag_yz > 1e-9) & (mag_yz >= 0.25 * np.maximum(mag_3d, 1e-9))
            dy = np.where(aligned, dy, 0.0)
            dz = np.where(aligned, dz, 0.0)
            mag_yz = np.hypot(dy, dz)

            # Azami çekme mesafesini 10 mm ile sınırla
            cap = np.minimum(1.0, SUBMENTAL_MAX_PULL_M / np.maximum(mag_yz, 1e-12))
            disp_views[vi, out_pos, 1] = dy * cap
            disp_views[vi, out_pos, 2] = dz * cap

        if not view_cache:
            return v_in.copy(), _empty_submental_info()

        # Çoklu profil görünümünü köşe bazında medyanla birleştir
        # (2 profilde karşı tarafa bakan/örtülü yüzün diğer profildeki gerçek taşmayı yarılamasını önle)
        use_views = valid_views.copy()
        if k_views >= 2:
            vis_views = valid_views & facing_views
            has_vis = vis_views.any(axis=0)
            use_views[:, has_vis] = vis_views[:, has_vis]

        raw_disp_sub = np.zeros((m, 3), dtype=np.float64)
        valid_counts = use_views.sum(axis=0)
        all_valid = valid_counts == k_views
        if np.any(all_valid):
            raw_disp_sub[all_valid] = np.median(disp_views[:, all_valid, :], axis=0)
        partial_pos = np.nonzero((valid_counts > 0) & (~all_valid))[0]
        for p in partial_pos.tolist():
            raw_disp_sub[p] = np.median(disp_views[use_views[:, p], p, :], axis=0)

        raw_disp = np.zeros((n, 3), dtype=np.float64)
        raw_disp[sub_idx] = raw_disp_sub
        raw_mag = np.linalg.norm(raw_disp, axis=1)
        over_cap = raw_mag > SUBMENTAL_MAX_PULL_M
        if np.any(over_cap):
            raw_disp[over_cap] *= (SUBMENTAL_MAX_PULL_M / raw_mag[over_cap])[:, None]
            raw_mag = np.linalg.norm(raw_disp, axis=1)

        pulled = raw_mag > 1e-7
        if not np.any(pulled):
            over_px_zero: dict[str, dict[str, float]] = {}
            for vc in view_cache:
                ov_b = vc["ov_before"]
                max_b = float(ov_b.max()) if len(ov_b) > 0 else 0.0
                had = ov_b > 0.0
                mean_b = float(ov_b[had].mean()) if np.any(had) else 0.0
                over_px_zero[vc["slot"]] = {
                    "before": round(max_b, 2),
                    "after": round(max_b, 2),
                    "mean_before": round(mean_b, 2),
                    "mean_after": round(mean_b, 2),
                }
            return v_in.copy(), {
                "submental_applied": False,
                "max_pull_mm": 0.0,
                "moved_verts": 0,
                "over_px": over_px_zero,
            }

        # Bölge + 3-halkalı geçiş bandında Laplacian yumuşatma (kırışıklık ve basamak önleme)
        disp = raw_disp.copy()
        if faces_arr is not None:
            src, dst, nb = _build_edges_and_neighbors(n, faces_arr)
            if len(src) > 0:
                hops = _hops_from(n, nb, sub_idx, SUBMENTAL_FALLOFF_HOPS)
                smooth_active = (hops <= SUBMENTAL_FALLOFF_HOPS) & (~hard_protected)
                deg = np.bincount(src, minlength=n).astype(np.float64)
                has_nb = deg > 0.0
                inv_deg = np.where(has_nb, 1.0 / np.maximum(deg, 1.0), 0.0)
                lam = SUBMENTAL_SMOOTH_LAMBDA

                for _ in range(SUBMENTAL_SMOOTH_ITERS):
                    nb_sum = np.zeros_like(disp)
                    np.add.at(nb_sum, src, disp[dst])
                    nb_mean = np.where(has_nb[:, None], nb_sum * inv_deg[:, None], disp)
                    nxt = np.where(smooth_active[:, None], (1.0 - lam) * disp + lam * nb_mean, 0.0)
                    # Dışa taşan köşelerde siluet içi hedefi koru; zaten ciltte olanlar yalnız yumuşatmayla oynar
                    nxt[pulled, 1] = np.maximum(nxt[pulled, 1], raw_disp[pulled, 1])
                    nxt[pulled, 2] = np.minimum(nxt[pulled, 2], raw_disp[pulled, 2])
                    nxt[~smooth_active] = 0.0
                    disp = nxt

                d_norm = np.linalg.norm(disp, axis=1)
                over_cap2 = d_norm > SUBMENTAL_MAX_PULL_M
                if np.any(over_cap2):
                    disp[over_cap2] *= (SUBMENTAL_MAX_PULL_M / d_norm[over_cap2])[:, None]

        # Korunan köşelerin kesinlikle sıfır kaldığını güvenceye al
        disp[hard_protected] = 0.0

        disp_mag = np.linalg.norm(disp, axis=1)
        max_pull_m = float(disp_mag.max()) if len(disp_mag) > 0 else 0.0
        moved_verts = int(np.count_nonzero(disp_mag > 1e-7))
        applied = moved_verts > 0 and max_pull_m > 1e-7

        out = verts_f64 + disp if applied else verts_f64.copy()

        # Görünüm bazında öncesi / sonrası taşma (over_px) ölçümü
        over_px: dict[str, dict[str, float]] = {}
        pts_after = out[sub_idx]
        for vc in view_cache:
            in_b = vc["in_b"]
            ov_b = vc["ov_before"]
            uv_a = _project_points(pts_after[in_b], vc["cam"])
            H, W = vc["H"], vc["W"]
            u_a = np.nan_to_num(uv_a[:, 0], nan=0.0, posinf=float(W - 1), neginf=0.0)
            v_a = np.nan_to_num(uv_a[:, 1], nan=0.0, posinf=float(H - 1), neginf=0.0)
            u_ai = np.clip(np.rint(u_a).astype(np.int64), 0, W - 1)
            v_ai = np.clip(np.rint(v_a).astype(np.int64), 0, H - 1)
            ov_a = vc["dist_px"][v_ai, u_ai].astype(np.float64)

            max_b = float(ov_b.max()) if len(ov_b) > 0 else 0.0
            max_a = float(ov_a.max()) if len(ov_a) > 0 else 0.0
            had = ov_b > 0.0
            mean_b = float(ov_b[had].mean()) if np.any(had) else 0.0
            mean_a = float(ov_a[had].mean()) if np.any(had) else 0.0
            over_px[vc["slot"]] = {
                "before": round(max_b, 2),
                "after": round(max_a, 2),
                "mean_before": round(mean_b, 2),
                "mean_after": round(mean_a, 2),
            }

        info: dict[str, Any] = {
            "submental_applied": bool(applied),
            "max_pull_mm": round(max_pull_m * 1000.0, 2),
            "moved_verts": int(moved_verts),
            "over_px": over_px,
        }
        ov_txt = ", ".join(f"{s}={d['before']:.1f}->{d['after']:.1f}px" for s, d in over_px.items())
        _safe_log(
            log,
            f"trim_submental: applied={info['submental_applied']}, max_pull={info['max_pull_mm']:.1f}mm, "
            f"moved={info['moved_verts']}" + (f", over_px=({ov_txt})" if ov_txt else ""),
        )
        return out.astype(out_dtype), info
    except Exception as e:
        _safe_log(log, f"trim_submental_from_profiles hatası (girdi korundu): {e!r}")
        return verts, _empty_submental_info()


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

        # Çeneden 1.5 cm aşağıdan başlayarak 1.5 cm boyunca smoothstep geçiş ağırlığı (üst halkalar 0)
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
        flare_applied = moved_verts > 0 and max_shrink_m > 1e-7

        out = verts_f64.copy()
        if flare_applied:
            # Alt boyun daraltması yalnız x ve z'yi günceller
            out[neck_cand, 0] = new_x
            out[neck_cand, 2] = new_z

        # 7. İsteğe bağlı: profil görünümlerinden çene altı ("gıdı") kırpma
        sub_info = _empty_submental_info()
        if views is not None and cameras is not None:
            out_sub, sub_info = trim_submental_from_profiles(
                out, faces, masks, views, cameras, log=log
            )
            if sub_info.get("submental_applied"):
                out = np.asarray(out_sub, dtype=np.float64)

        sub_applied = bool(sub_info.get("submental_applied", False))
        applied = bool(flare_applied or sub_applied)

        info: dict[str, Any] = {
            "applied": applied,
            "max_shrink_mm": round(max_shrink_m * 1000.0, 2),
            "rings": int(n_rings),
            "ref_rx_mm": round(rx_ref * 1000.0, 2),
            "ref_rz_mm": round(rz_ref * 1000.0, 2),
            "measured_rx_mm": None if measured_rx is None else round(measured_rx * 1000.0, 2),
            "used_photo": bool(used_photo),
            "moved_verts": int(moved_verts),
            "submental_applied": sub_applied,
            "max_pull_mm": float(sub_info.get("max_pull_mm", 0.0)),
            "over_px": dict(sub_info.get("over_px", {})),
        }

        _safe_log(
            log,
            f"taper_neck: applied={info['applied']}, max_shrink={info['max_shrink_mm']:.1f}mm, "
            f"rings={info['rings']}, ref=({info['ref_rx_mm']:.1f}x{info['ref_rz_mm']:.1f}mm)"
            + (f", foto_rx={info['measured_rx_mm']:.1f}mm" if measured_rx is not None else "")
            + (f", submental_pull={info['max_pull_mm']:.1f}mm" if sub_applied else ""),
        )
        return out.astype(out_dtype), info
    except Exception as e:
        _safe_log(log, f"taper_neck hatası (girdi korundu): {e!r}")
        return verts, _empty_info()
