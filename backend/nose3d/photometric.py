"""Fotometrik geometri iyileştirme (analysis-by-synthesis): gölgeli render ↔ fotoğraf eşleştirme.

Amaç:
    Yüz landmark'larının yakalayamadığı ince şekil ayrıntılarını (burun sırtı eğriliği, burun ucu/kanat
    formu, yanak dolgunluğu, göz çukuru derinliği) her görünümün kamerasından nvdiffrast ile türevlenebilir
    gölgeli render alıp fotoğraflarla karşılaştırarak iyileştirmek.

Akış:
    1. Serbest değişkenler:
       - Köşe normalleri boyunca skaler ofset D (face ∪ nose ∪ forehead eksi göz küreleri ve iç dudak;
         sınır/boyun/kulak/saçlı deriye 4 komşuluk adımlı smoothstep geçiş; tanh ile |D| ≤ 3 mm, burunda ≤ 4 mm).
       - UV uzayında çok düşük frekanslı öğrenilebilir albedo ızgarası (32×32×3, çift-doğrusal örnekleme,
         güçlü TV + 2B Laplacian düzgünlüğü ve ağır bulanıklaştırılmış izdüşüm ortalaması önselliği);
         böylece albedo gölgeyi ezberleyemez, gölgeleme SH aydınlatma × geometri normalleriyle açıklanır.
       - Görünüm başına 2. derece küresel harmonik (SH, 9×3) aydınlatma (ortam ışığıyla başlatılır).
       - Kameralar sabit tutulur; profil görünümleri (right90/left90) daima 0.5× ağırlıkla katılır.
    2. Adil iki aşamalı optimizasyon (varsayılan 200 adım: Aşama A ~60 + Aşama B kalanı):
       - Aşama A (taban çizgisi): geometri sabitken yalnız düşük frekanslı albedo + görünüm-başı SH
         yakınsayana dek optimize edilir; tam çözünürlükte taban fotometrik kaybı L_A ölçülür.
       - Aşama B (ortak ince ayar): Aşama A durumundan başlayarak geometri ofseti + albedo + SH kaba-to-ince
         (yarı → tam çözünürlük) birlikte optimize edilir; tam çözünürlükte L_B ölçülür.
       - Görünüm-başına gradyan biriktirme ile tepe VRAM < 1.5 GB (RTX 5060 8 GB için güvenli).
    3. Güvenlik sigortası ve kabul kapısı:
       - Fotometrik kabul ("photometric"): L_B ≤ L_A · 0.98 VE lmk_err_after ≤ lmk_err_before + 0.2 px.
       - Landmark kabulü ("landmark"): landmark hatası ≥ 0.3 px iyileşirse VE L_B ≤ L_A · 1.01
         (fotometrik zarar yok).
       - Her iki koşul da sağlanmazsa veya NaN/Inf oluşursa girdi köşeleri hiç değiştirilmeden ok=False
         ile geri döner. Asla istisna fırlatmaz.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import config
from .flame import landmarks_3d
from .landmarks import EYE_MP_IDX, NOSE_MP_IDX
from .segment import BG, CLOTHES, FACE_SKIN

# ---------------------------------------------------------------- sabitler ve varsayılanlar

ALBEDO_SIZE: int = 32                 # Çok düşük frekanslı öğrenilebilir albedo ızgarası (32×32 UV, çift-doğrusal)
ALBEDO_INIT_RES: int = 128            # Önsel izdüşüm ortalaması için ara UV rasterizasyon çözünürlüğü
ALBEDO_INIT_BLUR_SIGMA: float = 24.0  # 128×128 UV'de gölgeyi tamamen silen ağır Gauss bulanıklığı (texel)
STAGE_A_MAX_ITERS: int = 60           # Aşama A (geometri sabit taban çizgisi) üst adım sınırı
STAGE_A_FRAC: float = 0.30            # Toplam adımın Aşama A'ya ayrılan oranı (200 adımda 60 + 140)
PROFILE_SLOTS: frozenset[str] = frozenset({"right90", "left90"})
PROFILE_VIEW_WEIGHT_SCALE: float = 0.5  # Profil görünümleri daima 0.5× ağırlıkla katılır
MAX_LONG_SIDE: int = 1024             # Render üst uzun kenar sınırı (px)
MAX_VIEWS: int = 8                    # RTX 5060 süre/bellek bütçesi için en fazla görünüm sayısı
FALLOFF_HOPS: int = 4                 # Sınır/boyun/kulak/saçlı deri geçiş adımı
FACE_MAX_OFFSET_MM: float = 3.0       # Yüz bölgesi azami normal ofseti (mm)
NOSE_MAX_OFFSET_MM: float = 4.0       # Burun bölgesi azami normal ofseti (mm)
PROTECT_NOSE_LIPS = True     # burun/dudak profil siluetinden; fotometrik dokunmaz
SKIN_ERODE_PX: int = 3                # FACE_SKIN maskesi içe daraltma yarıçapı (px)
BLUR_SIGMA_FULL: float = 1.0          # Tam çözünürlükte karşılaştırma Gauss bulanıklığı (px)
BLUR_SIGMA_HALF: float = 0.7          # Yarı çözünürlükte karşılaştırma Gauss bulanıklığı (px)

# Kayıp ağırlıkları (aktif köşe / geçerli piksel ortalamalarına göre ölçekli)
W_GRAD: float = 2.0                   # Gradyan-alanı fotometrik kayıp ağırlığı (şekil gölgelemesini vurgular)
W_LMK: float = 0.006                  # Dengeli landmark çapa ağırlığı (fotometrik gölgelemeyi ezmez)
W_LAP: float = 2.0e5                  # Skaler D üzerinde güçlü uniform Laplacian düzgünlüğü
W_D_L2: float = 5.0e2                 # Ofset büyüklüğü L2 düzenlileştirmesi
W_ALB_TV: float = 6.0                 # Albedo birinci mertebe TV düzgünlüğü (gölge sızıntısını bastırır)
W_ALB_LAP: float = 500.0              # Albedo ikinci mertebe 2B Laplacian düzgünlüğü (yerel gölge loblarını siler)
W_ALB_PRIOR: float = 8.0              # Albedonun ağır bulanık izdüşüm ortalaması önseline bağlılığı
W_SH_REG: float = 1.0e-3              # Yüksek dereceli SH aydınlatma bileşenleri için hafif L2

# Güvenlik ve kabul eşikleri
MAX_LMK_RISE_PX: float = 0.2          # Fotometrik kabulde izin verilen azami landmark artışı (px)
MIN_PHOTO_IMPROVE: float = 0.02       # Fotometrik kabul için asgari kayıp iyileşmesi (%2: L_B ≤ L_A·0.98)
MIN_LMK_IMPROVE_PX: float = 0.3       # Landmark kabulü için asgari landmark iyileşmesi (px)
MAX_PHOTO_HARM_FOR_LMK: float = 0.01  # Landmark kabulünde izin verilen en fazla fotometrik artış (%1: L_B ≤ L_A·1.01)
MIN_VALID_PIXELS: int = 80            # Bir görünümün fotometrik kayba katılması için en az geçerli piksel

# 2. derece küresel harmonik sabitleri: sqrt(4*pi) * Y_lm (küre üzerinde birim RMS, B_0 = 1)
_SQRT3: float = math.sqrt(3.0)
_SQRT15: float = math.sqrt(15.0)
_HALF_SQRT5: float = 0.5 * math.sqrt(5.0)
_HALF_SQRT15: float = 0.5 * math.sqrt(15.0)

# MediaPipe 478 yüz noktası dışlama konturları (gözler, kaşlar, dudaklar)
_MP_EYE_CONTOURS: tuple[list[int], ...] = (
    [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7],
    [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249],
)
_MP_BROW_CONTOURS: tuple[list[int], ...] = (
    [70, 63, 105, 66, 107, 55, 65, 52, 53, 46],
    [300, 293, 334, 296, 336, 285, 295, 282, 283, 276],
)
_MP_LIP_CONTOUR: list[int] = [
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146,
]

# Cihaz bazında önbelleğe alınan nvdiffrast CUDA bağlamları
_CUDA_CTX_MAP: dict[int, Any] = {}


# ---------------------------------------------------------------- saf yardımcılar (CPU/GPU uyumlu)

def _safe_log(log: Callable[..., Any] | None, msg: str) -> None:
    if log is None:
        return
    try:
        log(msg)
    except Exception:
        pass


def _safe_normalize(x: torch.Tensor, dim: int = -1, eps: float = 1e-12) -> torch.Tensor:
    """Sıfır vektörde NaN gradyan üretmeyen güvenli birim normalizasyon."""
    denom = torch.sqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x / denom


def compute_vertex_normals(verts: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    """Üçgen yüzey alanlarıyla ağırlıklı köşe normalleri (V, 3), türevlenebilir ve sıfır-güvenli."""
    f = faces.long()
    v0 = verts[f[:, 0]]
    v1 = verts[f[:, 1]]
    v2 = verts[f[:, 2]]
    fn = torch.cross(v1 - v0, v2 - v0, dim=-1)
    vn = torch.zeros_like(verts)
    for k in range(3):
        vn.index_add_(0, f[:, k], fn)
    return _safe_normalize(vn, dim=-1, eps=1e-12)


def sh_basis(normals: torch.Tensor) -> torch.Tensor:
    """2. derece gerçek küresel harmonik taban fonksiyonları (..., 3) → (..., 9).

    Taban, birim küre üzerinde ortogonal ve birim RMS olacak biçimde ölçeklenmiştir:
      B_0 = 1 (saf ortam ışığı), B_1..3 = sqrt(3)*(y, z, x), B_4..8 = 2. derece terimler.
    """
    n = _safe_normalize(normals, dim=-1, eps=1e-12)
    x = n[..., 0]
    y = n[..., 1]
    z = n[..., 2]
    ones = torch.ones_like(x)
    return torch.stack(
        [
            ones,
            _SQRT3 * y,
            _SQRT3 * z,
            _SQRT3 * x,
            _SQRT15 * x * y,
            _SQRT15 * y * z,
            _HALF_SQRT5 * (3.0 * z * z - 1.0),
            _SQRT15 * x * z,
            _HALF_SQRT15 * (x * x - y * y),
        ],
        dim=-1,
    )


def sh_shading(
    normals: torch.Tensor,
    sh_coeffs: torch.Tensor,
    min_val: float = 0.05,
    max_val: float = 2.5,
) -> torch.Tensor:
    """2. derece SH katsayılarıyla (9, 3) RGB gölgeleme hesaplar → (..., 3)."""
    basis = sh_basis(normals)
    shade = torch.einsum("...b,bc->...c", basis, sh_coeffs)
    return shade.clamp(min=min_val, max=max_val)


def charbonnier_loss(diff: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    """Aykırılara dayanıklı pürüzsüz Charbonnier kaybı: sqrt(diff^2 + eps^2) - eps."""
    return torch.sqrt(diff * diff + eps * eps) - eps


def albedo_regularization_terms(
    albedo: torch.Tensor,
    albedo_prior: torch.Tensor,
    valid_uv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Düşük frekanslı albedo ızgarası (1, S, S, 3) için TV, 2B Laplacian ve önsel kayıplarını hesaplar.

    Albedonun yerel gölgeleme loblarını emmesini önlemek için hem birinci mertebe TV hem de
    ikinci mertebe 2B eğrilik (Laplacian) cezası uygular; geçersiz UV texel'leri maskelenir.
    """
    alb_eff = albedo.clamp(0.02, 0.98)

    # 1) Birinci mertebe TV düzgünlüğü (komşu texel sıçramalarını bastırır)
    if alb_eff.shape[2] >= 2:
        dx = alb_eff[:, :, 1:, :] - alb_eff[:, :, :-1, :]
        mx = valid_uv[:, :, 1:, :] * valid_uv[:, :, :-1, :]
        tv_x = (charbonnier_loss(dx).mean(dim=-1, keepdim=True) * mx).sum() / mx.sum().clamp(min=1.0)
    else:
        tv_x = torch.zeros((), device=albedo.device, dtype=albedo.dtype)

    if alb_eff.shape[1] >= 2:
        dy = alb_eff[:, 1:, :, :] - alb_eff[:, :-1, :, :]
        my = valid_uv[:, 1:, :, :] * valid_uv[:, :-1, :, :]
        tv_y = (charbonnier_loss(dy).mean(dim=-1, keepdim=True) * my).sum() / my.sum().clamp(min=1.0)
    else:
        tv_y = torch.zeros((), device=albedo.device, dtype=albedo.dtype)
    loss_tv = 0.5 * (tv_x + tv_y)

    # 2) İkinci mertebe 2B Laplacian (eğrilik): yerel gölge tepelerini/çukurlarını engeller
    if alb_eff.shape[1] >= 3 and alb_eff.shape[2] >= 3:
        dxx = alb_eff[:, :, 2:, :] - 2.0 * alb_eff[:, :, 1:-1, :] + alb_eff[:, :, :-2, :]
        dyy = alb_eff[:, 2:, :, :] - 2.0 * alb_eff[:, 1:-1, :, :] + alb_eff[:, :-2, :, :]
        mxx = valid_uv[:, :, 2:, :] * valid_uv[:, :, 1:-1, :] * valid_uv[:, :, :-2, :]
        myy = valid_uv[:, 2:, :, :] * valid_uv[:, 1:-1, :, :] * valid_uv[:, :-2, :]
        lap_x = ((dxx * dxx).mean(dim=-1, keepdim=True) * mxx).sum() / mxx.sum().clamp(min=1.0)
        lap_y = ((dyy * dyy).mean(dim=-1, keepdim=True) * myy).sum() / myy.sum().clamp(min=1.0)
        loss_lap = 0.5 * (lap_x + lap_y)
    else:
        loss_lap = torch.zeros((), device=albedo.device, dtype=albedo.dtype)

    # 3) Ağır bulanıklaştırılmış izdüşüm ortalaması önseline bağlılık
    loss_prior = (
        (((alb_eff - albedo_prior) ** 2).mean(dim=-1, keepdim=True) * valid_uv).sum()
        / valid_uv.sum().clamp(min=1.0)
    )
    return loss_tv, loss_lap, loss_prior


def split_stage_iters(iters: int) -> tuple[int, int]:
    """Toplam adım sayısını Aşama A (geometri sabit taban) ve Aşama B (ortak) olarak böler.

    Varsayılan 200 adımda 60 + 140 üretir; küçük adım sayılarında da her iki aşama en az 1 adım alır.
    """
    n = int(iters)
    if n <= 1:
        return 1, 1
    n_a = min(STAGE_A_MAX_ITERS, max(1, int(round(n * STAGE_A_FRAC))))
    n_a = min(n_a, n - 1)
    n_b = n - n_a
    return n_a, n_b


def decide_acceptance(
    loss_a: float,
    loss_b: float,
    lmk_err_before: float | None,
    lmk_err_after: float | None,
) -> tuple[bool, str]:
    """Aşama A (taban L_A) ve Aşama B (sonuç L_B) ölçümlerine göre kabul/red kararını verir.

    Kabul kuralları:
      1) "photometric": L_B ≤ L_A·(1 - 0.02) ve (landmark varsa) lmk_err_after ≤ lmk_err_before + 0.2 px.
      2) "landmark":    (landmark varsa) lmk_err_before - lmk_err_after ≥ 0.3 px ve L_B ≤ L_A·1.01.
    """
    if not (math.isfinite(loss_a) and math.isfinite(loss_b)) or loss_a <= 0.0:
        return False, "fotometrik kayıp sonlu değil veya geçersiz"

    has_lmk = lmk_err_before is not None and lmk_err_after is not None
    if has_lmk and not (math.isfinite(lmk_err_before) and math.isfinite(lmk_err_after)):
        return False, "landmark hatası sonlu değil"

    photo_ok = loss_b <= loss_a * (1.0 - MIN_PHOTO_IMPROVE) + 1e-12
    rel_improve = (loss_a - loss_b) / max(loss_a, 1e-9)

    if not has_lmk:
        if photo_ok:
            return True, "photometric"
        return False, (
            f"fotometrik iyileşme yetersiz "
            f"(L_A={loss_a:.4f} -> L_B={loss_b:.4f}, {rel_improve * 100.0:.1f}% < 2.0%)"
        )

    lmk_rise = float(lmk_err_after) - float(lmk_err_before)
    lmk_improve = -lmk_rise

    # Kural 1: fotometrik iyileşme >= %2 ve landmark artışı <= 0.2 px
    if photo_ok and lmk_rise <= MAX_LMK_RISE_PX + 1e-9:
        return True, "photometric"

    # Kural 2: landmark iyileşmesi >= 0.3 px ve fotometrik zarar yok (L_B <= L_A * 1.01)
    no_photo_harm = loss_b <= loss_a * (1.0 + MAX_PHOTO_HARM_FOR_LMK) + 1e-12
    if lmk_improve >= MIN_LMK_IMPROVE_PX - 1e-9 and no_photo_harm:
        return True, "landmark"

    if photo_ok:
        return False, (
            f"landmark hatası arttı "
            f"({lmk_err_before:.2f} -> {lmk_err_after:.2f} px, +{lmk_rise:.2f} > {MAX_LMK_RISE_PX:.1f})"
        )
    if lmk_improve >= MIN_LMK_IMPROVE_PX - 1e-9:
        harm_pct = (loss_b / max(loss_a, 1e-9) - 1.0) * 100.0
        return False, (
            f"landmark iyileşti (-{lmk_improve:.2f} px) ancak fotometrik kayıp arttı "
            f"(L_A={loss_a:.4f} -> L_B={loss_b:.4f}, +{harm_pct:.1f}% > 1.0%)"
        )
    return False, (
        f"fotometrik iyileşme yetersiz "
        f"(L_A={loss_a:.4f} -> L_B={loss_b:.4f}, {rel_improve * 100.0:.1f}% < 2.0%; "
        f"lmk {lmk_err_before:.2f} -> {lmk_err_after:.2f} px)"
    )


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
    """Tohum köşelerinden çizge komşuluk uzaklığı (max_hops değerinde kesilir)."""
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


def _inner_lips_indices(faces: np.ndarray, masks: dict[str, np.ndarray], nb: list[np.ndarray]) -> np.ndarray:
    """Dudak iç açıklığı sınır halkası (+1 adım dudak içi) veya açıkça verilmiş lips_inner/inner_mouth maskesi."""
    out: set[int] = set()
    for k in ("lips_inner", "inner_mouth"):
        if k in masks and len(masks[k]):
            out.update(int(i) for i in np.asarray(masks[k]).reshape(-1))
    lips = masks.get("lips")
    if lips is not None and len(lips) > 0 and faces is not None and len(faces) > 0:
        f = np.asarray(faces, dtype=np.int64)
        e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], axis=0)
        uniq, cnt = np.unique(np.sort(e, axis=1), axis=0, return_counts=True)
        b_edges = uniq[cnt == 1]
        if len(b_edges):
            b_verts = set(np.unique(b_edges).tolist())
            lip_set = set(int(i) for i in np.asarray(lips).reshape(-1))
            mouth_ring = b_verts & lip_set
            out.update(mouth_ring)
            for v in list(mouth_ring):
                if 0 <= v < len(nb):
                    for j in nb[v]:
                        if int(j) in lip_set:
                            out.add(int(j))
    return np.array(sorted(out), dtype=np.int64)


def compute_offset_weights(
    n_verts: int,
    faces: np.ndarray,
    masks: dict[str, np.ndarray] | None,
    falloff_hops: int = FALLOFF_HOPS,
    face_max_mm: float = FACE_MAX_OFFSET_MM,
    nose_max_mm: float = NOSE_MAX_OFFSET_MM,
) -> tuple[np.ndarray, np.ndarray]:
    """Fotometrik normal ofsetleri için köşe ağırlığı [0, 1] ve azami genlik (metre) hesaplar.

    Kapsam: face ∪ nose ∪ forehead eksi (göz küreleri, iç dudak).
    Sınır/boyun/kulak/saçlı deriye doğru falloff_hops (3–4 adım) boyunca smoothstep ile sıfıra iner.
    Azami ofset: yüz için face_max_mm (3 mm), burun için nose_max_mm (4 mm; sınırda 2 adımlı yumuşak geçiş).
    """
    masks = masks or {}
    nb = _neighbors(n_verts, faces)

    def _valid_idx(key: str) -> np.ndarray:
        arr = masks.get(key)
        if arr is None or len(arr) == 0:
            return np.zeros(0, dtype=np.int64)
        idx = np.asarray(arr, dtype=np.int64).reshape(-1)
        return idx[(idx >= 0) & (idx < n_verts)]

    include = np.zeros(n_verts, dtype=bool)
    has_inc_key = False
    for k in ("face", "nose", "forehead"):
        idx = _valid_idx(k)
        if len(idx):
            include[idx] = True
            has_inc_key = True
    if not has_inc_key:
        # Maske sözlüğü boşsa (ör. basit sentetik testler) tüm köşeleri aday kabul et
        include[:] = True

    eyeballs = np.zeros(n_verts, dtype=bool)
    for k in ("left_eyeball", "right_eyeball"):
        idx = _valid_idx(k)
        if len(idx):
            eyeballs[idx] = True

    lips_in = _inner_lips_indices(faces, masks, nb)
    lips_in = lips_in[(lips_in >= 0) & (lips_in < n_verts)]
    hard_excl = eyeballs.copy()
    if len(lips_in):
        hard_excl[lips_in] = True

    outer = ~include
    # Burun ve dudaklar: şekilleri profil siluetinden (daha güvenilir) gelir; gölgelemeden çıkarılan sinyal burun
    # sırtını çökertip dudakları öne itiyordu (Kişi 3'te ölçüldü) → fotometrik ofset burun/dudakta sıfır, yumuşak
    # geçişle (sınır mesafesi rampası) çevresine yayılır
    if PROTECT_NOSE_LIPS:
        for k in ("nose", "lips"):
            idx = _valid_idx(k)
            if len(idx):
                outer[idx] = True
    for k in ("boundary", "neck", "left_ear", "right_ear", "scalp"):
        idx = _valid_idx(k)
        if len(idx):
            outer[idx] = True
    # Göz küreleri ayrı bileşendir; dış sınır mesafesini etkilemesin
    outer[eyeballs] = False

    active = include & ~hard_excl & ~outer
    if not active.any():
        return np.zeros(n_verts, dtype=np.float32), np.full(n_verts, face_max_mm / 1000.0, dtype=np.float32)

    if outer.any() and falloff_hops > 0:
        hops = _hops_from(n_verts, nb, np.nonzero(outer)[0], falloff_hops)
        t = np.clip(hops / float(falloff_hops), 0.0, 1.0)
        ramp = (t * t * (3.0 - 2.0 * t)).astype(np.float32)
    else:
        ramp = np.ones(n_verts, dtype=np.float32)

    if len(lips_in):
        lh = _hops_from(n_verts, nb, lips_in, 2)
        lt = np.clip(lh / 2.0, 0.0, 1.0)
        ramp = np.minimum(ramp, (lt * lt * (3.0 - 2.0 * lt)).astype(np.float32))

    weights = np.where(active, ramp, 0.0).astype(np.float32)

    # Azami ofset: yüz 3 mm, burun 4 mm (2 komşuluk adımlı yumuşak geçişle basamaksız)
    face_m = max(float(face_max_mm), 0.0) / 1000.0
    nose_m = max(float(nose_max_mm), face_m * 1000.0) / 1000.0
    nose_idx = _valid_idx("nose")
    if len(nose_idx) and nose_m > face_m:
        nh = _hops_from(n_verts, nb, nose_idx, 2)
        nt = np.clip(1.0 - nh / 2.0, 0.0, 1.0)
        ns = (nt * nt * (3.0 - 2.0 * nt)).astype(np.float32)
        max_offset_m = (face_m + (nose_m - face_m) * ns).astype(np.float32)
    else:
        max_offset_m = np.full(n_verts, face_m, dtype=np.float32)

    return weights, max_offset_m


def clamp_normal_offsets(
    d_raw: torch.Tensor,
    weights: torch.Tensor,
    max_offset_m: torch.Tensor | float,
) -> torch.Tensor:
    """Skaler normal ofsetlerini tanh ile [-max_offset_m, +max_offset_m] aralığına yumuşakça sıkıştırır."""
    max_m = torch.as_tensor(max_offset_m, device=d_raw.device, dtype=d_raw.dtype)
    safe_m = max_m.clamp(min=1e-9)
    clamped = weights * max_m * torch.tanh(d_raw / safe_m)
    return torch.where(max_m > 0.0, clamped, torch.zeros_like(d_raw))


def apply_normal_offsets(
    verts: torch.Tensor,
    normals: torch.Tensor,
    d_raw: torch.Tensor,
    weights: torch.Tensor,
    max_offset_m: torch.Tensor | float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tanh-sıkıştırılmış skaler ofsetleri taban köşe normalleri boyunca uygular → (verts_new, d_clamped)."""
    d = clamp_normal_offsets(d_raw, weights, max_offset_m)
    return verts + d[:, None] * normals, d


def project_to_clip(
    verts: torch.Tensor,
    R: torch.Tensor,
    t: torch.Tensor,
    f: float,
    cx: float,
    cy: float,
    H: int,
    W: int,
    near: float = 0.02,
    far: float = 10.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FLAME köşelerini nvdiffrast clip uzayına taşır (texture._raster_depth kuralıyla birebir aynı).

    Piksel merkezi i ↔ NDC 2(i+0.5)/W − 1, satır 0 ↔ NDC y = −1.
    Dönüş: (clip (1, V, 4) float32 contiguous, z (V,) float32).
    """
    Xc = verts @ R.T + t
    z = Xc[:, 2].clamp(min=1e-3)
    u = f * Xc[:, 0] / z + cx
    v = f * Xc[:, 1] / z + cy
    xn = 2.0 * (u + 0.5) / float(W) - 1.0
    yn = 2.0 * (v + 0.5) / float(H) - 1.0
    zc = z * (far + near) / (far - near) - 2.0 * far * near / (far - near)
    clip = torch.stack([xn * z, yn * z, zc, z], dim=-1)[None].contiguous()
    return clip, z


def _build_edge_index(n_verts: int, faces: np.ndarray, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Uniform Laplacian için yönlü kenar çiftleri ve 1/derece vektörü üretir."""
    f = np.asarray(faces, dtype=np.int64)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], axis=0)
    e = np.unique(np.sort(e, axis=1), axis=0)
    e = e[e[:, 0] != e[:, 1]]
    ei = np.concatenate([e[:, 0], e[:, 1]])
    ej = np.concatenate([e[:, 1], e[:, 0]])
    deg = np.bincount(ei, minlength=n_verts).astype(np.float32)
    inv_deg = np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0).astype(np.float32)
    has_nb = (deg > 0).astype(np.float32)
    return (
        torch.as_tensor(ei, dtype=torch.long, device=device),
        torch.as_tensor(ej, dtype=torch.long, device=device),
        torch.as_tensor(inv_deg, dtype=torch.float32, device=device),
        torch.as_tensor(has_nb, dtype=torch.float32, device=device),
    )


def laplacian_residual(
    d: torch.Tensor,
    edge_i: torch.Tensor,
    edge_j: torch.Tensor,
    inv_deg: torch.Tensor,
    has_nb: torch.Tensor,
) -> torch.Tensor:
    """Skaler alan d (V,) üzerinde uniform Laplacian artığı: (d - komşu_ortalaması) * has_nb."""
    nb_sum = torch.zeros_like(d)
    nb_sum.index_add_(0, edge_i, d[edge_j])
    return (d - nb_sum * inv_deg) * has_nb


def _gauss_blur_2d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """x (B, C, H, W) → ayrılabilir Gauss bulanıklığı (yansıtmalı kenar)."""
    if sigma <= 1e-4:
        return x
    H, W = int(x.shape[-2]), int(x.shape[-1])
    if H <= 2 or W <= 2:
        return x
    r = min(max(int(round(3.0 * sigma)), 1), min(H, W) - 1)
    coords = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    k = k / k.sum()
    c = x.shape[1]
    y = F.pad(x, (r, r, 0, 0), mode="reflect")
    y = F.conv2d(y, k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    y = F.pad(y, (0, 0, r, r), mode="reflect")
    y = F.conv2d(y, k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)
    return y


def _round_res8(h: int, w: int, scale: float = 1.0, max_long: int = MAX_LONG_SIDE) -> tuple[int, int]:
    """nvdiffrast RasterizeCudaContext gereği 8'in katı render çözünürlüğü üretir."""
    long_side = max(h, w, 1)
    s = min(float(scale), float(max_long) / float(long_side))
    hr = max(16, int(round(h * s / 8.0)) * 8)
    wr = max(16, int(round(w * s / 8.0)) * 8)
    while max(hr, wr) > max_long and max(hr, wr) > 16:
        if hr >= wr:
            hr = max(16, hr - 8)
        else:
            wr = max(16, wr - 8)
    return hr, wr


def build_view_skin_mask(view: Any, H: int, W: int, erode_px: int = SKIN_ERODE_PX) -> np.ndarray:
    """Görünüm için fotometrik geçerlilik maskesi (H, W) float32 ∈ {0, 1}.

    (seg == FACE_SKIN, erode_px kadar daraltılmış) ∩ (MediaPipe göz/kaş/dudak çokgenleri hariç).
    Segmentasyon yoksa yalnız landmark görünümleri için 1 döner (render kapsamı ve mesh dışlaması yine uygulanır).
    """
    seg = getattr(view, "seg", None)
    if seg is None:
        edge = getattr(view, "edge", None)
        if edge is not None:
            seg = getattr(edge, "mask", None)

    if seg is not None:
        seg_u8 = np.asarray(seg, dtype=np.uint8)
        if seg_u8.shape[:2] != (H, W):
            seg_u8 = cv2.resize(seg_u8, (W, H), interpolation=cv2.INTER_NEAREST)
        skin = (seg_u8 == FACE_SKIN).astype(np.uint8)
        if erode_px > 0 and skin.any():
            k = 2 * int(erode_px) + 1
            ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            skin = cv2.erode(skin, ker)
    else:
        skin = np.ones((H, W), dtype=np.uint8)

    # MediaPipe 478 noktası varsa göz, kaş ve dudak bölgelerini dışla
    lmk = getattr(view, "lmk", None)
    if lmk is not None:
        lmk_arr = np.asarray(lmk, dtype=np.float32)
        if lmk_arr.ndim == 2 and lmk_arr.shape[0] >= 468 and lmk_arr.shape[1] >= 2:
            excl = np.zeros((H, W), dtype=np.uint8)
            for contour in (*_MP_EYE_CONTOURS, *_MP_BROW_CONTOURS, _MP_LIP_CONTOUR):
                pts = lmk_arr[contour, :2]
                if not np.isfinite(pts).all():
                    continue
                # Dejenere/sıfır test landmark'larını atla
                if float(np.ptp(pts[:, 0])) < 2.0 and float(np.ptp(pts[:, 1])) < 2.0:
                    continue
                poly = np.round(pts).astype(np.int32)
                cv2.fillPoly(excl, [poly], 255)
            if excl.any():
                # Kirpik, kaş kenarı ve dudak sınırını temizlemek için hafif genişletme
                rad = max(2, int(round(3.0 * max(H, W) / 1024.0)))
                ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))
                excl = cv2.dilate(excl, ker)
                skin[excl > 0] = 0

    return skin.astype(np.float32)


def _image_to_float_chw(image: np.ndarray, device: torch.device) -> torch.Tensor:
    """RGB görüntüyü (1, 3, H, W) float32 [0, 1] tensörüne çevirir."""
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    elif arr.shape[2] > 3:
        arr = arr[..., :3]
    if arr.dtype.kind == "f":
        img_f = arr.astype(np.float32)
        if img_f.size and float(np.nanmax(img_f)) > 1.5:
            img_f = img_f / 255.0
    else:
        img_f = arr.astype(np.float32) / 255.0
    img_f = np.clip(np.ascontiguousarray(img_f), 0.0, 1.0)
    return torch.as_tensor(img_f, dtype=torch.float32, device=device).permute(2, 0, 1)[None].contiguous()


def _select_views(views: list, cameras: dict) -> list[tuple[Any, dict, float, bool]]:
    """Fotometrik iyileştirme için uygun görünümleri seçer ve önceliklendirir.

    Dönüş listesi elemanları: (view, cam_dict, photo_weight, has_lmk).
    """
    selected: list[tuple[int, float, Any, dict, float, bool]] = []
    priority_slots = {"front": 0, "right45": 1, "left45": 1, "bottom": 2, "right90": 3, "left90": 3}

    for v in views or []:
        slot = getattr(v, "slot", None)
        if not slot or slot not in cameras:
            continue
        cam = cameras[slot]
        if not isinstance(cam, dict) or not all(k in cam for k in ("R", "t", "f", "cx", "cy")):
            continue
        img = getattr(v, "image", None)
        if img is None or not isinstance(img, np.ndarray) or img.ndim < 2 or img.size == 0:
            continue
        H, W = img.shape[:2]
        if H < 16 or W < 16:
            continue

        lmk = getattr(v, "lmk", None)
        has_lmk = lmk is not None and np.asarray(lmk).ndim == 2 and len(lmk) > 0
        seg = getattr(v, "seg", None)
        if seg is None:
            edge = getattr(v, "edge", None)
            if edge is not None:
                seg = getattr(edge, "mask", None)
        has_seg = seg is not None and np.asarray(seg).ndim == 2

        # Landmark'lı görünümler birincil; profil görünümleri yalnız segmentasyon maskesi varsa katılır
        if not has_lmk and not has_seg:
            continue

        base_w = float(getattr(v, "weight", 1.0))
        if not math.isfinite(base_w) or base_w <= 0.0:
            base_w = 1.0
        # Profil görünümlerinin (right90/left90 veya landmark'sız profil) poz belirsizliği daha yüksek → daima 0.5×
        is_profile = (slot in PROFILE_SLOTS) or (not has_lmk)
        photo_w = (PROFILE_VIEW_WEIGHT_SCALE * base_w) if is_profile else base_w
        prio = priority_slots.get(slot, 4 if has_lmk else 5)
        selected.append((prio, -photo_w, v, cam, photo_w, has_lmk))

    selected.sort(key=lambda item: (item[0], item[1]))
    selected = selected[:MAX_VIEWS]
    return [(v, cam, pw, has_lmk) for _, _, v, cam, pw, has_lmk in selected]


def _get_cuda_ctx(dev: torch.device):
    """nvdiffrast RasterizeCudaContext'i cihaz başına bir kez oluşturup önbellekler."""
    import nvdiffrast.torch as dr

    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    ctx = _CUDA_CTX_MAP.get(idx)
    if ctx is None:
        try:
            ctx = dr.RasterizeCudaContext(device=dev)
        except TypeError:
            ctx = dr.RasterizeCudaContext()
        _CUDA_CTX_MAP[idx] = ctx
    return ctx


@dataclass
class _PreparedView:
    slot: str
    H: int
    W: int
    R: torch.Tensor
    t: torch.Tensor
    f: float
    cx: float
    cy: float
    weight: float
    has_lmk: bool
    # Tam ve yarı çözünürlük hedef görüntü (1, 3, Hr, Wr) ve cilt maskesi (1, 1, Hr, Wr)
    full_res: tuple[int, int]
    half_res: tuple[int, int]
    img_full: torch.Tensor
    img_half: torch.Tensor
    tgt_blur_full: torch.Tensor
    tgt_blur_half: torch.Tensor
    mask_full: torch.Tensor
    mask_half: torch.Tensor
    person_mask_full: torch.Tensor  # Albedo başlangıcı için kişi maskesi (1, 1, H, W)


def _init_albedo_uv(
    ctx: Any,
    V0: torch.Tensor,
    N0: torch.Tensor,
    tri_pos: torch.Tensor,
    vt_t: torch.Tensor,
    tri_uv: torch.Tensor,
    prep_views: list[_PreparedView],
    size: int = ALBEDO_SIZE,
    init_res: int = ALBEDO_INIT_RES,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fotoğrafların ağır bulanıklaştırılmış izdüşüm ortalamasıyla (1, S, S, 3) düşük frekanslı albedo üretir.

    Küçük üçgenlerin (burun ucu/kanat) kaybolmaması için önce init_res (128×128) ızgarasında cilt-ağırlıklı
    izdüşüm ortalaması toplanır, ardından geniş Gauss bulanıklığıyla (sigma=24) yerel gölgeler tamamen silinir
    ve hedef çok düşük frekanslı ızgaraya (32×32) alan-ortalamasıyla küçültülür.
    Dönüş: (albedo_init (1, S, S, 3), valid_uv (1, S, S, 1) float32).
    """
    import nvdiffrast.torch as dr

    dev = V0.device
    hi = max(int(init_res), int(size))
    # UV üçgenlerini ara çözünürlüğe (hi×hi) rasterize et
    u_ndc = 2.0 * vt_t[:, 0] - 1.0
    v_ndc = 2.0 * vt_t[:, 1] - 1.0
    zeros = torch.zeros_like(u_ndc)
    ones = torch.ones_like(u_ndc)
    clip_uv = torch.stack([u_ndc, v_ndc, zeros, ones], dim=-1)[None].contiguous()
    rast_uv, _ = dr.rasterize(ctx, clip_uv, tri_uv, resolution=[hi, hi])
    valid_uv_hi = rast_uv[0, ..., 3] > 0  # (hi, hi)

    if not valid_uv_hi.any():
        fallback = torch.tensor([0.65, 0.50, 0.42], device=dev, dtype=torch.float32).view(1, 1, 1, 3)
        return fallback.expand(1, size, size, 3).contiguous(), torch.ones(1, size, size, 1, device=dev)

    P_uv, _ = dr.interpolate(V0[None].contiguous(), rast_uv, tri_pos)
    N_uv, _ = dr.interpolate(N0[None].contiguous(), rast_uv, tri_pos)
    P_v = P_uv[0][valid_uv_hi]                         # (T, 3)
    N_v = _safe_normalize(N_uv[0][valid_uv_hi], dim=-1)  # (T, 3)

    col_sum = torch.zeros_like(P_v)
    w_sum = torch.zeros(P_v.shape[0], device=dev, dtype=torch.float32)
    skin_w_sum = torch.zeros(P_v.shape[0], device=dev, dtype=torch.float32)

    for vd in prep_views:
        Hr, Wr = vd.half_res
        clip_v, z_v = project_to_clip(V0, vd.R, vd.t, vd.f, vd.cx, vd.cy, vd.H, vd.W)
        rast_v, _ = dr.rasterize(ctx, clip_v, tri_pos, resolution=[Hr, Wr])
        zmap, _ = dr.interpolate(z_v[None, :, None].contiguous(), rast_v, tri_pos)
        zbuf = zmap[0, ..., 0]
        cover_v = rast_v[0, ..., 3] > 0

        Xc = P_v @ vd.R.T + vd.t
        z = Xc[:, 2].clamp(min=1e-3)
        u = vd.f * Xc[:, 0] / z + vd.cx
        v = vd.f * Xc[:, 1] / z + vd.cy
        n_cam = N_v @ vd.R.T
        to_cam = _safe_normalize(-Xc, dim=-1)
        cos = (n_cam * to_cam).sum(dim=-1)

        gx = 2.0 * (u + 0.5) / float(vd.W) - 1.0
        gy = 2.0 * (v + 0.5) / float(vd.H) - 1.0
        in_bounds = (gx >= -0.995) & (gx <= 0.995) & (gy >= -0.995) & (gy <= 0.995) & (cos > 0.15)

        grid = torch.stack([gx, gy], dim=-1).view(1, 1, -1, 2)
        z_samp = F.grid_sample(zbuf[None, None], grid, mode="nearest", padding_mode="border", align_corners=False)[0, 0, 0]
        c_samp = F.grid_sample(cover_v.float()[None, None], grid, mode="nearest", padding_mode="zeros", align_corners=False)[0, 0, 0] > 0.5
        s_samp = F.grid_sample(vd.mask_full, grid, mode="nearest", padding_mode="zeros", align_corners=False)[0, 0, 0]
        p_samp = F.grid_sample(vd.person_mask_full, grid, mode="nearest", padding_mode="zeros", align_corners=False)[0, 0, 0]
        rgb_samp = F.grid_sample(vd.img_full, grid, mode="bilinear", padding_mode="border", align_corners=False)[0, :, 0].T  # (T, 3)

        vis = in_bounds & c_samp & (z <= z_samp + 0.004)
        # Cilt pikselleri birincil; saç/kaş/göz karanlığı ağır bulanıklıkta ten rengini bozmasın
        is_skin = s_samp > 0.5
        region_w = torch.where(is_skin, torch.ones_like(s_samp), 0.05 * p_samp)
        geom_w = (cos.clamp(min=0.0) ** 2) * vis.float() * vd.weight
        w = geom_w * region_w
        col_sum = col_sum + rgb_samp * w[:, None]
        w_sum = w_sum + w
        skin_w_sum = skin_w_sum + geom_w * is_skin.float()

    skin_seen = skin_w_sum > 1e-6
    seen = w_sum > 1e-6
    if skin_seen.any():
        med_rgb = col_sum[skin_seen] / w_sum[skin_seen, None]
        median_skin = torch.median(med_rgb, dim=0).values.clamp(0.08, 0.92)
    elif seen.any():
        seen_rgb = col_sum[seen] / w_sum[seen, None]
        median_skin = torch.median(seen_rgb, dim=0).values.clamp(0.08, 0.92)
    else:
        median_skin = torch.tensor([0.65, 0.50, 0.42], device=dev, dtype=torch.float32)

    alb_grid = median_skin.view(1, 1, 3).expand(hi, hi, 3).clone()
    seen_grid = torch.zeros((hi, hi), device=dev, dtype=torch.float32)
    if seen.any():
        ys, xs = torch.nonzero(valid_uv_hi, as_tuple=True)
        ys_s, xs_s = ys[seen], xs[seen]
        alb_grid[ys_s, xs_s] = col_sum[seen] / w_sum[seen, None]
        # Cilt texel'leri bulanıklaştırma ortalamasında tam, cilt dışı bölgeler düşük ağırlık taşır
        seen_grid[ys_s, xs_s] = torch.where(skin_seen[seen], torch.ones_like(w_sum[seen]), torch.full_like(w_sum[seen], 0.1))

    # Ağır normalize Gauss bulanıklığı: tüm yerel gölgeleme/burun vurgusu silinir, yalnız kaba ten tonu kalır
    alb_chw = alb_grid.permute(2, 0, 1)[None].contiguous()  # (1, 3, hi, hi)
    sg_chw = seen_grid[None, None].contiguous()             # (1, 1, hi, hi)
    sigma_hi = ALBEDO_INIT_BLUR_SIGMA * (float(hi) / float(ALBEDO_INIT_RES))
    num = _gauss_blur_2d(alb_chw * sg_chw, sigma_hi)
    den = _gauss_blur_2d(sg_chw, sigma_hi)
    med_chw = median_skin.view(1, 3, 1, 1)
    alb_smooth_hi = torch.where(den > 1e-4, num / den.clamp(min=1e-4), med_chw).clamp(0.05, 0.95)

    # Hedef çok düşük frekanslı ızgaraya (32×32) alan-ortalamasıyla küçült (dr.texture texel merkezleriyle tam hizalı)
    if hi != size:
        alb_low_chw = F.interpolate(alb_smooth_hi, size=(size, size), mode="area").clamp(0.05, 0.95)
        valid_low_chw = (
            F.interpolate(valid_uv_hi.float()[None, None], size=(size, size), mode="area") > 0.05
        ).float()
    else:
        alb_low_chw = alb_smooth_hi
        valid_low_chw = valid_uv_hi.float()[None, None]

    albedo_init = alb_low_chw.permute(0, 2, 3, 1).contiguous()    # (1, S, S, 3)
    valid_uv_f = valid_low_chw.permute(0, 2, 3, 1).contiguous()   # (1, S, S, 1)
    return albedo_init, valid_uv_f


def _render_view_photo_loss(
    ctx: Any,
    verts: torch.Tensor,
    vn: torch.Tensor,
    tri_pos: torch.Tensor,
    vt_t: torch.Tensor,
    tri_uv: torch.Tensor,
    excl_attr: torch.Tensor,
    albedo: torch.Tensor,
    sh_k: torch.Tensor,
    vd: _PreparedView,
    full_res: bool,
) -> torch.Tensor | None:
    """Tek görünüm için nvdiffrast gölgeli render + bulanık ve gradyan-alanı Charbonnier kaybı."""
    import nvdiffrast.torch as dr

    Hr, Wr = vd.full_res if full_res else vd.half_res
    tgt_img = vd.img_full if full_res else vd.img_half
    tgt_blur = vd.tgt_blur_full if full_res else vd.tgt_blur_half
    skin_mask = vd.mask_full if full_res else vd.mask_half
    blur_sigma = BLUR_SIGMA_FULL if full_res else BLUR_SIGMA_HALF

    clip, _ = project_to_clip(verts, vd.R, vd.t, vd.f, vd.cx, vd.cy, vd.H, vd.W)
    rast, _ = dr.rasterize(ctx, clip, tri_pos, resolution=[Hr, Wr])
    cover = rast[0, ..., 3] > 0  # (Hr, Wr)
    if not cover.any():
        return None

    # UV + normal + dışlama maskesi interpolasyonu
    uv_pix, _ = dr.interpolate(vt_t[None].contiguous(), rast, tri_uv)
    n_pix, _ = dr.interpolate(vn[None].contiguous(), rast, tri_pos)

    # Arka plan piksellerinde sıfır normal yerine güvenli birim vektör kullan (NaN gradyan önleme)
    dummy_n = torch.zeros_like(n_pix)
    dummy_n[..., 2] = 1.0
    n_safe = torch.where(cover[None, ..., None], n_pix, dummy_n)
    n_unit = _safe_normalize(n_safe, dim=-1, eps=1e-12)

    albedo_pix = dr.texture(albedo, uv_pix.contiguous(), filter_mode="linear", boundary_mode="clamp")
    shading = sh_shading(n_unit, sh_k)
    shaded = (albedo_pix * shading).clamp(0.0, 1.5)

    # Arka planı hedef görüntüyle doldurup dr.antialias uygula: dış kenarda siyah hale oluşmaz,
    # iç örtülme kenarlarında (burun sırtı/kanat) tam siluet gradyanı akar
    tgt_hwc = tgt_img.permute(0, 2, 3, 1)
    rgb_raw = torch.where(cover[None, ..., None], shaded, tgt_hwc).contiguous()
    rgb_aa = dr.antialias(rgb_raw, rast, clip, tri_pos)
    pred_chw = rgb_aa.permute(0, 3, 1, 2).contiguous()  # (1, 3, Hr, Wr)

    # Geçerli piksel maskesi (gradyansız): kapsama ∩ cilt maskesi ∩ göz/dudak hariç ∩ yatık açı süzgeci
    with torch.no_grad():
        excl_pix, _ = dr.interpolate(excl_attr, rast, tri_pos)
        not_excl = (excl_pix[0, ..., 0] < 0.1).float()
        # Kameraya çok yatık pikselleri yumuşakça süz (gürültülü kenar gradyanlarını önler)
        n_cam = torch.einsum("ij,hwj->hwi", vd.R, n_unit[0].detach())
        cos_v = (-n_cam[..., 2]).clamp(min=0.0)
        graze_w = ((cos_v - 0.10) / 0.15).clamp(0.0, 1.0)
        valid_m = (cover.float() * not_excl * graze_w)[None, None] * skin_mask  # (1, 1, Hr, Wr)

    n_valid = float(valid_m.sum())
    if n_valid < MIN_VALID_PIXELS * (1.0 if full_res else 0.25):
        return None

    pred_blur = _gauss_blur_2d(pred_chw, blur_sigma)
    diff_rgb = charbonnier_loss(pred_blur - tgt_blur).mean(dim=1, keepdim=True)
    loss_rgb = (diff_rgb * valid_m).sum() / valid_m.sum().clamp(min=1.0)

    # Gradyan-alanı kaybı (sonlu farklar): yüzey eğriliğini ve gölgeleme değişimini vurgular
    px_diff = pred_blur[..., :, 1:] - pred_blur[..., :, :-1]
    tx_diff = tgt_blur[..., :, 1:] - tgt_blur[..., :, :-1]
    mx = valid_m[..., :, 1:] * valid_m[..., :, :-1]

    py_diff = pred_blur[..., 1:, :] - pred_blur[..., :-1, :]
    ty_diff = tgt_blur[..., 1:, :] - tgt_blur[..., :-1, :]
    my = valid_m[..., 1:, :] * valid_m[..., :-1, :]

    loss_gx = (charbonnier_loss(px_diff - tx_diff).mean(dim=1, keepdim=True) * mx).sum() / mx.sum().clamp(min=1.0)
    loss_gy = (charbonnier_loss(py_diff - ty_diff).mean(dim=1, keepdim=True) * my).sum() / my.sum().clamp(min=1.0)
    loss_grad = 0.5 * (loss_gx + loss_gy)

    return loss_rgb + W_GRAD * loss_grad


# ---------------------------------------------------------------- ana giriş noktası

def refine_photometric(
    verts: np.ndarray,
    faces: np.ndarray,
    uv,
    views: list,
    cameras: dict,
    masks: dict,
    emb,
    device,
    iters: int = 200,
    log=print,
) -> tuple[np.ndarray, dict]:
    """Çok-görüşlü fotometrik geometri iyileştirmesi (analysis-by-synthesis).

    Hata, CUDA/nvdiffrast eksikliği veya güvenlik eşiği ihlali durumunda girdi köşelerini
    hiç değiştirmeden (ok=False) geri döner; asla istisna fırlatmaz.
    """
    t0 = time.time()
    info: dict[str, Any] = {
        "ok": False,
        "reason": "",
        "seconds": 0.0,
        "iters": int(iters) if isinstance(iters, (int, np.integer)) else 0,
        "stage_a_iters": 0,
        "stage_b_iters": 0,
        "views_used": 0,
        "L_A": None,
        "L_B": None,
        "photo_loss_before": None,
        "photo_loss_after": None,
        "lmk_err_before": None,
        "lmk_err_after": None,
        "max_offset_mm": 0.0,
        "mean_abs_offset_mm": 0.0,
    }

    # Girdinin kopyasını sakla: hata/geri dönüşte çağırıcının dizisi asla değişmez
    try:
        verts_in = np.asarray(verts, dtype=np.float32).copy()
    except Exception as e:
        info["reason"] = f"geçersiz verts girdisi: {e!r}"[:200]
        info["seconds"] = round(time.time() - t0, 3)
        _safe_log(log, f"photometric atlandı: {info['reason']}")
        return verts, info

    def _fail(reason: str) -> tuple[np.ndarray, dict]:
        info["ok"] = False
        info["reason"] = reason[:200]
        info["max_offset_mm"] = 0.0
        info["mean_abs_offset_mm"] = 0.0
        info["seconds"] = round(time.time() - t0, 3)
        _safe_log(log, f"photometric geri alındı: {info['reason']}")
        return verts_in.copy(), info

    try:
        # 1) Temel girdi doğrulama
        if verts_in.ndim != 2 or verts_in.shape[1] != 3 or len(verts_in) < 4:
            return _fail("verts şekli (V,3) değil veya yetersiz")
        if not np.isfinite(verts_in).all():
            return _fail("girdi verts içinde NaN/Inf var")

        faces_np = np.asarray(faces, dtype=np.int64)
        if faces_np.ndim != 2 or faces_np.shape[1] != 3 or len(faces_np) == 0:
            return _fail("geçersiz faces dizisi")
        if int(faces_np.min()) < 0 or int(faces_np.max()) >= len(verts_in):
            return _fail("faces indeksleri sınır dışında")

        if uv is None or getattr(uv, "vt", None) is None or getattr(uv, "ft", None) is None:
            return _fail("UV haritası eksik")
        vt_np = np.asarray(uv.vt, dtype=np.float32)
        ft_np = np.asarray(uv.ft, dtype=np.int64)
        if vt_np.ndim != 2 or vt_np.shape[1] < 2 or ft_np.shape != faces_np.shape:
            return _fail("UV haritası yüzlerle uyumsuz")
        if not np.isfinite(vt_np[:, :2]).all() or int(ft_np.min()) < 0 or int(ft_np.max()) >= len(vt_np):
            return _fail("UV verisi geçersiz veya sınır dışında")

        n_iters = int(iters)
        if n_iters <= 0:
            return _fail("iters <= 0")

        # 2) Kullanılabilir görünümleri seç (CPU'da da tutarlı hata mesajı verir)
        if not isinstance(cameras, dict) or not cameras:
            return _fail("kamera sözlüğü boş")
        chosen = _select_views(views, cameras)
        if not chosen:
            return _fail("kullanılabilir görünüm yok")

        # 3) CUDA ve nvdiffrast kontrolü
        dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if dev.type != "cuda" or not torch.cuda.is_available():
            return _fail("CUDA kullanılamıyor")
        try:
            ctx = _get_cuda_ctx(dev)
        except Exception as e:
            return _fail(f"nvdiffrast kullanılamıyor: {e!r}")

        n_verts = len(verts_in)
        weights_np, max_m_np = compute_offset_weights(
            n_verts, faces_np, masks or {},
            falloff_hops=FALLOFF_HOPS,
            face_max_mm=FACE_MAX_OFFSET_MM,
            nose_max_mm=NOSE_MAX_OFFSET_MM,
        )
        active_np = weights_np > 0.05
        if not active_np.any():
            return _fail("aktif yüz ofset köşesi yok")

        # 4) Tensör hazırlığı
        V0 = torch.as_tensor(verts_in, dtype=torch.float32, device=dev)
        faces_t = torch.as_tensor(faces_np, dtype=torch.long, device=dev)
        tri_pos = torch.as_tensor(faces_np, dtype=torch.int32, device=dev).contiguous()
        vt_t = torch.as_tensor(np.clip(vt_np[:, :2], 0.0, 1.0), dtype=torch.float32, device=dev).contiguous()
        tri_uv = torch.as_tensor(ft_np, dtype=torch.int32, device=dev).contiguous()
        N0 = compute_vertex_normals(V0, faces_t).detach()

        w_t = torch.as_tensor(weights_np, dtype=torch.float32, device=dev)
        max_m_t = torch.as_tensor(max_m_np, dtype=torch.float32, device=dev)
        active_t = torch.as_tensor(active_np, dtype=torch.bool, device=dev)
        edge_i, edge_j, inv_deg, has_nb = _build_edge_index(n_verts, faces_np, dev)

        # Mesh bazlı göz/göz küresi/dudak dışlama özniteliği (profil görünümlerini de korur)
        excl_np = np.zeros(n_verts, dtype=np.float32)
        if masks:
            for k in ("left_eye_region", "right_eye_region", "eye_region", "left_eyeball", "right_eyeball", "lips"):
                if k in masks and len(masks[k]):
                    idx = np.asarray(masks[k], dtype=np.int64).reshape(-1)
                    idx = idx[(idx >= 0) & (idx < n_verts)]
                    excl_np[idx] = 1.0
        excl_attr = torch.as_tensor(excl_np, dtype=torch.float32, device=dev).view(1, n_verts, 1).contiguous()

        # 5) Görünümleri tam ve yarı çözünürlükte önbelleğe hazırla
        prep_views: list[_PreparedView] = []
        lm_records: list[tuple[torch.Tensor, torch.Tensor, float, float, float, np.ndarray]] = []

        for v, cam, pw, has_lmk in chosen:
            H, W = v.image.shape[:2]
            full_res = _round_res8(H, W, scale=1.0, max_long=MAX_LONG_SIDE)
            half_res = _round_res8(H, W, scale=0.5, max_long=MAX_LONG_SIDE // 2)

            img_orig = _image_to_float_chw(v.image, dev)
            img_full = img_orig if full_res == (H, W) else F.interpolate(img_orig, size=full_res, mode="area")
            img_half = F.interpolate(img_orig, size=half_res, mode="area")

            skin_np = build_view_skin_mask(v, H, W, erode_px=SKIN_ERODE_PX)
            skin_t = torch.as_tensor(skin_np, dtype=torch.float32, device=dev)[None, None]
            mask_full = skin_t if full_res == (H, W) else (F.interpolate(skin_t, size=full_res, mode="area") > 0.99).float()
            mask_half = (F.interpolate(skin_t, size=half_res, mode="area") > 0.99).float()

            # Albedo başlangıcı için kişi maskesi (arka plan ve kıyafet hariç)
            seg_v = getattr(v, "seg", None)
            if seg_v is None and getattr(v, "edge", None) is not None:
                seg_v = getattr(v.edge, "mask", None)
            if seg_v is not None:
                seg_u8 = np.asarray(seg_v, dtype=np.uint8)
                if seg_u8.shape[:2] != (H, W):
                    seg_u8 = cv2.resize(seg_u8, (W, H), interpolation=cv2.INTER_NEAREST)
                pm_np = ((seg_u8 != BG) & (seg_u8 != CLOTHES)).astype(np.float32)
            else:
                pm_np = np.ones((H, W), dtype=np.float32)
            person_mask_full = torch.as_tensor(pm_np, dtype=torch.float32, device=dev)[None, None]

            R_t = torch.as_tensor(cam["R"], dtype=torch.float32, device=dev)
            t_t = torch.as_tensor(cam["t"], dtype=torch.float32, device=dev)
            f_val = float(cam["f"])
            cx_val = float(cam["cx"])
            cy_val = float(cam["cy"])

            prep_views.append(
                _PreparedView(
                    slot=v.slot,
                    H=H,
                    W=W,
                    R=R_t,
                    t=t_t,
                    f=f_val,
                    cx=cx_val,
                    cy=cy_val,
                    weight=pw,
                    has_lmk=has_lmk,
                    full_res=full_res,
                    half_res=half_res,
                    img_full=img_full,
                    img_half=img_half,
                    tgt_blur_full=_gauss_blur_2d(img_full, BLUR_SIGMA_FULL),
                    tgt_blur_half=_gauss_blur_2d(img_half, BLUR_SIGMA_HALF),
                    mask_full=mask_full,
                    mask_half=mask_half,
                    person_mask_full=person_mask_full,
                )
            )
            if has_lmk and emb is not None and len(emb.mp_idx) > 0:
                lmk_arr = np.asarray(v.lmk, dtype=np.float32)
                if lmk_arr.shape[0] > int(np.max(emb.mp_idx)):
                    lm_records.append((R_t, t_t, f_val, cx_val, cy_val, lmk_arr[emb.mp_idx, :2]))

        if not prep_views:
            return _fail("hazırlanabilir görünüm yok")

        w_total = sum(vd.weight for vd in prep_views)
        norm_weights = [vd.weight / max(w_total, 1e-8) for vd in prep_views]
        info["views_used"] = len(prep_views)

        # 6) Landmark çapası hazırlığı (fit_fast ile birebir aynı ağırlık ve görünürlük kuralı)
        use_lmk = len(lm_records) > 0 and emb is not None and len(emb.face_idx) > 0
        if use_lmk:
            emb_face_idx = torch.as_tensor(emb.face_idx, dtype=torch.long, device=dev)
            emb_bary = torch.as_tensor(emb.bary, dtype=torch.float32, device=dev)
            base_w_lm = torch.tensor(
                [
                    config.W_NOSE if int(i) in NOSE_MP_IDX else config.W_EYE if int(i) in EYE_MP_IDX else 1.0
                    for i in emb.mp_idx
                ],
                dtype=torch.float32,
                device=dev,
            )
            R_lm = torch.stack([r[0] for r in lm_records])
            t_lm = torch.stack([r[1] for r in lm_records])
            f_lm = torch.tensor([r[2] for r in lm_records], dtype=torch.float32, device=dev)
            cxy_lm = torch.tensor([[r[3], r[4]] for r in lm_records], dtype=torch.float32, device=dev)
            tgt_lm = torch.stack([torch.as_tensor(r[5], dtype=torch.float32, device=dev) for r in lm_records])

        def _compute_lmk(verts_cur: torch.Tensor, vn_cur: torch.Tensor) -> tuple[torch.Tensor, float]:
            lm3d = landmarks_3d(verts_cur[None], faces_t, emb_face_idx, emb_bary)[0]
            Xc = torch.einsum("nij,lj->nli", R_lm, lm3d) + t_lm[:, None]
            z = Xc[..., 2].clamp(min=1e-3)
            uv_p = Xc[..., :2] / z[..., None] * f_lm[:, None, None] + cxy_lm[:, None]
            with torch.no_grad():
                n_lm = (vn_cur.detach()[faces_t[emb_face_idx]] * emb_bary[..., None]).sum(1)
                cos_lm = -torch.einsum("nij,lj->nli", R_lm, n_lm)[..., 2]
                vis_lm = ((cos_lm - 0.05) / 0.3).clamp(0.0, 1.0)
            w_lm = base_w_lm[None] * vis_lm
            res = torch.sqrt(((uv_p - tgt_lm) ** 2).sum(dim=-1) + 1e-12)
            hub = torch.where(res < 4.0, 0.5 * res * res, 4.0 * (res - 2.0))
            loss_l = (w_lm * hub).sum() / w_lm.sum().clamp(min=1.0)
            with torch.no_grad():
                err_v = (res * vis_lm).sum(dim=1) / vis_lm.sum(dim=1).clamp(min=1.0)
                err_mean = float(err_v.mean())
            return loss_l, err_mean

        # 7) Öğrenilebilir parametreler: normal ofseti D, çok düşük frekanslı 32×32 albedo ve görünüm-başı SH
        with torch.no_grad():
            albedo_init, valid_uv_f = _init_albedo_uv(
                ctx, V0, N0, tri_pos, vt_t, tri_uv, prep_views, size=ALBEDO_SIZE, init_res=ALBEDO_INIT_RES
            )

        d_raw = torch.zeros(n_verts, dtype=torch.float32, device=dev, requires_grad=True)
        albedo = albedo_init.clone().detach().requires_grad_(True)
        sh = torch.zeros((len(prep_views), 9, 3), dtype=torch.float32, device=dev)
        sh[:, 0, :] = 1.0  # Saf ortam ışığı başlangıcı
        sh.requires_grad_(True)

        def _albedo_sh_reg() -> torch.Tensor:
            loss_tv, loss_alb_lap, loss_prior = albedo_regularization_terms(albedo, albedo_init, valid_uv_f)
            loss_sh = (sh[:, 1:, :] ** 2).mean()
            return (
                W_ALB_TV * loss_tv
                + W_ALB_LAP * loss_alb_lap
                + W_ALB_PRIOR * loss_prior
                + W_SH_REG * loss_sh
            )

        @torch.no_grad()
        def _eval_photo_loss(verts_eval: torch.Tensor, vn_eval: torch.Tensor) -> tuple[float, int]:
            alb_eff = albedo.clamp(0.02, 0.98).contiguous()
            total = 0.0
            w_used = 0.0
            cnt = 0
            for k, vd in enumerate(prep_views):
                lv = _render_view_photo_loss(
                    ctx, verts_eval, vn_eval, tri_pos, vt_t, tri_uv, excl_attr, alb_eff, sh[k], vd, full_res=True
                )
                if lv is not None and torch.isfinite(lv):
                    total += vd.weight * float(lv)
                    w_used += vd.weight
                    cnt += 1
            if cnt == 0 or w_used <= 0.0:
                return float("nan"), 0
            return total / w_used, cnt

        # 8) Aşama A (adil taban çizgisi): geometri sabitken yalnız düşük frekanslı albedo + SH yakınsatılır
        n_stage_a, n_stage_b = split_stage_iters(n_iters)
        info["stage_a_iters"] = n_stage_a
        info["stage_b_iters"] = n_stage_b

        n_stage_a_coarse = min(n_stage_a // 2, max(n_stage_a - 1, 0))
        opt_a = torch.optim.Adam(
            [
                {"params": [sh], "lr": 3.0e-2},
                {"params": [albedo], "lr": 6.0e-3},
            ]
        )
        sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_a, T_max=max(n_stage_a, 1), eta_min=8.0e-4
        )

        for it_a in range(n_stage_a):
            full_stage_a = it_a >= n_stage_a_coarse
            opt_a.zero_grad(set_to_none=True)

            reg_a = _albedo_sh_reg()
            if not torch.isfinite(reg_a):
                return _fail(f"aşama A iter {it_a}: albedo/SH düzenlileştirmesi sonlu değil")
            if reg_a.requires_grad:
                reg_a.backward()

            any_view = False
            for k, vd in enumerate(prep_views):
                alb_eff = albedo.clamp(0.02, 0.98).contiguous()
                lv = _render_view_photo_loss(
                    ctx, V0, N0, tri_pos, vt_t, tri_uv, excl_attr, alb_eff, sh[k], vd, full_res=full_stage_a
                )
                if lv is None:
                    continue
                if not torch.isfinite(lv):
                    return _fail(f"aşama A iter {it_a} ({vd.slot}): fotometrik kayıp sonlu değil")
                (norm_weights[k] * lv).backward()
                any_view = True

            if not any_view:
                return _fail("görünümlerde geçerli fotometrik piksel bulunamadı")
            if sh.grad is not None and not torch.isfinite(sh.grad).all():
                return _fail(f"aşama A iter {it_a}: SH gradyanı sonlu değil")
            if albedo.grad is not None and not torch.isfinite(albedo.grad).all():
                return _fail(f"aşama A iter {it_a}: albedo gradyanı sonlu değil")

            opt_a.step()
            sched_a.step()
            with torch.no_grad():
                albedo.data.clamp_(0.02, 0.98)

        # Taban ölçümü L_A: sabit girdi geometrisi + Aşama A'da yakınsamış albedo ve SH ile tam çözünürlükte
        loss_a, valid_views_a = _eval_photo_loss(V0, N0)
        if valid_views_a == 0 or not math.isfinite(loss_a) or loss_a <= 0.0:
            return _fail("Aşama A taban fotometrik kaybı (L_A) hesaplanamadı")
        info["L_A"] = round(loss_a, 6)
        info["photo_loss_before"] = round(loss_a, 6)

        lmk_err_before: float | None = None
        if use_lmk:
            with torch.no_grad():
                _, lmk_err_before = _compute_lmk(V0, N0)
            if not math.isfinite(lmk_err_before):
                return _fail("öncesi landmark hatası sonlu değil")
            info["lmk_err_before"] = round(lmk_err_before, 3)

        # 9) Aşama B (ortak ince ayar): Aşama A durumundan başlayarak geometri ofsetleri + albedo + SH
        n_stage_b_coarse = min(int(round(n_stage_b * 0.40)), max(n_stage_b - 1, 0))
        opt_b = torch.optim.Adam(
            [
                {"params": [d_raw], "lr": 4.5e-4},
                {"params": [sh], "lr": 3.0e-3},
                {"params": [albedo], "lr": 1.5e-3},
            ]
        )
        sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_b, T_max=max(n_stage_b, 1), eta_min=2.0e-5
        )

        for it_b in range(n_stage_b):
            full_stage_b = it_b >= n_stage_b_coarse
            opt_b.zero_grad(set_to_none=True)

            # Geometri düzenlileştirme + albedo/SH düzenlileştirme + dengeli landmark çapası
            verts_cur, d_cur = apply_normal_offsets(V0, N0, d_raw, w_t, max_m_t)
            vn_cur = compute_vertex_normals(verts_cur, faces_t)

            ld = laplacian_residual(d_cur, edge_i, edge_j, inv_deg, has_nb)
            loss_lap = (ld[active_t] ** 2).mean()
            loss_d_l2 = (d_cur[active_t] ** 2).mean()
            loss_reg = W_LAP * loss_lap + W_D_L2 * loss_d_l2 + _albedo_sh_reg()
            if use_lmk:
                loss_lmk, _ = _compute_lmk(verts_cur, vn_cur)
                loss_reg = loss_reg + W_LMK * loss_lmk

            if not torch.isfinite(loss_reg):
                return _fail(f"aşama B iter {it_b}: düzenlileştirme/landmark kaybı sonlu değil")
            loss_reg.backward()

            # Görünüm başına render + geri yayılım (aynı anda yalnız 1 görünümün grafiği VRAM'de kalır)
            used_iter = 0
            for k, vd in enumerate(prep_views):
                verts_k, _ = apply_normal_offsets(V0, N0, d_raw, w_t, max_m_t)
                vn_k = compute_vertex_normals(verts_k, faces_t)
                alb_eff = albedo.clamp(0.02, 0.98).contiguous()
                lv = _render_view_photo_loss(
                    ctx, verts_k, vn_k, tri_pos, vt_t, tri_uv, excl_attr, alb_eff, sh[k], vd, full_res=full_stage_b
                )
                if lv is None:
                    continue
                if not torch.isfinite(lv):
                    return _fail(f"aşama B iter {it_b} ({vd.slot}): fotometrik kayıp sonlu değil")
                (norm_weights[k] * lv).backward()
                used_iter += 1

            if used_iter == 0:
                return _fail(f"aşama B iter {it_b}: hiçbir görünümde geçerli piksel kalmadı")

            if d_raw.grad is not None and not torch.isfinite(d_raw.grad).all():
                return _fail(f"aşama B iter {it_b}: ofset gradyanı sonlu değil")
            if sh.grad is not None and not torch.isfinite(sh.grad).all():
                return _fail(f"aşama B iter {it_b}: SH gradyanı sonlu değil")
            if albedo.grad is not None and not torch.isfinite(albedo.grad).all():
                return _fail(f"aşama B iter {it_b}: albedo gradyanı sonlu değil")
            torch.nn.utils.clip_grad_norm_([d_raw], max_norm=5.0)

            opt_b.step()
            sched_b.step()
            with torch.no_grad():
                albedo.data.clamp_(0.02, 0.98)

        # 10) Aşama B ölçümü L_B ve kabul/güvenlik kapısı
        with torch.no_grad():
            verts_final, d_final = apply_normal_offsets(V0, N0, d_raw, w_t, max_m_t)
            vn_final = compute_vertex_normals(verts_final, faces_t)
            verts_out = verts_final.cpu().numpy().astype(np.float32)
            d_np = d_final.cpu().numpy().astype(np.float32)

        if not np.isfinite(verts_out).all() or not np.isfinite(d_np).all():
            return _fail("çıktı köşeleri sonlu değil")

        loss_b, valid_views_b = _eval_photo_loss(verts_final, vn_final)
        if valid_views_b == 0 or not math.isfinite(loss_b):
            return _fail("Aşama B fotometrik kaybı (L_B) hesaplanamadı")
        info["L_B"] = round(loss_b, 6)
        info["photo_loss_after"] = round(loss_b, 6)

        lmk_err_after: float | None = None
        if use_lmk:
            with torch.no_grad():
                _, lmk_err_after = _compute_lmk(verts_final, vn_final)
            if not math.isfinite(lmk_err_after):
                return _fail("sonrası landmark hatası sonlu değil")
            info["lmk_err_after"] = round(lmk_err_after, 3)

        accepted, accept_reason = decide_acceptance(loss_a, loss_b, lmk_err_before, lmk_err_after)
        if not accepted:
            return _fail(accept_reason)

        max_mm = float(np.max(np.abs(d_np))) * 1000.0
        mean_abs_mm = float(np.mean(np.abs(d_np[active_np]))) * 1000.0
        if not (math.isfinite(max_mm) and math.isfinite(mean_abs_mm)):
            return _fail("ofset istatistikleri sonlu değil")

        rel_improve = (loss_a - loss_b) / max(loss_a, 1e-9)
        info["ok"] = True
        info["reason"] = accept_reason
        info["max_offset_mm"] = round(max_mm, 3)
        info["mean_abs_offset_mm"] = round(mean_abs_mm, 3)
        info["seconds"] = round(time.time() - t0, 3)

        lmk_msg = (
            f", lmk {lmk_err_before:.2f}->{lmk_err_after:.2f} px"
            if (lmk_err_before is not None and lmk_err_after is not None)
            else ""
        )
        _safe_log(
            log,
            f"photometric [{accept_reason}]: {info['seconds']:.2f} sn "
            f"({info['views_used']} görünüm, A={n_stage_a}+B={n_stage_b} adım), "
            f"L_A={loss_a:.4f}->L_B={loss_b:.4f} ({-rel_improve * 100.0:+.1f}%){lmk_msg}, "
            f"ofset maks={max_mm:.2f} mm, ort={mean_abs_mm:.2f} mm",
        )
        return verts_out, info

    except Exception as e:
        return _fail(f"beklenmeyen hata: {e!r}")
