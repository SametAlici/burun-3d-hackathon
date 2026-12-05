"""UV uzayında çok-görüşlü doku hizalama (optik akış + ağır düzenlileştirme).

Landmark fitting kaynaklı 2–5 px konum hatası, farklı fotoğraflardan gelen aynı
özelliklerin (kaş, kirpik, sakal kenarı, kulak) FLAME UV haritasında birkaç texel
kayık düşmesine ve harmanlama sonrası "hayalet" (çift kaş/kirpik) oluşmasına yol
açar. Bu modül, her görünümü büyüyen bir referans bileşiğine (önce `ref`, ardından
hizalanmış görünümlerden en yüksek ağırlıklı texel'ler) yoğun 2B optik akışla
hizalar.

`texture.py` içindeki `_two_band_blend` ile entegrasyon:
-------------------------------------------------------
`_two_band_blend(C, Wt, vi_idx, S, dev, ref=0)` başında kompakt `(K, T, 3)` ve
`(K, T)` tensörlerinden görünüm başına `(S, S, 3)` / `(S, S)` UV ızgaraları
kurulup tutarlılık referansı (`ref`) hesaplanmadan ÖNCE çağrılır::

    from .uv_align import align_views_uv

    valid = np.zeros((S, S), dtype=bool)
    valid[vi_idx[:, 0], vi_idx[:, 1]] = True
    K = C.shape[0]
    if K > 1:
        Ck_list = []
        Wk_list = []
        C_np = C.detach().cpu().numpy()
        Wt_np = Wt.detach().cpu().numpy()
        for k in range(K):
            cg = np.zeros((S, S, 3), dtype=np.float32)
            wg = np.zeros((S, S), dtype=np.float32)
            cg[vi_idx[:, 0], vi_idx[:, 1]] = C_np[k]
            wg[vi_idx[:, 0], vi_idx[:, 1]] = Wt_np[k]
            Ck_list.append(cg)
            Wk_list.append(wg)
        # Ck_list hizalanmış renk ızgaralarını döndürür; Wk_list yerinde güncellenir
        Ck_list = align_views_uv(Ck_list, Wk_list, ref=ref, valid=valid)
        # Güncellenmiş renk/ağırlıkları doğrudan harmanlama döngüsünde kullanın
        # veya C/Wt tensörlerine geri yazıp tutarlılık referansını bunun üstünden kurun:
        C = torch.stack([
            torch.as_tensor(cg[vi_idx[:, 0], vi_idx[:, 1]], dtype=C.dtype, device=dev)
            for cg in Ck_list
        ])
        Wt = torch.stack([
            torch.as_tensor(wg[vi_idx[:, 0], vi_idx[:, 1]], dtype=Wt.dtype, device=dev)
            for wg in Wk_list
        ])

Not: `_two_band_blend` içinde `bake_texture`'dan `ref` indeksini iletmek yeterlidir
(`ref = slots.index("front") if "front" in slots else 0`).
"""
from __future__ import annotations

import time
from typing import Callable

import cv2
import numpy as np

# İki görünümün de geçerli sayılması için en düşük ağırlık eşiği
OVERLAP_THRESH: float = 0.15
# Tam çözünürlükte akış yumuşatma sigması (texel; 8–16 aralığı)
SMOOTH_SIGMA_FULL: float = 12.0
# UV ada sınırında akışın tam sıfırlandığı güvenlik şeridi (texel)
ISLAND_BORDER_PX: float = 3.0
# Çalışma çözünürlüğünde akış tahmini için en az örtüşen piksel sayısı
MIN_OVERLAP_WORK_PX: int = 16


def _working_size(H: int, W: int) -> tuple[int, int]:
    """Akış tahmini için çalışma çözünürlüğünü belirler (CPU'da < 1,5 sn hedefi).

    - S <= 512  → tam çözünürlük (alt-piksel hassasiyet)
    - S <= 1024 → yarı çözünürlük
    - S > 1024  → çeyrek çözünürlük (en az 512)
    """
    m = max(H, W)
    if m <= 512:
        return H, W
    if m <= 1024:
        return max(16, H // 2), max(16, W // 2)
    scale = max(512.0 / float(m), 0.25)
    return max(16, int(round(H * scale))), max(16, int(round(W * scale)))


def _downsample_view(
    C: np.ndarray,
    W_grid: np.ndarray,
    Hr: int,
    Wr: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Renk ve ağırlık ızgarasını görülmeyen sıfır pikselleri karartmadan küçültür."""
    C_f = np.ascontiguousarray(C, dtype=np.float32)
    W_f = np.ascontiguousarray(W_grid, dtype=np.float32)
    if C_f.shape[0] == Hr and C_f.shape[1] == Wr:
        return C_f, W_f

    seen = (W_f > 0.0).astype(np.float32)
    seen_s = cv2.resize(seen, (Wr, Hr), interpolation=cv2.INTER_AREA)
    W_s = cv2.resize(W_f, (Wr, Hr), interpolation=cv2.INTER_AREA)
    C_s = cv2.resize(C_f, (Wr, Hr), interpolation=cv2.INTER_AREA)

    ok = seen_s > 0.5
    # Sınır piksellerinde görülmeyen 0'larla ortalamanın karartmasını geri al
    C_s = np.where(
        ok[..., None],
        np.clip(C_s / np.maximum(seen_s[..., None], 1e-4), 0.0, 1.0),
        0.0,
    ).astype(np.float32)
    W_s = np.where(ok, np.maximum(W_s, 0.0), 0.0).astype(np.float32)
    return C_s, W_s


def _fill_outside_mask(
    img: np.ndarray,
    mask: np.ndarray,
    sigmas: tuple[float, ...] = (4.0, 16.0),
) -> np.ndarray:
    """Maske dışındaki pikselleri normalize Gauss yayılımıyla yumuşakça doldurur.

    Optik akışın gerçek doku yerine yapay siyah görünürlük sınırına kilitlenmesini önler.
    """
    out = img.astype(np.float32, copy=True)
    if mask.all() or not mask.any():
        return out
    filled = mask.copy()
    m = filled.astype(np.float32)
    for sig in sigmas:
        if filled.all():
            break
        num = cv2.GaussianBlur(out * m, (0, 0), sig, borderType=cv2.BORDER_REPLICATE)
        den = cv2.GaussianBlur(m, (0, 0), sig, borderType=cv2.BORDER_REPLICATE)
        upd = (~filled) & (den > 1e-5)
        if upd.any():
            out[upd] = num[upd] / den[upd]
            filled |= upd
            m = filled.astype(np.float32)
    if not filled.all():
        out[~filled] = float(img[mask].mean())
    return out


def _prepare_gray_pair(
    ref_C: np.ndarray,
    mov_C: np.ndarray,
    ref_seen: np.ndarray,
    mov_seen: np.ndarray,
    overlap: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Referans ve hareketli görünümden 8-bit parlaklık çifti üretir.

    Örtüşme bölgesinde doku kontrastı yoksa `None` döner.
    """
    ref_lum = 0.299 * ref_C[..., 0] + 0.587 * ref_C[..., 1] + 0.114 * ref_C[..., 2]
    mov_lum = 0.299 * mov_C[..., 0] + 0.587 * mov_C[..., 1] + 0.114 * mov_C[..., 2]

    ref_vals = ref_lum[overlap]
    mov_vals = mov_lum[overlap]
    r_mean = float(ref_vals.mean())
    r_std = float(ref_vals.std())
    m_mean = float(mov_vals.mean())
    m_std = float(mov_vals.std())

    # Düz (dokusu olmayan) örtüşmede akış güvenilmez
    if r_std < 1e-4 or m_std < 1e-4:
        return None

    # Hareketli görünüm parlaklığını yalnızca akış tahmini için referansla eşle
    gain = float(np.clip(r_std / max(m_std, 1e-4), 0.5, 2.0))
    mov_lum_m = np.clip((mov_lum - m_mean) * gain + r_mean, 0.0, 1.0)

    # Görülmeyen siyah uçurumları yumuşak yayılımla kapat
    ref_fill = _fill_outside_mask(ref_lum, ref_seen)
    mov_fill = _fill_outside_mask(mov_lum_m, mov_seen)

    # İkisini ortak dinamik aralığa çekerek 8-bit niceleme kaybını azalt
    span = max(6.0 * r_std, 0.05)
    lo = r_mean - 0.5 * span
    scale = 255.0 / span

    ref_u8 = np.ascontiguousarray(np.clip((ref_fill - lo) * scale, 0.0, 255.0), dtype=np.uint8)
    mov_u8 = np.ascontiguousarray(np.clip((mov_fill - lo) * scale, 0.0, 255.0), dtype=np.uint8)
    return ref_u8, mov_u8


def _estimate_flow(ref_u8: np.ndarray, mov_u8: np.ndarray) -> np.ndarray:
    """Yoğun 2B optik akış (H, W, 2) float32 hesaplar: `ref(x,y) ≈ mov(x+dx, y+dy)`.

    Öncelik `cv2.DISOpticalFlow` (PRESET_MEDIUM), kullanılamıyorsa Farneback yedeği.
    """
    Hr, Wr = ref_u8.shape[:2]
    dis = None
    if min(Hr, Wr) >= 32:
        preset = getattr(cv2, "DISOPTICAL_FLOW_PRESET_MEDIUM", 1)
        if hasattr(cv2, "DISOpticalFlow_create"):
            dis = cv2.DISOpticalFlow_create(preset)
        elif hasattr(cv2, "DISOpticalFlow") and hasattr(cv2.DISOpticalFlow, "create"):
            dis = cv2.DISOpticalFlow.create(preset)
    if dis is not None:
        # En ince ölçeği 0 yaparak çalışma çözünürlüğünde alt-piksel hassasiyet sağla
        if hasattr(dis, "setFinestScale"):
            dis.setFinestScale(0)
        flow = dis.calc(ref_u8, mov_u8, None)
        return np.ascontiguousarray(flow, dtype=np.float32)

    flow = cv2.calcOpticalFlowFarneback(
        ref_u8,
        mov_u8,
        None,
        pyr_scale=0.5,
        levels=4,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0,
    )
    return np.ascontiguousarray(flow, dtype=np.float32)


def _clamp_flow_ellipse(
    fx: np.ndarray,
    fy: np.ndarray,
    max_x: float,
    max_y: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Akış vektörünün büyüklüğünü (max_x, max_y) elipsine kırpar."""
    if max_x <= 0.0 or max_y <= 0.0:
        return np.zeros_like(fx), np.zeros_like(fy)
    norm = np.hypot(fx / max_x, fy / max_y)
    scale = np.where(norm > 1.0, 1.0 / np.maximum(norm, 1e-6), 1.0).astype(np.float32)
    return (fx * scale).astype(np.float32), (fy * scale).astype(np.float32)


def _regularize_flow(
    flow: np.ndarray,
    w_overlap: np.ndarray,
    sigma_s: float,
    max_px_x: float,
    max_px_y: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Örtüşme dışını maskeler, normalize Gauss yayılımı ile doldurur, yumuşatır ve kırpar."""
    fx = np.nan_to_num(flow[..., 0], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    fy = np.nan_to_num(flow[..., 1], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    # Yumuşatma öncesi aykırı sıçramaları kırp ki komşuları zehirlemesin
    fx, fy = _clamp_flow_ellipse(fx, fy, max_px_x, max_px_y)

    # 1. Yalnız örtüşme bölgesinden normalize Gauss yumuşatma + yakın dış bölge yayılımı
    sig = max(float(sigma_s), 1.0)
    num_x = cv2.GaussianBlur(fx * w_overlap, (0, 0), sig, borderType=cv2.BORDER_REPLICATE)
    num_y = cv2.GaussianBlur(fy * w_overlap, (0, 0), sig, borderType=cv2.BORDER_REPLICATE)
    den = cv2.GaussianBlur(w_overlap, (0, 0), sig, borderType=cv2.BORDER_REPLICATE)

    valid_d = den > 1e-5
    fx_reg = np.zeros_like(fx)
    fy_reg = np.zeros_like(fy)
    fx_reg[valid_d] = num_x[valid_d] / den[valid_d]
    fy_reg[valid_d] = num_y[valid_d] / den[valid_d]

    # 2. Örtüşmeden daha uzak bölgeleri geniş ölçekte doldurup çok uzakta sıfıra sönümle
    if (~valid_d).any():
        m_cur = valid_d.astype(np.float32)
        sig_far = max(sig * 3.0, 6.0)
        num_x2 = cv2.GaussianBlur(fx_reg * m_cur, (0, 0), sig_far, borderType=cv2.BORDER_REPLICATE)
        num_y2 = cv2.GaussianBlur(fy_reg * m_cur, (0, 0), sig_far, borderType=cv2.BORDER_REPLICATE)
        den2 = cv2.GaussianBlur(m_cur, (0, 0), sig_far, borderType=cv2.BORDER_REPLICATE)
        fill2 = (~valid_d) & (den2 > 1e-5)
        if fill2.any():
            decay = den2[fill2] / (den2[fill2] + 0.05)
            fx_reg[fill2] = (num_x2[fill2] / den2[fill2]) * decay
            fy_reg[fill2] = (num_y2[fill2] / den2[fill2]) * decay
        # Geçiş sınırını hafifçe pürüzsüzleştir
        sig_blend = max(sig * 0.5, 1.0)
        fx_reg = cv2.GaussianBlur(fx_reg, (0, 0), sig_blend, borderType=cv2.BORDER_REPLICATE)
        fy_reg = cv2.GaussianBlur(fy_reg, (0, 0), sig_blend, borderType=cv2.BORDER_REPLICATE)

    return _clamp_flow_ellipse(fx_reg, fy_reg, max_px_x, max_px_y)


def _warp_grid(
    C: np.ndarray,
    W_grid: np.ndarray,
    fx: np.ndarray,
    fy: np.ndarray,
    base_x: np.ndarray,
    base_y: np.ndarray,
    preserve_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Renk ve ağırlık ızgaralarını `cv2.remap` (doğrusal, sabit 0 kenar) ile büker.

    Görünürlük sınırında görülmeyen sıfır piksellerle karışmadan kaynaklı koyu
    haleyi önlemek için görülen maskeyi de büküp kısmi sınırları normalize eder.
    """
    C_f = np.ascontiguousarray(C, dtype=np.float32)
    W_f = np.ascontiguousarray(W_grid, dtype=np.float32)
    map_x = (base_x + fx).astype(np.float32)
    map_y = (base_y + fy).astype(np.float32)

    seen = (W_f > 0.0).astype(np.float32)
    warped_C = cv2.remap(
        C_f,
        map_x,
        map_y,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0.0, 0.0, 0.0),
    )
    warped_W = cv2.remap(
        W_f,
        map_x,
        map_y,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    warped_seen = cv2.remap(
        seen,
        map_x,
        map_y,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )

    ok = warped_seen >= 0.5
    partial = ok & (warped_seen < 0.999)
    if partial.any():
        warped_C[partial] = np.clip(warped_C[partial] / warped_seen[partial, None], 0.0, 1.0)
    if (~ok).any():
        warped_C[~ok] = 0.0
        warped_W[~ok] = 0.0

    # Ada sınırları ve geçersiz pikseller birebir korunur
    if preserve_mask is not None and preserve_mask.any():
        warped_C[preserve_mask] = C_f[preserve_mask]
        warped_W[preserve_mask] = W_f[preserve_mask]

    return np.clip(warped_C, 0.0, 1.0).astype(np.float32), np.maximum(warped_W, 0.0).astype(np.float32)


def _photometric_gate(
    ref_C_s: np.ndarray,
    mov_C_s: np.ndarray,
    mov_W_s: np.ndarray,
    overlap_s: np.ndarray,
    fx_s: np.ndarray,
    fy_s: np.ndarray,
    base_x_s: np.ndarray,
    base_y_s: np.ndarray,
    sigma_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """Bükme sonrası fotometrik hatanın iyileşmediği bölgelerde akışı reddeder (sıfırlar)."""
    warped_C, warped_W = _warp_grid(mov_C_s, mov_W_s, fx_s, fy_s, base_x_s, base_y_s)
    eval_mask = overlap_s & (warped_W > OVERLAP_THRESH)
    if int(eval_mask.sum()) < MIN_OVERLAP_WORK_PX:
        return np.zeros_like(fx_s), np.zeros_like(fy_s), mov_C_s, mov_W_s, False

    err_before = np.abs(ref_C_s - mov_C_s).mean(axis=-1).astype(np.float32)
    err_after = np.abs(ref_C_s - warped_C).mean(axis=-1).astype(np.float32)

    mean_before = float(err_before[eval_mask].mean())
    mean_after = float(err_after[eval_mask].mean())
    # Küresel ortalama hata belirgin biçimde düşmüyorsa tüm akışı reddet
    if mean_after >= mean_before - 1e-5:
        return np.zeros_like(fx_s), np.zeros_like(fy_s), mov_C_s, mov_W_s, False

    # Yerel yama ortalamasıyla piksel bazlı enterpolasyon dalgalanmasını süz
    eval_m = eval_mask.astype(np.float32)
    eval_sig = max(sigma_s * 0.75, 2.0)
    den_e = cv2.GaussianBlur(eval_m, (0, 0), eval_sig, borderType=cv2.BORDER_REPLICATE)
    eb_loc = cv2.GaussianBlur(err_before * eval_m, (0, 0), eval_sig, borderType=cv2.BORDER_REPLICATE) / np.maximum(den_e, 1e-6)
    ea_loc = cv2.GaussianBlur(err_after * eval_m, (0, 0), eval_sig, borderType=cv2.BORDER_REPLICATE) / np.maximum(den_e, 1e-6)

    good = (ea_loc < eb_loc - 1e-5).astype(np.float32)
    if not (good[eval_mask] > 0.5).any():
        return np.zeros_like(fx_s), np.zeros_like(fy_s), mov_C_s, mov_W_s, False

    # Kabul maskesini örtüşme sınırından dışarı yumuşakça yay (kabul edilen bölge devam eder,
    # reddedilen bölge 0'a çekilir)
    num_k = cv2.GaussianBlur(good * eval_m, (0, 0), eval_sig, borderType=cv2.BORDER_REPLICATE)
    valid_k = den_e > 1e-5
    keep = np.zeros_like(good)
    keep[valid_k] = num_k[valid_k] / den_e[valid_k]
    if (~valid_k).any():
        m_k = valid_k.astype(np.float32)
        sig_far = max(eval_sig * 3.0, 6.0)
        num_k2 = cv2.GaussianBlur(keep * m_k, (0, 0), sig_far, borderType=cv2.BORDER_REPLICATE)
        den_k2 = cv2.GaussianBlur(m_k, (0, 0), sig_far, borderType=cv2.BORDER_REPLICATE)
        fill_k = (~valid_k) & (den_k2 > 1e-5)
        if fill_k.any():
            keep[fill_k] = num_k2[fill_k] / den_k2[fill_k]
    keep = np.clip(cv2.GaussianBlur(keep, (0, 0), max(eval_sig * 0.5, 1.0), borderType=cv2.BORDER_REPLICATE), 0.0, 1.0)

    fx_g = (fx_s * keep).astype(np.float32)
    fy_g = (fy_s * keep).astype(np.float32)

    # Maskelenmiş son akışın da fotometrik hatayı düşürdüğünü doğrula
    warped_C_g, warped_W_g = _warp_grid(mov_C_s, mov_W_s, fx_g, fy_g, base_x_s, base_y_s)
    eval_g = overlap_s & (warped_W_g > OVERLAP_THRESH)
    if int(eval_g.sum()) < MIN_OVERLAP_WORK_PX:
        return np.zeros_like(fx_s), np.zeros_like(fy_s), mov_C_s, mov_W_s, False
    err_after_g = np.abs(ref_C_s - warped_C_g).mean(axis=-1)
    if float(err_after_g[eval_g].mean()) >= float(err_before[eval_g].mean()) - 1e-5:
        return np.zeros_like(fx_s), np.zeros_like(fy_s), mov_C_s, mov_W_s, False

    return fx_g, fy_g, warped_C_g, warped_W_g, True


def align_views_uv(
    Ck: list[np.ndarray],
    Wk: list[np.ndarray],
    ref: int,
    valid: np.ndarray,
    max_px: float = 24,
    log: Callable[..., None] | None = print,
) -> list[np.ndarray]:
    """Çok-görüşlü UV renk ve ağırlık ızgaralarını yoğun 2B optik akışla hizalar.

    Parametreler:
        Ck: Görünüm başına `(S, S, 3)` float32 renk ızgaraları (`[0, 1]`, görülmediği
            yerde 0). Girdi dizileri yerinde değiştirilmez.
        Wk: Görünüm başına `(S, S)` ağırlık ızgaraları (`0` = görülmedi).
            **Yerinde güncellenir**: bükülen her görünümün ağırlık ızgarası `Wk[k]`
            aynı akışla bükülerek güncellenir.
        ref: Sabit çapa (referans) görünüm indeksi (genellikle `"front"`).
            `ref` görünümü bükülmez; diğer görünümler `ref`'ten başlayarak büyüyen
            en-yüksek-ağırlıklı referans bileşiğine göre sırayla hizalanır (böylece
            ön fotoğrafla az örtüşen yan/profil görünümleri de hizalanmış 45°
            görünümler üzerinden tutarlı biçimde hizalanır).
        valid: `(S, S)` bool maske — UV adalarının içindeki texel'ler. Ada
            sınırından `<= 3` texel mesafedeki piksellerde akış tam sıfırlanır ve
            içerideki akış büyüklüğü ada sınırına olan uzaklıkla sınırlandırılarak
            adalar arası renk çekilmesi engellenir.
        max_px: Tam çözünürlükte izin verilen en büyük akış büyüklüğü (texel).
        log: İsteğe bağlı günlükleme işlevi (`None` ise sessiz çalışır).

    Dönüş:
        Hizalanmış `(S, S, 3)` float32 renk ızgaralarının listesi (`len == len(Ck)`).
        Aynı hizalamayla güncellenmiş ağırlıklar `Wk` listesinde yer alır.
    """
    t0 = time.perf_counter()
    if len(Ck) != len(Wk):
        raise ValueError(f"Ck ve Wk uzunlukları eşit olmalıdır ({len(Ck)} != {len(Wk)})")
    if max_px < 0:
        raise ValueError(f"max_px >= 0 olmalıdır, gelen: {max_px}")

    K = len(Ck)
    if K == 0:
        return []

    if ref < 0:
        ref += K
    if not (0 <= ref < K):
        raise ValueError(f"Geçersiz ref indeksi: {ref} (K={K})")

    valid_b = np.asarray(valid, dtype=bool)
    if valid_b.ndim != 2:
        raise ValueError(f"valid 2B olmalıdır, gelen: {valid_b.shape}")
    H, W = valid_b.shape

    for k in range(K):
        if Ck[k].ndim != 3 or Ck[k].shape != (H, W, 3):
            raise ValueError(f"Ck[{k}] ({H}, {W}, 3) olmalıdır, gelen: {Ck[k].shape}")
        if Wk[k].ndim != 2 or Wk[k].shape != (H, W):
            raise ValueError(f"Wk[{k}] ({H}, {W}) olmalıdır, gelen: {Wk[k].shape}")

    out_C: list[np.ndarray] = [np.ascontiguousarray(c, dtype=np.float32).copy() for c in Ck]
    if K == 1 or max_px == 0 or not valid_b.any():
        return out_C

    # Çalışma çözünürlüğü (ör. 2048 → 512)
    Hr, Wr = _working_size(H, W)
    sx = float(W) / float(Wr)
    sy = float(H) / float(Hr)
    sigma_s = SMOOTH_SIGMA_FULL / max(sx, sy)
    max_px_x = float(max_px) / sx
    max_px_y = float(max_px) / sy

    if (Hr, Wr) == (H, W):
        valid_s = valid_b
    else:
        valid_s = cv2.resize(valid_b.astype(np.float32), (Wr, Hr), interpolation=cv2.INTER_AREA) > 0.5

    # UV ada sınır koruması: geçersiz texel'lere Öklid uzaklığı (tümü geçerliyse distanceTransform çağrılmaz)
    if valid_b.all():
        island_allow = np.full((H, W), float(max_px), dtype=np.float32)
    else:
        dist = cv2.distanceTransform(valid_b.astype(np.uint8), cv2.DIST_L2, 3)
        island_allow = np.maximum(0.0, dist - ISLAND_BORDER_PX).astype(np.float32)
    allowed_mag_full = np.minimum(float(max_px), island_allow).astype(np.float32)
    preserve_full = (~valid_b) | (allowed_mag_full <= 0.0)

    # Çalışma çözünürlüğünde de ada sınırlarını koru
    if (Hr, Wr) == (H, W):
        island_allow_s = allowed_mag_full
    else:
        island_allow_s = cv2.resize(allowed_mag_full, (Wr, Hr), interpolation=cv2.INTER_AREA) / max(sx, sy)

    # cv2.remap temel koordinat ızgaraları (bir kez hazırlanır)
    base_x_s = np.broadcast_to(np.arange(Wr, dtype=np.float32)[None, :], (Hr, Wr))
    base_y_s = np.broadcast_to(np.arange(Hr, dtype=np.float32)[:, None], (Hr, Wr))
    base_x_full = np.broadcast_to(np.arange(W, dtype=np.float32)[None, :], (H, W))
    base_y_full = np.broadcast_to(np.arange(H, dtype=np.float32)[:, None], (H, W))

    # Tüm görünümleri çalışma çözünürlüğüne indir
    C_s_list: list[np.ndarray] = []
    W_s_list: list[np.ndarray] = []
    for k in range(K):
        cs, ws = _downsample_view(out_C[k], Wk[k], Hr, Wr)
        C_s_list.append(cs)
        W_s_list.append(ws)

    # Büyüyen referans bileşiği: sabit ref görünümüyle başlar
    ref_C_s = C_s_list[ref].copy()
    ref_W_s = W_s_list[ref].copy()

    pending = [k for k in range(K) if k != ref]
    aligned_count = 0
    flow_mags: list[float] = []

    while pending:
        # Mevcut referans bileşiğiyle en büyük örtüşmeye sahip görünümü seç (geçişli zincir desteği)
        ref_ok = (ref_W_s > OVERLAP_THRESH) & valid_s
        if not ref_ok.any():
            break

        best_k = -1
        best_cnt = 0
        for k in pending:
            cnt = int((ref_ok & (W_s_list[k] > OVERLAP_THRESH)).sum())
            if cnt > best_cnt:
                best_cnt = cnt
                best_k = k

        if best_k < 0 or best_cnt < MIN_OVERLAP_WORK_PX:
            break

        pending.remove(best_k)
        mov_C_s = C_s_list[best_k]
        mov_W_s = W_s_list[best_k]
        overlap_s = ref_ok & (mov_W_s > OVERLAP_THRESH)

        # Zaten birebir aynıysa akış sıfır — hızlı geçiş (yine de bileşiğe katılabilir)
        max_diff = float(np.abs(ref_C_s[overlap_s] - mov_C_s[overlap_s]).max())
        if max_diff < 1e-6:
            better = (mov_W_s > ref_W_s) & valid_s
            if better.any():
                ref_C_s[better] = mov_C_s[better]
                ref_W_s[better] = mov_W_s[better]
            continue

        mov_seen_s = (mov_W_s > OVERLAP_THRESH) & valid_s
        pair = _prepare_gray_pair(ref_C_s, mov_C_s, ref_ok, mov_seen_s, overlap_s)
        if pair is None:
            continue
        ref_u8, mov_u8 = pair

        # 1. Yoğun 2B optik akış tahmini
        raw_flow = _estimate_flow(ref_u8, mov_u8)

        # 2. Örtüşme dışı maskeleme, normalize Gauss yayılımı, yumuşatma ve büyüklük kırpma
        w_ov = np.where(overlap_s, np.minimum(ref_W_s, mov_W_s), 0.0).astype(np.float32)
        fx_s, fy_s = _regularize_flow(raw_flow, w_ov, sigma_s, max_px_x, max_px_y)

        # Çalışma çözünürlüğünde de ada sınırlarını sıfırla ki fotometrik test gerçek bükümü ölçsün
        mag_s = np.hypot(fx_s, fy_s)
        clamp_s = np.where(mag_s > 1e-6, np.minimum(1.0, island_allow_s / np.maximum(mag_s, 1e-6)), 0.0).astype(np.float32)
        fx_s = fx_s * clamp_s
        fy_s = fy_s * clamp_s

        # 3. Fotometrik doğrulama: hata düşmüyorsa akışı reddet (sıfırla)
        fx_g, fy_g, warped_C_s, warped_W_s, accepted = _photometric_gate(
            ref_C_s,
            mov_C_s,
            mov_W_s,
            overlap_s,
            fx_s,
            fy_s,
            base_x_s,
            base_y_s,
            sigma_s,
        )
        if not accepted:
            continue

        # 4. Tam çözünürlüğe büyüt ve kesin UV ada sınır korumasını uygula
        if (Hr, Wr) != (H, W):
            fx_full = cv2.resize(fx_g, (W, H), interpolation=cv2.INTER_LINEAR) * sx
            fy_full = cv2.resize(fy_g, (W, H), interpolation=cv2.INTER_LINEAR) * sy
        else:
            fx_full = fx_g
            fy_full = fy_g

        mag_full = np.hypot(fx_full, fy_full)
        scale_full = np.where(
            mag_full > 1e-6,
            np.minimum(1.0, allowed_mag_full / np.maximum(mag_full, 1e-6)),
            0.0,
        ).astype(np.float32)
        fx_full = (fx_full * scale_full).astype(np.float32)
        fy_full = (fy_full * scale_full).astype(np.float32)

        # 5. Tam çözünürlükte Ck[best_k] ve Wk[best_k] bükme (Wk yerinde güncellenir)
        warped_C, warped_W = _warp_grid(
            out_C[best_k],
            Wk[best_k],
            fx_full,
            fy_full,
            base_x_full,
            base_y_full,
            preserve_mask=preserve_full,
        )
        out_C[best_k] = warped_C
        if Wk[best_k].flags.writeable and Wk[best_k].shape == (H, W):
            Wk[best_k][...] = warped_W.astype(Wk[best_k].dtype, copy=False)
        elif isinstance(Wk, list):
            Wk[best_k] = warped_W

        # Referans bileşiğini hizalanmış yeni görünümle (daha güçlü olduğu texel'lerde) zenginleştir
        better = (warped_W_s > ref_W_s) & valid_s
        if better.any():
            ref_C_s[better] = warped_C_s[better]
            ref_W_s[better] = warped_W_s[better]

        aligned_count += 1
        ov_mag = mag_full[valid_b & (warped_W > OVERLAP_THRESH)]
        if ov_mag.size > 0:
            flow_mags.append(float(ov_mag.mean()))

    if log is not None:
        dt = time.perf_counter() - t0
        avg_f = float(np.mean(flow_mags)) if flow_mags else 0.0
        log(f"[uv_align] K={K}, ref={ref}, {aligned_count}/{K - 1} görünüm hizalandı, ort. akış={avg_f:.2f} px, {dt:.2f} s")

    return out_C
