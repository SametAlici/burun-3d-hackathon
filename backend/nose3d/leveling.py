"""Küresel afin renk eşitleme (Global Affine Seam Leveling).

Çoklu görünüm UV doku pişirmede her kameranın pozlama/beyaz dengesi farkını
tüm örtüşen görünüm çiftleri üzerinde ortaklaşa (en küçük kareler + Huber IRLS)
çözerek dikiş kenarlarındaki renk sıçramalarını giderir.

``bake_texture`` (``backend/nose3d/texture.py``) içinde kullanım:
Mevcut tek-referans kazanç bloğunu (``for k in range(len(slots)): ...``)
aşağıdaki çağrıyla değiştirin::

    from .leveling import level_views

    ref = slots.index("front") if "front" in slots else 0
    C = level_views(C, Wt, ref=ref)
"""
from __future__ import annotations

import math

import torch

OVERLAP_THRESH: float = 0.15
GAIN_MIN: float = 0.7
GAIN_MAX: float = 1.4
BIAS_MIN: float = -0.12
BIAS_MAX: float = 0.12


def _sample_pair_indices(
    both: torch.Tensor,
    count: int,
    min_overlap: int,
    max_samples: int,
) -> torch.Tensor:
    """Örtüşen texel maskesinden en fazla ``max_samples`` indeks seçer.

    Büyük ``T`` değerlerinde (ör. 3M texel) tüm maske üzerinde ``nonzero``
    çağırmamak için önce adımlı (strided) tarama yapar; periyodik örtüşme
    nedeniyle yetersiz örnek gelirse tam taramaya düşer.
    """
    if count <= max_samples:
        return torch.nonzero(both, as_tuple=False).squeeze(-1)

    stride = max(1, count // max_samples)
    idx = torch.nonzero(both[::stride], as_tuple=False).squeeze(-1) * stride
    if idx.numel() < min(min_overlap, max_samples):
        idx = torch.nonzero(both, as_tuple=False).squeeze(-1)
    if idx.numel() > max_samples:
        pick = torch.linspace(0, idx.numel() - 1, max_samples, device=both.device).long()
        idx = idx[pick]
    return idx


@torch.no_grad()
def fit_leveling_params(
    C: torch.Tensor,
    Wt: torch.Tensor,
    ref: int,
    min_overlap: int = 200,
    reg: float = 5e-4,
    overlap_thresh: float = OVERLAP_THRESH,
    iters: int = 3,
    huber_delta: float = 0.04,
    max_samples: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor, list[bool]]:
    """Görünümler arası küresel afin parametreleri ``(g, b)`` çözer.

    Model (her ``k != ref`` görünümü ve kanal ``c ∈ {0, 1, 2}`` için):
        ``c' = g[k, c] * c + b[k, c]``
    Referans görünüm sabitlenir: ``g[ref] = 1``, ``b[ref] = 0``.

    Dönüş:
        ``(gains, biases, has_edge)``:
        - ``gains``: ``(K, 3)`` tensör, ``[0.7, 1.4]`` aralığına kırpılmış.
        - ``biases``: ``(K, 3)`` tensör, ``[-0.12, 0.12]`` aralığına kırpılmış.
        - ``has_edge``: uzunluk ``K`` bool listesi; en az bir geçerli örtüşme
          çiftine katılan görünümler için ``True``.
    """
    if C.ndim != 3 or C.shape[2] != 3:
        raise ValueError(f"C (K, T, 3) boyutunda olmalıdır, gelen: {tuple(C.shape)}")
    if Wt.ndim != 2 or Wt.shape != C.shape[:2]:
        raise ValueError(f"Wt (K, T) boyutunda olmalıdır, gelen: {tuple(Wt.shape)}")
    if min_overlap < 1:
        raise ValueError(f"min_overlap >= 1 olmalıdır, gelen: {min_overlap}")
    if reg < 0.0:
        raise ValueError(f"reg >= 0 olmalıdır, gelen: {reg}")
    if iters < 0:
        raise ValueError(f"iters >= 0 olmalıdır, gelen: {iters}")
    if huber_delta <= 0.0:
        raise ValueError(f"huber_delta > 0 olmalıdır, gelen: {huber_delta}")
    if max_samples < 1:
        raise ValueError(f"max_samples >= 1 olmalıdır, gelen: {max_samples}")

    K, T, _ = C.shape
    dev = C.device
    gains = torch.ones((K, 3), dtype=C.dtype, device=dev)
    biases = torch.zeros((K, 3), dtype=C.dtype, device=dev)
    has_edge = [False] * K

    if K == 0:
        return gains, biases, has_edge

    if ref < 0:
        ref += K
    if not (0 <= ref < K):
        raise ValueError(f"Geçersiz ref indeksi: {ref} (K={K})")

    if K == 1 or T == 0:
        return gains, biases, has_edge

    Wt_dev = Wt if Wt.device == dev else Wt.to(device=dev)

    # min(Wt[i], Wt[j]) > overlap_thresh  <=>  (Wt[i] > overlap_thresh) & (Wt[j] > overlap_thresh)
    active = Wt_dev > overlap_thresh  # (K, T) bool

    # Geçerli örtüşen görünüm çiftlerini ve örneklerini topla
    # Her eleman: (i, j, ci (N,3) float64, cj (N,3) float64, w_base (N,1) float64)
    pairs: list[tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for i in range(K):
        ai = active[i]
        for j in range(i + 1, K):
            both = ai & active[j]
            count = int(both.sum().item())
            if count < min_overlap:
                continue
            idx = _sample_pair_indices(both, count, min_overlap, max_samples)
            if idx.numel() == 0:
                continue
            ci = C[i, idx].to(torch.float64)
            cj = C[j, idx].to(torch.float64)
            wij = torch.minimum(Wt_dev[i, idx], Wt_dev[j, idx]).to(torch.float64)
            wsum = wij.sum()
            if float(wsum.item()) <= 0.0:
                continue
            # Çift ağırlığını örnek sayısından bağımsız ölçekle; büyük örtüşmelere ölçülü öncelik ver
            pair_scale = min(math.sqrt(count / float(min_overlap)), 4.0)
            w_base = (wij / wsum * pair_scale).unsqueeze(-1)  # (N, 1)
            pairs.append((i, j, ci, cj, w_base))
            has_edge[i] = True
            has_edge[j] = True

    if not pairs:
        return gains, biases, has_edge

    # Bilinmeyen görünüm eşlemesi: k != ref -> u in [0, M-1]
    unknown_views = [k for k in range(K) if k != ref]
    u_map = {k: u for u, k in enumerate(unknown_views)}
    M = len(unknown_views)
    dim = 2 * M

    g_cur = torch.ones((K, 3), dtype=torch.float64, device=dev)
    b_cur = torch.zeros((K, 3), dtype=torch.float64, device=dev)

    # Tikhonov regülarizasyonu (g=1, b=0 yönünde); reg=0 ise sayısal tekillik koruması
    reg_eff = max(float(reg), 1e-9)
    diag_idx = torch.arange(dim, device=dev)
    g_idx = torch.arange(0, dim, 2, device=dev)

    # 0. adım: başlangıç ağırlıklı en küçük kareler; ardından `iters` kez Huber IRLS
    for step in range(iters + 1):
        A = torch.zeros((3, dim, dim), dtype=torch.float64, device=dev)
        y = torch.zeros((3, dim), dtype=torch.float64, device=dev)

        for i, j, ci, cj, w_base in pairs:
            if step == 0:
                # Afin dönüşümden bağımsız başlangıç Huber ağırlığı: medyan/MAD ile
                # normalize edilen değerler içsel piksellerde z_i ≈ z_j verir; kaba
                # aykırılar (kirpik/saç/parlama) daha 0. adımda bastırılır.
                med_i = ci.median(dim=0).values
                med_j = cj.median(dim=0).values
                mad_i = (ci - med_i).abs().median(dim=0).values
                mad_j = (cj - med_j).abs().median(dim=0).values
                nonflat = (mad_i > 1e-3) & (mad_j > 1e-3)
                zi = (ci - med_i) / mad_i.clamp(min=1e-3)
                zj = (cj - med_j) / mad_j.clamp(min=1e-3)
                zdiff = (zi - zj).abs()
                zdelta = (1.4826 * zdiff.median(dim=0).values).clamp(min=0.05, max=1.5)
                huber_z = zdelta / zdiff.clamp(min=zdelta)
                huber_z = torch.where(zdiff > (6.0 * zdelta).clamp(min=1.5), torch.zeros_like(huber_z), huber_z)

                # Düz renkli (varyanssız) kanallarda ham fark üzerinden geniş Huber'e düş
                diff = ci - cj
                abs_dev = (diff - diff.median(dim=0).values).abs()
                delta0 = (2.5 * 1.4826 * abs_dev.median(dim=0).values).clamp(min=huber_delta)
                huber_flat = delta0 / abs_dev.clamp(min=delta0)

                huber = torch.where(nonflat, huber_z, huber_flat)
                w = w_base * huber
            else:
                res = (g_cur[i] * ci + b_cur[i]) - (g_cur[j] * cj + b_cur[j])
                abs_res = res.abs()
                # Uyarlanabilir MAD ölçeğiyle Huber ağırlığı + kaba aykırı kapısı:
                # içsel gürültüde pürüzsüz Huber davranır, 6σ üstü hizasız aykırıları sıfırlar
                mad = abs_res.median(dim=0).values
                delta = (1.4826 * mad).clamp(min=min(1e-3, huber_delta), max=huber_delta)
                huber = delta / abs_res.clamp(min=delta)
                gate = (6.0 * delta).clamp(min=2.0 * huber_delta)
                huber = torch.where(abs_res > gate, torch.zeros_like(huber), huber)
                w = w_base * huber

            s_ii = (w * ci * ci).sum(dim=0)
            s_i1 = (w * ci).sum(dim=0)
            s_jj = (w * cj * cj).sum(dim=0)
            s_j1 = (w * cj).sum(dim=0)
            s_ij = (w * ci * cj).sum(dim=0)
            s_11 = w.sum(dim=0)

            if i == ref:
                uj = 2 * u_map[j]
                A[:, uj, uj] += s_jj
                A[:, uj, uj + 1] += s_j1
                A[:, uj + 1, uj] += s_j1
                A[:, uj + 1, uj + 1] += s_11
                y[:, uj] += s_ij
                y[:, uj + 1] += s_i1
            elif j == ref:
                ui = 2 * u_map[i]
                A[:, ui, ui] += s_ii
                A[:, ui, ui + 1] += s_i1
                A[:, ui + 1, ui] += s_i1
                A[:, ui + 1, ui + 1] += s_11
                y[:, ui] += s_ij
                y[:, ui + 1] += s_j1
            else:
                ui = 2 * u_map[i]
                uj = 2 * u_map[j]
                A[:, ui, ui] += s_ii
                A[:, ui, ui + 1] += s_i1
                A[:, ui + 1, ui] += s_i1
                A[:, ui + 1, ui + 1] += s_11

                A[:, uj, uj] += s_jj
                A[:, uj, uj + 1] += s_j1
                A[:, uj + 1, uj] += s_j1
                A[:, uj + 1, uj + 1] += s_11

                A[:, ui, uj] -= s_ij
                A[:, ui, uj + 1] -= s_i1
                A[:, ui + 1, uj] -= s_j1
                A[:, ui + 1, uj + 1] -= s_11

                A[:, uj, ui] -= s_ij
                A[:, uj, ui + 1] -= s_j1
                A[:, uj + 1, ui] -= s_i1
                A[:, uj + 1, ui + 1] -= s_11

        # Tikhonov regülarizasyonu: reg * ((g - 1)^2 + b^2)
        A[:, diag_idx, diag_idx] += reg_eff
        y[:, g_idx] += reg_eff

        # Örtüşmesiz görünümleri tam (g=1, b=0) olarak kilitle
        for k, u in u_map.items():
            if not has_edge[k]:
                idx_u = 2 * u
                A[:, idx_u, idx_u] = 1.0
                A[:, idx_u + 1, idx_u + 1] = 1.0
                y[:, idx_u] = 1.0
                y[:, idx_u + 1] = 0.0

        sol = torch.linalg.solve(A, y.unsqueeze(-1)).squeeze(-1)  # (3, 2M)

        for k, u in u_map.items():
            if not has_edge[k]:
                continue
            g_cur[k] = sol[:, 2 * u].clamp(GAIN_MIN, GAIN_MAX)
            b_cur[k] = sol[:, 2 * u + 1].clamp(BIAS_MIN, BIAS_MAX)

    gains = g_cur.to(dtype=C.dtype)
    biases = b_cur.to(dtype=C.dtype)
    gains[ref] = 1.0
    biases[ref] = 0.0
    return gains, biases, has_edge


@torch.no_grad()
def level_views(
    C: torch.Tensor,
    Wt: torch.Tensor,
    ref: int,
    min_overlap: int = 200,
    reg: float = 5e-4,
    overlap_thresh: float = OVERLAP_THRESH,
    iters: int = 3,
    huber_delta: float = 0.04,
    max_samples: int = 4096,
) -> torch.Tensor:
    """Çoklu görünüm UV texel renklerini küresel afin modelle (Huber IRLS) eşitler.

    Her ``k != ref`` görünümü ve her renk kanalı için ``c' = g * c + b`` modeli
    tüm örtüşen görünüm çiftleri (``min(Wt[i], Wt[j]) > 0.15`` ve en az
    ``min_overlap`` texel) üzerinde ortaklaşa çözülür. Referans görünüm
    (``g = 1, b = 0``) ve hiç örtüşmesi olmayan görünümler değiştirilmez.
    Kazanç ``[0.7, 1.4]``, sapma (bias) ``[-0.12, 0.12]``, çıktı renkleri
    ``[0, 1]`` aralığına kırpılır.

    ``backend/nose3d/texture.py`` (``bake_texture``) entegrasyonu:
        Mevcut kazanç bloğu (``ref = slots.index("front") ...``) yerine::

            from .leveling import level_views

            ref = slots.index("front") if "front" in slots else 0
            C = level_views(C, Wt, ref=ref)

    Argümanlar:
        C: ``(K, T, 3)`` görünüm başına texel renkleri (``[0, 1]``, CPU veya CUDA).
        Wt: ``(K, T)`` görünüm başına texel ağırlıkları (``>= 0``).
        ref: Referans görünüm indeksi (genellikle ``"front"``).
        min_overlap: Bir çiftin denkleme girmesi için gereken en az örtüşen texel sayısı.
        reg: ``g = 1, b = 0`` yönünde Tikhonov regülarizasyon katsayısı.
        overlap_thresh: Örtüşme ağırlık eşiği (``min(Wt_i, Wt_j) > overlap_thresh``).
        iters: Huber IRLS yeniden ağırlıklandırma yineleme sayısı (2–3 önerilir).
        huber_delta: Huber eşiği; kirpik/saç gibi hizasız aykırı texel'leri bastırır.
        max_samples: Çift başına örneklenecek en fazla texel sayısı (hız/bellek kontrolü).

    Dönüş:
        Renkleri eşitlenmiş ``(K, T, 3)`` yeni tensör (girdi ``C`` değiştirilmez).
    """
    gains, biases, has_edge = fit_leveling_params(
        C,
        Wt,
        ref=ref,
        min_overlap=min_overlap,
        reg=reg,
        overlap_thresh=overlap_thresh,
        iters=iters,
        huber_delta=huber_delta,
        max_samples=max_samples,
    )

    K = C.shape[0]
    if K <= 1 or C.shape[1] == 0:
        return C.clone()

    ref_idx = ref + K if ref < 0 else ref
    out = torch.empty_like(C)
    for k in range(K):
        if k == ref_idx or not has_edge[k]:
            out[k].copy_(C[k])
        else:
            # Ara (K, T, 3) kopyası açmadan görünüm başına yerinde uygula (düşük bellek)
            torch.mul(C[k], gains[k], out=out[k])
            out[k].add_(biases[k])
            out[k].clamp_(0.0, 1.0)
    return out
