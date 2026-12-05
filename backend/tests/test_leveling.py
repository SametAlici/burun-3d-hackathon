"""Küresel afin renk eşitleme (level_views) birim ve performans testleri."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nose3d.leveling import (  # noqa: E402
    BIAS_MAX,
    BIAS_MIN,
    GAIN_MAX,
    GAIN_MIN,
    fit_leveling_params,
    level_views,
)


def _make_base_colors(gen: torch.Generator, T: int) -> torch.Tensor:
    """Farklı parlaklık ve renk kanallarına sahip sentetik UV renkleri [0.18, 0.82]."""
    return 0.18 + 0.64 * torch.rand((T, 3), generator=gen, dtype=torch.float32)


def test_recovers_gains_and_biases_with_outliers_and_transitive_chain():
    """Bilinen kazanç/sapma + %5 aykırı değerlerle (doğrudan ve geçişli örtüşme) 0.02 içinde geri kazanım."""
    gen = torch.Generator().manual_seed(42)
    K, T = 5, 20_000
    ref = 1  # ref != 0 durumunu da doğrula

    base = _make_base_colors(gen, T)

    # Görünüm 0 ↔ 1 (ref) ↔ 2 ↔ 3 (3 yalnızca 2 ile örtüşür, ref ile örtüşmez!)
    # Görünüm 4: diğerleriyle örtüşmesi yok
    Wt = torch.zeros((K, T), dtype=torch.float32)
    Wt[0, 0:8_000] = 0.8
    Wt[1, 3_000:13_000] = 0.9     # ref: 0 ile [3000:8000], 2 ile [8000:13000]
    Wt[2, 8_000:17_000] = 0.75    # 1 (ref) ve 3 ile örtüşür
    Wt[3, 13_500:19_500] = 0.85   # YALNIZCA 2 ile örtüşür (geçişli zincir)
    Wt[4, 19_500:20_000] = 0.7    # Hiçbir görünümle örtüşmez

    # İstenen düzeltme: base = g_true * C[k] + b_true  =>  C[k] = (base - b_true) / g_true
    g_true = torch.tensor(
        [
            [1.22, 0.88, 1.15],
            [1.00, 1.00, 1.00],  # ref
            [0.82, 1.18, 0.92],
            [1.28, 0.84, 1.10],  # geçişli (ref'e yalnız 2 üzerinden bağlı)
            [1.00, 1.00, 1.00],  # örtüşmesiz
        ],
        dtype=torch.float32,
    )
    b_true = torch.tensor(
        [
            [-0.06, 0.05, -0.04],
            [0.00, 0.00, 0.00],   # ref
            [0.07, -0.05, 0.04],
            [-0.08, 0.06, -0.03],
            [0.00, 0.00, 0.00],
        ],
        dtype=torch.float32,
    )

    C = torch.empty((K, T, 3), dtype=torch.float32)
    for k in range(K):
        C[k] = ((base - b_true[k]) / g_true[k]).clamp(0.0, 1.0)
    # Örtüşmesiz görünüme farklı rastgele renk ver
    C[4] = torch.rand((T, 3), generator=gen, dtype=torch.float32)

    # %5 aykırı değer (hizasız kirpik/saç/parlama benzetimi: tek yönlü koyu ve parlak uçlar)
    inlier_mask = torch.ones((K, T), dtype=torch.bool)
    for k in (0, 2, 3):
        n_out = int(0.05 * T)
        perm = torch.randperm(T, generator=gen)[:n_out]
        inlier_mask[k, perm] = False
        half = n_out // 2
        C[k, perm[:half]] = 0.0   # koyu kirpik/saç aykırıları
        C[k, perm[half:]] = 1.0   # parlak yansıma aykırıları

    C_orig = C.clone()
    gains, biases, has_edge = fit_leveling_params(C, Wt, ref=ref)
    leveled = level_views(C, Wt, ref=ref)

    # Girdi tensörü değiştirilmemiş olmalı
    assert torch.equal(C, C_orig)
    assert leveled.shape == C.shape
    assert leveled.dtype == C.dtype
    assert leveled.device == C.device

    # Referans ve örtüşmesiz görünümler birebir aynı kalmalı
    assert torch.equal(leveled[ref], C[ref])
    assert torch.equal(leveled[4], C[4])
    assert has_edge == [True, True, True, True, False]

    # Kazanç ve sapma 0.02 içinde geri kazanılmalı
    for k in (0, 2, 3):
        g_err = (gains[k] - g_true[k]).abs().max().item()
        b_err = (biases[k] - b_true[k]).abs().max().item()
        assert g_err < 0.02, f"Görünüm {k} kazanç hatası fazla: {g_err:.4f} ({gains[k]} vs {g_true[k]})"
        assert b_err < 0.02, f"Görünüm {k} sapma hatası fazla: {b_err:.4f} ({biases[k]} vs {b_true[k]})"

        # İçsel (inlier) texel'lerde renk hatası da çok düşük olmalı
        vis = (Wt[k] > 0.15) & inlier_mask[k]
        col_err = (leveled[k, vis] - base[vis]).abs().mean().item()
        assert col_err < 0.01, f"Görünüm {k} ortalama renk hatası fazla: {col_err:.4f}"


def test_robust_against_onesided_dark_outliers():
    """Tüm %5 aykırılar tek yönlü koyu (ör. siyah kirpik) olsa bile Huber IRLS 0.02 içinde kalır."""
    gen = torch.Generator().manual_seed(123)
    T = 15_000
    base = _make_base_colors(gen, T)
    Wt = torch.full((2, T), 0.85, dtype=torch.float32)

    g_true = torch.tensor([1.18, 0.86, 1.07], dtype=torch.float32)
    b_true = torch.tensor([-0.05, 0.06, -0.04], dtype=torch.float32)

    C = torch.stack([base, ((base - b_true) / g_true).clamp(0.0, 1.0)], dim=0)

    # %5 tek yönlü siyah aykırı değer (yalnız 1. görünümde)
    n_out = int(0.05 * T)
    out_idx = torch.randperm(T, generator=gen)[:n_out]
    C[1, out_idx] = 0.0

    # Huber IRLS ile geri kazanım
    gains, biases, _ = fit_leveling_params(C, Wt, ref=0)
    assert (gains[1] - g_true).abs().max().item() < 0.02
    assert (biases[1] - b_true).abs().max().item() < 0.02

    # Karşılaştırma: ağırlıksız saf EKK tek yönlü %5 aykırılarda belirgin sapma yaşar
    x = C[1].double()
    y = C[0].double()
    xm, ym = x.mean(0), y.mean(0)
    g_ols = ((x - xm) * (y - ym)).sum(0) / ((x - xm) ** 2).sum(0)
    b_ols = ym - g_ols * xm
    err_irls = (gains[1] - g_true).abs().max().item() + (biases[1] - b_true).abs().max().item()
    err_ols = (g_ols.float() - g_true).abs().max().item() + (b_ols.float() - b_true).abs().max().item()
    assert err_irls < err_ols * 0.25


def test_skin_tone_narrow_range_with_outliers():
    """Dar dinamik aralıklı cilt tonlarında [0.35, 0.75] %5 uç aykırıyla 0.02 içinde geri kazanım."""
    gen = torch.Generator().manual_seed(2026)
    K, T = 4, 16_000
    base = 0.35 + 0.40 * torch.rand((T, 3), generator=gen, dtype=torch.float32)

    Wt = torch.zeros((K, T), dtype=torch.float32)
    Wt[0, 0:10_000] = 0.9    # ref
    Wt[1, 2_000:13_000] = 0.8
    Wt[2, 5_000:16_000] = 0.75
    Wt[3, 10_500:16_000] = 0.85  # yalnızca 1 ve 2 ile örtüşür

    g_true = torch.tensor(
        [
            [1.00, 1.00, 1.00],
            [1.20, 0.87, 1.12],
            [0.85, 1.15, 0.90],
            [1.25, 0.82, 1.08],
        ],
        dtype=torch.float32,
    )
    b_true = torch.tensor(
        [
            [0.00, 0.00, 0.00],
            [-0.05, 0.04, -0.03],
            [0.06, -0.04, 0.03],
            [-0.07, 0.05, -0.02],
        ],
        dtype=torch.float32,
    )

    C = torch.empty((K, T, 3), dtype=torch.float32)
    for k in range(K):
        C[k] = ((base - b_true[k]) / g_true[k]).clamp(0.0, 1.0)
    for k in (1, 2, 3):
        perm = torch.randperm(T, generator=gen)[: int(0.05 * T)]
        half = len(perm) // 2
        C[k, perm[:half]] = 0.0
        C[k, perm[half:]] = 1.0

    gains, biases, _ = fit_leveling_params(C, Wt, ref=0)
    leveled = level_views(C, Wt, ref=0)
    assert torch.equal(leveled[0], C[0])
    for k in (1, 2, 3):
        assert (gains[k] - g_true[k]).abs().max().item() < 0.02
        assert (biases[k] - b_true[k]).abs().max().item() < 0.02


def test_ref_and_insufficient_overlap_unchanged():
    """Referans görünüm, örtüşmesiz görünüm ve min_overlap altındaki görünüm değiştirilmez."""
    gen = torch.Generator().manual_seed(7)
    K, T = 4, 2_000
    C = torch.rand((K, T, 3), generator=gen, dtype=torch.float32)
    Wt = torch.zeros((K, T), dtype=torch.float32)

    # 0 (ref) ve 1 arasında bol örtüşme (1000 texel > 200)
    Wt[0, :1000] = 0.8
    Wt[1, :1000] = 0.8
    # 2 ile 0 arasında yalnız 150 texel (< min_overlap=200)
    Wt[2, :150] = 0.8
    # 3 ile 0 arasında ağırlık eşik altında (0.14 <= 0.15)
    Wt[3, :1000] = 0.14

    out = level_views(C, Wt, ref=0, min_overlap=200)
    assert torch.equal(out[0], C[0])
    assert torch.equal(out[2], C[2])
    assert torch.equal(out[3], C[3])


def test_clamping_limits_and_output_range():
    """Aşırı pozlama farkları g∈[0.7, 1.4], b∈[-0.12, 0.12] ve renkler [0, 1] ile sınırlanır."""
    gen = torch.Generator().manual_seed(99)
    T = 4_000
    x = 0.2 + 0.5 * torch.rand((T, 3), generator=gen, dtype=torch.float32)
    # Aşırı yüksek kazanç (~2.2) ve aşırı düşük kazanç (~0.4) gerektiren sentetik görünümler
    C = torch.stack(
        [
            x,
            (x * 0.45).clamp(0.0, 1.0),       # g ~ 2.22 -> 1.4'e kırpılmalı
            (x * 2.2 + 0.3).clamp(0.0, 1.0),  # g ~ 0.45, b ~ -0.14 -> 0.7 ve -0.12'ye kırpılmalı
        ],
        dim=0,
    )
    Wt = torch.full((3, T), 0.9, dtype=torch.float32)

    gains, biases, _ = fit_leveling_params(C, Wt, ref=0)
    assert float(gains.min()) >= GAIN_MIN - 1e-6
    assert float(gains.max()) <= GAIN_MAX + 1e-6
    assert float(biases.min()) >= BIAS_MIN - 1e-6
    assert float(biases.max()) <= BIAS_MAX + 1e-6

    out = level_views(C, Wt, ref=0)
    assert float(out.min()) >= 0.0
    assert float(out.max()) <= 1.0


def test_flat_color_and_edge_cases():
    """Sabit renkli (tekil) örtüşme, tek görünüm, boş texel ve geçersiz argümanlar güvenli işlenir."""
    # Sabit renkli örtüşme: Tikhonov sayesinde NaN/Inf üretmemeli ve referansa yaklaşmalı
    T = 500
    C_flat = torch.stack(
        [
            torch.full((T, 3), 0.60, dtype=torch.float32),
            torch.full((T, 3), 0.50, dtype=torch.float32),
        ],
        dim=0,
    )
    Wt_flat = torch.full((2, T), 0.8, dtype=torch.float32)
    out_flat = level_views(C_flat, Wt_flat, ref=0)
    assert torch.isfinite(out_flat).all()
    assert abs(float(out_flat[1].mean()) - 0.60) < 0.02

    # Tek görünüm
    C1 = torch.rand((1, 100, 3))
    W1 = torch.ones((1, 100))
    assert torch.equal(level_views(C1, W1, ref=0), C1)

    # Boş texel
    C0 = torch.empty((3, 0, 3))
    W0 = torch.empty((3, 0))
    assert level_views(C0, W0, ref=0).shape == (3, 0, 3)

    # Negatif ref indeksi ve float64 veri tipi koruması
    C_f64 = C_flat.double()
    W_f64 = Wt_flat.double()
    out_f64 = level_views(C_f64, W_f64, ref=-1)
    assert out_f64.dtype == torch.float64
    assert torch.equal(out_f64[-1], C_f64[-1])

    # Hatalı ref
    with pytest.raises(ValueError):
        level_views(C_flat, Wt_flat, ref=5)


def test_performance_k8_t3m_under_budget():
    """K=8, T=3_000_000 boyutunda CPU (ve varsa CUDA) üzerinde < 0.3 sn hedefi."""
    K, T = 8, 3_000_000
    # Hızlı sentetik kurulum (gerçekçi kısmi örtüşme deseni)
    C = torch.full((K, T, 3), 0.5, dtype=torch.float32)
    Wt = torch.zeros((K, T), dtype=torch.float32)
    # Her görünüm ~%50 kapsama sahip olsun, komşularla bolca örtüşsün
    span = T // 2
    step = (T - span) // (K - 1)
    for k in range(K):
        s = k * step
        Wt[k, s : s + span] = 0.7
        C[k, s : s + span, 0] = 0.45 + 0.02 * k

    # İlk çalıştırma (ısınma) + ölçüm
    _ = level_views(C, Wt, ref=0)
    t0 = time.perf_counter()
    out = level_views(C, Wt, ref=0)
    elapsed = time.perf_counter() - t0
    assert out.shape == (K, T, 3)
    assert elapsed < 0.3, f"CPU süresi sınırı aştı: {elapsed:.3f} sn (hedef < 0.3 sn)"

    if torch.cuda.is_available():
        C_g = C.cuda()
        W_g = Wt.cuda()
        _ = level_views(C_g, W_g, ref=0)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out_g = level_views(C_g, W_g, ref=0)
        torch.cuda.synchronize()
        elapsed_g = time.perf_counter() - t0
        assert out_g.device.type == "cuda"
        assert elapsed_g < 0.3, f"CUDA süresi sınırı aştı: {elapsed_g:.3f} sn"
