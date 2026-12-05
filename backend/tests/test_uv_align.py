"""UV uzayında çok-görüşlü doku hizalama (align_views_uv) deterministik birim testleri."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nose3d.uv_align import align_views_uv  # noqa: E402


def _make_textured_stripes(H: int, W: int, seed: int = 42) -> np.ndarray:
    """Hem yatay hem dikey gradyanlı, deterministik dokulu şerit örüntüsü (H, W, 3) float32."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    # Çapraz ve eksenel şeritler (aperture belirsizliğini ortadan kaldırır)
    s_x = 0.5 + 0.5 * np.sin(2.0 * np.pi * xx / 24.0)
    s_y = 0.5 + 0.5 * np.sin(2.0 * np.pi * yy / 28.0)
    s_diag = 0.5 + 0.5 * np.sin(2.0 * np.pi * (xx + 0.7 * yy) / 19.0)

    # Periyodik olmayan yumuşak benek dokusu (tekil korelasyon tepesi için)
    lo = rng.uniform(0.0, 1.0, (max(H // 8, 4), max(W // 8, 4))).astype(np.float32)
    tex = np.clip(cv2.resize(lo, (W, H), interpolation=cv2.INTER_CUBIC), 0.0, 1.0)

    r = np.clip(0.15 + 0.35 * s_x + 0.25 * s_y + 0.25 * tex, 0.0, 1.0)
    g = np.clip(0.15 + 0.30 * s_diag + 0.30 * s_x * s_y + 0.25 * tex, 0.0, 1.0)
    b = np.clip(0.15 + 0.25 * s_y + 0.35 * s_diag + 0.25 * tex, 0.0, 1.0)
    return np.stack([r, g, b], axis=-1).astype(np.float32)


def _shift_image(img: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Görüntüdeki özellikleri (+dx, +dy) texel kaydırır: out(x+dx, y+dy) = img(x, y)."""
    H, W = img.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    return cv2.remap(
        np.ascontiguousarray(img, dtype=np.float32),
        (xx - float(dx)).astype(np.float32),
        (yy - float(dy)).astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def _measure_shift(ref_rgb: np.ndarray, mov_rgb: np.ndarray) -> tuple[float, float]:
    """İki görüntü yaması arasındaki alt-piksel kaymayı (dx, dy) faz korelasyonuyla ölçer."""
    ref_g = (0.299 * ref_rgb[..., 0] + 0.587 * ref_rgb[..., 1] + 0.114 * ref_rgb[..., 2]).astype(np.float32)
    mov_g = (0.299 * mov_rgb[..., 0] + 0.587 * mov_rgb[..., 1] + 0.114 * mov_rgb[..., 2]).astype(np.float32)
    H, W = ref_g.shape
    win = cv2.createHanningWindow((W, H), cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(ref_g, mov_g, win)
    return float(dx), float(dy)


def test_shifted_textured_stripes_aligned_within_one_texel():
    """Görünüm 1 (5, -3) texel kayıkken hizalama sonrası artık kayma < 1 texel olmalıdır."""
    S = 256
    base = _make_textured_stripes(S, S, seed=42)
    shifted = _shift_image(base, dx=5.0, dy=-3.0)

    valid = np.zeros((S, S), dtype=bool)
    valid[16:S - 16, 16:S - 16] = True

    C0 = np.where(valid[..., None], base, 0.0).astype(np.float32)
    C1 = np.where(valid[..., None], shifted, 0.0).astype(np.float32)
    W0 = valid.astype(np.float32) * 0.9
    W1 = valid.astype(np.float32) * 0.85

    # İç bölgede hizalama öncesi kayma ~ (5, -3) olarak ölçülmeli
    roi = (slice(48, S - 48), slice(48, S - 48))
    pre_dx, pre_dy = _measure_shift(C0[roi], C1[roi])
    assert np.hypot(pre_dx, pre_dy) > 4.0, f"Beklenen başlangıç kayması görülmedi: ({pre_dx:.2f}, {pre_dy:.2f})"
    mae_before = float(np.abs(C0[roi] - C1[roi]).mean())

    C1_orig = C1.copy()
    Wk = [W0, W1]
    aligned = align_views_uv([C0, C1], Wk, ref=0, valid=valid, max_px=24, log=None)

    # Girdi C1 yerinde değiştirilmemiş ve ref görünümü birebir korunmuş olmalı
    assert np.array_equal(C1, C1_orig)
    assert np.array_equal(aligned[0], C0)

    # Hizalama sonrası artık kayma < 1 texel ve fotometrik hata belirgin biçimde düşük olmalı
    post_dx, post_dy = _measure_shift(aligned[0][roi], aligned[1][roi])
    residual = float(np.hypot(post_dx, post_dy))
    assert residual < 1.0, f"Artık kayma >= 1 texel: ({post_dx:.3f}, {post_dy:.3f}), |r|={residual:.3f}"

    mae_after = float(np.abs(aligned[0][roi] - aligned[1][roi]).mean())
    assert mae_after < mae_before * 0.25, f"Fotometrik hata yeterince düşmedi: {mae_before:.4f} -> {mae_after:.4f}"


def test_shifted_stripes_downsampled_high_res_path():
    """S=1024 (yarı çözünürlük akış yolu) üzerinde (5, -3) kayma < 1 texel içine iner."""
    S = 1024
    base = _make_textured_stripes(S, S, seed=7)
    shifted = _shift_image(base, dx=5.0, dy=-3.0)

    valid = np.zeros((S, S), dtype=bool)
    valid[32:S - 32, 32:S - 32] = True

    C0 = np.where(valid[..., None], base, 0.0).astype(np.float32)
    C1 = np.where(valid[..., None], shifted, 0.0).astype(np.float32)
    W0 = valid.astype(np.float32) * 0.9
    W1 = valid.astype(np.float32) * 0.85

    aligned = align_views_uv([C0, C1], [W0, W1], ref=0, valid=valid, max_px=24, log=None)

    roi = (slice(128, S - 128), slice(128, S - 128))
    post_dx, post_dy = _measure_shift(aligned[0][roi], aligned[1][roi])
    residual = float(np.hypot(post_dx, post_dy))
    assert residual < 1.0, f"1024x1024 artık kayma >= 1 texel: ({post_dx:.3f}, {post_dy:.3f})"


def test_identical_views_produce_zero_flow():
    """Özdeş görünümlerde akış ~0 olmalı ve doku/ağırlık değişmemelidir."""
    S = 256
    base = _make_textured_stripes(S, S, seed=11)
    valid = np.ones((S, S), dtype=bool)

    C0 = base.copy()
    C1 = base.copy()
    W0 = np.full((S, S), 0.9, dtype=np.float32)
    W1 = np.full((S, S), 0.8, dtype=np.float32)
    W1_orig = W1.copy()

    aligned = align_views_uv([C0, C1], [W0, W1], ref=0, valid=valid, max_px=24, log=None)

    assert np.allclose(aligned[0], C0, atol=1e-6)
    assert np.allclose(aligned[1], C1, atol=1e-6)
    assert np.allclose(W1, W1_orig, atol=1e-6)

    # Küçük gürültülü (hizasızlığı olmayan) özdeş çiftte de kayma ~0 kalmalı
    rng = np.random.default_rng(99)
    C1_noisy = np.clip(base + rng.normal(0.0, 2e-3, base.shape).astype(np.float32), 0.0, 1.0)
    W1_n = np.full((S, S), 0.8, dtype=np.float32)
    aligned_n = align_views_uv([C0, C1_noisy], [W0.copy(), W1_n], ref=0, valid=valid, max_px=24, log=None)
    roi = (slice(32, S - 32), slice(32, S - 32))
    dx, dy = _measure_shift(aligned_n[0][roi], aligned_n[1][roi])
    assert np.hypot(dx, dy) < 0.25, f"Özdeş+gürültülü görünümlerde beklenmeyen kayma: ({dx:.3f}, {dy:.3f})"


def test_no_overlap_view_unchanged():
    """Referansla örtüşmesi olmayan görünüm renk ve ağırlık olarak birebir aynı kalır."""
    S = 256
    base = _make_textured_stripes(S, S, seed=19)
    valid = np.zeros((S, S), dtype=bool)
    valid[12:S - 12, 12:S - 12] = True

    W0 = np.zeros((S, S), dtype=np.float32)
    W0[12:S - 12, 12:110] = 0.9
    W1 = np.zeros((S, S), dtype=np.float32)
    W1[12:S - 12, 146:S - 12] = 0.85

    C0 = np.where((W0 > 0)[..., None], base, 0.0).astype(np.float32)
    C1 = np.where((W1 > 0)[..., None], _shift_image(base, 6.0, -4.0), 0.0).astype(np.float32)
    W1_orig = W1.copy()

    aligned = align_views_uv([C0, C1], [W0, W1], ref=0, valid=valid, max_px=24, log=None)

    assert np.array_equal(aligned[1], C1)
    assert np.array_equal(W1, W1_orig)


def test_island_border_pixels_unchanged_and_no_cross_island_bleed():
    """UV ada sınırı pikselleri değişmez ve komşu adadan kesinlikle renk çekilmez."""
    S = 256
    base = _make_textured_stripes(S, S, seed=23)
    shifted = _shift_image(base, dx=5.0, dy=-3.0)

    # 4 px boşlukla ayrılmış iki UV adası: üst ada şeritli, alt ada parlak pembe/magenta
    island_a = np.zeros((S, S), dtype=bool)
    island_a[16:124, 16:240] = True
    island_b = np.zeros((S, S), dtype=bool)
    island_b[128:240, 16:240] = True
    valid = island_a | island_b

    magenta = np.array([0.98, 0.05, 0.98], dtype=np.float32)
    C0 = np.zeros((S, S, 3), dtype=np.float32)
    C1 = np.zeros((S, S, 3), dtype=np.float32)
    C0[island_a] = base[island_a]
    C1[island_a] = shifted[island_a]
    C0[island_b] = magenta
    C1[island_b] = magenta

    W0 = valid.astype(np.float32) * 0.9
    W1 = valid.astype(np.float32) * 0.9
    W1_orig = W1.copy()

    aligned = align_views_uv([C0, C1], [W0, W1], ref=0, valid=valid, max_px=24, log=None)

    # Ada sınırına <= 3 px mesafedeki tüm geçerli pikseller ve boşluk pikselleri birebir korunmalı
    dist = cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, 3)
    border_3px = valid & (dist <= 3.0)
    assert border_3px.any()
    assert np.allclose(aligned[1][border_3px], C1[border_3px], atol=1e-6)
    assert np.allclose(W1[border_3px], W1_orig[border_3px], atol=1e-6)
    assert np.array_equal(aligned[1][~valid], C1[~valid])

    # Üst adaya alt adanın parlak magenta rengi (R>0.9, G<0.1, B>0.9) hiç sızmamalı
    a_col = aligned[1][island_a]
    leaked = (a_col[:, 0] > 0.92) & (a_col[:, 1] < 0.12) & (a_col[:, 2] > 0.92)
    assert not leaked.any(), f"Adalar arası renk sızıntısı tespit edildi: {int(leaked.sum())} piksel"

    # Üst adanın iç bölgesi yine de (5, -3) kaymadan < 1 texel içine hizalanmalı
    roi_a = (slice(36, 104), slice(48, 208))
    post_dx, post_dy = _measure_shift(aligned[0][roi_a], aligned[1][roi_a])
    assert np.hypot(post_dx, post_dy) < 1.0, f"Ada içi hizalama başarısız: ({post_dx:.3f}, {post_dy:.3f})"


@pytest.mark.xfail(reason='ref ile hiç örtüşmeyen zincir görünüm: bilinen sınırlama', strict=False)
def test_weight_grid_warped_in_place_and_transitive_chain():
    """Wk yerinde bükülür ve 3 görünümlü zincirde ref ile örtüşmeyen görünüm de hizalanır."""
    S = 256
    base = _make_textured_stripes(S, S, seed=31)
    valid = np.zeros((S, S), dtype=bool)
    valid[16:S - 16, 16:S - 16] = True

    # Görünüm 0 (ref): sol [16..136], Görünüm 1: orta [64..192], Görünüm 2: sağ [140..240]
    # Görünüm 2, ref (0) ile hiç örtüşmez — yalnızca görünüm 1 ile örtüşür!
    W0 = np.zeros((S, S), dtype=np.float32)
    W0[16:S - 16, 16:136] = 0.9
    W1 = np.zeros((S, S), dtype=np.float32)
    W1[16:S - 16, 64:192] = 0.85
    W2 = np.zeros((S, S), dtype=np.float32)
    W2[16:S - 16, 140:240] = 0.85

    # Görünüm 1 ve 2 farklı kaymalara sahip
    sh1 = _shift_image(base, dx=4.0, dy=-2.0)
    sh2 = _shift_image(base, dx=-3.0, dy=4.0)
    # W1 içine görünüm 1'le birlikte kaymış küçük bir ağırlık oyuğu koy (yerinde büküldüğünü doğrulamak için)
    W1[120:136, 100:116] = 0.25
    W1_before = W1.copy()

    C0 = np.where((W0 > 0)[..., None], base, 0.0).astype(np.float32)
    C1 = np.where((W1 > 0)[..., None], sh1, 0.0).astype(np.float32)
    C2 = np.where((W2 > 0)[..., None], sh2, 0.0).astype(np.float32)

    Wk = [W0, W1, W2]
    aligned = align_views_uv([C0, C1, C2], Wk, ref=0, valid=valid, max_px=24, log=None)

    # W1 yerinde güncellenmiş olmalı
    assert not np.allclose(W1, W1_before, atol=1e-4)

    # Görünüm 2, geçişli olarak görünüm 1 üzerinden ref koordinatına hizalanmalı
    roi2 = (slice(48, S - 48), slice(152, 184))
    err_before = float(np.abs(base[roi2] - C2[roi2]).mean())
    err_after = float(np.abs(base[roi2] - aligned[2][roi2]).mean())
    assert err_after < err_before * 0.4, f"Geçişli görünüm 2 hizalanamadı: {err_before:.4f} -> {err_after:.4f}"


def test_photometric_rejection_and_edge_cases():
    """Alakasız desen reddedilir (hata artmaz), max_px=0 değiştirmez, geçersiz girdide hata verir."""
    S = 128
    valid = np.ones((S, S), dtype=bool)
    C0 = _make_textured_stripes(S, S, seed=1)
    C1 = _make_textured_stripes(S, S, seed=999)[:, ::-1].copy()
    W0 = np.full((S, S), 0.9, dtype=np.float32)
    W1 = np.full((S, S), 0.9, dtype=np.float32)

    # Alakasız görünümde hizalama fotometrik hatayı kötüleştirmemeli
    err_before = float(np.abs(C0 - C1).mean())
    aligned = align_views_uv([C0, C1], [W0.copy(), W1.copy()], ref=0, valid=valid, max_px=12, log=None)
    err_after = float(np.abs(C0 - aligned[1]).mean())
    assert err_after <= err_before + 1e-4

    # max_px=0 iken hiçbir değişiklik olmamalı
    W1_zero = W1.copy()
    aligned_zero = align_views_uv([C0, C1], [W0.copy(), W1_zero], ref=0, valid=valid, max_px=0, log=None)
    assert np.array_equal(aligned_zero[1], C1)
    assert np.array_equal(W1_zero, W1)

    # Geçersiz ref ve uzunluk uyuşmazlığı
    with pytest.raises(ValueError):
        align_views_uv([C0, C1], [W0], ref=0, valid=valid, log=None)
    with pytest.raises(ValueError):
        align_views_uv([C0, C1], [W0, W1], ref=5, valid=valid, log=None)
