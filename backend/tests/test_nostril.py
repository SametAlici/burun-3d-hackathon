import numpy as np

from nose3d.nostril import deepen_nostrils


def _grid_nose(n=31, size=0.03):
    """Aşağı bakan düz bir 'burun tabanı' ızgarası (y sabit, normal −y) + iki sığ çukur (AO düşük)."""
    xs = np.linspace(-size / 2, size / 2, n)
    zs = np.linspace(0.0, size, n)
    X, Z = np.meshgrid(xs, zs)
    v = np.stack([X.ravel(), np.full(X.size, -0.02), Z.ravel()], 1)
    f = []
    for r in range(n - 1):
        for c in range(n - 1):
            a, b, d, e = r * n + c, r * n + c + 1, (r + 1) * n + c, (r + 1) * n + c + 1
            f += [[a, b, d], [b, e, d]]          # normal −y (aşağı)
    f = np.array(f)
    # burun ucu: tek bir yüksek-z nokta ekle (tip_y > taban)
    v = np.vstack([v, [0.0, 0.0, 0.05]])
    ao = np.ones(len(v))
    pits = []
    for cx in (-0.008, 0.008):
        d = np.hypot(v[:, 0] - cx, v[:, 2] - 0.015)
        p = d < 0.004
        ao[p] = 0.5
        pits.append(np.argmin(d))
    masks = {"nose": np.arange(len(v))}
    return v, f, masks, ao, pits


def test_pits_deepened_rim_and_outside_fixed():
    v, f, masks, ao, pits = _grid_nose()
    out, info = deepen_nostrils(v, f, masks, depth_mm=3.5, ao=ao, log=None)
    assert info["applied"], info
    d = (out - v) * 1000
    for p in pits:
        assert d[p, 1] > 2.5                       # çukur merkezi ≥2,5 mm yukarı (burnun içine)
    far = np.hypot(v[:, 0], v[:, 2] - 0.015) > 0.02
    assert np.allclose(d[far], 0.0)                # uzak bölge sabit
    assert np.isfinite(out).all()


def test_no_mask_returns_input():
    v, f, _, ao, _ = _grid_nose()
    out, info = deepen_nostrils(v, f, {}, ao=ao, log=None)
    assert out is v and not info["applied"]


def test_cavity_w_rim_stays_zero_and_center_reaches_one():
    """Delik kenarı (rim) cavity_w=0 kalarak ten rengini korumalı; en derin merkez 1'e ulaşmalı."""
    v, f, masks, ao, pits = _grid_nose()
    _, info = deepen_nostrils(v, f, masks, ao=ao, log=None)
    assert info["applied"], info
    cw = info["cavity_w"]
    assert cw.shape == (len(v),)
    # Derin çukur merkezleri tam ağırlık (1.0) almalı
    for p in pits:
        assert cw[p] > 0.95, cw[p]
    # Çukur dış kenarına komşu olan sınır köşelerinin (hops=0) ağırlığı 0 olmalı
    rim_zero = (cw == 0.0).sum()
    assert rim_zero > len(v) // 2
    # Varsayılan derinlik (DEPTH_MM=2.6) aşırı dik duvar oluşturmadan makul aralıkta olmalı
    assert 2.0 <= info["max_depth_mm"] <= 3.0, info
