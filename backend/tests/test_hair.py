"""Saç hacmi testi: 9 cm yarıçaplı küre, fotoğraflarda 11 cm yarıçaplı saç silueti → beklenen kalınlık ≈ 2 cm."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from nose3d.hair import apply_hair, estimate_hair  # noqa: E402
from nose3d.landmarks import View  # noqa: E402
from nose3d.segment import BG, FACE_SKIN, HAIR  # noqa: E402
from test_texture import cam  # noqa: E402


def icosphere(level=3, r=0.09):
    t = (1 + 5 ** 0.5) / 2
    v = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
         [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]]
    f = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6],
         [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10],
         [8, 6, 7], [9, 8, 1]]
    v = [np.array(p, float) / np.linalg.norm(p) for p in v]
    for _ in range(level):
        cache, nf = {}, []

        def mid(a, b):
            k = (min(a, b), max(a, b))
            if k not in cache:
                m = v[a] + v[b]
                v.append(m / np.linalg.norm(m))
                cache[k] = len(v) - 1
            return cache[k]

        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        f = nf
    return np.array(v) * r, np.array(f, np.int64)


def hair_seg(c, w, h, R_hair, r_skin):
    """Küre merkezinin izdüşümü etrafında: R_hair yarıçaplı saç diski (alt yarısı cilt)."""
    seg = np.full((h, w), BG, np.uint8)
    z = c["t"][2]
    rad = lambda R: c["f"] * R / math.sqrt(z * z - R * R)
    cxy = (int(round(c["cx"])), int(round(c["cy"])))
    cv2.circle(seg, cxy, int(round(rad(R_hair))), int(HAIR), -1)
    # alt yarıda cilt (yüz) — saç yalnız üst yarıda
    lower = np.zeros_like(seg)
    cv2.circle(lower, cxy, int(round(rad(r_skin))), 1, -1)
    rows = np.arange(h)[:, None] > c["cy"]
    seg[(lower == 1) & rows] = FACE_SKIN
    seg[(seg == HAIR) & rows] = BG
    return seg


def test_hair_thickness_from_silhouettes():
    r, R_hair = 0.09, 0.11
    v, f = icosphere(3, r)
    masks = {"scalp": np.nonzero(v[:, 1] > 0.0)[0], "face": np.nonzero(v[:, 1] < -0.02)[0]}
    w, h = 600, 800
    views, cams = [], {}
    for slot, yaw in (("front", 0), ("right90", 90), ("left90", -90), ("right45", 45)):
        c = cam(yaw, w, h)
        views.append(View(slot=slot, image=np.zeros((h, w, 3), np.uint8), seg=hair_seg(c, w, h, R_hair, r)))
        cams[slot] = c
    res = estimate_hair(v, f, views, cams, masks)
    assert res.n_samples > 50
    top = int(np.argmax(v[:, 1]))
    assert 0.015 < res.offsets[top] < 0.025, res.offsets[top]
    # yüz (alt yarı) hiç oynamamalı
    assert np.abs(res.offsets[masks["face"]]).max() < 1e-9
    v2 = apply_hair(v, f, res.offsets)
    assert v2[top, 1] > v[top, 1] + 0.015
