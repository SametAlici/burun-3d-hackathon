"""Ağız kapatma: delikli bir mesh'te en yakın sınır halkası kapatılır, yeni nokta eklenmez."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from nose3d.mouth import _boundary_loops, close_mouth  # noqa: E402
from test_hair import icosphere  # noqa: E402


def test_close_mouth_hole():
    v, f = icosphere(2, 0.09)
    front = np.argmax(v[:, 2])
    hole = np.array([i for i, tri in enumerate(f) if front in tri])     # ön noktanın etrafını del
    f_holed = np.delete(f, hole, axis=0)
    assert len(_boundary_loops(f_holed)) == 1
    ft = f_holed.copy()
    lips = np.array([front])
    f2, ft2 = close_mouth(v, f_holed, ft, lips)
    assert len(f2) > len(f_holed) and len(ft2) == len(f2)
    assert len(_boundary_loops(f2)) == 0                                   # delik kapandı
    assert f2.max() < len(v)                                               # yeni nokta yok
    # kapatan yüzler dışa (ileri) bakmalı
    new = f2[len(f_holed):]
    n = np.cross(v[new[:, 1]] - v[new[:, 0]], v[new[:, 2]] - v[new[:, 0]])
    assert (n[:, 2] > 0).mean() > 0.5
