"""Ağız açıklığını kapatma: FLAME'de dudaklar arasında gerçek bir delik (sınır halkası) vardır. Dudaklar fitting'de
hafif aralanınca arkadaki zemin beyaz çizgi olarak görünür. Ağza en yakın sınır halkası, mevcut noktalar ve UV'lerle
yelpaze üçgenlerine bölünerek kapatılır (yeni nokta eklenmez → burun araçları / vmap etkilenmez)."""
from __future__ import annotations

import numpy as np


def _boundary_loops(faces: np.ndarray) -> list[list[int]]:
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    key = np.sort(e, 1)
    uniq, cnt = np.unique(key, axis=0, return_counts=True)
    bset = {tuple(k) for k in uniq[cnt == 1]}
    # yönlü sınır kenarları (yüzlerin sarım yönüyle): a→b
    nxt: dict[int, int] = {}
    for a, b in e:
        if (min(a, b), max(a, b)) in bset:
            nxt[int(a)] = int(b)
    loops, seen = [], set()
    for s in list(nxt):
        if s in seen:
            continue
        loop, v = [], s
        while v not in seen and v in nxt:
            seen.add(v)
            loop.append(v)
            v = nxt[v]
        if len(loop) >= 3:
            loops.append(loop)
    return loops


def close_mouth(verts: np.ndarray, faces: np.ndarray, ft: np.ndarray | None, lips: np.ndarray | None):
    """→ (faces2, ft2). Ağız halkası bulunamazsa girdiler aynen döner."""
    if lips is None or len(lips) == 0:
        return faces, ft
    loops = _boundary_loops(faces)
    if not loops:
        return faces, ft
    lc = verts[lips].mean(0)
    loop = min(loops, key=lambda L: np.linalg.norm(verts[L].mean(0) - lc))
    if np.linalg.norm(verts[loop].mean(0) - lc) > 0.03 or len(loop) > 200:
        return faces, ft
    # Sınır kenarı a→b yüzün sarımıyla aynı yönde; deliği kapatan yüz ters sarımla (b→a) aynı yöne bakar
    loop = loop[::-1]
    new_f = np.array([[loop[0], loop[i], loop[i + 1]] for i in range(1, len(loop) - 1)], np.int64)
    faces2 = np.concatenate([faces, new_f])
    if ft is None:
        return faces2, None
    # Her halka noktası için UV indeksi: o noktayı içeren ilk yüzdeki köşesinin UV'si
    vt_of = {}
    for fi in range(len(faces)):
        for c in range(3):
            v = int(faces[fi, c])
            if v in loop and v not in vt_of:
                vt_of[v] = int(ft[fi, c])
    new_ft = np.array([[vt_of[a], vt_of[b], vt_of[c]] for a, b, c in new_f], np.int64)
    return faces2, np.concatenate([ft, new_ft])
