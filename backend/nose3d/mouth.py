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


def close_neck(verts: np.ndarray, faces: np.ndarray, ft: np.ndarray | None, boundary=None):
    """Cap only the lowest closed neck rim; preserve all vertex indices and UV seams."""
    if len(verts) == 0 or len(faces) == 0:
        return faces, ft
    low_y = float(verts[:, 1].min())
    cutoff = low_y + float(np.ptp(verts[:, 1])) * 0.2
    boundary_set = None if boundary is None else set(np.asarray(boundary, dtype=np.int64).reshape(-1).tolist())
    candidates = []
    edges = {tuple(map(int, edge)) for edge in np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])}
    for loop in _boundary_loops(faces):
        if not 6 <= len(loop) <= 250 or float(verts[loop, 1].mean()) > cutoff:
            continue
        if boundary_set is not None and not boundary_set.intersection(loop):
            continue
        if (loop[-1], loop[0]) not in edges:  # Do not bridge an open/non-manifold chain.
            continue
        candidates.append(loop)
    if not candidates:
        return faces, ft
    loop = min(candidates, key=lambda ring: float(verts[ring, 1].mean()))[::-1]
    new_faces = np.array([[loop[0], loop[i], loop[i + 1]] for i in range(1, len(loop) - 1)], dtype=faces.dtype)
    new_ft = None
    if ft is not None:
        uv_of = {}
        ring_set = set(loop)
        for face, uv_face in zip(faces, ft):
            for vertex, uv_vertex in zip(face, uv_face):
                if int(vertex) in ring_set:
                    uv_of.setdefault(int(vertex), int(uv_vertex))
        new_ft = np.array([[uv_of[int(v)] for v in face] for face in new_faces], dtype=ft.dtype)
    return np.concatenate([faces, new_faces]), None if ft is None else np.concatenate([ft, new_ft])
