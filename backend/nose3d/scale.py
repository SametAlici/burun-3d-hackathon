"""Metrik ölçek kontrolü: iris çapı (insanlarda ~11,7 mm, düşük varyans) ile modelin mm ölçeğini doğrular.

Perspektif izdüşümde mesh'i ve kamera ötelemesini aynı s ile ölçeklemek görüntüyü DEĞİŞTİRMEZ; bu yüzden düzeltme
fotoğraflarla uyumu bozmadan yalnız mutlak boyutu (kaydırıcılardaki mm'nin gerçek mm olmasını) düzeltir.
"""
from __future__ import annotations

import numpy as np

IRIS_MM = 11.7
# MediaPipe iris kontur noktaları limbusu biraz dışarıdan işaretler: gerçek ~11,7 mm iris, bu ölçümde ~%5 büyük çıkar
# (iki kişide 12,4 ve 13,5 mm ölçüldü). Düzeltme referansı buna göre; ölçüm gürültülü olduğu için ihtiyatlı kullanılır.
IRIS_REF_MP = 12.3
# MediaPipe iris noktaları: sağ iris 468 (merkez), 469–472; sol iris 473 (merkez), 474–477
_R_H = (469, 471)
_L_H = (474, 476)


def iris_scale(views, cameras: dict, verts: np.ndarray, masks: dict[str, np.ndarray]) -> dict:
    """→ {"iris_mm": ölçülen, "scale": önerilen çarpan, "n": kullanılan göz sayısı}."""
    eye_centers = []
    for k in ("right_eyeball", "left_eyeball"):
        if k in masks and len(masks[k]):
            eye_centers.append(verts[masks[k]].mean(0))
    if not eye_centers:
        return {"iris_mm": None, "scale": 1.0, "n": 0}
    est = []
    for v in views:
        if (getattr(v, "lmk", None) is None or v.lmk.shape[0] < 478 or abs(v.yaw) > 20 or abs(v.pitch) > 20
                or v.slot not in cameras):
            continue
        cam = cameras[v.slot]
        R, t, f = np.asarray(cam["R"]), np.asarray(cam["t"]), cam["f"]
        for (a, b), c in zip((_R_H, _L_H), (eye_centers if len(eye_centers) == 2 else eye_centers * 2)):
            d_px = float(np.linalg.norm(v.lmk[a] - v.lmk[b]))
            z = float((c @ R.T + t)[2])
            if d_px < 4 or z <= 0:
                continue
            est.append(d_px * z / f * 1000.0)
    if not est:
        return {"iris_mm": None, "scale": 1.0, "n": 0}
    mm = float(np.median(est))
    return {"iris_mm": round(mm, 2), "scale": IRIS_REF_MP / mm, "n": len(est)}


def apply_scale(verts: np.ndarray, cameras: dict, s: float) -> tuple[np.ndarray, dict]:
    """Mesh'i ve tüm kamera ötelemelerini s ile ölçekle (izdüşüm aynı kalır)."""
    cams = {k: {**c, "t": (np.asarray(c["t"]) * s).tolist()} for k, c in cameras.items()}
    return verts * s, cams
