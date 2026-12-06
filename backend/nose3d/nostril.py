"""Burun deliklerini derinleştir.

FLAME'in burun delikleri çok sığ çukurlar: alttan bakınca gerçek burundaki iki koyu OVAL açıklık yerine yalnız ince
bir hilal görünüyordu (dokudaki delik gölgesi yalnız en derin kenarı koyulaştırabiliyor). Burada delik tabanı burnun
içine doğru itilir; kenar (rim) ve kanadın dış yüzü yerinde kalır. Dokudaki ortam kapanması (AO) gölgesi sonra
deliği tam bir açıklık gibi koyulaştırır. Hiçbir koşulda istisna fırlatmaz.
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np

DEPTH_MM = 2.6          # en derin noktada içeri itme (mm — dik siyah duvar yapmadan doğal açıklık)
AO_SEED = 0.80          # bu değerin altındaki AO → delik tohumu
MID_GAP_M = 0.0015      # kolumella şeridi (orta hat ±1,5 mm) korunur
PHOTO_DARK_RATIO = 0.55     # alttan fotoğrafta delik: yerel burun teninin bu oranından koyu
PHOTO_MID_GAP_M = 0.0010    # fotoğraf modunda kolumella şeridi (gerçek kolumella FLAME'inkinden ince)
PHOTO_MAX_ERR_PX = 8.0      # alttan görünüm bundan kötü oturduysa fotoğraf kullanılmaz


def _normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    vn = np.zeros_like(v)
    for k in range(3):
        np.add.at(vn, f[:, k], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


def _neighbors(n: int, f: np.ndarray) -> list[np.ndarray]:
    nb: list[set] = [set() for _ in range(n)]
    for a, b, c in f:
        nb[a].update((b, c))
        nb[b].update((a, c))
        nb[c].update((a, b))
    return [np.fromiter(s, np.int64, len(s)) for s in nb]


def _largest_component(sel: np.ndarray, nb: list[np.ndarray]) -> np.ndarray:
    seen = np.zeros(len(sel), bool)
    best: list[int] = []
    for s in np.nonzero(sel)[0]:
        if seen[s]:
            continue
        comp, stack = [], [s]
        seen[s] = True
        while stack:
            i = stack.pop()
            comp.append(i)
            for j in nb[i]:
                if sel[j] and not seen[j]:
                    seen[j] = True
                    stack.append(j)
        if len(comp) > len(best):
            best = comp
    out = np.zeros(len(sel), bool)
    out[best] = True
    return out


def photo_nostril_seeds(v: np.ndarray, vn: np.ndarray, cand: np.ndarray, mid_x: float, image: np.ndarray,
                        cam: dict, nb: list[np.ndarray], info: dict) -> np.ndarray | None:
    """Alttan fotoğraftaki gerçek delik (koyu) alanına düşen aday vertex'ler. Güvenilmezse None (AO yöntemine dönülür).

    FLAME'in delik çukuru küçük ve yuvarlak; gerçek delikler daha büyük, damla biçimli. Delik ağzını fotoğraftaki koyu
    bölgeye göre seçmek hem geometriyi (derinleştirme) hem dokuyu (delik boyaması / direk temizliği) gerçeğe uydurur.
    """
    R = np.asarray(cam["R"], np.float64)
    t = np.asarray(cam["t"], np.float64)
    H, W = image.shape[:2]
    Xc = v @ R.T + t
    z = np.clip(Xc[:, 2], 1e-3, None)
    u = cam["f"] * Xc[:, 0] / z + cam["cx"]
    w = cam["f"] * Xc[:, 1] / z + cam["cy"]
    n_cam = vn @ R.T
    to_cam = -Xc / np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-9)
    facing = (n_cam * to_cam).sum(1) > 0.10
    inside = (u >= 2) & (u < W - 2) & (w >= 2) & (w < H - 2)
    sel = cand & facing & inside
    if sel.sum() < 20:
        info["photo_reason"] = "alttan görünen aday az"
        return None
    img = np.asarray(image, np.float32)
    lum = (0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]) / 255.0
    lum_s = np.asarray(__import__("cv2").blur(lum, (3, 3)))
    ids = np.nonzero(sel)[0]
    lv = lum_s[np.round(w[ids]).astype(int), np.round(u[ids]).astype(int)]
    skin = float(np.percentile(lv, 80))
    if skin < 0.18:
        info["photo_reason"] = "burun tabanı çok karanlık"
        return None
    thr = PHOTO_DARK_RATIO * skin
    dark_ids = ids[lv < thr]
    frac = len(dark_ids) / max(len(ids), 1)
    info["photo_dark_frac"] = round(frac, 3)
    if not (0.04 <= frac <= 0.55):
        info["photo_reason"] = f"koyu oran makul değil ({frac:.2f})"
        return None
    dark = np.zeros(len(v), bool)
    dark[dark_ids] = True
    dark &= np.abs(v[:, 0] - mid_x) > PHOTO_MID_GAP_M
    out = np.zeros(len(v), bool)
    for side, sgn in (("left", 1.0), ("right", -1.0)):
        s = dark & ((v[:, 0] - mid_x) * sgn > 0)
        if s.sum() < 3:
            info["photo_reason"] = f"{side} delik fotoğrafta bulunamadı"
            return None
        comp = _largest_component(s, nb)
        out |= comp
        info[f"photo_{side}"] = int(comp.sum())
    na, nr = info.get("photo_left", 0), info.get("photo_right", 0)
    if max(na, nr) > 3.0 * max(min(na, nr), 1):
        info["photo_reason"] = "sol/sağ delik çok farklı (gölge/poz şüphesi)"
        return None
    # Hafif büyütme: koyuluğun yumuşak kenarı (eşiğin %130'una kadar) da ağza katılsın
    soft = np.zeros(len(v), bool)
    soft[ids[lv < thr * 1.3]] = True
    grow = out.copy()
    for i in np.nonzero(out)[0]:
        for j in nb[i]:
            if soft[j] and abs(v[j, 0] - mid_x) > PHOTO_MID_GAP_M:
                grow[j] = True
    return grow


def deepen_nostrils(verts: np.ndarray, faces: np.ndarray, masks: dict, depth_mm: float = DEPTH_MM,
                    ao: np.ndarray | None = None, device=None,
                    log: Callable[..., Any] | None = print, bottom_image: np.ndarray | None = None,
                    bottom_cam: dict | None = None, bottom_err: float | None = None) -> tuple[np.ndarray, dict]:
    """verts (V,3) metre → (yeni verts, info). `ao` verilmezse texture.vertex_ao ile hesaplanır."""
    info: dict[str, Any] = {"applied": False}
    try:
        v = np.asarray(verts, np.float64)
        f = np.asarray(faces, np.int64)
        if masks is None or "nose" not in masks or len(masks["nose"]) < 20:
            info["reason"] = "burun maskesi yok"
            return verts, info
        n = len(v)
        nose = np.zeros(n, bool)
        nose[np.asarray(masks["nose"])] = True
        nidx = np.nonzero(nose)[0]
        tip = nidx[np.argmax(v[nidx, 2])]
        tip_y = float(v[tip, 1])
        mid_x = float(np.median(v[nidx, 0]))
        vn = _normals(v, f)
        cand = nose & (v[:, 1] < tip_y - 0.002) & (vn[:, 1] < -0.2)
        if cand.sum() < 10:
            info["reason"] = "aday yok"
            return verts, info
        if ao is None:
            from .texture import vertex_ao
            ao = vertex_ao(v, f, np.nonzero(cand)[0], radius=0.025, device=device)
        ao = np.asarray(ao, np.float64)
        nb = _neighbors(n, f)
        seeds = cand & (ao < AO_SEED) & (np.abs(v[:, 0] - mid_x) > MID_GAP_M)
        cav = np.zeros(n, bool)
        counts = {}
        photo_cav = None
        if bottom_image is not None and bottom_cam is not None:
            if bottom_err is not None and np.isfinite(bottom_err) and bottom_err > PHOTO_MAX_ERR_PX:
                info["photo_reason"] = f"alttan görünüm kötü oturdu ({bottom_err:.1f} px)"
            else:
                try:
                    photo_cav = photo_nostril_seeds(v, vn, cand, mid_x, bottom_image, bottom_cam, nb, info)
                except Exception as pe:
                    info["photo_reason"] = repr(pe)[:120]
                    photo_cav = None
        info["from_photo"] = photo_cav is not None
        if photo_cav is not None:
            cav = photo_cav
            counts = {"left": info.get("photo_left", 0), "right": info.get("photo_right", 0)}
        for side, sgn in (() if photo_cav is not None else (("left", 1.0), ("right", -1.0))):
            s = seeds & ((v[:, 0] - mid_x) * sgn > 0)
            if s.sum() < 3:
                counts[side] = 0
                continue
            comp = _largest_component(s, nb)
            # 1 halka büyüt (aday bölge içinde, orta şerit hariç, dış kanat yüzü hariç)
            grow = comp.copy()
            for i in np.nonzero(comp)[0]:
                for j in nb[i]:
                    if cand[j] and abs(v[j, 0] - mid_x) > MID_GAP_M and not (abs(vn[j, 0]) > 0.6 and ao[j] > 0.85):
                        grow[j] = True
            cav |= grow
            counts[side] = int(grow.sum())
        if not cav.any():
            info["reason"] = "delik bulunamadı"
            return verts, info
        # Kenar (rim) sabit: boşluk sınırından içe doğru adım sayısına göre yumuşak ağırlık
        hops = np.full(n, -1)
        frontier = [i for i in np.nonzero(cav)[0] if any(not cav[j] for j in nb[i])]
        for i in frontier:
            hops[i] = 0
        cur = frontier
        d = 0
        while cur:
            d += 1
            nxt = []
            for i in cur:
                for j in nb[i]:
                    if cav[j] and hops[j] < 0:
                        hops[j] = d
                        nxt.append(j)
            cur = nxt
        # Kenar (hops=0) sabit kalır; ≥2 halkalı boşlukta vestibülden tabana 2 adımda yumuşak derinleşir
        max_hop = int(hops[cav].max()) if cav.any() else 1
        denom = 2.0 if max_hop >= 2 else 1.0
        t = np.clip(hops / denom, 0.0, 1.0)
        w = np.where(cav, t * t * (3.0 - 2.0 * t), 0.0)
        axis = np.array([0.0, 1.0, -0.35])
        axis /= np.linalg.norm(axis)
        move = (depth_mm / 1000.0) * w
        out = v + move[:, None] * axis[None, :]
        # Burun sırtının üstüne çıkmasın
        over = out[:, 1] > tip_y + 0.008
        out[over] = v[over]
        # Doku için boşluk ağırlığı: kenar (hops=0, w=0) 0 kalır (rim ten rengi korunur),
        # vestibülden derin merkeze doğru 0 → 1 yumuşak yükselir
        info["cavity_w"] = np.where(cav, w, 0.0).astype(np.float32)
        info.update(applied=True, n_left=counts.get("left", 0), n_right=counts.get("right", 0),
                    max_depth_mm=round(float(move.max() * 1000), 2))
        return out.astype(np.asarray(verts).dtype), info
    except Exception as e:  # asla düşürme
        info.update(applied=False, reason=repr(e)[:200])
        if log:
            log(f"burun deliği derinleştirme atlandı: {e!r}")
        return verts, info
