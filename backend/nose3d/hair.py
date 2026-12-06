"""Saç hacmi: FLAME kafa derisini (saçsız) fotoğraflardaki saç siluetine kadar dışarı iter.

Yöntem:
 1. Her görünümde (kamera + segmentasyon maskesi bilinen) kafa derisi noktalarından siluete teğet olanları seç
    (normal, bakış yönüne neredeyse dik).
 2. Noktayı görüntüye izdüşür; normalin görüntüdeki yönünde kişi maskesinin dışına çıkana kadar yürü. Yürünen piksel
    mesafesi × derinlik / odak = o noktadaki saç kalınlığı örneği (model siluetin dışındaysa negatif).
    Kenarın hemen içi saç değilse (omuz, kıyafet, cilt) örnek atılır.
 3. Her noktanın örneklerinin ortancası → ölçüm olmayan noktalara mesh komşuluğu üzerinden yayılım → yumuşatma.
 4. Yüz bölgesine yaklaşırken (komşuluk adımı) kalınlık sıfıra iner; yüz, burun, kulak, boyun hiç oynamaz.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .segment import BG, HAIR

MAX_HAIR = 0.045      # m — saç kalınlığı üst sınırı
MIN_HAIR = -0.015     # m — FLAME kafatası gerçekten büyükse (kısa saç) içeri çekmeye izin
CAP_SIDE = 0.008      # m — şakak/kulak üstü saç kalınlığı sınırı
CAP_TOP = 0.022       # m — tepe
CAP_BACK = 0.012      # m — kafa arkası
MARCH_PX = 220
JUMP_RATIO = 2.0      # komşu medyanının ~2 katını aşan yürüyüş sıçramalarını (topuz/ayrık kütle) reddet
JUMP_FLOOR_M = 0.004  # m — medyan sıfıra yakın veya negatifken alt referans tabanı
JUMP_ADD_M = 0.008    # m — kısa saçta ufak dalgalanmalara izin veren ek eşik
SPATIAL_MED_RADIUS_M = 0.045  # m — yayılım öncesi kafa derisi uzamsal medyan filtresi yarıçapı


@dataclass
class HairResult:
    offsets: np.ndarray     # (V,) m, normal yönünde
    n_samples: int
    median_mm: float


def _vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    vn = np.zeros_like(v)
    for k in range(3):
        np.add.at(vn, f[:, k], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


def _neighbors(n: int, f: np.ndarray) -> list[np.ndarray]:
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.unique(np.sort(e, 1), axis=0)
    nb: list[list[int]] = [[] for _ in range(n)]
    for a, b in e:
        nb[a].append(b)
        nb[b].append(a)
    return [np.array(x, np.int64) for x in nb]


def _hops_from(n: int, nb: list[np.ndarray], seeds: np.ndarray, max_hops: int) -> np.ndarray:
    """Tohum kümesine komşuluk adımı uzaklığı (max_hops'ta kesilir)."""
    d = np.full(n, max_hops, np.int64)
    frontier = list(seeds.tolist())
    d[seeds] = 0
    h = 0
    while frontier and h < max_hops:
        h += 1
        nxt = []
        for i in frontier:
            for j in nb[i]:
                if d[j] > h:
                    d[j] = h
                    nxt.append(j)
        frontier = nxt
    return d


def _jump_threshold(med: float) -> float:
    """Komşu medyanına göre aşırı yürüyüş sıçraması (topuz/at kuyruğu) eşiği (metre)."""
    return max(JUMP_RATIO * max(med, JUMP_FLOOR_M), med + JUMP_ADD_M)


def _robust_vertex_median(hs: list[float]) -> float:
    """Aynı tepe noktasının çok-görüşlü örneklerinden aykırı sıçramalara dayanıklı ortanca."""
    if len(hs) == 1:
        return float(hs[0])
    if len(hs) == 2:
        lo, hi = (hs[0], hs[1]) if hs[0] <= hs[1] else (hs[1], hs[0])
        # İki görüşten biri topuz yüzünden aşırı sıçradıysa kafatasına yakın olanı koru
        return float(lo) if hi > _jump_threshold(lo) else 0.5 * float(lo + hi)
    med = float(np.median(hs))
    thr = _jump_threshold(med)
    inliers = [x for x in hs if x <= thr]
    return float(np.median(inliers)) if inliers else med


def silhouette_samples(verts: np.ndarray, normals: np.ndarray, cand: np.ndarray, cam: dict, seg: np.ndarray,
                       graze: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    """Bir görünümden (aday indeksleri, kalınlık örnekleri m)."""
    R, t, f = np.asarray(cam["R"]), np.asarray(cam["t"]), float(cam["f"])
    cx, cy = float(cam["cx"]), float(cam["cy"])
    H, W = seg.shape
    person = seg != BG
    X = verts[cand] @ R.T + t
    N = normals[cand] @ R.T
    d = X / np.linalg.norm(X, axis=1, keepdims=True)
    cos = (N * d).sum(1)
    sel = np.abs(cos) < graze
    if not sel.any():
        return np.zeros(0, np.int64), np.zeros(0)
    X, N, idx = X[sel], N[sel], cand[sel]
    z = X[:, 2]
    u = f * X[:, 0] / z + cx
    v = f * X[:, 1] / z + cy
    # Normalin görüntü düzlemindeki yönü (kamera y'si aşağı = piksel y'si aşağı)
    o = N[:, :2] - N[:, 2:3] * X[:, :2] / z[:, None]
    o /= np.maximum(np.linalg.norm(o, axis=1, keepdims=True), 1e-9)
    out_idx, out_h, out_uv = [], [], []
    steps = np.arange(-60, MARCH_PX)
    for k in range(len(idx)):
        if not (0 <= u[k] < W and 0 <= v[k] < H):
            continue
        px = np.clip(np.round(u[k] + steps * o[k, 0]).astype(int), 0, W - 1)
        py = np.clip(np.round(v[k] + steps * o[k, 1]).astype(int), 0, H - 1)
        inside = person[py, px]
        z0 = 60  # steps dizisinde 0 pikselin konumu
        if inside[z0]:
            # dışarı doğru ilk "kişi dışı" piksel
            outs = np.nonzero(~inside[z0:])[0]
            if len(outs) == 0:
                continue  # görüntü kenarına kadar kişi (kırpılmış) → güvenilmez
            dist = outs[0]
            last = z0 + dist - 1
        else:
            # model siluetten taşmış: içeri doğru ilk "kişi" pikseli
            ins = np.nonzero(inside[:z0][::-1])[0]
            if len(ins) == 0:
                continue
            dist = -(ins[0] + 1)
            last = z0 - ins[0] - 1
        # kenarın hemen içi saç olmalı (omuz/kıyafet/cilt kenarlarını alma); kısa mesafede cilt (kel/kısa saç) de olur
        cls = seg[py[last], px[last]]
        if cls != HAIR and not (abs(dist) <= 6):
            continue
        # piksel → metre (siluette normal bakışa dik olduğundan doğrudan derinlik/odak oranı)
        out_idx.append(idx[k])
        out_h.append(dist * z[k] / f)
        out_uv.append((u[k], v[k]))
    if not out_idx:
        return np.zeros(0, np.int64), np.zeros(0)
    idx_arr = np.array(out_idx, np.int64)
    h_arr = np.array(out_h, np.float64)
    # Kafatası siluetinden kopuk/taşkın saç kütlelerini (topuz, at kuyruğu) ele:
    # yürüyüş mesafesi komşu siluet medyanının ~2 katından fazla sıçrayan örnekleri reddet
    m = len(h_arr)
    if m >= 5:
        uv_arr = np.asarray(out_uv, dtype=np.float64)
        sq = np.sum(uv_arr * uv_arr, axis=1)
        d2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (uv_arr @ uv_arr.T), 0.0)
        np.fill_diagonal(d2, np.inf)
        k_nb = min(m - 1, max(10, int(round(0.50 * m))))
        keep = np.ones(m, dtype=bool)
        for i in range(m):
            nb_i = np.argpartition(d2[i], k_nb - 1)[:k_nb]
            nb_med = float(np.median(h_arr[nb_i]))
            if h_arr[i] > _jump_threshold(nb_med):
                keep[i] = False
        idx_arr = idx_arr[keep]
        h_arr = h_arr[keep]
    return idx_arr, h_arr


def estimate_hair(verts: np.ndarray, faces: np.ndarray, views: list, cameras: dict, masks: dict[str, np.ndarray],
                  smooth_iters: int = 30) -> HairResult:
    n = len(verts)
    normals = _vertex_normals(verts, faces)
    nb = _neighbors(n, faces)
    protect = set()
    for k in ("face", "nose", "lips", "left_eyeball", "right_eyeball", "left_ear", "right_ear", "neck", "boundary",
              "eye_region", "left_eye_region", "right_eye_region"):
        if k in masks:
            protect.update(masks[k].tolist())
    if "scalp" in masks:
        cand = np.array(sorted(set(masks["scalp"].tolist()) - protect), np.int64)
    else:  # FLAME maskesi yoksa: korunmayan ve yukarı/arkaya bakan noktalar
        cand = np.array([i for i in range(n) if i not in protect and (normals[i, 1] > 0.2 or normals[i, 2] < -0.3)],
                        np.int64)
    if len(cand) == 0:
        return HairResult(np.zeros(n), 0, 0.0)
    samples: dict[int, list[float]] = {}
    for view in views:
        seg = getattr(view, "seg", None)
        cam = cameras.get(view.slot)
        if seg is None or cam is None:
            continue
        ids, hs = silhouette_samples(verts, normals, cand, cam, seg)
        for i, h in zip(ids.tolist(), hs.tolist()):
            samples.setdefault(i, []).append(h)
    h = np.zeros(n)
    known = np.zeros(n, bool)
    for i, hs in samples.items():
        h[i] = float(np.clip(_robust_vertex_median(hs), MIN_HAIR, MAX_HAIR))
        known[i] = True
    n_samples = int(sum(len(v) for v in samples.values()))
    if not known.any():
        return HairResult(np.zeros(n), 0, 0.0)
    # Yayılım öncesi kafa derisi üzerinde uzamsal medyan filtresi: tekil/kümeli topuz çıkıntılarını temizle
    known_idx = np.nonzero(known)[0]
    if len(known_idx) >= 5:
        pts = verts[known_idx].astype(np.float32)
        sq = np.sum(pts * pts, axis=1)
        d2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (pts @ pts.T), 0.0)
        r2 = float(SPATIAL_MED_RADIUS_M * SPATIAL_MED_RADIUS_M)
        k_min = min(9, len(known_idx))
        h_known = h[known_idx]
        h_med = np.empty_like(h_known)
        for j in range(len(known_idx)):
            within = np.nonzero(d2[j] <= r2)[0]
            if len(within) < k_min:
                within = np.argpartition(d2[j], k_min - 1)[:k_min]
            h_med[j] = float(np.median(h_known[within]))
        h[known_idx] = h_med
    in_cand = np.zeros(n, bool)
    in_cand[cand] = True
    # Yayılım: bilinmeyen aday noktalar komşu ortalamasını alır (bilinenler sabit)
    fill = h.copy()
    have = known.copy()
    for _ in range(200):
        new = fill.copy()
        changed = False
        for i in np.nonzero(in_cand & ~known)[0]:
            js = nb[i][have[nb[i]]]
            if len(js):
                new[i] = fill[js].mean()
                if not have[i]:
                    have[i] = True
                    changed = True
        fill = new
        if not changed and have[in_cand].all():
            break
    if not have[in_cand].all():
        fill[in_cand & ~have] = np.median(h[known])
    # Yumuşatma (aday bölge içinde)
    for _ in range(smooth_iters):
        new = fill.copy()
        for i in cand:
            js = nb[i][in_cand[nb[i]]]
            if len(js):
                new[i] = 0.5 * fill[i] + 0.5 * fill[js].mean()
        fill = new
    # Yüz/kulak/boyun sınırına doğru sıfıra in (3 komşuluk adımı)
    if protect:
        hops = _hops_from(n, nb, np.array(sorted(protect), np.int64), 4)
        ramp = np.clip(hops / 4.0, 0, 1)
        ramp = ramp * ramp * (3 - 2 * ramp)
    else:
        ramp = np.ones(n)
    # Bölgesel üst sınır: yanlar (şakak/kulak üstü) ince, tepe ve arka ılımlı → "kask/mantar" görünümü olmasın
    def _ss(x, a, b):
        t = np.clip((x - a) / (b - a), 0, 1)
        return t * t * (3 - 2 * t)
    cap = CAP_SIDE + (CAP_TOP - CAP_SIDE) * _ss(normals[:, 1], 0.25, 0.85)
    cap = np.maximum(cap, CAP_SIDE + (CAP_BACK - CAP_SIDE) * _ss(-normals[:, 2], 0.30, 0.85))
    fill = np.minimum(fill, cap)
    for _ in range(5):  # sınır geçişlerini yumuşat
        new = fill.copy()
        for i in cand:
            js = nb[i][in_cand[nb[i]]]
            if len(js):
                new[i] = 0.5 * fill[i] + 0.5 * fill[js].mean()
        fill = np.minimum(new, cap)
    offsets = np.where(in_cand, fill, 0.0) * ramp
    return HairResult(offsets=offsets, n_samples=n_samples, median_mm=float(np.median(h[known]) * 1000))


def apply_hair(verts: np.ndarray, faces: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    return verts + _vertex_normals(verts, faces) * offsets[:, None]


def export_hair_json(path: Path | str, offsets: np.ndarray) -> dict:
    """Son per-vertex saç ofsetini (metre, 0,1 mm hassasiyet) taban FLAME sırasında hair.json olarak yazar."""
    arr = np.asarray(offsets, dtype=np.float64).reshape(-1)
    rounded: list[float | int] = []
    for x in arr.tolist():
        r = round(float(x), 4) if np.isfinite(x) else 0.0
        rounded.append(0 if r == 0.0 else r)
    payload = {"n_base": int(len(arr)), "offset": rounded}
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, separators=(",", ":")))
    return payload
