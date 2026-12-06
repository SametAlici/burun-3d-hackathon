"""Tam mod (Görev 7): profil siluetiyle şekil iyileştirme + burun bölgesi ince ayarı.

Hızlı mod (landmark fitting) sonucunu başlangıç alır. Profil fotoğraflarında (±90°) yüz noktası yoktur; onların
yerine segmentasyondan çıkan siluet ön kenarı (alın → burun → dudak → çene) kullanılır:
  - Modelin orta hat vertex'leri (gerçek profilde siluetin kendisi) profil kamerasıyla izdüşürülür,
  - hedef kenarla iki yönlü chamfer (yalnız hedefin kapsadığı satırlarda) hesaplanır,
  - landmark kaybı diğer görünümlerde korunur (şekil bozulmasın),
  - burun maskesindeki vertex'lere serbest ofset D eklenir; Laplacian düzgünlük + küçük L2 ile sınırlanır.
Böylece burun profili ortalamaya değil, kişinin kendi profiline oturur.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import config
from .fit_fast import C_FLIP, FitResult, vertex_normals, view_landmark_weights
from .flame import FLAME, LandmarkEmbedding, batch_rodrigues, landmarks_3d
from .landmarks import EYE_MP_IDX, NOSE_MP_IDX, View
from .segment import BODY_SKIN, FACE_SKIN, HAIR, ProfileEdge

W_PROFILE = float(__import__("os").environ.get("NOSE_W_PROFILE", 1.0))
W_LAP = float(__import__("os").environ.get("NOSE_W_LAP", 2e5))
W_OFF = float(__import__("os").environ.get("NOSE_W_OFF", 2e3))
REFINE_ITERS = int(__import__("os").environ.get("NOSE_REFINE_ITERS", 300))


@dataclass
class ProfileView:
    slot: str
    image: np.ndarray
    edge: ProfileEdge
    weight: float = 1.0
    f_ratio: float | None = None

    @property
    def size(self):
        h, w = self.image.shape[:2]
        return w, h


def _valid_positive(val: float | None) -> float | None:
    if val is None:
        return None
    try:
        x = float(val)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) and x > 0.0 else None


def compute_focal_deltas(
    lm_f_ratios: list[float],
    pr_f_ratios: list[float | None] | None = None,
    default_f_ratio: float = 0.75,
) -> tuple[float, list[float], list[float]]:
    """Gelen odak oranlarından ortak medyan oranı ve görünüm başına sabit log-f ofsetlerini hesaplar.

    Tüm landmark görünümlerinin odak oranı eşitse delta_lm tam 0.0 olur (eski davranışla bit düzeyinde aynı).
    Profil görünümlerinde kendi gelen odağı yoksa delta_pr = 0.0 (ortak log_f kullanılır).
    """
    valid_lm = [rv for r in lm_f_ratios if (rv := _valid_positive(r)) is not None]
    if valid_lm:
        f_shared = float(np.median(valid_lm))
    else:
        valid_pr = [rv for r in (pr_f_ratios or []) if (rv := _valid_positive(r)) is not None]
        f_shared = float(np.median(valid_pr)) if valid_pr else float(default_f_ratio)

    def _delta(r: float | None) -> float:
        rv = _valid_positive(r)
        if rv is None or rv == f_shared:
            return 0.0
        return math.log(rv / f_shared)

    delta_lm = [_delta(r) for r in lm_f_ratios]
    delta_pr = [_delta(r) for r in (pr_f_ratios or [])]
    return f_shared, delta_lm, delta_pr


@dataclass
class RefineResult:
    fit: FitResult
    profile_err_px: dict[str, float] = field(default_factory=dict)
    offset_max_mm: float = 0.0
    seconds: float = 0.0
    contour_err_before_px: dict[str, float] = field(default_factory=dict)
    contour_err_after_px: dict[str, float] = field(default_factory=dict)
    face_offset_max_mm: float = 0.0


def midline_indices(verts: np.ndarray, masks: dict[str, np.ndarray], tol: float = 0.003) -> np.ndarray:
    """Yüz orta hattındaki vertex'ler (alın–burun–dudak–çene). Gözler/kulaklar hariç."""
    keep = set()
    for k in ("face", "nose", "lips", "forehead"):
        if k in masks:
            keep.update(masks[k].tolist())
    for k in ("left_eyeball", "right_eyeball", "left_ear", "right_ear"):
        if k in masks:
            keep.difference_update(masks[k].tolist())
    idx = np.array(sorted(keep), np.int64) if keep else np.arange(len(verts))
    tip = idx[np.argmax(verts[idx, 2])]
    mid_x = verts[tip, 0]
    sel = idx[np.abs(verts[idx, 0] - mid_x) < tol]
    # yalnız ön yarı (kafa arkası değil)
    sel = sel[verts[sel, 2] > verts[tip, 2] - 0.09]
    return sel


def uniform_laplacian(n: int, faces: np.ndarray, device) -> torch.Tensor:
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.unique(np.sort(e, 1), axis=0)
    i = np.concatenate([e[:, 0], e[:, 1]])
    j = np.concatenate([e[:, 1], e[:, 0]])
    deg = np.bincount(i, minlength=n).astype(np.float32)
    vals = -1.0 / np.maximum(deg[i], 1)
    rows = np.concatenate([np.arange(n), i])
    cols = np.concatenate([np.arange(n), j])
    data = np.concatenate([np.ones(n, np.float32), vals.astype(np.float32)])
    return torch.sparse_coo_tensor(np.stack([rows, cols]), data, (n, n), device=device).coalesce()


def _neighbors(n: int, faces: np.ndarray) -> list[np.ndarray]:
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.unique(np.sort(e, 1), axis=0)
    nb: list[list[int]] = [[] for _ in range(n)]
    for a, b in e:
        ia, ib = int(a), int(b)
        nb[ia].append(ib)
        nb[ib].append(ia)
    return [np.array(x, np.int64) for x in nb]


def _hops_from(n: int, nb: list[np.ndarray], seeds: np.ndarray, max_hops: int) -> np.ndarray:
    d = np.full(n, max_hops, np.int64)
    if len(seeds) == 0:
        return d
    seeds = np.unique(seeds)
    d[seeds] = 0
    frontier = seeds.tolist()
    h = 0
    while frontier and h < max_hops:
        h += 1
        nxt = []
        for i in frontier:
            for j in nb[i]:
                ij = int(j)
                if d[ij] > h:
                    d[ij] = h
                    nxt.append(ij)
        frontier = nxt
    return d


def _inner_lips_indices(faces: np.ndarray, masks: dict[str, np.ndarray], nb: list[np.ndarray]) -> np.ndarray:
    """Dudak iç açıklığı sınır halkası (+1 adım dudak içi) veya açıkça verilmiş lips_inner maskesi."""
    out: set[int] = set()
    for k in ("lips_inner", "inner_mouth"):
        if k in masks and len(masks[k]):
            out.update(int(i) for i in np.asarray(masks[k]).reshape(-1))
    lips = masks.get("lips")
    if lips is not None and len(lips) > 0 and len(faces) > 0:
        e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        uniq, cnt = np.unique(np.sort(e, 1), axis=0, return_counts=True)
        b_edges = uniq[cnt == 1]
        if len(b_edges):
            b_verts = set(np.unique(b_edges).tolist())
            lip_set = set(int(i) for i in np.asarray(lips).reshape(-1))
            mouth_ring = b_verts & lip_set
            out.update(mouth_ring)
            for v in list(mouth_ring):
                for j in nb[v]:
                    if int(j) in lip_set:
                        out.add(int(j))
    return np.array(sorted(out), np.int64)


def face_offset_weights(
    n_verts: int,
    faces: np.ndarray,
    masks: dict[str, np.ndarray],
    primary_mask: np.ndarray | None = None,
    falloff_hops: int = 3,
) -> np.ndarray:
    """İkinci, yumuşak yüz ofset bölgesi ağırlıkları [0, 1].

    Kapsam: FLAME 'face' + 'forehead' eksi (göz küreleri, iç dudak, birincil burun/göz kapağı maskesi).
    Sınır/boyun/kulak/kafa derisi yönüne doğru komşuluk adımıyla (smoothstep) sıfıra iner.
    """
    include = np.zeros(n_verts, bool)
    for k in ("face", "forehead"):
        if k in masks and len(masks[k]):
            include[np.asarray(masks[k], np.int64)] = True
    if not include.any():
        return np.zeros(n_verts, np.float32)

    prim = np.zeros(n_verts, bool)
    if primary_mask is not None:
        prim = np.asarray(primary_mask).reshape(-1) > 0.5
    else:
        if "nose" in masks and len(masks["nose"]):
            prim[np.asarray(masks["nose"], np.int64)] = True
        for k in ("left_eye_region", "right_eye_region"):
            if k in masks and len(masks[k]):
                prim[np.asarray(masks[k], np.int64)] = True

    nb = _neighbors(n_verts, faces)
    eyeballs = np.zeros(n_verts, bool)
    for k in ("left_eyeball", "right_eyeball"):
        if k in masks and len(masks[k]):
            eyeballs[np.asarray(masks[k], np.int64)] = True
    prim[eyeballs] = False

    lips_in = _inner_lips_indices(faces, masks, nb)
    hard_excl = eyeballs.copy()
    if len(lips_in):
        hard_excl[lips_in] = True

    outer = ~(include | prim)
    for k in ("boundary", "neck", "left_ear", "right_ear", "scalp"):
        if k in masks and len(masks[k]):
            outer[np.asarray(masks[k], np.int64)] = True
    outer[eyeballs] = False

    active = include & ~prim & ~hard_excl & ~outer
    if not active.any():
        return np.zeros(n_verts, np.float32)

    if outer.any() and falloff_hops > 0:
        hops = _hops_from(n_verts, nb, np.nonzero(outer)[0], falloff_hops)
        t = np.clip(hops / float(falloff_hops), 0.0, 1.0)
        ramp = (t * t * (3.0 - 2.0 * t)).astype(np.float32)
    else:
        ramp = np.ones(n_verts, np.float32)

    if len(lips_in):
        lh = _hops_from(n_verts, nb, lips_in, 2)
        lt = np.clip(lh / 2.0, 0.0, 1.0)
        ramp = np.minimum(ramp, (lt * lt * (3.0 - 2.0 * lt)).astype(np.float32))

    return np.where(active, ramp, 0.0).astype(np.float32)


def _clamp_face_offset(d_raw: torch.Tensor, face_w: torch.Tensor, max_m: float) -> torch.Tensor:
    """Öklid normunu tanh ile max_m (≈ 6 mm) içine yumuşakça sıkıştırır."""
    if max_m <= 0.0:
        return torch.zeros_like(d_raw)
    norm = torch.sqrt((d_raw * d_raw).sum(dim=-1, keepdim=True) + 1e-12)
    scale = (max_m * torch.tanh(norm / max_m)) / norm
    return d_raw * scale * face_w


def _keep_face_components(mask: np.ndarray, ref: np.ndarray | None = None) -> np.ndarray:
    m = (mask > 0).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return m
    if ref is not None and np.any(ref):
        hit = np.unique(lab[(ref > 0) & (lab > 0)])
        if len(hit):
            return np.isin(lab, hit).astype(np.uint8)
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (lab == big).astype(np.uint8)


def build_contour_fields(seg: np.ndarray) -> dict[str, np.ndarray] | None:
    """MediaPipe multiclass maskesinden 2B uzaklık dönüşümü (px) + saç maskesi üretir.

    - dt_person: kişi (HAIR/BODY_SKIN/FACE_SKIN) dış sınırı (saf saç dış kenarları hariç)
    - dt_jaw:    çene/jawline için FACE_SKIN ile (BG/BODY_SKIN/CLOTHES/OTHER) sınırı
    """
    if seg is None or seg.ndim != 2 or seg.size == 0:
        return None
    seg_u8 = np.asarray(seg, np.uint8)
    k3 = np.ones((3, 3), np.uint8)

    face_raw = (seg_u8 == FACE_SKIN).astype(np.uint8)
    face_skin = _keep_face_components(face_raw) if face_raw.sum() >= 20 else face_raw

    person_raw = np.isin(seg_u8, (HAIR, BODY_SKIN, FACE_SKIN)).astype(np.uint8)
    if person_raw.sum() < 20:
        return None
    person = _keep_face_components(person_raw, face_skin if face_skin.sum() >= 20 else None)

    eroded_p = cv2.erode(person, k3, borderType=cv2.BORDER_REPLICATE)
    bnd_person = ((person > 0) & (eroded_p == 0)).astype(np.uint8)

    # Kişi sınırında saf saç kabarıklığını dışla; cilde bitişik pikselleri koru
    skin = ((seg_u8 == FACE_SKIN) | (seg_u8 == BODY_SKIN)).astype(np.uint8)
    if skin.sum() >= 20:
        near_skin = cv2.dilate(skin, k3, borderType=cv2.BORDER_REPLICATE) > 0
        bnd_skin_person = (bnd_person & near_skin).astype(np.uint8)
        if bnd_skin_person.sum() >= 10:
            bnd_person = bnd_skin_person

    if bnd_person.sum() < 10:
        return None
    dt_person = cv2.distanceTransform((bnd_person == 0).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)

    dt_jaw = dt_person
    if face_skin.sum() >= 20:
        non_face_non_hair = ((seg_u8 != FACE_SKIN) & (seg_u8 != HAIR)).astype(np.uint8)
        dil_other = cv2.dilate(non_face_non_hair, k3, borderType=cv2.BORDER_REPLICATE)
        bnd_jaw = ((face_skin > 0) & (dil_other > 0)).astype(np.uint8)
        if bnd_jaw.sum() >= 10:
            dt_jaw = cv2.distanceTransform((bnd_jaw == 0).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)

    return {"dt_person": dt_person, "dt_jaw": dt_jaw, "hair": (seg_u8 == HAIR)}


def _jaw_vertex_mask(verts: np.ndarray, masks: dict[str, np.ndarray], face_sel: np.ndarray) -> np.ndarray:
    """Kulakların altındaki çene/jawline vertex'leri (FLAME y yukarı)."""
    ear_idx = []
    for k in ("left_ear", "right_ear"):
        if k in masks and len(masks[k]):
            ear_idx.append(np.asarray(masks[k], np.int64))
    if ear_idx:
        ey = verts[np.concatenate(ear_idx), 1]
        y_cut = float(np.percentile(ey, 35))
    elif len(face_sel):
        y_cut = float(np.percentile(verts[face_sel, 1], 40))
    else:
        y_cut = float(np.median(verts[:, 1]))
    return verts[:, 1] < y_cut


def _huber(r: torch.Tensor, d: float = 4.0) -> torch.Tensor:
    return torch.where(r < d, 0.5 * r * r, d * (r - 0.5 * d))


def _visible_contour_mask(
    X_cam: torch.Tensor,
    uv: torch.Tensor,
    faces: torch.Tensor,
    cand_idx: torch.Tensor,
    z_tol: float = 0.008,
) -> torch.Tensor:
    """Aday siluet vertex'lerinden ön yüz üçgenleri tarafından örtülmeyenleri seçer."""
    m = len(cand_idx)
    if m == 0 or len(faces) == 0:
        return torch.ones(m, dtype=torch.bool, device=X_cam.device)

    f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
    v0, v1, v2 = X_cam[f0], X_cam[f1], X_cam[f2]
    fn = torch.cross(v1 - v0, v2 - v0, dim=-1)
    fc = (v0 + v1 + v2) / 3.0
    front = (v0[:, 2] > 1e-3) & (v1[:, 2] > 1e-3) & (v2[:, 2] > 1e-3) & ((fn * fc).sum(-1) < 0)
    if not front.any():
        return torch.ones(m, dtype=torch.bool, device=X_cam.device)

    ff = faces[front]
    p0, p1, p2 = uv[ff[:, 0]], uv[ff[:, 1]], uv[ff[:, 2]]
    z0, z1, z2 = X_cam[ff[:, 0], 2], X_cam[ff[:, 1], 2], X_cam[ff[:, 2], 2]

    umin = torch.minimum(torch.minimum(p0[:, 0], p1[:, 0]), p2[:, 0])
    umax = torch.maximum(torch.maximum(p0[:, 0], p1[:, 0]), p2[:, 0])
    vmin = torch.minimum(torch.minimum(p0[:, 1], p1[:, 1]), p2[:, 1])
    vmax = torch.maximum(torch.maximum(p0[:, 1], p1[:, 1]), p2[:, 1])
    zmin = torch.minimum(torch.minimum(z0, z1), z2)

    cu = uv[cand_idx, 0]
    cv = uv[cand_idx, 1]
    cz = X_cam[cand_idx, 2]

    hit = (
        (cu[:, None] >= umin[None])
        & (cu[:, None] <= umax[None])
        & (cv[:, None] >= vmin[None])
        & (cv[:, None] <= vmax[None])
        & (zmin[None] < cz[:, None] - z_tol)
    )
    mi, fi = torch.nonzero(hit, as_tuple=True)
    if len(mi) == 0:
        return torch.ones(m, dtype=torch.bool, device=X_cam.device)

    cid = cand_idx[mi]
    not_inc = (ff[fi, 0] != cid) & (ff[fi, 1] != cid) & (ff[fi, 2] != cid)
    mi, fi = mi[not_inc], fi[not_inc]
    if len(mi) == 0:
        return torch.ones(m, dtype=torch.bool, device=X_cam.device)

    q0, q1, q2 = p0[fi], p1[fi], p2[fi]
    e1 = q1 - q0
    e2 = q2 - q0
    ep = uv[cand_idx[mi]] - q0
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    good = det.abs() > 1e-6
    mi, fi, e1, e2, ep, det = mi[good], fi[good], e1[good], e2[good], ep[good], det[good]
    if len(mi) == 0:
        return torch.ones(m, dtype=torch.bool, device=X_cam.device)

    w1 = (ep[:, 0] * e2[:, 1] - ep[:, 1] * e2[:, 0]) / det
    w2 = (e1[:, 0] * ep[:, 1] - e1[:, 1] * ep[:, 0]) / det
    w0 = 1.0 - w1 - w2
    inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
    if not inside.any():
        return torch.ones(m, dtype=torch.bool, device=X_cam.device)

    z_tri = w0[inside] * z0[fi[inside]] + w1[inside] * z1[fi[inside]] + w2[inside] * z2[fi[inside]]
    occ_mi = mi[inside][z_tri < cz[mi[inside]] - z_tol]
    vis = torch.ones(m, dtype=torch.bool, device=X_cam.device)
    if len(occ_mi):
        vis[occ_mi] = False
    return vis


def _unpack_cam(cam, device, dtype):
    if isinstance(cam, dict):
        R = torch.as_tensor(cam["R"], device=device, dtype=dtype)
        t = torch.as_tensor(cam["t"], device=device, dtype=dtype)
        f = torch.as_tensor(cam["f"], device=device, dtype=dtype)
        cxy = torch.stack([
            torch.as_tensor(cam["cx"], device=device, dtype=dtype),
            torch.as_tensor(cam["cy"], device=device, dtype=dtype),
        ])
        return R, t, f, cxy
    return cam


def contour_loss(
    verts: torch.Tensor,
    faces: torch.Tensor,
    cam: dict | tuple,
    dist_field: torch.Tensor | dict,
    face_sel: torch.Tensor,
    normals: torch.Tensor | None = None,
    jaw_sel: torch.Tensor | None = None,
    hair_mask: torch.Tensor | None = None,
    graze: float = 0.15,
    trunc_px: float = 15.0,
    huber_delta: float = 4.0,
    return_err: bool = False,
    cache: dict | None = None,
    refresh: int = 10,
):
    """Tek bir görünümde yüz kontur kaybı (2B uzaklık dönüşümü + bilinear grid_sample).

    face_sel içindeki siluet vertex'lerini (|n·view_dir| < graze, görünür taraf) bulur,
    saç pikseline düşenleri dışlar, 2B uzaklık alanından gradyanlı olarak örnekler.
    """
    dev, dtype = verts.device, verts.dtype
    R, t, f, cxy = _unpack_cam(cam, dev, dtype)

    dt_both = None
    if isinstance(dist_field, dict):
        dt_both = dist_field.get("dt_both")
        dt_p = dist_field["dt_person"]
        dt_j = dist_field.get("dt_jaw", dt_p)
        if hair_mask is None:
            hair_mask = dist_field.get("hair")
    else:
        dt_p = dist_field
        dt_j = dist_field

    if dt_both is not None:
        if dt_both.device != dev or dt_both.dtype != dtype:
            dt_both = dt_both.to(device=dev, dtype=dtype)
        H, W = int(dt_both.shape[-2]), int(dt_both.shape[-1])
    else:
        if dt_p.ndim == 2:
            dt_p = dt_p[None, None]
        if dt_p.device != dev or dt_p.dtype != dtype:
            dt_p = dt_p.to(device=dev, dtype=dtype)
        if dt_j is not dt_p:
            if dt_j.ndim == 2:
                dt_j = dt_j[None, None]
            if dt_j.device != dev or dt_j.dtype != dtype:
                dt_j = dt_j.to(device=dev, dtype=dtype)
        H, W = int(dt_p.shape[-2]), int(dt_p.shape[-1])

    if hair_mask is not None and (hair_mask.device != dev or hair_mask.dtype != torch.bool):
        hair_mask = hair_mask.to(device=dev, dtype=torch.bool)
    if jaw_sel is not None and (jaw_sel.device != dev or jaw_sel.dtype != torch.bool):
        jaw_sel = jaw_sel.to(device=dev, dtype=torch.bool)

    face_sel = face_sel.to(device=dev)
    if face_sel.dtype == torch.bool:
        fsel_idx = torch.nonzero(face_sel, as_tuple=True)[0]
    else:
        fsel_idx = face_sel.long()

    zero = verts.sum() * 0.0
    if len(fsel_idx) == 0 or H < 2 or W < 2:
        return (zero, float("nan"), 0) if return_err else zero

    with torch.no_grad():
        vn = normals if normals is not None else vertex_normals(verts[None], faces)[0]
        Rd, td, fd, cxyd = R.detach(), t.detach(), f.detach(), cxy.detach()
        X_all = verts.detach() @ Rd.T + td
        z_all = X_all[:, 2].clamp(min=1e-3)
        uv_all = torch.stack([fd * X_all[:, 0] / z_all + cxyd[0], fd * X_all[:, 1] / z_all + cxyd[1]], dim=-1)

        Xf = X_all[fsel_idx]
        Nf = vn[fsel_idx] @ Rd.T
        vdir = -Xf / Xf.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        ndotv = (Nf * vdir).sum(dim=-1)
        uvf = uv_all[fsel_idx]

        ok = (
            (Xf[:, 2] > 1e-3)
            & (ndotv.abs() < graze)
            & (uvf[:, 0] >= 1.0)
            & (uvf[:, 0] <= W - 2.0)
            & (uvf[:, 1] >= 1.0)
            & (uvf[:, 1] <= H - 2.0)
        )
        cand = fsel_idx[ok]
        if len(cand) > 0:
            # Görünürlük testi pahalı: önbellek verilmişse yalnız her `refresh` çağrıda bir yenile
            if cache is not None and cache.get("n", 0) % refresh != 0 and "vis_ids" in cache:
                cand = cand[torch.isin(cand, cache["vis_ids"])]
            else:
                vis = _visible_contour_mask(X_all, uv_all, faces, cand)
                cand = cand[vis]
                if cache is not None:
                    cache["vis_ids"] = cand
        if cache is not None:
            cache["n"] = cache.get("n", 0) + 1
        if len(cand) > 0 and hair_mask is not None:
            px = uv_all[cand, 0].round().long().clamp(0, W - 1)
            py = uv_all[cand, 1].round().long().clamp(0, H - 1)
            cand = cand[~hair_mask[py, px]]

    if len(cand) == 0:
        return (zero, float("nan"), 0) if return_err else zero

    Xc = verts[cand] @ R.T + t
    zc = Xc[:, 2].clamp(min=1e-3)
    uv = torch.stack([f * Xc[:, 0] / zc + cxy[0], f * Xc[:, 1] / zc + cxy[1]], dim=-1)
    gx = 2.0 * uv[:, 0] / float(W - 1) - 1.0
    gy = 2.0 * uv[:, 1] / float(H - 1) - 1.0
    grid = torch.stack([gx, gy], dim=-1).view(1, 1, -1, 2)

    if jaw_sel is not None and (dt_both is not None or dt_j is not dt_p):
        is_jaw = jaw_sel[cand]
        if dt_both is not None:
            sampled = F.grid_sample(dt_both, grid, mode="bilinear", padding_mode="border", align_corners=True)
            d = torch.where(is_jaw, sampled[0, 1, 0], sampled[0, 0, 0])
        else:
            dp = F.grid_sample(dt_p, grid, mode="bilinear", padding_mode="border", align_corners=True).reshape(-1)
            dj = F.grid_sample(dt_j, grid, mode="bilinear", padding_mode="border", align_corners=True).reshape(-1)
            d = torch.where(is_jaw, dj, dp)
    else:
        src = dt_both[:, :1] if dt_both is not None else dt_p
        d = F.grid_sample(src, grid, mode="bilinear", padding_mode="border", align_corners=True).reshape(-1)

    d_trunc = d.clamp(max=trunc_px)
    loss = _huber(d_trunc, huber_delta).mean()
    if return_err:
        return loss, float(d.detach().mean()), int(len(cand))
    return loss


def _rot_to_rvec(R: np.ndarray) -> np.ndarray:
    r, _ = cv2.Rodrigues(np.asarray(R, np.float64))
    return r.reshape(3)


def _profile_init(verts: np.ndarray, mid: np.ndarray, pv: ProfileView, f: float):
    """Profil kamerası başlangıcı: yaw ±90'dan burnu doğru yöne bakanı seç, ölçek/öteleme ile kenara hizala."""
    w, h = pv.size
    cx, cy = w / 2, h / 2
    best = None
    for th in (math.pi / 2, -math.pi / 2):
        Ry = np.array([[math.cos(th), 0, math.sin(th)], [0, 1, 0], [-math.sin(th), 0, math.cos(th)]])
        R = C_FLIP @ Ry
        Xc = verts[mid] @ R.T + np.array([0, 0, 0.5])
        u = f * Xc[:, 0] / Xc[:, 2]
        tip_i = int(np.argmax(verts[mid, 2]))
        # burun ucu orta hattın en önündeki nokta: görüntüde yüzün baktığı tarafta olmalı
        side = np.sign(u[tip_i] - np.median(u))
        if side == pv.edge.facing:
            best = (R, Xc, u)
    if best is None:
        th = math.pi / 2 * pv.edge.facing
        Ry = np.array([[math.cos(th), 0, math.sin(th)], [0, 1, 0], [-math.sin(th), 0, math.cos(th)]])
        R = C_FLIP @ Ry
        Xc = verts[mid] @ R.T + np.array([0, 0, 0.5])
        best = (R, Xc, f * Xc[:, 0] / Xc[:, 2])
    R, Xc, u = best
    v = f * Xc[:, 1] / Xc[:, 2]
    # ölçek: model orta hattının yüksekliği ≈ hedef yüz yüksekliği
    tgt = pv.edge.points
    model_h = max(v.max() - v.min(), 1e-6)
    target_h = max(tgt[:, 1].max() - tgt[:, 1].min(), 1.0)
    z = 0.5 * model_h / target_h
    # öteleme: burun ucu (en çıkıntılı nokta) hizası
    tip_i = int(np.argmax(verts[mid, 2]))
    t_idx = int(np.argmax(tgt[:, 0] * pv.edge.facing))
    Xt = verts[mid][tip_i] @ R.T
    tz = z
    tx = (tgt[t_idx, 0] - cx) * (Xt[2] + tz) / f - Xt[0]
    ty = (tgt[t_idx, 1] - cy) * (Xt[2] + tz) / f - Xt[1]
    # R burada birleşik (R_i · C); optimizasyon R_i'yi tutar → R_i = R · C (C kendi tersidir)
    return _rot_to_rvec(R @ C_FLIP), np.array([tx, ty, tz])


def refine_with_profiles(fit: FitResult, lm_views: list[View], profiles: list[ProfileView], flame: FLAME,
                         emb: LandmarkEmbedding, masks: dict[str, np.ndarray], iters: int = REFINE_ITERS,
                         log=print, deadline: float | None = None) -> RefineResult:
    """`deadline` (time.time() cinsinden): aşılırsa optimizasyon adımları erken biter (o ana kadarki en iyi durum
    korunur) — süre bütçesi için; hızlı moda düşülmez."""
    t0 = time.time()
    dev = flame.v_template.device
    C = torch.tensor(C_FLIP, device=dev, dtype=torch.float32)
    faces = flame.faces
    V0 = fit.verts
    mid = midline_indices(V0, masks)
    mid_t = torch.as_tensor(mid, device=dev)

    # --- landmark görünümleri (hızlı moddan devralınan kameralar)
    lmv = [v for v in lm_views if v.lmk is not None and v.slot in fit.cameras]
    mp_idx = emb.mp_idx
    face_idx = torch.as_tensor(emb.face_idx, device=dev)
    bary = torch.as_tensor(emb.bary, device=dev)
    base_w = torch.tensor([config.W_NOSE if int(i) in NOSE_MP_IDX else config.W_EYE if int(i) in EYE_MP_IDX else 1.0
                           for i in mp_idx], device=dev)
    view_w_lm = view_landmark_weights(base_w, [v.slot for v in lmv], mp_idx)   # (N,L) alttan foto: burun ×2
    tgt_lm = torch.stack([torch.as_tensor(v.lmk[mp_idx], device=dev) for v in lmv])
    cam0 = [fit.cameras[v.slot] for v in lmv]
    longs_lm = torch.tensor([max(v.size) for v in lmv], device=dev, dtype=torch.float32)
    cxy_lm = torch.tensor([[c["cx"], c["cy"]] for c in cam0], device=dev, dtype=torch.float32)
    # Görünüm başına göreli odak ofsetlerini (EXIF / karışık lens) fit.cameras'tan koru
    lm_f_ratios = [float(c["f"]) / max(v.size) for c, v in zip(cam0, lmv)]
    pr_f_ratios: list[float | None] = []
    for pv in profiles:
        w_p, h_p = pv.size
        long_p = max(w_p, h_p)
        cam_p = fit.cameras.get(pv.slot)
        f_cam_p = _valid_positive(cam_p.get("f")) if isinstance(cam_p, dict) else None
        if f_cam_p is not None:
            pr_f_ratios.append(f_cam_p / long_p)
        else:
            pr_f_ratios.append(_valid_positive(getattr(pv, "f_ratio", None)))
    f_ratio, delta_lm_list, delta_pr_list = compute_focal_deltas(lm_f_ratios, pr_f_ratios)
    delta_lm = torch.tensor(delta_lm_list, device=dev, dtype=torch.float32)
    delta_pr = torch.tensor(delta_pr_list, device=dev, dtype=torch.float32)
    # fit.cameras["R"] = R_i @ C  →  R_i = R_comb @ C
    rvec_lm = torch.tensor(np.array([_rot_to_rvec(np.asarray(c["R"]) @ C_FLIP) for c in cam0]), device=dev,
                           dtype=torch.float32, requires_grad=True)
    tvec_lm = torch.tensor(np.array([c["t"] for c in cam0]), device=dev, dtype=torch.float32, requires_grad=True)
    log_f = torch.tensor([math.log(f_ratio)], device=dev, requires_grad=True)

    # --- profil görünümleri
    pr_r, pr_t, pr_tgt, pr_cxy, pr_long, pr_cov = [], [], [], [], [], []
    for k, pv in enumerate(profiles):
        w, h = pv.size
        f_pr_init = f_ratio * math.exp(delta_pr_list[k]) * max(w, h)
        r, t = _profile_init(V0, mid, pv, f_pr_init)
        pr_r.append(r)
        pr_t.append(t)
        pr_tgt.append(torch.as_tensor(pv.edge.points, device=dev))
        pr_cxy.append([w / 2, h / 2])
        pr_long.append(max(w, h))
        cov = np.zeros(h + 1, bool)
        cov[np.clip(pv.edge.points[:, 1].astype(int), 0, h)] = True
        cov = cv2.dilate(cov.astype(np.uint8).reshape(-1, 1), np.ones((5, 1), np.uint8)).reshape(-1).astype(bool)
        pr_cov.append(torch.as_tensor(cov, device=dev))
    has_pr = len(profiles) > 0
    if has_pr:
        rvec_pr = torch.tensor(np.array(pr_r), device=dev, dtype=torch.float32, requires_grad=True)
        tvec_pr = torch.tensor(np.array(pr_t), device=dev, dtype=torch.float32, requires_grad=True)

    # --- şekil parametreleri + burun ofseti
    n_shape = len(fit.shape)
    shape = torch.tensor(fit.shape[None], device=dev, dtype=torch.float32, requires_grad=True)
    expr = torch.tensor(fit.expr[None], device=dev, dtype=torch.float32, requires_grad=True)
    jaw = torch.tensor(fit.jaw[None], device=dev, dtype=torch.float32, requires_grad=True)
    nose_idx = masks.get("nose")
    n_v = flame.n_verts
    offmask = torch.zeros(n_v, 1, device=dev)
    if nose_idx is not None:
        offmask[torch.as_tensor(nose_idx, device=dev)] = 1.0
    # Göz kapakları: FLAME'in hazır göz kapakları kişinin açık gözünden daha kapalı olabiliyor → göz akı göz kapağı
    # derisine boyanıyordu. Göz bölgesi noktaları da (göz küreleri HARİÇ) göz konturu landmark'larına oturacak kadar
    # serbest; Laplacian düzgünlük korunur.
    eye_sel = np.zeros(n_v, bool)
    for k in ("left_eye_region", "right_eye_region"):
        if k in masks:
            eye_sel[masks[k]] = True
    for k in ("left_eyeball", "right_eyeball"):
        if k in masks:
            eye_sel[masks[k]] = False
    if eye_sel.any():
        offmask[torch.as_tensor(np.nonzero(eye_sel)[0], device=dev)] = 1.0
    has_off = bool(offmask.sum() > 0)
    D = torch.zeros(n_v, 3, device=dev, requires_grad=True)
    faces_np = faces.cpu().numpy()
    L = uniform_laplacian(n_v, faces_np, dev)
    pr_cxy_t = [torch.tensor(c, device=dev, dtype=torch.float32) for c in pr_cxy]

    # --- tüm yüz siluet iyileştirmesi (config.FACE_SIL ile açılır; hata olursa sessizce düşer)
    use_face_sil = False
    sil_failed = False
    face_w = torch.zeros(n_v, 1, device=dev)
    D_face = torch.zeros(n_v, 3, device=dev, requires_grad=True)
    face_sel_t = torch.zeros(0, dtype=torch.long, device=dev)
    jaw_sel_t = None
    lm_sil: list[tuple[int, str, float, dict]] = []
    pr_sil: list[tuple[int, str, float, dict]] = []
    face_max_m = float(config.FACE_MAX_OFFSET_MM) / 1000.0
    face_trunc_px = float(config.FACE_SIL_TRUNC_PX)
    w_face_sil = float(config.W_FACE_SIL)
    w_face_lap = float(config.W_FACE_LAP)
    w_face_off = float(config.W_FACE_OFF)
    face_off_scale = 1.0
    lap_w = torch.full((n_v, 1), W_LAP, device=dev, dtype=torch.float32)

    if config.FACE_SIL:
        try:
            prim_np = offmask[:, 0].detach().cpu().numpy() > 0.5
            fw_np = face_offset_weights(n_v, faces_np, masks, primary_mask=prim_np, falloff_hops=3)
            if fw_np.max() > 0:
                face_w = torch.as_tensor(fw_np[:, None], device=dev, dtype=torch.float32)
                face_idx_np = np.nonzero(fw_np > 0.05)[0]
                face_sel_t = torch.as_tensor(face_idx_np, device=dev, dtype=torch.long)
                jaw_sel_t = torch.as_tensor(_jaw_vertex_mask(V0, masks, face_idx_np), device=dev, dtype=torch.bool)
                face_off_scale = min(1.0, 200.0 / max(float(fw_np.sum()), 1.0))
                lap_w = torch.where(face_w > 0, torch.full_like(face_w, w_face_lap), lap_w)

                def _prep_fields(seg_arr, w_im: int, h_im: int):
                    if seg_arr is None:
                        return None
                    if seg_arr.shape[:2] != (h_im, w_im):
                        seg_arr = cv2.resize(seg_arr, (w_im, h_im), interpolation=cv2.INTER_NEAREST)
                    fld = build_contour_fields(seg_arr)
                    if fld is None:
                        return None
                    dt_p = torch.as_tensor(fld["dt_person"], device=dev, dtype=torch.float32)[None, None]
                    dt_j = torch.as_tensor(fld["dt_jaw"], device=dev, dtype=torch.float32)[None, None]
                    dt_both = torch.cat([dt_p, dt_j], dim=1)
                    hair_t = torch.as_tensor(fld["hair"], device=dev, dtype=torch.bool)
                    return {"dt_person": dt_p, "dt_jaw": dt_j, "dt_both": dt_both, "hair": hair_t}

                for i, v in enumerate(lmv):
                    seg = getattr(v, "seg", None)
                    if seg is None and v.image is not None and v.image.size > 0 and bool(np.any(v.image)):
                        try:
                            from .segment import segment as _segment

                            seg = _segment(v.image)
                            v.seg = seg
                        except Exception as se:
                            log(f"face_sil segmentasyon atlandı ({v.slot}): {se!r}")
                            seg = None
                    w_im, h_im = v.size
                    ft = _prep_fields(seg, w_im, h_im)
                    if ft is not None:
                        lm_sil.append((i, v.slot, float(getattr(v, "weight", 1.0)), ft))

                for k, pv in enumerate(profiles):
                    seg = getattr(pv, "seg", None)
                    if seg is None and getattr(pv, "edge", None) is not None:
                        seg = getattr(pv.edge, "mask", None)
                    w_im, h_im = pv.size
                    ft = _prep_fields(seg, w_im, h_im)
                    if ft is not None:
                        pr_sil.append((k, pv.slot, float(getattr(pv, "weight", 1.0)), ft))

                if (lm_sil or pr_sil) and len(face_sel_t) > 0:
                    use_face_sil = True
        except Exception as e:
            log(f"face_sil devre dışı (kurulum hatası): {e!r}")
            use_face_sil = False
            face_w = torch.zeros(n_v, 1, device=dev)
            lap_w = torch.full((n_v, 1), W_LAP, device=dev, dtype=torch.float32)

    # --- burun silueti (45° fotoğraflar): burnun dış hattı kişi sınırına (config.NOSE_SIL; varsayılan kapalı)
    nose_sil: list[tuple[int, str, float, dict]] = []
    nose_sel_t = torch.zeros(0, dtype=torch.long, device=dev)
    if config.NOSE_SIL and use_face_sil and nose_idx is not None and len(nose_idx):
        # Burnun dudağa komşu en alt orta kısmı (kolumella tabanı/subnasale) hariç: 45°'de bu noktalar üst dudağın dış
        # hattına çekilip burun–dudak çukurunu dolduruyordu (profilde 3–5 mm taşma).
        ni = np.asarray(nose_idx, np.int64)
        Pn = np.asarray(V0)[ni]
        mid_x = float(np.median(Pn[:, 0]))
        tip_y = float(Pn[np.argmax(Pn[:, 2]), 1])
        near_mid = np.abs(Pn[:, 0] - mid_x) < 0.004
        sub_y = float(Pn[near_mid, 1].min()) if near_mid.any() else float(Pn[:, 1].min())
        cut_y = sub_y + float(config.NOSE_SIL_BASE_FRAC) * max(tip_y - sub_y, 0.0)
        keep = ~((np.abs(Pn[:, 0] - mid_x) < 0.007) & (Pn[:, 1] < cut_y))
        # Kök/üst sırt hariç: 45°'de bu kısmın dış hattı göz çukuru/kaşla karışıyor (Kişi 1'de kök 2,1→3,4 mm kötüleşti)
        keep &= Pn[:, 1] < tip_y + float(config.NOSE_SIL_TOP_MM) / 1000.0
        nose_sel_t = torch.as_tensor(ni[keep], device=dev)
        for i, slot, wv, ft in lm_sil:
            yaw_i = abs(float(getattr(lmv[i], "yaw", 0.0)))
            if 20.0 <= yaw_i <= 75.0:            # önde/alttan burun yüzün içinde kalır, siluet vermez
                nose_sil.append((i, slot, wv, ft))
        if nose_sil:
            log(f"burun silueti açık: {[s for _, s, _, _ in nose_sil]}")
    nose_sil_cache: dict[str, dict] = {}

    def nose_sil_loss(verts):
        if not nose_sil or sil_failed:
            return torch.zeros((), device=dev)
        with torch.no_grad():
            vn = vertex_normals(verts[None], faces)[0]
        Rl = batch_rodrigues(rvec_lm) @ C
        fl = torch.exp(log_f + delta_lm) * longs_lm
        total = torch.zeros((), device=dev)
        for i, slot, wv, ft in nose_sil:
            lv = contour_loss(verts, faces, (Rl[i], tvec_lm[i], fl[i], cxy_lm[i]), ft, nose_sel_t, normals=vn,
                              trunc_px=face_trunc_px, return_err=False, cache=nose_sil_cache.setdefault(slot, {}))
            if torch.isfinite(lv):
                total = total + wv * lv
        return float(config.W_NOSE_SIL) * total / max(len(nose_sil), 1)

    def pose_vec():
        z = torch.zeros(1, 3, device=dev)
        return torch.cat([z, z, jaw, z, z], dim=1)

    def current_offsets():
        d_prim = D * offmask
        if use_face_sil and not sil_failed:
            d_face = _clamp_face_offset(D_face, face_w, face_max_m)
        else:
            d_face = None
        return d_prim, d_face

    def current_verts():
        v = flame(shape=shape, expr=expr, pose=pose_vec())[0]
        d_prim, d_face = current_offsets()
        return v + d_prim if d_face is None else v + d_prim + d_face

    def proj(X, rvec, tvec, f, cxy):
        R = batch_rodrigues(rvec[None])[0] @ C
        Xc = X @ R.T + tvec
        z = Xc[:, 2].clamp(min=1e-3)
        return torch.stack([f * Xc[:, 0] / z + cxy[0], f * Xc[:, 1] / z + cxy[1]], -1), R

    def huber(r, d=4.0):
        return _huber(r, d)

    def lm_loss(verts):
        lm3d = landmarks_3d(verts[None], faces, face_idx, bary)[0]
        R = batch_rodrigues(rvec_lm) @ C
        Xc = torch.einsum("nij,lj->nli", R, lm3d) + tvec_lm[:, None]
        f = torch.exp(log_f + delta_lm) * longs_lm
        uv = Xc[..., :2] / Xc[..., 2:3].clamp(min=1e-3) * f[:, None, None] + cxy_lm[:, None]
        with torch.no_grad():
            vn = vertex_normals(verts[None], faces)[0]
            n = (vn[faces[face_idx]] * bary[..., None]).sum(1)
            cos = -torch.einsum("nij,lj->nli", R, n)[..., 2]
            vis = ((cos - 0.05) / 0.3).clamp(0, 1)
        w = view_w_lm * vis
        res = (uv - tgt_lm).norm(dim=-1)
        return (w * huber(res)).sum() / w.sum().clamp(min=1.0)

    def pr_loss(verts, k, return_err=False):
        f = torch.exp(log_f + delta_pr[k]) * pr_long[k]
        m, _ = proj(verts[mid_t], rvec_pr[k], tvec_pr[k], f, pr_cxy_t[k])
        tgt = pr_tgt[k]
        cov = pr_cov[k]
        rows = m[:, 1].round().long().clamp(0, cov.shape[0] - 1)
        mvalid = cov[rows]
        dmat = torch.cdist(m, tgt)                                   # (K,N)
        d1 = dmat.min(1).values[mvalid]                               # model → hedef (yalnız hedefin olduğu satırlar)
        # hedef → model: hedefin TAMAMI (yalnız modelin kapladığı satırlar alınırsa model büzülerek kaybı sıfırlar)
        d2 = dmat.min(0).values
        if return_err:
            return float(torch.cat([d1, d2]).mean()) if (len(d1) + len(d2)) else float("nan")
        l1 = huber(d1).mean() if len(d1) else torch.zeros((), device=dev)
        l2 = huber(d2).mean() if len(d2) else torch.zeros((), device=dev)
        return l1 + l2

    sil_cache: dict[str, dict] = {}

    def sil_loss_all(verts, include_pr: bool = True, return_errs: bool = False, stage_scale: float = 1.0):
        nonlocal sil_failed
        if not use_face_sil or sil_failed:
            return ({} if return_errs else torch.zeros((), device=dev))
        try:
            with torch.no_grad():
                vn = vertex_normals(verts[None], faces)[0]
            Rl = batch_rodrigues(rvec_lm) @ C if len(lmv) else None
            fl = torch.exp(log_f + delta_lm) * longs_lm if len(lmv) else None
            errs: dict[str, float] = {}
            total = torch.zeros((), device=dev)
            w_sum = 0.0
            for i, slot, wv, ft in lm_sil:
                cam_i = (Rl[i], tvec_lm[i], fl[i], cxy_lm[i])
                if return_errs:
                    _, epx, npts = contour_loss(
                        verts, faces, cam_i, ft, face_sel_t, normals=vn, jaw_sel=jaw_sel_t,
                        trunc_px=face_trunc_px, return_err=True,
                    )
                    if npts > 0 and math.isfinite(epx):
                        errs[slot] = epx
                else:
                    lv = contour_loss(
                        verts, faces, cam_i, ft, face_sel_t, normals=vn, jaw_sel=jaw_sel_t,
                        trunc_px=face_trunc_px, return_err=False, cache=sil_cache.setdefault(slot, {}),
                    )
                    if torch.isfinite(lv):
                        total = total + wv * lv
                        w_sum += wv
            if include_pr and has_pr and pr_sil:
                Rp = batch_rodrigues(rvec_pr) @ C
                for k, slot, wv, ft in pr_sil:
                    fp = torch.exp(log_f + delta_pr[k]) * pr_long[k]
                    cam_k = (Rp[k], tvec_pr[k], fp, pr_cxy_t[k])
                    if return_errs:
                        _, epx, npts = contour_loss(
                            verts, faces, cam_k, ft, face_sel_t, normals=vn, jaw_sel=jaw_sel_t,
                            trunc_px=face_trunc_px, return_err=True,
                        )
                        if npts > 0 and math.isfinite(epx):
                            errs[slot] = epx
                    else:
                        lv = contour_loss(
                            verts, faces, cam_k, ft, face_sel_t, normals=vn, jaw_sel=jaw_sel_t,
                            trunc_px=face_trunc_px, return_err=False, cache=sil_cache.setdefault(slot, {}),
                        )
                        if torch.isfinite(lv):
                            total = total + wv * lv
                            w_sum += wv
            if return_errs:
                return errs
            if w_sum <= 0.0:
                return torch.zeros((), device=dev)
            view_scale = min(1.0, 3.0 / w_sum)
            return stage_scale * w_face_sil * view_scale * total
        except Exception as e:
            log(f"face_sil devre dışı (çalışma hatası): {e!r}")
            sil_failed = True
            return ({} if return_errs else torch.zeros((), device=dev))

    losses = []

    def run(params, n_it, use_shape, use_off, sil_scale: float = 0.0, cosine_decay: bool = False):
        params = [p for p in params if p["params"]]
        if not params or n_it <= 0:
            return
        opt = torch.optim.Adam(params)
        sched = (
            torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(n_it, 1), eta_min=2e-5)
            if cosine_decay
            else None
        )
        for it in range(n_it):
            if deadline is not None and time.time() > deadline:
                log(f"refine: süre bütçesi doldu, {it}/{n_it} adımda kesildi")
                break
            opt.zero_grad()
            verts = current_verts()
            loss = lm_loss(verts) if len(lmv) else torch.zeros((), device=dev)
            if has_pr:
                for k in range(len(profiles)):
                    loss = loss + W_PROFILE * profiles[k].weight * pr_loss(verts, k)
            if sil_scale > 0.0 and use_face_sil and not sil_failed:
                loss = loss + sil_loss_all(verts, include_pr=has_pr, return_errs=False, stage_scale=sil_scale)
            if use_off and nose_sil:
                loss = loss + nose_sil_loss(verts)
            if use_shape:
                loss = loss + config.W_SHAPE * shape.pow(2).sum() + config.W_EXPR * expr.pow(2).sum() \
                    + config.W_JAW * jaw.pow(2).sum()
            if use_off:
                d_prim, d_face = current_offsets()
                if d_face is not None:
                    LD = torch.sparse.mm(L, d_prim + d_face)
                    loss = (
                        loss
                        + (lap_w * LD.pow(2)).sum()
                        + W_OFF * d_prim.pow(2).sum()
                        + (w_face_off * face_off_scale) * d_face.pow(2).sum()
                    )
                elif has_off:
                    LD = torch.sparse.mm(L, d_prim)
                    loss = loss + W_LAP * LD.pow(2).sum() + W_OFF * d_prim.pow(2).sum()
            if loss.requires_grad:
                loss.backward()
                opt.step()
            if sched is not None:
                sched.step()
            if it % 50 == 0 or it == n_it - 1:
                losses.append(loss.item())

    contour_before: dict[str, float] = {}
    if use_face_sil and lm_sil:
        with torch.no_grad():
            contour_before.update(sil_loss_all(current_verts(), include_pr=False, return_errs=True))

    if has_pr:
        # 1) yalnız profil kameraları (hizalama)
        run([{"params": [rvec_pr], "lr": 1e-2}, {"params": [tvec_pr], "lr": 3e-3}], 150, False, False, sil_scale=0.0)
        if use_face_sil and pr_sil and not sil_failed:
            with torch.no_grad():
                for slot, epx in sil_loss_all(current_verts(), include_pr=True, return_errs=True).items():
                    if slot not in contour_before:
                        contour_before[slot] = epx
        # 2) şekil + tüm kameralar (siluet hafif ağırlıkla: landmark'ları kaydırmasın)
        run([{"params": [rvec_pr, rvec_lm], "lr": 3e-3}, {"params": [tvec_pr, tvec_lm], "lr": 1e-3},
             {"params": [shape], "lr": 1e-2}, {"params": [expr], "lr": 5e-3}, {"params": [jaw], "lr": 2e-3},
             {"params": [log_f], "lr": 2e-3}], iters, True, False, sil_scale=0.15 if use_face_sil else 0.0)

    # 3) burun/göz kapağı + yumuşak yüz ofseti (kameralar ve küresel şekil sabit → landmark bozulmaz)
    if has_off or (use_face_sil and not sil_failed):
        p3 = []
        if has_off:
            p3.append({"params": [D], "lr": 2e-4})
        if use_face_sil and not sil_failed:
            p3.append({"params": [D_face], "lr": 3e-4})
        if has_pr:
            p3.append({"params": [rvec_pr], "lr": 1e-3})
        run(p3, max(iters // 2, 40), False, True, sil_scale=1.0 if use_face_sil else 0.0, cosine_decay=use_face_sil)

    with torch.no_grad():
        verts = current_verts()
        cams = dict(fit.cameras)
        errs = dict(fit.errors_px)
        Rl = batch_rodrigues(rvec_lm) @ C
        fl = torch.exp(log_f + delta_lm) * longs_lm
        for i, v in enumerate(lmv):
            cams[v.slot] = {"R": Rl[i].cpu().numpy().tolist(), "t": tvec_lm[i].cpu().numpy().tolist(),
                            "f": float(fl[i]), "cx": float(cxy_lm[i, 0]), "cy": float(cxy_lm[i, 1])}
        if len(lmv):
            # İyileştirilmiş vertex ve kameralarla landmark hatalarını yeniden hesapla (fit_fast görünürlük ağırlığı)
            lm3d = landmarks_3d(verts[None], faces, face_idx, bary)[0]
            Xc = torch.einsum("nij,lj->nli", Rl, lm3d) + tvec_lm[:, None]
            uv = Xc[..., :2] / Xc[..., 2:3].clamp(min=1e-3) * fl[:, None, None] + cxy_lm[:, None]
            vn = vertex_normals(verts[None], faces)[0]
            n = (vn[faces[face_idx]] * bary[..., None]).sum(1)
            cos = -torch.einsum("nij,lj->nli", Rl, n)[..., 2]
            vis = ((cos - 0.05) / 0.3).clamp(0, 1)
            err = ((uv - tgt_lm).norm(dim=-1) * vis).sum(1) / vis.sum(1).clamp(min=1)
            for i, v in enumerate(lmv):
                errs[v.slot] = float(err[i])
        perr = {}
        for k, pv in enumerate(profiles):
            R = batch_rodrigues(rvec_pr[k][None])[0] @ C
            cams[pv.slot] = {"R": R.cpu().numpy().tolist(), "t": tvec_pr[k].cpu().numpy().tolist(),
                             "f": float(torch.exp(log_f + delta_pr[k]) * pr_long[k]), "cx": pr_cxy[k][0], "cy": pr_cxy[k][1]}
            perr[pv.slot] = pr_loss(verts, k, return_err=True)
        d_prim, d_face = current_offsets()
        off = float(d_prim.norm(dim=1).max()) * 1000
        face_off = float(d_face.norm(dim=1).max()) * 1000 if d_face is not None else 0.0
        contour_after = sil_loss_all(verts, include_pr=has_pr, return_errs=True) if (use_face_sil and not sil_failed) else {}
    new_fit = FitResult(shape=shape.detach().cpu().numpy()[0], expr=expr.detach().cpu().numpy()[0],
                        jaw=jaw.detach().cpu().numpy()[0], verts=verts.cpu().numpy(), cameras=cams,
                        errors_px=errs, losses=fit.losses + losses, seconds=fit.seconds)
    secs = time.time() - t0
    sil_msg = ""
    if contour_before or contour_after:
        parts = []
        for slot in sorted(set(contour_before) | set(contour_after)):
            b = contour_before.get(slot, float("nan"))
            a = contour_after.get(slot, float("nan"))
            parts.append(f"{slot}={b:.1f}->{a:.1f}")
        sil_msg = f", kontur(px): {', '.join(parts)}, yüz ofseti maks {face_off:.2f} mm"
    log(f"refine: {secs:.2f} sn, profil hata(px): {perr}, burun ofseti maks {off:.2f} mm{sil_msg}")
    return RefineResult(
        fit=new_fit,
        profile_err_px=perr,
        offset_max_mm=off,
        seconds=secs,
        contour_err_before_px=contour_before,
        contour_err_after_px=contour_after,
        face_offset_max_mm=face_off,
    )
