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

from . import config
from .fit_fast import C_FLIP, FitResult, vertex_normals
from .flame import FLAME, LandmarkEmbedding, batch_rodrigues, landmarks_3d
from .landmarks import EYE_MP_IDX, NOSE_MP_IDX, View
from .segment import ProfileEdge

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

    @property
    def size(self):
        h, w = self.image.shape[:2]
        return w, h


@dataclass
class RefineResult:
    fit: FitResult
    profile_err_px: dict[str, float] = field(default_factory=dict)
    offset_max_mm: float = 0.0
    seconds: float = 0.0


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
                         log=print) -> RefineResult:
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
    tgt_lm = torch.stack([torch.as_tensor(v.lmk[mp_idx], device=dev) for v in lmv])
    cam0 = [fit.cameras[v.slot] for v in lmv]
    longs_lm = torch.tensor([max(v.size) for v in lmv], device=dev, dtype=torch.float32)
    cxy_lm = torch.tensor([[c["cx"], c["cy"]] for c in cam0], device=dev, dtype=torch.float32)
    f_ratio = float(np.median([c["f"] / max(v.size) for c, v in zip(cam0, lmv)]))
    # fit.cameras["R"] = R_i @ C  →  R_i = R_comb @ C
    rvec_lm = torch.tensor(np.array([_rot_to_rvec(np.asarray(c["R"]) @ C_FLIP) for c in cam0]), device=dev,
                           dtype=torch.float32, requires_grad=True)
    tvec_lm = torch.tensor(np.array([c["t"] for c in cam0]), device=dev, dtype=torch.float32, requires_grad=True)
    log_f = torch.tensor([math.log(f_ratio)], device=dev, requires_grad=True)

    # --- profil görünümleri
    pr_r, pr_t, pr_tgt, pr_cxy, pr_long, pr_cov = [], [], [], [], [], []
    for pv in profiles:
        w, h = pv.size
        r, t = _profile_init(V0, mid, pv, f_ratio * max(w, h))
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
    L = uniform_laplacian(n_v, faces.cpu().numpy(), dev)

    def pose_vec():
        z = torch.zeros(1, 3, device=dev)
        return torch.cat([z, z, jaw, z, z], dim=1)

    def current_verts():
        v = flame(shape=shape, expr=expr, pose=pose_vec())[0]
        return v + D * offmask

    def proj(X, rvec, tvec, f, cxy):
        R = batch_rodrigues(rvec[None])[0] @ C
        Xc = X @ R.T + tvec
        z = Xc[:, 2].clamp(min=1e-3)
        return torch.stack([f * Xc[:, 0] / z + cxy[0], f * Xc[:, 1] / z + cxy[1]], -1), R

    def huber(r, d=4.0):
        return torch.where(r < d, 0.5 * r**2, d * (r - d / 2))

    def lm_loss(verts):
        lm3d = landmarks_3d(verts[None], faces, face_idx, bary)[0]
        R = batch_rodrigues(rvec_lm) @ C
        Xc = torch.einsum("nij,lj->nli", R, lm3d) + tvec_lm[:, None]
        f = torch.exp(log_f) * longs_lm
        uv = Xc[..., :2] / Xc[..., 2:3].clamp(min=1e-3) * f[:, None, None] + cxy_lm[:, None]
        with torch.no_grad():
            vn = vertex_normals(verts[None], faces)[0]
            n = (vn[faces[face_idx]] * bary[..., None]).sum(1)
            cos = -torch.einsum("nij,lj->nli", R, n)[..., 2]
            vis = ((cos - 0.05) / 0.3).clamp(0, 1)
        w = base_w[None] * vis
        res = (uv - tgt_lm).norm(dim=-1)
        return (w * huber(res)).sum() / w.sum().clamp(min=1.0)

    def pr_loss(verts, k, return_err=False):
        f = torch.exp(log_f) * pr_long[k]
        cxy = torch.tensor(pr_cxy[k], device=dev)
        m, _ = proj(verts[mid_t], rvec_pr[k], tvec_pr[k], f, cxy)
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

    losses = []

    def run(params, n_it, use_shape, use_off):
        opt = torch.optim.Adam(params)
        for it in range(n_it):
            opt.zero_grad()
            verts = current_verts()
            loss = lm_loss(verts) if len(lmv) else torch.zeros((), device=dev)
            if has_pr:
                for k in range(len(profiles)):
                    loss = loss + W_PROFILE * profiles[k].weight * pr_loss(verts, k)
            if use_shape:
                loss = loss + config.W_SHAPE * shape.pow(2).sum() + config.W_EXPR * expr.pow(2).sum() \
                    + config.W_JAW * jaw.pow(2).sum()
            if use_off:
                LD = torch.sparse.mm(L, D * offmask)
                loss = loss + W_LAP * LD.pow(2).sum() + W_OFF * (D * offmask).pow(2).sum()
            loss.backward()
            opt.step()
            if it % 50 == 0 or it == n_it - 1:
                losses.append(loss.item())

    if has_pr:
        # 1) yalnız profil kameraları (hizalama)
        run([{"params": [rvec_pr], "lr": 1e-2}, {"params": [tvec_pr], "lr": 3e-3}], 150, False, False)
        # 2) şekil + tüm kameralar
        run([{"params": [rvec_pr, rvec_lm], "lr": 3e-3}, {"params": [tvec_pr, tvec_lm], "lr": 1e-3},
             {"params": [shape], "lr": 1e-2}, {"params": [expr], "lr": 5e-3}, {"params": [jaw], "lr": 2e-3},
             {"params": [log_f], "lr": 2e-3}], iters, True, False)
    # 3) burun ofseti (profil varsa siluet, yoksa yalnız landmark — o durumda çok küçük kalır)
    if has_off:
        run([{"params": [D], "lr": 2e-4}, {"params": [rvec_pr] if has_pr else [], "lr": 1e-3}] if has_pr
            else [{"params": [D], "lr": 2e-4}], iters // 2, False, True)

    with torch.no_grad():
        verts = current_verts()
        cams = dict(fit.cameras)
        Rl = batch_rodrigues(rvec_lm) @ C
        for i, v in enumerate(lmv):
            cams[v.slot] = {"R": Rl[i].cpu().numpy().tolist(), "t": tvec_lm[i].cpu().numpy().tolist(),
                            "f": float(torch.exp(log_f) * longs_lm[i]), "cx": float(cxy_lm[i, 0]), "cy": float(cxy_lm[i, 1])}
        perr = {}
        for k, pv in enumerate(profiles):
            R = batch_rodrigues(rvec_pr[k][None])[0] @ C
            cams[pv.slot] = {"R": R.cpu().numpy().tolist(), "t": tvec_pr[k].cpu().numpy().tolist(),
                             "f": float(torch.exp(log_f) * pr_long[k]), "cx": pr_cxy[k][0], "cy": pr_cxy[k][1]}
            perr[pv.slot] = pr_loss(verts, k, return_err=True)
        off = float((D * offmask).norm(dim=1).max()) * 1000
    new_fit = FitResult(shape=shape.detach().cpu().numpy()[0], expr=expr.detach().cpu().numpy()[0],
                        jaw=jaw.detach().cpu().numpy()[0], verts=verts.cpu().numpy(), cameras=cams,
                        errors_px=fit.errors_px, losses=fit.losses + losses, seconds=fit.seconds)
    secs = time.time() - t0
    log(f"refine: {secs:.2f} sn, profil hata(px): {perr}, burun ofseti maks {off:.2f} mm")
    return RefineResult(fit=new_fit, profile_err_px=perr, offset_max_mm=off, seconds=secs)
