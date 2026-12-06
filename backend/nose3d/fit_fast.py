"""Hızlı mod: çok-görüşlü landmark tabanlı FLAME fitting (render yok).

Kamera: iğne deliği. FLAME (y yukarı, z ileri) → kamera (OpenCV: x sağ, y aşağı, z ileri) için C = diag(1,-1,-1):
    X_cam = R_i · C · X + t_i ,   u = f·x/z + cx ,  v = f·y/z + cy
Tüm görünümler aynı kafayı (ortak β, ifade, çene) paylaşır; her görünümün kendi R_i, t_i'si vardır.
EXIF odak bilgisi yoksa tek ortak f oranı kullanılır; EXIF varsa her görünüm kendi odak oranından başlar
ve ortak log_f yanında güçlü L2 düzenli küçük bir görünüm-bazlı delta_log_f eklenir.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch

from . import config
from .flame import FLAME, LandmarkEmbedding, batch_rodrigues, landmarks_3d
from .landmarks import EYE_MP_IDX, NOSE_MP_IDX, View

C_FLIP = np.diag([1.0, -1.0, -1.0])
F_INIT = 0.75          # telefon ana kamerası ≈ 26 mm eşdeğer → f ≈ 0.75 × uzun kenar
W_DELTA_LOG_F = 100.0  # görünüm başına küçük odak sapması için güçlü L2 düzenlileştirme


def _valid_f_ratio(val: float | None) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f) or f <= 0.0:
        return None
    return f


@dataclass
class FitResult:
    shape: np.ndarray
    expr: np.ndarray
    jaw: np.ndarray
    verts: np.ndarray                 # (V,3) kanonik, metre
    cameras: dict[str, dict]          # slot → {R, t, f, cx, cy}
    errors_px: dict[str, float]       # slot → ortalama landmark hatası (px)
    losses: list[float] = field(default_factory=list)
    seconds: float = 0.0


def vertex_normals(verts: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    v0, v1, v2 = verts[:, faces[:, 0]], verts[:, faces[:, 1]], verts[:, faces[:, 2]]
    fn = torch.cross(v1 - v0, v2 - v0, dim=-1)
    vn = torch.zeros_like(verts)
    for k in range(3):
        vn.index_add_(1, faces[:, k], fn)
    return torch.nn.functional.normalize(vn, dim=-1)


def view_landmark_weights(base_w: torch.Tensor, slots: list[str], mp_idx) -> torch.Tensor:
    """Görünüm başına landmark ağırlıkları (N,L). Alttan fotoğrafta burun noktaları `W_NOSE_BOTTOM` kat ağırlık alır:
    burun tabanı ve uç en iyi oradan görünür, alt görünüm en kötü oturan görünümdü (~6,4 px)."""
    w = base_w[None].repeat(len(slots), 1)
    k = float(config.W_NOSE_BOTTOM)
    if k != 1.0 and "bottom" in slots:
        nose = torch.tensor([int(i) in NOSE_MP_IDX for i in mp_idx], device=base_w.device)
        for n, s in enumerate(slots):
            if s == "bottom":
                w[n] = torch.where(nose, w[n] * k, w[n])
    return w


def _pnp_init(obj: np.ndarray, img: np.ndarray, f: float, cx: float, cy: float, yaw_deg: float):
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], np.float64)
    obj_c = (C_FLIP @ obj.T).T.astype(np.float64)
    ok, rvec, tvec = cv2.solvePnP(obj_c, img.astype(np.float64), K, None, flags=cv2.SOLVEPNP_EPNP)
    if ok:
        ok, rvec, tvec = cv2.solvePnP(obj_c, img.astype(np.float64), K, None, rvec, tvec, True,
                                      flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or tvec[2, 0] <= 0.05:
        # Yedek: beklenen yaw ile sabit mesafe. Kişi kendi sağına dönünce burun -x yönüne gider → θ = -yaw.
        th = math.radians(-yaw_deg)
        Ry = np.array([[math.cos(th), 0, math.sin(th)], [0, 1, 0], [-math.sin(th), 0, math.cos(th)]])
        rvec, _ = cv2.Rodrigues(C_FLIP @ Ry @ C_FLIP)
        tvec = np.array([[0.0], [0.0], [0.45]])
    return rvec.reshape(3), tvec.reshape(3)


def fit_fast(views: list[View], flame: FLAME, emb: LandmarkEmbedding, log=print) -> FitResult:
    t_start = time.time()
    dev = flame.v_template.device
    views = [v for v in views if v.lmk is not None]
    if not views:
        raise ValueError("Hiçbir görünümde yüz noktası yok")

    faces = flame.faces
    face_idx = torch.as_tensor(emb.face_idx, device=dev)
    bary = torch.as_tensor(emb.bary, device=dev)
    mp_idx = emb.mp_idx
    L = len(mp_idx)
    base_w = torch.tensor([config.W_NOSE if int(i) in NOSE_MP_IDX else config.W_EYE if int(i) in EYE_MP_IDX else 1.0
                           for i in mp_idx], device=dev)
    view_w = view_landmark_weights(base_w, [v.slot for v in views], mp_idx)          # (N,L)

    # Hedef 2D noktalar ve kamera iç parametreleri
    tgt = torch.stack([torch.as_tensor(v.lmk[mp_idx], device=dev) for v in views])          # (N,L,2)
    sizes = [v.size for v in views]
    longs = torch.tensor([max(w, h) for w, h in sizes], device=dev, dtype=torch.float32)
    cxy = torch.tensor([[w / 2.0, h / 2.0] for w, h in sizes], device=dev, dtype=torch.float32)

    # EXIF odak oranları (yoksa tüm davranış öncekiyle birebir aynı kalır)
    exif_ratios = [_valid_f_ratio(getattr(v, "f_ratio", None)) for v in views]
    has_exif = any(r is not None for r in exif_ratios)
    f_inits = [r if r is not None else F_INIT for r in exif_ratios]
    f_base = float(np.median(f_inits)) if has_exif else F_INIT
    log_f_init = math.log(f_base)

    # PnP ile poz başlangıcı (şablon kafa)
    with torch.no_grad():
        v0 = flame(batch=1)
        lm0 = landmarks_3d(v0, faces, face_idx, bary)[0].cpu().numpy()
    rvecs, tvecs = [], []
    for v, (w, h), fi in zip(views, sizes, f_inits):
        r, t = _pnp_init(lm0, v.lmk[mp_idx], fi * max(w, h), w / 2, h / 2, v.yaw)
        rvecs.append(r)
        tvecs.append(t)

    rvec = torch.tensor(np.array(rvecs), device=dev, dtype=torch.float32, requires_grad=True)
    tvec = torch.tensor(np.array(tvecs), device=dev, dtype=torch.float32, requires_grad=True)
    log_f = torch.tensor([log_f_init], device=dev, dtype=torch.float32, requires_grad=True)
    if has_exif:
        delta_prior: torch.Tensor | None = torch.tensor(
            [math.log(fi) - log_f_init for fi in f_inits], device=dev, dtype=torch.float32
        )
        delta_log_f: torch.Tensor | None = delta_prior.clone().detach().requires_grad_(True)
    else:
        delta_prior = None
        delta_log_f = None
    n_shape = min(config.FAST_N_SHAPE, flame.n_shape)
    n_expr = min(config.FAST_N_EXPR, flame.n_expr)
    shape = torch.zeros(1, n_shape, device=dev, requires_grad=True)
    expr = torch.zeros(1, n_expr, device=dev, requires_grad=True)
    jaw = torch.zeros(1, 3, device=dev, requires_grad=True)
    C = torch.tensor(C_FLIP, device=dev, dtype=torch.float32)

    def pose_vec():
        z = torch.zeros(1, 3, device=dev)
        return torch.cat([z, z, jaw, z, z], dim=1)

    def focal_px() -> torch.Tensor:
        if delta_log_f is not None:
            return torch.exp(log_f + delta_log_f) * longs
        return torch.exp(log_f) * longs

    def project(lm3d):
        R = batch_rodrigues(rvec)                                     # (N,3,3)
        Xc = torch.einsum("nij,lj->nli", R @ C, lm3d) + tvec[:, None]  # (N,L,3)
        f = focal_px()                                                 # (N,)
        z = Xc[..., 2].clamp(min=1e-3)
        uv = Xc[..., :2] / z[..., None] * f[:, None, None] + cxy[:, None]
        return uv, R

    def visibility(verts, R):
        with torch.no_grad():
            vn = vertex_normals(verts, faces)[0]
            tri = faces[face_idx]
            n = (vn[tri] * bary[..., None]).sum(1)                       # (L,3) FLAME çerçevesi
            n_cam = torch.einsum("nij,lj->nli", R @ C, n)                 # (N,L,3)
            cos = -n_cam[..., 2]                                          # kameraya bakan +
            return ((cos - 0.05) / 0.3).clamp(0, 1)

    losses: list[float] = []

    def run(params, iters, use_shape):
        opt = torch.optim.Adam(params)
        for it in range(iters):
            opt.zero_grad()
            verts = flame(shape=shape if use_shape else shape.detach(), expr=expr if use_shape else expr.detach(),
                          pose=pose_vec())
            lm3d = landmarks_3d(verts, faces, face_idx, bary)[0]
            uv, R = project(lm3d)
            w = view_w * visibility(verts, R)
            res = (uv - tgt).norm(dim=-1)                                   # (N,L) px
            hub = torch.where(res < 4.0, 0.5 * res**2, 4.0 * (res - 2.0))
            loss = (w * hub).sum() / w.sum().clamp(min=1.0)
            loss = loss + 10.0 * (log_f - log_f_init).pow(2).sum()
            if delta_log_f is not None and delta_prior is not None:
                loss = loss + W_DELTA_LOG_F * (delta_log_f - delta_prior).pow(2).sum()
            if use_shape:
                loss = loss + config.W_SHAPE * shape.pow(2).sum() + config.W_EXPR * expr.pow(2).sum() \
                    + config.W_JAW * jaw.pow(2).sum()
            loss.backward()
            opt.step()
            if it % 50 == 0 or it == iters - 1:
                losses.append(loss.item())

    pose_params = [{"params": [rvec], "lr": 1e-2}, {"params": [tvec], "lr": 5e-3}, {"params": [log_f], "lr": 1e-2}]
    full_params = [
        {"params": [rvec], "lr": 5e-3}, {"params": [tvec], "lr": 2e-3}, {"params": [log_f], "lr": 5e-3},
        {"params": [shape], "lr": 3e-2}, {"params": [expr], "lr": 1e-2}, {"params": [jaw], "lr": 5e-3},
    ]
    if delta_log_f is not None:
        pose_params.append({"params": [delta_log_f], "lr": 2e-3})
        full_params.append({"params": [delta_log_f], "lr": 1e-3})

    run(pose_params, config.FAST_POSE_ITERS, use_shape=False)
    run(full_params, config.FAST_FULL_ITERS, use_shape=True)

    with torch.no_grad():
        verts = flame(shape=shape, expr=expr, pose=pose_vec())
        lm3d = landmarks_3d(verts, faces, face_idx, bary)[0]
        uv, R = project(lm3d)
        vis = visibility(verts, R)
        err = ((uv - tgt).norm(dim=-1) * vis).sum(1) / vis.sum(1).clamp(min=1)
        f = focal_px()
    cams, errs = {}, {}
    for i, v in enumerate(views):
        cams[v.slot] = {"R": (R[i] @ C).cpu().numpy().tolist(), "t": tvec[i].detach().cpu().numpy().tolist(),
                        "f": float(f[i]), "cx": float(cxy[i, 0]), "cy": float(cxy[i, 1])}
        errs[v.slot] = float(err[i])
    secs = time.time() - t_start
    log(f"fit_fast: {secs:.2f} sn, hata(px): " + ", ".join(f"{k}={e:.1f}" for k, e in errs.items()))
    return FitResult(shape=shape.detach().cpu().numpy()[0], expr=expr.detach().cpu().numpy()[0],
                     jaw=jaw.detach().cpu().numpy()[0], verts=verts[0].cpu().numpy(), cameras=cams,
                     errors_px=errs, losses=losses, seconds=secs)


def project_points(points: np.ndarray, cam: dict) -> np.ndarray:
    """FLAME çerçevesindeki noktaları (N,3) bir görünümün görüntüsüne izdüşürür → (N,2) px."""
    Xc = points @ np.asarray(cam["R"]).T + np.asarray(cam["t"])
    z = np.clip(Xc[:, 2], 1e-3, None)
    return np.stack([cam["f"] * Xc[:, 0] / z + cam["cx"], cam["f"] * Xc[:, 1] / z + cam["cy"]], 1)
