"""FLAME kafa modeli (PyTorch) + yardımcı varlıklar (landmark gömmesi, maskeler, UV).

FLAME kanonik çerçeve: metre, y yukarı, z ileri (yüzün baktığı yön), x yatay.
Eklem sırası: global, neck, jaw, eye_left, eye_right  → pose vektörü 5*3 = 15.
"""
from __future__ import annotations

import pickle
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config

N_JOINTS = 5


# ---------------------------------------------------------------- dosya bulma

def _find(patterns: list[str], root: Path | None = None) -> Path | None:
    root = root or config.FLAME_DIR
    if not root.exists():
        return None
    for pat in patterns:
        hits = sorted(root.rglob(pat))
        if hits:
            return hits[0]
    return None


def find_model_file() -> Path:
    import os

    forced = os.environ.get("NOSE_FLAME_MODEL")
    if forced:
        return Path(forced)
    p = _find(["*2023*Open*.pkl", "*2023*open*.pkl", "flame2023*.pkl", "FLAME2023*.pkl", "generic_model.pkl", "*.pkl"])
    if p is None or "mask" in p.name.lower():
        raise FileNotFoundError(f"FLAME model .pkl bulunamadı: {config.FLAME_DIR}")
    return p


# ---------------------------------------------------------------- pickle (chumpy'li dosyalar)

class _ChStub:
    """chumpy kurulu değilse Ch nesnelerini taklit eder; pickle durumundaki diziyi tutar."""

    def __init__(self, *a, **k):
        pass

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self._state = state

    def to_array(self):
        for key in ("x", "_x", "r"):
            if key in self.__dict__:
                return np.asarray(self.__dict__[key])
        raise ValueError("chumpy nesnesi diziye çevrilemedi; chumpy kurun")


class _FallbackUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("chumpy"):
            return _ChStub
        return super().find_class(module, name)


def _to_np(x):
    if isinstance(x, _ChStub):
        return x.to_array()
    if hasattr(x, "toarray"):  # scipy.sparse
        return x.toarray()
    if hasattr(x, "r") and not isinstance(x, np.ndarray):  # chumpy.Ch
        return np.asarray(x.r)
    return np.asarray(x)


def load_pickle(path: Path) -> dict:
    with open(path, "rb") as f:
        try:
            return pickle.load(f, encoding="latin1")
        except (ModuleNotFoundError, ImportError, AttributeError):
            pass
    with open(path, "rb") as f:
        return _FallbackUnpickler(f, encoding="latin1").load()


def load_model_arrays(path: Path | None = None) -> dict[str, np.ndarray]:
    """FLAME .pkl → numpy sözlüğü. İlk okumada yanına .npz önbelleği yazar."""
    path = Path(path) if path else find_model_file()
    cache = path.with_suffix(".cache.npz")
    if cache.exists() and cache.stat().st_mtime >= path.stat().st_mtime:
        d = np.load(cache)
        return {k: d[k] for k in d.files}
    raw = load_pickle(path)
    out = {
        "v_template": _to_np(raw["v_template"]).astype(np.float32),
        "shapedirs": _to_np(raw["shapedirs"]).astype(np.float32),
        "posedirs": _to_np(raw["posedirs"]).astype(np.float32),
        "J_regressor": _to_np(raw["J_regressor"]).astype(np.float32),
        "kintree_table": _to_np(raw["kintree_table"]).astype(np.int64),
        "weights": _to_np(raw["weights"]).astype(np.float32),
        "f": _to_np(raw["f"]).astype(np.int64),
    }
    try:
        np.savez(cache, **out)
    except OSError:
        pass
    return out


# ---------------------------------------------------------------- LBS

def batch_rodrigues(rot_vecs: torch.Tensor) -> torch.Tensor:
    """(N,3) eksen-açı → (N,3,3) dönme matrisi."""
    angle = torch.norm(rot_vecs + 1e-8, dim=1, keepdim=True)
    rot_dir = rot_vecs / angle
    cos = torch.cos(angle)[:, None]
    sin = torch.sin(angle)[:, None]
    rx, ry, rz = torch.split(rot_dir, 1, dim=1)
    zeros = torch.zeros_like(rx)
    K = torch.cat([zeros, -rz, ry, rz, zeros, -rx, -ry, rx, zeros], dim=1).view(-1, 3, 3)
    ident = torch.eye(3, dtype=rot_vecs.dtype, device=rot_vecs.device)[None]
    return ident + sin * K + (1 - cos) * torch.bmm(K, K)


def _transform_mat(R: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    return torch.cat([F.pad(R, [0, 0, 0, 1]), F.pad(t, [0, 0, 0, 1], value=1)], dim=2)


def batch_rigid_transform(rot_mats, joints, parents):
    joints = joints.unsqueeze(-1)
    rel_joints = joints.clone()
    rel_joints[:, 1:] = rel_joints[:, 1:] - joints[:, parents[1:]]
    B, J = joints.shape[:2]
    tmat = _transform_mat(rot_mats.reshape(-1, 3, 3), rel_joints.reshape(-1, 3, 1)).reshape(B, J, 4, 4)
    chain = [tmat[:, 0]]
    for i in range(1, J):
        chain.append(torch.matmul(chain[int(parents[i])], tmat[:, i]))
    transforms = torch.stack(chain, dim=1)
    posed_joints = transforms[:, :, :3, 3]
    joints_h = F.pad(joints, [0, 0, 0, 1])
    rel = transforms - F.pad(torch.matmul(transforms, joints_h), [3, 0, 0, 0, 0, 0, 0, 0])
    return posed_joints, rel


class FLAME(nn.Module):
    def __init__(self, arrays: dict[str, np.ndarray] | None = None, n_shape: int = 300, n_expr: int = 100):
        super().__init__()
        arrays = arrays if arrays is not None else load_model_arrays()
        sd = arrays["shapedirs"]
        k = sd.shape[-1]
        n_shape_total = 300 if k > 300 else k
        self.n_shape = min(n_shape, n_shape_total)
        self.n_expr = min(n_expr, k - n_shape_total)
        self.register_buffer("v_template", torch.from_numpy(arrays["v_template"]))
        self.register_buffer("shapedirs", torch.from_numpy(sd[:, :, : self.n_shape].copy()))
        self.register_buffer("exprdirs", torch.from_numpy(sd[:, :, n_shape_total : n_shape_total + self.n_expr].copy()))
        pd = arrays["posedirs"]
        self.register_buffer("posedirs", torch.from_numpy(pd.reshape(-1, pd.shape[-1]).T.copy()))
        self.register_buffer("J_regressor", torch.from_numpy(arrays["J_regressor"]))
        self.register_buffer("lbs_weights", torch.from_numpy(arrays["weights"]))
        parents = arrays["kintree_table"][0].copy()
        parents[0] = -1
        self.register_buffer("parents", torch.from_numpy(parents))
        self.register_buffer("faces", torch.from_numpy(arrays["f"]))

    @property
    def n_verts(self) -> int:
        return self.v_template.shape[0]

    def forward(self, shape=None, expr=None, pose=None, batch: int = 1) -> torch.Tensor:
        dev = self.v_template.device
        if shape is not None:
            batch = shape.shape[0]
        shape = shape if shape is not None else torch.zeros(batch, self.n_shape, device=dev)
        expr = expr if expr is not None else torch.zeros(batch, self.n_expr, device=dev)
        pose = pose if pose is not None else torch.zeros(batch, N_JOINTS * 3, device=dev)
        # Daha az bileşen verilirse kalanı sıfır kabul edilir
        v = self.v_template[None].expand(batch, -1, -1)
        v = v + torch.einsum("bk,vck->bvc", shape, self.shapedirs[:, :, : shape.shape[1]])
        if expr.shape[1] > 0:
            v = v + torch.einsum("bk,vck->bvc", expr, self.exprdirs[:, :, : expr.shape[1]])
        joints = torch.einsum("bvc,jv->bjc", v, self.J_regressor)
        rot_mats = batch_rodrigues(pose.reshape(-1, 3)).reshape(batch, -1, 3, 3)
        ident = torch.eye(3, dtype=v.dtype, device=dev)
        pose_feature = (rot_mats[:, 1:] - ident).reshape(batch, -1)
        v_posed = v + (pose_feature @ self.posedirs).reshape(batch, -1, 3)
        _, A = batch_rigid_transform(rot_mats, joints, self.parents)
        J = A.shape[1]
        T = (self.lbs_weights[None].expand(batch, -1, -1) @ A.reshape(batch, J, 16)).reshape(batch, -1, 4, 4)
        v_h = F.pad(v_posed, [0, 1], value=1.0)
        return torch.matmul(T, v_h.unsqueeze(-1))[:, :, :3, 0]


# ---------------------------------------------------------------- yardımcı varlıklar

@dataclass
class LandmarkEmbedding:
    face_idx: np.ndarray   # (L,) FLAME üçgen indeksi
    bary: np.ndarray       # (L,3) barisentrik koordinat
    mp_idx: np.ndarray     # (L,) karşılık gelen MediaPipe landmark indeksi


def load_mediapipe_embedding(path: Path | None = None) -> LandmarkEmbedding:
    path = path or _find(["mediapipe_landmark_embedding*.npz", "*mediapipe*.npz"])
    if path is None:
        raise FileNotFoundError(f"mediapipe_landmark_embedding.npz bulunamadı: {config.FLAME_DIR}")
    d = np.load(path, allow_pickle=True)
    keys = list(d.files)

    def pick(*cands):
        for c in cands:
            for k in keys:
                if c in k.lower():
                    return np.asarray(d[k])
        raise KeyError(f"{path.name} içinde {cands} anahtarı yok; mevcut anahtarlar: {keys}")

    face_idx = pick("face_idx", "faces_idx").astype(np.int64).reshape(-1)
    bary = pick("b_coords", "bary").astype(np.float32).reshape(-1, 3)
    mp_idx = pick("landmark_indices", "mediapipe", "lmk_idx").astype(np.int64).reshape(-1)
    n = min(len(face_idx), len(bary), len(mp_idx))
    return LandmarkEmbedding(face_idx[:n], bary[:n], mp_idx[:n])


def landmarks_3d(verts: torch.Tensor, faces: torch.Tensor, emb_face_idx: torch.Tensor, emb_bary: torch.Tensor):
    """verts (B,V,3) → (B,L,3) yüzey üzerindeki landmark noktaları."""
    tri = faces[emb_face_idx]                    # (L,3)
    tv = verts[:, tri]                           # (B,L,3,3)
    return (tv * emb_bary[None, :, :, None]).sum(dim=2)


def load_masks() -> dict[str, np.ndarray]:
    p = _find(["FLAME_masks.pkl", "*mask*.pkl"])
    if p is None:
        return {}
    raw = load_pickle(p)
    return {k: np.asarray(_to_np(v)).astype(np.int64).reshape(-1) for k, v in raw.items()}


@dataclass
class UVLayout:
    vt: np.ndarray  # (T,2) UV koordinatları
    ft: np.ndarray  # (F,3) her üçgenin UV indeksleri
    faces: np.ndarray | None = None  # UV köşelerini kaynak vertex maskelerine eşleyen geometri üçgenleri


def load_uv() -> UVLayout | None:
    # 1) npz içinde vt/ft
    for p in [_find(["FLAME_texture*.npz"]), _find(["*uv*.npz"])]:
        if p is not None:
            d = np.load(p, allow_pickle=True)
            if "vt" in d.files and "ft" in d.files:
                return UVLayout(np.asarray(d["vt"], np.float32), np.asarray(d["ft"], np.int64))
    # 2) UV'li OBJ şablonu
    p = _find(["head_template*.obj", "*template*.obj", "*.obj"])
    if p is None:
        return None
    vt, ft = [], []
    with open(p, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("vt "):
                vt.append([float(x) for x in line.split()[1:3]])
            elif line.startswith("f "):
                idx = [tok.split("/") for tok in line.split()[1:4]]
                if all(len(t) > 1 and t[1] for t in idx):
                    ft.append([int(t[1]) - 1 for t in idx])
    if not vt or not ft:
        return None
    return UVLayout(np.asarray(vt, np.float32), np.asarray(ft, np.int64))


def make_synthetic_arrays(n_verts: int = 400, seed: int = 0) -> dict[str, np.ndarray]:
    """Testler için FLAME biçiminde sahte model (gerçek FLAME dosyası olmadan)."""
    rng = np.random.default_rng(seed)
    # Elipsoid kafa: 0.08 x 0.11 x 0.09 m
    u = rng.uniform(0, 2 * np.pi, n_verts)
    w = rng.uniform(-1, 1, n_verts)
    s = np.sqrt(1 - w**2)
    v = np.stack([0.08 * s * np.cos(u), 0.11 * w, 0.09 * s * np.sin(u)], 1).astype(np.float32)
    from scipy.spatial import ConvexHull

    faces = ConvexHull(v).simplices.astype(np.int64)
    # Normaller dışa baksın
    c = v[faces].mean(1)
    n = np.cross(v[faces[:, 1]] - v[faces[:, 0]], v[faces[:, 2]] - v[faces[:, 0]])
    flip = (n * c).sum(1) < 0
    faces[flip] = faces[flip][:, ::-1]
    shapedirs = (rng.normal(0, 1, (n_verts, 3, 400)) * 0.002).astype(np.float32)
    shapedirs[:, :, :3] = (v[:, :, None] * np.eye(3)[None] * 0.05).astype(np.float32)  # ölçek benzeri bileşenler
    posedirs = (rng.normal(0, 1, (n_verts, 3, 36)) * 1e-4).astype(np.float32)
    J = np.zeros((N_JOINTS, n_verts), np.float32)
    J[:, :] = 1.0 / n_verts
    weights = np.zeros((n_verts, N_JOINTS), np.float32)
    weights[:, 1] = 1.0  # hepsi boyun eklemine bağlı
    kintree = np.array([[-1, 0, 1, 1, 1], [0, 1, 2, 3, 4]], np.int64)
    return {"v_template": v, "shapedirs": shapedirs, "posedirs": posedirs, "J_regressor": J,
            "kintree_table": kintree, "weights": weights, "f": faces}


if __name__ == "__main__":
    arr = load_model_arrays()
    print({k: v.shape for k, v in arr.items()})
    m = FLAME(arr)
    print("verts", m().shape, "n_shape", m.n_shape, "n_expr", m.n_expr)
    print("masks:", list(load_masks().keys()))
    emb = load_mediapipe_embedding()
    print("mediapipe embedding:", len(emb.mp_idx), "nokta")
    uv = load_uv()
    print("uv:", None if uv is None else (uv.vt.shape, uv.ft.shape))
    sys.exit(0)
