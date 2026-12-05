"""GLB dışa aktarma. Vertex sırası korunur (process=False) — ön uçtaki burun bölgeleri buna dayanır.

UV'li dışa aktarmada UV dikişleri yüzünden vertex'ler çoğaltılır; `vmap[i]` = çoğaltılmış i. vertex'in
orijinal FLAME vertex indeksi. Ön uç deformasyonu orijinal indekse göre hesaplayıp vmap ile dağıtır.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from .flame import UVLayout

SKIN_GRAY = [0.78, 0.72, 0.68, 1.0]


def split_by_uv(verts: np.ndarray, faces: np.ndarray, uv: UVLayout):
    """(v_idx, vt_idx) çiftlerine göre vertex'leri ayır. → (verts2, faces2, uv2, vmap)"""
    pairs = np.stack([faces.reshape(-1), uv.ft.reshape(-1)], 1)
    uniq, inverse = np.unique(pairs, axis=0, return_inverse=True)
    vmap = uniq[:, 0]
    verts2 = verts[vmap]
    uv2 = uv.vt[uniq[:, 1]]
    faces2 = inverse.reshape(-1, 3)
    return verts2, faces2, uv2, vmap


def export_glb(path: Path, verts: np.ndarray, faces: np.ndarray, uv: UVLayout | None = None,
               texture: Image.Image | None = None) -> np.ndarray:
    """GLB yaz. Dönüş: vmap (GLB vertex → FLAME vertex)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    verts = np.asarray(verts, np.float32)
    faces = np.asarray(faces, np.int64)
    if uv is not None and len(uv.ft) == len(faces):
        v2, f2, uv2, vmap = split_by_uv(verts, faces, uv)
        material = trimesh.visual.material.PBRMaterial(
            baseColorTexture=texture,
            baseColorFactor=None if texture is not None else SKIN_GRAY,
            metallicFactor=0.0, roughnessFactor=0.85)
        mesh = trimesh.Trimesh(v2, f2, process=False)
        mesh.visual = trimesh.visual.TextureVisuals(uv=uv2, material=material)
    else:
        vmap = np.arange(len(verts))
        mesh = trimesh.Trimesh(verts, faces, process=False)
        mesh.visual = trimesh.visual.TextureVisuals(
            material=trimesh.visual.material.PBRMaterial(baseColorFactor=SKIN_GRAY, metallicFactor=0.0,
                                                          roughnessFactor=0.85))
    path.write_bytes(mesh.export(file_type="glb"))
    return vmap
