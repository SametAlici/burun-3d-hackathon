"""Loop subdivision (1 level) with separate UV-seam layout and coarse-to-fine parent map."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Subdivided:
    verts: np.ndarray        # (V2, 3) float32: Loop-smoothed positions; V2 = V + E
    faces: np.ndarray        # (4F, 3) int64:   welded fine faces (indices into verts)
    parents: np.ndarray      # (V2, 2) int64:   coarse parents: i -> (i, i), edge (a,b) -> (a, b) with a < b
    vt: np.ndarray | None    # (T2, 2) float32: fine UVs (original T unchanged, then UV-edge midpoints)
    ft: np.ndarray | None    # (4F, 3) int64:   fine UV faces, aligned 1:1 with `faces`


def _subdivide_faces(
    faces: np.ndarray,
    m_ab: np.ndarray,
    m_bc: np.ndarray,
    m_ca: np.ndarray,
) -> np.ndarray:
    """Split each coarse triangle (a, b, c) into 4 oriented child triangles."""
    F = faces.shape[0]
    a = faces[:, 0]
    b = faces[:, 1]
    c = faces[:, 2]

    out = np.empty((F, 4, 3), dtype=np.int64)
    out[:, 0, 0] = a
    out[:, 0, 1] = m_ab
    out[:, 0, 2] = m_ca

    out[:, 1, 0] = m_ab
    out[:, 1, 1] = b
    out[:, 1, 2] = m_bc

    out[:, 2, 0] = m_ca
    out[:, 2, 1] = m_bc
    out[:, 2, 2] = c

    out[:, 3, 0] = m_ab
    out[:, 3, 1] = m_bc
    out[:, 3, 2] = m_ca
    return out.reshape(4 * F, 3)


def loop_subdivide(
    verts: np.ndarray,
    faces: np.ndarray,
    vt: np.ndarray | None = None,
    ft: np.ndarray | None = None,
) -> Subdivided:
    """Apply one level of Loop subdivision to a triangle mesh with optional separate UV layout.

    - Original vertices occupy indices ``0..V-1`` (repositioned via Loop even rules).
    - Edge (odd) vertices occupy indices ``V..V+E-1`` in sorted unique undirected edge order
      ``(a, b)`` with ``a < b``.
    - ``parents[i] = (i, i)`` for ``i < V`` and ``parents[V + e] = (a, b)`` for edge ``e``.
    - When ``vt`` and ``ft`` are provided, UV edges are keyed by sorted UV index pairs so UV
      seams remain split while positions are welded, using plain linear UV midpoints.
    """
    verts64 = np.asarray(verts, dtype=np.float64)
    faces_arr = np.asarray(faces, dtype=np.int64)
    if verts64.ndim != 2 or verts64.shape[1] != 3:
        raise ValueError(f"Expected verts of shape (V, 3), got {verts64.shape}")
    if faces_arr.ndim != 2 or faces_arr.shape[1] != 3:
        raise ValueError(f"Expected faces of shape (F, 3), got {faces_arr.shape}")

    V = verts64.shape[0]
    F = faces_arr.shape[0]

    has_uv = vt is not None and ft is not None
    if has_uv:
        vt_f32 = np.asarray(vt, dtype=np.float32)
        vt64 = np.asarray(vt, dtype=np.float64)
        ft_arr = np.asarray(ft, dtype=np.int64)
        if vt_f32.ndim != 2 or vt_f32.shape[1] != 2:
            raise ValueError(f"Expected vt of shape (T, 2), got {vt_f32.shape}")
        if ft_arr.shape != faces_arr.shape:
            raise ValueError(f"Expected ft shape {faces_arr.shape}, got {ft_arr.shape}")

    if F == 0:
        orig_idx = np.arange(V, dtype=np.int64)
        parents = np.stack([orig_idx, orig_idx], axis=1)
        return Subdivided(
            verts=verts64.astype(np.float32),
            faces=np.empty((0, 3), dtype=np.int64),
            parents=parents,
            vt=vt_f32.copy() if has_uv else None,
            ft=np.empty((0, 3), dtype=np.int64) if has_uv else None,
        )

    # Half-edges per face: (a, b) opp c, (b, c) opp a, (c, a) opp b
    u = faces_arr
    v = faces_arr[:, [1, 2, 0]]
    opp = faces_arr[:, [2, 0, 1]]

    e_min = np.minimum(u, v).ravel()
    e_max = np.maximum(u, v).ravel()
    V64 = np.int64(V)
    edge_keys = e_min * V64 + e_max

    unique_keys, inv = np.unique(edge_keys, return_inverse=True)
    E = unique_keys.shape[0]
    edges_a = unique_keys // V64
    edges_b = unique_keys % V64
    edge_counts = np.bincount(inv, minlength=E)

    # --- Odd (edge) vertices ---
    opp_flat = opp.ravel()
    opp_sum = np.empty((E, 3), dtype=np.float64)
    for k in range(3):
        opp_sum[:, k] = np.bincount(inv, weights=verts64[opp_flat, k], minlength=E)

    end_sum = verts64[edges_a] + verts64[edges_b]
    odd = 0.5 * end_sum
    interior_edge = edge_counts == 2
    if np.any(interior_edge):
        odd[interior_edge] = 0.375 * end_sum[interior_edge] + 0.125 * opp_sum[interior_edge]

    # --- Even (original) vertices ---
    # Default: keep original position (covers isolated vertices and non-manifold boundary vertices)
    even = verts64.copy()

    bnd_edge = edge_counts == 1
    bnd_a = edges_a[bnd_edge]
    bnd_b = edges_b[bnd_edge]
    bnd_deg = np.bincount(bnd_a, minlength=V) + np.bincount(bnd_b, minlength=V)

    # Regular boundary vertices (exactly 2 boundary neighbours): 3/4*v + 1/8*(b1 + b2)
    reg_bnd = bnd_deg == 2
    if np.any(reg_bnd):
        bnd_sum = np.empty((V, 3), dtype=np.float64)
        for k in range(3):
            bnd_sum[:, k] = (
                np.bincount(bnd_a, weights=verts64[bnd_b, k], minlength=V)
                + np.bincount(bnd_b, weights=verts64[bnd_a, k], minlength=V)
            )
        even[reg_bnd] = 0.75 * verts64[reg_bnd] + 0.125 * bnd_sum[reg_bnd]

    # Interior vertices (no boundary edges, at least 1 neighbour)
    valence = np.bincount(edges_a, minlength=V) + np.bincount(edges_b, minlength=V)
    interior_v = (bnd_deg == 0) & (valence > 0)
    if np.any(interior_v):
        nbr_sum = np.empty((V, 3), dtype=np.float64)
        for k in range(3):
            nbr_sum[:, k] = (
                np.bincount(edges_a, weights=verts64[edges_b, k], minlength=V)
                + np.bincount(edges_b, weights=verts64[edges_a, k], minlength=V)
            )
        n = valence[interior_v].astype(np.float64)
        beta = (1.0 / n) * (0.625 - (0.375 + 0.25 * np.cos(2.0 * np.pi / n)) ** 2)
        even[interior_v] = (
            (1.0 - n * beta)[:, None] * verts64[interior_v]
            + beta[:, None] * nbr_sum[interior_v]
        )

    verts_out = np.vstack([even, odd]).astype(np.float32)

    orig_idx = np.arange(V, dtype=np.int64)
    parents = np.empty((V + E, 2), dtype=np.int64)
    parents[:V, 0] = orig_idx
    parents[:V, 1] = orig_idx
    parents[V:, 0] = edges_a
    parents[V:, 1] = edges_b

    inv_2d = inv.reshape(F, 3)
    fine_faces = _subdivide_faces(
        faces_arr,
        V + inv_2d[:, 0],
        V + inv_2d[:, 1],
        V + inv_2d[:, 2],
    )

    # --- Optional UV subdivision (preserving UV seams, linear midpoints) ---
    if not has_uv:
        return Subdivided(
            verts=verts_out,
            faces=fine_faces,
            parents=parents,
            vt=None,
            ft=None,
        )

    T = vt_f32.shape[0]
    T64 = np.int64(T)
    tu = ft_arr
    tv = ft_arr[:, [1, 2, 0]]
    te_min = np.minimum(tu, tv).ravel()
    te_max = np.maximum(tu, tv).ravel()
    uv_keys = te_min * T64 + te_max

    unique_uv_keys, uv_inv = np.unique(uv_keys, return_inverse=True)
    uv_a = unique_uv_keys // T64
    uv_b = unique_uv_keys % T64

    uv_mids = (0.5 * (vt64[uv_a] + vt64[uv_b])).astype(np.float32)
    vt_out = np.vstack([vt_f32, uv_mids])

    uv_inv_2d = uv_inv.reshape(F, 3)
    ft_out = _subdivide_faces(
        ft_arr,
        T + uv_inv_2d[:, 0],
        T + uv_inv_2d[:, 1],
        T + uv_inv_2d[:, 2],
    )

    return Subdivided(
        verts=verts_out,
        faces=fine_faces,
        parents=parents,
        vt=vt_out,
        ft=ft_out,
    )
