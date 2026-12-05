"""Unit tests for nose3d.subdivide.loop_subdivide."""
from __future__ import annotations

import time

import numpy as np
import pytest

from nose3d.subdivide import Subdivided, loop_subdivide


def _make_icosahedron() -> tuple[np.ndarray, np.ndarray]:
    """Build a unit-radius regular icosahedron with outward (positive volume) winding."""
    phi = (1.0 + np.sqrt(5.0)) / 2.0
    verts = np.array(
        [
            [-1, phi, 0],
            [1, phi, 0],
            [-1, -phi, 0],
            [1, -phi, 0],
            [0, -1, phi],
            [0, 1, phi],
            [0, -1, -phi],
            [0, 1, -phi],
            [phi, 0, -1],
            [phi, 0, 1],
            [-phi, 0, -1],
            [-phi, 0, 1],
        ],
        dtype=np.float64,
    )
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    faces = np.array(
        [
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ],
        dtype=np.int64,
    )
    return verts.astype(np.float32), faces


def _make_flat_grid(nx: int = 4, ny: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Build a flat triangulated nx x ny vertex grid in the z = 0 plane."""
    xs = np.arange(nx, dtype=np.float32)
    ys = np.arange(ny, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    verts = np.stack([gx.ravel(), gy.ravel(), np.zeros(nx * ny, dtype=np.float32)], axis=1)

    faces = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            v00 = j * nx + i
            v10 = j * nx + (i + 1)
            v01 = (j + 1) * nx + i
            v11 = (j + 1) * nx + (i + 1)
            faces.append([v00, v10, v11])
            faces.append([v00, v11, v01])
    return verts, np.asarray(faces, dtype=np.int64)


def _make_uv_sphere(n_lat: int = 71, n_lon: int = 72) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a closed UV sphere (~10k faces) with a longitude UV seam."""
    # Vertices: north pole (0), rings 1..n_lat-1 (each n_lon verts), south pole (last)
    verts = [[0.0, 0.0, 1.0]]
    for j in range(1, n_lat):
        theta = np.pi * j / n_lat
        st, ct = np.sin(theta), np.cos(theta)
        for i in range(n_lon):
            phi = 2.0 * np.pi * i / n_lon
            verts.append([st * np.cos(phi), st * np.sin(phi), ct])
    verts.append([0.0, 0.0, -1.0])
    verts_arr = np.asarray(verts, dtype=np.float32)

    # UVs: (n_lat + 1) x (n_lon + 1) grid so longitude seam uses distinct UV indices
    vt = []
    for j in range(n_lat + 1):
        v_coord = j / n_lat
        for i in range(n_lon + 1):
            vt.append([i / n_lon, v_coord])
    vt_arr = np.asarray(vt, dtype=np.float32)

    def uv_idx(j: int, i: int) -> int:
        return j * (n_lon + 1) + i

    def ring_v(j: int, i: int) -> int:
        return 1 + (j - 1) * n_lon + (i % n_lon)

    south = len(verts_arr) - 1
    faces = []
    ft = []
    # Top cap
    for i in range(n_lon):
        faces.append([0, ring_v(1, i), ring_v(1, i + 1)])
        ft.append([uv_idx(0, i), uv_idx(1, i), uv_idx(1, i + 1)])
    # Middle bands
    for j in range(1, n_lat - 1):
        for i in range(n_lon):
            v00 = ring_v(j, i)
            v10 = ring_v(j, i + 1)
            v01 = ring_v(j + 1, i)
            v11 = ring_v(j + 1, i + 1)
            faces.append([v00, v01, v11])
            faces.append([v00, v11, v10])
            ft.append([uv_idx(j, i), uv_idx(j + 1, i), uv_idx(j + 1, i + 1)])
            ft.append([uv_idx(j, i), uv_idx(j + 1, i + 1), uv_idx(j, i + 1)])
    # Bottom cap
    for i in range(n_lon):
        faces.append([ring_v(n_lat - 1, i), south, ring_v(n_lat - 1, i + 1)])
        ft.append([uv_idx(n_lat - 1, i), uv_idx(n_lat, i), uv_idx(n_lat - 1, i + 1)])

    return (
        verts_arr,
        np.asarray(faces, dtype=np.int64),
        vt_arr,
        np.asarray(ft, dtype=np.int64),
    )


def _unique_edges(faces: np.ndarray) -> set[tuple[int, int]]:
    edges = set()
    for a, b, c in faces:
        for u, v in ((a, b), (b, c), (c, a)):
            edges.add((int(min(u, v)), int(max(u, v))))
    return edges


def _signed_volume(verts: np.ndarray, faces: np.ndarray) -> float:
    v = np.asarray(verts, dtype=np.float64)
    v0 = v[faces[:, 0]]
    v1 = v[faces[:, 1]]
    v2 = v[faces[:, 2]]
    return float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)


def test_closed_icosahedron():
    verts, faces = _make_icosahedron()
    V = len(verts)
    F = len(faces)
    coarse_edges = _unique_edges(faces)
    E = len(coarse_edges)
    assert (V, E, F) == (12, 30, 20)
    assert _signed_volume(verts, faces) > 0.0

    sub = loop_subdivide(verts, faces)
    assert isinstance(sub, Subdivided)
    assert sub.vt is None
    assert sub.ft is None
    assert sub.verts.dtype == np.float32
    assert sub.faces.dtype == np.int64
    assert sub.parents.dtype == np.int64

    V2 = len(sub.verts)
    F2 = len(sub.faces)
    E2 = len(_unique_edges(sub.faces))
    assert V2 == V + E
    assert F2 == 4 * F
    assert V2 - E2 + F2 == 2  # Euler characteristic preserved

    # Exact Loop shrinkage on unit-radius icosahedron (valence 5 everywhere):
    # even radius = (1 - 5*beta) + 5*beta/sqrt(5) ~= 0.767572
    # odd radius  = (6*phi + 2) / (8*sqrt(1 + phi^2)) ~= 0.769421
    radii = np.linalg.norm(sub.verts, axis=1)
    assert np.all((radii > 0.75) & (radii < 1.0))

    n = 5.0
    beta = (1.0 / n) * (5.0 / 8.0 - (3.0 / 8.0 + 0.25 * np.cos(2.0 * np.pi / n)) ** 2)
    expected_even_r = (1.0 - n * beta) + n * beta / np.sqrt(5.0)
    phi = (1.0 + np.sqrt(5.0)) / 2.0
    expected_odd_r = (6.0 * phi + 2.0) / (8.0 * np.sqrt(1.0 + phi * phi))
    np.testing.assert_allclose(radii[:V], expected_even_r, atol=1e-5)
    np.testing.assert_allclose(radii[V:], expected_odd_r, atol=1e-5)

    # On a finer unit-radius icosphere (42 verts), Loop shrinks within [0.85, 1.0]
    ico1_unit = sub.verts / np.linalg.norm(sub.verts, axis=1, keepdims=True)
    sub2 = loop_subdivide(ico1_unit, sub.faces)
    r2 = np.linalg.norm(sub2.verts, axis=1)
    assert np.all((r2 >= 0.85) & (r2 < 1.0))

    # Orientation preserved (positive signed volume, strictly shrunk)
    vol_coarse = _signed_volume(verts, faces)
    vol_fine = _signed_volume(sub.verts, sub.faces)
    assert vol_fine > 0.0
    assert vol_fine < vol_coarse


def test_face_order_and_parents_on_flat_grid():
    verts, faces = _make_flat_grid(4, 4)
    V = len(verts)
    coarse_edges = _unique_edges(faces)
    sorted_edges = sorted(coarse_edges)

    sub = loop_subdivide(verts, faces)
    assert sub.parents.shape == (V + len(sorted_edges), 2)

    # First V rows of parents are (i, i)
    expected_orig = np.stack([np.arange(V), np.arange(V)], axis=1)
    np.testing.assert_array_equal(sub.parents[:V], expected_orig)

    # Edge rows are sorted (a, b) with a < b and all exist in the coarse mesh
    edge_parents = sub.parents[V:]
    assert np.all(edge_parents[:, 0] < edge_parents[:, 1])
    np.testing.assert_array_equal(edge_parents, np.asarray(sorted_edges, dtype=np.int64))

    # Exact child face order for each coarse face (a, b, c)
    edge_to_idx = {e: V + k for k, e in enumerate(sorted_edges)}
    for f_idx, (a, b, c) in enumerate(faces):
        m_ab = edge_to_idx[(int(min(a, b)), int(max(a, b)))]
        m_bc = edge_to_idx[(int(min(b, c)), int(max(b, c)))]
        m_ca = edge_to_idx[(int(min(c, a)), int(max(c, a)))]
        expected_4 = np.array(
            [
                [a, m_ab, m_ca],
                [m_ab, b, m_bc],
                [m_ca, m_bc, c],
                [m_ab, m_bc, m_ca],
            ],
            dtype=np.int64,
        )
        np.testing.assert_array_equal(sub.faces[4 * f_idx : 4 * f_idx + 4], expected_4)

    # Planarity: all fine vertices stay in z == 0
    np.testing.assert_allclose(sub.verts[:, 2], 0.0, atol=1e-6)

    # Boundary edge vertices are exact midpoints of their parents
    edge_counts: dict[tuple[int, int], int] = {}
    for a, b, c in faces:
        for u, v in ((a, b), (b, c), (c, a)):
            key = (int(min(u, v)), int(max(u, v)))
            edge_counts[key] = edge_counts.get(key, 0) + 1

    for k, (a, b) in enumerate(sorted_edges):
        if edge_counts[(a, b)] == 1:
            expected_mid = 0.5 * (verts[a] + verts[b])
            np.testing.assert_allclose(sub.verts[V + k], expected_mid, atol=1e-6)


def test_boundary_flat_4x4_grid():
    verts, faces = _make_flat_grid(4, 4)
    V = len(verts)
    sub = loop_subdivide(verts, faces)

    # Identify boundary edges and boundary vertices on the 4x4 grid (border: x in {0,3} or y in {0,3})
    edge_counts: dict[tuple[int, int], int] = {}
    for a, b, c in faces:
        for u, v in ((a, b), (b, c), (c, a)):
            key = (int(min(u, v)), int(max(u, v)))
            edge_counts[key] = edge_counts.get(key, 0) + 1

    bnd_edges = {e for e, cnt in edge_counts.items() if cnt == 1}
    bnd_adj: dict[int, list[int]] = {}
    for a, b in bnd_edges:
        bnd_adj.setdefault(a, []).append(b)
        bnd_adj.setdefault(b, []).append(a)

    corners = {(0.0, 0.0), (3.0, 0.0), (0.0, 3.0), (3.0, 3.0)}

    # Non-corner boundary even vertices stay on the grid border lines;
    # corner boundary vertices obey Loop's 3/4*v + 1/8*(b1+b2) boundary rule.
    for v_idx, nbrs in bnd_adj.items():
        assert len(nbrs) == 2
        x0, y0 = float(verts[v_idx, 0]), float(verts[v_idx, 1])
        x1, y1 = float(sub.verts[v_idx, 0]), float(sub.verts[v_idx, 1])
        if (x0, y0) in corners:
            expected = 0.75 * verts[v_idx] + 0.125 * (verts[nbrs[0]] + verts[nbrs[1]])
            np.testing.assert_allclose(sub.verts[v_idx], expected, atol=1e-6)
        else:
            on_border = (
                np.isclose(x1, 0.0, atol=1e-6)
                or np.isclose(x1, 3.0, atol=1e-6)
                or np.isclose(y1, 0.0, atol=1e-6)
                or np.isclose(y1, 3.0, atol=1e-6)
            )
            assert on_border

    # All boundary edge (odd) vertices stay strictly on the grid border lines
    for row in range(V, len(sub.verts)):
        a, b = int(sub.parents[row, 0]), int(sub.parents[row, 1])
        if (a, b) in bnd_edges:
            x1, y1 = float(sub.verts[row, 0]), float(sub.verts[row, 1])
            on_border = (
                np.isclose(x1, 0.0, atol=1e-6)
                or np.isclose(x1, 3.0, atol=1e-6)
                or np.isclose(y1, 0.0, atol=1e-6)
                or np.isclose(y1, 3.0, atol=1e-6)
            )
            assert on_border


def test_non_manifold_edge_and_vertex():
    # Three triangles sharing edge (0, 1) -> non-manifold edge uses midpoint.
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [0, 1, 2],
            [1, 0, 3],
            [0, 1, 4],
        ],
        dtype=np.int64,
    )
    sub = loop_subdivide(verts, faces)
    # Edge (0, 1) is the first sorted edge (row V)
    np.testing.assert_array_equal(sub.parents[len(verts)], [0, 1])
    np.testing.assert_allclose(sub.verts[len(verts)], [1.0, 0.0, 0.0], atol=1e-6)

    # Bowtie vertex: vertex 0 touches 2 disconnected triangles -> 4 boundary neighbours -> kept in place
    bowtie_v = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float32,
    )
    bowtie_f = np.array([[0, 1, 2], [0, 3, 4]], dtype=np.int64)
    sub_b = loop_subdivide(bowtie_v, bowtie_f)
    np.testing.assert_allclose(sub_b.verts[0], [0.0, 0.0, 0.0], atol=1e-6)


def test_uv_seams():
    # Two triangles sharing position edge (1, 2), but using DIFFERENT UV indices across the seam:
    # Face 0: pos (0, 1, 2), uv (0, 1, 2)
    # Face 1: pos (2, 1, 3), uv (4, 3, 5)
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, 1.0, 0.0],
            [1.5, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [0, 1, 2],
            [2, 1, 3],
        ],
        dtype=np.int64,
    )
    vt = np.array(
        [
            [0.0, 0.0],  # 0
            [0.4, 0.0],  # 1 (left side of seam, bottom)
            [0.2, 0.5],  # 2 (left side of seam, top)
            [0.6, 0.0],  # 3 (right side of seam, bottom)
            [0.8, 0.5],  # 4 (right side of seam, top)
            [1.0, 0.5],  # 5
        ],
        dtype=np.float32,
    )
    ft = np.array(
        [
            [0, 1, 2],
            [4, 3, 5],
        ],
        dtype=np.int64,
    )

    sub = loop_subdivide(verts, faces, vt=vt, ft=ft)
    assert sub.vt is not None and sub.ft is not None
    assert sub.vt.dtype == np.float32
    assert sub.ft.dtype == np.int64
    assert sub.ft.shape == sub.faces.shape == (8, 3)

    # Original UVs preserved unchanged in the first T entries
    T = len(vt)
    np.testing.assert_array_equal(sub.vt[:T], vt)

    # Position mesh has 5 unique edges -> 1 shared vertex for edge (1, 2)
    pos_edge_12 = int(np.where((sub.parents[:, 0] == 1) & (sub.parents[:, 1] == 2))[0][0])

    # UV mesh has 6 unique UV edges (seam edge split into (1, 2) and (3, 4))
    assert len(sub.vt) == T + 6

    # Collect UV indices paired with the shared position vertex `pos_edge_12` on face 0's children vs face 1's children
    uv_side0 = set(sub.ft[:4][sub.faces[:4] == pos_edge_12].tolist())
    uv_side1 = set(sub.ft[4:][sub.faces[4:] == pos_edge_12].tolist())
    assert len(uv_side0) == 1
    assert len(uv_side1) == 1
    t_mid0 = next(iter(uv_side0))
    t_mid1 = next(iter(uv_side1))
    assert t_mid0 != t_mid1

    # Both UV midpoints equal the exact linear midpoints of their respective UV edge endpoints
    np.testing.assert_allclose(sub.vt[t_mid0], 0.5 * (vt[1] + vt[2]), atol=1e-6)
    np.testing.assert_allclose(sub.vt[t_mid1], 0.5 * (vt[3] + vt[4]), atol=1e-6)


def test_performance_10k_faces():
    verts, faces, vt, ft = _make_uv_sphere(n_lat=71, n_lon=72)
    assert len(faces) == 10080

    t0 = time.perf_counter()
    sub = loop_subdivide(verts, faces, vt=vt, ft=ft)
    elapsed = time.perf_counter() - t0

    assert sub.faces.shape == (4 * len(faces), 3)
    assert sub.ft is not None and sub.ft.shape == sub.faces.shape
    assert elapsed < 1.5, f"loop_subdivide took {elapsed:.3f}s (> 1.5s)"
