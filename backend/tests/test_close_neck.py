"""Neck cap preserves vertex/UV identities and remains compatible with Loop subdivision."""
import numpy as np

from nose3d.mouth import _boundary_loops, close_neck
from nose3d.subdivide import loop_subdivide
from test_hair import icosphere


def two_holes():
    verts, faces = icosphere(2, 0.09)
    bottom, front = np.argmin(verts[:, 1]), np.argmax(verts[:, 2])
    remove = np.any(faces == bottom, axis=1) | np.any(faces == front, axis=1)
    return verts, faces[~remove]


def test_neck_cap_does_not_close_mouth_or_add_vertices():
    verts, faces = two_holes()
    saved = verts.copy()
    loops = _boundary_loops(faces)
    neck = min(loops, key=lambda ring: verts[ring, 1].mean())
    mouth = max(loops, key=lambda ring: verts[ring, 2].mean())
    assert len(neck) >= 6 and len(mouth) >= 6
    result, ft = close_neck(verts, faces, faces.copy(), boundary=np.array(neck))
    np.testing.assert_array_equal(verts, saved)
    np.testing.assert_array_equal(result[:len(faces)], faces)
    np.testing.assert_array_equal(ft, result)
    assert len(result) == len(faces) + len(neck) - 2
    assert result.max() < len(verts)
    remaining = _boundary_loops(result)
    assert len(remaining) == 1 and set(remaining[0]) == set(mouth)
    tri = verts[result[len(faces):]]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    assert np.all(normals[:, 1] < 0)
    assert close_neck(verts, result, ft)[0] is result  # idempotent; mouth is above bottom 20%


def test_neck_cap_then_loop_subdivide_preserves_base_mapping():
    verts, faces = two_holes()
    vt = (verts[:, [0, 2]] + .1) / .2
    closed, ft = close_neck(verts, faces, faces.copy())
    result = loop_subdivide(verts, closed, vt, ft)
    assert len(result.faces) == 4 * len(closed)
    assert np.isfinite(result.verts).all()
    np.testing.assert_array_equal(result.parents[:len(verts)], np.repeat(np.arange(len(verts))[:, None], 2, axis=1))
    assert result.ft.min() >= 0 and result.ft.max() < len(result.vt)


def test_unrelated_boundary_mask_and_missing_uv_leave_other_holes_alone():
    verts, faces = two_holes()
    unchanged, uv = close_neck(verts, faces, None, boundary=np.array([], dtype=int))
    assert unchanged is faces and uv is None
    closed, ft = close_neck(verts, faces, None)
    assert len(closed) > len(faces) and ft is None
