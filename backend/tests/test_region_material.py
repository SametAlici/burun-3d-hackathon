"""Linear UV material data, including UV indices that differ from geometric indices."""
from types import SimpleNamespace

import numpy as np
import pytest

from nose3d.texture import build_region_mat_map


def material_fixture():
    vt, faces = [], []
    for region in range(7):
        x0, x1 = region / 7 + 0.015, (region + 1) / 7 - 0.015
        vt.extend([[x0, 0.15], [x1, 0.15], [x1, 0.85], [x0, 0.85]])
        a = region * 4
        faces.extend([[a, a + 1, a + 2], [a, a + 2, a + 3]])
    faces = np.array(faces, np.int64)
    # Texture vertices deliberately reversed: ft must never be treated as vertex mask indices.
    uv = SimpleNamespace(vt=np.array(vt, np.float32)[::-1].copy(), ft=27 - faces, faces=faces)
    group = lambda *regions: np.concatenate([np.arange(r * 4, r * 4 + 4) for r in regions])
    masks = {"scalp": group(1, 3, 4, 5, 6), "face": group(2, 3, 4, 5, 6),
             "nose": group(3, 4, 5, 6), "lips": group(4, 5, 6),
             "left_eyeball": group(5), "right_eyeball": group(6), "left_eye_region": group(2)}
    return uv, masks


def test_region_channels_precedence_and_eyeball_isolation(tmp_path, monkeypatch):
    import nose3d.texture as texture
    monkeypatch.setattr(texture, "config", SimpleNamespace(FLAME_DIR=tmp_path))
    uv, masks = material_fixture()
    image = build_region_mat_map(uv, masks, size=224)
    assert image.shape == (224, 224, 3) and image.dtype == np.uint8
    values = np.array([image[112, round((r + 0.5) * 224 / 7)] for r in range(7)]) / 255
    expected = [[.68, .03, 0], [.88, 0, 0], [.62, .045, 0], [.44, .09, 0], [.30, .13, 0], [.06, .42, 1], [.06, .42, 1]]
    np.testing.assert_allclose(values, expected, atol=1 / 255)
    assert values[2, 2] == 0  # eyelid region never enables a corneal highlight
    assert np.all(np.diff(values[1:, 0]) <= 0)
    # Three pixels outside the first island still carry its material, rather than black data.
    assert image[112, 1, 0] > 150
    # The nose/face edges are blended, not binary region steps.
    strip = image[112, 95:111, 0].astype(float)
    assert np.any((strip > 112) & (strip < 173))


@pytest.mark.parametrize("missing", ["uv", "masks", "faces"])
def test_missing_material_inputs_are_optional(missing):
    uv, masks = material_fixture()
    if missing == "uv":
        uv = None
    elif missing == "masks":
        masks = {}
    else:
        uv.faces = None
    assert build_region_mat_map(uv, masks) is None
