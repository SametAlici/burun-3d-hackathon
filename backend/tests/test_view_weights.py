import torch

from nose3d import config
from nose3d.fit_fast import view_landmark_weights
from nose3d.landmarks import NOSE_MP_IDX


def test_bottom_view_nose_weight():
    nose_i = next(iter(NOSE_MP_IDX))
    mp_idx = [nose_i, 10_000]                      # bir burun, bir burun dışı nokta
    base_w = torch.tensor([config.W_NOSE, 1.0])
    w = view_landmark_weights(base_w, ["front", "bottom"], mp_idx)
    assert w.shape == (2, 2)
    assert torch.allclose(w[0], base_w)                                   # ön: değişmez
    assert torch.isclose(w[1, 0], base_w[0] * config.W_NOSE_BOTTOM)      # alt: burun ×W_NOSE_BOTTOM
    assert torch.isclose(w[1, 1], base_w[1])                              # alt: burun dışı değişmez


def test_no_bottom_view_unchanged():
    base_w = torch.tensor([3.0, 1.0, 4.0])
    w = view_landmark_weights(base_w, ["front", "right45", "left45"], [1, 2, 3])
    assert torch.allclose(w, base_w[None].expand(3, -1))
