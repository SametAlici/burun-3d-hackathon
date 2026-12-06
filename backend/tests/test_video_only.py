"""Yalnız videodan üretim: video karelerinden ön ve çapraz (≈±40°) seçimi."""
import numpy as np

from nose3d import video as video_mod
from nose3d.landmarks import View


def _fake(slot, img, f_ratio=None):
    yaw = float(img[0, 0, 0]) - 100.0            # karenin ilk pikseli = yaw + 100
    v = View(slot=slot, image=img)
    v.lmk = np.zeros((478, 2), np.float32)
    v.yaw = yaw
    v.pitch = 0.0
    v.sharpness = 100.0
    return v


def test_video_picks_front_and_diagonals(monkeypatch):
    yaws = [-70, -50, -38, -20, -2, 3, 22, 41, 55, 72]
    frames = [(i, np.full((8, 8, 3), y + 100, np.uint8)) for i, y in enumerate(yaws)]
    monkeypatch.setattr(video_mod, "read_frames", lambda path, n: frames)
    monkeypatch.setattr(video_mod, "analyze", _fake)
    pick = video_mod.select_video_views("x.mp4")
    assert pick.front is not None and abs(pick.front.yaw) < 10
    assert pick.right45 is not None and -65 <= pick.right45.yaw <= -25 and abs(pick.right45.yaw + 40) <= 3
    assert pick.left45 is not None and 25 <= pick.left45.yaw <= 65 and abs(pick.left45.yaw - 41) <= 1


def test_video_without_turn_has_no_diagonals(monkeypatch):
    frames = [(i, np.full((8, 8, 3), y + 100, np.uint8)) for i, y in enumerate([-8, -3, 0, 4, 9])]
    monkeypatch.setattr(video_mod, "read_frames", lambda path, n: frames)
    monkeypatch.setattr(video_mod, "analyze", _fake)
    pick = video_mod.select_video_views("x.mp4")
    assert pick.front is not None
    assert pick.right45 is None and pick.left45 is None
