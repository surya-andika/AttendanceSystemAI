"""
Unit tests for app._transform_box — the pure-math coordinate transform used
by the VISION_AI_FAST_ALIGN path to avoid a duplicate CNN detection pass.
No camera/CV-model calls involved, just affine geometry.
"""
import cv2
import numpy as np

from conftest import vision_app

_transform_box = vision_app._transform_box


def test_identity_transform_returns_same_box():
    M = cv2.getRotationMatrix2D((50, 50), 0, 1.0)
    box = (10, 90, 90, 10)  # top, right, bottom, left
    result = _transform_box(box, M, (100, 100, 3))
    assert result == (10, 90, 90, 10)


def test_180_degree_rotation_flips_box_but_keeps_area():
    M = cv2.getRotationMatrix2D((50, 50), 180, 1.0)
    box = (10, 90, 90, 10)
    result = _transform_box(box, M, (100, 100, 3))
    assert result is not None
    top, right, bottom, left = result
    # floor/ceil clipping can shift edges by a pixel; allow a small tolerance
    assert abs((right - left) - 80) <= 1
    assert abs((bottom - top) - 80) <= 1


def test_small_rotation_stays_close_to_original():
    M = cv2.getRotationMatrix2D((50, 50), 5, 1.0)  # small tilt correction
    box = (20, 80, 80, 20)
    result = _transform_box(box, M, (100, 100, 3))
    assert result is not None
    top, right, bottom, left = result
    # A small rotation around the box's own vicinity shouldn't wildly displace it
    assert abs(top - 20) < 15
    assert abs(left - 20) < 15


def test_box_clipped_to_frame_bounds():
    M = cv2.getRotationMatrix2D((0, 0), 45, 1.0)
    box = (0, 20, 20, 0)
    result = _transform_box(box, M, (10, 10, 3))
    assert result is not None
    top, right, bottom, left = result
    assert 0 <= top <= 10 and 0 <= bottom <= 10
    assert 0 <= left <= 10 and 0 <= right <= 10


def test_degenerate_box_returns_none():
    M = cv2.getRotationMatrix2D((50, 50), 0, 1.0)
    box = (50, 50, 50, 50)  # zero width/height
    assert _transform_box(box, M, (100, 100, 3)) is None
