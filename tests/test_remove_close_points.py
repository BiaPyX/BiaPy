import numpy as np
import pytest

from biapy.data.post_processing.post_processing import remove_close_points, remove_close_points_by_mask


@pytest.mark.parametrize("as_list", [False, True])
def test_fractional_resolution(as_list):
    """Points in pixels, as peak_local_max returns them (integers), with a pixel size below 1."""
    points = np.array([[0, 0, 0], [0, 7, 0], [0, 9, 0]])
    points = points.tolist() if as_list else points

    # In physical units they are at y = 0, 1.75 and 2.25
    kept, dropped = remove_close_points(points, 1, [1, 0.25, 0.25], return_drops=True)

    assert np.array_equal(kept, [[0, 0, 0], [0, 7, 0]])
    assert dropped == [2]


def test_2d_points_use_x_resolution():
    """In 2D the points are (z, y, x) too, with z = 0."""
    points = np.array([[0, 0, 0], [0, 0, 4], [0, 20, 0], [0, 24, 0]])

    assert len(remove_close_points(points, 3, [1, 2, 2])) == 4


def test_input_points_are_not_modified():
    points = [[1, 10, 10], [2, 30, 30]]

    kept = remove_close_points(points, 5, [30, 8, 8])

    assert kept == [[1, 10, 10], [2, 30, 30]]
    assert points == [[1, 10, 10], [2, 30, 30]]


def test_by_mask_fractional_resolution():
    """Points in the same blob, 1.75 or more apart in physical units."""
    points = np.array([[2, 4, 4], [2, 11, 4], [2, 4, 11]])
    pred = np.zeros((5, 20, 20, 1), dtype=np.float32)
    pred[2, 3:13, 3:13] = 1

    kept = remove_close_points_by_mask(points, 1, pred, 0.5, resolution=[1, 0.25, 0.25], channel_to_look_into=0)

    assert np.array_equal(kept, points)


def test_by_mask_only_merges_points_in_the_same_blob():
    """Two pairs of close points: one in a single blob and the other in two."""
    points = np.array([[2, 5, 5], [2, 9, 5], [2, 25, 5], [2, 29, 5]])
    pred = np.zeros((5, 40, 10, 1), dtype=np.float32)
    pred[2, 4:11, 4:7] = pred[2, 24:27, 4:7] = pred[2, 28:31, 4:7] = 1

    kept, dropped = remove_close_points_by_mask(
        points, 5, pred, 0.5, resolution=[1, 1, 1], channel_to_look_into=0, return_drops=True
    )

    assert np.array_equal(kept, points[[0, 2, 3]])
    assert dropped == [1]
