from types import SimpleNamespace

import numpy as np
import pytest

from biapy.config.config import Config
from biapy.data.post_processing.post_processing import repare_large_blobs
from biapy.engine.instance_seg import Instance_Segmentation_Workflow


def _labels_3d():
    """A large instance (1) with a hole, a piece inside it (2) and a neighbor that leaves its bounding box (3)."""
    labels = np.zeros((6, 30, 40), dtype=np.uint16)
    labels[1:5, 5:25, 5:25] = 1
    labels[1:5, 10:20, 10:20] = 0
    labels[2:4, 5:8, 5:8] = 2
    labels[1:5, 5:15, 25:38] = 3
    labels[1:5, 5:8, 24:25] = 3
    return labels


def _repaired_3d():
    expected = np.zeros((6, 30, 40), dtype=np.uint16)
    expected[1:5, 5:25, 5:25] = 1
    expected[1:5, 5:15, 25:38] = 3
    expected[1:5, 5:8, 24:25] = 3
    return expected


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.uint32, np.int64])
def test_neighbor_outside_the_bounding_box_3d(dtype):
    out = repare_large_blobs(_labels_3d().astype(dtype), 500)

    assert out.dtype == dtype
    np.testing.assert_array_equal(out, _repaired_3d())


@pytest.mark.parametrize("ndim", [2, 3])
def test_instance_inside_a_filled_hole(ndim):
    """Its id must not be added to the one of the large instance."""
    labels = np.zeros((3, 30, 30), dtype=np.uint16)
    labels[:, 5:25, 5:25] = 4
    labels[:, 8:22, 8:22] = 0
    labels[:, 13:17, 13:17] = 5
    expected = np.zeros_like(labels)
    expected[:, 5:25, 5:25] = 4
    if ndim == 2:
        labels, expected = labels[0], expected[0]

    np.testing.assert_array_equal(repare_large_blobs(labels, 100), expected)


@pytest.mark.parametrize("ndim", ["2D", "3D"])
def test_workflow_keeps_the_whole_image(ndim):
    """TEST.POST_PROCESSING.REPARE_LARGE_BLOBS_SIZE on the labels of the workflow, (z, y, x) also in 2D."""
    cfg = Config("", "").get_cfg_defaults()
    cfg.merge_from_list(["PROBLEM.NDIM", ndim, "TEST.POST_PROCESSING.REPARE_LARGE_BLOBS_SIZE", 200])
    labels, expected = _labels_3d(), _repaired_3d()
    if ndim == "2D":
        labels, expected = labels[2:3], expected[2]
    workflow = SimpleNamespace(
        cfg=cfg,
        instances_already_created=True,
        separated_class_channel=False,
        post_processing={"instance_post": True},
        return_prediction=False,
        save_to_disk=False,
    )

    Instance_Segmentation_Workflow.instance_seg_process(
        workflow, labels[..., np.newaxis], ["image.tif"], "", "", calculate_metrics=False
    )

    np.testing.assert_array_equal(workflow.last_instance_labels, expected)
