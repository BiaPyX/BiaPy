# Copyright 2018 Google Inc. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS-IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# The Hausdorff cases are adapted by the BiaPy contributors (2026) from surface_distance_test.py of
# https://github.com/google-deepmind/surface-distance (commit ab4f900). The rest are BiaPy's own.
"""HD95 (biapy/engine/metrics/surface_distance.py) and its use in the segmentation workflows."""
import math

import numpy as np
import pytest
import torch

from biapy.engine.metrics.surface_distance import compute_surface_distances, compute_robust_hausdorff


def _hd(gt, pred, spacing, percent):
    return compute_robust_hausdorff(compute_surface_distances(gt, pred, spacing), percent)


def _points(shape, gt_point, pred_point):
    gt, pred = np.zeros(shape, bool), np.zeros(shape, bool)
    if gt_point:
        gt[gt_point] = True
    if pred_point:
        pred[pred_point] = True
    return gt, pred


# Upstream cases: (gt, pred, spacing, HD100, HD95)
@pytest.mark.parametrize(
    "masks,spacing,hd100,hd95",
    [
        (_points((128, 128), (50, 70), (50, 72)), (2, 1), 2.0, 2.0),
        (_points((128, 128, 128), (50, 60, 70), (50, 60, 72)), (3, 2, 1), 2.0, 2.0),
        (_points((128, 128), (50, 60), None), (3, 2), np.inf, np.inf),
        (_points((128, 128), None, (50, 60)), (3, 2), np.inf, np.inf),
        (_points((128, 128), None, None), (3, 2), np.inf, np.inf),
        (_points((128, 128, 128), (50, 60, 70), None), (3, 2, 1), np.inf, np.inf),
    ],
)
def test_upstream_cases(masks, spacing, hd100, hd95):
    assert _hd(*masks, spacing, 100) == pytest.approx(hd100)
    assert _hd(*masks, spacing, 95) == pytest.approx(hd95)


def test_two_cubes_shifted_by_one_pixel():
    gt, pred = np.zeros((100, 100, 100), bool), np.zeros((100, 100, 100), bool)
    gt[0:50], pred[0:51] = True, True
    assert _hd(gt, pred, (2, 1, 1), 100) == pytest.approx(2.0)
    assert _hd(gt, pred, (2, 1, 1), 95) == pytest.approx(2.0)


def test_two_squares_shifted_by_one_pixel():
    gt, pred = np.zeros((6, 6), bool), np.zeros((6, 6), bool)
    gt[1:3, 1:3], pred[1:4, 1:3] = True, True
    vertical, horizontal = 2, 1
    diag = 0.5 * math.sqrt(horizontal**2 + vertical**2)
    s = compute_surface_distances(gt, pred, (vertical, horizontal))
    np.testing.assert_allclose(
        np.sort(s["surfel_areas_gt"]), np.sort([diag, horizontal, diag, vertical, diag, horizontal, diag, vertical])
    )
    np.testing.assert_allclose(s["distances_gt_to_pred"], sorted([0] * 5 + [horizontal] + [0] * 2))
    np.testing.assert_allclose(s["distances_pred_to_gt"], sorted([0] * 5 + [vertical] * 3 + [0] * 2))
    assert compute_robust_hausdorff(s, 100) == pytest.approx(vertical)


def test_anisotropic_shifted_sphere():
    zz, yy, xx = np.mgrid[:40, :40, :40]
    gt = (zz - 20) ** 2 + (yy - 20) ** 2 + (xx - 20) ** 2 < 100
    pred = np.roll(gt, 3, axis=0)
    # 3 voxels of 2.0 along z: the poles move 6.0, the sides less
    assert _hd(gt, pred, (2.0, 0.5, 0.5), 100) == pytest.approx(6.0)
    assert 0 < _hd(gt, pred, (2.0, 0.5, 0.5), 95) < 6.0


def test_hausdorff_metric_binary_and_multiclass():
    from biapy.engine.metrics import build_seg_metric

    gt = np.zeros((1, 1, 32, 32))
    gt[0, 0, 8:16, 8:16] = 1
    pred = np.roll(gt, 2, axis=3) * 0.9
    hd = build_seg_metric("hd95", num_classes=2, device=torch.device("cpu"))
    hd.spacing = (1.0, 0.5)
    assert hd(torch.tensor(pred), torch.tensor(gt).long()).item() == pytest.approx(1.0)
    # Empty prediction: inf; empty prediction and ground truth: NaN
    assert np.isinf(hd(torch.zeros_like(torch.tensor(pred)), torch.tensor(gt).long()).item())
    assert np.isnan(hd(torch.zeros(1, 1, 32, 32), torch.zeros(1, 1, 32, 32).long()).item())

    # Multiclass: class 1 shifted 2 pixels, class 2 perfect -> mean 1
    labels = np.zeros((1, 32, 32), np.int64)
    labels[0, 2:10, 2:10], labels[0, 20:28, 20:28] = 1, 2
    pred_labels = labels.copy()
    pred_labels[0, 2:10, 2:10], pred_labels[0, 4:12, 2:10] = 0, 1
    logits = torch.nn.functional.one_hot(torch.tensor(pred_labels), 3).permute(0, 3, 1, 2).float()
    hd = build_seg_metric("hd95", num_classes=3, device=torch.device("cpu"))
    assert hd(logits, torch.tensor(labels)).item() == pytest.approx(1.0)


def test_matching_hd95():
    from biapy.engine.metrics.matching import build_tp_fp_fn_report, matching, wrapper_matching_dataset_lazy

    gt = np.zeros((40, 40), np.uint16)
    gt[2:10, 2:10], gt[20:30, 20:30] = 1, 2
    pred = np.zeros_like(gt)
    pred[2:10, 2:10], pred[21:31, 20:30], pred[35:38, 35:38] = 5, 7, 9
    r = matching(gt, pred, thresh=[0.5, 0.95], report_matches=True, spacing=(1, 1))
    assert r[0]["tp"] == 2 and r[0]["mean_hd95"] == pytest.approx(0.5)
    assert r[1]["tp"] == 1 and r[1]["mean_hd95"] == pytest.approx(0.0)
    _, df, _ = build_tp_fp_fn_report(gt, pred, r[0], build_color_map=False)
    assert df.set_index("gt_id")["hd95"].to_dict() == pytest.approx({1: 0.0, 2: 1.0})

    agg = wrapper_matching_dataset_lazy([r, r], [0.5, 0.95])
    assert agg[0].mean_hd95 == pytest.approx(0.5) and agg[1].mean_hd95 == pytest.approx(0.0)
    assert "mean_hd95" not in matching(gt, pred, thresh=0.5)


@pytest.mark.parametrize(
    "template,opts,ok",
    [
        ("semantic_segmentation/2d_semantic_segmentation.yaml", {"TEST": {"METRICS": ["iou", "hd95"]}}, True),
        ("instance_segmentation/2d_instance_segmentation.yaml", {"TEST": {"METRICS": ["HD95"]}}, True),
        ("semantic_segmentation/2d_semantic_segmentation.yaml", {"TRAIN": {"METRICS": ["hd95"]}}, False),
        ("detection/2d_detection.yaml", {"TEST": {"METRICS": ["hd95"]}}, False),
    ],
)
def test_hd95_config(template, opts, ok):
    import os

    import yaml

    import biapy

    with open(os.path.join(os.path.dirname(biapy.__file__), "config", "templates", template)) as f:
        cfg = yaml.safe_load(f)
    for k, v in opts.items():
        cfg.setdefault(k, {}).update(v)
    if ok:
        biapy.validate_config(cfg, check_data_paths=False)
    else:
        with pytest.raises((AssertionError, ValueError), match="METRICS"):
            biapy.validate_config(cfg, check_data_paths=False)
