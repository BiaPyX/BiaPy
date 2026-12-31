"""Synapse detection (PROBLEM.INSTANCE_SEG.TYPE 'synapses') by chunks, from a made-up prediction (no model is run)."""
import h5py
import numpy as np
import pandas as pd
import pytest
import zarr

from biapy import BiaPy
from biapy.data.dataset import PatchCoords

SHAPE = (24, 32, 64)
RESOLUTION = (4, 1, 1)
PRE = np.array([[6, 15, 10], [16, 15, 40]])
# The last one is closer to the second pre point in pixels, but to the first one in physical units
POST = np.array([[6, 15, 16], [16, 15, 46], [8, 15, 28]])


def make_workflow(tmp_path, channels, load_gt=True, **synapses):
    data = tmp_path / "data"
    data.mkdir()
    with h5py.File(data / "vol.h5", "w") as f:
        raw = f.create_dataset("raw", data=np.zeros(SHAPE, dtype=np.uint8), chunks=(12, 32, 32))
        raw.attrs["resolution"] = RESOLUTION
        f["ids"] = np.arange(5)
        f["locations"] = np.concatenate([PRE, POST]) * RESOLUTION
        f["partners"] = np.array([[0, 2], [1, 3], [0, 4]])
    paths = {"RAW": "raw", "ID": "ids", "LOCATIONS": "locations", "PARTNERS": "partners", "RESOLUTION": "raw"}
    split = {"PATH": str(data), "GT_PATH": str(data), "INPUT_ZARR_MULTIPLE_DATA": True, "INPUT_IMG_AXES_ORDER": "ZYX"}
    split.update({f"INPUT_ZARR_MULTIPLE_DATA_{k}_PATH": v for k, v in paths.items()})
    cfg = {
        "PROBLEM": {
            "TYPE": "INSTANCE_SEG",
            "NDIM": "3D",
            "INSTANCE_SEG": {
                "TYPE": "synapses",
                "DATA_CHANNELS": channels,
                "DATA_CHANNEL_WEIGHTS": [1] * len(channels),
                "SYNAPSES": {"TH_TYPE": "manual", "MIN_TH_TO_BE_PEAK": 0.3, **synapses},
            },
        },
        "DATA": {
            "PATCH_SIZE": (12, 32, 32, 1),
            "TRAIN": split,
            "VAL": {"FROM_TRAIN": True, "SPLIT_TRAIN": 0.1},
            "TEST": {**split, "LOAD_GT": load_gt, "RESOLUTION": RESOLUTION},
        },
        "MODEL": {"ARCHITECTURE": "unet", "FEATURE_MAPS": [4, 8, 16]},
        "TRAIN": {"ENABLE": True},
        "TEST": {
            "ENABLE": True,
            "DET_TOLERANCE": 3,
            "BY_CHUNKS": {"ENABLE": True, "SAVE_OUT_TIF": True, "WORKFLOW_PROCESS": {"ENABLE": True, "TYPE": "entire_pred"}},
        },
    }
    return BiaPy(cfg, result_dir=str(tmp_path / "out"), name="synapses").workflow


def run(w, channels):
    """Predict each point as a blob, and the first one twice, in two chunks."""
    grid = np.indices(SHAPE).transpose(1, 2, 3, 0)
    pred = np.zeros(SHAPE + (len(channels),), dtype=np.float32)
    for c, channel in enumerate(channels):
        points = PRE if channel == "F_pre" else POST
        for i, p in enumerate([*points, points[0] + [0, 0, 4]]):
            blob = (0.9 - 0.01 * i) * np.exp(-((grid - p) ** 2 / [2, 6, 6]).sum(-1))
            pred[..., c] = np.maximum(pred[..., c], blob)

    result = w.cfg.PATHS.RESULT_DIR
    out = zarr.open_array(f"{result.PER_IMAGE}/vol.zarr", mode="w", shape=pred.shape, dtype="f4", chunks=pred.shape)
    out[:] = pred
    w.chunked_output_axes = lambda path: "ZYXC"
    w.current_sample = {"X": np.zeros(SHAPE + (1,)), "X_filename": "vol.h5", "X_dir": w.cfg.DATA.TEST.PATH}
    w.current_sample_metrics, w.test_generator = {}, range(2)
    for i, z in enumerate([0, 12]):
        coords = PatchCoords(z_start=z, z_end=z + 12, y_start=0, y_end=32, x_start=0, x_end=64)
        w.after_one_chunk_raw_prediction(i, pred[z : z + 12], coords, [[0, 0]] * 3)
    w.after_all_chunk_prediction_workflow_process()
    w.after_all_chunk_prediction_workflow_process_master_rank()
    return result.DET_LOCAL_MAX_COORDS_CHECK, result.DET_LOCAL_MAX_COORDS_CHECK_POST_PROCESSING


@pytest.mark.parametrize("by_mask", [False, True])
def test_close_points_are_removed_per_type(tmp_path, by_mask):
    """The radius of the post points does not depend on the one of the pre points."""
    channels = ["F_pre", "F_post"]
    w = make_workflow(
        tmp_path, channels, REMOVE_CLOSE_POST_POINTS_RADIUS=5, REMOVE_CLOSE_POINTS_RADIUS_BY_MASK=by_mask
    )
    assert type(w).__name__ == "Synapse_Detection_Workflow"
    raw_dir, post_dir = run(w, channels)

    assert w.stats["merge_patches"]["fp (post-points)"] == 1
    assert w.stats["merge_patches_post"]["f1 (post-points)"] == 1
    assert w.stats["merge_patches_post"]["fp (pre-points)"] == 1
    assert len(pd.read_csv(f"{post_dir}/vol.h5_pred_post_locations.csv")) == len(POST)


@pytest.mark.parametrize("channel", ["F_post", "F_cleft"])
def test_single_channel_without_gt(tmp_path, channel):
    w = make_workflow(tmp_path, [channel], load_gt=False, REMOVE_CLOSE_POST_POINTS_RADIUS=5)
    _, post_dir = run(w, [channel])
    assert len(pd.read_csv(f"{post_dir}/vol.h5_pred_{channel[2:]}_locations.csv")) == len(POST)


def test_partners_are_connected_in_physical_units(tmp_path):
    channels = ["F_pre", "F_post"]
    radii = {"REMOVE_CLOSE_PRE_POINTS_RADIUS": 5, "REMOVE_CLOSE_POST_POINTS_RADIUS": 5}
    raw_dir, post_dir = run(make_workflow(tmp_path, channels, **radii), channels)
    pre = pd.read_csv(f"{post_dir}/vol.h5_pred_pre_locations.csv").set_index("pre_id")
    post = pd.read_csv(f"{post_dir}/vol.h5_pred_post_locations.csv").set_index("post_id")
    pairs = pd.read_csv(f"{post_dir}/vol.h5_pre_post_mapping.csv").set_index("post_id")["pre_id"]
    pre_of = {tuple(post.loc[i].iloc[:3]): tuple(pre.loc[pairs[i]].iloc[:3]) for i in post.index}
    assert pre_of[tuple(POST[2])] == tuple(PRE[0])
