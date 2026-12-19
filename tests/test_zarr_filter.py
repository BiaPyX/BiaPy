"""Sample filtering (DATA.TRAIN.FILTER_SAMPLES) on Zarr data whose masks are channel-first (CZYX), as detection writes them."""

import numpy as np

from biapy.data.data_manipulation import load_and_prepare_train_data
from biapy.data.ome_zarr import write_image


def test_filter_by_patch_with_czyx_zarr_mask(tmp_path):
    (tmp_path / "x").mkdir()
    (tmp_path / "y").mkdir()
    write_image(str(tmp_path / "x" / "a.zarr"), np.random.default_rng(0).random((4, 64, 96, 1), np.float32), "ZYXC")
    mask = np.zeros((1, 4, 64, 96), np.uint8)
    mask[0, :, 40:60, 20:50] = 1
    write_image(str(tmp_path / "y" / "a.zarr"), mask, "CZYX")

    zarr_info = dict(raw_path="", gt_path="", use_gt_path=True, multiple_data_within_zarr=False,
                     input_img_axes="ZYXC", input_mask_axes="CZYX", use_ome_metadata=True)
    norm = dict(type="div", target_type="mask", out_dtype="float32", norm_target=False, percentile_clip=False,
                per_lower_bound=-1, per_upper_bound=-1, lower_bound_val=-1, upper_bound_val=-1,
                scale_range_lower_perc=0, scale_range_upper_perc=100, mean=-1, std=-1, target_norm_override=None)
    x, y = str(tmp_path / "x"), str(tmp_path / "y")
    X, *_ = load_and_prepare_train_data(
        x, y, False, (0, 0, 0), (0, 0, 0), x, y, False, (0, 0, 0), (0, 0, 0), norm, (4, 32, 32, 1),
        val_split=0, train_filter_props=[["foreground"]], train_filter_vals=[[0.01]], train_filter_signs=[["lt"]],
        filter_by_entire_image=False, is_3d=True, is_y_mask=True, y_upscaling=(1, 1, 1),
        train_zarr_data_information=zarr_info, val_zarr_data_information=zarr_info, save_filtered_images=False,
    )
    # Only the two patches the foreground falls in are kept
    assert sorted(str(s.coords) for s in X.sample_list) == ["[0:4,32:64,0:32]", "[0:4,32:64,32:64]"]
