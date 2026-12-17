"""
TEST.MODEL_2D_ON_3D (2D models applied to 3D data, biapy/engine/workflow_utils/model_2d_on_3d.py): plane slicing,
fusion of the planes, stitching of 2D instances, the 3D test configuration and the configuration checks.
Its end-to-end runs are in tests/run_checks.py (Test1, Test1b, Test3b, Test34b).
"""
import numpy as np
import pytest

from biapy.engine.workflow_utils.model_2d_on_3d import (
    fuse_planes,
    from_plane_slices,
    stitch_slices,
    test_cfg_3d as cfg_3d,
    to_plane_slices,
)


def _config(problem="SEMANTIC_SEG", **opts):
    from yacs.config import CfgNode as CN

    from biapy.config.config import Config, update_dependencies

    manager = Config("/tmp", "m2d3d")
    manager._C.merge_from_other_cfg(
        CN({"PROBLEM": {"TYPE": problem, "NDIM": "2D"}, "TRAIN": {"ENABLE": False}, "TEST": {"ENABLE": True}})
    )
    update_dependencies(manager)
    cfg = manager.get_cfg_defaults()
    cfg.merge_from_list(["TEST.MODEL_2D_ON_3D.ENABLE", True])
    for k, v in opts.items():
        cfg.merge_from_list([k, v])
    return cfg


@pytest.mark.parametrize("plane", ["xy", "xz", "yz"])
def test_plane_slices_round_trip(plane):
    x = np.random.rand(2, 3, 4, 5, 2)
    s = to_plane_slices(x, plane)
    assert s.shape == {"xy": (6, 4, 5, 2), "xz": (8, 3, 5, 2), "yz": (10, 3, 4, 2)}[plane]
    assert np.array_equal(from_plane_slices(s, plane, x.shape), x)


def test_fuse_planes_flows_per_axis():
    shape = (1, 2, 3, 4)
    preds = {}
    for plane, (rows, cols) in {"xy": (1, 2), "xz": (3, 4), "yz": (5, 6)}.items():
        p = np.full(shape + (3,), 10.0, np.float32)  # Gv (rows), Gh (cols), F
        p[..., 0], p[..., 1] = rows, cols
        p[..., 2] = {"xy": 0.2, "xz": 0.4, "yz": 0.9}[plane]
        preds[plane] = p
    out = fuse_planes(preds, ["Gv", "Gh", "F"], "mean")
    assert out.shape == shape + (4,)  # Gv, Gh, Gz, F
    # y: rows of xy (1) and cols of yz (6); x: cols of xy (2) and xz (4); z: rows of xz (3) and yz (5)
    assert np.allclose(out[..., 0], 3.5) and np.allclose(out[..., 1], 3) and np.allclose(out[..., 2], 4)
    assert np.allclose(out[..., 3], 0.5)
    assert np.allclose(fuse_planes(preds, ["Gv", "Gh", "F"], "max")[..., 3], 0.9)
    # Without flows, or only xy: channel-wise and no Gz
    assert fuse_planes({"xy": preds["xy"]}, ["Gv", "Gh", "F"], "mean").shape == shape + (3,)
    assert np.allclose(fuse_planes(preds, ["B", "C", "F"], "median")[..., 0], 3)


def test_stitch_slices():
    labels = np.zeros((3, 10, 10), np.uint16)
    labels[0, 1:5, 1:5], labels[0, 6:9, 6:9] = 1, 2
    labels[1, 1:5, 2:6], labels[1, 6:9, 6:9] = 7, 3  # 7 overlaps 1, 3 overlaps 2
    labels[2, 0:2, 7:9] = 1  # touches nothing
    out = stitch_slices(labels, 0.25)
    assert (out[1][labels[1] == 7] == 1).all() and (out[1][labels[1] == 3] == 2).all()
    assert out[2].max() == 3 and len(np.unique(out)) == 4
    # 7 (IoU 0.6 with 1) below the threshold: new id; 3 (IoU 1 with 2) still linked
    out = stitch_slices(labels, 0.9)
    assert out[1][labels[1] == 7].min() == 3 and (out[1][labels[1] == 3] == 2).all() and out.max() == 4


def test_cfg_3d():
    c = cfg_3d(_config(**{"DATA.PATCH_SIZE": (64, 64, 1), "DATA.TEST.PADDING": (8, 8)}))
    assert c.PROBLEM.NDIM == "3D" and tuple(c.DATA.PATCH_SIZE) == (1, 64, 64, 1)
    assert tuple(c.DATA.TEST.PADDING) == (0, 8, 8) and tuple(c.DATA.TEST.OVERLAP)[0] == 0
    c = cfg_3d(_config(**{"DATA.PATCH_SIZE": (64, 64, 1), "DATA.TEST.PADDING": (8, 8),
                          "TEST.MODEL_2D_ON_3D.PLANES": ["xy", "xz", "yz"], "DATA.TEST.RESOLUTION": (4.0, 1.0, 1.0)}))
    assert tuple(c.DATA.PATCH_SIZE) == (16, 64, 64, 1) and tuple(c.DATA.TEST.PADDING) == (2, 8, 8)
    c = cfg_3d(_config("INSTANCE_SEG", **{"PROBLEM.INSTANCE_SEG.DATA_CHANNELS": ["F", "Gv", "Gh"],
                                          "PROBLEM.INSTANCE_SEG.DATA_CHANNEL_WEIGHTS": (1.0, 2.0, 3.0),
                                          "TEST.MODEL_2D_ON_3D.PLANES": ["xy", "xz", "yz"]}))
    assert list(c.PROBLEM.INSTANCE_SEG.DATA_CHANNELS) == ["F", "Gv", "Gh", "Gz"]
    assert tuple(c.PROBLEM.INSTANCE_SEG.DATA_CHANNEL_WEIGHTS) == (1.0, 2.0, 3.0, 2.0)
    c = cfg_3d(_config(**{"TEST.MODEL_2D_ON_3D.INPUT": "stacked_2d_images"}))
    assert c.PATHS.RESULT_DIR.PER_IMAGE == c.PATHS.RESULT_DIR.AS_3D_STACK


def test_old_key_converted():
    from biapy.engine.check_configuration import convert_old_model_cfg_to_current_version

    cfg = convert_old_model_cfg_to_current_version({"TEST": {"ANALIZE_2D_IMGS_AS_3D_STACK": True}})
    assert cfg["TEST"] == {"MODEL_2D_ON_3D": {"ENABLE": True, "INPUT": "stacked_2d_images"}}
    assert convert_old_model_cfg_to_current_version({"TEST": {"ANALIZE_2D_IMGS_AS_3D_STACK": False}})["TEST"] == {}


@pytest.mark.parametrize(
    "problem,opts,message",
    [
        ("SEMANTIC_SEG", {"PROBLEM.NDIM": "3D"}, "must be '2D'"),
        ("CLASSIFICATION", {}, "not available for classification"),
        ("SEMANTIC_SEG", {"TEST.BY_CHUNKS.ENABLE": True}, "BY_CHUNKS"),
        ("SEMANTIC_SEG", {"TEST.MODEL_2D_ON_3D.PLANES": ["xz"]}, "must contain 'xy'"),
        ("SEMANTIC_SEG", {"TEST.MODEL_2D_ON_3D.PLANES": ["xy", "xy"]}, "no repeats"),
        ("SEMANTIC_SEG", {"TEST.MODEL_2D_ON_3D.FUSION": "sum"}, "FUSION"),
        ("SEMANTIC_SEG", {"TEST.MODEL_2D_ON_3D.ANISOTROPY": 0.0}, "ANISOTROPY"),
        ("SEMANTIC_SEG", {"TEST.MODEL_2D_ON_3D.DECODE": "per_slice"}, "only be changed in instance"),
        ("SUPER_RESOLUTION", {"TEST.MODEL_2D_ON_3D.PLANES": ["xy", "yz"]}, "super-resolution"),
        ("INSTANCE_SEG", {"PROBLEM.INSTANCE_SEG.DATA_CHANNELS": ["F", "H", "V"],
                          "TEST.MODEL_2D_ON_3D.PLANES": ["xy", "xz", "yz"]}, "'H', 'V'"),
        ("INSTANCE_SEG", {"PROBLEM.INSTANCE_SEG.DATA_CHANNELS": ["F", "Gv", "Gh"],
                          "TEST.MODEL_2D_ON_3D.DECODE": "3d"}, "use 'per_slice' or add 'xz' and 'yz'"),
        ("INSTANCE_SEG", {"PROBLEM.INSTANCE_SEG.DATA_CHANNELS": ["A"]}, "not available for instance channels"),
    ],
)
def test_invalid_settings_rejected(problem, opts, message):
    from biapy.engine.check_configuration import check_configuration

    with pytest.raises(ValueError, match=message):
        check_configuration(_config(problem, **opts), "m2d3d", check_data_paths=False)


@pytest.mark.parametrize(
    "problem,opts,planes",
    [
        ("SEMANTIC_SEG", {}, [["xy"], ["xy", "xz", "yz"]]),
        ("SUPER_RESOLUTION", {}, [["xy"]]),
        ("INSTANCE_SEG", {"PROBLEM.INSTANCE_SEG.DATA_CHANNELS": ["F", "H", "V"]}, [["xy"]]),
        ("INSTANCE_SEG", {"PROBLEM.INSTANCE_SEG.DATA_CHANNELS": ["A"]}, []),
        ("CLASSIFICATION", {}, []),
    ],
)
def test_model_2d_on_3d_planes(problem, opts, planes):
    from biapy.engine.check_configuration import model_2d_on_3d_planes

    cfg = _config(problem, **opts)
    cfg.TEST.MODEL_2D_ON_3D.ENABLE = False
    cfg.freeze()
    assert model_2d_on_3d_planes(cfg) == planes
    assert not cfg.TEST.MODEL_2D_ON_3D.ENABLE


def test_in_memory_image_axes_kept():
    from biapy.data.data_manipulation import prepare_in_memory_test_data

    for shape, is_3d, expected in [
        ((128, 64, 128, 1), True, (128, 64, 128, 1)),
        ((2, 64, 64, 3), True, (2, 64, 64, 3)),
        ((30, 20, 10), True, (30, 20, 10, 1)),
        ((1, 30, 20, 10, 1), True, (30, 20, 10, 1)),
        ((20, 10), False, (20, 10, 1)),
    ]:
        X, Y, _ = prepare_in_memory_test_data(np.zeros(shape), np.zeros(shape), is_3d=is_3d)
        assert X.sample_list[0].img.shape == Y.sample_list[0].img.shape == expected


def test_predict_slices_reuses_empty():
    from types import SimpleNamespace

    import torch

    from biapy.engine.workflow_utils.model_2d_on_3d import Model2DOn3DMixin

    called = []

    def model(a, apply_act=True):
        assert not apply_act
        called.append(len(a))
        return torch.from_numpy(a.sum(-1, keepdims=True) * 2 + 1).permute(0, 3, 1, 2)

    w = Model2DOn3DMixin()
    w.cfg = SimpleNamespace(TRAIN=SimpleNamespace(BATCH_SIZE=2), TEST=SimpleNamespace(AUGMENTATION=False))
    w.model_call_func, w.axes_order_back = model, (0, 2, 3, 1)
    x = np.zeros((7, 4, 5, 2), np.float32)
    x[[1, 4]] = np.random.rand(2, 4, 5, 2)
    steps = []
    out = w._m2d3d_predict_slices(x, steps.append)
    assert np.allclose(out, x.sum(-1, keepdims=True) * 2 + 1)
    assert sum(called) == 3 and sum(steps) == 7


def test_pad_to_shape_centered():
    from biapy.data.data_manipulation import pad_to_shape, unpad_to_shape

    for shape, target in [((5, 7, 1), (8, 8, 1)), ((3, 6, 4, 2), (4, 9, 4, 2))]:
        img = np.random.rand(*shape)
        p = pad_to_shape(img, target, mode="constant")
        assert p.shape[:-1] == target[:-1]
        for ax, (s, t) in enumerate(zip(shape[:-1], target[:-1])):
            assert np.argmax(np.moveaxis(p, ax, 0).reshape(t, -1).any(1)) == (t - s) // 2
        assert np.array_equal(unpad_to_shape(p[None], shape)[0], img)
    # Upscaled prediction of the padded image (super-resolution)
    up = np.kron(pad_to_shape(np.ones((5, 7, 1)), (8, 8, 1), mode="constant"), np.ones((2, 2, 1)))
    assert unpad_to_shape(up[None], (5, 7, 1), scale=(2, 2)).all()
