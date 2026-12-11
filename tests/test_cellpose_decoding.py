"""
BiaPy's Cellpose decoding (biapy/data/post_processing/gradient_tracking.py) and the BMZ export of Cellpose models with
the 'cellpose_flow_dynamics' post-processing (biapy/models/bmz_utils.py).
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from biapy.config.config import Config
from biapy.data.post_processing import gradient_tracking as gt
from biapy.data.post_processing.post_processing import fill_label_holes
from biapy.models import bmz_utils


def _disks(shape, disks):
    """Raw Cellpose maps (y, x, [Gv, Gh, F]) of disks ``(cy, cx, r)``: flows (x5) pointing to their centre."""
    yy, xx = np.mgrid[: shape[0], : shape[1]].astype(np.float32)
    pred = np.zeros(shape + (3,), np.float32)
    for cy, cx, r in disks:
        inside = (yy - cy) ** 2 + (xx - cx) ** 2 <= r**2
        d = np.maximum(np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2), 1e-6)
        pred[..., 0] = np.where(inside, 5 * (cy - yy) / d * (d > 0.5), pred[..., 0])
        pred[..., 1] = np.where(inside, 5 * (cx - xx) / d * (d > 0.5), pred[..., 1])
        pred[..., 2] = np.where(inside, 1.0, pred[..., 2])
    return pred


DECODE = dict(fg_channel="F", fg_thresh=0.5, diameter=30.0, diam_mean=30.0)


def test_cellpose_decoding_disks():
    pred = _disks((64, 64), [(20, 20, 8), (45, 40, 6)])
    labels = gt.cellpose_flows_to_instances(pred, ["Gv", "Gh", "F"], flow_threshold=0.4, **DECODE)
    assert labels.max() == 2 and labels[20, 20] == 1 and labels[45, 40] == 2  # ids by first appearance
    assert ((labels > 0) == (pred[..., 2] > 0.5)).all()


def test_cellpose_decoding_removes_big_masks():
    pred = _disks((32, 32), [(16, 16, 12)])  # ~44% of the image
    assert gt.cellpose_flows_to_instances(pred, ["Gv", "Gh", "F"], flow_threshold=0.0, **DECODE).max() == 0


def test_flow_error():
    pred = _disks((64, 64), [(20, 20, 8), (45, 40, 6)])
    labels = gt.cellpose_flows_to_instances(pred, ["Gv", "Gh", "F"], flow_threshold=0.0, **DECODE)
    errors = gt._flow_error(pred[..., 0] / 5, pred[..., 1] / 5, labels)
    assert max(errors.values()) < 0.4
    # Flows pointing outwards: removed
    errors = gt._flow_error(-pred[..., 0] / 5, -pred[..., 1] / 5, labels)
    assert min(errors.values()) > 0.4


def test_flow_error_3d():
    from biapy.data.pre_processing import instances_to_flows

    zz, yy, xx = np.mgrid[:24, :40, :40]
    labels = np.zeros((24, 40, 40), np.int32)
    labels[(zz - 12) ** 2 + (yy - 12) ** 2 + (xx - 12) ** 2 <= 49] = 1
    labels[(zz - 12) ** 2 + (yy - 27) ** 2 + (xx - 26) ** 2 <= 36] = 2
    gv, gh, gz = instances_to_flows(labels, resolution=[1, 1, 1])
    # Flows as the training targets: kept by the decoder (the 3D check runs)
    pred = np.stack([5 * gz, 5 * gv, 5 * gh, (labels > 0).astype(np.float32)], axis=-1)
    out = gt.cellpose_flows_to_instances(pred, ["Gz", "Gv", "Gh", "F"], flow_threshold=0.4, **DECODE)
    assert out.max() == 2
    assert max(gt._flow_error(gv, gh, labels, gz, [1, 1, 1]).values()) < 1e-6
    # Flows pointing outwards: removed
    assert min(gt._flow_error(-gv, -gh, labels, -gz, [1, 1, 1]).values()) > 0.4
    # A ball split in two halves: each half's regenerated flow points to its own centre
    split = labels.copy()
    split[(labels == 1) & (xx > 12)] = 3
    errors = gt._flow_error(gv, gh, split, gz, [1, 1, 1])
    assert min(errors[1], errors[3]) > 0.2 and errors[2] < 1e-6


def test_fill_label_holes_absorbs_inner_instances():
    labels = np.zeros((12, 12), np.int32)
    labels[1:10, 1:10] = 1
    labels[4:6, 4:6] = 2  # inside the hole of 1
    labels[3, 7] = 0
    out = fill_label_holes(labels)
    assert (out[1:10, 1:10] == 1).all()


def _cfg(channels=("Gv", "Gh", "F"), **opts):
    cfg = Config("/tmp", "job").get_cfg_defaults()
    cfg.merge_from_list(["PROBLEM.TYPE", "INSTANCE_SEG", "PROBLEM.INSTANCE_SEG.DATA_CHANNELS", list(channels)])
    for k, v in opts.items():
        cfg.merge_from_list([k, v])
    return cfg


def test_cellpose_min_size():
    rbp = "TEST.POST_PROCESSING.MEASURE_PROPERTIES"
    opts = {f"{rbp}.ENABLE": True, f"{rbp}.REMOVE_BY_PROPERTIES.ENABLE": True,
            f"{rbp}.REMOVE_BY_PROPERTIES.PROPS": [["npixels"]], f"{rbp}.REMOVE_BY_PROPERTIES.VALUES": [[15]],
            f"{rbp}.REMOVE_BY_PROPERTIES.SIGNS": [["lt"]]}
    assert bmz_utils.cellpose_min_size(_cfg(**opts)) == 15
    opts[f"{rbp}.REMOVE_BY_PROPERTIES.SIGNS"] = [["le"]]
    assert bmz_utils.cellpose_min_size(_cfg(**opts)) == 16
    assert bmz_utils.cellpose_min_size(_cfg()) == 0


def test_cellpose_export_kwargs():
    rbp = "TEST.POST_PROCESSING.MEASURE_PROPERTIES"
    cfg = _cfg(["F", "Gv", "Gh", "I"], **{
        "PROBLEM.INSTANCE_SEG.CELLPOSE.FG_THRESH": 0.6, f"{rbp}.ENABLE": True, f"{rbp}.REMOVE_BY_PROPERTIES.ENABLE": True,
        f"{rbp}.REMOVE_BY_PROPERTIES.PROPS": [["npixels"]], f"{rbp}.REMOVE_BY_PROPERTIES.VALUES": [[20]],
        f"{rbp}.REMOVE_BY_PROPERTIES.SIGNS": [["lt"]],
    })
    assert bmz_utils.cellpose_export_kwargs(cfg, [3]) == dict(
        cellprob_threshold=0.6, flow_threshold=0.4, do_3D=False, min_size=20, output_dtype="uint32"
    )
    assert bmz_utils.cellpose_export_kwargs(_cfg(["F", "C"]), [2]) is None
    assert bmz_utils.cellpose_export_kwargs(_cfg(**{"PROBLEM.NDIM": "3D"}), [3]) is None
    assert bmz_utils.cellpose_export_kwargs(_cfg(), [2, 1]) is None


def test_cellpose_labels():
    raw = _disks((64, 64), [(20, 20, 8), (45, 40, 6), (55, 10, 2)]).transpose(2, 0, 1)[None]  # 13 px third disk
    labels = bmz_utils.cellpose_labels(raw, dict(cellprob_threshold=0.5, flow_threshold=0.4, min_size=15))
    assert labels.shape == (1, 1, 64, 64) and labels.dtype == np.float32
    assert labels.max() == 2 and labels[0, 0, 20, 20] == 1 and labels[0, 0, 45, 40] == 2 and labels[0, 0, 55, 10] == 0


class _Net(nn.Module):
    def __init__(self, heads=True):
        super().__init__()
        self.body = nn.Conv2d(1, 4, 3, padding=1)
        self.heads = nn.Sequential(nn.Conv2d(4, 3, 1)) if heads else None
        self.out = None if heads else nn.Conv2d(4, 3, 1)

    def forward(self, x):
        x = torch.relu(self.body(x))
        return self.heads(x) if self.heads is not None else self.out(x)


def test_cellpose_head_reorder():
    torch.manual_seed(0)
    net = _Net().eval()
    x = torch.from_numpy(np.random.default_rng(0).random((1, 1, 16, 16), dtype=np.float32))
    keys, perm = bmz_utils.cellpose_head_reorder(net, net.state_dict(), ["F", "Gv", "Gh"], x)
    assert keys == ["heads.0.weight", "heads.0.bias"] and perm == [1, 2, 0]
    sd = net.state_dict()
    for k in keys:
        sd[k] = sd[k][perm]
    reordered = _Net().eval()
    reordered.load_state_dict(sd)
    with torch.no_grad():
        assert torch.allclose(reordered(x), net(x)[:, perm])

    # Without a 'heads' module: not reordered
    other = _Net(heads=False).eval()
    assert bmz_utils.cellpose_head_reorder(other, other.state_dict(), ["F", "Gv", "Gh"], x) is None


def test_environment_file(tmp_path):
    import yaml

    env = yaml.safe_load(open(bmz_utils.create_environment_file_for_model(str(tmp_path), timm=False, cellpose=True)))
    assert env["dependencies"][-1]["pip"] == ["cellpose==4.2.1.1"]
    env = yaml.safe_load(open(bmz_utils.create_environment_file_for_model(str(tmp_path))))
    assert env["dependencies"][-1]["pip"] == ["timm==1.0.14"]


def test_trained_model_test_output_with_cellpose_postprocessing(tmp_path, monkeypatch):
    """Fine-tuned BMZ model reusing its description: the new test output is the instances, not the raw maps."""
    raw = _disks((64, 64), [(20, 20, 8), (45, 40, 6)]).transpose(2, 0, 1)[None]
    arrays = {"in": np.zeros((1, 1, 64, 64), np.float32), "out": np.zeros((1, 1, 64, 64), np.float32)}
    monkeypatch.setattr(bmz_utils, "load_array", lambda t: arrays[t])
    axes = [SimpleNamespace(id=a) for a in ("batch", "channel", "y", "x")]
    step = SimpleNamespace(id="cellpose_flow_dynamics", kwargs=dict(cellprob_threshold=0.5, flow_threshold=0.0, min_size=15))
    output = SimpleNamespace(axes=axes, test_tensor="out", postprocessing=[step], model_copy=lambda update: update)
    workflow = SimpleNamespace(cfg=_cfg(), predict_bmz_sample=lambda img: raw)
    inputs = [SimpleNamespace(axes=axes, test_tensor="in")]
    new = bmz_utils.trained_model_test_outputs(workflow, inputs, [output], str(tmp_path))
    saved = np.load(Path(tmp_path) / "test-output.npy")
    assert saved.shape == (1, 1, 64, 64) and saved.max() == 2
    assert Path(new[0]["test_tensor"].source) == Path(tmp_path) / "test-output.npy"
