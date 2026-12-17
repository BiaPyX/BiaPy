"""
Apply a 2D model to 3D test data (``TEST.MODEL_2D_ON_3D``).

The test phase runs with a 3D view of the workflow (:meth:`Model2DOn3DMixin._m2d3d_view`): the configuration has
``PROBLEM.NDIM = "3D"``, so loading, patching, post-processing and metrics are the 3D ones. Only the model call is
2D: each 3D patch is cut into 2D slices along the selected planes, predicted in the 2D view and combined back.
"""
import os
import numpy as np
import torch
from contextlib import contextmanager
from functools import partial
from typing import Dict, List, Sequence
from numpy.typing import NDArray
from yacs.config import CfgNode as CN

from biapy.data.data_manipulation import list_data_files, read_img_as_ndarray, prepare_in_memory_test_data
from biapy.data.pre_processing import instance_channel_names
from biapy.data.post_processing.post_processing import ensemble_predictions
from biapy.engine.metrics.matching import label_overlap, intersection_over_union
from biapy.utils.misc import to_numpy_format

# For each plane: axes of (b, z, y, x, c) that become (b, rows, cols, c), and the 3D axes ("z", "y", "x") of
# the rows and columns of its slices
PLANES = {
    "xy": ((0, 1, 2, 3, 4), ("y", "x")),
    "xz": ((0, 2, 1, 3, 4), ("z", "x")),
    "yz": ((0, 3, 1, 2, 4), ("z", "y")),
}
# Flow channels of a 2D model: the rows' and the columns' components
FLOWS_2D = ("Gv", "Gh")
FLOWS_3D = {"z": "Gz", "y": "Gv", "x": "Gh"}


def anisotropy(cfg: CN) -> float:
    """Z/XY voxel size ratio of ``TEST.MODEL_2D_ON_3D``."""
    a = cfg.TEST.MODEL_2D_ON_3D.ANISOTROPY
    if a > 0:
        return float(a)
    res = list(cfg.DATA.TEST.RESOLUTION)
    return float(res[0]) / float(res[1]) if len(res) == 3 else 1.0


def _to_3d(v, first=None):
    """Per-axis (y, x) value into (z, y, x): z takes ``first``, or the y value if not given."""
    v = list(v)
    return [v[0] if first is None else first] + v if len(v) == 2 else v


def test_cfg_3d(cfg: CN) -> CN:
    """
    3D configuration the test phase runs with when ``TEST.MODEL_2D_ON_3D.ENABLE`` is set.

    The patch keeps the 2D one in (y, x). In z it is 1 slice with only "xy", and with "xz"/"yz" the slices that,
    resized by the anisotropy, fill the patch's y size.
    """
    m = cfg.TEST.MODEL_2D_ON_3D
    c = cfg.clone()
    c.defrost()
    ortho = len(m.PLANES) > 1
    aniso = anisotropy(cfg)
    py = cfg.DATA.PATCH_SIZE[0]
    pz = max(1, int(py / aniso)) if ortho else 1
    c.PROBLEM.NDIM = "3D"
    c.DATA.PATCH_SIZE = (pz,) + tuple(cfg.DATA.PATCH_SIZE)
    c.DATA.TEST.OVERLAP = tuple(_to_3d(cfg.DATA.TEST.OVERLAP, None if ortho else 0))
    c.DATA.TEST.PADDING = tuple(
        _to_3d(cfg.DATA.TEST.PADDING, min(int(cfg.DATA.TEST.PADDING[0] / aniso), (pz - 1) // 2) if ortho else 0)
    )
    c.DATA.TEST.RESOLUTION = tuple([1] * (3 - len(cfg.DATA.TEST.RESOLUTION)) + list(cfg.DATA.TEST.RESOLUTION))
    c.DATA.REFLECT_TO_COMPLETE_SHAPE = True
    # Done by the 2D model on each slice
    c.TEST.AUGMENTATION = False
    c.TEST.FULL_IMG = False
    if c.TEST.EVAL_BORDER_CROP:
        c.TEST.EVAL_BORDER_CROP = _to_3d(c.TEST.EVAL_BORDER_CROP, 0)
    if len(c.PROBLEM.DETECTION.CENTRAL_POINT_DILATION) == 2:
        c.PROBLEM.DETECTION.CENTRAL_POINT_DILATION = _to_3d(c.PROBLEM.DETECTION.CENTRAL_POINT_DILATION)
    for k in ["DET_WATERSHED_FIRST_DILATION", "DET_WATERSHED_DONUTS_PATCH"]:
        v = c.TEST.POST_PROCESSING[k]
        if v and isinstance(v[0], (list, tuple)):
            c.TEST.POST_PROCESSING[k] = [_to_3d(x) for x in v]
        elif len(v) == 2:
            c.TEST.POST_PROCESSING[k] = _to_3d(v)
    c.TEST.POST_PROCESSING.INSTANCE_REFINEMENT.VALUES = [
        _to_3d(v) if isinstance(v, (list, tuple)) and len(v) == 2 else v
        for v in c.TEST.POST_PROCESSING.INSTANCE_REFINEMENT.VALUES
    ]
    if c.PROBLEM.TYPE == "SUPER_RESOLUTION":
        c.PROBLEM.SUPER_RESOLUTION.UPSCALING = (1,) + tuple(c.PROBLEM.SUPER_RESOLUTION.UPSCALING)
    inst = c.PROBLEM.INSTANCE_SEG
    if c.PROBLEM.TYPE == "INSTANCE_SEG" and ortho and "Gv" in inst.DATA_CHANNELS:
        # 'Gz' after 'Gh', as fuse_planes() puts it; the lists of one value per channel take the 'Gv' one
        gv, i = inst.DATA_CHANNELS.index("Gv"), inst.DATA_CHANNELS.index("Gh") + 1
        n = len([ch for ch in inst.DATA_CHANNELS if ch not in ("I", "We")])
        for k in ["DATA_CHANNELS", "DATA_CHANNELS_LOSSES", "DATA_CHANNEL_WEIGHTS"]:
            v = list(inst[k])
            if k == "DATA_CHANNELS" or len(v) == n:
                inst[k] = type(inst[k])(v[:i] + ["Gz" if k == "DATA_CHANNELS" else v[gv]] + v[i:])
    if m.INPUT == "stacked_2d_images":
        r = c.PATHS.RESULT_DIR
        r.PER_IMAGE, r.PER_IMAGE_BIN = r.AS_3D_STACK, r.AS_3D_STACK_BIN
        r.PER_IMAGE_INSTANCES, r.PER_IMAGE_POST_PROCESSING = r.AS_3D_STACK_INSTANCES, r.AS_3D_STACK_POST_PROCESSING
    c.freeze()
    return c


def to_plane_slices(x: NDArray, plane: str) -> NDArray:
    """``(b, z, y, x, c)`` into the 2D slices of ``plane``: ``(n, rows, cols, c)``."""
    x = x.transpose(PLANES[plane][0])
    return x.reshape((-1,) + x.shape[2:])


def from_plane_slices(p: NDArray, plane: str, shape: Sequence[int]) -> NDArray:
    """Inverse of :func:`to_plane_slices`, for a prediction ``p`` of a ``(b, z, y, x, c)`` volume of ``shape``."""
    perm = PLANES[plane][0]
    p = p.reshape(tuple(shape[i] for i in perm[:2]) + p.shape[1:])
    return p.transpose(np.argsort(perm[:4]).tolist() + [4])


def _resize_rows(x: NDArray, rows: int) -> NDArray:
    """Linear resize of the rows of ``(n, rows, cols, c)`` slices."""
    if x.shape[1] == rows:
        return x
    t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).permute(0, 3, 1, 2)
    t = torch.nn.functional.interpolate(t, size=(rows, x.shape[2]), mode="bilinear", align_corners=False)
    return t.permute(0, 2, 3, 1).numpy()


def fuse_planes(preds: Dict[str, NDArray], names: List[str], mode: str) -> NDArray:
    """
    Combine the predictions of several planes, ``{plane: (b, z, y, x, c)}``, channel by channel.

    ``names`` are the output channel names of the 2D model ('Gv'/'Gh' are the flows). Each plane's flows are
    the components along its rows and columns: they are averaged per 3D axis and 'Gz' is inserted after 'Gh'.
    The rest of the channels are combined with ``mode`` ("mean", "median" or "max").
    """
    first = next(iter(preds.values()))
    flows = [names.index(c) for c in FLOWS_2D] if all(c in names for c in FLOWS_2D) else []
    reduce = {"mean": np.mean, "median": np.median, "max": np.max}[mode]
    out = reduce(np.stack(list(preds.values())), axis=0).astype(first.dtype)
    if flows:
        comps: Dict[str, List[NDArray]] = {"z": [], "y": [], "x": []}
        for plane, p in preds.items():
            for axis, i in zip(PLANES[plane][1], flows):
                comps[axis].append(p[..., i])
        for axis, i in (("y", flows[0]), ("x", flows[1])):
            out[..., i] = np.mean(comps[axis], axis=0)
        if comps["z"]:
            gz = np.mean(comps["z"], axis=0)[..., None]
            out = np.concatenate([out[..., : flows[1] + 1], gz, out[..., flows[1] + 1 :]], axis=-1)
    return out


def stitch_slices(labels: NDArray, threshold: float) -> NDArray:
    """
    Link the 2D instances of consecutive z slices of ``labels`` (``(z, y, x)``, ids unique per slice).

    Each instance takes the id of the one of the previous slice it overlaps the most, if their IoU is at least
    ``threshold`` and that one was not taken by another instance with a higher IoU. As Cellpose's ``stitch3D``.
    """
    labels = labels.astype(np.uint32, copy=True)
    next_id = int(labels[0].max()) + 1
    for z in range(1, labels.shape[0]):
        prev, cur = labels[z - 1], labels[z]
        ids = np.unique(cur)
        ids = ids[ids > 0]
        new = np.zeros_like(cur)
        if ids.size == 0:
            labels[z] = new
            continue
        # Sequential ids so the overlap matrix stays small
        seq = np.zeros(int(ids.max()) + 1, dtype=np.uint32)
        seq[ids] = np.arange(1, ids.size + 1)
        p_ids = np.unique(prev)
        p_ids = p_ids[p_ids > 0]
        p_seq = np.zeros(int(prev.max()) + 1, dtype=np.uint32)
        p_seq[p_ids] = np.arange(1, p_ids.size + 1)
        iou = intersection_over_union(label_overlap(seq[cur], p_seq[prev], check=False))[1:, 1:]
        mapping = np.zeros(ids.size + 1, dtype=np.uint32)
        if p_ids.size:
            taken = set()
            for i in np.argsort(-iou.max(1)):
                j = int(np.argmax(iou[i]))
                if iou[i, j] >= threshold and j not in taken:
                    mapping[i + 1] = p_ids[j]
                    taken.add(j)
        for i in range(1, ids.size + 1):
            if mapping[i] == 0:
                mapping[i] = next_id
                next_id += 1
        labels[z] = mapping[seq[cur]]
    return labels


class Model2DOn3DMixin:
    """
    ``TEST.MODEL_2D_ON_3D`` for :class:`biapy.engine.base_workflow.Base_Workflow`.

    The attributes that depend on the dimensions (configuration, axes, resolution, channels, metrics...) are kept
    in two views, "2d" (the model's) and "3d" (the test data's), switched with :meth:`_m2d3d_view`.
    """

    def _m2d3d_build_views(self):
        """Create the "3d" view from the current ("2d") attributes."""
        before = dict(self.__dict__)
        self.cfg = test_cfg_3d(self.cfg)
        self.dims = 3
        self.axes_order, self.axes_order_back = (0, 4, 1, 2, 3), (0, 2, 3, 4, 1)
        self._default_test_resolution = list(self.cfg.DATA.TEST.RESOLUTION)
        self.resolution = list(self._default_test_resolution)
        # Defined again, from scratch, by the calls below
        for k in [
            "model_output_channels", "model_output_channel_info", "head_activations", "train_metrics",
            "train_metric_best", "train_metric_names", "test_metrics", "test_metric_best", "test_metric_names",
        ]:
            setattr(self, k, [])
        self.separated_class_channel, self.gt_channels_expected, self.loss = None, -1, None
        self.define_activations_and_channels()
        self.define_metrics()
        # The training ones describe the training done, in 2D
        for k in ["train_metrics", "train_metric_names", "train_metric_best"]:
            setattr(self, k, before[k])
        # Every attribute those calls replaced belongs to the view
        changed = [k for k, v in self.__dict__.items() if k not in before or before[k] is not v]
        self._m2d3d_views = {"2d": {k: before.get(k) for k in changed}, "3d": {k: getattr(self, k) for k in changed}}
        for k, v in self._m2d3d_views["2d"].items():
            setattr(self, k, v)
        self._m2d3d_current = "2d"
        cfg2d = self.cfg
        self._m2d3d_names = (
            [n for _, n in instance_channel_names(
                cfg2d.PROBLEM.INSTANCE_SEG.DATA_CHANNELS, cfg2d.PROBLEM.INSTANCE_SEG.DATA_CHANNELS_EXTRA_OPTS[0], 2
            )]
            if cfg2d.PROBLEM.TYPE == "INSTANCE_SEG"
            else []
        )

    @contextmanager
    def _m2d3d_view(self, name: str):
        """Switch to the "2d" or "3d" view (see the class) while in the context."""
        previous = self._m2d3d_current
        for k, v in self._m2d3d_views[name].items():
            setattr(self, k, v)
        self._m2d3d_current = name
        try:
            yield
        finally:
            for k, v in self._m2d3d_views[previous].items():
                setattr(self, k, v)
            self._m2d3d_current = previous

    def _m2d3d_active(self) -> bool:
        """Whether the "3d" view is in use."""
        return getattr(self, "_m2d3d_current", None) == "3d"

    def _m2d3d_decode(self) -> str:
        """``TEST.MODEL_2D_ON_3D.DECODE`` with "auto" resolved (see its description in the configuration)."""
        d = self.cfg.TEST.MODEL_2D_ON_3D.DECODE
        if d != "auto":
            return d
        ch = list(self.cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS)
        return "per_slice" if ("Gv" in ch and "Gz" not in ch) or "H" in ch or "V" in ch else "3d"

    def _m2d3d_predict_slices(self, x: NDArray, step=None) -> NDArray:
        """
        Prediction of the 2D model (with its test-time augmentation, if any) of ``(n, y, x, c)`` slices, without its
        activations. ``step`` gets the number of slices of each batch predicted. All-zero slices (padding) are predicted
        once.
        """
        empty = ~x.reshape(len(x), -1).any(axis=1)
        if empty.sum() > 1:
            idx = np.append(np.flatnonzero(~empty), np.flatnonzero(empty)[0])
            p = self._m2d3d_predict_slices(x[idx], step)
            if step:
                step(int(empty.sum()) - 1)
            out = np.empty((len(x),) + p.shape[1:], dtype=p.dtype)
            out[~empty], out[empty] = p[:-1], p[-1]
            return out
        bs = self.cfg.TRAIN.BATCH_SIZE
        out = []
        for i in range(0, x.shape[0], bs):
            if self.cfg.TEST.AUGMENTATION:
                preds = [
                    ensemble_predictions(
                        s,
                        pred_func=partial(self.model_call_func, apply_act=False),
                        axes_order_back=self.axes_order_back,
                        axes_order=self.axes_order,
                        device=self.test_device,
                        ndim=2,
                        batch_size_value=bs,
                        mode=self.cfg.TEST.AUGMENTATION_MODE,
                        tta_spec=getattr(self, "tta_spec", None),
                        group=self.cfg.TEST.AUGMENTATION_GROUP,
                        verbose=self._log_tta_once(),
                    )
                    for s in x[i : i + bs]
                ]
            else:
                preds = [self.model_call_func(x[i : i + bs], apply_act=False)]
            for p in preds:
                if isinstance(p, dict):
                    p = torch.cat((p["pred"], p["class"]), dim=1) if "class" in p else p["pred"]
                out.append(to_numpy_format(p, self.axes_order_back))
            if step:
                step(len(x[i : i + bs]))
        return np.concatenate(out)

    def _m2d3d_model_call(self, in_img) -> torch.Tensor:
        """Prediction of a ``(b, z, y, x, c)`` batch with the 2D model, plane by plane (see the module)."""
        x = in_img.cpu().numpy() if isinstance(in_img, torch.Tensor) else np.asarray(in_img)
        m = self.cfg.TEST.MODEL_2D_ON_3D
        aniso = anisotropy(self.cfg)
        rows = self.cfg.DATA.PATCH_SIZE[1]
        pad_mode = "constant" if self.padding_type == "zeros" else "reflect"
        preds = {}
        # Progress per slice: one step of predict_batches_in_test can be the whole volume
        k, steps = getattr(self, "_test_step", (0, 1))
        total, done = sum(x.shape[0] * x.shape[PLANES[p][0][1]] for p in m.PLANES), 0

        def step(n):
            nonlocal done
            done += n
            if self.test_progress:
                self.test_progress(k * total + done, steps * total)

        with self._m2d3d_view("2d"):
            for plane in m.PLANES:
                s = to_plane_slices(x, plane)
                if plane != "xy":
                    z = s.shape[1]
                    s = _resize_rows(s, max(1, int(round(z * aniso))))
                    zr = s.shape[1]
                    s = np.pad(s, ((0, 0), (0, max(0, rows - zr)), (0, 0), (0, 0)), mode=pad_mode)
                p = self._m2d3d_predict_slices(s, step)
                if plane != "xy":
                    p = _resize_rows(p[:, :zr], z)
                preds[plane] = from_plane_slices(p, plane, x.shape)
        fusion = "mean" if m.FUSION == "auto" else m.FUSION
        pred = fuse_planes(preds, self._m2d3d_names, fusion) if len(preds) > 1 else preds["xy"]
        # Planes fused before the activations, as Cellpose
        pred = torch.from_numpy(np.ascontiguousarray(pred)).permute(0, 4, 1, 2, 3).to(self.test_device)
        return self.apply_model_activations(pred)

    def _m2d3d_stacked_test_data(self, test_path: str, test_mask_path: str):
        """The 2D test images (and their ground truth), sorted by name, as one in-memory 3D image."""
        files = list_data_files(test_path)[0]
        img = np.stack([read_img_as_ndarray(os.path.join(test_path, f)) for f in files])
        gt = None
        if test_mask_path:
            gt = np.stack([
                read_img_as_ndarray(os.path.join(test_mask_path, f)) for f in list_data_files(test_mask_path)[0]
            ])
        X, Y, _ = prepare_in_memory_test_data(img, gt, is_3d=True, filename="3D_stack.tif")
        return X, Y, files
