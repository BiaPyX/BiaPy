"""
This module provides utility functions for managing and preparing BioImage Model Zoo (BMZ) models within the BiaPy framework.

It includes functionalities for:

- Retrieving and parsing BMZ model information (`get_bmz_model_info`).
- Creating necessary environment files for model deployment (`create_environment_file_for_model`).
- Generating visual covers for models based on input/output examples (`create_model_cover`).
- Generating comprehensive documentation files for exported models (`create_model_doc`).
- Exporting Cellpose-like models with the zoo's 'cellpose_flow_dynamics' post-processing (`cellpose_export_kwargs`,
  `cellpose_labels`, `cellpose_head_reorder`).
"""
import os
import re
import copy
import biapy
import yaml
import torch
import numpy as np
from typing import Any, Dict, List, Optional, Tuple
from packaging.version import Version
from skimage.transform import resize
from numpy.typing import NDArray
from tempfile import mkdtemp
from pathlib import Path

from bioimageio.spec.model.v0_4 import ModelDescr as ModelDescr_v0_4
from bioimageio.spec.model.v0_5 import ModelDescr as ModelDescr_v0_5
from bioimageio.spec.common import FileSource, Sha256
from bioimageio.spec.model.v0_5 import (
    ArchitectureFromFileDescr,
    FileDescr,
    ArchitectureFromLibraryDescr,
)
from bioimageio.spec.utils import download, load_array

from biapy.data.data_manipulation import imwrite, reduce_dtype, extract_patch_within_image
from biapy.data.dataset import PatchCoords
from biapy.data.data_3D_manipulation import extract_patch_from_efficient_file
from biapy.models import BMZ_CELLPOSE_CHANNELS, BMZ_CELLPOSE_POSTPROCESSING

def download_to_local_path(source, sha256=None, suffix=""):
    """
    Download a file from a given source and return the local path to the downloaded file. 
    The file is saved, with its original name, in a temporary folder.

    Parameters
    ----------
    source : str
        The source URL or path to download the file from.

    sha256 : str, optional
        The expected SHA256 hash of the file to verify its integrity after downloading. If not provided, no verification is performed.

    suffix : str, optional
        The suffix to use for the temporary file (e.g., ".zip", ".onnx"). This can help with identifying the file type and ensuring proper handling.

    Returns
    -------
    local_path : str
        The local path to the downloaded file.
    """

    r = download(source, sha256=sha256)  # returns a BytesReader
    # Original name (e.g. "model.py"), as it is the one a package re-exported with this file gets
    name = getattr(r, "original_file_name", "") or "file" + (getattr(r, "suffix", "") or suffix)
    path = Path(mkdtemp()) / name
    path.write_bytes(r.read())
    return path
    
def get_bmz_model_info(
    model: ModelDescr_v0_4 | ModelDescr_v0_5, spec_version: Version = Version("0.4.0")
) -> Tuple[FileSource, Sha256 | None, ArchitectureFromFileDescr | ArchitectureFromLibraryDescr]:
    """
    Gather model info depending on its spec version. Currently supports ``v0_4`` and ``v0_5`` spec model.

    Parameters
    ----------
    model : ModelDescr
        BMZ model RDF that contains all the information of the model.

    spec_version : str
        Version of model's specs.

    Returns
    -------
    model_instance : Torch model
        Torch model.
    """
    assert (
        model.weights.pytorch_state_dict
    ), "Seems that the original BMZ model has no pytorch_state_dict object. Aborting"

    if spec_version > Version("0.5.0"):
        arch = model.weights.pytorch_state_dict.architecture
        if isinstance(arch, ArchitectureFromFileDescr):
            arch_file_path = download_to_local_path(arch.source, sha256=arch.sha256)
            arch_file_sha256 = arch.sha256
            arch_name = arch.callable
            arch_kwargs = arch.kwargs

            pytorch_architecture = ArchitectureFromFileDescr(
                source=arch_file_path,  # type: ignore
                sha256=arch_file_sha256,
                callable=arch_name,
                kwargs=arch_kwargs,
            )
        else:
            # For a model architecture that is published in a Python package
            # Make sure to include the Python library referenced in `import_from` in the weights entry's `dependencies`
            pytorch_architecture = ArchitectureFromLibraryDescr(
                callable=arch.callable,
                kwargs=arch.kwargs,
                import_from=arch.import_from,
            )
        state_dict_source = model.weights.pytorch_state_dict.source
        state_dict_sha256 = model.weights.pytorch_state_dict.sha256
    else:  # v0_4
        arch_file_sha256 = model.weights.pytorch_state_dict.architecture_sha256
        arch_file_path = download_to_local_path(
            model.weights.pytorch_state_dict.architecture.source_file, 
            sha256=arch_file_sha256
        )
        arch_name = model.weights.pytorch_state_dict.architecture.callable_name
        pytorch_architecture = ArchitectureFromFileDescr(
            source=arch_file_path,  # type: ignore
            sha256=arch_file_sha256,
            callable=arch_name,
            kwargs=model.weights.pytorch_state_dict.kwargs,
        )
        state_dict_source = model.weights.pytorch_state_dict.source
        state_dict_sha256 = model.weights.pytorch_state_dict.sha256

    return state_dict_source, state_dict_sha256, pytorch_architecture


def create_environment_file_for_model(building_dir, timm: bool = True, cellpose: bool = False):
    """
    Create a conda environment file (environment.yaml) with the dependencies of an exported model besides PyTorch.

    Parameters
    ----------
    building_dir : str
        Directory to save the environment.yaml file.

    timm : bool, optional
        Add timm, imported by some architectures.

    cellpose : bool, optional
        Add cellpose, needed by the 'cellpose_flow_dynamics' post-processing.

    Returns
    -------
    env_file : str
        Path to the environment.yaml file created.
    """
    pip = (["timm==1.0.14"] if timm else []) + ([CELLPOSE_PIP_REQUIREMENT] if cellpose else [])
    env = dict(
        name="biapy",
        dependencies=[
            "python>=3.11",
            "pip",
            {"pip": pip},
        ],
    )

    os.makedirs(building_dir, exist_ok=True)
    env_file = os.path.join(building_dir, "environment.yaml")
    with open(env_file, "w", encoding="utf8") as outfile:
        yaml.dump(env, outfile, default_flow_style=False)

    return env_file


CELLPOSE_PIP_REQUIREMENT = "cellpose==4.2.1.1"


def bmz_output_codes(cfg) -> List[str]:
    """BiaPy channel codes of the output of an instance segmentation model (``DATA_CHANNELS`` without 'I'/'We')."""
    return [c for c in cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS if c not in ["I", "We"]]


def bmz_output_channel_names(cfg, n: int) -> List[str]:
    """Output channel names of a BMZ export: BiaPy's channel codes in instance segmentation, else 'channel<i>'."""
    if cfg.PROBLEM.TYPE == "INSTANCE_SEG":
        codes = bmz_output_codes(cfg)
        if len(codes) == n and len(set(codes)) == n:
            return codes
    return [f"channel{i}" for i in range(n)]


def cellpose_min_size(cfg) -> int:
    """
    Cellpose's ``min_size`` equivalent to BiaPy's post-processing: the 'npixels' filter of
    ``TEST.POST_PROCESSING.MEASURE_PROPERTIES.REMOVE_BY_PROPERTIES``, 0 if there is none.
    """
    mp = cfg.TEST.POST_PROCESSING.MEASURE_PROPERTIES
    if not (mp.ENABLE and mp.REMOVE_BY_PROPERTIES.ENABLE):
        return 0
    rbp = mp.REMOVE_BY_PROPERTIES
    for props, values, signs in zip(rbp.PROPS, rbp.VALUES, rbp.SIGNS):
        if list(props) == ["npixels"] and signs[0] in ["lt", "le"]:
            return int(values[0]) + (1 if signs[0] == "le" else 0)
    return 0


def cellpose_export_kwargs(cfg, model_output_channels: List[int]) -> Optional[Dict]:
    """
    Kwargs of the 'cellpose_flow_dynamics' post-processing to export a model trained in BiaPy with.

    Parameters
    ----------
    cfg : YACS configuration
        Configuration of the model.

    model_output_channels : list of int
        Channels of each output head of the model.

    Returns
    -------
    kwargs : dict or None
        Kwargs, or ``None`` if the model is not a 2D instance segmentation one that predicts Cellpose's flows and
        foreground ('Gv', 'Gh', 'F') in one head.
    """
    if cfg.PROBLEM.TYPE != "INSTANCE_SEG" or cfg.PROBLEM.NDIM != "2D":
        return None
    inst = cfg.PROBLEM.INSTANCE_SEG
    if sorted(bmz_output_codes(cfg)) != sorted(BMZ_CELLPOSE_CHANNELS) or list(model_output_channels) != [3]:
        return None
    if inst.DATA_CHANNELS_EXTRA_OPTS[0].get("Gv", {}).get("gradient_type", "cellpose") != "cellpose":
        return None
    return dict(
        cellprob_threshold=float(inst.CELLPOSE.FG_THRESH),
        flow_threshold=float(inst.CELLPOSE.FLOW_THRESHOLD),
        do_3D=False,
        min_size=cellpose_min_size(cfg),
        output_dtype="uint32",
    )


def cellpose_labels(raw: NDArray, kwargs: Any) -> NDArray:
    """
    Instances of raw Cellpose maps as the 'cellpose_flow_dynamics' post-processing creates them, using BiaPy's decoding
    and post-processing.

    Parameters
    ----------
    raw : 4D Numpy array
        Raw maps ``(b, 3, y, x)``: 'Gv', 'Gh' and 'F'.

    kwargs : dict or CellposeFlowDynamicsKwargs
        Kwargs of the post-processing.

    Returns
    -------
    labels : 4D Numpy array
        float32 instances ``(b, 1, y, x)``, 0 = background.
    """
    from biapy.data.post_processing.gradient_tracking import cellpose_flows_to_instances, renumber_by_first_appearance
    from biapy.data.post_processing.post_processing import apply_label_refinement

    kw = kwargs if isinstance(kwargs, dict) else kwargs.model_dump()
    min_size = int(kw.get("min_size", 15))
    # As the Cellpose templates: INSTANCE_REFINEMENT ['remove_small_objects', 'fill_holes'] and then
    # REMOVE_BY_PROPERTIES npixels < min_size
    operations, values = ["fill_holes"], ["none"]
    if min_size > 1:
        operations = ["remove_small_objects", "fill_holes", "remove_small_objects"]
        values = [min_size - 1, "none", min_size - 1]
    labels = []
    for r in raw:
        lbl = cellpose_flows_to_instances(
            r.transpose(1, 2, 0),
            BMZ_CELLPOSE_CHANNELS,
            fg_channel="F",
            fg_thresh=float(kw.get("cellprob_threshold", 0.0)),
            flow_threshold=float(kw.get("flow_threshold", 0.4)),
        )
        lbl = apply_label_refinement(lbl[None], False, operations, values)[0]
        labels.append(renumber_by_first_appearance(lbl) if min_size > 0 else lbl)  # as Cellpose numbers them
    return np.stack(labels)[:, None].astype(np.float32)


def cellpose_head_reorder(
    model: torch.nn.Module, state_dict: Dict, codes: List[str], x: torch.Tensor
) -> Optional[Tuple[List[str], List[int]]]:
    """
    Reorder the output channels of a model from ``codes`` to 'Gv', 'Gh', 'F', the order 'cellpose_flow_dynamics'
    reads, by permuting the rows of the last layer of its head.

    Parameters
    ----------
    model : torch.nn.Module
        Model, with ``state_dict`` loaded.

    state_dict : dict
        Weights of the model.

    codes : list of str
        Current order of the output channels.

    x : torch.Tensor
        Normalized input, to check that the permuted model gives the output reordered.

    Returns
    -------
    reorder : tuple or None
        ``(keys, perm)``: parameters of ``state_dict`` to permute and the permutation of their first axis. ``None`` if
        the model can not be reordered that way.
    """
    perm = [codes.index(c) for c in BMZ_CELLPOSE_CHANNELS]
    weights = [
        k for k, v in state_dict.items()
        if re.search(r"(^|\.)heads\.0\.(.*\.)?weight$", k) and v.ndim >= 1 and v.shape[0] == len(perm)
    ]
    if not weights:
        return None
    keys = [weights[-1]]
    if weights[-1][: -len("weight")] + "bias" in state_dict:
        keys.append(weights[-1][: -len("weight")] + "bias")

    permuted = copy.deepcopy(model).eval()
    permuted.load_state_dict({**state_dict, **{k: state_dict[k][perm] for k in keys}})
    was_training = model.training
    model.eval()
    with torch.no_grad():
        a, b = model(x), permuted(x)
    model.train(was_training)
    a = a["pred"] if isinstance(a, dict) else a
    b = b["pred"] if isinstance(b, dict) else b
    if a.shape != b.shape or not torch.allclose(b, a[:, perm], rtol=1e-4, atol=1e-5):
        return None
    return keys, perm


def trained_model_test_outputs(workflow, inputs: List, outputs: List, building_dir: str) -> List:
    """
    Replace the test tensor of ``outputs`` with the prediction of the current (trained) model over the test input of
    ``inputs``. Used when the original BMZ description of a model is reused but its weights were trained afterwards
    (fine-tuning).

    Parameters
    ----------
    workflow : Base_Workflow
        Workflow with the trained model.

    inputs : list of InputTensorDescr
        Input descriptions of the model to export.

    outputs : list of OutputTensorDescr
        Output descriptions of the model to export.

    building_dir : str
        Directory where the new test output is saved.

    Returns
    -------
    outputs : list of OutputTensorDescr
        ``outputs`` with the new test tensor.
    """
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError(
            "Exporting a trained BMZ model reusing its original description is only supported for models with "
            "one input and one output"
        )
    torch_axes = ["batch", "channel"] + (["z", "y", "x"] if workflow.cfg.PROBLEM.NDIM == "3D" else ["y", "x"])

    # Original test input in Torch axes order, adding the batch/channel axes if it has none
    img = load_array(inputs[0].test_tensor)
    in_axes = [str(a.id) for a in inputs[0].axes]
    for axis in torch_axes:
        if axis not in in_axes:
            img = np.expand_dims(img, -1)
            in_axes.append(axis)
    img = img.transpose([in_axes.index(a) for a in torch_axes])

    # Prediction in the axes order of the output, without the axes it does not have
    pred = workflow.predict_bmz_sample(img)
    # With 'cellpose_flow_dynamics' the output is the instances of the raw maps (Gv, Gh, F)
    for step in getattr(outputs[0], "postprocessing", None) or []:
        if getattr(step, "id", None) == BMZ_CELLPOSE_POSTPROCESSING:
            pred = cellpose_labels(pred, step.kwargs)
    out_axes = [str(a.id) for a in outputs[0].axes]
    pred = pred.squeeze(tuple(i for i, a in enumerate(torch_axes) if a not in out_axes))
    kept_axes = [a for a in torch_axes if a in out_axes]
    pred = pred.transpose([kept_axes.index(a) for a in out_axes])

    original_shape = load_array(outputs[0].test_tensor).shape
    if pred.shape != original_shape:
        raise ValueError(
            f"The prediction of the original BMZ test input has shape {pred.shape} but the original test output "
            f"{original_shape}, so the test output of the trained model can not be created"
        )
    test_output_path = os.path.join(building_dir, "test-output.npy")
    os.makedirs(building_dir, exist_ok=True)
    np.save(test_output_path, pred)
    return [outputs[0].model_copy(update={"test_tensor": FileDescr(source=Path(test_output_path))})]


def extract_BMZ_sample_and_cover(
    img: Any, 
    img_gt: Any, 
    patch_size=[256,256,1], 
    is_3d=False, 
    input_axis_order: str = "ZYXC"
) -> Tuple[NDArray, NDArray, NDArray]:
    """
    Extract a sample patch from the input image and its corresponding img_gt.

    Parameters
    ----------
    img : Any
        The input image from which to extract the patch.

    img_gt : Any
        The img_gt corresponding to the input image.

    patch_size : list, optional
        The size of the patch to extract (default is [256,256,1]).

    is_3d : bool, optional
        Whether the input is 3D (default is False).

    input_axis_order : str, optional
        The axis order for the input data (default is "ZYXC").

    Returns
    -------
    rimg : NDArray
        The extracted image patch. Shape will be (H, W, C) for 2D or (D, H, W, C) for 3D.

    cover_raw : NDArray
        The raw image cover (2D slice). Shape will be (H, W, C).

    cover_gt : NDArray
        The ground truth img_gt cover (2D slice). Shape will be (H, W, C).
    """
    cover_raw = None
    cover_gt = img_gt if not isinstance(img_gt, int) else None
    mask_available = img_gt is not None and isinstance(img_gt, np.ndarray)
    dims = 2 if not is_3d else 3
    scale = [1,] * dims
    if mask_available:
        # Probably in SR workflow
        if img.shape[:-1] != img_gt.shape[:-1]:
            ref_img = img
            scale = [x//y for x,y in zip(img_gt.shape[:-1], img.shape[:-1])]
        else:
            ref_img = img_gt
    else:
        ref_img = img
    if isinstance(ref_img, np.ndarray):    
        if dims == 2:
            H, W, C = ref_img.shape
            ph, pw = patch_size[0], patch_size[1]
            coords = np.argwhere(ref_img > 0)
            if len(coords) == 0:
                # Entire ref_img empty -> fall back to image center
                y_center, x_center = H // 2, W // 2
            else:
                ymin, xmin, _ = coords.min(axis=0)
                ymax, xmax, _ = coords.max(axis=0)
                y_center = (ymin + ymax) // 2
                x_center = (xmin + xmax) // 2

            y_start = max(0, min(H - ph, y_center - ph // 2))
            x_start = max(0, min(W - pw, x_center - pw // 2))
        elif dims == 3:
            D, H, W, C = ref_img.shape
            pd, ph, pw = patch_size[0], patch_size[1], patch_size[2]

            slice_counts = [np.count_nonzero(ref_img[z]) for z in range(D)]
            best_slice = np.argmax(slice_counts)
            m2d = ref_img[best_slice]
            if slice_counts[best_slice] == 0:
                # Entire ref_img empty -> fall back to volume center
                y_center, x_center = H // 2, W // 2
            else:
                coords = np.argwhere(m2d > 0)
                ymin, xmin, _ = coords.min(axis=0)
                ymax, xmax, _ = coords.max(axis=0)
                y_center = (ymin + ymax) // 2
                x_center = (xmin + xmax) // 2
                
            # Depth placement centered around best_slice, bounded
            half_pd = pd // 2
            z_end = min(D, best_slice + half_pd)
            z_center = z_end - half_pd
            z_start = z_center - half_pd  # works for even/odd since half_pd is floor
            z_start = max(0, min(D - pd, z_start))

            # In-plane placement, bounded
            y_start = max(0, min(H - ph, y_center - ph // 2))
            x_start = max(0, min(W - pw, x_center - pw // 2))

        # Ensure a patch size
        patch = PatchCoords(
            z_start=z_start if is_3d else None,
            z_end=z_start+patch_size[0] if is_3d else None,
            y_start=y_start,
            y_end=y_start+patch_size[-3],
            x_start=x_start,
            x_end=x_start+patch_size[-2],
        )
        rimg = extract_patch_within_image(
            img, patch, is_3d=True if is_3d else False
        )
        if mask_available:
            patch = PatchCoords(
                z_start=z_start*scale[0] if is_3d else None,
                z_end=z_start*scale[0]+patch_size[0]*scale[0] if is_3d else None,
                y_start=y_start*scale[-2],
                y_end=y_start*scale[-2]+patch_size[-3]*scale[-2],
                x_start=x_start*scale[-1],
                x_end=x_start*scale[-1]+patch_size[-2]*scale[-1],
            )
            rimg_gt = extract_patch_within_image(
                img_gt, patch, is_3d=True if is_3d else False
            )
        if is_3d:
            cover_raw = rimg[best_slice-z_start].copy()
            if mask_available:
                cover_gt = rimg_gt[best_slice-z_start].copy()
        else:
            cover_raw = rimg.copy()
            if mask_available:
                cover_gt = rimg_gt.copy()
    else:
        # TODO: take a patch ensuring that it contains img_gt
        patch = PatchCoords(
            z_start=0 if is_3d else None,
            z_end=0+patch_size[0] if is_3d else None,
            y_start=0,
            y_end=0+patch_size[-3],
            x_start=0,
            x_end=0+patch_size[-2],
        )
        rimg = extract_patch_from_efficient_file(
            img, patch, data_axes_order=input_axis_order,
        )
        if mask_available:
            patch = PatchCoords(
                z_start=0 if is_3d else None,
                z_end=0+patch_size[0]*scale[0] if is_3d else None,
                y_start=0,
                y_end=0+patch_size[-3]*scale[-2],
                x_start=0,
                x_end=0+patch_size[-2]*scale[-1],
            )
            rimg_gt = extract_patch_from_efficient_file(
                img_gt, patch, data_axes_order=input_axis_order,
            )   
        if is_3d:
            cover_raw = rimg[rimg.shape[0] // 2].copy()
            if mask_available:
                cover_gt = rimg_gt[rimg_gt.shape[0] // 2].copy()
        else:
            cover_raw = rimg.copy()
            if mask_available:
                cover_gt = rimg_gt.copy()

    rimg = rimg.astype(np.float32)
    if (dims == 2 and rimg.ndim == 2) or (dims == 3 and rimg.ndim == 3):
        rimg = np.expand_dims(rimg, -1)

    return rimg, cover_raw, cover_gt

# Meaning of BiaPy's instance channel codes, for the cover labels
BIAPY_CHANNEL_DESCRIPTIONS = {
    "F": "foreground",
    "B": "background",
    "P": "central part",
    "C": "contour",
    "H": "horizontal distance",
    "V": "vertical distance",
    "Z": "depth distance",
    "Db": "distance to boundary",
    "Dc": "distance to center",
    "Dn": "distance to neighbor",
    "D": "signed distance",
    "T": "touching area",
    "Gv": "vertical flow",
    "Gh": "horizontal flow",
    "Gz": "depth flow",
    "F_pre": "presynaptic sites",
    "F_post": "postsynaptic sites",
}


def _channel_to_uint8(x: NDArray) -> NDArray:
    """One channel to uint8 for display: [0, 1] or [min, max] to [0, 255], zero at mid-gray if it is signed."""
    x = x.astype(np.float32)
    if x.min() < 0:
        return np.clip(127.5 + 127.5 * x / max(float(np.abs(x).max()), 1e-8), 0, 255).astype(np.uint8)
    if x.max() <= 1:
        return (255 * x).astype(np.uint8)
    return np.clip(255 * (x - x.min()) / max(float(x.max() - x.min()), 1e-8), 0, 255).astype(np.uint8)


def _flows_to_rgb(gv: NDArray, gh: NDArray) -> NDArray:
    """Flows as an RGB image, as Cellpose's ``dx_to_circ``: the direction is the hue, the magnitude the brightness."""
    mag = np.sqrt(gv.astype(np.float32) ** 2 + gh.astype(np.float32) ** 2)
    lo, hi = np.percentile(mag, 1), np.percentile(mag, 99)
    mag = 255 * np.clip((mag - lo) / (hi - lo), 0, 1) / 2 if hi - lo > 1e-3 else np.zeros_like(mag)
    angles = np.arctan2(gh, gv) + np.pi
    return np.stack(
        [np.clip(mag * (np.cos(angles + k * 2 * np.pi / 3) + 1), 0, 255) for k in range(3)], axis=-1
    ).astype(np.uint8)


def _add_labels(panels: NDArray, labels: list, patch_size: int) -> NDArray:
    """Write ``labels`` in a strip under each ``patch_size``-wide panel of an RGB image."""
    from PIL import Image, ImageDraw, ImageFont

    strip = max(24, patch_size // 9)
    try:
        font = ImageFont.load_default(size=int(strip * 0.6))
    except TypeError:  # Pillow < 10.1
        font = ImageFont.load_default()
    out = Image.new("RGB", (panels.shape[1], panels.shape[0] + strip), (255, 255, 255))
    out.paste(Image.fromarray(panels), (0, 0))
    draw = ImageDraw.Draw(out)
    for i, label in enumerate(labels):
        x0, x1 = i * patch_size, (i + 1) * patch_size
        w = draw.textlength(label, font=font)
        draw.text(((x0 + x1 - w) / 2, panels.shape[0] + strip * 0.15), label, fill=(0, 0, 0), font=font)
    return np.array(out)


def create_model_cover(
    img, img_gt, out_path, patch_size=256, is_3d=False, workflow="semantic-segmentation", channel_names=None
):
    """
    Create a cover based on the files that will be read from ``file_pointers``.

    Parameters
    ----------
    img : NDArray
        Input image. E.g. ``(z, y, x, channels)`` for 3D or ``(y, x, channels)`` for 2D.

    img_gt : NDArray
        Ground truth image. E.g. ``(z, y, x, channels)`` for 3D or ``(y, x, channels)`` for 2D.

    out_path : str
        Directory to save the cover.

    patch_size : int, optional
        Size of the image to create.

    is_3d : bool, optional
        Whether if the images to load are 3D or not.

    workflow : str, optional
        Workflow to create the cover to. Options are: [``"semantic-segmentation"``, ``"instance-segmentation"``,
        ``"detection"``, ``"denoising"``, ``"super-resolution"``, ``"self-supervised"``, ``"classification"``,
        ``"image-to-image"``]

    channel_names : List[str], optional
        Names of the ``img_gt`` channels. With several channels each one is shown in its own panel and labeled (BiaPy
        channel codes are labeled with their meaning, e.g. "Gv: vertical flow").

    Returns
    -------
    cover_path : str
        Path to the cover.
    """
    assert workflow in [
        "semantic-segmentation",
        "instance-segmentation",
        "detection",
        "denoising",
        "super-resolution",
        "self-supervised",
        "classification",
        "image-to-image",
    ]
    # If 3D just take middle slice.
    if is_3d and img.ndim == 4:
        img = img[img.shape[0] // 2]
    if is_3d and isinstance(img_gt, np.ndarray) and img_gt.ndim == 4:
        img_gt = img_gt[img_gt.shape[0] // 2]

    # Convert to RGB
    if img.shape[-1] == 1:
        img = np.stack((img[..., 0],) * 3, axis=-1)
    elif img.shape[-1] == 2:
        img = np.concatenate((img, np.zeros(img.shape[:-1] + (1,), dtype=img.dtype)), axis=-1)
    elif img.shape[-1] > 3:
        img = img[..., :3]

    # Resize the images if neccesary
    if img.shape[:-1] != (patch_size, patch_size):
        img = resize(img, (patch_size, patch_size), order=1, clip=True, preserve_range=True, anti_aliasing=True)
    if isinstance(img_gt, np.ndarray) and img_gt.shape[:-1] != (patch_size, patch_size):
        order = 1 if workflow in ["super-resolution", "image-to-image", "denoising", "self-supervised"] else 0
        img_gt = resize(img_gt, (patch_size, patch_size), order=order, clip=True, preserve_range=True, anti_aliasing=True)

    # Normalization
    img = reduce_dtype(img, img.min(), img.max(), out_min=0, out_max=255, out_type="uint8")
    if workflow in ["super-resolution", "image-to-image", "denoising", "self-supervised"]:
        # Normalize img_gt, as in this workflow case it is also a raw image
        img_gt = reduce_dtype(img_gt, img_gt.min(), img_gt.max(), out_min=0, out_max=255, out_type="uint8")

    # Same procedure with the img_gt in those workflows where the target is also an image
    if workflow in ["super-resolution", "image-to-image", "denoising", "self-supervised"]:
        # Convert to RGB
        if img_gt.shape[-1] == 1:
            img_gt = np.stack((img_gt[..., 0],) * 3, axis=-1)
        elif img_gt.shape[-1] == 2:
            img_gt = np.stack((np.zeros(img_gt.shape, dtype=img_gt.dtype), img_gt), axis=-1)
        elif img_gt.shape[-1] > 3:
            img_gt = img_gt[..., :3]

        # Create cover with image and img_gt side-by-side
        out = np.ones((patch_size, patch_size * 2, 3), dtype=img.dtype)
        out[:, :patch_size] = img.copy()
        out[:, patch_size:] = img_gt.copy()
    elif workflow in ["classification"]:
        # In classification the img_gt is a class index, so just create a cover with the image
        out = img.copy()
    elif img_gt.shape[-1] > 1:
        # Image and each img_gt channel side-by-side; Cellpose flows (Gv, Gh) in a single panel colored as Cellpose
        names = list(channel_names) if channel_names is not None and len(channel_names) == img_gt.shape[-1] else None
        panels, labels = [img], ["input"]
        for c in range(img_gt.shape[-1]):
            n = names[c] if names else None
            if names and n == "Gh" and "Gv" in names:
                continue
            if names and n == "Gv" and "Gh" in names:
                panels.append(_flows_to_rgb(img_gt[..., c], img_gt[..., names.index("Gh")]))
                labels.append("Gv+Gh: flows")
                continue
            panels.append(np.repeat(_channel_to_uint8(img_gt[..., c])[..., None], 3, axis=-1))
            labels.append(f"{n}: {BIAPY_CHANNEL_DESCRIPTIONS[n]}" if n in BIAPY_CHANNEL_DESCRIPTIONS else str(n))
        out = np.concatenate(panels, axis=1).astype(np.uint8)
        if names:
            out = _add_labels(out, labels, patch_size)
    else:
        if img_gt.max() <= 1:
            img_gt = (img_gt * 255).astype(np.uint8)

        # Create cover with image and img_gt split by the diagonal
        out = np.ones(img.shape, dtype="uint8")
        for c in range(img.shape[-1]):
            outc = np.tril(img[..., c])
            img_gt_tril = outc == 0
            outc[img_gt_tril] = np.triu(img_gt[..., 0])[img_gt_tril]
            out[..., c] = outc

    # Save the cover
    os.makedirs(out_path, exist_ok=True)
    cover_path = os.path.join(out_path, "cover.png")
    print(f"Creating cover: {cover_path}")
    imwrite(os.path.join(out_path, "cover.png"), out)

    return cover_path


def create_model_doc(
    biapy_obj: Any,
    bmz_cfg: dict,
    cfg_file: str,
    task_description: str,
    doc_output_path: str,
):
    """
    Create a documentation file with information of the workflow and model used. It will be saved into ``doc_output_path``.

    Parameters
    ----------
    biapy_obj : biapy
        BiaPy class instance.

    bmz_cfg : dict
        BMZ configuration to export the model. Expected keys are:

        description : str
            Description of the model.

        authors : list of dicts
            Authors of the model. Need to be a list of dicts. E.g. ``[{"name": "Gizmo"}]``.

        model_name : str
            Name of the model. If not set a name based on the selected configuration
            will be created.

        license : str
            A `SPDX license identifier <https://spdx.org/licenses/>`__. E.g. "CC-BY-4.0", "MIT",
            "BSD-2-Clause".

        tags : List of str
            Tags to make models more findable on the website. Only set useful information related to
            the data the model was trained with, as the BiaPy will introduce the rest of the tags for you,
            such as dimensions, software ("biapy" in this case), workflow used etc.
            E.g. ``['electron-microscopy','mitochondria']``.

        data : dict
            Information of the data used to train the model. Expected keys:
                * ``name``: Name of the dataset.
                * ``doi``: DOI of the dataset or a reference to find it.
                * ``image_modality``: image modality of the dataset.

    cfg_file : str
        Path to the YAML configuration file used.

    task_description : str
        Description of the task.

    doc_output_path : str
        Output path for the documentation.
    """
    # Check keys
    needed_info = [
        "description",
        "authors",
        "license",
        "tags",
        "model_name",
        "data",
    ]
    for x in needed_info:
        if x not in bmz_cfg:
            raise ValueError(f"'{x}' property must be declared in 'bmz_cfg'")

    if not isinstance(bmz_cfg["data"], dict):
        raise ValueError("'bmz_cfg['data']' needs to be a dict.")
    else:
        needed_info = [
            "name",
            "doi",
            "image_modality",
        ]
        for x in needed_info:
            if x not in bmz_cfg["data"]:
                raise ValueError(f"'{x}' property must be declared in 'bmz_cfg['data']'")

    if not isinstance(bmz_cfg["authors"], list):
        raise ValueError("'bmz_cfg['authors']' needs to be a list of dicts. E.g. [{'name': 'Daniel'}]")
    else:
        if len(bmz_cfg["authors"]) == 0:
            raise ValueError("'bmz_cfg['authors']' can not be empty.")
        for d in bmz_cfg["authors"]:
            if not isinstance(d, dict):
                raise ValueError("'bmz_cfg['authors']' must be a list of dicts. E.g. [{'name': 'Daniel'}]")
            else:
                if len(d.keys()) < 2 or "name" not in d or "github_user" not in d:
                    raise ValueError("Author dictionary must have at least 'name' and 'github_user' keys")
                for k in d.keys():
                    if k not in [
                        "name",
                        "affiliation",
                        "email",
                        "github_user",
                        "orcid",
                    ]:
                        raise ValueError(
                            "Author dictionary available keys are: ['name', 'affiliation', 'email', "
                            f"'github_user', 'orcid']. Provided {k}"
                        )

    biapy_cfg = biapy_obj.cfg # type: ignore
    workflow = biapy_obj.workflow # type: ignore

    # References: the works to cite for this configuration (biapy/citations/references.yaml), then the ones given
    from biapy.citations import Citation, get_citations, load_references

    citations = get_citations(biapy_cfg, extra=bmz_cfg.get("cite") or [])

    def ref(ref_id: str, reason: str) -> str:
        """"[n]": the number of a work in the references (added if the configuration does not cite it)."""
        for i, c in enumerate(citations, start=1):
            if c.id == ref_id:
                return f"[{i}]"
        citations.append(Citation(ref_id, [reason], load_references()["references"][ref_id]))
        return f"[{len(citations)}]"

    # Workflow name
    if biapy_cfg.PROBLEM.TYPE == "SEMANTIC_SEG":
        workflow_name = "Semantic segmentation"
        workflow_tag = "semantic_segmentation"
        metrics_used = "- Intersection over Union (IoU), also referred as the [Jaccard index](https://en.wikipedia.org/wiki/Jaccard_index), is essentially a method to quantify the percent of overlap between the target mask and the prediction output."
    elif biapy_cfg.PROBLEM.TYPE == "INSTANCE_SEG":
        workflow_name = "Instance segmentation"
        workflow_tag = "instance_segmentation"
        metrics_used = "- Intersection over Union (IoU), also referred as the [Jaccard index](https://en.wikipedia.org/wiki/Jaccard_index), is essentially a method to quantify the percent of overlap between the target mask and the prediction output. In this workflow, as in BiaPy a botton-down approach is used to generate the final instances, IoU is used to measure the model output with the mask created out of the instances."
        metrics_used += "\n- Matching metrics, which focus on quantifying correctly predicted instances, transforming instance segmentation results into an object detection framework. In this paradigm, the emphasis shifts from uniquely labeled instances to detecting the presence or absence of instances. This transformation is achieved by establishing a criterion for instance overlap, commonly measured through IoU. Unlike traditional segmentation evaluations that rely on nuanced pixel-level overlaps, this approach simplifies assessment by classifying instances as successful true positives (TP) based on a predefined IoU threshold. In BiaPy, the following metrics are implemented: false positives (FP), true positives (TP), false negatives (FN), [precision](https://en.wikipedia.org/wiki/Precision_and_recall), [recall](https://en.wikipedia.org/wiki/Precision_and_recall), [accuracy](https://en.wikipedia.org/wiki/Accuracy_and_precision#In_binary_classification), [F1-score](https://en.wikipedia.org/wiki/Precision_and_recall#F-measure), mean_true_score (mean IoUs of matched true positives but normalized by the total number of GT objects) and panoptic_quality, which is defined as in Eq. 1 of [Kirillov et al. 'Panoptic Segmentation', CVPR 2019](https://openaccess.thecvf.com/content_CVPR_2019/papers/Kirillov_Panoptic_Segmentation_CVPR_2019_paper.pdf). You can find more information of these matching metrics in " + ref("biapy_instance_seg", "Matching metrics") + "."
    elif biapy_cfg.PROBLEM.TYPE == "DETECTION":
        workflow_name = "Object detection"
        workflow_tag = "detection"
        metrics_used = "- Intersection over Union (IoU), also referred as the [Jaccard index](https://en.wikipedia.org/wiki/Jaccard_index), is essentially a method to quantify the percent of overlap between the target mask and the prediction output. In this workflow IoU is used to measure the model output with the ground truth point mask created out of the .csv files provided."
        metrics_used += "\n- Detection metrics, used to evaluate the final points captured against the ground truth. In BiaPy, true positives (TP), false negatives (FN), and false positives (FP) are computed and subsequently used to calculate [precision](https://en.wikipedia.org/wiki/Precision_and_recall), [recall](https://en.wikipedia.org/wiki/Precision_and_recall), and [F1-score](https://en.wikipedia.org/wiki/Precision_and_recall#F-measure)."
    elif biapy_cfg.PROBLEM.TYPE == "DENOISING":
        workflow_name = "Image denoising"
        workflow_tag = "denoising"
    elif biapy_cfg.PROBLEM.TYPE == "SUPER_RESOLUTION":
        workflow_name = "Super resolution"
        workflow_tag = "super_resolution"
    elif biapy_cfg.PROBLEM.TYPE == "SELF_SUPERVISED":
        workflow_name = "Self-supervised learning"
        workflow_tag = "self_supervision"
    elif biapy_cfg.PROBLEM.TYPE == "CLASSIFICATION":
        workflow_name = "Image classification"
        workflow_tag = "classification"
        metrics_used = "- Classification metrics, used to evaluate the predicted classes against the ground truth. In BiaPy, true positives (TP), false negatives (FN), and false positives (FP) are computed and subsequently used to calculate the [confusion matrix](https://en.wikipedia.org/wiki/Confusion_matrix) and the [accuracy](https://en.wikipedia.org/wiki/Accuracy_and_precision#In_binary_classification)."
    elif biapy_cfg.PROBLEM.TYPE == "IMAGE_TO_IMAGE":
        workflow_name = "Image to image"
        workflow_tag = "image_to_image"

    if biapy_cfg.PROBLEM.TYPE in ["DENOISING", "SUPER_RESOLUTION", "IMAGE_TO_IMAGE", "SELF_SUPERVISED"]:
        metrics_used = (
            "Metrics to measure the similarity between the prediction and the ground truth in different ways:"
        )
        metrics_used += "\n- [Mean Squared Error (MSE)](https://lightning.ai/docs/torchmetrics/stable/regression/mean_squared_error.html)"
        metrics_used += "\n- [Mean Absolute Error (MAE)](https://lightning.ai/docs/torchmetrics/stable/regression/mean_absolute_error.html)"
        if biapy_cfg.PROBLEM.TYPE in ["SUPER_RESOLUTION", "IMAGE_TO_IMAGE"]:
            metrics_used += "\n- [Structural Similarity Index Measure (SSIM)](https://lightning.ai/docs/torchmetrics/stable/image/structural_similarity.html)"
            metrics_used += "\n- [Frechet Inception Distance (FID)](https://lightning.ai/docs/torchmetrics/stable/image/frechet_inception_distance.html)"
            metrics_used += "\n- [Inception Score (IS)](https://lightning.ai/docs/torchmetrics/stable/image/inception_score.html)"
            metrics_used += "\n- [Learned Perceptual Image Patch Similarity (LPIPS)](https://lightning.ai/docs/torchmetrics/stable/image/learned_perceptual_image_patch_similarity.html)"

    author_mes = ""
    for aut in bmz_cfg["authors"]:
        auth = aut["name"]
        if "Daniel Franco-Barranco" in auth:
            auth = re.sub(
                r"daniel franco-barranco", 
                r"[Daniel Franco-Barranco](https://orcid.org/0000-0002-1109-110X)", 
                auth, 
                flags=re.IGNORECASE
            )
        if "Ignacio Arganda-Carreras" in auth:
            auth = re.sub(
                r"ignacio arganda-carreras",
                r"[Ignacio Arganda-Carreras](https://orcid.org/0000-0003-0229-5722)",
                auth,
                flags=re.IGNORECASE
            )
        if "Arrate Muñoz-Barrutia" in auth:
            auth = re.sub(
                r"arrate muñoz-barrutia",
                r"[Arrate Muñoz-Barrutia](https://orcid.org/0000-0002-1573-1661)",
                auth,
                flags=re.IGNORECASE
            )
        author_mes += f"- {auth} (github: {aut['github_user']})"
        if "email" in aut:
            author_mes += f" , {aut['email']}"
        if "affiliation" in aut:
            author_mes += f" ({aut['affiliation']})"
        if "orcid" in aut:
            author_mes += f" - ORCID: {aut['orcid']}"
        author_mes += "\n"

    # preprocessing info
    preproc_info = ""
    if biapy_cfg.DATA.NORMALIZATION.TYPE == "div":
        preproc_info = "- Division to 255 (or 65535 if uint16) to scale the data to [0,1] range.\n"
    elif biapy_cfg.DATA.NORMALIZATION.TYPE == "scale_range":
        lower_perc = biapy_cfg.DATA.NORMALIZATION.SCALE_RANGE.LOWER_PERC
        upper_perc = biapy_cfg.DATA.NORMALIZATION.SCALE_RANGE.UPPER_PERC
        if (lower_perc, upper_perc) == (0, 100):
            preproc_info = "- Scaling the range to [0-max] and then dividing by the maximum value of the data.\n"
        else:
            preproc_info = f"- Scaling the {lower_perc}-{upper_perc} percentiles to [0, 1] (no clipping).\n"
    elif biapy_cfg.DATA.NORMALIZATION.TYPE == "zero_mean_unit_variance":    
        preproc_info = "- Zero mean and unit variance normalization. "
        if any(x for x in biapy_cfg.DATA.NORMALIZATION.ZERO_MEAN_UNIT_VAR.MEAN_VAL if x > 0):
            preproc_info += f"Using provided mean values: {biapy_cfg.DATA.NORMALIZATION.ZERO_MEAN_UNIT_VAR.MEAN_VAL}. "
        else:
            preproc_info += "Mean value calculated from the training data. "
        if any(x for x in biapy_cfg.DATA.NORMALIZATION.ZERO_MEAN_UNIT_VAR.STD_VAL if x > 0):
            preproc_info += f"Using provided std values: {biapy_cfg.DATA.NORMALIZATION.ZERO_MEAN_UNIT_VAR.STD_VAL}.\n"
        else:
            preproc_info += "Std value calculated from the training data.\n"

    if biapy_cfg.DATA.NORMALIZATION.PERC_CLIP.ENABLE:
        preproc_info += "- Percentile clipping. "
        if any(x for x in biapy_cfg.DATA.NORMALIZATION.PERC_CLIP.LOWER_VALUE if x >= 0) and any(x for x in biapy_cfg.DATA.NORMALIZATION.PERC_CLIP.UPPER_VALUE if x >= 0):
            preproc_info += f"Using provided lower and upper values of {biapy_cfg.DATA.NORMALIZATION.PERC_CLIP.LOWER_VALUE} and {biapy_cfg.DATA.NORMALIZATION.PERC_CLIP.UPPER_VALUE}, respectively, to clip the data before normalization.\n"
        else:
            preproc_info += f"Using provided lower and upper percentiles of {biapy_cfg.DATA.NORMALIZATION.PERC_CLIP.LOWER_PERC} and {biapy_cfg.DATA.NORMALIZATION.PERC_CLIP.UPPER_PERC}, respectively, to calculate the values to clip the data before normalization.\n"

    preproc_info += "- Normalization and percentile clipping values calculated from the complete image.\n"
 
    try:
        with open(cfg_file, "r", encoding="utf-8") as file:
            cfg_data = yaml.safe_load(file)
    except:
        cfg_data = {}

    cfg_data_mes = ""
    if cfg_data != {}:
        # Change data paths to generic ones
        if "DATA" in cfg_data:
            if "TRAIN" in cfg_data["DATA"]:
                if "PATH" in cfg_data["DATA"]["TRAIN"]:
                    cfg_data["DATA"]["TRAIN"]["PATH"] = "<path_to_training_data>"
                if "GT_PATH" in cfg_data["DATA"]["TRAIN"]:
                    cfg_data["DATA"]["TRAIN"]["GT_PATH"] = "<path_to_training_gt_data>"
            if "VAL" in cfg_data["DATA"]:
                if "PATH" in cfg_data["DATA"]["VAL"]:
                    cfg_data["DATA"]["VAL"]["PATH"] = "<path_to_validation_data>"
                if "GT_PATH" in cfg_data["DATA"]["VAL"]:
                    cfg_data["DATA"]["VAL"]["GT_PATH"] = "<path_to_validation_gt_data>"
            if "TEST" in cfg_data["DATA"]:
                if "PATH" in cfg_data["DATA"]["TEST"]:
                    cfg_data["DATA"]["TEST"]["PATH"] = "<path_to_test_data>"
                if "GT_PATH" in cfg_data["DATA"]["TEST"]:
                    cfg_data["DATA"]["TEST"]["GT_PATH"] = "<path_to_test_gt_data>"
        cfg_data_mes = yaml.safe_dump(
            cfg_data,
            sort_keys=False,           # keep insertion order
            default_flow_style=False,  # block style (multi-line)
            width=1000                 # avoid line wrapping
        )
    model_arch = biapy_cfg.MODEL.ARCHITECTURE.lower()
    message = ""
    message += f'# {bmz_cfg["model_name"]}\n'
    message += "\n"
    message += f"{task_description}.\n"
    message += "\n"
    message += "## Training details\n"
    message += "\n"
    message += f"This model was trained using [BiaPy](https://biapyx.github.io/) {ref('biapy', 'BiaPy')}. Complete information on how to train this model can be found in BiaPy's documentation, specifically under [{workflow_name.lower()} workflow](https://biapy.readthedocs.io/en/latest/workflows/{workflow_tag}.html) description. If you want to reproduce this model training please use the configuration described below (Technical specification section).\n"
    message += "\n"
    message += "### Training Data\n"
    message += "\n"
    message += "- Imaging modality: {}\n".format(bmz_cfg["data"]["image_modality"])
    message += f"- Dimensionality: {biapy_cfg.PROBLEM.NDIM}\n"
    message += "- Source: {} ; DOI: {}\n".format(bmz_cfg["data"]["name"], bmz_cfg["data"]["doi"])
    message += "\n"
    message += "### Training procedure\n"
    message += "#### Preprocessing\n"
    message += f"{preproc_info}"
    message += "\n"
    message += "## Evaluation\n"
    message += "\n"
    message += "### Metrics\n"
    message += "\n"
    message += f"In the case of {workflow_name.lower()} the following metrics are calculated:\n"
    message += f"{metrics_used}\n"
    message += f"\nMore info in [BiaPy documentation](https://biapy.readthedocs.io/en/latest/workflows/{workflow_tag}.html#metrics)."
    message += "\n"
    if workflow.test_metrics_message != "" or workflow.train_metrics_message != "":
        message += "### Results\n"
        if workflow.train_metrics_message != "":
            message += "#### Training results\n"
            if biapy_cfg.DATA.VAL.FROM_TRAIN:
                if not biapy_cfg.DATA.VAL.CROSS_VAL:
                    message += "The validation data was extracted from the training data using a split of {}%.\n".format(float(biapy_cfg.DATA.VAL.SPLIT_TRAIN*100))
                else:
                    message += "The validation data was extracted from the training data using cross-validation with {} folds. The fold chosen for this validation is {}.\n".format(int(biapy_cfg.DATA.VAL.CROSS_VAL_NFOLD), int(biapy_cfg.DATA.VAL.CROSS_VAL_FOLD))
            else:
                message += "The validation data was independent from the training data. Please take a look to the validation data path's in the configuration file used to train the model. Specifically to 'DATA.VAL.PATH' and 'DATA.VAL.GT_PATH' variables.\n"
            message += "The final metrics obtained from the training phase are:\n"
            for line in workflow.train_metrics_message.split("\n"):
                if line.strip() != "":
                    message += f"- {line}\n"
        if workflow.test_metrics_message != "":
            message += "#### Test results\n"
            for line in workflow.test_metrics_message.split("\n"):
                if line.strip() != "":
                    message += f"- {line}\n"
        message += "\n**Clarifications on the terminology:**\n"
        if "merge patches" in workflow.test_metrics_message:
            message += "As discussed in " + ref("biapy_unet_architectures", "Metrics on patches and on complete images") + ", it is common to divide the images into smaller patches for processing (and even more when working with 3D images). This approach can lead to discrepancies in metric calculations depending on whether they are computed on individual patches or on the reconstructed full images. To address this, we provide metrics calculated in different manners. Normally the metrics reported are 'merge patches'. Below are explanations for the terms used:\n"
            message += "- Metrics labeled as 'per patch' are calculated on the patches extracted from the images\n"
            message += "- Metrics labeled as 'merge patches' are calculated on the complete images after reconstructing them from the patches\n"
        else: # full image case
            message += "We provide metrics calculated in different manners. Below are explanations for the terms used:\n"
            message += "- Metrics labeled as 'per image' are computed by feeding the complete images into the model and evaluating the predictions on the whole image\n"
        if "as 3D stack" in workflow.test_metrics_message:
            message += "- Metrics labeled as 'as 3D stack' are calculated on the complete 3D images reconstructed from 2D images\n"
        if "post-processing" in workflow.test_metrics_message:
            message += "- Metrics labeled as 'post-processing' are calculated after applying all the post-processings selected\n"
        message += "\n"
    if cfg_data_mes != "":
        message += "## Technical specifications\n"
        message += "This model was trained using BiaPy (v{}). To reproduce the results, make sure to install the same BiaPy version and run it ".format(biapy.__version__)
        message += "with the configuration provided below. You will need to change the paths to the data accordingly.\n"
        message += "\n"
        message += "```yaml\n"
        message += "{}\n".format(cfg_data_mes)
        message += "```\n"
        message += "\n"
        if model_arch == "mae":
            message += "IMPORTANT NOTICE: In order to enable random masking in the model ensure to set the 'return_just_preds' parameter to False when calling the model.\n"
            message += "\n"
    message += "## Contact\n"
    message += "For problems with BiaPy library itself checkout our [FAQ & Troubleshooting section](https://biapy.readthedocs.io/en/latest/get_started/faq.html).\n"
    message += "\n"
    message += "For questions or issues with this models, please reach out by:\n"
    message += "- Opening a topic with tags bioimageio and biapy on [image.sc](https://forum.image.sc/)\n"
    message += "- Creating an issue in https://github.com/BiaPyX/BiaPy\n"
    message += "\n"
    message += "Model created by:\n"
    message += f"{author_mes}\n"
    message += "\n"
    message += "## References\n"
    message += "\n"
    for i, c in enumerate(citations, start=1):
        message += f"[{i}] {c.text()}\n\n"
    f = open(doc_output_path, "w")
    f.write(message)
    f.close()
