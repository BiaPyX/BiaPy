"""
Configuration checking utilities for BiaPy.

This module provides functions to validate, compare, and update BiaPy configuration
objects, ensuring that all required settings are present and consistent for a given
workflow. It includes compatibility checks for data, model, augmentation, and
post-processing options.
"""
import os
import re
import warnings
import numpy as np
import collections
from typing import Dict, List
from yacs.config import CfgNode as CN

from biapy.utils.misc import get_checkpoint_path, os_walk_clean
from biapy.data.data_manipulation import check_value
from biapy.data.pre_processing import instance_channel_needs_regen, is_skoots_channel_set
from biapy.data.post_processing.tta import TTA_GROUPS
from biapy.config import Config

def check_model_2d_on_3d(cfg):
    """
    Check the ``TEST.MODEL_2D_ON_3D`` options of a configuration.

    Parameters
    ----------
    cfg : yacs.config.CfgNode
        Configuration.

    Raises
    ------
    ValueError
        If the options are not valid or can't be used with the rest of the configuration.
    """
    m2d3d = cfg.TEST.MODEL_2D_ON_3D
    if not m2d3d.ENABLE:
        return
    pre = "'TEST.MODEL_2D_ON_3D.ENABLE' "
    if cfg.PROBLEM.NDIM != "2D":
        raise ValueError(pre + "applies a 2D model to 3D data: 'PROBLEM.NDIM' must be '2D'")
    if cfg.PROBLEM.TYPE == "CLASSIFICATION" or (
        cfg.PROBLEM.TYPE == "SELF_SUPERVISED" and cfg.PROBLEM.SELF_SUPERVISED.PRETEXT_TASK == "masking"
    ):
        raise ValueError(pre + "is not available for classification nor the 'masking' self-supervised pretext task")
    if cfg.PROBLEM.TYPE == "INSTANCE_SEG" and cfg.PROBLEM.INSTANCE_SEG.TYPE == "synapses":
        raise ValueError(pre + "is not available for 'PROBLEM.INSTANCE_SEG.TYPE' = 'synapses'")
    if cfg.PROBLEM.TYPE == "INSTANCE_SEG" and cfg.PROBLEM.INSTANCE_SEG.MEMBRANE_REPAIR.ENABLE:
        raise ValueError(pre + "can not be used with 'PROBLEM.INSTANCE_SEG.MEMBRANE_REPAIR.ENABLE'")
    if cfg.PROBLEM.TYPE == "DETECTION" and m2d3d.INPUT == "stacked_2d_images" and cfg.DATA.TEST.LOAD_GT:
        raise ValueError(
            pre + "with 'TEST.MODEL_2D_ON_3D.INPUT' = 'stacked_2d_images' can not be used in detection with "
            "'DATA.TEST.LOAD_GT'"
        )
    if cfg.MODEL.SOURCE == "torchvision":
        raise ValueError(pre + "can not be activated with TorchVision models")
    if cfg.TEST.BY_CHUNKS.ENABLE:
        raise ValueError(pre + "can not be used with 'TEST.BY_CHUNKS.ENABLE'")
    if cfg.DATA.TEST.USE_VAL_AS_TEST:
        raise ValueError(pre + "can not be used with 'DATA.TEST.USE_VAL_AS_TEST'")
    if m2d3d.INPUT not in ["volumes", "stacked_2d_images"]:
        raise ValueError("'TEST.MODEL_2D_ON_3D.INPUT' must be 'volumes' or 'stacked_2d_images'")
    planes = list(m2d3d.PLANES)
    if "xy" not in planes or len(set(planes)) != len(planes) or any(p not in ["xy", "xz", "yz"] for p in planes):
        raise ValueError(
            "'TEST.MODEL_2D_ON_3D.PLANES' must contain 'xy' and, optionally, 'xz' and 'yz' (no repeats). "
            f"Given: {planes}"
        )
    if len(planes) > 1 and cfg.PROBLEM.TYPE == "SUPER_RESOLUTION":
        raise ValueError("'TEST.MODEL_2D_ON_3D.PLANES' can only be ['xy'] in super-resolution")
    if m2d3d.FUSION not in ["auto", "mean", "median", "max"]:
        raise ValueError("'TEST.MODEL_2D_ON_3D.FUSION' must be one of ['auto', 'mean', 'median', 'max']")
    if m2d3d.ANISOTROPY != -1 and m2d3d.ANISOTROPY <= 0:
        raise ValueError("'TEST.MODEL_2D_ON_3D.ANISOTROPY' must be greater than 0, or -1 to take it from 'DATA.TEST.RESOLUTION'")
    if m2d3d.DECODE not in ["auto", "3d", "per_slice"]:
        raise ValueError("'TEST.MODEL_2D_ON_3D.DECODE' must be one of ['auto', '3d', 'per_slice']")
    if m2d3d.DECODE != "auto" and cfg.PROBLEM.TYPE != "INSTANCE_SEG":
        raise ValueError("'TEST.MODEL_2D_ON_3D.DECODE' can only be changed in instance segmentation")
    if not (0 <= m2d3d.STITCH_THRESHOLD <= 1):
        raise ValueError("'TEST.MODEL_2D_ON_3D.STITCH_THRESHOLD' must be in [0, 1]")
    if cfg.PROBLEM.TYPE == "INSTANCE_SEG":
        channels = list(cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS)
        not_available = [c for c in channels if c in ["A", "R"] or c.startswith("E_")]
        if not_available:
            raise ValueError(pre + f"is not available for instance channels {not_available}")
        not_3d = [c for c in channels if c in ["H", "V"]]
        if len(planes) > 1 and not_3d:
            raise ValueError(f"'TEST.MODEL_2D_ON_3D.PLANES' can only be ['xy'] with instance channels {not_3d}")
        if m2d3d.DECODE == "3d" and (not_3d or ("Gv" in channels and len(planes) == 1)):
            raise ValueError(
                "'TEST.MODEL_2D_ON_3D.DECODE' can not be '3d' with instance channels "
                f"{not_3d or ['Gv', 'Gh']}: use 'per_slice'"
                + (" or add 'xz' and 'yz' to 'TEST.MODEL_2D_ON_3D.PLANES'" if not not_3d else "")
            )


def model_2d_on_3d_planes(cfg):
    """
    Planes the 2D model of a configuration can be applied to 3D images with (``TEST.MODEL_2D_ON_3D.INPUT`` 'volumes').

    Parameters
    ----------
    cfg : yacs.config.CfgNode
        Configuration of a 2D model.

    Returns
    -------
    planes : list of list of str
        Values ``TEST.MODEL_2D_ON_3D.PLANES`` can take: ``[]`` if the model can't be applied to 3D images,
        ``[["xy"]]`` or ``[["xy"], ["xy", "xz", "yz"]]``.
    """
    valid = []
    for planes in (["xy"], ["xy", "xz", "yz"]):
        c = cfg.clone()
        c.defrost()
        c.TEST.MODEL_2D_ON_3D.ENABLE = True
        c.TEST.MODEL_2D_ON_3D.INPUT = "volumes"
        c.TEST.MODEL_2D_ON_3D.PLANES = planes
        try:
            check_model_2d_on_3d(c)
        except ValueError:
            continue
        valid.append(planes)
    return valid


def check_configuration(cfg, jobname, check_data_paths=True):
    """
    Validate and update a BiaPy configuration object for workflow consistency.

    This function checks that all required configuration options are present and consistent
    for the selected workflow, model, and data. It performs compatibility checks for data
    shapes, augmentation, model architecture, loss, metrics, post-processing, and file paths.
    It also updates dependent configuration variables if needed.

    Parameters
    ----------
    cfg : yacs.config.CfgNode
        The configuration object to validate and update.
    jobname : str
        The job identifier (used for checkpoint path checks).
    check_data_paths : bool, optional
        Whether to check that all required data paths exist (default: True).

    Raises
    ------
    ValueError
        If any configuration inconsistency or missing/invalid option is found.
    FileNotFoundError
        If a required file or directory does not exist.
    AssertionError
        If a configuration assertion fails.
    """
    assert cfg.PROBLEM.NDIM in ["2D", "3D"], "'PROBLEM.NDIM' must be either '2D' or '3D'"
    dim_count = 2 if cfg.PROBLEM.NDIM == "2D" else 3

    if not cfg.TRAIN.ENABLE and not cfg.TEST.ENABLE:
        raise ValueError("At least one of 'TRAIN.ENABLE' or 'TEST.ENABLE' must be set to True")

    if cfg.TEST.ENABLE and len(cfg.TEST.EVAL_BORDER_CROP) > 0:
        assert cfg.PROBLEM.TYPE != "CLASSIFICATION", (
            "'TEST.EVAL_BORDER_CROP' is not applicable to 'CLASSIFICATION' (no spatial dimension "
            "to crop); leave it empty"
        )
        assert all(isinstance(x, int) and x >= 0 for x in cfg.TEST.EVAL_BORDER_CROP), (
            "'TEST.EVAL_BORDER_CROP' needs to be a list of non-negative integers"
        )
        assert len(cfg.TEST.EVAL_BORDER_CROP) == dim_count, (
            "'TEST.EVAL_BORDER_CROP' needs to be of " f"{dim_count} dimension"
        )

    # Adjust overlap and padding in the default setting if it was not set
    opts = []
    if cfg.PROBLEM.NDIM == "3D":
        if cfg.DATA.TRAIN.OVERLAP == (0, 0):
            opts.extend(["DATA.TRAIN.OVERLAP", (0, 0, 0)])
        if cfg.DATA.TRAIN.PADDING == (0, 0):
            opts.extend(["DATA.TRAIN.PADDING", (0, 0, 0)])
        if cfg.DATA.VAL.OVERLAP == (0, 0):
            opts.extend(["DATA.VAL.OVERLAP", (0, 0, 0)])
        if cfg.DATA.VAL.PADDING == (0, 0):
            opts.extend(["DATA.VAL.PADDING", (0, 0, 0)])
        if cfg.DATA.TEST.OVERLAP == (0, 0):
            opts.extend(["DATA.TEST.OVERLAP", (0, 0, 0)])
        if cfg.DATA.TEST.PADDING == (0, 0):
            opts.extend(["DATA.TEST.PADDING", (0, 0, 0)])

    # Adjust channel weights
    if cfg.PROBLEM.TYPE == "INSTANCE_SEG":
        assert cfg.PROBLEM.INSTANCE_SEG.TYPE in [
            "regular",
            "synapses",
        ], "'PROBLEM.INSTANCE_SEG.TYPE' needs to be in ['regular', 'synapses']"

        assert len(cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS) > 0, "'PROBLEM.INSTANCE_SEG.DATA_CHANNELS' must be defined"

        channel_loss_set = False

        original_instance_channels = cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS.copy()
        instance_channels = cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS.copy()

        # Drop any pre-existing 'I' channel: it is re-derived and re-appended last below. This function is
        # idempotent (it may re-run on a cfg that already contains 'I', e.g. after loading a checkpoint),
        # and 'I' must stay the last channel so the generator can drop it without shifting another index.
        instance_channels = [x for x in instance_channels if x != "I"]

        # 'I' never becomes an output channel, so it must not count towards the per-channel weights/losses.
        channels_provided = len([x for x in cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS if x != "I"])
        if cfg.PROBLEM.INSTANCE_SEG.TYPE == "regular" and cfg.DATA.N_CLASSES > 2:
            channels_provided += 1
        
        # 'I' (raw labels) and 'We' (weight map) are auxiliary channels appended by this function, so they
        # must not count as "another representation" when it re-runs on an already-checked cfg (e.g. after
        # loading a checkpoint).
        _user_instance_channels = set(cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS) - {"I", "We"}
        if "E" in cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS:
            assert _user_instance_channels == {"E"}, "'E' representation can only be used alone"
        if "A" in cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS:
            assert _user_instance_channels == {"A"}, "'A' representation can only be used alone"

        if cfg.PROBLEM.INSTANCE_SEG.TYPE == "regular":
            # Pre-fill per-channel extra options only if the first details dict is empty
            chs = cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS
            dst = cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS_EXTRA_OPTS[0]

            inst_creation_process = cfg.PROBLEM.INSTANCE_SEG.INSTANCE_CREATION_PROCESS
            if cfg.PROBLEM.INSTANCE_SEG.INSTANCE_CREATION_PROCESS == "":
                if "R" in instance_channels:
                    opts.extend(["PROBLEM.INSTANCE_SEG.INSTANCE_CREATION_PROCESS", "stardist"])
                    inst_creation_process = "stardist"
                elif "Gv" in instance_channels:
                    opts.extend(["PROBLEM.INSTANCE_SEG.INSTANCE_CREATION_PROCESS", "gradient-flow"])
                    inst_creation_process = "gradient-flow"
                elif "E_offset" in instance_channels:
                    opts.extend(["PROBLEM.INSTANCE_SEG.INSTANCE_CREATION_PROCESS", "embeddings"])
                    inst_creation_process = "embeddings"
                elif "A" in instance_channels:
                    opts.extend(["PROBLEM.INSTANCE_SEG.INSTANCE_CREATION_PROCESS", "agglomeration"])
                    inst_creation_process = "agglomeration"
                elif cfg.PROBLEM.INSTANCE_SEG.MEMBRANE_REPAIR.ENABLE and is_skoots_channel_set(
                    instance_channels, 3 if cfg.PROBLEM.NDIM == "3D" else 2
                ):
                    opts.extend(["PROBLEM.INSTANCE_SEG.INSTANCE_CREATION_PROCESS", "skoots"])
                    inst_creation_process = "skoots"
                else:
                    opts.extend(["PROBLEM.INSTANCE_SEG.INSTANCE_CREATION_PROCESS", "watershed"])
                    inst_creation_process = "watershed"

            # Set default values for some configurations that are more common, such as 'C', 'BC', 'BP', 'BD', 
            # 'BCM', 'BCD' and 'A'.
            seed_channels, seed_channels_thresh, growth_mask_channels, growth_mask_channel_ths = [], [], [], []
            topo_surface_ch = ""
            if set(instance_channels) == {"C"}:
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.SEED_CHANNELS == []:
                    seed_channels = ["C"]
                    seed_channels_thresh = ["auto"]
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.TOPOGRAPHIC_SURFACE_CHANNEL == "":
                    topo_surface_ch = "C"
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.GROWTH_MASK_CHANNELS == []:
                    growth_mask_channels = ["C"]
                    growth_mask_channel_ths = ["auto"]
            elif set(instance_channels) == {"F"}:
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.SEED_CHANNELS == []:
                    seed_channels = ["F"]
                    seed_channels_thresh = ["auto"]
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.TOPOGRAPHIC_SURFACE_CHANNEL == "":
                    topo_surface_ch = "F"
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.GROWTH_MASK_CHANNELS == []:
                    growth_mask_channels = ["F"]
                    growth_mask_channel_ths = ["auto"]
            elif set(instance_channels) == {"F", "C"}:
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.SEED_CHANNELS == []:
                    seed_channels = ["F", "C"]
                    seed_channels_thresh = ["auto", "auto"]
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.TOPOGRAPHIC_SURFACE_CHANNEL == "":
                    topo_surface_ch = "F"
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.GROWTH_MASK_CHANNELS == []:
                    growth_mask_channels = ["F"]
                    growth_mask_channel_ths = ["auto"]
            elif set(instance_channels) == {"F", "P"}:
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.SEED_CHANNELS == []:
                    seed_channels = ["P"]
                    seed_channels_thresh = ["auto"]
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.TOPOGRAPHIC_SURFACE_CHANNEL == "":
                    topo_surface_ch = "F"
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.GROWTH_MASK_CHANNELS == []:
                    growth_mask_channels = ["F"]
                    growth_mask_channel_ths = ["auto"]
            elif set(instance_channels) == {"F", "D"}:
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.SEED_CHANNELS == []:
                    seed_channels = ["F", "D"]
                    seed_channels_thresh = ["auto", "auto"]
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.TOPOGRAPHIC_SURFACE_CHANNEL == "":
                    topo_surface_ch = "F"
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.GROWTH_MASK_CHANNELS == []:
                    growth_mask_channels = ["F"]
                    growth_mask_channel_ths = ["auto"]
            elif set(instance_channels) == {"F", "Dc"}:
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.SEED_CHANNELS == []:
                    seed_channels = ["F", "Dc"]
                    seed_channels_thresh = ["auto", "auto"]
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.TOPOGRAPHIC_SURFACE_CHANNEL == "":
                    topo_surface_ch = "F"
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.GROWTH_MASK_CHANNELS == []:
                    growth_mask_channels = ["F"]
                    growth_mask_channel_ths = ["auto"]
            elif set(instance_channels) == {"F", "Db"}:
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.SEED_CHANNELS == []:
                    seed_channels = ["F", "Db"]
                    seed_channels_thresh = ["auto", "auto"]
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.TOPOGRAPHIC_SURFACE_CHANNEL == "":
                    topo_surface_ch = "F"
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.GROWTH_MASK_CHANNELS == []:
                    growth_mask_channels = ["F"]
                    growth_mask_channel_ths = ["auto"]
            elif set(instance_channels) == {"F", "Dn"}:
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.SEED_CHANNELS == []:
                    seed_channels = ["F", "Dn"]
                    seed_channels_thresh = ["auto", "auto"]
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.TOPOGRAPHIC_SURFACE_CHANNEL == "":
                    topo_surface_ch = "F"
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.GROWTH_MASK_CHANNELS == []:
                    growth_mask_channels = ["F"]
                    growth_mask_channel_ths = ["auto"]
            elif set(instance_channels) == {"F", "P"}:
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.SEED_CHANNELS == []:
                    seed_channels = ["F", "P"]
                    seed_channels_thresh = ["auto", "auto"]
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.TOPOGRAPHIC_SURFACE_CHANNEL == "":
                    topo_surface_ch = "F"
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.GROWTH_MASK_CHANNELS == []:
                    growth_mask_channels = ["F"]
                    growth_mask_channel_ths = ["auto"]
            elif set(instance_channels) == {"F", "V", "H"}:
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.SEED_CHANNELS == []:
                    seed_channels = ["F", "V", "H"]
                    seed_channels_thresh = ["auto", "auto", "auto"]
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.TOPOGRAPHIC_SURFACE_CHANNEL == "":
                    topo_surface_ch = "F"
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.GROWTH_MASK_CHANNELS == []:
                    growth_mask_channels = ["F"]
                    growth_mask_channel_ths = ["auto"]
            elif set(instance_channels) == {"Db", "V", "H"}:
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.SEED_CHANNELS == []:
                    seed_channels = ["Db", "V", "H"]
                    seed_channels_thresh = ["auto", "auto", "auto"]
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.TOPOGRAPHIC_SURFACE_CHANNEL == "":
                    topo_surface_ch = "Db"
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.GROWTH_MASK_CHANNELS == []:
                    growth_mask_channels = ["Db"]
                    growth_mask_channel_ths = ["auto"]
            elif set(instance_channels) == {"Dc", "V", "H"}:
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.SEED_CHANNELS == []:
                    seed_channels = ["Dc", "V", "H"]
                    seed_channels_thresh = ["auto", "auto", "auto"]
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.TOPOGRAPHIC_SURFACE_CHANNEL == "":
                    topo_surface_ch = "Dc"
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.GROWTH_MASK_CHANNELS == []:
                    growth_mask_channels = ["Dc"]
                    growth_mask_channel_ths = ["auto"]
            elif set(instance_channels) == {"D", "V", "H"}:
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.SEED_CHANNELS == []:
                    seed_channels = ["D", "V", "H"]
                    seed_channels_thresh = ["auto", "auto", "auto"]
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.TOPOGRAPHIC_SURFACE_CHANNEL == "":
                    topo_surface_ch = "D"
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.GROWTH_MASK_CHANNELS == []:
                    growth_mask_channels = ["D"]
                    growth_mask_channel_ths = ["auto"]
            elif set(instance_channels) == {"F", "C", "M"}:
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.SEED_CHANNELS == []:
                    seed_channels = ["F", "C"]
                    seed_channels_thresh = ["auto", "auto"]
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.TOPOGRAPHIC_SURFACE_CHANNEL == "":
                    topo_surface_ch = "F"
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.GROWTH_MASK_CHANNELS == []:
                    growth_mask_channels = ["F"]
                    growth_mask_channel_ths = ["auto"]    
            elif set(instance_channels) == {"F", "Z", "V", "H"}:
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.SEED_CHANNELS == []:
                    seed_channels = ["F", "Z", "V", "H"]
                    seed_channels_thresh = ["auto", "auto", "auto", "auto"]
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.TOPOGRAPHIC_SURFACE_CHANNEL == "":
                    topo_surface_ch = "F"
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.GROWTH_MASK_CHANNELS == []:
                    growth_mask_channels = ["F"]
                    growth_mask_channel_ths = ["auto"]
            elif set(instance_channels) == {"Db", "Z", "V", "H"}:
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.SEED_CHANNELS == []:
                    seed_channels = ["Db", "Z", "V", "H"]
                    seed_channels_thresh = ["auto", "auto", "auto", "auto"]
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.TOPOGRAPHIC_SURFACE_CHANNEL == "":
                    topo_surface_ch = "Db"
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.GROWTH_MASK_CHANNELS == []:
                    growth_mask_channels = ["Db"]
                    growth_mask_channel_ths = ["auto"]
            elif set(instance_channels) == {"Dc", "Z", "V", "H"}:
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.SEED_CHANNELS == []:
                    seed_channels = ["Dc", "Z", "V", "H"]
                    seed_channels_thresh = ["auto", "auto", "auto", "auto"]
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.TOPOGRAPHIC_SURFACE_CHANNEL == "":
                    topo_surface_ch = "Dc"
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.GROWTH_MASK_CHANNELS == []:
                    growth_mask_channels = ["Dc"]
                    growth_mask_channel_ths = ["auto"]
            elif set(instance_channels) == {"D", "Z", "V", "H"}:
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.SEED_CHANNELS == []:
                    seed_channels = ["D", "Z", "V", "H"]
                    seed_channels_thresh = ["auto", "auto", "auto", "auto"]
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.TOPOGRAPHIC_SURFACE_CHANNEL == "":
                    topo_surface_ch = "D"
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.GROWTH_MASK_CHANNELS == []:
                    growth_mask_channels = ["D"]
                    growth_mask_channel_ths = ["auto"]
            elif set(instance_channels) == {"F", "C", "Dc"}:
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.SEED_CHANNELS == []:
                    seed_channels = ["F", "C", "Dc"]
                    seed_channels_thresh = ["auto", "auto", "auto"]
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.TOPOGRAPHIC_SURFACE_CHANNEL == "":
                    topo_surface_ch = "F"
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.GROWTH_MASK_CHANNELS == []:
                    growth_mask_channels = ["F"]
                    growth_mask_channel_ths = ["auto"]
            elif set(instance_channels) == {"F", "C", "Db"}:
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.SEED_CHANNELS == []:
                    seed_channels = ["F", "C", "Db"]
                    seed_channels_thresh = ["auto", "auto", "auto"]
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.TOPOGRAPHIC_SURFACE_CHANNEL == "":
                    topo_surface_ch = "F"
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.GROWTH_MASK_CHANNELS == []:
                    growth_mask_channels = ["F"]
                    growth_mask_channel_ths = ["auto"]
            elif set(instance_channels) == {"F", "C", "D"}:
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.SEED_CHANNELS == []:
                    seed_channels = ["F", "C", "D"]
                    seed_channels_thresh = ["auto", "auto", "auto"]
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.TOPOGRAPHIC_SURFACE_CHANNEL == "":
                    topo_surface_ch = "F"
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.GROWTH_MASK_CHANNELS == []:
                    growth_mask_channels = ["F"]
                    growth_mask_channel_ths = ["auto"]
            elif set(instance_channels) == {"B", "P"}:
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.SEED_CHANNELS == []:
                    seed_channels = ["P", "B"]
                    seed_channels_thresh = ["auto", "auto"]
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.TOPOGRAPHIC_SURFACE_CHANNEL == "":
                    topo_surface_ch = "B"
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.GROWTH_MASK_CHANNELS == []:
                    growth_mask_channels = ["B"]
                    growth_mask_channel_ths = ["auto"]
            elif set(instance_channels) == {"A"}:
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.SEED_CHANNELS == []:
                    seed_channels = ["A"]
                    seed_channels_thresh = ["auto"]
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.TOPOGRAPHIC_SURFACE_CHANNEL == "":
                    topo_surface_ch = "A"
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.GROWTH_MASK_CHANNELS == []:
                    growth_mask_channels = ["A"]
                    growth_mask_channel_ths = ["auto"]
            elif set(instance_channels) == {"Dc"}:
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.SEED_CHANNELS == []:
                    seed_channels = ["Dc"]
                    seed_channels_thresh = ["auto"]
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.TOPOGRAPHIC_SURFACE_CHANNEL == "":
                    topo_surface_ch = "Dc"
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.GROWTH_MASK_CHANNELS == []:
                    growth_mask_channels = ["Dc"]
                    growth_mask_channel_ths = ["auto"]
            elif set(instance_channels) == {"Db", "R"}:
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.SEED_CHANNELS == []:
                    seed_channels = ["A"]
                    seed_channels_thresh = ["auto"]
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.TOPOGRAPHIC_SURFACE_CHANNEL == "":
                    topo_surface_ch = "A"
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.GROWTH_MASK_CHANNELS == []:
                    growth_mask_channels = ["A"]
                    growth_mask_channel_ths = ["auto"]
                if cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS_LOSSES == []:
                    opts.extend(["PROBLEM.INSTANCE_SEG.DATA_CHANNELS_LOSSES", ['bce', 'l1']])
                    channel_loss_set = True
                # StarDist's 'Db' is the object-probability head (BCE); its background (target 0) must be
                # supervised, so it is not foreground-masked (unless the user sets mask_values explicitly).
                if "mask_values" not in dst.get("Db", {}):
                    dst.setdefault("Db", {})["mask_values"] = False
            elif set(instance_channels) == {"Db"}:
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.SEED_CHANNELS == []:
                    seed_channels = ["Db"]
                    seed_channels_thresh = ["auto"]
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.TOPOGRAPHIC_SURFACE_CHANNEL == "":
                    topo_surface_ch = "Db"
                if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.GROWTH_MASK_CHANNELS == []:
                    growth_mask_channels = ["Db"]
                    growth_mask_channel_ths = ["auto"]
                if (
                    cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS_LOSSES == [] 
                    and "Db" in dst and dst["Db"].get("val_type", "norm") == "discretize"
                ):
                    opts.extend(["PROBLEM.INSTANCE_SEG.DATA_CHANNELS_LOSSES", ['ce']])
                    channel_loss_set = True

            if inst_creation_process == "watershed" and (seed_channels == [] or seed_channels_thresh == [] or topo_surface_ch == "" or growth_mask_channels == [] or growth_mask_channel_ths == []):
                warnings.warn(
                    "Seems that the channels requested are custom so BiaPy did not fill some variables by default. "
                    "You will need to fill the following variables: "
                    "PROBLEM.INSTANCE_SEG.WATERSHED.SEED_CHANNELS, "
                    "PROBLEM.INSTANCE_SEG.WATERSHED.SEED_CHANNELS_THRESH, "
                    "PROBLEM.INSTANCE_SEG.WATERSHED.TOPOGRAPHIC_SURFACE_CHANNEL, "
                    "PROBLEM.INSTANCE_SEG.WATERSHED.GROWTH_MASK_CHANNELS, "
                    "PROBLEM.INSTANCE_SEG.WATERSHED.GROWTH_MASK_CHANNELS_THRESH."
                )
            if seed_channels != []:
                opts.extend(
                    [
                        "PROBLEM.INSTANCE_SEG.WATERSHED.SEED_CHANNELS",
                        seed_channels
                    ]
                )
            # The threshold defaults are derived inside the '*_CHANNELS == []' branches above, so they must
            # not be pushed when the user set the thresholds explicitly (and left the channels to default),
            # or their values would be silently replaced by "auto". Only the lengths are compared, and not
            # whether the thresholds are set at all, because this function may run more than once over the
            # same config (e.g. after merging a BMZ/checkpoint config, which can change the channels): the
            # thresholds left by the previous run are stale and must be re-derived.
            if seed_channels_thresh != [] and len(cfg.PROBLEM.INSTANCE_SEG.WATERSHED.SEED_CHANNELS_THRESH) != len(seed_channels):
                opts.extend(
                    [
                        "PROBLEM.INSTANCE_SEG.WATERSHED.SEED_CHANNELS_THRESH",
                        seed_channels_thresh
                    ]
                )
            if topo_surface_ch != "":
                opts.extend(
                    [
                        "PROBLEM.INSTANCE_SEG.WATERSHED.TOPOGRAPHIC_SURFACE_CHANNEL",
                        topo_surface_ch
                    ]
                )
            if growth_mask_channels != []:
                opts.extend(
                    [
                        "PROBLEM.INSTANCE_SEG.WATERSHED.GROWTH_MASK_CHANNELS",
                        growth_mask_channels
                    ]
                )
            if growth_mask_channel_ths != [] and len(cfg.PROBLEM.INSTANCE_SEG.WATERSHED.GROWTH_MASK_CHANNELS_THRESH) != len(growth_mask_channels):
                opts.extend(
                    [
                        "PROBLEM.INSTANCE_SEG.WATERSHED.GROWTH_MASK_CHANNELS_THRESH",
                        growth_mask_channel_ths
                    ]
                )

            # F and B — foreground and background
            for ch in ("F", "B"):
                if ch in chs:
                    if ch in dst:
                        assert [x for x in dst[ch].keys() if x not in ["erosion", "dilation"]] == [], (
                            f"PROBLEM.INSTANCE_SEG.DATA_CHANNELS_EXTRA_OPTS for channel '{ch}' can only have 'erosion' and 'dilation' keys"
                        )
                    dst[ch] = {
                        "erosion": dst.get(ch, {}).get("erosion", 0),
                        "dilation": dst.get(ch, {}).get("dilation", 0),
                    }

            # P — point-like channel
            if "P" in chs:
                if "P" in dst:
                    assert [x for x in dst["P"].keys() if x not in ["type", "skeleton_mode", "dilation", "erosion"]] == [], (
                        "PROBLEM.INSTANCE_SEG.DATA_CHANNELS_EXTRA_OPTS for channel 'P' can only have 'type', 'skeleton_mode', "
                        "'dilation' and 'erosion' keys"
                    )
                    assert dst["P"].get("skeleton_mode", "full") in ["full", "main"], (
                        "PROBLEM.INSTANCE_SEG.DATA_CHANNELS_EXTRA_OPTS for channel 'P': 'skeleton_mode' must be one of "
                        "['full', 'main']"
                    )
                dst["P"] = {
                    "type": dst.get("P", {}).get("type", "centroid"),
                    "skeleton_mode": dst.get("P", {}).get("skeleton_mode", "full"),
                    "dilation": dst.get("P", {}).get("dilation", 1),
                    "erosion": dst.get("P", {}).get("erosion", 0),
                }

            # C — contours
            if "C" in chs:
                if "C" in dst:
                    assert [x for x in dst["C"].keys() if x not in ["mode"]] == [], (
                        "PROBLEM.INSTANCE_SEG.DATA_CHANNELS_EXTRA_OPTS for channel 'C' can only have 'mode' key"
                    )
                dst["C"] = {
                    "mode": dst.get("C", {}).get("mode", "thick"),
                }

            # H / V / Z — distance channels group (grouped: configure only one, settings propagate to all)
            hvz_chs_present = [ch for ch in ("Z", "V", "H") if ch in chs]
            if hvz_chs_present:
                hvz_with_opts = [ch for ch in hvz_chs_present if ch in dst]
                if len(hvz_with_opts) > 1:
                    # Allow identical entries written by a previous check_configuration call (idempotency)
                    _vals = [dst[ch] for ch in hvz_with_opts]
                    if not all(v == _vals[0] for v in _vals[1:]):
                        raise ValueError(
                            f"'PROBLEM.INSTANCE_SEG.DATA_CHANNELS_EXTRA_OPTS' contains options for multiple channels of the "
                            f"'H'/'V'/'Z' group {hvz_with_opts}. These channels always share the same settings — "
                            f"configure only one of them and the values will be propagated to the rest."
                        )
                _hvz_skel = hvz_with_opts and dst[hvz_with_opts[0]].get("type", "centroid") == "skeleton"
                if _hvz_skel and cfg.PROBLEM.INSTANCE_SEG.MEMBRANE_REPAIR.ENABLE:
                    # SKOOTS offsets, validated with the membrane repair loss below
                    resolved_hvz = dict(dst[hvz_with_opts[0]])
                elif hvz_with_opts:
                    source_ch = hvz_with_opts[0]
                    assert [k for k in dst[source_ch] if k not in ["norm", "act", "type"]] == [], (
                        f"PROBLEM.INSTANCE_SEG.DATA_CHANNELS_EXTRA_OPTS for channel '{source_ch}' can only have 'norm', 'act' "
                        "and 'type' keys ('mask_values' is no longer accepted: foreground masking is derived automatically)"
                    )
                    if dst[source_ch].get("type", "centroid") != "centroid":
                        raise ValueError(
                            f"PROBLEM.INSTANCE_SEG.DATA_CHANNELS_EXTRA_OPTS for channel '{source_ch}': 'type' can only be "
                            "'centroid' in INSTANCE_SEG ('skeleton' is only supported with "
                            "PROBLEM.INSTANCE_SEG.MEMBRANE_REPAIR)"
                        )
                if not (_hvz_skel and cfg.PROBLEM.INSTANCE_SEG.MEMBRANE_REPAIR.ENABLE):
                    norm = dst[hvz_with_opts[0]].get("norm", True) if hvz_with_opts else True
                    act = dst[hvz_with_opts[0]].get("act", "") if hvz_with_opts else ""
                    # H/V/Z hold signed displacements (centroid = 0), so the activation must keep negative
                    # values: 'linear' by default, 'tanh' when the [-1, 1] range should be enforced.
                    resolved_hvz = {"norm": norm, "act": act or "linear"}
                for ch in hvz_chs_present:
                    dst[ch] = resolved_hvz.copy()

            # Gh / Gv / Gz — Gradient channels group (grouped: configure only one, settings propagate to all)
            gflow_chs_present = [ch for ch in ("Gz", "Gv", "Gh") if ch in chs]
            if gflow_chs_present:
                gflow_with_opts = [ch for ch in gflow_chs_present if ch in dst]
                if len(gflow_with_opts) > 1:
                    # Allow identical entries written by a previous check_configuration call (idempotency)
                    _vals = [dst[ch] for ch in gflow_with_opts]
                    if not all(v == _vals[0] for v in _vals[1:]):
                        raise ValueError(
                            f"'PROBLEM.INSTANCE_SEG.DATA_CHANNELS_EXTRA_OPTS' contains options for multiple channels of the "
                            f"'Gv'/'Gh'/'Gz' group {gflow_with_opts}. These channels always share the same settings — "
                            f"configure only one of them and the values will be propagated to the rest."
                        )
                if gflow_with_opts:
                    source_ch = gflow_with_opts[0]
                    assert [k for k in dst[source_ch] if k not in ["gradient_type"]] == [], (
                        f"PROBLEM.INSTANCE_SEG.DATA_CHANNELS_EXTRA_OPTS for channel '{source_ch}' can only have the 'gradient_type' key"
                        " ('niter' is not configurable -- the heat-diffusion iteration count is always derived from each cell's"
                        " size, as in Cellpose; 'mask_values' is not accepted -- foreground masking is derived from the flow magnitude)"
                    )
                    gradient_type = dst[source_ch].get("gradient_type", "cellpose")
                else:
                    gradient_type = "cellpose"
                resolved_gflow = {"gradient_type": gradient_type}
                for ch in gflow_chs_present:
                    dst[ch] = resolved_gflow.copy()

            # Db — boundary distance-to-boundary
            if "Db" in chs:
                if "Db" in dst:
                    assert [x for x in dst["Db"].keys() if x not in ["val_type", "act", "mask_values"]] == [], (
                        "PROBLEM.INSTANCE_SEG.DATA_CHANNELS_EXTRA_OPTS for channel 'Db' can only have 'val_type', 'act' and 'mask_values' keys"
                    )
                val_type = dst.get("Db", {}).get("val_type", 'norm')
                act = dst.get("Db", {}).get("act", "")
                if act == "" and val_type == "norm":
                    act = "sigmoid"
                # Omnipose trains the distance field over the whole image (background = -dist_bg), so the
                # loss must not be masked to foreground; other Db modes keep the foreground-only default.
                dst["Db"] = {
                    "val_type": val_type,
                    "act": act,
                    "mask_values": dst.get("Db", {}).get("mask_values", val_type != "omnipose"),
                }
            # Dc — center/skeleton distance-to-center
            if "Dc" in chs:
                if "Dc" in dst:
                    assert [x for x in dst["Dc"].keys() if x not in ["type", "norm", "mask_values"]] == [], (
                        "PROBLEM.INSTANCE_SEG.DATA_CHANNELS_EXTRA_OPTS for channel 'Dc' can only have 'type', 'norm' and 'mask_values' keys"
                    )
                dst["Dc"] = {
                    "type": dst.get("Dc", {}).get("type", "centroid"),
                    "norm": dst.get("Dc", {}).get("norm", True),
                    "mask_values": dst.get("Dc", {}).get("mask_values", True),
                }

            # Dn — normal / inverted distances
            if "Dn" in chs:
                if "Dn" in dst:
                    assert [x for x in dst["Dn"].keys() if x not in ["closing_size", "norm", "mask_values", "decline_power"]] == [], (
                        "PROBLEM.INSTANCE_SEG.DATA_CHANNELS_EXTRA_OPTS for channel 'Dn' can only have 'closing_size', 'norm', 'mask_values' and 'decline_power' keys"
                    )
                dst["Dn"] = {
                    "closing_size": dst.get("Dn", {}).get("closing_size", 3),
                    "norm": dst.get("Dn", {}).get("norm", True),
                    "mask_values": dst.get("Dn", {}).get("mask_values", True),
                    "decline_power": dst.get("Dn", {}).get("decline_power", 3),
                }

            # D — signed distance (global)
            if "D" in chs:
                if "D" in dst:
                    assert [x for x in dst["D"].keys() if x not in ["act"]] == [], (
                        "PROBLEM.INSTANCE_SEG.DATA_CHANNELS_EXTRA_OPTS for channel 'D' can only have 'act' key"
                    )
                dst["D"] = {
                    "act": dst.get("D", {}).get("act", "tanh"),
                }

            # R — star-convex/radial distances
            if "R" in chs:
                if "R" in dst:
                    assert [x for x in dst["R"].keys() if x not in ["nrays", "mask_values"]] == [], (
                        "PROBLEM.INSTANCE_SEG.DATA_CHANNELS_EXTRA_OPTS for channel 'R' can only have 'nrays' and 'mask_values' keys"
                    )
                nrays = dst.get("R", {}).get("nrays", "")
                if nrays == "":
                    nrays = 32 if cfg.PROBLEM.NDIM == "2D" else 96
                dst["R"] = {
                    "nrays": nrays,
                    "mask_values": dst.get("R", {}).get("mask_values", True),
                }

            # T — touching thickness
            if "T" in chs:
                if "T" in dst:
                    assert [x for x in dst["T"].keys() if x not in ["thickness"]] == [], (
                        "PROBLEM.INSTANCE_SEG.DATA_CHANNELS_EXTRA_OPTS for channel 'T' can only have 'thickness' key"
                    )
                dst["T"] = {
                    "thickness": dst.get("T", {}).get("thickness", 2),
                }

            # A — pixel/voxel affinities (fixed: removed invalid 'mode')
            if "A" in chs:
                if "A" in dst:
                    assert [x for x in dst["A"].keys() if x not in ["z_affinities", "y_affinities", "x_affinities", "widen_borders", "units"]] == [], (
                        "PROBLEM.INSTANCE_SEG.DATA_CHANNELS_EXTRA_OPTS for channel 'A' can only have 'z_affinities', 'y_affinities', 'x_affinities', 'widen_borders' and 'units' keys"
                    )
                dst["A"] = {
                    "z_affinities": dst.get("A", {}).get("z_affinities", [1]),
                    "y_affinities": dst.get("A", {}).get("y_affinities", [1]),
                    "x_affinities": dst.get("A", {}).get("x_affinities", [1]),
                    "widen_borders": dst.get("A", {}).get("widen_borders", 1),
                    "units": dst.get("A", {}).get("units", "voxel"),  # 'voxel' or 'physical_nm'
                }
                # # If you want the SNEMI3D setup, uncomment:
                # dst["A"] = {
                #     "z_affinities": dst.get("A", {}).get("z_affinities", [1, 2, 3, 4]),
                #     "y_affinities": dst.get("A", {}).get("y_affinities", [1, 3, 9, 27]),
                #     "x_affinities": dst.get("A", {}).get("x_affinities", [1, 3, 9, 27]),
                #     "widen_borders": dst.get("A", {}).get("widen_borders", 1),
                # }

            # E — learned per-pixel features
            if "E_offset" in chs:
                if "E_offset" in dst:
                    assert [x for x in dst["E_offset"].keys() if x not in ["center_mode", "medoid_max_points"]] == [], (
                        "PROBLEM.INSTANCE_SEG.DATA_CHANNELS_EXTRA_OPTS for channel 'E_offset' can only have 'center_mode' and 'medoid_max_points' keys"
                    )
                dst["E_offset"] = {
                    "center_mode": dst.get("E_offset", {}).get("center_mode", "medoid"),
                    "medoid_max_points": dst.get("E_offset", {}).get("medoid_max_points", 10000),
                }
                dst["E_sigma"] = {}
                dst["E_seediness"] = {}
            
            # M — legacy mask (foreground + contours)
            if "M" in chs:
                dst["M"] = {}

            opts.extend(["PROBLEM.INSTANCE_SEG.DATA_CHANNELS_EXTRA_OPTS", [dst]])

            # Add extra weight map channel if requested
            assert cfg.PROBLEM.INSTANCE_SEG.BORDER_EXTRA_WEIGHTS in ["unet-like", ""], "'PROBLEM.INSTANCE_SEG.BORDER_EXTRA_WEIGHTS' not in ['unet-like', '']"
            if cfg.PROBLEM.INSTANCE_SEG.BORDER_EXTRA_WEIGHTS == "unet-like" and "We" not in instance_channels:
                instance_channels.append("We")

            # Carry the raw instance labels as an 'I' channel whenever a geometry-derived target must be
            # recomputed from the augmented labels (see instance_channel_needs_regen): directional
            # (flows Gv/Gh/Gz, HoVer H/V/Z, rays R, affinities A) or absolute-scale (raw/omnipose Db,
            # unnormalized Dc/Dn) channels are corrupted by warping. 'I' is appended last (dropped before
            # the model, carries no loss) so removing it shifts no other index.
            _extra_opts = cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS_EXTRA_OPTS[0]
            if any(instance_channel_needs_regen(ch, _extra_opts) for ch in instance_channels) \
                    and "I" not in instance_channels:
                instance_channels.append("I")

            # Create unique folder names for instance segmentation channel masks
            # depending on the channels and their options
            suffix = ""
            dst = cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS_EXTRA_OPTS[0]
            for ch in instance_channels:
                suffix += f"_{ch}"
                for entry in dst.get(ch, {}):
                    eval = str(dst[ch][entry]).replace(" ", "").replace("[", "").replace("]", "").replace("(", "").replace(")", "").replace(",", "-")
                    suffix += f".{entry}-{eval}"
            # Derive the base directory from GT_PATH/PATH (the same source update_dependencies uses)
            # instead of INSTANCE_CHANNELS_MASK_DIR, which may already carry the suffix from a previous
            # check_configuration call. This keeps the appending idempotent when check_configuration
            # runs more than once on the same cfg (e.g. after loading a checkpoint or a BMZ model).
            train_base = cfg.DATA.TRAIN.PATH if cfg.DATA.TRAIN.INPUT_ZARR_MULTIPLE_DATA else cfg.DATA.TRAIN.GT_PATH
            val_base = cfg.DATA.VAL.PATH if cfg.DATA.VAL.INPUT_ZARR_MULTIPLE_DATA else cfg.DATA.VAL.GT_PATH
            test_base = cfg.DATA.TEST.PATH if cfg.DATA.TEST.INPUT_ZARR_MULTIPLE_DATA else cfg.DATA.TEST.GT_PATH
            train_channel_mask_dir = train_base + suffix
            opts.extend(["DATA.TRAIN.INSTANCE_CHANNELS_MASK_DIR", train_channel_mask_dir])
            val_channel_mask_dir = val_base + suffix
            opts.extend(["DATA.VAL.INSTANCE_CHANNELS_MASK_DIR", val_channel_mask_dir])
            test_channel_mask_dir = test_base + suffix
            opts.extend(["DATA.TEST.INSTANCE_CHANNELS_MASK_DIR", test_channel_mask_dir])

            replace_channels = False
            if instance_channels != original_instance_channels:
                replace_channels = True
                print("Updated instance segmentation data channels (added 'We'/'I'). Before: ", original_instance_channels, " . After: ", instance_channels)
            
            if "E" in instance_channels and cfg.PROBLEM.INSTANCE_SEG.TYPE == "regular":
                replace_channels = True
                idx = instance_channels.index("E")
                instance_channels[idx+1:idx+1] = ["E_offset", "E_sigma", "E_seediness"] 
                instance_channels.remove("E")
                print("Expanded 'E' channel into 'E_offset', 'E_sigma' and 'E_seediness' channels.")

            if replace_channels:
                opts.extend([ "PROBLEM.INSTANCE_SEG.DATA_CHANNELS", instance_channels])
            
            if "Gv" in instance_channels:
                gradient_type = dst.get("Gv", {}).get("gradient_type", "cellpose")
                # The flow gradient strategy selects both the GT generation and the post-processing
                # (Cellpose vs Omnipose). Omnipose reconstruction needs the predicted distance field, so a
                # 'Db' channel built with val_type 'omnipose' must accompany omnipose flows.
                if gradient_type == "omnipose":
                    if "Db" not in instance_channels or dst.get("Db", {}).get("val_type") != "omnipose":
                        raise ValueError(
                            "Omnipose flows (DATA_CHANNELS_EXTRA_OPTS[0]['Gv']['gradient_type'] == 'omnipose') require a "
                            "'Db' distance channel with DATA_CHANNELS_EXTRA_OPTS[0]['Db']['val_type'] == 'omnipose'."
                        )

        else: # synapses
            chs = cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS
            dst = cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS_EXTRA_OPTS[0]

            # F and B — foreground and background
            for ch in ("F_pre", "F_post", "F_cleft"):
                if ch in chs:
                    if ch in dst:
                        assert [x for x in dst[ch].keys() if x not in ["dilation"]] == [], (
                            "PROBLEM.INSTANCE_SEG.DATA_CHANNELS_EXTRA_OPTS for channel '{}' can only have 'dilation' key not {}".format(ch, [x for x in dst[ch].keys() if x not in ["dilation"]])
                        )
                    dst[ch] = {
                        "dilation": dst.get(ch, {}).get("dilation", [1, 3, 3]),
                    }

            # H / V / Z — distance channels group
            # Their values need to be consistent to be able to create unique folder names for the channel masks and to know whether to apply normalization by default or not, so we check them all together here.
            found_keys = {"norm": None, "act": None, "dilation": None}
            default_keys = {"norm": False, "act": "", "dilation": [3, 25, 25]}
            for ch in ("Z", "V", "H"):
                for key in found_keys.keys():
                    if ch in chs and ch in dst and key in dst[ch]:
                        if found_keys[key] is not None and dst[ch][key] != found_keys[key]:
                            raise ValueError(f"If channel '{ch}' has '{key}' set to {dst[ch][key]}, all other distance channels need to have the same value for '{key}' (currently {found_keys[key]})")
                        else:
                            found_keys[key] = dst[ch][key]

            # Set all the values to the same for all distance channels
            for ch in ("Z", "V", "H"):
                dst[ch] = {
                    "norm": found_keys["norm"] if found_keys["norm"] is not None else default_keys["norm"],
                    "act": found_keys["act"] if found_keys["act"] is not None else default_keys["act"],
                    "dilation": found_keys["dilation"] if found_keys["dilation"] is not None else default_keys["dilation"],
                }

            # Create unique folder names for instance segmentation channel masks
            # depending on the channels and their options
            suffix = ""
            dst = cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS_EXTRA_OPTS[0]
            for ch in [x for x in instance_channels if x in ["F_pre", "F_post", "F_cleft", "Z"]]:
                suffix += f"_{ch}" if ch != "Z" else "_ZVH"
                for entry in dst.get(ch, {}):
                    # These do not affect the values in the channel masks so we ignore them for the unique folder name creation
                    if entry not in ["act", "mask_values"]: 
                        eval = str(dst[ch][entry]).replace(" ", "").replace("[", "").replace("]", "").replace("(", "").replace(")", "").replace(",", "-")
                        suffix += f".{entry}-{eval}"

            # Derive the base directory from GT_PATH/PATH (the same source update_dependencies uses)
            # instead of INSTANCE_CHANNELS_MASK_DIR, which may already carry the suffix from a previous
            # check_configuration call. This keeps the appending idempotent when check_configuration
            # runs more than once on the same cfg (e.g. after loading a checkpoint or a BMZ model).
            train_base = cfg.DATA.TRAIN.PATH if cfg.DATA.TRAIN.INPUT_ZARR_MULTIPLE_DATA else cfg.DATA.TRAIN.GT_PATH
            val_base = cfg.DATA.VAL.PATH if cfg.DATA.VAL.INPUT_ZARR_MULTIPLE_DATA else cfg.DATA.VAL.GT_PATH
            test_base = cfg.DATA.TEST.PATH if cfg.DATA.TEST.INPUT_ZARR_MULTIPLE_DATA else cfg.DATA.TEST.GT_PATH
            train_channel_mask_dir = train_base + suffix
            opts.extend(["DATA.TRAIN.INSTANCE_CHANNELS_MASK_DIR", train_channel_mask_dir])
            val_channel_mask_dir = val_base + suffix
            opts.extend(["DATA.VAL.INSTANCE_CHANNELS_MASK_DIR", val_channel_mask_dir])
            test_channel_mask_dir = test_base + suffix
            opts.extend(["DATA.TEST.INSTANCE_CHANNELS_MASK_DIR", test_channel_mask_dir])

        effective_channels_per_head = list(cfg.PROBLEM.INSTANCE_SEG.CHANNELS_PER_HEAD_INFO)

        if cfg.PROBLEM.INSTANCE_SEG.SEPARATED_DECODERS_PER_HEAD and len(effective_channels_per_head) < 2 and len(instance_channels) > 1:
            raise ValueError(
                f"'PROBLEM.INSTANCE_SEG.SEPARATED_DECODERS_PER_HEAD' is True but "
                f"'PROBLEM.INSTANCE_SEG.CHANNELS_PER_HEAD_INFO' has only {len(effective_channels_per_head)} "
                f"entr{'y' if len(effective_channels_per_head) == 1 else 'ies'}, so no decoder separation can occur. "
                f"Set 'PROBLEM.INSTANCE_SEG.CHANNELS_PER_HEAD_INFO' to a list with at least 2 entries whose values "
                f"sum to the number of output channels ({len(instance_channels)} or more if any "
                f"channel expands, e.g. 'R' into rays or 'E_*' into per-axis offsets/sigmas)."
            )

        if cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS_LOSSES == []:
            if not channel_loss_set:
                losses = []
                for ch in instance_channels:
                    if ch in ["F", "B", "C", "P", "T", "A", "M", "F_pre", "F_post", "F_cleft"]:
                        losses.append("bce")
                    elif ch in ["Gv", "Gh", "Gz", "D"]:
                        losses.append("mse")
                    elif ch in ["Z", "V", "H", "Db", "Dc", "Dn", "R"]:
                        losses.append("l1")
                    elif ch in ["E_offset", "E_sigma", "E_seediness"]:
                        losses.append("embedseg")
                    elif ch in ["We"]:
                        continue  # no loss for extra weight map
                    elif ch in ["I"]:
                        continue  # no loss: dropped by the generator before the model
                    else:
                        raise ValueError(f"Unknown instance segmentation data channel '{ch}'")

                if len(losses) > 0:
                    opts.extend(["PROBLEM.INSTANCE_SEG.DATA_CHANNELS_LOSSES", losses])
        else:
            assert len(cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS_LOSSES) == len([x for x in instance_channels if x not in ("We", "I")]), "'PROBLEM.INSTANCE_SEG.DATA_CHANNELS_LOSSES' must have the same length as 'PROBLEM.INSTANCE_SEG.DATA_CHANNELS'"
            for loss in cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS_LOSSES:
                assert loss in ["bce", "ce", "mse", "l1", "mae", "embedseg"], "'PROBLEM.INSTANCE_SEG.DATA_CHANNELS_LOSSES' can only have values in ['bce', 'mse', 'l1', 'ce', 'embedseg']"

        if (
            len(cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNEL_WEIGHTS) != channels_provided 
            and (cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNEL_WEIGHTS == (1, 1) or cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNEL_WEIGHTS == (1,))
            and "E" not in cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS
        ):
            opts.extend(
                [
                    "PROBLEM.INSTANCE_SEG.DATA_CHANNEL_WEIGHTS",
                    (1,) * channels_provided,
                ]
            )

    for phase in ["TRAIN", "VAL", "TEST"]:
        if getattr(cfg.DATA, phase).FILTER_SAMPLES.ENABLE:
            if not (
                len(getattr(cfg.DATA, phase).FILTER_SAMPLES.PROPS)
                == len(getattr(cfg.DATA, phase).FILTER_SAMPLES.VALUES)
                == len(getattr(cfg.DATA, phase).FILTER_SAMPLES.SIGNS)
            ):
                raise ValueError(
                    "'DATA.TRAIN.FILTER_SAMPLES.PROPS', 'DATA.TRAIN.FILTER_SAMPLES.VALUES' and "
                    "'DATA.TRAIN.FILTER_SAMPLES.SIGNS' need to have same length"
                )
            foreground_filter_requested = any(
                [True for cond in getattr(cfg.DATA, phase).FILTER_SAMPLES.PROPS if "foreground" in cond]
            )
            if foreground_filter_requested:
                if cfg.PROBLEM.TYPE not in ["SEMANTIC_SEG", "INSTANCE_SEG", "DETECTION"]:
                    raise ValueError(
                        "'foreground' property can only be used in SEMANTIC_SEG, INSTANCE_SEG and DETECTION workflows"
                    )

            target_required = any(
                [
                    True
                    for cond in getattr(cfg.DATA, phase).FILTER_SAMPLES.PROPS
                    if cond
                    in [
                        "foreground",
                        "target_mean",
                        "target_min",
                        "target_max",
                        "diff",
                        "diff_by_min_max_ratio",
                        "diff_by_target_min_max_ratio",
                    ]
                ]
            )
            if target_required and cfg.PROBLEM.TYPE not in ["DENOISING", "SELF_SUPERVISED"]:
                raise ValueError(
                    "Target data is required to apply some of the filters you selected, i.e. the property is one of ['foreground', 'target_mean', 'target_min', 'target_max', 'diff', 'diff_by_min_max_ratio', 'diff_by_target_min_max_ratio']. Provided is {} . This is not possible in 'DENOISING', 'SELF_SUPERVISED' workflows as no target data is required".format(
                        getattr(cfg.DATA, phase).FILTER_SAMPLES.PROPS
                    )
                )

            if target_required and phase == "TEST" and not cfg.DATA.TEST.LOAD_GT and not cfg.DATA.TEST.USE_VAL_AS_TEST:
                raise ValueError(
                    "['foreground', 'target_mean', 'target_min', 'target_max', 'diff', 'diff_by_min_max_ratio', 'diff_by_target_min_max_ratio'] properties can not be used for filtering when test ground truth is not provided"
                )

            if len(getattr(cfg.DATA, phase).FILTER_SAMPLES.PROPS) == 0:
                raise ValueError(
                    "'DATA.TRAIN.FILTER_SAMPLES.PROPS' can not be an empty list when "
                    "'DATA.TRAIN.FILTER_SAMPLES.ENABLE' is enabled"
                )

            for i in range(len(getattr(cfg.DATA, phase).FILTER_SAMPLES.PROPS)):
                if not isinstance(
                    getattr(cfg.DATA, phase).FILTER_SAMPLES.PROPS[i],
                    list,
                ):
                    raise ValueError(
                        "'DATA.TRAIN.FILTER_SAMPLES.PROPS' need to be a list of list. E.g. [ ['mean'], ['min', 'max'] ]"
                    )
                if not isinstance(
                    getattr(cfg.DATA, phase).FILTER_SAMPLES.VALUES[i],
                    list,
                ):
                    raise ValueError(
                        "'DATA.TRAIN.FILTER_SAMPLES.VALUES' need to be a list of list. E.g. [ [10], [15, 3] ]"
                    )
                if not isinstance(
                    getattr(cfg.DATA, phase).FILTER_SAMPLES.SIGNS[i],
                    list,
                ):
                    raise ValueError(
                        "'DATA.TRAIN.FILTER_SAMPLES.SIGNS' need to be a list of list. E.g. [ ['gt'], ['le', 'gt'] ]"
                    )

                if not (
                    len(getattr(cfg.DATA, phase).FILTER_SAMPLES.PROPS[i])
                    == len(getattr(cfg.DATA, phase).FILTER_SAMPLES.VALUES[i])
                    == len(getattr(cfg.DATA, phase).FILTER_SAMPLES.SIGNS[i])
                ):
                    raise ValueError(
                        "'DATA.TRAIN.FILTER_SAMPLES.PROPS', 'DATA.TRAIN.FILTER_SAMPLES.VALUES' and "
                        "'DATA.TRAIN.FILTER_SAMPLES.SIGNS' need to have same length"
                    )

                # Check for unique values
                if (
                    len(
                        [
                            item
                            for item, count in collections.Counter(
                                getattr(cfg.DATA, phase).FILTER_SAMPLES.PROPS[i]
                            ).items()
                            if count > 1
                        ]
                    )
                    > 0
                ):
                    raise ValueError("Non repeated values are allowed in 'DATA.TRAIN.FILTER_SAMPLES'")
                for j in range(len(getattr(cfg.DATA, phase).FILTER_SAMPLES.PROPS[i])):
                    if getattr(cfg.DATA, phase).FILTER_SAMPLES.PROPS[i][j] not in [
                        "foreground",
                        "mean",
                        "min",
                        "max",
                        "target_mean",
                        "target_min",
                        "target_max",
                        "diff",
                        "diff_by_min_max_ratio",
                        "diff_by_target_min_max_ratio",
                    ]:
                        raise ValueError(
                            "'DATA.TRAIN.FILTER_SAMPLES.PROPS' can only be one among these: ['foreground', 'mean', 'min', 'max', 'target_mean', 'target_min', 'target_max', 'diff', 'diff_by_min_max_ratio', 'diff_by_target_min_max_ratio']"
                        )
                    if getattr(cfg.DATA, phase).FILTER_SAMPLES.PROPS[i][j] in [
                        "diff",
                        "diff_by_min_max_ratio",
                        "diff_by_target_min_max_ratio",
                    ]:
                        if cfg.PROBLEM.TYPE == "SUPER_RESOLUTION":
                            raise ValueError(
                                "'DATA.TRAIN.FILTER_SAMPLES.PROPS' can not have a condition between ['diff', 'diff_by_min_max_ratio', 'diff_by_target_min_max_ratio'] in super-resolution workflow"
                            )
                        if phase == "TEST" and not cfg.DATA.TEST.LOAD_GT:
                            raise ValueError(
                                "'DATA.TRAIN.FILTER_SAMPLES.PROPS' can not have a condition between ['diff', 'diff_by_min_max_ratio', 'diff_by_target_min_max_ratio'] for test data if 'DATA.TEST.LOAD_GT' is False"
                            )
                    if getattr(cfg.DATA, phase).FILTER_SAMPLES.SIGNS[i][j] not in [
                        "gt",
                        "ge",
                        "lt",
                        "le",
                    ]:
                        raise ValueError(
                            "'DATA.TRAIN.FILTER_SAMPLES.SIGNS' can only be one among these: ['gt', 'ge', 'lt', 'le']"
                        )
                    if getattr(cfg.DATA, phase).FILTER_SAMPLES.PROPS[i][j] == "foreground" and not check_value(
                        getattr(cfg.DATA, phase).FILTER_SAMPLES.VALUES[i][j]
                    ):
                        raise ValueError(
                            "'foreground' property value can only be in [0, 1] range (check 'DATA.TRAIN.FILTER_SAMPLES.VALUES' values)"
                        )

    if len(cfg.DATA.TRAIN.RESOLUTION) == 1 and cfg.DATA.TRAIN.RESOLUTION[0] == -1:
        opts.extend(["DATA.TRAIN.RESOLUTION", (1,) * dim_count])
    if len(cfg.DATA.VAL.RESOLUTION) == 1 and cfg.DATA.VAL.RESOLUTION[0] == -1:
        opts.extend(["DATA.VAL.RESOLUTION", (1,) * dim_count])
    if len(cfg.DATA.TEST.RESOLUTION) == 1 and cfg.DATA.TEST.RESOLUTION[0] == -1:
        opts.extend(["DATA.TEST.RESOLUTION", (1,) * dim_count])

    if cfg.TEST.POST_PROCESSING.REPARE_LARGE_BLOBS_SIZE != -1:
        if cfg.PROBLEM.TYPE != "INSTANCE_SEG":
            raise ValueError(
                "'TEST.POST_PROCESSING.REPARE_LARGE_BLOBS_SIZE' can only be set when 'PROBLEM.TYPE' is 'INSTANCE_SEG'"
            )
        if set(cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS) != {"F","P"}:
            raise ValueError(
                "'TEST.POST_PROCESSING.REPARE_LARGE_BLOBS_SIZE' only makes sense when 'PROBLEM.INSTANCE_SEG.DATA_CHANNELS' is ['F','P']"
            )
    if cfg.TEST.POST_PROCESSING.DET_WATERSHED and cfg.PROBLEM.TYPE != "DETECTION":
        raise ValueError("'TEST.POST_PROCESSING.DET_WATERSHED' can only be set when 'PROBLEM.TYPE' is 'DETECTION'")
    if cfg.TEST.POST_PROCESSING.DET_WATERSHED:
        if not isinstance(cfg.TEST.POST_PROCESSING.DET_WATERSHED_FIRST_DILATION, list):
            raise ValueError("'TEST.POST_PROCESSING.DET_WATERSHED_FIRST_DILATION' needs to be a list")
        if any(y == -1 for y in cfg.TEST.POST_PROCESSING.DET_WATERSHED_FIRST_DILATION):
            raise ValueError(
                "Please set 'TEST.POST_PROCESSING.DET_WATERSHED_FIRST_DILATION' when using 'TEST.POST_PROCESSING.DET_WATERSHED'"
            )
        if len(cfg.TEST.POST_PROCESSING.DET_WATERSHED_FIRST_DILATION) != dim_count:
            raise ValueError(
                "'TEST.POST_PROCESSING.DET_WATERSHED_FIRST_DILATION' needs to be of dimension {} for {} problem".format(
                    dim_count, cfg.PROBLEM.NDIM
                )
            )
        if cfg.TEST.POST_PROCESSING.DET_WATERSHED_DONUTS_CLASSES != [-1]:
            if len(cfg.TEST.POST_PROCESSING.DET_WATERSHED_DONUTS_CLASSES) > cfg.DATA.N_CLASSES:
                raise ValueError(
                    "'TEST.POST_PROCESSING.DET_WATERSHED_DONUTS_CLASSES' length can't be greater than 'DATA.N_CLASSES'"
                )
            if np.max(cfg.TEST.POST_PROCESSING.DET_WATERSHED_DONUTS_CLASSES) > cfg.DATA.N_CLASSES:
                raise ValueError(
                    "'TEST.POST_PROCESSING.DET_WATERSHED_DONUTS_CLASSES' can not have a class number greater than 'DATA.N_CLASSES'"
                )
            min_class = np.min(cfg.TEST.POST_PROCESSING.DET_WATERSHED_DONUTS_CLASSES)
            if not all(
                cfg.TEST.POST_PROCESSING.DET_WATERSHED_DONUTS_CLASSES
                == np.array(
                    range(
                        min_class,
                        len(cfg.TEST.POST_PROCESSING.DET_WATERSHED_DONUTS_CLASSES) + 1,
                    )
                )
            ):
                raise ValueError(
                    "'TEST.POST_PROCESSING.DET_WATERSHED_DONUTS_CLASSES' must be consecutive, e.g [1,2,3,4..]"
                )
            if len(cfg.TEST.POST_PROCESSING.DET_WATERSHED_DONUTS_PATCH) != dim_count:
                raise ValueError(
                    "'TEST.POST_PROCESSING.DET_WATERSHED_DONUTS_PATCH' needs to be of dimension {} for {} problem".format(
                        dim_count, cfg.PROBLEM.NDIM
                    )
                )

    if not (
        len(cfg.TEST.POST_PROCESSING.MEASURE_PROPERTIES.REMOVE_BY_PROPERTIES.PROPS)
        == len(cfg.TEST.POST_PROCESSING.MEASURE_PROPERTIES.REMOVE_BY_PROPERTIES.VALUES)
        == len(cfg.TEST.POST_PROCESSING.MEASURE_PROPERTIES.REMOVE_BY_PROPERTIES.SIGNS)
    ):
        raise ValueError(
            "'TEST.POST_PROCESSING.MEASURE_PROPERTIES.REMOVE_BY_PROPERTIES.PROPS', 'TEST.POST_PROCESSING.MEASURE_PROPERTIES.REMOVE_BY_PROPERTIES.VALUES' and "
            "'TEST.POST_PROCESSING.MEASURE_PROPERTIES.REMOVE_BY_PROPERTIES.SIGNS' need to have same length"
        )

    if cfg.TEST.POST_PROCESSING.MEASURE_PROPERTIES.ENABLE:
        properties = cfg.TEST.POST_PROCESSING.MEASURE_PROPERTIES.EXTRA_PROPS
        if properties != []:
            # Allowed regionprops attributes (from skimage.measure.regionprops)
            VALID_REGIONPROPS = {
                "area", "area_bbox", "area_convex", "area_filled",
                "axis_major_length", "axis_minor_length", "bbox", "centroid",
                "centroid_local", "centroid_weighted", "centroid_weighted_local",
                "coords_scaled", "coords", "eccentricity", "equivalent_diameter_area",
                "euler_number", "extent", "feret_diameter_max", "image",
                "image_convex", "image_filled", "image_intensity", "inertia_tensor",
                "inertia_tensor_eigvals", "intensity_max", "intensity_mean",
                "intensity_min", "intensity_std", "label", "moments",
                "moments_central", "moments_hu", "moments_normalized",
                "moments_weighted", "moments_weighted_central", "moments_weighted_hu",
                "moments_weighted_normalized", "num_pixels", "orientation",
                "perimeter", "perimeter_crofton", "slice", "solidity",
            }
            assert set(properties).issubset(VALID_REGIONPROPS), f"Invalid properties found: {set(properties) - VALID_REGIONPROPS}"
            opts.extend(["TEST.POST_PROCESSING.MEASURE_PROPERTIES.EXTRA_PROPS", list(set(cfg.TEST.POST_PROCESSING.MEASURE_PROPERTIES.EXTRA_PROPS))])

        if cfg.TEST.POST_PROCESSING.MEASURE_PROPERTIES.REMOVE_BY_PROPERTIES.ENABLE:
            if cfg.PROBLEM.TYPE not in ["INSTANCE_SEG", "DETECTION"]:
                raise ValueError(
                    "'TEST.POST_PROCESSING.MEASURE_PROPERTIES.REMOVE_BY_PROPERTIES.PROPS' can only be used in INSTANCE_SEG and DETECTION workflows"
                )

            if len(cfg.TEST.POST_PROCESSING.MEASURE_PROPERTIES.REMOVE_BY_PROPERTIES.PROPS) == 0:
                raise ValueError(
                    "'TEST.POST_PROCESSING.MEASURE_PROPERTIES.REMOVE_BY_PROPERTIES.PROPS' can not be an empty list when "
                    "'TEST.POST_PROCESSING.MEASURE_PROPERTIES.REMOVE_BY_PROPERTIES.ENABLE' is enabled"
                )

            for i in range(len(cfg.TEST.POST_PROCESSING.MEASURE_PROPERTIES.REMOVE_BY_PROPERTIES.PROPS)):
                if not isinstance(
                    cfg.TEST.POST_PROCESSING.MEASURE_PROPERTIES.REMOVE_BY_PROPERTIES.PROPS[i],
                    list,
                ):
                    raise ValueError(
                        "'TEST.POST_PROCESSING.MEASURE_PROPERTIES.REMOVE_BY_PROPERTIES.PROPS' need to be a list of list. E.g. [ ['circularity'], ['area', 'diameter'] ]"
                    )
                if not isinstance(
                    cfg.TEST.POST_PROCESSING.MEASURE_PROPERTIES.REMOVE_BY_PROPERTIES.VALUES[i],
                    list,
                ):
                    raise ValueError(
                        "'TEST.POST_PROCESSING.MEASURE_PROPERTIES.REMOVE_BY_PROPERTIES.VALUES' need to be a list of list. E.g. [ [10], [15, 3] ]"
                    )
                if not isinstance(
                    cfg.TEST.POST_PROCESSING.MEASURE_PROPERTIES.REMOVE_BY_PROPERTIES.SIGNS[i],
                    list,
                ):
                    raise ValueError(
                        "'TEST.POST_PROCESSING.MEASURE_PROPERTIES.REMOVE_BY_PROPERTIES.SIGNS' need to be a list of list. E.g. [ ['gt'], ['le', 'gt'] ]"
                    )

                if not (
                    len(cfg.TEST.POST_PROCESSING.MEASURE_PROPERTIES.REMOVE_BY_PROPERTIES.PROPS[i])
                    == len(cfg.TEST.POST_PROCESSING.MEASURE_PROPERTIES.REMOVE_BY_PROPERTIES.VALUES[i])
                    == len(cfg.TEST.POST_PROCESSING.MEASURE_PROPERTIES.REMOVE_BY_PROPERTIES.SIGNS[i])
                ):
                    raise ValueError(
                        "'TEST.POST_PROCESSING.MEASURE_PROPERTIES.REMOVE_BY_PROPERTIES.PROPS', 'TEST.POST_PROCESSING.MEASURE_PROPERTIES.REMOVE_BY_PROPERTIES.VALUES' and "
                        "'TEST.POST_PROCESSING.MEASURE_PROPERTIES.REMOVE_BY_PROPERTIES.SIGNS' need to have same length"
                    )

                # Check for unique values
                if (
                    len(
                        [
                            item
                            for item, count in collections.Counter(
                                cfg.TEST.POST_PROCESSING.MEASURE_PROPERTIES.REMOVE_BY_PROPERTIES.PROPS[i]
                            ).items()
                            if count > 1
                        ]
                    )
                    > 0
                ):
                    raise ValueError(
                        "Non repeated values are allowed in 'TEST.POST_PROCESSING.MEASURE_PROPERTIES.REMOVE_BY_PROPERTIES'"
                    )
                for j in range(len(cfg.TEST.POST_PROCESSING.MEASURE_PROPERTIES.REMOVE_BY_PROPERTIES.PROPS[i])):
                    if cfg.TEST.POST_PROCESSING.MEASURE_PROPERTIES.REMOVE_BY_PROPERTIES.PROPS[i][j] not in [
                        "circularity",
                        "npixels",
                        "area",
                        "diameter",
                        "elongation",
                        "sphericity",
                        "perimeter",
                    ]:
                        raise ValueError(
                            "'TEST.POST_PROCESSING.MEASURE_PROPERTIES.REMOVE_BY_PROPERTIES.PROPS' can only be one among these: ['circularity', 'npixels', 'area', 'diameter', 'elongation', 'sphericity', 'perimeter']"
                        )
                    if (
                        cfg.TEST.POST_PROCESSING.MEASURE_PROPERTIES.REMOVE_BY_PROPERTIES.PROPS[i][j]
                        == "circularity"
                        and cfg.PROBLEM.NDIM != "2D"
                    ):
                        raise ValueError(
                            "'circularity' property can only be measured in 2D images. Delete it from 'TEST.POST_PROCESSING.MEASURE_PROPERTIES.REMOVE_BY_PROPERTIES.PROPS'. "
                            "'circularity'-kind property in 3D is 'sphericity'"
                        )
                    if (
                        cfg.TEST.POST_PROCESSING.MEASURE_PROPERTIES.REMOVE_BY_PROPERTIES.PROPS[i][j] == "sphericity"
                        and cfg.PROBLEM.NDIM != "3D"
                    ):
                        raise ValueError(
                            "'sphericity' property can only be measured in 3D images. Delete it from 'TEST.POST_PROCESSING.MEASURE_PROPERTIES.REMOVE_BY_PROPERTIES.PROPS'. "
                            "'sphericity'-kind property in 2D is 'circularity'"
                        )
                    if cfg.TEST.POST_PROCESSING.MEASURE_PROPERTIES.REMOVE_BY_PROPERTIES.SIGNS[i][j] not in [
                        "gt",
                        "ge",
                        "lt",
                        "le",
                    ]:
                        raise ValueError(
                            "'TEST.POST_PROCESSING.MEASURE_PROPERTIES.REMOVE_BY_PROPERTIES.SIGNS' can only be one among these: ['gt', 'ge', 'lt', 'le']"
                        )
                    if cfg.TEST.POST_PROCESSING.MEASURE_PROPERTIES.REMOVE_BY_PROPERTIES.PROPS[i][
                        j
                    ] == "circularity" and not check_value(
                        cfg.TEST.POST_PROCESSING.MEASURE_PROPERTIES.REMOVE_BY_PROPERTIES.VALUES[i][j]
                    ):
                        raise ValueError(
                            "Circularity can only have values in [0, 1] range (check  'TEST.POST_PROCESSING.MEASURE_PROPERTIES.REMOVE_BY_PROPERTIES.VALUES' values)"
                        )

    if cfg.PROBLEM.TYPE != "INSTANCE_SEG":
        if cfg.TEST.POST_PROCESSING.VORONOI_ON_MASK:
            raise ValueError("'TEST.POST_PROCESSING.VORONOI_ON_MASK' can only be enabled in a 'INSTANCE_SEG' problem")

    if cfg.TEST.POST_PROCESSING.DET_WATERSHED and cfg.PROBLEM.TYPE != "DETECTION":
        raise ValueError("'TEST.POST_PROCESSING.DET_WATERSHED' can only be set when 'PROBLEM.TYPE' is 'DETECTION'")

    if cfg.TEST.POST_PROCESSING.MEDIAN_FILTER:
        if len(cfg.TEST.POST_PROCESSING.MEDIAN_FILTER_AXIS) == 0:
            raise ValueError(
                "Configure 'TEST.POST_PROCESSING.MEDIAN_FILTER_AXIS' as 'TEST.POST_PROCESSING.MEDIAN_FILTER' is enabled"
            )

        if len(cfg.TEST.POST_PROCESSING.MEDIAN_FILTER_SIZE) == 0:
            raise ValueError(
                "Configure 'TEST.POST_PROCESSING.MEDIAN_FILTER_SIZE' as 'TEST.POST_PROCESSING.MEDIAN_FILTER' is enabled"
            )

        assert len(cfg.TEST.POST_PROCESSING.MEDIAN_FILTER_AXIS) == len(
            cfg.TEST.POST_PROCESSING.MEDIAN_FILTER_SIZE
        ), "'TEST.POST_PROCESSING.MEDIAN_FILTER_AXIS' and 'TEST.POST_PROCESSING.MEDIAN_FILTER_SIZE' lenght must be the same"

        if len(cfg.TEST.POST_PROCESSING.MEDIAN_FILTER_AXIS) > 0 and cfg.PROBLEM.TYPE not in [
            "SEMANTIC_SEG",
            "INSTANCE_SEG",
            "DETECTION",
        ]:
            raise ValueError(
                "'TEST.POST_PROCESSING.MEDIAN_FILTER_AXIS' can only be used when 'PROBLEM.TYPE' is among "
                "['SEMANTIC_SEG', 'INSTANCE_SEG', 'DETECTION']"
            )

        for f in cfg.TEST.POST_PROCESSING.MEDIAN_FILTER_AXIS:
            if cfg.PROBLEM.NDIM == "2D" and "z" in f and not cfg.TEST.MODEL_2D_ON_3D.ENABLE:
                raise ValueError(
                    "In 2D z axis filtering can not be done unless 'TEST.MODEL_2D_ON_3D.ENABLE' is selected. "
                    "So, please, remove it from 'TEST.POST_PROCESSING.MEDIAN_FILTER_AXIS'"
                )
            if f not in ["xy", "yx", "zy", "yz", "zx", "xz", "z"]:
                raise ValueError(
                    "'TEST.POST_PROCESSING.MEDIAN_FILTER_AXIS' options are ['xy', 'yx', 'zy', 'yz', 'zx', 'xz', 'z']"
                )

    # First update is done here as some checks from this point need to have those updates
    if len(opts) > 0:
        cfg.merge_from_list(opts)
        opts = []

    #### General checks ####
    assert cfg.PROBLEM.NDIM in ["2D", "3D"], "Problem needs to be '2D' or '3D'"
    assert cfg.PROBLEM.TYPE in [
        "SEMANTIC_SEG",
        "INSTANCE_SEG",
        "CLASSIFICATION",
        "DETECTION",
        "DENOISING",
        "SUPER_RESOLUTION",
        "SELF_SUPERVISED",
        "IMAGE_TO_IMAGE",
    ], "PROBLEM.TYPE not in ['SEMANTIC_SEG', 'INSTANCE_SEG', 'CLASSIFICATION', 'DETECTION', 'DENOISING', 'SUPER_RESOLUTION', 'SELF_SUPERVISED', 'IMAGE_TO_IMAGE']"

    if cfg.PROBLEM.TRACKING.ENABLE:
        from biapy.models.trackastra import PRETRAINED_TRACKASTRA

        if cfg.PROBLEM.TYPE != "INSTANCE_SEG":
            raise ValueError("'PROBLEM.TRACKING.ENABLE' requires 'PROBLEM.TYPE' = 'INSTANCE_SEG'")
        if cfg.PROBLEM.TRACKING.LINKER_MODEL not in PRETRAINED_TRACKASTRA:
            raise ValueError(f"'PROBLEM.TRACKING.LINKER_MODEL' must be one of {list(PRETRAINED_TRACKASTRA)}")
        if cfg.PROBLEM.NDIM == "3D" and cfg.PROBLEM.TRACKING.LINKER_MODEL == "trackastra_general_2d":
            raise ValueError("'PROBLEM.TRACKING.LINKER_MODEL' = 'trackastra_general_2d' is 2D only, use 'trackastra_ctc' in 3D")
        if cfg.TEST.BY_CHUNKS.ENABLE:
            raise ValueError("'TEST.BY_CHUNKS.ENABLE' can not be used with 'PROBLEM.TRACKING.ENABLE'")
        if check_data_paths and cfg.PROBLEM.TRACKING.GT_PATH and not os.path.isdir(cfg.PROBLEM.TRACKING.GT_PATH):
            raise ValueError(f"'PROBLEM.TRACKING.GT_PATH' not found: {cfg.PROBLEM.TRACKING.GT_PATH}")
        if cfg.PROBLEM.INSTANCE_SEG.TYPE != "regular":
            raise ValueError("'PROBLEM.TRACKING.ENABLE' requires 'PROBLEM.INSTANCE_SEG.TYPE' = 'regular'")
        if not cfg.TEST.ENABLE:
            raise ValueError("'PROBLEM.TRACKING.ENABLE' requires 'TEST.ENABLE', as the linking is done in the test phase")
        if cfg.TEST.MODEL_2D_ON_3D.ENABLE:
            raise ValueError("'TEST.MODEL_2D_ON_3D.ENABLE' can not be used with 'PROBLEM.TRACKING.ENABLE'")
        if cfg.PROBLEM.TRACKING.MASKS_PATH:
            if check_data_paths and not os.path.isdir(cfg.PROBLEM.TRACKING.MASKS_PATH):
                raise ValueError(f"'PROBLEM.TRACKING.MASKS_PATH' not found: {cfg.PROBLEM.TRACKING.MASKS_PATH}")
            if cfg.TRAIN.ENABLE or cfg.MODEL.BMZ.EXPORT.ENABLE:
                raise ValueError(
                    "'TRAIN.ENABLE' and 'MODEL.BMZ.EXPORT.ENABLE' must be False when 'PROBLEM.TRACKING.MASKS_PATH' is "
                    "set, as no model is used"
                )

    if cfg.PROBLEM.NDIM == "3D" and cfg.TEST.FULL_IMG:
        print(
            "WARNING: TEST.FULL_IMG == True while using PROBLEM.NDIM == '3D'. As 3D images are usually 'huge'"
            ", full image statistics will be disabled to avoid GPU memory overflow"
        )

    set_train_metrics = True if len(cfg.TRAIN.METRICS) == 0 else False
    set_test_metrics = True if len(cfg.TEST.METRICS) == 0 else False

    if cfg.PROBLEM.TYPE in [
        "SEMANTIC_SEG",
        "INSTANCE_SEG",
        "DETECTION",
    ]:
        if set_train_metrics:
            opts.extend(["TRAIN.METRICS", ["iou"]])
        if set_test_metrics:
            opts.extend(["TEST.METRICS", ["iou"]])

        seg_metric_options = ["iou", "dice", "accuracy"]
        assert len(cfg.TRAIN.METRICS) == 0 or all(
            [True if x.lower() in seg_metric_options else False for x in cfg.TRAIN.METRICS]
        ), f"'TRAIN.METRICS' options are {seg_metric_options} in {cfg.PROBLEM.TYPE} workflow"

        test_metric_options = seg_metric_options + (["hd95"] if cfg.PROBLEM.TYPE != "DETECTION" else [])
        assert len(cfg.TEST.METRICS) == 0 or all(
            [True if x.lower() in test_metric_options else False for x in cfg.TEST.METRICS]
        ), f"'TEST.METRICS' options are {test_metric_options} in {cfg.PROBLEM.TYPE} workflow"
        if "hd95" in [x.lower() for x in cfg.TEST.METRICS]:
            if cfg.PROBLEM.TYPE == "INSTANCE_SEG" and not cfg.TEST.MATCHING_STATS:
                print("WARNING: 'hd95' in 'TEST.METRICS' is measured per matched instance, so it needs 'TEST.MATCHING_STATS'")
            if cfg.PROBLEM.TYPE == "SEMANTIC_SEG" and cfg.TEST.BY_CHUNKS.ENABLE:
                print("WARNING: 'hd95' in 'TEST.METRICS' is not measured with 'TEST.BY_CHUNKS.ENABLE'")

        if (
            cfg.PROBLEM.TYPE == "INSTANCE_SEG"
            and "E_offset" in cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS
            and any(x.lower() != "iou" for x in list(cfg.TRAIN.METRICS) + list(cfg.TEST.METRICS))
        ):
            print(
                "WARNING: with 'E_offset' channel (EmbedSeg) only the IoU is measured, so the other metrics set in "
                "'TRAIN.METRICS'/'TEST.METRICS' will be ignored"
            )

    elif cfg.PROBLEM.TYPE in [
        "SUPER_RESOLUTION",
        "IMAGE_TO_IMAGE",
        "SELF_SUPERVISED",
    ]:
        if set_train_metrics:
            opts.extend(["TRAIN.METRICS", ["psnr", "mae", "mse", "ssim"]])
        if set_test_metrics:
            metric_default_list = ["psnr", "mae", "mse", "ssim"]
            opts.extend(["TEST.METRICS", metric_default_list])

        assert len(cfg.TRAIN.METRICS) == 0 or all(
            [True if x.lower() in ["psnr", "mae", "mse", "ssim", "pcc"] else False for x in cfg.TRAIN.METRICS]
        ), f"'TRAIN.METRICS' options are ['psnr', 'mae', 'mse', 'ssim', 'pcc'] in {cfg.PROBLEM.TYPE} workflow"
        assert len(cfg.TEST.METRICS) == 0 or all(
            [
                True if x.lower() in ["psnr", "mae", "mse", "ssim", "fid", "is", "lpips", "pcc"] else False
                for x in cfg.TEST.METRICS
            ]
        ), f"'TEST.METRICS' options are ['psnr', 'mae', 'mse', 'ssim', 'fid', 'is', 'lpips', 'pcc'] in {cfg.PROBLEM.TYPE} workflow"

        if any([True for x in cfg.TEST.METRICS if x.lower() in ["is", "fid", "lpips"]]):
            if cfg.PROBLEM.NDIM == "3D":
                raise ValueError("IS, FID and LPIPS metrics can only be measured when PROBLEM.NDIM == '2D'")
    elif cfg.PROBLEM.TYPE == "DENOISING":
        if set_train_metrics:
            opts.extend(["TRAIN.METRICS", ["mae", "mse"]])
        if set_test_metrics:
            opts.extend(["TEST.METRICS", ["mae", "mse"]])

        assert len(cfg.TRAIN.METRICS) == 0 or all(
            [True if x.lower() in ["mae", "mse"] else False for x in cfg.TRAIN.METRICS]
        ), f"'TRAIN.METRICS' options are ['mae', 'mse'] in {cfg.PROBLEM.TYPE} workflow"
        assert len(cfg.TEST.METRICS) == 0 or all(
            [True if x.lower() in ["mae", "mse"] else False for x in cfg.TEST.METRICS]
        ), f"'TEST.METRICS' options are ['mae', 'mse'] in {cfg.PROBLEM.TYPE} workflow"

    elif cfg.PROBLEM.TYPE == "CLASSIFICATION":
        if set_train_metrics:
            opts.extend(["TRAIN.METRICS", ["accuracy", "top-5-accuracy"]])
        if set_test_metrics:
            opts.extend(["TEST.METRICS", ["accuracy"]])

        assert len(cfg.TRAIN.METRICS) == 0 or all(
            [True if x.lower() in ["accuracy", "top-5-accuracy"] else False for x in cfg.TRAIN.METRICS]
        ), f"'TRAIN.METRICS' options are ['accuracy', 'top-5-accuracy'] in {cfg.PROBLEM.TYPE} workflow"
        assert len(cfg.TEST.METRICS) == 0 or all(
            [True if x.lower() in ["accuracy"] else False for x in cfg.TEST.METRICS]
        ), f"'TEST.METRICS' options is 'accuracy' in {cfg.PROBLEM.TYPE} workflow"

        if "top-5-accuracy" in [x.lower() for x in cfg.TRAIN.METRICS] and cfg.DATA.N_CLASSES < 5:
            raise ValueError("'top-5-accuracy' can only be used when DATA.N_CLASSES >= 5")

    # 'loss'/'weights' below are LOSS.TYPE/LOSS.WEIGHTS resolved to per-workflow defaults,
    # uppercased. Old-style combo strings are upgraded to list form earlier, in
    # '_convert_old_loss_type_to_list'.
    _continuous_image_names = {
        "MAE", "MSE", "PCC", "SSIM", "CHARBONNIER", "VGG", "LPIPS", "LAPLACIAN", "FFT", "RFFT", "SWT",
    }
    loss: List[str] = []
    weights: List[float] = []
    if cfg.PROBLEM.TYPE == "SEMANTIC_SEG":
        loss = [str(n).upper() for n in cfg.LOSS.TYPE] or ["CE"]
        weights = list(cfg.LOSS.WEIGHTS) or [1.0] * len(loss)
        assert len(loss) == len(weights), (
            f"'LOSS.TYPE' and 'LOSS.WEIGHTS' must have the same length, got {len(loss)} vs {len(weights)}"
        )
        assert (set(loss) - {"CLDICE"} in ({"CE"}, {"DICE"}, {"CE", "DICE"})) and len(set(loss)) == len(loss), (
            "LOSS.TYPE for SEMANTIC_SEG must be ['CE'], ['DICE'], or ['DICE', 'CE'] together, optionally plus "
            f"'CLDICE', got {loss}"
        )

        if cfg.DATA.N_CLASSES > 2:
            if "CE" not in loss:
                raise ValueError(
                    "'DATA.N_CLASSES' > 2 requires 'CE' to be one of LOSS.TYPE's entries, not {}".format(loss)
                )

            if cfg.LOSS.CLASS_WEIGHTS != [] and len(cfg.LOSS.CLASS_WEIGHTS) != cfg.DATA.N_CLASSES:
                raise ValueError("'LOSS.CLASS_WEIGHTS' must be a list of length equal to the number of classes")
    elif cfg.PROBLEM.TYPE == "DETECTION":
        loss, weights = ["CE"], [1.0]
        if cfg.DATA.N_CLASSES > 2:
            if cfg.LOSS.CLASS_WEIGHTS != [] and len(cfg.LOSS.CLASS_WEIGHTS) != cfg.DATA.N_CLASSES:
                raise ValueError("'LOSS.CLASS_WEIGHTS' must be a list of length equal to the number of classes")

    elif cfg.PROBLEM.TYPE == "INSTANCE_SEG" and cfg.PROBLEM.INSTANCE_SEG.MEMBRANE_REPAIR.ENABLE:
        # Empty LOSS.TYPE: INSTANCE_SEG per-channel losses (DATA_CHANNELS_LOSSES)
        loss = [str(n).upper() for n in cfg.LOSS.TYPE]
        weights = list(cfg.LOSS.WEIGHTS)
        assert len(loss) == len(weights), (
            f"'LOSS.TYPE' and 'LOSS.WEIGHTS' must have the same length, got {len(loss)} vs {len(weights)}"
        )
        _inst = cfg.PROBLEM.INSTANCE_SEG
        _mr_targets = [ch for ch in _inst.DATA_CHANNELS if ch != "I"]
        _mr_weights = list(_inst.DATA_CHANNEL_WEIGHTS)
        _ndim = 3 if cfg.PROBLEM.NDIM == "3D" else 2
        _skoots = is_skoots_channel_set(_inst.DATA_CHANNELS, _ndim)
        assert _inst.TYPE == "regular" and not cfg.TEST.BY_CHUNKS.ENABLE, (
            "PROBLEM.INSTANCE_SEG.MEMBRANE_REPAIR needs PROBLEM.INSTANCE_SEG.TYPE 'regular' and TEST.BY_CHUNKS.ENABLE False"
        )
        assert (_inst.INSTANCE_CREATION_PROCESS == "skoots") == _skoots, (
            "PROBLEM.INSTANCE_SEG.INSTANCE_CREATION_PROCESS must be 'skoots' if and only if DATA_CHANNELS is the SKOOTS "
            f"set 'F', 'P', 'H', 'V'{', Z' if _ndim == 3 else ''}, got {_inst.INSTANCE_CREATION_PROCESS} with {_mr_targets}"
        )
        if loss == ["SKOOTS"]:
            assert _skoots or sorted(_mr_targets) in (["F", "P"], ["C", "F", "P"]), (
                "LOSS.TYPE ['SKOOTS'] needs PROBLEM.INSTANCE_SEG.DATA_CHANNELS to be the SKOOTS set or 'F', 'P'(, 'C'), "
                f"got {_mr_targets}"
            )
            _mr_opts = dict(_inst.DATA_CHANNELS_EXTRA_OPTS[0])
            assert _mr_opts.get("P", {}).get("type") == "skeleton", (
                "PROBLEM.INSTANCE_SEG.DATA_CHANNELS_EXTRA_OPTS['P'] must have 'type': 'skeleton' with LOSS.TYPE ['SKOOTS']"
            )
            if _skoots:
                _hvz_w = [_mr_weights[_mr_targets.index(ch)] for ch in _mr_targets if ch in ("Z", "V", "H")]
                assert all(w == _hvz_w[0] for w in _hvz_w), (
                    "'PROBLEM.INSTANCE_SEG.DATA_CHANNEL_WEIGHTS' must be the same for 'H', 'V' and 'Z'"
                )
                _hvz = [_mr_opts[ch] for ch in ("Z", "V", "H") if ch in _mr_opts]
                assert (
                    _hvz
                    and all(o == _hvz[0] for o in _hvz)
                    and _hvz[0].get("type") == "skeleton"
                    and [k for k in _hvz[0] if k not in ["type", "scale"]] == []
                ), (
                    "PROBLEM.INSTANCE_SEG.DATA_CHANNELS_EXTRA_OPTS for 'H'/'V'/'Z' must have 'type': 'skeleton' (other "
                    "allowed key: 'scale'; one entry is enough) with the SKOOTS DATA_CHANNELS"
                )
                if "scale" in _hvz[0]:
                    _scale = list(_hvz[0]["scale"])
                    assert len(_scale) == _ndim and all(float(v) > 0 for v in _scale), (
                        f"PROBLEM.INSTANCE_SEG.DATA_CHANNELS_EXTRA_OPTS 'H'/'V'/'Z' 'scale' must be {_ndim} positive values"
                    )
            _sk = cfg.LOSS.SKOOTS
            assert len(_sk.INITIAL_SIGMA) == 3 and all(float(v) > 0 for v in _sk.INITIAL_SIGMA), (
                "LOSS.SKOOTS.INITIAL_SIGMA must be 3 positive values (z, y, x)"
            )
            assert all(len(d) == 2 and float(d[0]) > 0 and 0 <= float(d[1]) <= 1 for d in _sk.SIGMA_DECAY), (
                "LOSS.SKOOTS.SIGMA_DECAY must be a list of [multiplier > 0, fraction in [0, 1]] pairs"
            )
            for _key in ("FOREGROUND_TVERSKY", "SKELETON_TVERSKY", "EMBED_TVERSKY", "CONTOUR_TVERSKY"):
                _val = list(getattr(_sk, _key))
                assert len(_val) == 2 and all(float(v) >= 0 for v in _val), (
                    f"LOSS.SKOOTS.{_key} must be (alpha, beta), both >= 0"
                )
            assert len(_sk.START_FRACTIONS) == 3 and all(0 <= float(f) <= 1 for f in _sk.START_FRACTIONS), (
                "LOSS.SKOOTS.START_FRACTIONS must be 3 values in [0, 1] ('F', 'P' and 'H'/'V'/'Z' terms)"
            )
            _mrsk = _inst.MEMBRANE_REPAIR.SKOOTS
            assert 0 <= _mrsk.FG_TH <= 1 and 0 <= _mrsk.SKELETON_TH <= 1, (
                "PROBLEM.INSTANCE_SEG.MEMBRANE_REPAIR.SKOOTS.FG_TH/SKELETON_TH must be in [0, 1]"
            )
            assert _mrsk.N_STEPS >= 1, "PROBLEM.INSTANCE_SEG.MEMBRANE_REPAIR.SKOOTS.N_STEPS must be >= 1"
        elif loss and _mr_targets == ["A"]:
            assert set(loss) <= {"BCE", "MALIS", "CLDICE", "SVOX"}, (
                "With PROBLEM.INSTANCE_SEG.MEMBRANE_REPAIR and DATA_CHANNELS ['A'], LOSS.TYPE must be empty "
                f"(per-channel losses) or only 'BCE'/'MALIS'/'CLDICE'/'SVOX', got {loss}"
            )
            assert any(w > 0 for w in weights), "'LOSS.WEIGHTS' must have at least one positive entry"
        else:
            assert not _skoots, "The SKOOTS DATA_CHANNELS need LOSS.TYPE ['SKOOTS']"
            _check_instance_seg_loss(cfg, loss, opts)
    elif cfg.PROBLEM.TYPE == "INSTANCE_SEG":
        loss = [str(n).upper() for n in cfg.LOSS.TYPE]
        weights = list(cfg.LOSS.WEIGHTS)
        assert len(loss) == len(weights), (
            f"'LOSS.TYPE' and 'LOSS.WEIGHTS' must have the same length, got {len(loss)} vs {len(weights)}"
        )
        _check_instance_seg_loss(cfg, loss, opts)
    elif cfg.PROBLEM.TYPE in [
        "SUPER_RESOLUTION",
        "SELF_SUPERVISED",
    ]:
        loss = [str(n).upper() for n in cfg.LOSS.TYPE] or ["MAE"]
        weights = list(cfg.LOSS.WEIGHTS) or [1.0] * len(loss)
        assert len(loss) == len(weights), (
            f"'LOSS.TYPE' and 'LOSS.WEIGHTS' must have the same length, got {len(loss)} vs {len(weights)}"
        )
        assert set(loss) <= _continuous_image_names, (
            f"LOSS.TYPE for {cfg.PROBLEM.TYPE} must only contain {sorted(_continuous_image_names)}, got {loss}"
        )
    elif cfg.PROBLEM.TYPE == "IMAGE_TO_IMAGE":
        loss = [str(n).upper() for n in cfg.LOSS.TYPE] or ["MAE"]
        weights = list(cfg.LOSS.WEIGHTS) or [1.0] * len(loss)
        assert len(loss) == len(weights), (
            f"'LOSS.TYPE' and 'LOSS.WEIGHTS' must have the same length, got {len(loss)} vs {len(weights)}"
        )
        assert set(loss) <= (_continuous_image_names | {"BCE", "HINGE"}), (
            f"LOSS.TYPE for IMAGE_TO_IMAGE must only contain {sorted(_continuous_image_names | {'BCE', 'HINGE'})}, "
            f"got {loss}"
        )
    elif cfg.PROBLEM.TYPE == "DENOISING":
        loss = [str(n).upper() for n in cfg.LOSS.TYPE] or ["MSE"]
        weights = list(cfg.LOSS.WEIGHTS) or [1.0] * len(loss)
        assert len(loss) == len(weights), (
            f"'LOSS.TYPE' and 'LOSS.WEIGHTS' must have the same length, got {len(loss)} vs {len(weights)}"
        )
        assert loss == ["MSE"] or "BCE" in loss or "HINGE" in loss, (
            f"LOSS.TYPE for DENOISING must be ['MSE'] or include 'BCE'/'HINGE', got {loss}"
        )
    elif cfg.PROBLEM.TYPE == "CLASSIFICATION":
        loss = [str(n).upper() for n in cfg.LOSS.TYPE] or ["CE"]
        weights = list(cfg.LOSS.WEIGHTS) or [1.0] * len(loss)
        assert loss == ["CE"], "LOSS.TYPE must be ['CE'] for CLASSIFICATION"
    opts.extend(["LOSS.TYPE", loss])
    opts.extend(["LOSS.WEIGHTS", weights])
    _cl_ndim = 3 if cfg.PROBLEM.NDIM == "3D" else 2
    _cl_kernel = list(cfg.LOSS.CLDICE.KERNEL_SIZE) or [3] * _cl_ndim
    assert len(_cl_kernel) == _cl_ndim and all(int(k) == k and k >= 1 and k % 2 == 1 for k in _cl_kernel), (
        f"LOSS.CLDICE.KERNEL_SIZE must be {_cl_ndim} odd positive ints, got {_cl_kernel}"
    )
    opts.extend(["LOSS.CLDICE.KERNEL_SIZE", [int(k) for k in _cl_kernel]])

    if cfg.LOSS.IGNORE_INDEX != -1 and not check_value(cfg.LOSS.IGNORE_INDEX, (0, 255)):
        raise ValueError("If 'LOSS.IGNORE_INDEX' is set it needs to be a value in [0,255] range")
    assert cfg.LOSS.CLASS_REBALANCE in [
        "none",
        "manual",
    ], "LOSS.CLASS_REBALANCE not in ['none', 'manual']"
    if cfg.LOSS.CLASS_REBALANCE == "manual":
        if cfg.LOSS.CLASS_WEIGHTS == []:
            raise ValueError("'LOSS.CLASS_WEIGHTS' needs to be configured when 'LOSS.CLASS_REBALANCE' is 'manual'")
        if len(cfg.LOSS.CLASS_WEIGHTS) != cfg.DATA.N_CLASSES:
            raise ValueError("'LOSS.CLASS_WEIGHTS' must be a list of length equal to the number of classes")
    membrane_repair = cfg.PROBLEM.TYPE == "INSTANCE_SEG" and cfg.PROBLEM.INSTANCE_SEG.MEMBRANE_REPAIR.ENABLE
    if cfg.LOSS.IGNORE_INDEX != -1 and loss != ["CE"] and cfg.PROBLEM.TYPE != "INSTANCE_SEG":
        warnings.warn("'LOSS.IGNORE_INDEX' will not have effect, as it is only working when LOSS.TYPE is ['CE']")
    if cfg.LOSS.IGNORE_INDEX != -1 and membrane_repair:
        if "membrane" not in cfg.PROBLEM.INSTANCE_SEG.MEMBRANE_REPAIR.SOURCE_CHANNELS:
            raise ValueError("'LOSS.IGNORE_INDEX' in membrane repair requires 'membrane' in SOURCE_CHANNELS")
        if "A" not in cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS:
            raise ValueError("'LOSS.IGNORE_INDEX' in membrane repair requires 'A' in DATA_CHANNELS")
    if membrane_repair:
        _mr = cfg.PROBLEM.INSTANCE_SEG.MEMBRANE_REPAIR
        _src, _der = list(_mr.SOURCE_CHANNELS), list(_mr.DERIVED_CHANNELS)
        assert _der, "PROBLEM.INSTANCE_SEG.MEMBRANE_REPAIR.DERIVED_CHANNELS can not be empty"
        assert cfg.DATA.PATCH_SIZE[-1] == len(_src), (
            f"DATA.PATCH_SIZE's channel count ({cfg.DATA.PATCH_SIZE[-1]}) must be "
            f"len(PROBLEM.INSTANCE_SEG.MEMBRANE_REPAIR.SOURCE_CHANNELS) = {len(_src)}"
        )
        assert "meijering" not in _der or "raw" in _src, (
            "PROBLEM.INSTANCE_SEG.MEMBRANE_REPAIR.DERIVED_CHANNELS 'meijering' needs 'raw' in SOURCE_CHANNELS"
        )
        assert not any(ch in _der for ch in ("skeleton_dt", "hessian_blob")) or "membrane" in _src, (
            "PROBLEM.INSTANCE_SEG.MEMBRANE_REPAIR.DERIVED_CHANNELS 'skeleton_dt'/'hessian_blob' need 'membrane' in "
            "SOURCE_CHANNELS"
        )
        assert "class_union" not in _der or any(ch not in ("membrane", "raw") for ch in _src), (
            "PROBLEM.INSTANCE_SEG.MEMBRANE_REPAIR.DERIVED_CHANNELS 'class_union' needs a SOURCE_CHANNELS entry other "
            "than 'membrane'/'raw'"
        )
        if _mr.CLASS_SET_CHANNELS:
            assert all(ch in _der for ch in _mr.CLASS_SET_CHANNELS), (
                "PROBLEM.INSTANCE_SEG.MEMBRANE_REPAIR.CLASS_SET_CHANNELS must all be in DERIVED_CHANNELS"
            )
            assert _mr.CLASS_SET_ENCODER.OUT_CHANNELS > 0, (
                "PROBLEM.INSTANCE_SEG.MEMBRANE_REPAIR.CLASS_SET_ENCODER.OUT_CHANNELS must be > 0"
            )
            assert cfg.MODEL.ARCHITECTURE.lower() == "stunet" and str(cfg.MODEL.STUNET.VARIANT).lower() == "custom", (
                "PROBLEM.INSTANCE_SEG.MEMBRANE_REPAIR.CLASS_SET_CHANNELS requires MODEL.ARCHITECTURE 'stunet' and "
                "MODEL.STUNET.VARIANT 'custom'"
            )

    model_arch = cfg.MODEL.ARCHITECTURE.lower()
    
    if cfg.LOSS.CONTRAST.ENABLE:
        if cfg.LOSS.CONTRAST.MEMORY_SIZE <= 0:
            raise ValueError("'LOSS.CONTRAST.MEMORY_SIZE' needs to be greater than 0")
        if cfg.LOSS.CONTRAST.PROJ_DIM <= 0:
            raise ValueError("'LOSS.CONTRAST.PROJ_DIM' needs to be greater than 0")
        if cfg.LOSS.CONTRAST.PIXEL_UPD_FREQ <= 0:
            raise ValueError("'LOSS.CONTRAST.PIXEL_UPD_FREQ' needs to be greater than 0")

        # The models that support contrastive loss are the ones that can be used in these workflows
        if cfg.PROBLEM.TYPE not in ["SEMANTIC_SEG", "INSTANCE_SEG", "DETECTION"]:
            raise ValueError(
                "'LOSS.CONTRAST.ENABLE' can only be set when 'PROBLEM.TYPE' is in ['SEMANTIC_SEG', 'INSTANCE_SEG', 'DETECTION']"
            )
        
        if model_arch == "stunet":
            raise ValueError("'LOSS.CONTRAST.ENABLE' can not be used with 'MODEL.ARCHITECTURE' set to 'stunet'")

    check_model_2d_on_3d(cfg)

    if cfg.MODEL.SOURCE not in ["biapy", "bmz", "torchvision"]:
        raise ValueError("'MODEL.SOURCE' needs to be in ['biapy', 'bmz', 'torchvision']")

    if cfg.MODEL.SOURCE == "bmz":
        if cfg.MODEL.BMZ.SOURCE_MODEL_ID == "":
            raise ValueError("'MODEL.BMZ.SOURCE_MODEL_ID' needs to be configured when 'MODEL.SOURCE' is 'bmz'")

    elif cfg.MODEL.SOURCE == "torchvision":
        if cfg.MODEL.TORCHVISION_MODEL_NAME == "":
            raise ValueError(
                "'MODEL.TORCHVISION_MODEL_NAME' needs to be configured when 'MODEL.SOURCE' is 'torchvision'"
            )
        if cfg.TEST.AUGMENTATION:
            warnings.warn("'TEST.AUGMENTATION' is not available using TorchVision models")
        if cfg.PROBLEM.NDIM == "3D":
            raise ValueError("TorchVision model's are only available for 2D images")

        if not cfg.TEST.FULL_IMG and cfg.PROBLEM.TYPE != "CLASSIFICATION":
            raise ValueError("With TorchVision models only 'TEST.FULL_IMG' setting is available, so please set it")

    if cfg.TEST.AUGMENTATION_MODE not in ["mean", "min", "max"]:
        raise ValueError("'TEST.AUGMENTATION_MODE' needs to be one of ['mean', 'min', 'max']")

    if cfg.TEST.AUGMENTATION_GROUP not in TTA_GROUPS:
        raise ValueError("'TEST.AUGMENTATION_GROUP' needs to be one of {}".format(list(TTA_GROUPS)))

    if cfg.DATA.N_CLASSES > 2 and cfg.PROBLEM.TYPE not in [
        "SEMANTIC_SEG",
        "INSTANCE_SEG",
        "DETECTION",
        "CLASSIFICATION",
        "IMAGE_TO_IMAGE",
    ]:
        raise ValueError(
            "'DATA.N_CLASSES' can only be greater than 2 in the following workflows: 'SEMANTIC_SEG', "
            "'INSTANCE_SEG', 'DETECTION', 'CLASSIFICATION' and 'IMAGE_TO_IMAGE'"
        )

    balance = cfg.PROBLEM.IMAGE_TO_IMAGE.BALANCE_GROUPS
    if balance.ENABLE:
        if cfg.PROBLEM.TYPE != "IMAGE_TO_IMAGE":
            raise ValueError("'PROBLEM.IMAGE_TO_IMAGE.BALANCE_GROUPS' can only be used when 'PROBLEM.TYPE' is 'IMAGE_TO_IMAGE'")
        if not 0 <= balance.ALPHA <= 1:
            raise ValueError("'PROBLEM.IMAGE_TO_IMAGE.BALANCE_GROUPS.ALPHA' must be in [0, 1]")
        if re.compile(balance.REGEX).groups < 1:
            raise ValueError("'PROBLEM.IMAGE_TO_IMAGE.BALANCE_GROUPS.REGEX' needs a capture group with the group id")

    sampling = cfg.DATA.TRAIN.PATCH_SAMPLING
    if sampling not in ["tiles", "random", "foreground_oversampling"]:
        raise ValueError(
            "'DATA.TRAIN.PATCH_SAMPLING' must be one of ['tiles', 'random', 'foreground_oversampling'], got '{}'".format(sampling)
        )
    if cfg.DATA.TRAIN.PROBABILITY_MAP:
        if sampling != "random":
            raise ValueError("'DATA.TRAIN.PROBABILITY_MAP' can only be used with DATA.TRAIN.PATCH_SAMPLING = 'random'")
        if cfg.PROBLEM.TYPE not in ["SEMANTIC_SEG", "INSTANCE_SEG", "DETECTION"]:
            raise ValueError(
                "'DATA.TRAIN.PROBABILITY_MAP' can only be set when 'PROBLEM.TYPE' is in ['SEMANTIC_SEG', 'INSTANCE_SEG', 'DETECTION']"
            )
    if sampling == "foreground_oversampling":
        if cfg.PROBLEM.TYPE not in ["SEMANTIC_SEG", "INSTANCE_SEG", "DETECTION"]:
            raise ValueError(
                "DATA.TRAIN.PATCH_SAMPLING = 'foreground_oversampling' can only be used when 'PROBLEM.TYPE' is in "
                "['SEMANTIC_SEG', 'INSTANCE_SEG', 'DETECTION']"
            )
        fo = cfg.DATA.TRAIN.FOREGROUND_OVERSAMPLING
        if not (0 <= fo.PERCENT <= 1):
            raise ValueError("'DATA.TRAIN.FOREGROUND_OVERSAMPLING.PERCENT' must be in [0, 1]")
        if fo.MAX_LOCATIONS_PER_CLASS < 1:
            raise ValueError("'DATA.TRAIN.FOREGROUND_OVERSAMPLING.MAX_LOCATIONS_PER_CLASS' must be at least 1")
        if not (0 <= fo.CENTER_JITTER <= 0.5):
            raise ValueError("'DATA.TRAIN.FOREGROUND_OVERSAMPLING.CENTER_JITTER' must be in [0, 0.5]")

    for item in cfg.MODEL.ITEMS_TO_LOAD_FROM_CHECKPOINT:
        if item not in ["weights", "norm", "model_arch", "patch_size", "optimizer", "epoch"]:
            raise ValueError("'MODEL.ITEMS_TO_LOAD_FROM_CHECKPOINT' can only have items in ['weights', 'norm', 'model_arch', 'patch_size', 'optimizer', 'epoch']")
    model_will_be_read = cfg.MODEL.LOAD_CHECKPOINT and "model_arch" in cfg.MODEL.ITEMS_TO_LOAD_FROM_CHECKPOINT

    for i, pattern in enumerate(cfg.MODEL.FREEZE_LAYERS_MATCHING):
        try:
            re.compile(pattern)
        except re.error as e:
            raise ValueError(
                f"'MODEL.FREEZE_LAYERS_MATCHING[{i}]' is not a valid regex pattern ('{pattern}'): {e}"
            )
    #### Semantic segmentation ####
    if cfg.PROBLEM.TYPE == "SEMANTIC_SEG":
        if not model_will_be_read and cfg.MODEL.SOURCE == "biapy":
            if cfg.DATA.N_CLASSES < 2:
                raise ValueError("'DATA.N_CLASSES' needs to be greater or equal 2 (binary case)")
        elif cfg.MODEL.SOURCE == "torchvision":
            if cfg.MODEL.TORCHVISION_MODEL_NAME not in [
                "deeplabv3_mobilenet_v3_large",
                "deeplabv3_resnet101",
                "deeplabv3_resnet50",
                "fcn_resnet101",
                "fcn_resnet50",
                "lraspp_mobilenet_v3_large",
            ]:
                raise ValueError(
                    "'MODEL.SOURCE' must be in ['deeplabv3_mobilenet_v3_large', 'deeplabv3_resnet101', "
                    "'deeplabv3_resnet50', 'fcn_resnet101', 'fcn_resnet50', 'lraspp_mobilenet_v3_large' ]"
                )
            if (
                cfg.MODEL.TORCHVISION_MODEL_NAME
                in [
                    "deeplabv3_mobilenet_v3_large",
                    "deeplabv3_resnet101",
                    "deeplabv3_resnet50",
                    "fcn_resnet101",
                    "fcn_resnet50",
                    "lraspp_mobilenet_v3_large",
                ]
                and cfg.DATA.PATCH_SIZE[-1] != 3
            ):
                raise ValueError(
                    "'deeplabv3_mobilenet_v3_large' model expects 3 channel data (RGB). "
                    f"'DATA.PATCH_SIZE' set is {cfg.DATA.PATCH_SIZE}"
                )
    #### Instance refinement (INSTANCE_SEG) ####
    if cfg.TEST.POST_PROCESSING.INSTANCE_REFINEMENT.ENABLE:
        if len(cfg.TEST.POST_PROCESSING.INSTANCE_REFINEMENT.OPERATIONS) != len(
            cfg.TEST.POST_PROCESSING.INSTANCE_REFINEMENT.VALUES
        ):
            raise ValueError(
                "'TEST.POST_PROCESSING.INSTANCE_REFINEMENT.OPERATIONS' and 'TEST.POST_PROCESSING.INSTANCE_REFINEMENT.VALUES' need to be of the same length. "
                "For those operations that do not require a value, please set 'none' for them (e.g. 'remove_small_objects')."
            )
        for opt, value in zip(cfg.TEST.POST_PROCESSING.INSTANCE_REFINEMENT.OPERATIONS, cfg.TEST.POST_PROCESSING.INSTANCE_REFINEMENT.VALUES):
            if opt not in ["dilation", "erosion", "fill_holes", "clear_border", "remove_small_objects", "remove_big_objects"]:
                raise ValueError(
                    "'TEST.POST_PROCESSING.INSTANCE_REFINEMENT.OPERATIONS' can only contain the following operations: 'dilation', "
                    "'erosion', 'fill_holes', 'clear_border', 'remove_small_objects', 'remove_big_objects'"
                )
            if (
                opt in ["dilation", "erosion"]
                and (
                    (not isinstance(value, int) and not isinstance(value, list))
                    or (isinstance(value, int) and value < 1)
                    or (isinstance(value, list) and len(value) != dim_count)
                    )
            ):
                raise ValueError(
                    "'TEST.POST_PROCESSING.INSTANCE_REFINEMENT.VALUES' for 'dilation' and 'erosion' operations need to be an integer greater than 0 or a list of {} integers greater than 0".format(dim_count)
                )
            if opt in ["remove_small_objects", "remove_big_objects"] and (not isinstance(value, int) or value < 1):
                raise ValueError(
                    "'TEST.POST_PROCESSING.INSTANCE_REFINEMENT.VALUES' for 'remove_small_objects' and 'remove_big_objects' operations need to be an integer greater than 0"
                )
            if opt in ["fill_holes", "clear_border"] and value != "none":
                raise ValueError(
                    "'TEST.POST_PROCESSING.INSTANCE_REFINEMENT.VALUES' for 'fill_holes' and 'clear_border' operations need to be set to 'none'"
                )

    #### Instance segmentation ####
    if cfg.PROBLEM.TYPE == "INSTANCE_SEG":
        if cfg.PROBLEM.INSTANCE_SEG.TYPE == "regular":
            assert cfg.PROBLEM.INSTANCE_SEG.INSTANCE_CREATION_PROCESS in ["watershed", "agglomeration", "stardist", "embeddings", "gradient-flow"] + ["skoots"] * cfg.PROBLEM.INSTANCE_SEG.MEMBRANE_REPAIR.ENABLE, "'PROBLEM.INSTANCE_SEG.INSTANCE_CREATION_PROCESS' not in ['watershed', 'agglomeration', 'stardist', 'embeddings', 'gradient-flow'] ('skoots' only with PROBLEM.INSTANCE_SEG.MEMBRANE_REPAIR)"
            for x in cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS:
                assert x in [
                    "F",
                    "B",
                    "P",
                    "C",
                    "H",
                    "V",
                    "Z",
                    "Db",
                    "Dc",
                    "Dn",
                    "D",
                    "R",
                    "T",
                    "A",
                    "E_offset",
                    "E_sigma",
                    "E_seediness",
                    "We",
                    "M",
                    "Gv",
                    "Gh",
                    "Gz",
                    "I",
                ], "'PROBLEM.INSTANCE_SEG.DATA_CHANNELS' not in ['F', 'B', 'P', 'C', 'H', 'V', 'Z', 'Db', 'Dc', 'Dn', 'D', 'R', 'T', 'A', 'M', 'E_offset', 'E_sigma', 'E_seediness', 'We', 'Gv', 'Gh', 'Gz', 'I']"
            
            # Legacy mask used in CartoCell
            if "M" in cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS:
                warnings.warn("'M' channel is a legacy mask channel used in CartoCell so the name is kept but the functionality is limited")
                if cfg.PROBLEM.NDIM != "3D":
                    raise ValueError("'M' channel can only be used in 3D segmentation (CartoCell legacy approach)")
                elif set(cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS) != {"F", "C", "M"}:
                    raise ValueError("'M' channel can only be used together with 'F' and 'C' channels (CartoCell legacy approach)")

            if cfg.PROBLEM.INSTANCE_SEG.INSTANCE_CREATION_PROCESS == "stardist":
                assert "R" in cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS, "'R' channel must be used when 'PROBLEM.INSTANCE_SEG.INSTANCE_CREATION_PROCESS' is 'stardist'"
                # For now only allow Db and R channels ('I' is auto-added and dropped before the model).
                _sd_chs = set(instance_channels) - {"I"}
                assert _sd_chs == {"Db", "R"}, "'Db' and 'R' channels must be used when 'PROBLEM.INSTANCE_SEG.INSTANCE_CREATION_PROCESS' is 'stardist'"
            elif cfg.PROBLEM.INSTANCE_SEG.INSTANCE_CREATION_PROCESS == "embeddings":
                assert "E_offset" in cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS and "E_sigma" in cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS and "E_seediness" in cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS, "'E_offset', 'E_sigma' and 'E_seediness' channels must be used when 'PROBLEM.INSTANCE_SEG.INSTANCE_CREATION_PROCESS' is 'embeddings'"
                assert len(cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS) == 3, "'E_offset', 'E_sigma' and 'E_seediness' channels must be the only ones used when 'PROBLEM.INSTANCE_SEG.INSTANCE_CREATION_PROCESS' is 'embeddings'"
            elif cfg.PROBLEM.INSTANCE_SEG.INSTANCE_CREATION_PROCESS == "gradient-flow":
                assert "Gv" in cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS and "Gh" in cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS, "'Gv', 'Gh' channels must be used when 'PROBLEM.INSTANCE_SEG.INSTANCE_CREATION_PROCESS' is 'gradient-flow'"
                # 'I' is auto-added and dropped before the model, so exclude it from this check.
                _gflow_chs = set(cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS) - {"I"}
                if cfg.PROBLEM.NDIM == "2D":
                    assert _gflow_chs in [{"Db", "Gv", "Gh"}, {"F", "Gv", "Gh"}], "'Gv' and 'Gh' channels must be used when 'PROBLEM.INSTANCE_SEG.INSTANCE_CREATION_PROCESS' is 'gradient-flow' and 'PROBLEM.NDIM' is '2D'"
                else:
                    assert _gflow_chs in [{"Db", "Gv", "Gh", "Gz"}, {"F", "Gv", "Gh", "Gz"}], "'Gv', 'Gh' and 'Gz' channels must be used when 'PROBLEM.INSTANCE_SEG.INSTANCE_CREATION_PROCESS' is 'gradient-flow' and 'PROBLEM.NDIM' is '3D'"
            elif cfg.PROBLEM.INSTANCE_SEG.INSTANCE_CREATION_PROCESS == "watershed":  
                for ch in ["R", "Gv", "Gh", "E_offset", "E_sigma", "E_seediness"]:
                    if ch in cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS:
                        raise ValueError("'{}' channel can not be used when 'PROBLEM.INSTANCE_SEG.INSTANCE_CREATION_PROCESS' is 'watershed'".format(ch))
                if "A" in cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS:
                    if cfg.PROBLEM.NDIM != "3D":
                        raise ValueError("'A' channel can only be used in 3D segmentation")
                if "Z" in cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS and cfg.PROBLEM.NDIM == "2D":
                    raise ValueError("'Z' channel can only be used in 3D segmentation")
                if any([x for x in cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS if x in ["Z", "V", "H"]]):
                    if "H" in cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS and "V" not in cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS:
                        raise ValueError("'H' channel can only be used together with 'V' channel")
                    if "V" in cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS and "H" not in cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS:
                        raise ValueError("'V' channel can only be used together with 'H' channel")
                    if cfg.PROBLEM.NDIM == "3D":
                        if "Z" in cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS and ("H" not in cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS or "V" not in cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS):
                            raise ValueError("'Z' channel can only be used together with 'H' and 'V' channels")
                    other_chs = [x for x in cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS if x not in ["Z", "V", "H"]]
                    if not any([x for x in other_chs if x in ["F", "B", "C", "Db", "Dc", "Dn", "D"]]):
                        raise ValueError("'H', 'V' and 'Z' channels can not be the only channels used. Please add at least one of the following channels: ['F', 'B', 'C', 'Db', 'Dc', 'Dn', 'D'] so the foreground can be properly defined")
                
                assert len(cfg.PROBLEM.INSTANCE_SEG.WATERSHED.SEED_CHANNELS) != 0, "'PROBLEM.INSTANCE_SEG.WATERSHED.SEED_CHANNELS' must not be empty"
                assert len(cfg.PROBLEM.INSTANCE_SEG.WATERSHED.SEED_CHANNELS_THRESH) != 0, "'PROBLEM.INSTANCE_SEG.WATERSHED.SEED_CHANNELS_THRESH' must not be empty"
                assert len(cfg.PROBLEM.INSTANCE_SEG.WATERSHED.GROWTH_MASK_CHANNELS_THRESH) != 0, "'PROBLEM.INSTANCE_SEG.WATERSHED.GROWTH_MASK_CHANNELS_THRESH' must not be empty"
                assert len(cfg.PROBLEM.INSTANCE_SEG.WATERSHED.GROWTH_MASK_CHANNELS) != 0, "'PROBLEM.INSTANCE_SEG.WATERSHED.GROWTH_MASK_CHANNELS' must not be empty"
                assert cfg.PROBLEM.INSTANCE_SEG.WATERSHED.TOPOGRAPHIC_SURFACE_CHANNEL != "", "'PROBLEM.INSTANCE_SEG.WATERSHED.TOPOGRAPHIC_SURFACE_CHANNEL' can not be empty"

                assert len(cfg.PROBLEM.INSTANCE_SEG.WATERSHED.SEED_CHANNELS) == len(cfg.PROBLEM.INSTANCE_SEG.WATERSHED.SEED_CHANNELS_THRESH), "'PROBLEM.INSTANCE_SEG.WATERSHED.SEED_CHANNELS' must have the same length as 'PROBLEM.INSTANCE_SEG.WATERSHED.SEED_CHANNELS_THRESH'"
                assert len(cfg.PROBLEM.INSTANCE_SEG.WATERSHED.GROWTH_MASK_CHANNELS) == len(cfg.PROBLEM.INSTANCE_SEG.WATERSHED.GROWTH_MASK_CHANNELS_THRESH), "'PROBLEM.INSTANCE_SEG.WATERSHED.SEED_CHANNELS' must have the same length as 'PROBLEM.INSTANCE_SEG.WATERSHED.GROWTH_MASK_CHANNELS_THRESH'"
                assert not any([x for x in cfg.PROBLEM.INSTANCE_SEG.WATERSHED.GROWTH_MASK_CHANNELS if x not in ["F", "B", "C", "Db", "Dc", "Dn", "D", "A"]]), "'PROBLEM.INSTANCE_SEG.WATERSHED.GROWTH_MASK_CHANNELS' can only contain the following channels: ['F', 'B', 'C', 'Db', 'Dc', 'Dn', 'D', 'A']"

                for i, x in enumerate(cfg.PROBLEM.INSTANCE_SEG.WATERSHED.SEED_CHANNELS_THRESH):
                    if x != "auto":
                        try:
                            val = float(x)
                        except:
                            raise ValueError("'PROBLEM.INSTANCE_SEG.WATERSHED.SEED_CHANNELS_THRESH' values can only be 'auto' or a float")

                for i, x in enumerate(cfg.PROBLEM.INSTANCE_SEG.WATERSHED.GROWTH_MASK_CHANNELS_THRESH):
                    if x != "auto":
                        try:
                            val = float(x)
                        except:
                            raise ValueError("'PROBLEM.INSTANCE_SEG.WATERSHED.GROWTH_MASK_CHANNELS_THRESH' values can only be 'auto' or a float")
            elif cfg.PROBLEM.INSTANCE_SEG.INSTANCE_CREATION_PROCESS == "skoots":
                pass  # checked with the membrane repair loss
            else: # agglomeration
                _agg_chs = set(instance_channels) - {"I"}
                assert _agg_chs == {"A"}, (
                    "'A' channel must be the only one used when 'PROBLEM.INSTANCE_SEG.INSTANCE_CREATION_PROCESS' "
                    "is 'agglomeration'"
                )
                if cfg.PROBLEM.NDIM != "3D":
                    raise ValueError("'A' channel can only be used in 3D segmentation")
              
            # 'We' and 'I' are added automatically, so the user provides no extra options for them.
            chs = [x for x in cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS if x not in ("We", "I")]
            extra_opts_list = cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS_EXTRA_OPTS

            assert len(extra_opts_list) == 1, (
                "'PROBLEM.INSTANCE_SEG.DATA_CHANNELS_EXTRA_OPTS' must have exactly one entry: a dict of dicts"
            )
            extra_opts = extra_opts_list[0]
            assert isinstance(extra_opts, dict), "'PROBLEM.INSTANCE_SEG.DATA_CHANNELS_EXTRA_OPTS[0]' must be a dict"
            assert len(extra_opts) == len(chs), "'PROBLEM.INSTANCE_SEG.DATA_CHANNELS_EXTRA_OPTS' must have the same keys as the channels selected in 'PROBLEM.INSTANCE_SEG.DATA_CHANNELS'"

            # Every provided key must be supported and (if relevant) present in DATA_CHANNELS
            for key, val in extra_opts.items():
                assert isinstance(val, dict), f"'DATA_CHANNELS_EXTRA_OPTS' for '{key}' must be a dict"
                # Allow providing extra opts only for channels that are in DATA_CHANNELS
                assert key in chs, f"'DATA_CHANNELS_EXTRA_OPTS' has '{key}' but it's not in DATA_CHANNELS"

                ctx = f"PROBLEM.INSTANCE_SEG.DATA_CHANNELS_EXTRA_OPTS['{key}']"

                if key in ["F", "B"]:  # F and B
                    if isinstance(val["erosion"], list):
                        _assert_list(val, "erosion", ctx, length=dim_count)
                    else:
                        _assert_int(val, "erosion", ctx, min_val=0)
                    if isinstance(val["dilation"], list):
                        _assert_list(val, "dilation", ctx, length=dim_count)
                    else:
                        _assert_int(val, "dilation", ctx, min_val=0)

                elif key == "P":  # central part
                    if isinstance(val["erosion"], list):
                        _assert_list(val, "erosion", ctx, length=dim_count)
                    else:
                        _assert_int(val, "erosion", ctx, min_val=0)
                    if isinstance(val["dilation"], list):
                        _assert_list(val, "dilation", ctx, length=dim_count)
                    else:
                        _assert_int(val, "dilation", ctx, min_val=0)
                    _assert_optional_str_in(val, "type", {"centroid", "skeleton"}, ctx)

                elif key == "C":  # contours
                    _assert_str_in(val, "mode", {"thick", "inner", "outer", "subpixel", "dense"}, ctx)
                elif key in ("Z", "V", "H") and val.get("type") == "skeleton":
                    pass  # SKOOTS offsets, checked with the membrane repair loss
                elif key in ("Z", "V", "H"):  # distance channels group
                    _assert_bool(val, "norm", ctx)
                    assert isinstance(val["norm"], bool)
                    # 'sigmoid' is not allowed: these channels are signed and it would clip everything to [0, 1]
                    _assert_str_in(val, "act", {"", "linear", "tanh"}, ctx)
                elif key in ("Gv", "Gh", "Gz"):  # gradient flow channels
                   # The diffusion iteration count is not user-configurable (always Cellpose's per-cell
                   # 2*(ly+lx) / 6*(...) formula); only the gradient strategy is exposed.
                   _assert_str_in(val, "gradient_type", {"omnipose", "cellpose"}, ctx)
                elif key  == "Db":  # distance channels group
                    _assert_optional_str_in(val, "val_type", {"raw", "norm", "discretize", "omnipose"}, ctx)
                    if val["val_type"] == "discretize":
                        assert set(cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS) == {"Db"}, "'Db' channel must be the only one used when 'val_type' is 'discretize'"
                    _assert_str_in(val, "act", {"", "linear", "sigmoid"}, ctx)
                    _assert_bool(val, "mask_values", ctx)
                elif key == "Dc":  # distance-to-centroid
                    _assert_str_in(val, "type", {"centroid", "skeleton"}, ctx)
                    _assert_bool(val, "norm", ctx)
                    _assert_bool(val, "mask_values", ctx)

                elif key == "Dn":  # distances to closest neighbor
                    _assert_int(val, "closing_size", ctx, min_val=0)
                    _assert_bool(val, "norm", ctx)
                    _assert_bool(val, "mask_values", ctx)
                    _assert_int(val, "decline_power", ctx, min_val=0)

                elif key == "D":  # per-instance distance
                    _assert_str_in(val, "act", {"tanh", "linear"}, ctx)

                elif key == "R":  # star-convex/radial
                    _assert_int(val, "nrays", ctx, min_val=1)
                    _assert_bool(val, "mask_values", ctx)

                elif key == "T":  # touching thickness
                    _assert_int(val, "thickness", ctx, min_val=1)

                elif key == "A":  # affinities
                    # Expect three same-length lists of positive ints + widen_borders (int >= 0)
                    affs = ("z_affinities", "y_affinities", "x_affinities") if cfg.PROBLEM.NDIM == "3D" else ("y_affinities", "x_affinities")
                    for ax in affs:
                        assert ax in val, f"'{ctx}' must have '{ax}'"
                        _assert_list_of_pos_ints(val[ax], f"{ctx}['{ax}']")
                    if cfg.PROBLEM.NDIM == "3D":
                        Lz, Ly, Lx = len(val["z_affinities"]), len(val["y_affinities"]), len(val["x_affinities"])
                        assert Lz == Ly == Lx, f"'{ctx}' affinity lists must have the same length (got {Lz}, {Ly}, {Lx})"
                    else:
                        Ly, Lx = len(val["y_affinities"]), len(val["x_affinities"])
                        assert Ly == Lx, f"'{ctx}' affinity lists must have the same length (got {Ly}, {Lx})"
                    _assert_int(val, "widen_borders", ctx, min_val=0)
                    _assert_optional_str_in(val, "units", {"voxel", "physical_nm"}, ctx)

                elif key == "E_offset":
                    _assert_str_in(val, "center_mode", {"medoid", "centroid"}, ctx)
                    _assert_int(val, "medoid_max_points", ctx, min_val=10000)
                elif key == "E_sigma":
                    continue  # no extra opts for E_sigma
                elif key == "E_seediness":
                    continue  # no extra opts for E_seediness
                elif key == "M":
                    continue  # no extra opts for M
                else:
                    raise ValueError(f"'PROBLEM.INSTANCE_SEG.DATA_CHANNELS_EXTRA_OPTS' for '{key}' channel is not supported")

            # Optionally: enforce that every channel that typically needs opts has an entry.
            # (This is optional because you pre-fill when empty; still helpful when users pass their own.)
            must_have_if_present = {"F", "B", "P", "C", "Z", "V", "H", "Db", "Dc", "Dn", "D", "R", "T", "A", "E"}
            missing = sorted(k for k in chs if k in must_have_if_present and k not in extra_opts)
            assert not missing, (
                "Missing extra options for channels: {}. "
                "Either add them to DATA_CHANNELS_EXTRA_OPTS[0] or remove the channels from DATA_CHANNELS."
                .format(sorted(missing))
            )

        else:  # synapses
            for x in cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS:
                assert x in ["F_pre", "F_post", "F_cleft", "Z", "V", "H"], "PROBLEM.INSTANCE_SEG.DATA_CHANNELS not in ['F_pre', 'F_post', 'F_cleft', 'H', 'V', 'Z']"
            if set(instance_channels) == {"F_pre", "F_post"}:
                assert cfg.PROBLEM.INSTANCE_SEG.SYNAPSES.TH_TYPE in ["manual", "auto", "relative_by_patch", "relative"], "'PROBLEM.INSTANCE_SEG.SYNAPSES.TH_TYPE' must be one of ['manual', 'auto']"
            elif set(instance_channels) == {"F_post", "Z", "V", "H"}:
                pass
            elif set(instance_channels) == {"F_cleft"}:
                pass
            elif set(instance_channels) == {"F_post"}:
                pass
            else: 
                raise ValueError("Synapse representation {} not supported".format(cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS))
            
            if not cfg.DATA.TRAIN.INPUT_ZARR_MULTIPLE_DATA or cfg.PROBLEM.NDIM != "3D":
                raise ValueError(
                    "Synapse detection is only available for 3D Zarr/H5 data. Please set 'DATA.TRAIN.INPUT_ZARR_MULTIPLE_DATA' "
                    "and PROBLEM.NDIM == '3D'"
                )

        if "E_offset" not in cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS:
            if len(cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNEL_WEIGHTS) != channels_provided:
                raise ValueError(
                    "'PROBLEM.INSTANCE_SEG.DATA_CHANNEL_WEIGHTS' needs to be of the same length as the channels selected in 'PROBLEM.INSTANCE_SEG.DATA_CHANNELS'. "
                    "E.g. 'PROBLEM.INSTANCE_SEG.DATA_CHANNELS'=['F','C'] 'PROBLEM.INSTANCE_SEG.DATA_CHANNEL_WEIGHTS'=[1,0.5]. "
                    "'PROBLEM.INSTANCE_SEG.DATA_CHANNELS'=['F','C','D'] 'PROBLEM.INSTANCE_SEG.DATA_CHANNEL_WEIGHTS'=[0.5,0.5,1]. "
                    "If 'DATA.N_CLASSES' > 2 one more weigth need to be provided."
                )
        else:
            # Set loss weights for the embedding representation
            if all([x for x in cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNEL_WEIGHTS if x == 1]):
                # Corresponds to foreground weight, instance center offset, variance and seediness
                opts.extend(["PROBLEM.INSTANCE_SEG.DATA_CHANNEL_WEIGHTS", [10,1,10,1]]) # Embedseg default weights

        if cfg.TEST.POST_PROCESSING.VORONOI_ON_MASK:
            if not any([x for x in cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS if x in ["F", "B", "C", "M"]]):
                raise ValueError(
                    "'TEST.POST_PROCESSING.VORONOI_ON_MASK' can only be activated if any of the following channels was selected: 'F', 'B', 'C' or 'M'."
                )
            if not check_value(cfg.TEST.POST_PROCESSING.VORONOI_TH):
                raise ValueError("'TEST.POST_PROCESSING.VORONOI_TH' not in [0, 1] range")
        if (
            not any([x for x in ["F", "B", "C", "D", "M"] if x in cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS])
            and cfg.PROBLEM.INSTANCE_SEG.WATERSHED.ERODE_AND_DILATE_GROWTH_MASK
        ):
            raise ValueError(
                "'PROBLEM.INSTANCE_SEG.WATERSHED.ERODE_AND_DILATE_GROWTH_MASK' can only be used if any of the following channels was selected: 'F', 'B', 'C', 'M', or 'D'."
            )
        for morph_operation in cfg.PROBLEM.INSTANCE_SEG.WATERSHED.SEED_MORPH_SEQUENCE:
            if morph_operation != "dilate" and morph_operation != "erode":
                raise ValueError(
                    "'PROBLEM.INSTANCE_SEG.WATERSHED.SEED_MORPH_SEQUENCE' can only be a sequence with 'dilate' or 'erode' operations. "
                    "{} given".format(cfg.PROBLEM.INSTANCE_SEG.WATERSHED.SEED_MORPH_SEQUENCE)
                )
        if len(cfg.PROBLEM.INSTANCE_SEG.WATERSHED.SEED_MORPH_SEQUENCE) != len(cfg.PROBLEM.INSTANCE_SEG.WATERSHED.SEED_MORPH_RADIUS):
            raise ValueError(
                "'PROBLEM.INSTANCE_SEG.WATERSHED.SEED_MORPH_SEQUENCE' length and 'PROBLEM.INSTANCE_SEG.WATERSHED.SEED_MORPH_RADIUS' length needs to be the same"
            )

        if cfg.PROBLEM.INSTANCE_SEG.WATERSHED.BY_2D_SLICES:
            if cfg.PROBLEM.NDIM == "2D" and not cfg.TEST.MODEL_2D_ON_3D.ENABLE:
                raise ValueError(
                    "'PROBLEM.INSTANCE_SEG.WATERSHED_BY_2D_SLICE' can only be activated when 'PROBLEM.NDIM' == 3D or "
                    "in 2D when 'TEST.MODEL_2D_ON_3D.ENABLE' is enabled"
                )
        if cfg.MODEL.SOURCE == "torchvision":
            if cfg.MODEL.TORCHVISION_MODEL_NAME not in [
                "maskrcnn_resnet50_fpn",
                "maskrcnn_resnet50_fpn_v2",
            ]:
                raise ValueError("'MODEL.SOURCE' must be in ['maskrcnn_resnet50_fpn', 'maskrcnn_resnet50_fpn_v2']")
            if cfg.PROBLEM.NDIM == "3D":
                raise ValueError("TorchVision model's for instance segmentation are only available for 2D images")
            if cfg.TRAIN.ENABLE:
                raise NotImplementedError  # require bbox generator etc.

    #### Detection ####
    if cfg.PROBLEM.TYPE == "DETECTION":
        if not model_will_be_read and cfg.MODEL.SOURCE == "biapy" and cfg.DATA.N_CLASSES < 2:
            raise ValueError("'DATA.N_CLASSES' needs to be greater or equal 2 (binary case)")

        cpd = cfg.PROBLEM.DETECTION.CENTRAL_POINT_DILATION
        if len(cpd) == 1:
            cpd = cpd * 2 if cfg.PROBLEM.NDIM == "2D" else cpd * 3

        if len(cpd) != 3 and cfg.PROBLEM.NDIM == "3D":
            raise ValueError(
                "'PROBLEM.DETECTION.CENTRAL_POINT_DILATION' needs to be a list of three ints in a 3D problem"
            )
        elif len(cpd) != 2 and cfg.PROBLEM.NDIM == "2D":
            raise ValueError(
                "'PROBLEM.DETECTION.CENTRAL_POINT_DILATION' needs to be a list of two ints in a 2D problem"
            )

        opts.extend(["PROBLEM.DETECTION.CENTRAL_POINT_DILATION", cpd])

        if cfg.TEST.POST_PROCESSING.DET_WATERSHED:
            if len(cfg.TEST.POST_PROCESSING.DET_WATERSHED_FIRST_DILATION) != dim_count:
                raise ValueError(
                    "Each structure object defined in 'TEST.POST_PROCESSING.DET_WATERSHED_FIRST_DILATION' "
                    "needs to be of {} dimension".format(dim_count)
                )
            if (
                not cfg.TEST.POST_PROCESSING.MEASURE_PROPERTIES.ENABLE
                or not cfg.TEST.POST_PROCESSING.MEASURE_PROPERTIES.REMOVE_BY_PROPERTIES.ENABLE
            ):
                raise ValueError(
                    "'TEST.POST_PROCESSING.MEASURE_PROPERTIES.ENABLE' and "
                    "'TEST.POST_PROCESSING.MEASURE_PROPERTIES.REMOVE_BY_PROPERTIES.ENABLE' needs to be set when 'TEST.POST_PROCESSING.DET_WATERSHED' is enabled"
                )
            for lprop in cfg.TEST.POST_PROCESSING.MEASURE_PROPERTIES.REMOVE_BY_PROPERTIES.PROPS:
                if len(lprop) != 1:
                    raise ValueError(
                        "'TEST.POST_PROCESSING.MEASURE_PROPERTIES.REMOVE_BY_PROPERTIES.PROPS' can not be set with more than one property and that property"
                        " needs to be set to 'circularity' or 'sphericity'. This restriction is because 'TEST.POST_PROCESSING.DET_WATERSHED' is enabled"
                    )
                if lprop[0] not in ["circularity", "sphericity"]:
                    raise ValueError(
                        "Only 'circularity' or 'sphericity' can be used in 'TEST.POST_PROCESSING.MEASURE_PROPERTIES.REMOVE_BY_PROPERTIES.PROPS' "
                        "when 'TEST.POST_PROCESSING.DET_WATERSHED' is enabled"
                    )
        assert cfg.TEST.DET_TH_TYPE in ["manual", "auto"], "'TEST.DET_TH_TYPE' must be one of ['manual', 'auto']"
        if cfg.TEST.DET_POINT_CREATION_FUNCTION not in ["peak_local_max", "blob_log"]:
            raise ValueError("'TEST.DET_POINT_CREATION_FUNCTION' must be one between: ['peak_local_max', 'blob_log']")
        if cfg.MODEL.SOURCE == "torchvision":
            if cfg.MODEL.TORCHVISION_MODEL_NAME not in [
                "fasterrcnn_mobilenet_v3_large_320_fpn",
                "fasterrcnn_mobilenet_v3_large_fpn",
                "fasterrcnn_resnet50_fpn",
                "fasterrcnn_resnet50_fpn_v2",
                "fcos_resnet50_fpn",
                "ssd300_vgg16",
                "ssdlite320_mobilenet_v3_large",
                "retinanet_resnet50_fpn",
                "retinanet_resnet50_fpn_v2",
            ]:
                raise ValueError(
                    "'MODEL.SOURCE' must be in ['fasterrcnn_mobilenet_v3_large_320_fpn', 'fasterrcnn_mobilenet_v3_large_fpn', "
                    "'fasterrcnn_resnet50_fpn', 'fasterrcnn_resnet50_fpn_v2', 'fcos_resnet50_fpn', 'ssd300_vgg16', 'ssdlite320_mobilenet_v3_large', "
                    "'retinanet_resnet50_fpn', 'retinanet_resnet50_fpn_v2']"
                )
            if cfg.PROBLEM.NDIM == "3D":
                raise ValueError("TorchVision model's for detection are only available for 2D images")
            if cfg.TRAIN.ENABLE:
                raise NotImplementedError  # require bbox generator etc.

        if cfg.DATA.N_CLASSES > 2 and len(cfg.PROBLEM.DETECTION.DATA_CHANNEL_WEIGHTS) != 2:
            raise ValueError("When 'DATA.N_CLASSES' > 2, 'PROBLEM.DETECTION.DATA_CHANNEL_WEIGHTS' needs to have two weights: one for the background "
            "and one for the foreground")
            
    #### Super-resolution ####
    elif cfg.PROBLEM.TYPE == "SUPER_RESOLUTION":
        if not (cfg.PROBLEM.SUPER_RESOLUTION.UPSCALING):
            raise ValueError("Resolution scale must be provided with 'PROBLEM.SUPER_RESOLUTION.UPSCALING' variable")
        assert all(
            i > 0 for i in cfg.PROBLEM.SUPER_RESOLUTION.UPSCALING
        ), "'PROBLEM.SUPER_RESOLUTION.UPSCALING' are not positive integers"
        if len(cfg.PROBLEM.SUPER_RESOLUTION.UPSCALING) != dim_count:
            raise ValueError(f"'PROBLEM.SUPER_RESOLUTION.UPSCALING' needs to be a tuple of {dim_count} integers")
        if cfg.MODEL.SOURCE == "torchvision":
            raise ValueError("'MODEL.SOURCE' as 'torchvision' is not available in super-resolution workflow")
        if cfg.DATA.NORMALIZATION.TYPE not in ["div", "scale_range"]:
            raise ValueError("'DATA.NORMALIZATION.TYPE' in SR workflow needs to be in ['div','scale_range']")

    #### Self-supervision ####
    elif cfg.PROBLEM.TYPE == "SELF_SUPERVISED":
        if cfg.PROBLEM.SELF_SUPERVISED.PRETEXT_TASK == "crappify":
            if cfg.PROBLEM.SELF_SUPERVISED.RESIZING_FACTOR not in [2, 4, 6]:
                raise ValueError("'PROBLEM.SELF_SUPERVISED.RESIZING_FACTOR' not in [2,4,6]")
            if not check_value(cfg.PROBLEM.SELF_SUPERVISED.NOISE):
                raise ValueError("'PROBLEM.SELF_SUPERVISED.NOISE' not in [0, 1] range")
            if not model_will_be_read and model_arch == "mae":
                raise ValueError(
                    "'MODEL.ARCHITECTURE' can not be 'mae' when 'PROBLEM.SELF_SUPERVISED.PRETEXT_TASK' is 'crappify'"
                )
        elif cfg.PROBLEM.SELF_SUPERVISED.PRETEXT_TASK == "masking":
            if not model_will_be_read and model_arch != "mae":
                raise ValueError(
                    "'MODEL.ARCHITECTURE' needs to be 'mae' when 'PROBLEM.SELF_SUPERVISED.PRETEXT_TASK' is 'masking'"
                )
            assert cfg.MODEL.MAE_MASK_TYPE in [
                "random",
                "grid",
            ], "'MODEL.MAE_MASK_TYPE' needs to be in ['random', 'grid']"
            if cfg.MODEL.MAE_MASK_TYPE == "random" and not check_value(cfg.MODEL.MAE_MASK_RATIO):
                raise ValueError("'MODEL.MAE_MASK_RATIO' not in [0, 1] range")
        else:
            raise ValueError(
                "'PROBLEM.SELF_SUPERVISED.PRETEXT_TASK' needs to be among these options: ['crappify', 'masking']"
            )
        if cfg.MODEL.SOURCE == "torchvision":
            raise ValueError("'MODEL.SOURCE' as 'torchvision' is not available in self-supervised workflow")

    #### Denoising ####
    elif cfg.PROBLEM.TYPE == "DENOISING":
        loss_type_upper = [str(n).upper() for n in cfg.LOSS.TYPE]
        if cfg.PROBLEM.DENOISING.LOAD_GT_DATA or "BCE" in loss_type_upper or "HINGE" in loss_type_upper:
            if not cfg.DATA.TRAIN.GT_PATH and not cfg.DATA.TRAIN.INPUT_ZARR_MULTIPLE_DATA:
                raise ValueError(
                    "Supervised denoising (e.g., with CYCLEGAN or LOAD_GT_DATA=True) "
                    "requires ground truth. 'DATA.TRAIN.GT_PATH' must be provided."
                )
        else:
            if cfg.DATA.TEST.LOAD_GT:
                raise ValueError(
                    "Denoising is made in an unsupervised way so there is no ground truth required. Disable 'DATA.TEST.LOAD_GT'"
                )
            if not check_value(cfg.PROBLEM.DENOISING.N2V_PERC_PIX):
                raise ValueError("PROBLEM.DENOISING.N2V_PERC_PIX not in [0, 1] range")
        if cfg.MODEL.SOURCE == "torchvision":
            raise ValueError("'MODEL.SOURCE' as 'torchvision' is not available in denoising workflow")

    #### Classification ####
    elif cfg.PROBLEM.TYPE == "CLASSIFICATION":
        if cfg.MODEL.SOURCE == "torchvision":
            if cfg.MODEL.TORCHVISION_MODEL_NAME not in [
                "alexnet",
                "convnext_base",
                "convnext_large",
                "convnext_small",
                "convnext_tiny",
                "densenet121",
                "densenet161",
                "densenet169",
                "densenet201",
                "efficientnet_b0",
                "efficientnet_b1",
                "efficientnet_b2",
                "efficientnet_b3",
                "efficientnet_b4",
                "efficientnet_b5",
                "efficientnet_b6",
                "efficientnet_b7",
                "efficientnet_v2_l",
                "efficientnet_v2_m",
                "efficientnet_v2_s",
                "googlenet",
                "inception_v3",
                "maxvit_t",
                "mnasnet0_5",
                "mnasnet0_75",
                "mnasnet1_0",
                "mnasnet1_3",
                "mobilenet_v2",
                "mobilenet_v3_large",
                "mobilenet_v3_small",
                "quantized_googlenet",
                "quantized_inception_v3",
                "quantized_mobilenet_v2",
                "quantized_mobilenet_v3_large",
                "quantized_resnet18",
                "quantized_resnet50",
                "quantized_resnext101_32x8d",
                "quantized_resnext101_64x4d",
                "quantized_shufflenet_v2_x0_5",
                "quantized_shufflenet_v2_x1_0",
                "quantized_shufflenet_v2_x1_5",
                "quantized_shufflenet_v2_x2_0",
                "regnet_x_16gf",
                "regnet_x_1_6gf",
                "regnet_x_32gf",
                "regnet_x_3_2gf",
                "regnet_x_400mf",
                "regnet_x_800mf",
                "regnet_x_8gf",
                "regnet_y_128gf",
                "regnet_y_16gf",
                "regnet_y_1_6gf",
                "regnet_y_32gf",
                "regnet_y_3_2gf",
                "regnet_y_400mf",
                "regnet_y_800mf",
                "regnet_y_8gf",
                "resnet101",
                "resnet152",
                "resnet18",
                "resnet34",
                "resnet50",
                "resnext101_32x8d",
                "resnext101_64x4d",
                "resnext50_32x4d",
                "retinanet_resnet50_fpn",
                "shufflenet_v2_x0_5",
                "shufflenet_v2_x1_0",
                "shufflenet_v2_x1_5",
                "shufflenet_v2_x2_0",
                "squeezenet1_0",
                "squeezenet1_1",
                "swin_b",
                "swin_s",
                "swin_t",
                "swin_v2_b",
                "swin_v2_s",
                "swin_v2_t",
                "vgg11",
                "vgg11_bn",
                "vgg13",
                "vgg13_bn",
                "vgg16",
                "vgg16_bn",
                "vgg19",
                "vgg19_bn",
                "vit_b_16",
                "vit_b_32",
                "vit_h_14",
                "vit_l_16",
                "vit_l_32",
                "wide_resnet101_2",
                "wide_resnet50_2",
            ]:
                raise ValueError(
                    "'MODEL.SOURCE' must be in [ "
                    "'alexnet', 'convnext_base', 'convnext_large', 'convnext_small', 'convnext_tiny', 'densenet121', 'densenet161', "
                    "'densenet169', 'densenet201', 'efficientnet_b0', 'efficientnet_b1', 'efficientnet_b2', 'efficientnet_b3', "
                    "'efficientnet_b4', 'efficientnet_b5', 'efficientnet_b6', 'efficientnet_b7', 'efficientnet_v2_l', 'efficientnet_v2_m', "
                    "'efficientnet_v2_s', 'googlenet', 'inception_v3', 'maxvit_t', 'mnasnet0_5', 'mnasnet0_75', 'mnasnet1_0', 'mnasnet1_3', "
                    "'mobilenet_v2', 'mobilenet_v3_large', 'mobilenet_v3_small',  'quantized_googlenet', 'quantized_inception_v3', "
                    "'quantized_mobilenet_v2', 'quantized_mobilenet_v3_large', 'quantized_resnet18', 'quantized_resnet50', "
                    "'quantized_resnext101_32x8d', 'quantized_resnext101_64x4d', 'quantized_shufflenet_v2_x0_5', 'quantized_shufflenet_v2_x1_0', "
                    "'quantized_shufflenet_v2_x1_5', 'quantized_shufflenet_v2_x2_0', 'regnet_x_16gf', 'regnet_x_1_6gf', 'regnet_x_32gf', "
                    "'regnet_x_3_2gf', 'regnet_x_400mf', 'regnet_x_800mf', 'regnet_x_8gf', 'regnet_y_128gf', 'regnet_y_16gf', 'regnet_y_1_6gf', "
                    "'regnet_y_32gf', 'regnet_y_3_2gf', 'regnet_y_400mf', 'regnet_y_800mf', 'regnet_y_8gf', 'resnet101', 'resnet152', "
                    "'resnet18', 'resnet34', 'resnet50', 'resnext101_32x8d', 'resnext101_64x4d', 'resnext50_32x4d', 'retinanet_resnet50_fpn', "
                    "'shufflenet_v2_x0_5', 'shufflenet_v2_x1_0', 'shufflenet_v2_x1_5', 'shufflenet_v2_x2_0', "
                    "'squeezenet1_0', 'squeezenet1_1', 'swin_b', 'swin_s', 'swin_t', 'swin_v2_b', 'swin_v2_s', 'swin_v2_t', "
                    "'vgg11', 'vgg11_bn', 'vgg13', 'vgg13_bn', 'vgg16', 'vgg16_bn', 'vgg19', 'vgg19_bn', 'vit_b_16', 'vit_b_32', "
                    "'vit_h_14', 'vit_l_16', 'vit_l_32', 'wide_resnet101_2', 'wide_resnet50_2' "
                    "]"
                )

    #### Image to image ####
    elif cfg.PROBLEM.TYPE == "IMAGE_TO_IMAGE":
        if cfg.MODEL.SOURCE == "torchvision":
            raise ValueError("'MODEL.SOURCE' as 'torchvision' is not available in image to image workflow")
        if cfg.PROBLEM.IMAGE_TO_IMAGE.MULTIPLE_RAW_ONE_TARGET_LOADER:
            if cfg.TRAIN.ENABLE and cfg.DATA.VAL.FROM_TRAIN:
                raise ValueError(
                    "'DATA.VAL.FROM_TRAIN' can not be enabled when 'PROBLEM.IMAGE_TO_IMAGE.MULTIPLE_RAW_ONE_TARGET_LOADER' "
                    "is enabled: set it to False and give the validation data in 'DATA.VAL.PATH' and 'DATA.VAL.GT_PATH'"
                )
            if cfg.TRAIN.ENABLE and cfg.DATA.TRAIN.FILTER_SAMPLES.ENABLE:
                raise ValueError(
                    "'DATA.TRAIN.FILTER_SAMPLES.ENABLE' can not be enabled when 'PROBLEM.IMAGE_TO_IMAGE.MULTIPLE_RAW_ONE_TARGET_LOADER' is enabled too"
                )

            if cfg.TRAIN.ENABLE and cfg.DATA.VAL.FILTER_SAMPLES.ENABLE:
                raise ValueError(
                    "'DATA.VAL.FILTER_SAMPLES.ENABLE' can not be enabled when 'PROBLEM.IMAGE_TO_IMAGE.MULTIPLE_RAW_ONE_TARGET_LOADER' is enabled too"
                )

        if cfg.PROBLEM.IMAGE_TO_IMAGE.CHANNELS_PER_HEAD_INFO != []:
            assert sum(cfg.PROBLEM.IMAGE_TO_IMAGE.CHANNELS_PER_HEAD_INFO) == cfg.PROBLEM.IMAGE_TO_IMAGE.OUTPUT_CHANNELS, (
                "The sum of the channels per head info needs to be equal to the total number of output channels defined in 'PROBLEM.IMAGE_TO_IMAGE.OUTPUT_CHANNELS'. "
                f"Currently, the sum of 'PROBLEM.IMAGE_TO_IMAGE.CHANNELS_PER_HEAD_INFO' is {sum(cfg.PROBLEM.IMAGE_TO_IMAGE.CHANNELS_PER_HEAD_INFO)} while 'PROBLEM.IMAGE_TO_IMAGE.OUTPUT_CHANNELS' is {cfg.PROBLEM.IMAGE_TO_IMAGE.OUTPUT_CHANNELS}."
            )
        
    if cfg.DATA.VAL.FROM_TRAIN and cfg.DATA.PREPROCESS.VAL:
        print(
            "WARNING: validation preprocessing will be done based on 'DATA.PREPROCESS.TRAIN', as 'DATA.VAL.FROM_TRAIN' is selected"
        )

    ### Pre-processing ###
    if cfg.DATA.PREPROCESS.TRAIN or cfg.DATA.PREPROCESS.TEST or cfg.DATA.PREPROCESS.VAL:
        if cfg.DATA.PREPROCESS.RESIZE.ENABLE:
            if cfg.PROBLEM.TYPE == "DETECTION":
                raise ValueError("Resizing preprocessing is not available for the DETECTION workflow.")
            if cfg.PROBLEM.NDIM == "3D":
                if cfg.DATA.PREPROCESS.RESIZE.OUTPUT_SHAPE == (512, 512):
                    opts.extend(["DATA.PREPROCESS.RESIZE.OUTPUT_SHAPE", (512, 512, 512)])
                elif len(cfg.DATA.PREPROCESS.RESIZE.OUTPUT_SHAPE) != 3:
                    raise ValueError(
                        "When 'PROBLEM.NDIM' is 3D, 'DATA.PREPROCESS.RESIZE.OUTPUT_SHAPE' must indicate desired size for each dimension."
                        f"Given shape ({cfg.DATA.PREPROCESS.RESIZE.OUTPUT_SHAPE}) is not compatible."
                    )
            if cfg.PROBLEM.NDIM == "2D" and len(cfg.DATA.PREPROCESS.RESIZE.OUTPUT_SHAPE) != 2:
                raise ValueError(
                    "When 'PROBLEM.NDIM' is 2D, 'DATA.PREPROCESS.RESIZE.OUTPUT_SHAPE' must indicate desired size for each dimension."
                    f"Given shape ({cfg.DATA.PREPROCESS.RESIZE.OUTPUT_SHAPE}) is not compatible."
                )
            for i, s in enumerate(cfg.DATA.PREPROCESS.RESIZE.OUTPUT_SHAPE):
                if cfg.DATA.PATCH_SIZE[i] > s:
                    raise ValueError(
                        f"'DATA.PREPROCESS.RESIZE.OUTPUT_SHAPE' {cfg.DATA.PREPROCESS.RESIZE.OUTPUT_SHAPE} can not be smaller than 'DATA.PATCH_SIZE' {cfg.DATA.PATCH_SIZE}."
                    )
        if cfg.DATA.PREPROCESS.CANNY.ENABLE and cfg.PROBLEM.NDIM != "2D":
            raise ValueError("Canny or edge detection can not be activated when 'PROBLEM.NDIM' is 2D.")
        if cfg.DATA.PREPROCESS.MEDIAN_BLUR.ENABLE:
            if cfg.PROBLEM.NDIM == "2D" and len(cfg.DATA.PREPROCESS.MEDIAN_BLUR.KERNEL_SIZE) != 3:
                raise ValueError(
                    "When 'PROBLEM.NDIM' is 2D, 'DATA.PREPROCESS.MEDIAN_BLUR.KERNEL_SIZE' must indicate desired kernel size for each dimension, including channels (y,x,c)."
                    f"Given kernel size ({cfg.DATA.PREPROCESS.MEDIAN_BLUR.KERNEL_SIZE}) is not compatible."
                )
            elif cfg.PROBLEM.NDIM == "3D" and len(cfg.DATA.PREPROCESS.MEDIAN_BLUR.KERNEL_SIZE) != 4:
                raise ValueError(
                    "When 'PROBLEM.NDIM' is 3D, 'DATA.PREPROCESS.MEDIAN_BLUR.KERNEL_SIZE' must indicate desired kernel size for each dimension, including channels (z,y,x,c)."
                    f"Given kernel size ({cfg.DATA.PREPROCESS.MEDIAN_BLUR.KERNEL_SIZE}) is not compatible."
                )
        if cfg.DATA.PREPROCESS.MATCH_HISTOGRAM.ENABLE:
            if not os.path.exists(cfg.DATA.PREPROCESS.MATCH_HISTOGRAM.REFERENCE_PATH):
                raise ValueError(
                    f"Path pointed by 'DATA.PREPROCESS.MATCH_HISTOGRAM.REFERENCE_PATH' does not exist: {cfg.DATA.PREPROCESS.MATCH_HISTOGRAM.REFERENCE_PATH}"
                )
        if cfg.DATA.PREPROCESS.ZOOM.ENABLE and not cfg.TEST.BY_CHUNKS.ENABLE:
            raise ValueError("'DATA.PREPROCESS.ZOOM.ENABLE' can only be activated when 'TEST.BY_CHUNKS.ENABLE' is True")
        if cfg.DATA.PREPROCESS.ZOOM.ENABLE and len(cfg.DATA.PREPROCESS.ZOOM.ZOOM_FACTOR) != len(
            cfg.DATA.TEST.INPUT_IMG_AXES_ORDER
        ):
            raise ValueError(
                "'DATA.PREPROCESS.ZOOM.ZOOM_FACTOR' needs to have the same length as 'DATA.TEST.INPUT_IMG_AXES_ORDER'"
            )

    #### Data ####
    if cfg.DATA.OME_ZARR.VERSION not in (0.4, 0.5):
        raise ValueError("'DATA.OME_ZARR.VERSION' must be 0.4 or 0.5")
    if not isinstance(cfg.DATA.OME_ZARR.PYRAMID_LEVELS, int) or cfg.DATA.OME_ZARR.PYRAMID_LEVELS < 1:
        raise ValueError("'DATA.OME_ZARR.PYRAMID_LEVELS' must be an integer greater than 0")
    if cfg.TRAIN.ENABLE:
        if check_data_paths:
            if not os.path.exists(cfg.DATA.TRAIN.PATH):
                raise ValueError("Train data dir not found: {}".format(cfg.DATA.TRAIN.PATH))
            if (
                not os.path.exists(cfg.DATA.TRAIN.GT_PATH)
                and cfg.PROBLEM.TYPE not in ["DENOISING", "CLASSIFICATION", "SELF_SUPERVISED"]
                and not cfg.DATA.TRAIN.INPUT_ZARR_MULTIPLE_DATA
            ):
                raise ValueError("Train mask data dir not found: {}".format(cfg.DATA.TRAIN.GT_PATH))
            if not cfg.DATA.VAL.FROM_TRAIN:
                if not os.path.exists(cfg.DATA.VAL.PATH):
                    raise ValueError("Validation data dir not found: {}".format(cfg.DATA.VAL.PATH))
                if (
                    not os.path.exists(cfg.DATA.VAL.GT_PATH)
                    and cfg.PROBLEM.TYPE not in ["DENOISING", "CLASSIFICATION", "SELF_SUPERVISED"]
                    and not cfg.DATA.VAL.INPUT_ZARR_MULTIPLE_DATA
                ):
                    raise ValueError("Validation mask data dir not found: {}".format(cfg.DATA.VAL.GT_PATH))
        if cfg.DATA.TRAIN.INPUT_ZARR_MULTIPLE_DATA:
            if cfg.PROBLEM.NDIM != "3D":
                raise ValueError("'DATA.TRAIN.INPUT_ZARR_MULTIPLE_DATA' to True is only implemented in 3D workflows")
            # Empty raw path: the image itself (e.g. an OME-Zarr image with its labels), except for synapses
            if cfg.DATA.TRAIN.INPUT_ZARR_MULTIPLE_DATA_RAW_PATH == "" and cfg.PROBLEM.INSTANCE_SEG.TYPE == "synapses":
                raise ValueError(
                    "'DATA.TRAIN.INPUT_ZARR_MULTIPLE_DATA_RAW_PATH' needs to be set when 'DATA.TRAIN.INPUT_ZARR_MULTIPLE_DATA' is used."
                )
            if cfg.PROBLEM.INSTANCE_SEG.TYPE == "regular":
                if cfg.DATA.TRAIN.INPUT_ZARR_MULTIPLE_DATA_GT_PATH == "":
                    raise ValueError(
                        "'DATA.TRAIN.INPUT_ZARR_MULTIPLE_DATA_GT_PATH' needs to be set when 'DATA.TRAIN.INPUT_ZARR_MULTIPLE_DATA' is used."
                    )
            else:  # synapses
                if cfg.DATA.TRAIN.INPUT_ZARR_MULTIPLE_DATA_ID_PATH == "":
                    raise ValueError(
                        "'DATA.TRAIN.INPUT_ZARR_MULTIPLE_DATA_ID_PATH' needs to be set when 'DATA.TRAIN.INPUT_ZARR_MULTIPLE_DATA' is used "
                        "and PROBLEM.INSTANCE_SEG.TYPE == 'synapses'"
                    )
                # if cfg.DATA.TRAIN.INPUT_ZARR_MULTIPLE_DATA_TYPES_PATH == "":
                #     raise ValueError(
                #         "'DATA.TRAIN.INPUT_ZARR_MULTIPLE_DATA_TYPES_PATH' needs to be set when 'DATA.TRAIN.INPUT_ZARR_MULTIPLE_DATA' is used "
                #         "and PROBLEM.INSTANCE_SEG.TYPE == 'synapses'"
                #     )
                if cfg.DATA.TRAIN.INPUT_ZARR_MULTIPLE_DATA_PARTNERS_PATH == "":
                    raise ValueError(
                        "'DATA.TRAIN.INPUT_ZARR_MULTIPLE_DATA_PARTNERS_PATH' needs to be set when 'DATA.TRAIN.INPUT_ZARR_MULTIPLE_DATA' is used "
                        "and PROBLEM.INSTANCE_SEG.TYPE == 'synapses'"
                    )
                if cfg.DATA.TRAIN.INPUT_ZARR_MULTIPLE_DATA_LOCATIONS_PATH == "":
                    raise ValueError(
                        "'DATA.TRAIN.INPUT_ZARR_MULTIPLE_DATA_LOCATIONS_PATH' needs to be set when 'DATA.TRAIN.INPUT_ZARR_MULTIPLE_DATA' is used "
                        "and PROBLEM.INSTANCE_SEG.TYPE == 'synapses'"
                    )
                if cfg.DATA.TRAIN.INPUT_ZARR_MULTIPLE_DATA_RESOLUTION_PATH == "":
                    raise ValueError(
                        "'DATA.TRAIN.INPUT_ZARR_MULTIPLE_DATA_RESOLUTION_PATH' needs to be set when 'DATA.TRAIN.INPUT_ZARR_MULTIPLE_DATA' is used "
                        "and PROBLEM.INSTANCE_SEG.TYPE == 'synapses'"
                    )

        if cfg.DATA.VAL.INPUT_ZARR_MULTIPLE_DATA:
            if cfg.PROBLEM.NDIM != "3D":
                raise ValueError("'DATA.VAL.INPUT_ZARR_MULTIPLE_DATA' to True is only implemented in 3D workflows")
            if cfg.DATA.VAL.INPUT_ZARR_MULTIPLE_DATA_RAW_PATH == "" and cfg.PROBLEM.INSTANCE_SEG.TYPE == "synapses":
                raise ValueError(
                    "'DATA.VAL.INPUT_ZARR_MULTIPLE_DATA_RAW_PATH'needs to be set when 'DATA.VAL.INPUT_ZARR_MULTIPLE_DATA' is used."
                )
            if cfg.PROBLEM.INSTANCE_SEG.TYPE == "regular":
                if cfg.DATA.VAL.INPUT_ZARR_MULTIPLE_DATA_GT_PATH == "":
                    raise ValueError(
                        "'DATA.VAL.INPUT_ZARR_MULTIPLE_DATA_GT_PATH' needs to be set when 'DATA.VAL.INPUT_ZARR_MULTIPLE_DATA' is used."
                    )
            else:  # synapses
                if cfg.DATA.VAL.INPUT_ZARR_MULTIPLE_DATA_ID_PATH == "":
                    raise ValueError(
                        "'DATA.VAL.INPUT_ZARR_MULTIPLE_DATA_ID_PATH' needs to be set when 'DATA.VAL.INPUT_ZARR_MULTIPLE_DATA' is used "
                        "and PROBLEM.INSTANCE_SEG.TYPE == 'synapses'"
                    )
                # if cfg.DATA.VAL.INPUT_ZARR_MULTIPLE_DATA_TYPES_PATH == "":
                #     raise ValueError(
                #         "'DATA.VAL.INPUT_ZARR_MULTIPLE_DATA_TYPES_PATH' needs to be set when 'DATA.VAL.INPUT_ZARR_MULTIPLE_DATA' is used "
                #         "and PROBLEM.INSTANCE_SEG.TYPE == 'synapses'"
                #     )
                if cfg.DATA.VAL.INPUT_ZARR_MULTIPLE_DATA_PARTNERS_PATH == "":
                    raise ValueError(
                        "'DATA.VAL.INPUT_ZARR_MULTIPLE_DATA_PARTNERS_PATH' needs to be set when 'DATA.VAL.INPUT_ZARR_MULTIPLE_DATA' is used "
                        "and PROBLEM.INSTANCE_SEG.TYPE == 'synapses'"
                    )
                if cfg.DATA.VAL.INPUT_ZARR_MULTIPLE_DATA_LOCATIONS_PATH == "":
                    raise ValueError(
                        "'DATA.VAL.INPUT_ZARR_MULTIPLE_DATA_LOCATIONS_PATH' needs to be set when 'DATA.VAL.INPUT_ZARR_MULTIPLE_DATA' is used "
                        "and PROBLEM.INSTANCE_SEG.TYPE == 'synapses'"
                    )
                if cfg.DATA.VAL.INPUT_ZARR_MULTIPLE_DATA_RESOLUTION_PATH == "":
                    raise ValueError(
                        "'DATA.VAL.INPUT_ZARR_MULTIPLE_DATA_RESOLUTION_PATH' needs to be set when 'DATA.VAL.INPUT_ZARR_MULTIPLE_DATA' is used "
                        "and PROBLEM.INSTANCE_SEG.TYPE == 'synapses'"
                    )

    if cfg.TEST.ENABLE:
        if cfg.DATA.TEST.USE_VAL_AS_TEST and check_data_paths:
            path_to_check = cfg.DATA.VAL.PATH if not cfg.DATA.VAL.FROM_TRAIN else cfg.DATA.TRAIN.PATH
            if not os.path.exists(path_to_check):
                raise ValueError("Test data not found: {}".format(path_to_check))
            if (
                cfg.DATA.TEST.LOAD_GT
                and not os.path.exists(cfg.DATA.TEST.GT_PATH)
                and cfg.PROBLEM.TYPE not in ["CLASSIFICATION", "SELF_SUPERVISED"]
                and not cfg.DATA.TEST.INPUT_ZARR_MULTIPLE_DATA
            ):
                raise ValueError("Test data mask not found: {}".format(cfg.DATA.TEST.GT_PATH))

        if cfg.PROBLEM.TYPE == "CLASSIFICATION":
            use_gt = False
            if cfg.DATA.TEST.LOAD_GT or cfg.DATA.TEST.USE_VAL_AS_TEST:
                use_gt = True
                
            expected_classes = cfg.DATA.N_CLASSES if use_gt else 1
            list_of_classes = next(os_walk_clean(cfg.DATA.TEST.PATH))[1]
            if len(list_of_classes) < 1:
                raise ValueError("There is no folder/class for test in {}".format(cfg.DATA.TEST.PATH))

            if expected_classes:
                if expected_classes != len(list_of_classes):
                    if use_gt:
                        mess = f"Found {len(list_of_classes)} number of classes for test (folders: {list_of_classes}) "\
                        + f"but 'DATA.N_CLASSES' was set to {expected_classes}. They must match. Aborting..."
                    else:
                        mess = f"Found {len(list_of_classes)} number of classes for test (folders: {list_of_classes}) "\
                        + f"but 'DATA.N_CLASSES' was set to 1 because 'DATA.TEST.LOAD_GT' is False, so a unique folder "\
                        + "containing all the samples is expected. Aborting..."
                    raise ValueError(mess)
                else:
                    print("Found {} test classes".format(len(list_of_classes)))
            
        if cfg.DATA.TEST.ROI_MASK.ENABLE:
            if cfg.DATA.TEST.ROI_MASK.PATH == "":
                raise ValueError("'DATA.TEST.ROI_MASK.PATH' needs to be set when 'DATA.TEST.ROI_MASK.ENABLE' is True")
            if check_data_paths and not os.path.exists(cfg.DATA.TEST.ROI_MASK.PATH):
                raise ValueError(f"'DATA.TEST.ROI_MASK.PATH' not found: {cfg.DATA.TEST.ROI_MASK.PATH}")

        if cfg.TEST.BY_CHUNKS.ENABLE:
            if cfg.PROBLEM.TYPE not in ["SEMANTIC_SEG", "INSTANCE_SEG", "DETECTION"]:
                raise ValueError("'TEST.BY_CHUNKS' can only be activated in 'SEMANTIC_SEG', 'INSTANCE_SEG' and 'DETECTION' workflows")
            if cfg.PROBLEM.NDIM == "2D":
                raise ValueError("'TEST.BY_CHUNKS' can not be activated when 'PROBLEM.NDIM' is 2D")
            _valid_phases = {"prediction", "instance_creation", "instance_merging"}
            if not isinstance(cfg.TEST.BY_CHUNKS.PHASES, (list, tuple)) or len(cfg.TEST.BY_CHUNKS.PHASES) == 0:
                raise ValueError("'TEST.BY_CHUNKS.PHASES' must be a non-empty list")
            assert set(cfg.TEST.BY_CHUNKS.PHASES).issubset(_valid_phases), f"'TEST.BY_CHUNKS.PHASES' can only contain these values: {_valid_phases}"
            if cfg.TEST.BY_CHUNKS.WORKFLOW_PROCESS.ENABLE:
                assert cfg.TEST.BY_CHUNKS.WORKFLOW_PROCESS.TYPE in [
                    "chunk_by_chunk",
                    "entire_pred",
                ], "'TEST.BY_CHUNKS.WORKFLOW_PROCESS.TYPE' needs to be in ['chunk_by_chunk', 'entire_pred']"
                patches_per_tile = cfg.TEST.BY_CHUNKS.WORKFLOW_PROCESS.PATCHES_PER_TILE
                if len(patches_per_tile) != 3 or any(x < 1 for x in patches_per_tile):
                    raise ValueError(
                        "'TEST.BY_CHUNKS.WORKFLOW_PROCESS.PATCHES_PER_TILE' must be a (z,y,x) tuple of positive integers"
                    )
                if not (0 < cfg.TEST.BY_CHUNKS.WORKFLOW_PROCESS.INSTANCE_SEG_MERGE_IOU_TH <= 1):
                    raise ValueError("'TEST.BY_CHUNKS.WORKFLOW_PROCESS.INSTANCE_SEG_MERGE_IOU_TH' must be in (0, 1]")
                # Tiles are groups of 'PATCHES_PER_TILE' consecutive patches, numbered on a grid anchored at
                # Z=0 that is shared by every job (so that jobs splitting the same volume by 'Z_START'/'Z_END'
                # agree on where each tile is). If a split point falls in the middle of a tile instead of on a
                # tile boundary, that tile is a different, partial one in each of the two jobs: each considers
                # its partial patch count "complete", post-processes it and writes it with the rest of the
                # tile left as background, and the later job's write silently overwrites the earlier job's
                # (Zarr writes replace the region, they do not merge). Requiring the split points to land on
                # tile boundaries keeps every tile fully owned by exactly one job.
                if cfg.TEST.BY_CHUNKS.WORKFLOW_PROCESS.TYPE == "chunk_by_chunk" and (
                    cfg.TEST.BY_CHUNKS.Z_START != -1 or cfg.TEST.BY_CHUNKS.Z_END != -1
                ):
                    tile_step_z = (cfg.DATA.PATCH_SIZE[0] - 2 * cfg.DATA.TEST.PADDING[0]) * patches_per_tile[0]
                    if cfg.TEST.BY_CHUNKS.Z_START != -1 and cfg.TEST.BY_CHUNKS.Z_START % tile_step_z != 0:
                        raise ValueError(
                            f"'TEST.BY_CHUNKS.Z_START' ({cfg.TEST.BY_CHUNKS.Z_START}) must be a multiple of the "
                            f"tile size along Z ({tile_step_z} = (DATA.PATCH_SIZE[0] - 2*DATA.TEST.PADDING[0]) * "
                            "PATCHES_PER_TILE[0]) or -1. Otherwise the tile straddling the split is written "
                            "partially and independently by two jobs, and one write silently overwrites the other."
                        )
                    if cfg.TEST.BY_CHUNKS.Z_END != -1 and cfg.TEST.BY_CHUNKS.Z_END % tile_step_z != 0:
                        raise ValueError(
                            f"'TEST.BY_CHUNKS.Z_END' ({cfg.TEST.BY_CHUNKS.Z_END}) must be a multiple of the tile "
                            f"size along Z ({tile_step_z} = (DATA.PATCH_SIZE[0] - 2*DATA.TEST.PADDING[0]) * "
                            "PATCHES_PER_TILE[0]) or -1. Otherwise the tile straddling the split is written "
                            "partially and independently by two jobs, and one write silently overwrites the other."
                        )
            if cfg.TEST.BY_CHUNKS.Z_START != -1 and cfg.TEST.BY_CHUNKS.Z_START < 0:
                raise ValueError("'TEST.BY_CHUNKS.Z_START' must be -1 (disabled) or a non-negative integer")
            if cfg.TEST.BY_CHUNKS.Z_END != -1 and cfg.TEST.BY_CHUNKS.Z_END <= 0:
                raise ValueError("'TEST.BY_CHUNKS.Z_END' must be -1 (disabled) or a positive integer")
            if cfg.TEST.BY_CHUNKS.Z_START != -1 and cfg.TEST.BY_CHUNKS.Z_END != -1:
                if cfg.TEST.BY_CHUNKS.Z_START >= cfg.TEST.BY_CHUNKS.Z_END:
                    raise ValueError("'TEST.BY_CHUNKS.Z_START' must be less than 'TEST.BY_CHUNKS.Z_END'")
            if len(cfg.DATA.TEST.INPUT_IMG_AXES_ORDER) < 3:
                raise ValueError("'DATA.TEST.INPUT_IMG_AXES_ORDER' needs to be at least of length 3, e.g., 'ZYX'")
            if cfg.DATA.TEST.INPUT_ZARR_MULTIPLE_DATA:
                if cfg.DATA.TEST.INPUT_ZARR_MULTIPLE_DATA_RAW_PATH == "" and cfg.PROBLEM.INSTANCE_SEG.TYPE == "synapses":
                    raise ValueError(
                        "'DATA.TEST.INPUT_ZARR_MULTIPLE_DATA_RAW_PATH' needs to be set when "
                        "'DATA.TEST.INPUT_ZARR_MULTIPLE_DATA' is used."
                    )
                if cfg.DATA.TEST.LOAD_GT:
                    if cfg.PROBLEM.INSTANCE_SEG.TYPE == "regular":
                        if cfg.DATA.TEST.INPUT_ZARR_MULTIPLE_DATA_GT_PATH == "":
                            raise ValueError(
                                "'DATA.TEST.INPUT_ZARR_MULTIPLE_DATA_GT_PATH' needs to be set when "
                                "'DATA.TEST.INPUT_ZARR_MULTIPLE_DATA' is used."
                            )
                    else:  # synapses
                        if cfg.DATA.TEST.INPUT_ZARR_MULTIPLE_DATA_ID_PATH == "":
                            raise ValueError(
                                "'DATA.TEST.INPUT_ZARR_MULTIPLE_DATA_ID_PATH' needs to be set when 'DATA.TEST.INPUT_ZARR_MULTIPLE_DATA' is used "
                                "and PROBLEM.INSTANCE_SEG.TYPE == 'synapses'"
                            )
                        # if cfg.DATA.TEST.INPUT_ZARR_MULTIPLE_DATA_TYPES_PATH == "":
                        #     raise ValueError(
                        #         "'DATA.TEST.INPUT_ZARR_MULTIPLE_DATA_TYPES_PATH' needs to be set when 'DATA.TEST.INPUT_ZARR_MULTIPLE_DATA' is used "
                        #         "and PROBLEM.INSTANCE_SEG.TYPE == 'synapses'"
                        #     )
                        if cfg.DATA.TEST.INPUT_ZARR_MULTIPLE_DATA_PARTNERS_PATH == "":
                            raise ValueError(
                                "'DATA.TEST.INPUT_ZARR_MULTIPLE_DATA_PARTNERS_PATH' needs to be set when 'DATA.TEST.INPUT_ZARR_MULTIPLE_DATA' is used "
                                "and PROBLEM.INSTANCE_SEG.TYPE == 'synapses'"
                            )
                        if cfg.DATA.TEST.INPUT_ZARR_MULTIPLE_DATA_LOCATIONS_PATH == "":
                            raise ValueError(
                                "'DATA.TEST.INPUT_ZARR_MULTIPLE_DATA_LOCATIONS_PATH' needs to be set when 'DATA.TEST.INPUT_ZARR_MULTIPLE_DATA' is used "
                                "and PROBLEM.INSTANCE_SEG.TYPE == 'synapses'"
                            )
                        if cfg.DATA.TEST.INPUT_ZARR_MULTIPLE_DATA_RESOLUTION_PATH == "":
                            raise ValueError(
                                "'DATA.TEST.INPUT_ZARR_MULTIPLE_DATA_RESOLUTION_PATH' needs to be set when 'DATA.TEST.INPUT_ZARR_MULTIPLE_DATA' is used "
                                "and PROBLEM.INSTANCE_SEG.TYPE == 'synapses'"
                            )

    if cfg.TRAIN.ENABLE:
        if cfg.DATA.VAL.FROM_TRAIN and not cfg.DATA.VAL.CROSS_VAL and cfg.DATA.VAL.SPLIT_TRAIN <= 0:
            raise ValueError("'DATA.VAL.SPLIT_TRAIN' needs to be > 0 when 'DATA.VAL.FROM_TRAIN' == True")

        if cfg.PROBLEM.NDIM == "2D" and cfg.DATA.TRAIN.INPUT_IMG_AXES_ORDER != "TZCYX":
            raise ValueError("'DATA.TRAIN.INPUT_IMG_AXES_ORDER' can not be set in 2D problems")
        if cfg.PROBLEM.NDIM == "2D" and cfg.DATA.TRAIN.INPUT_MASK_AXES_ORDER != "TZCYX":
            raise ValueError("'DATA.TRAIN.INPUT_MASK_AXES_ORDER' can not be set in 2D problems")
        if len(cfg.DATA.TRAIN.INPUT_IMG_AXES_ORDER) < 3:
            raise ValueError("'DATA.TRAIN.INPUT_IMG_AXES_ORDER' needs to be at least of length 3, e.g., 'ZYX'")
        if len(cfg.DATA.TRAIN.INPUT_MASK_AXES_ORDER) < 3:
            raise ValueError("'DATA.TRAIN.INPUT_MASK_AXES_ORDER' needs to be at least of length 3, e.g., 'ZYX'")

        if cfg.PROBLEM.NDIM == "2D" and cfg.DATA.VAL.INPUT_IMG_AXES_ORDER != "TZCYX":
            raise ValueError("'DATA.VAL.INPUT_IMG_AXES_ORDER' can not be set in 2D problems")
        if cfg.PROBLEM.NDIM == "2D" and cfg.DATA.VAL.INPUT_MASK_AXES_ORDER != "TZCYX":
            raise ValueError("'DATA.VAL.INPUT_MASK_AXES_ORDER' can not be set in 2D problems")
        if len(cfg.DATA.VAL.INPUT_IMG_AXES_ORDER) < 3:
            raise ValueError("'DATA.VAL.INPUT_IMG_AXES_ORDER' needs to be at least of length 3, e.g., 'ZYX'")
        if len(cfg.DATA.VAL.INPUT_MASK_AXES_ORDER) < 3:
            raise ValueError("'DATA.VAL.INPUT_MASK_AXES_ORDER' needs to be at least of length 3, e.g., 'ZYX'")

    if cfg.DATA.VAL.CROSS_VAL:
        if not cfg.DATA.VAL.FROM_TRAIN:
            raise ValueError("'DATA.VAL.CROSS_VAL' can only be used when 'DATA.VAL.FROM_TRAIN' is True")
        if cfg.DATA.VAL.CROSS_VAL_NFOLD < cfg.DATA.VAL.CROSS_VAL_FOLD:
            raise ValueError("'DATA.VAL.CROSS_VAL_NFOLD' can not be less than 'DATA.VAL.CROSS_VAL_FOLD'")
    if cfg.DATA.TEST.USE_VAL_AS_TEST and not cfg.DATA.VAL.FROM_TRAIN:
        raise ValueError("'DATA.TEST.USE_VAL_AS_TEST' requires 'DATA.VAL.FROM_TRAIN'")
    if len(cfg.DATA.TRAIN.RESOLUTION) != 1 and len(cfg.DATA.TRAIN.RESOLUTION) != dim_count:
        raise ValueError(
            "When PROBLEM.NDIM == {} DATA.TRAIN.RESOLUTION tuple must be length {}, given {}.".format(
                cfg.PROBLEM.NDIM, dim_count, cfg.DATA.TRAIN.RESOLUTION
            )
        )
    if len(cfg.DATA.VAL.RESOLUTION) != 1 and len(cfg.DATA.VAL.RESOLUTION) != dim_count:
        raise ValueError(
            "When PROBLEM.NDIM == {} DATA.VAL.RESOLUTION tuple must be length {}, given {}.".format(
                cfg.PROBLEM.NDIM, dim_count, cfg.DATA.VAL.RESOLUTION
            )
        )
    if cfg.TEST.MODEL_2D_ON_3D.ENABLE:
        if len(cfg.DATA.TEST.RESOLUTION) != 2 and len(cfg.DATA.TEST.RESOLUTION) != 3:
            raise ValueError(
                "'DATA.TEST.RESOLUTION' needs to be a tuple with 2 or 3 values (both valid because "
                "'TEST.MODEL_2D_ON_3D.ENABLE' is activated in this case)"
            )
    else:
        if len(cfg.DATA.TEST.RESOLUTION) != 1 and len(cfg.DATA.TEST.RESOLUTION) != dim_count:
            raise ValueError(
                "When PROBLEM.NDIM == {} DATA.TEST.RESOLUTION tuple must be length {}, given {}.".format(
                    cfg.PROBLEM.NDIM, dim_count, cfg.DATA.TEST.RESOLUTION
                )
            )

    if len(cfg.DATA.TRAIN.OVERLAP) != dim_count:
        raise ValueError(
            "When PROBLEM.NDIM == {} DATA.TRAIN.OVERLAP tuple must be length {}, given {}.".format(
                cfg.PROBLEM.NDIM, dim_count, cfg.DATA.TRAIN.OVERLAP
            )
        )
    if any(not check_value(x) for x in cfg.DATA.TRAIN.OVERLAP):
        raise ValueError("DATA.TRAIN.OVERLAP not in [0, 1] range")
    if len(cfg.DATA.TRAIN.PADDING) != dim_count:
        raise ValueError(
            "When PROBLEM.NDIM == {} DATA.TRAIN.PADDING tuple must be length {}, given {}.".format(
                cfg.PROBLEM.NDIM, dim_count, cfg.DATA.TRAIN.PADDING
            )
        )
    if len(cfg.DATA.VAL.OVERLAP) != dim_count:
        raise ValueError(
            "When PROBLEM.NDIM == {} DATA.VAL.OVERLAP tuple must be length {}, given {}.".format(
                cfg.PROBLEM.NDIM, dim_count, cfg.DATA.VAL.OVERLAP
            )
        )
    if any(not check_value(x) for x in cfg.DATA.VAL.OVERLAP):
        raise ValueError("DATA.VAL.OVERLAP not in [0, 1] range")
    if len(cfg.DATA.VAL.PADDING) != dim_count:
        raise ValueError(
            "When PROBLEM.NDIM == {} DATA.VAL.PADDING tuple must be length {}, given {}.".format(
                cfg.PROBLEM.NDIM, dim_count, cfg.DATA.VAL.PADDING
            )
        )
    if len(cfg.DATA.TEST.OVERLAP) != dim_count:
        raise ValueError(
            "When PROBLEM.NDIM == {} DATA.TEST.OVERLAP tuple must be length {}, given {}.".format(
                cfg.PROBLEM.NDIM, dim_count, cfg.DATA.TEST.OVERLAP
            )
        )
    if any(not check_value(x) for x in cfg.DATA.TEST.OVERLAP):
        raise ValueError("DATA.TEST.OVERLAP not in [0, 1] range")
    if len(cfg.DATA.TEST.PADDING) != dim_count:
        raise ValueError(
            "When PROBLEM.NDIM == {} DATA.TEST.PADDING tuple must be length {}, given {}.".format(
                cfg.PROBLEM.NDIM, dim_count, cfg.DATA.TEST.PADDING
            )
        )
    if len(cfg.DATA.PATCH_SIZE) != dim_count + 1:
        if cfg.MODEL.SOURCE != "bmz":
            raise ValueError(
                "When PROBLEM.NDIM == {} DATA.PATCH_SIZE tuple must be length {}, given {}.".format(
                    cfg.PROBLEM.NDIM, dim_count + 1, cfg.DATA.PATCH_SIZE
                )
            )
        else:
            print(
                "WARNING: when PROBLEM.NDIM == {} DATA.PATCH_SIZE tuple must be length {}, given {}. Not an error "
                "because you are using a model from BioImage Model Zoo (BMZ) and the patch size will be determined by the model."
                " However, this message is printed so you are aware of this. "
            )
    assert cfg.DATA.NORMALIZATION.TYPE in [
        "div",
        "scale_range",
        "zero_mean_unit_variance",
    ], "DATA.NORMALIZATION.TYPE not in ['div', 'scale_range', 'zero_mean_unit_variance']"
    if cfg.DATA.NORMALIZATION.PERC_CLIP.ENABLE:
        if cfg.DATA.NORMALIZATION.PERC_CLIP.LOWER_PERC == -1 and cfg.DATA.NORMALIZATION.PERC_CLIP.LOWER_VALUE == -1:
            raise ValueError(
                "'DATA.NORMALIZATION.PERC_CLIP.LOWER_PERC' or 'DATA.NORMALIZATION.PERC_CLIP.LOWER_VALUE' need to be set when DATA.NORMALIZATION.PERC_CLIP.ENABLE == 'True'"
            )
        if cfg.DATA.NORMALIZATION.PERC_CLIP.UPPER_PERC == -1 and cfg.DATA.NORMALIZATION.PERC_CLIP.UPPER_VALUE == -1:
            raise ValueError(
                "'DATA.NORMALIZATION.PERC_CLIP.UPPER_PERC' or 'DATA.NORMALIZATION.PERC_CLIP.UPPER_VALUE' need to be set when DATA.NORMALIZATION.PERC_CLIP.ENABLE == 'True'"
            )
        if not check_value(cfg.DATA.NORMALIZATION.PERC_CLIP.LOWER_PERC, value_range=(0, 100)):
            raise ValueError("'DATA.NORMALIZATION.PERC_CLIP.LOWER_PERC' not in [0, 100] range")
        if not check_value(cfg.DATA.NORMALIZATION.PERC_CLIP.UPPER_PERC, value_range=(0, 100)):
            raise ValueError("'DATA.NORMALIZATION.PERC_CLIP.UPPER_PERC' not in [0, 100] range")
    scale_range_perc = (cfg.DATA.NORMALIZATION.SCALE_RANGE.LOWER_PERC, cfg.DATA.NORMALIZATION.SCALE_RANGE.UPPER_PERC)
    if scale_range_perc != (0, 100):
        if cfg.DATA.NORMALIZATION.TYPE != "scale_range":
            raise ValueError(
                "'DATA.NORMALIZATION.SCALE_RANGE.LOWER_PERC'/'UPPER_PERC' need 'DATA.NORMALIZATION.TYPE' = 'scale_range'"
            )
        if not (0 <= scale_range_perc[0] < scale_range_perc[1] <= 100):
            raise ValueError(
                "'DATA.NORMALIZATION.SCALE_RANGE.LOWER_PERC'/'UPPER_PERC' must satisfy 0 <= lower < upper <= 100. "
                f"Provided: {scale_range_perc}"
            )

    if cfg.DATA.NORMALIZATION.TARGET.ENABLE:
        tnorm = cfg.DATA.NORMALIZATION.TARGET
        target_type = tnorm.TYPE if tnorm.TYPE != "" else cfg.DATA.NORMALIZATION.TYPE
        if target_type not in ("zero_mean_unit_variance", "scale_range", "div"):
            raise ValueError(f"'DATA.NORMALIZATION.TARGET' doesn't support '{target_type}' normalization")
        fixed_clip = tnorm.PERC_CLIP.LOWER_VALUE[0] != -1 or tnorm.PERC_CLIP.UPPER_VALUE[0] != -1
        perc_clip = tnorm.PERC_CLIP.LOWER_PERC != -1 or tnorm.PERC_CLIP.UPPER_PERC != -1
        if tnorm.PERC_CLIP.ENABLE:
            if fixed_clip == perc_clip:
                raise ValueError(
                    "Set either 'DATA.NORMALIZATION.TARGET.PERC_CLIP.LOWER_PERC'/'UPPER_PERC' or 'LOWER_VALUE'/'UPPER_VALUE'"
                )
            if perc_clip:
                for key in ["LOWER_PERC", "UPPER_PERC"]:
                    if not check_value(tnorm.PERC_CLIP[key], value_range=(0, 100)):
                        raise ValueError(f"'DATA.NORMALIZATION.TARGET.PERC_CLIP.{key}' not in [0, 100] range")
        if target_type == "zero_mean_unit_variance":
            fixed_stats = tnorm.ZERO_MEAN_UNIT_VAR.MEAN_VAL[0] != -1
            if fixed_stats != (tnorm.ZERO_MEAN_UNIT_VAR.STD_VAL[0] != -1):
                raise ValueError("Set both or none of 'DATA.NORMALIZATION.TARGET.ZERO_MEAN_UNIT_VAR.MEAN_VAL'/'STD_VAL'")
            if fixed_stats and tnorm.PERC_CLIP.ENABLE and perc_clip:
                raise ValueError("Fixed target mean/std need fixed 'DATA.NORMALIZATION.TARGET.PERC_CLIP' values")

    ### Model ###
    if not model_will_be_read and cfg.MODEL.SOURCE == "biapy":
        assert model_arch in [
            "unet",
            "resunet",
            "resunet++",
            "attention_unet",
            "multiresunet",
            "seunet",
            "resunet_se",
            "simple_cnn",
            "efficientnet_b0",
            "efficientnet_b1",
            "efficientnet_b2",
            "efficientnet_b3",
            "efficientnet_b4",
            "efficientnet_b5",
            "efficientnet_b6",
            "efficientnet_b7",
            "unetr",
            "edsr",
            "rcan",
            "dfcan",
            "wdsr",
            "wavelettention",
            "vit",
            "mae",
            "unext_v1",
            "unext_v2",
            "hrnet",
            "stunet",
            "nafnet",
            "rdbm",
            'dpt',
            'vit_readout',
        ], "MODEL.ARCHITECTURE not in ['unet', 'resunet', 'resunet++', 'attention_unet', 'multiresunet', 'seunet', 'simple_cnn', 'efficientnet_b[0-7]', 'unetr', 'edsr', 'rcan', 'dfcan', 'wdsr', 'wavelettention', 'vit', 'mae', 'unext_v1', 'unext_v2', 'hrnet', 'stunet', 'nafnet', 'rdbm', 'dpt', 'vit_readout']"
        if (
            model_arch
            not in [
                "unet",
                "resunet",
                "resunet++",
                "seunet",
                "resunet_se",
                "attention_unet",
                "multiresunet",
                "unetr",
                "vit",
                "mae",
                "unext_v1",
                "unext_v2",
                "dfcan",
                "rcan",
                "hrnet",
                "stunet",
                "nafnet",
                "wavelettention",
            ]
            and cfg.PROBLEM.NDIM == "3D"
            and cfg.PROBLEM.TYPE != "CLASSIFICATION"
        ):
            raise ValueError(
                "For 3D these models are available: {}".format(
                    [
                        "unet",
                        "resunet",
                        "resunet++",
                        "seunet",
                        "resunet_se",
                        "multiresunet",
                        "attention_unet",
                        "unetr",
                        "vit",
                        "mae",
                        "unext_v1",
                        "unext_v2",
                        "dfcan",
                        "rcan",
                        "hrnet",
                        "stunet",
                        "nafnet",
                        "wavelettention",
                    ]
                )
            )
        if (
            cfg.DATA.N_CLASSES > 2
            and cfg.PROBLEM.TYPE != "CLASSIFICATION"
            and model_arch
            not in [
                "unet",
                "resunet",
                "resunet++",
                "seunet",
                "resunet_se",
                "attention_unet",
                "multiresunet",
                "unetr",
                "unext_v1",
                "unext_v2",
                "hrnet",
                "stunet",
                "dpt",
                "vit_readout",
            ]
        ):
            raise ValueError(
                "'DATA.N_CLASSES' > 2 can only be used with 'MODEL.ARCHITECTURE' in ['unet', 'resunet', 'resunet++', 'seunet', 'resunet_se', 'attention_unet', 'multiresunet', 'unetr', 'unext_v1', 'unext_v2', 'hrnet', 'stunet', 'dpt', 'vit_readout']"
            )

        # Conv block ordering (post- vs pre-activation)
        if cfg.MODEL.CONV_BLOCK_ORDER not in ["conv_norm_act", "norm_act_conv"]:
            raise ValueError("'MODEL.CONV_BLOCK_ORDER' not in ['conv_norm_act', 'norm_act_conv']")
        if cfg.MODEL.CONV_BLOCK_ORDER == "norm_act_conv" and model_arch not in [
            "unet",
            "resunet",
            "resunet++",
            "seunet",
            "resunet_se",
            "attention_unet",
        ]:
            raise ValueError(
                "'MODEL.CONV_BLOCK_ORDER' set to 'norm_act_conv' (pre-activation) is only supported by "
                "['unet', 'resunet', 'resunet++', 'seunet', 'resunet_se', 'attention_unet']. "
                "'{}' only supports the default 'conv_norm_act'.".format(model_arch)
            )

        assert len(cfg.MODEL.FEATURE_MAPS) > 2, "'MODEL.FEATURE_MAPS' needs to have at least 3 values"

    if model_arch not in ["dpt", "vit_readout"]:
        for var, val, default in [
            ("MODEL.VIT_TOKEN_STRIDE", cfg.MODEL.VIT_TOKEN_STRIDE, -1),
            ("MODEL.VIT_DROP_PATH_RATE", cfg.MODEL.VIT_DROP_PATH_RATE, 0.0),
            ("MODEL.VIT_GRAD_CHECKPOINTING", cfg.MODEL.VIT_GRAD_CHECKPOINTING, False),
        ]:
            if val != default:
                raise ValueError(f"'{var}' is only used by the 'dpt' and 'vit_readout' architectures")

    # Adjust dropout to feature maps
    if model_arch in ["vit", "unetr", "mae", "dpt", "vit_readout"]:
        if all(x == 0 for x in cfg.MODEL.DROPOUT_VALUES):
            opts.extend(["MODEL.DROPOUT_VALUES", (0.0,)])
        elif len(cfg.MODEL.DROPOUT_VALUES) != 1:
            raise ValueError(
                "'MODEL.DROPOUT_VALUES' must be list of an unique number when 'MODEL.ARCHITECTURE' is one among ['vit', 'mae', 'unetr', 'dpt', 'vit_readout']"
            )
        elif not check_value(cfg.MODEL.DROPOUT_VALUES[0]):
            raise ValueError("'MODEL.DROPOUT_VALUES' not in [0, 1] range")
    else:
        if len(cfg.MODEL.FEATURE_MAPS) != len(cfg.MODEL.DROPOUT_VALUES):
            if all(x == 0 for x in cfg.MODEL.DROPOUT_VALUES):
                opts.extend(["MODEL.DROPOUT_VALUES", (0.0,) * len(cfg.MODEL.FEATURE_MAPS)])
            elif any(not check_value(x) for x in cfg.MODEL.DROPOUT_VALUES):
                raise ValueError("'MODEL.DROPOUT_VALUES' not in [0, 1] range")
            else:
                raise ValueError("'MODEL.FEATURE_MAPS' and 'MODEL.DROPOUT_VALUES' lengths must be equal")

    # Adjust YX_DOWN. Each level's factor is one number for Y and X, or a (y, x) pair in the U-Nets that accept it
    yx_pairs_allowed = model_arch in [
        "unet", "resunet", "resunet++", "seunet", "resunet_se", "attention_unet", "unext_v1", "unext_v2"
    ]
    if all(x == 0 for x in cfg.MODEL.YX_DOWN):
        if model_arch == "multiresunet":
            opts.extend(["MODEL.YX_DOWN", (2, 2, 2, 2)])
        else:
            opts.extend(["MODEL.YX_DOWN", (2,) * (len(cfg.MODEL.FEATURE_MAPS) - 1)])
    elif any(isinstance(x, (list, tuple)) for x in cfg.MODEL.YX_DOWN) and not yx_pairs_allowed:
        raise ValueError(
            "'MODEL.YX_DOWN' can only have (y, x) pairs with the 'unet', 'resunet', 'resunet++', 'seunet', "
            "'resunet_se', 'attention_unet', 'unext_v1' and 'unext_v2' architectures"
        )
    elif any(
        (len(x) != 2 or any(v not in (1, 2) for v in x)) if isinstance(x, (list, tuple)) else x not in (1, 2)
        for x in cfg.MODEL.YX_DOWN
    ):
        raise ValueError("'MODEL.YX_DOWN' values need to be 1 or 2, or (y, x) pairs of them")
    else:
        if model_arch == "multiresunet" and len(cfg.MODEL.YX_DOWN) != 4:
            raise ValueError("'MODEL.YX_DOWN' length must be 4 when using 'multiresunet'")
        elif model_arch in [
            "unet",
            "resunet",
            "resunet++",
            "seunet",
            "resunet_se",
            "attention_unet",
            "unext_v1",
            "unext_v2",
            "nafnet",
        ]:
            if len(cfg.MODEL.FEATURE_MAPS) - 1 != len(cfg.MODEL.YX_DOWN):
                raise ValueError("'MODEL.FEATURE_MAPS' length minus one and 'MODEL.YX_DOWN' length must be equal")
    if "hrnet" in model_arch:
        assert cfg.MODEL.HRNET.VARIANT in ["W18", "W32", "W48", "W64", "custom"], "'MODEL.HRNET.VARIANT' needs to be in ['W18', 'W32', 'W48', 'W64', 'custom']"
        if cfg.MODEL.HRNET.VARIANT != "custom":
            # Extract base channels directly from the variant string
            base_channels = int(cfg.MODEL.HRNET.VARIANT.lower().replace("w", ""))  # Remove 'w' prefix if present and convert to int
            num_stages = 3
            num_modules = [1, 4, 3]
            num_branches = [2, 3, 4]

            # Procedurally generate blocks and channels based on the number of branches
            num_blocks = [[4] * b for b in num_branches]
            num_channels = [[base_channels * (2**i) for i in range(b)] for b in num_branches]

            opts.extend(["MODEL.HRNET.Z_DOWN", (1,) * (len(cfg.MODEL.HRNET.NUM_BLOCKS))])
            opts.extend(["MODEL.HRNET.YX_DOWN", (2,) * (len(cfg.MODEL.HRNET.NUM_BLOCKS))])
            opts.extend(["MODEL.HRNET.BLOCK_TYPE", 'BASIC'])
            opts.extend(["MODEL.HRNET.NUM_STAGES", num_stages])
            opts.extend(["MODEL.HRNET.NUM_MODULES", num_modules])
            opts.extend(["MODEL.HRNET.NUM_BRANCHES", num_branches])
            opts.extend(["MODEL.HRNET.NUM_BLOCKS", num_blocks])
            opts.extend(["MODEL.HRNET.NUM_CHANNELS", num_channels])
        else:
            if len(cfg.MODEL.HRNET.NUM_BLOCKS) != len(cfg.MODEL.HRNET.YX_DOWN):
                raise ValueError("'MODEL.HRNET.NUM_BLOCKS' length and 'MODEL.HRNET.YX_DOWN' length must be equal")
            if any([False for x in cfg.MODEL.HRNET.YX_DOWN if x != 1 and x != 2]):
                raise ValueError("'MODEL.HRNET.YX_DOWN' needs to be 1 or 2")
            if any([False for x in cfg.MODEL.HRNET.Z_DOWN if x != 1 and x != 2]):
                raise ValueError("'MODEL.HRNET.Z_DOWN' needs to be 1 or 2")

    # Adjust Z_DOWN values to feature maps
    if all(x == 0 for x in cfg.MODEL.Z_DOWN):
        if model_arch == "multiresunet":
            opts.extend(["MODEL.Z_DOWN", (2, 2, 2, 2)])
        else:
            opts.extend(["MODEL.Z_DOWN", (2,) * (len(cfg.MODEL.FEATURE_MAPS) - 1)])
    elif any([False for x in cfg.MODEL.Z_DOWN if x != 1 and x != 2]):
        raise ValueError("'MODEL.Z_DOWN' needs to be 1 or 2")
    else:
        if model_arch == "multiresunet" and len(cfg.MODEL.Z_DOWN) != 4:
            raise ValueError("'MODEL.Z_DOWN' length must be 4 when using 'multiresunet'")
        elif model_arch in [
            "unet",
            "resunet",
            "resunet++",
            "seunet",
            "resunet_se",
            "attention_unet",
            "unext_v1",
            "unext_v2",
            "nafnet",
        ]:
            if len(cfg.MODEL.FEATURE_MAPS) - 1 != len(cfg.MODEL.Z_DOWN):
                raise ValueError("'MODEL.FEATURE_MAPS' length minus one and 'MODEL.Z_DOWN' length must be equal")

    # Adjust ISOTROPY values to feature maps
    if all(x == True for x in cfg.MODEL.ISOTROPY):
        opts.extend(["MODEL.ISOTROPY", (True,) * (len(cfg.MODEL.FEATURE_MAPS))])

    # Adjust CONV_LAYERS to feature maps (one value per level, i.e. per feature map)
    if model_arch in [
        "unet",
        "resunet",
        "resunet++",
        "seunet",
        "resunet_se",
        "attention_unet",
        "unext_v1",
        "unext_v2",
    ]:
        conv_layers = cfg.MODEL.CONV_LAYERS
        n_levels = len(cfg.MODEL.FEATURE_MAPS)
        if len(conv_layers) == 0:
            # Not set: use two convolutions per level (classic double-convolution behaviour)
            opts.extend(["MODEL.CONV_LAYERS", (2,) * n_levels])
        elif len(conv_layers) == 1:
            # A single value is broadcast to all levels
            opts.extend(["MODEL.CONV_LAYERS", (conv_layers[0],) * n_levels])
        elif len(conv_layers) != n_levels:
            if len(set(conv_layers)) == 1:
                # Uniform value but wrong length: broadcast to match the number of levels
                opts.extend(["MODEL.CONV_LAYERS", (conv_layers[0],) * n_levels])
            else:
                raise ValueError("'MODEL.FEATURE_MAPS' and 'MODEL.CONV_LAYERS' lengths must be equal")
        if any(x < 1 for x in conv_layers):
            raise ValueError("'MODEL.CONV_LAYERS' values must be greater than or equal to 1")

    # Correct UPSCALING for other workflows than SR
    if len(cfg.PROBLEM.SUPER_RESOLUTION.UPSCALING) == 0:
        opts.extend(["PROBLEM.SUPER_RESOLUTION.UPSCALING", (1,) * dim_count])

    larger_io_supported_with_separated_decoders = {
        "unet",
        "resunet",
        "resunet++",
        "attention_unet",
        "seunet",
        "resunet_se",
    }

    if cfg.PROBLEM.INSTANCE_SEG.SEPARATED_DECODERS_PER_HEAD:
        if cfg.PROBLEM.TYPE != "INSTANCE_SEG":
            opts.extend([
                "PROBLEM.INSTANCE_SEG.SEPARATED_DECODERS_PER_HEAD", False,
                "PROBLEM.INSTANCE_SEG.SEPARATED_DECODERS_DIVIDE_FEATURE_MAPS", False,
            ])
        else:
            if cfg.MODEL.LARGER_IO and model_arch not in larger_io_supported_with_separated_decoders:
                raise ValueError(
                    "'MODEL.LARGER_IO' with 'PROBLEM.INSTANCE_SEG.SEPARATED_DECODERS_PER_HEAD' is only supported for "
                    "U-Net-like models: ['unet', 'resunet', 'resunet++', 'attention_unet', 'seunet', 'resunet_se']. "
                    f"Provided architecture: '{cfg.MODEL.ARCHITECTURE}'"
                )
            if cfg.LOSS.CONTRAST.ENABLE:
                raise ValueError("'LOSS.CONTRAST.ENABLE' can not be True when 'PROBLEM.INSTANCE_SEG.SEPARATED_DECODERS_PER_HEAD' is True")
            _inst_supported = ["unet", "resunet", "resunet++", "seunet", "resunet_se", "attention_unet", "unext_v1", "unext_v2"]
            if model_arch not in _inst_supported:
                raise ValueError(
                    f"'PROBLEM.INSTANCE_SEG.SEPARATED_DECODERS_PER_HEAD' is only supported by {_inst_supported}. "
                    f"Selected architecture '{model_arch}' does not support it."
                )
    elif cfg.PROBLEM.INSTANCE_SEG.SEPARATED_DECODERS_DIVIDE_FEATURE_MAPS:
        # Feature maps can only be divided between decoders if more than one decoder is created
        opts.extend(["PROBLEM.INSTANCE_SEG.SEPARATED_DECODERS_DIVIDE_FEATURE_MAPS", False])

    if cfg.PROBLEM.DETECTION.SEPARATED_DECODERS_PER_HEAD:
        if cfg.PROBLEM.TYPE != "DETECTION":
            opts.extend([
                "PROBLEM.DETECTION.SEPARATED_DECODERS_PER_HEAD", False,
                "PROBLEM.DETECTION.SEPARATED_DECODERS_DIVIDE_FEATURE_MAPS", False,
            ])
        else:
            if cfg.DATA.N_CLASSES <= 2:
                raise ValueError(
                    "'PROBLEM.DETECTION.SEPARATED_DECODERS_PER_HEAD' can only be True when 'DATA.N_CLASSES' is greater than 2"
                )
            if cfg.MODEL.LARGER_IO and model_arch not in larger_io_supported_with_separated_decoders:
                raise ValueError(
                    "'MODEL.LARGER_IO' with 'PROBLEM.DETECTION.SEPARATED_DECODERS_PER_HEAD' is only supported for "
                    "U-Net-like models: ['unet', 'resunet', 'resunet++', 'attention_unet', 'seunet', 'resunet_se']. "
                    f"Provided architecture: '{cfg.MODEL.ARCHITECTURE}'"
                )
            if cfg.LOSS.CONTRAST.ENABLE:
                raise ValueError("'LOSS.CONTRAST.ENABLE' can not be True when 'PROBLEM.DETECTION.SEPARATED_DECODERS_PER_HEAD' is True")
            _det_supported = ["unet", "resunet", "resunet++", "seunet", "resunet_se", "attention_unet", "unext_v1", "unext_v2"]
            if model_arch not in _det_supported:
                raise ValueError(
                    f"'PROBLEM.DETECTION.SEPARATED_DECODERS_PER_HEAD' is only supported by {_det_supported}. "
                    f"Selected architecture '{model_arch}' does not support it."
                )
    elif cfg.PROBLEM.DETECTION.SEPARATED_DECODERS_DIVIDE_FEATURE_MAPS:
        # Feature maps can only be divided between decoders if more than one decoder is created
        opts.extend(["PROBLEM.DETECTION.SEPARATED_DECODERS_DIVIDE_FEATURE_MAPS", False])

    if cfg.PROBLEM.IMAGE_TO_IMAGE.SEPARATED_DECODERS_PER_HEAD:
        if cfg.PROBLEM.TYPE != "IMAGE_TO_IMAGE":
            opts.extend([
                "PROBLEM.IMAGE_TO_IMAGE.SEPARATED_DECODERS_PER_HEAD", False,
                "PROBLEM.IMAGE_TO_IMAGE.SEPARATED_DECODERS_DIVIDE_FEATURE_MAPS", False,
            ])
        else:
            if cfg.MODEL.LARGER_IO and model_arch not in larger_io_supported_with_separated_decoders:
                raise ValueError(
                    "'MODEL.LARGER_IO' with 'PROBLEM.IMAGE_TO_IMAGE.SEPARATED_DECODERS_PER_HEAD' is only supported for "
                    "U-Net-like models: ['unet', 'resunet', 'resunet++', 'attention_unet', 'seunet', 'resunet_se']. "
                    f"Provided architecture: '{cfg.MODEL.ARCHITECTURE}'"
                )
            if cfg.LOSS.CONTRAST.ENABLE:
                raise ValueError("'LOSS.CONTRAST.ENABLE' can not be True when 'PROBLEM.IMAGE_TO_IMAGE.SEPARATED_DECODERS_PER_HEAD' is True")
            _i2i_supported = ["unet", "resunet", "resunet++", "seunet", "resunet_se", "attention_unet", "unext_v1", "unext_v2"]
            if model_arch not in _i2i_supported:
                raise ValueError(
                    f"'PROBLEM.IMAGE_TO_IMAGE.SEPARATED_DECODERS_PER_HEAD' is only supported by {_i2i_supported}. "
                    f"Selected architecture '{model_arch}' does not support it."
                )
    elif cfg.PROBLEM.IMAGE_TO_IMAGE.SEPARATED_DECODERS_DIVIDE_FEATURE_MAPS:
        # Feature maps can only be divided between decoders if more than one decoder is created
        opts.extend(["PROBLEM.IMAGE_TO_IMAGE.SEPARATED_DECODERS_DIVIDE_FEATURE_MAPS", False])

    if cfg.MODEL.NORMALIZATION == "":
        opts.extend(["MODEL.NORMALIZATION", "in"])
    else:
        assert cfg.MODEL.NORMALIZATION in ["in", "bn", "sync_bn", "gn", "ln"], "'MODEL.NORMALIZATION' needs to be in ['in', 'bn', 'sync_bn', 'gn', 'ln']"

    if len(opts) > 0:
        cfg.merge_from_list(opts)
        opts = []

    if not model_will_be_read and cfg.MODEL.SOURCE == "biapy":
        if cfg.MODEL.UPSAMPLE_LAYER.lower() not in ["upsampling", "convtranspose"]:
            raise ValueError(
                "cfg.MODEL.UPSAMPLE_LAYER' needs to be in ['upsampling', 'convtranspose']. Provided {}".format(
                    cfg.MODEL.UPSAMPLE_LAYER
                )
            )
        if cfg.PROBLEM.TYPE in [
            "INSTANCE_SEG",
            "DETECTION",
        ]:
            if model_arch not in [
                "unet",
                "resunet",
                "resunet++",
                "seunet",
                "attention_unet",
                "resunet_se",
                "unetr",
                "multiresunet",
                "unext_v1",
                "unext_v2",
                "hrnet",
                "stunet",
                "dpt",
                "vit_readout",
            ]:
                raise ValueError(
                    "Architectures available for {} are: ['unet', 'resunet', 'resunet++', 'seunet', 'attention_unet', 'resunet_se', 'unetr', 'multiresunet', 'unext_v1', 'unext_v2', 'hrnet', 'stunet', 'dpt', 'vit_readout']".format(
                        cfg.PROBLEM.TYPE
                    )
                )
        elif cfg.PROBLEM.TYPE == "SEMANTIC_SEG":
            if model_arch not in [
                "edsr",
                "rcan",
                "dfcan",
                "wdsr",
                "unet",
                "resunet",
                "resunet++",
                "seunet",
                "attention_unet",
                "resunet_se",
                "unetr",
                "multiresunet",
                "unext_v1",
                "unext_v2",
                "hrnet",
                "stunet",
                "dpt",
                "vit_readout",
            ]:
                raise ValueError(
                    "Architectures available for {} are: ['unet', 'resunet', 'resunet++', 'seunet', 'attention_unet', 'resunet_se', 'unetr', 'multiresunet', 'unext_v1', 'unext_v2', 'hrnet', 'stunet', 'dpt', 'vit_readout']".format(
                        cfg.PROBLEM.TYPE
                    )
                )
        elif cfg.PROBLEM.TYPE == "DENOISING":
            if model_arch not in [
                "unet",
                "resunet",
                "resunet++",
                "seunet",
                "attention_unet",
                "resunet_se",
                "unetr",
                "multiresunet",
                "unext_v1",
                "unext_v2",
                "hrnet",
                "stunet",
                "nafnet",
                "dpt",
                "vit_readout",
            ]:
                raise ValueError(
                    "Architectures available for {} are: ['unet', 'resunet', 'resunet++', 'seunet', 'attention_unet', 'resunet_se', 'unetr', 'multiresunet', 'unext_v1', 'unext_v2', 'hrnet', 'stunet', 'dpt', 'vit_readout']".format(
                        cfg.PROBLEM.TYPE
                    )
                )
        elif cfg.PROBLEM.TYPE == "SUPER_RESOLUTION":
            if model_arch not in [
                "edsr",
                "rcan",
                "dfcan",
                "wdsr",
                "wavelettention",
                "unet",
                "resunet",
                "resunet++",
                "seunet",
                "resunet_se",
                "attention_unet",
                "multiresunet",
                "unext_v1",
                "unext_v2",
            ]:
                raise ValueError(
                    "Architectures available for 'SUPER_RESOLUTION' are: ['edsr', 'rcan', 'dfcan', 'wdsr', 'wavelettention', 'unet', 'resunet', 'resunet++', 'seunet', 'resunet_se', 'attention_unet', 'multiresunet', 'unext_v1', 'unext_v2']"
                )

            # Not allowed archs
            if cfg.PROBLEM.NDIM == "3D" and model_arch == "wdsr":
                raise ValueError("'wdsr' architecture is not available for 3D 'SUPER_RESOLUTION'")
            assert cfg.MODEL.UNET_SR_UPSAMPLE_POSITION in [
                "pre",
                "post",
            ], "'MODEL.UNET_SR_UPSAMPLE_POSITION' not in ['pre', 'post']"
        elif cfg.PROBLEM.TYPE == "IMAGE_TO_IMAGE":
            if model_arch not in [
                "edsr",
                "rcan",
                "dfcan",
                "wdsr",
                "unet",
                "resunet",
                "resunet++",
                "seunet",
                "resunet_se",
                "attention_unet",
                "unetr",
                "multiresunet",
                "unext_v1",
                "unext_v2",
                "hrnet",
                "stunet",
                "nafnet",
                "rdbm",
                "dpt",
                "vit_readout",
            ]:
                raise ValueError(
                    "Architectures available for 'IMAGE_TO_IMAGE' are: ['edsr', 'rcan', 'dfcan', 'wdsr', 'unet', 'resunet', 'resunet++', 'resunet_se', 'seunet', 'attention_unet', 'unetr', 'multiresunet', 'unext_v1', 'unext_v2', 'hrnet', 'stunet', 'nafnet', 'rdbm', 'dpt', 'vit_readout']"
                )
            # Not allowed archs
            if cfg.PROBLEM.NDIM == "3D" and model_arch == "wdsr":
                raise ValueError("'wdsr' architecture is not available for 3D 'IMAGE_TO_IMAGE'")
            if model_arch == "nafnet":
                assert cfg.MODEL.NAFNET.GENERATOR_BACKBONE in [
                    "nafnet",
                    "stunet",
                ], "MODEL.NAFNET.GENERATOR_BACKBONE not in ['nafnet', 'stunet']"
        elif cfg.PROBLEM.TYPE == "SELF_SUPERVISED":
            if model_arch not in [
                "unet",
                "resunet",
                "resunet++",
                "attention_unet",
                "multiresunet",
                "seunet",
                "resunet_se",
                "unetr",
                "unext_v1",
                "unext_v2",
                "edsr",
                "rcan",
                "dfcan",
                "wdsr",
                "vit",
                "mae",
                "hrnet",
                "stunet",
            ]:
                raise ValueError(
                    "'SELF_SUPERVISED' models available are these: ['unet', 'resunet', 'resunet++', 'attention_unet', 'multiresunet', 'seunet', 'resunet_se', "
                    "'unetr', 'unext_v1', 'unext_v2', 'edsr', 'rcan', 'dfcan', 'wdsr', 'vit', 'mae', 'hrnet', 'stunet']"
                )

            # Not allowed archs
            if cfg.PROBLEM.NDIM == "3D" and model_arch == "wdsr":
                raise ValueError("'wdsr' architecture is not available for 3D 'SELF_SUPERVISED'")
        elif cfg.PROBLEM.TYPE == "CLASSIFICATION":
            if model_arch not in ["simple_cnn", "vit"] and "efficientnet" not in model_arch:
                raise ValueError(
                    "Architectures available for 'CLASSIFICATION' are: ['simple_cnn', 'efficientnet_b[0-7]', 'vit']"
                )
            if cfg.PROBLEM.NDIM == "3D" and "efficientnet" in model_arch:
                raise ValueError("EfficientNet architectures are only available for 2D images")
        if model_arch in ["unetr", "vit", "mae", "dpt", "vit_readout"]:
            if model_arch == "mae" and cfg.PROBLEM.TYPE != "SELF_SUPERVISED":
                raise ValueError("'mae' model can only be used in 'SELF_SUPERVISED' workflow")

            _vit_models = [
                "custom",
                "vit_base_patch16",
                "vit_large_patch16",
                "vit_huge_patch14",
                "sam3_vit",
                "celldino_vit",
                "dinov3_vit",
                "dinov3_vitb",
                "cellpose_sam_vit",
            ]
            if model_arch == "unetr":
                vit_backbone, vit_backbone_var = cfg.MODEL.UNETR_VIT_MODEL, "MODEL.UNETR_VIT_MODEL"
            elif model_arch in ["vit", "dpt", "vit_readout"]:
                vit_backbone, vit_backbone_var = cfg.MODEL.VIT_MODEL, "MODEL.VIT_MODEL"
            else:  # 'mae' is always built with the 'MODEL.VIT_*' variables
                vit_backbone, vit_backbone_var = "custom", "MODEL.VIT_MODEL"
            if vit_backbone not in _vit_models:
                raise ValueError(f"'{vit_backbone_var}' needs to be in {_vit_models}. Provided: '{vit_backbone}'")
            if vit_backbone == "cellpose_sam_vit" and model_arch != "vit_readout":
                raise ValueError(f"'{vit_backbone_var}' = 'cellpose_sam_vit' is only supported by 'vit_readout'")

            # Only "custom" builds the ViT out of the 'MODEL.VIT_*' variables. The rest of the models are
            # built with the values they were designed with, 'MODEL.VIT_TOKEN_SIZE' included.
            custom_vit = vit_backbone == "custom"
            if custom_vit:
                token_size = cfg.MODEL.VIT_TOKEN_SIZE
            elif vit_backbone == "cellpose_sam_vit":
                token_size = 8
            elif vit_backbone == "sam3_vit":
                # SAM 3 uses 14x14 tokens, but UNETR's decoder needs a power of two, so the closest one is
                # used there and its patch embedding is resized to it when loading the pretrained weights
                token_size = 16 if model_arch == "unetr" else 14
            else:
                token_size = 14 if vit_backbone == "vit_huge_patch14" else 16

            if model_arch == "unetr":
                # UNETR's decoder upsamples the ViT features by a factor of two on each of its levels
                if token_size < 2 or 2 ** int(np.log2(token_size)) != token_size:
                    raise ValueError(
                        "UNETR's token size needs to be a power of two greater than one, as its decoder upsamples "
                        "the ViT features by a factor of two on each level. Resulting token size: {}{}".format(
                            token_size,
                            f" (set by 'MODEL.UNETR_VIT_MODEL' as '{vit_backbone}', so "
                            "'MODEL.UNETR_VIT_MODEL' must be set to 'custom' to be able to select the token "
                            "size with 'MODEL.VIT_TOKEN_SIZE')" if not custom_vit else "",
                        )
                    )
            if custom_vit and cfg.MODEL.VIT_EMBED_DIM % cfg.MODEL.VIT_NUM_HEADS != 0:
                raise ValueError("'MODEL.VIT_EMBED_DIM' should be divisible by 'MODEL.VIT_NUM_HEADS'")

            if model_arch in ["dpt", "vit_readout"]:
                if vit_backbone == "sam3_vit":
                    raise ValueError(
                        f"'{model_arch}' does not support 'sam3_vit' as 'MODEL.VIT_MODEL', as SAM 3's encoder uses its "
                        "own blocks (windowed attention and rotary position embeddings). Use it with 'unetr' or 'vit'."
                    )
                if cfg.PROBLEM.NDIM == "3D":
                    raise ValueError(f"'{model_arch}' is only available for 2D data")
                if cfg.DATA.PATCH_SIZE[0] != cfg.DATA.PATCH_SIZE[1]:
                    raise ValueError(f"'{model_arch}' needs square patches. 'DATA.PATCH_SIZE': {cfg.DATA.PATCH_SIZE}")
                if cfg.LOSS.CONTRAST.ENABLE:
                    raise ValueError(f"'LOSS.CONTRAST.ENABLE' is not supported by '{model_arch}'")
                stride = token_size if cfg.MODEL.VIT_TOKEN_STRIDE <= 0 else cfg.MODEL.VIT_TOKEN_STRIDE
                if stride > token_size or (token_size - stride) % 2 != 0:
                    raise ValueError(
                        f"'MODEL.VIT_TOKEN_STRIDE' ({stride}) must be <= the token size ({token_size}) and their "
                        "difference even, so the image can be padded symmetrically"
                    )
                if cfg.DATA.PATCH_SIZE[0] % stride != 0:
                    raise ValueError(
                        f"'DATA.PATCH_SIZE' ({cfg.DATA.PATCH_SIZE[0]}) must be divisible by the ViT's token stride "
                        f"({stride}, set by 'MODEL.VIT_TOKEN_STRIDE' or the token size)"
                    )
                if not check_value(cfg.MODEL.VIT_DROP_PATH_RATE):
                    raise ValueError("'MODEL.VIT_DROP_PATH_RATE' not in [0, 1] range")
                if model_arch == "dpt":
                    depth = cfg.MODEL.VIT_NUM_LAYERS if custom_vit else {"vit_base_patch16": 12, "vit_large_patch16": 24, "vit_huge_patch14": 32, "celldino_vit": 24, "dinov3_vit": 24, "dinov3_vitb": 12}[vit_backbone]
                    layers = list(cfg.MODEL.DPT.LAYERS)
                    if len(layers) > 0 and (
                        len(layers) != 4
                        or any(b >= a for a, b in zip(layers[1:], layers[:-1]))
                        or not 1 <= layers[0] <= layers[-1] <= depth
                    ):
                        raise ValueError(
                            f"'MODEL.DPT.LAYERS' needs 4 increasing ViT blocks in [1, {depth}] (1-indexed), or to be "
                            f"empty to space them evenly. Provided: {layers}"
                        )
                    if len(cfg.MODEL.DPT.REASSEMBLE_CHANNELS) not in [0, 4] or any(c <= 0 for c in cfg.MODEL.DPT.REASSEMBLE_CHANNELS):
                        raise ValueError("'MODEL.DPT.REASSEMBLE_CHANNELS' needs to be empty or have 4 positive values")
                    if cfg.MODEL.DPT.FEATURES < 2:
                        raise ValueError("'MODEL.DPT.FEATURES' needs to be >= 2")
                    if cfg.MODEL.DPT.READOUT not in ["project", "add", "ignore"]:
                        raise ValueError("'MODEL.DPT.READOUT' not in ['project', 'add', 'ignore']")
                else:
                    if cfg.MODEL.VIT_READOUT.FEATURES < 1:
                        raise ValueError("'MODEL.VIT_READOUT.FEATURES' needs to be >= 1")
                    if cfg.MODEL.VIT_READOUT.REFINE_LAYERS < 0:
                        raise ValueError("'MODEL.VIT_READOUT.REFINE_LAYERS' needs to be >= 0")
                    if cfg.MODEL.VIT_READOUT.INPUT_SKIP and cfg.MODEL.VIT_READOUT.REFINE_LAYERS == 0:
                        raise ValueError(
                            "'MODEL.VIT_READOUT.INPUT_SKIP' needs 'MODEL.VIT_READOUT.REFINE_LAYERS' > 0, as the input "
                            "image is concatenated before the refinement"
                        )

            if vit_backbone == "sam3_vit":
                if cfg.DATA.PATCH_SIZE[0] % token_size != 0:
                    valid = [token_size * i for i in range(4, 10)]
                    why = (
                        "under UNETR, whose decoder needs a power of two (SAM 3 itself uses 14x14 tokens)"
                        if model_arch == "unetr"
                        else "in SAM 3"
                    )
                    raise ValueError(
                        f"'DATA.PATCH_SIZE' needs to be a multiple of {token_size} when the ViT backbone is "
                        f"'sam3_vit', as that is the token size it is built with {why}. Provided: "
                        f"{cfg.DATA.PATCH_SIZE[0]}. Valid sizes are, for example: {valid}"
                    )
                if cfg.PROBLEM.NDIM == "3D":
                    raise ValueError(
                        f"'{vit_backbone_var}' can not be set to 'sam3_vit' with 3D data, as SAM 3's pretrained "
                        "weights are 2D (its patch embedding projects 3-channel 2D images)"
                    )
                if cfg.MODEL.VIT_PRETRAINED_WEIGHTS != "" and cfg.DATA.PATCH_SIZE[-1] not in [1, 3]:
                    raise ValueError(
                        "SAM 3's pretrained weights can only be loaded with 1 or 3 input channels, but "
                        f"'DATA.PATCH_SIZE' has {cfg.DATA.PATCH_SIZE[-1]}. SAM 3 was trained on RGB images, and BiaPy "
                        "can only adapt its patch embedding automatically when the input is grayscale (1 channel), by "
                        f"adding up its three kernels. With {cfg.DATA.PATCH_SIZE[-1]} channels there is no meaningful "
                        "way of doing it, so the data needs to be converted beforehand: keep the channel of interest "
                        "(1 channel), combine them into an RGB image (3 channels), or set 'MODEL.VIT_PRETRAINED_WEIGHTS' "
                        f"to '' to train from scratch with the {cfg.DATA.PATCH_SIZE[-1]} channels."
                    )
            elif vit_backbone == "celldino_vit":
                if cfg.PROBLEM.NDIM == "3D":
                    raise ValueError(f"'{vit_backbone_var}' can not be 'celldino_vit' with 3D data.")
                if cfg.DATA.PATCH_SIZE[-1] != 1:
                    raise ValueError(
                        f"'celldino_vit' needs 1 input channel, 'DATA.PATCH_SIZE' has {cfg.DATA.PATCH_SIZE[-1]}."
                    )
            elif vit_backbone in ["dinov3_vit", "dinov3_vitb"]:
                if cfg.PROBLEM.NDIM == "3D":
                    raise ValueError(f"'{vit_backbone_var}' can not be '{vit_backbone}' with 3D data.")
                if _is_cellpose_dino_weights(cfg.MODEL.VIT_PRETRAINED_WEIGHTS):
                    if cfg.DATA.PATCH_SIZE[-1] > 3:
                        raise ValueError(
                            "Cellpose-DINO's pretrained weights support up to 3 input channels, "
                            f"'DATA.PATCH_SIZE' has {cfg.DATA.PATCH_SIZE[-1]}"
                        )
                    from biapy.models.vit_backbones.dinov3 import CELLPOSE_DINO_WEIGHTS

                    expected = CELLPOSE_DINO_WEIGHTS.get(cfg.MODEL.VIT_PRETRAINED_WEIGHTS)
                    if expected is not None and expected != vit_backbone:
                        raise ValueError(
                            f"'{cfg.MODEL.VIT_PRETRAINED_WEIGHTS}' weights need '{vit_backbone_var}' = '{expected}'"
                        )
                elif cfg.MODEL.VIT_PRETRAINED_WEIGHTS != "" and cfg.DATA.PATCH_SIZE[-1] not in [1, 3]:
                    raise ValueError(
                        "DINOv3's pretrained weights can only be loaded with 1 or 3 input channels, but "
                        f"'DATA.PATCH_SIZE' has {cfg.DATA.PATCH_SIZE[-1]}. DINOv3 was trained on RGB images, and BiaPy "
                        "can only adapt its patch embedding automatically when the input is grayscale (1 channel). "
                        "Convert the data to 1 or 3 channels, or set 'MODEL.VIT_PRETRAINED_WEIGHTS' to '' to train "
                        "from scratch."
                    )
            elif vit_backbone == "cellpose_sam_vit":
                if cfg.PROBLEM.NDIM == "3D":
                    raise ValueError(f"'{vit_backbone_var}' can not be 'cellpose_sam_vit' with 3D data.")
                if cfg.MODEL.VIT_TOKEN_STRIDE not in [-1, 8]:
                    raise ValueError("'MODEL.VIT_TOKEN_STRIDE' must be -1 or 8 with 'cellpose_sam_vit'")
                if cfg.MODEL.VIT_PRETRAINED_WEIGHTS != "" and cfg.DATA.PATCH_SIZE[-1] > 3:
                    raise ValueError(
                        "Cellpose-SAM's pretrained weights support up to 3 input channels, "
                        f"'DATA.PATCH_SIZE' has {cfg.DATA.PATCH_SIZE[-1]}"
                    )
            elif cfg.MODEL.VIT_PRETRAINED_WEIGHTS != "":
                raise ValueError(
                    "'MODEL.VIT_PRETRAINED_WEIGHTS' can only be used when the ViT backbone is 'sam3_vit', "
                    f"'celldino_vit', 'dinov3_vit', 'dinov3_vitb' or 'cellpose_sam_vit', as those are the only ones with pretrained "
                    "weights available. "
                    f"'{vit_backbone_var}' is set to '{vit_backbone}'."
                )
        elif cfg.MODEL.VIT_PRETRAINED_WEIGHTS != "":
            raise ValueError(
                "'MODEL.VIT_PRETRAINED_WEIGHTS' can only be used with the 'vit', 'unetr', 'dpt' and 'vit_readout' "
                "architectures, but "
                f"'MODEL.ARCHITECTURE' is '{cfg.MODEL.ARCHITECTURE}'"
            )
            if not all([i == cfg.DATA.PATCH_SIZE[0] for i in cfg.DATA.PATCH_SIZE[:-1]]):
                raise ValueError(
                    "'unetr', 'vit' 'mae' models need to have same shape in all dimensions (e.g. DATA.PATCH_SIZE = (80,80,80,1) )"
                )
        # Check that the input patch size is divisible in every level of the U-Net's like architectures, as the model
        # will throw an error not very clear for users
        if model_arch in [
            "unet",
            "resunet",
            "resunet++",
            "seunet",
            "resunet_se",
            "attention_unet",
            "multiresunet",
            "unext_v1",
            "unext_v2",
            "hrnet",
            "stunet",
        ]:
            z_size = cfg.DATA.PATCH_SIZE[0]
            sizes = cfg.DATA.PATCH_SIZE[1:-1]

            is_hrnet = "hrnet" in model_arch
            is_3d = cfg.PROBLEM.NDIM == "3D"

            # 1. Setup the downsampling schedules based on the architecture
            if is_hrnet:
                num_downsamplings = len(cfg.MODEL.HRNET.NUM_BLOCKS)
                yx_down_schedule = cfg.MODEL.HRNET.YX_DOWN
                z_down_schedule = cfg.MODEL.HRNET.Z_DOWN
                z_param_name = "MODEL.HRNET.Z_DOWN"
            else:
                if model_arch == "multiresunet":
                    num_downsamplings = 4
                else:
                    num_downsamplings = len(cfg.MODEL.FEATURE_MAPS) - 1
                yx_down_schedule = cfg.MODEL.YX_DOWN
                z_down_schedule = cfg.MODEL.Z_DOWN
                z_param_name = "MODEL.Z_DOWN"

            # Isolate the current sizes to simulate downsampling iteratively
            current_z = cfg.DATA.PATCH_SIZE[0] if is_3d else 1
            current_yx = list(cfg.DATA.PATCH_SIZE[1:-1]) if is_3d else list(cfg.DATA.PATCH_SIZE[:-1])

            # 2. Single loop to validate divisibility and simulate downsampling
            for i in range(num_downsamplings):
                # One factor for Y and X, or a (y, x) pair
                yx_factor = yx_down_schedule[i]
                yx_factor = list(yx_factor) if isinstance(yx_factor, (list, tuple)) else [yx_factor, yx_factor]
                z_factor = z_down_schedule[i] if is_3d else 1

                # Check divisibility using clean generator expressions
                yx_invalid = any(dim % f != 0 or dim <= 2 for dim, f in zip(current_yx, yx_factor))
                z_invalid = is_3d and (current_z % z_factor != 0 or current_z <= 2)

                if yx_invalid or z_invalid:
                    m = (
                        f"The 'DATA.PATCH_SIZE' provided is not divisible by the downsampling factor at level {i} of the {model_arch}. "
                        "You can:\n"
                        " 1) Reduce the number of levels (by reducing 'cfg.MODEL.FEATURE_MAPS' array length)\n"
                        " 2) Increase 'DATA.PATCH_SIZE'"
                    )
                    if is_3d:
                        m += (
                            f"\n 3) If the Z axis is the problem (often smaller due to resolution), you "
                            f"can tune '{z_param_name}' to not downsample the Z axis in all levels."
                        )
                    raise ValueError(m)

                # Apply downsampling to prepare for the next level's check
                current_yx = [dim // f for dim, f in zip(current_yx, yx_factor)]
                current_z = current_z // z_factor

        if "hrnet" in model_arch:
            assert cfg.MODEL.HRNET.BLOCK_TYPE in ['BASIC', 'BOTTLENECK', 'CONVNEXT_V1', 'CONVNEXT_V2'], "'MODEL.HRNET.BLOCK_TYPE' not in ['BASIC', 'BOTTLENECK', 'CONVNEXT_V1', 'CONVNEXT_V2']"
            assert cfg.MODEL.HRNET.HEAD_TYPE in ["OCR", "ASPP", "PSP", "FCN"], "'MODEL.HRNET.HEAD_TYPE' not in ['OCR', 'ASPP', 'PSP', 'FCN']"
            if cfg.PROBLEM.NDIM == "3D" and cfg.MODEL.HRNET.HEAD_TYPE == "OCR":
                raise ValueError("'OCR' head is not available for 3D 'HRNET' models. Please choose another head type: 'ASPP', 'PSP' or 'FCN'")
        elif model_arch == "stunet":
            assert cfg.MODEL.STUNET.VARIANT in ['small', 'base', 'large', 'custom'], "'MODEL.STUNET.VARIANT' not in ['small', 'base', 'large', 'custom']"
            if cfg.MODEL.STUNET.DEEP_SUPERVISION:
                if cfg.PROBLEM.TYPE not in ["SEMANTIC_SEG", "INSTANCE_SEG", "DETECTION"]:
                    raise ValueError(
                        "'MODEL.STUNET.DEEP_SUPERVISION' can only be used in 'SEMANTIC_SEG', 'INSTANCE_SEG' and 'DETECTION' workflows"
                    )
                if cfg.PROBLEM.TYPE == "INSTANCE_SEG" and "E_offset" in cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS:
                    raise ValueError("'MODEL.STUNET.DEEP_SUPERVISION' can not be used with 'E_offset' in 'PROBLEM.INSTANCE_SEG.DATA_CHANNELS'")
            if cfg.MODEL.STUNET.VARIANT == "custom":
                n_stages = len(cfg.MODEL.STUNET.DIMS)
                assert len(cfg.MODEL.STUNET.DEPTH) == n_stages, (
                    f"'MODEL.STUNET.DEPTH' (length {len(cfg.MODEL.STUNET.DEPTH)}) must have the same length as "
                    f"'MODEL.STUNET.DIMS' (length {n_stages})"
                )
                assert len(cfg.MODEL.STUNET.CONV_KERNEL_SIZES) == n_stages, (
                    f"'MODEL.STUNET.CONV_KERNEL_SIZES' (length {len(cfg.MODEL.STUNET.CONV_KERNEL_SIZES)}) must have the "
                    f"same length as 'MODEL.STUNET.DIMS' (length {n_stages})"
                )
                assert len(cfg.MODEL.STUNET.POOL_OP_KERNEL_SIZES) == n_stages - 1, (
                    f"'MODEL.STUNET.POOL_OP_KERNEL_SIZES' (length {len(cfg.MODEL.STUNET.POOL_OP_KERNEL_SIZES)}) must be "
                    f"one shorter than 'MODEL.STUNET.DIMS' (length {n_stages}), i.e. {n_stages - 1}"
                )
                assert all(len(k) == dim_count for k in cfg.MODEL.STUNET.CONV_KERNEL_SIZES), (
                    f"Each entry in 'MODEL.STUNET.CONV_KERNEL_SIZES' must have {dim_count} values "
                    f"(one per spatial dimension) when PROBLEM.NDIM == '{cfg.PROBLEM.NDIM}'"
                )
                assert all(len(k) == dim_count for k in cfg.MODEL.STUNET.POOL_OP_KERNEL_SIZES), (
                    f"Each entry in 'MODEL.STUNET.POOL_OP_KERNEL_SIZES' must have {dim_count} values "
                    f"(one per spatial dimension) when PROBLEM.NDIM == '{cfg.PROBLEM.NDIM}'"
                )

    if cfg.MODEL.LOAD_CHECKPOINT and check_data_paths:
        file = get_checkpoint_path(cfg, jobname)
        if not any([file + ext for ext in ['.pth', '.safetensors'] if os.path.exists(file + ext)]):
            if cfg.PATHS.CHECKPOINT_FILE == "":
                raise FileNotFoundError(
                    f"'MODEL.LOAD_CHECKPOINT' is enabled, but no explicit checkpoint file was provided "
                    f"('PATHS.CHECKPOINT_FILE': '{cfg.PATHS.CHECKPOINT_FILE}'). "
                    f"Given the specified job name ('{jobname}'), a checkpoint is expected to exist at:\n"
                    f"  → {get_checkpoint_path(cfg, jobname)} \n"
                    f"However, no file was found at that location. Please ensure the checkpoint exists, "
                    f"or disable 'MODEL.LOAD_CHECKPOINT' if you do not intend to resume training."
                )
            else:
                raise FileNotFoundError(f"Model checkpoint not valid: {get_checkpoint_path(cfg, jobname)}")

        if os.path.exists(file + ".safetensors"):
            try:
                from safetensors.torch import load_file
            except ImportError:
                raise ImportError("Please install safetensors package to be able to load .safetensors checkpoints")

    # Built as Cellpose-SAM or Cellpose-DINO, its pretrained weights are the whole model, so it can be tested without a
    # checkpoint
    full_cellpose = (
        cfg.MODEL.ARCHITECTURE == "vit_readout"
        and (
            (cfg.MODEL.VIT_MODEL == "cellpose_sam_vit" and cfg.MODEL.VIT_PRETRAINED_WEIGHTS != "")
            or (
                cfg.MODEL.VIT_MODEL in ["dinov3_vit", "dinov3_vitb"]
                and cfg.MODEL.VIT_TOKEN_STRIDE == 8
                and _is_cellpose_dino_weights(cfg.MODEL.VIT_PRETRAINED_WEIGHTS)
            )
        )
        and cfg.MODEL.VIT_READOUT.FEATURES == 3
        and cfg.MODEL.VIT_READOUT.REFINE_LAYERS == 0
        and cfg.PROBLEM.TYPE == "INSTANCE_SEG"
        and sorted(c for c in cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS if c not in ["I", "We"]) == ["F", "Gh", "Gv"]
    )
    if (
        cfg.MODEL.SOURCE == "biapy"
        and not cfg.MODEL.LOAD_CHECKPOINT
        and not cfg.TRAIN.ENABLE
        and cfg.TEST.ENABLE
        and not full_cellpose
        and not (cfg.PROBLEM.TRACKING.ENABLE and cfg.PROBLEM.TRACKING.MASKS_PATH)
    ):
        raise ValueError("Seems that you want to test a model without training first. In this case, 'MODEL.LOAD_CHECKPOINT' needs to be set to True to load a pre-trained model.")

    assert cfg.MODEL.OUT_CHECKPOINT_FORMAT in ["pth", "safetensors"], "MODEL.OUT_CHECKPOINT_FORMAT not in ['pth', 'safetensors']"

    ## NAFNet is always GAN-based ##
    if cfg.MODEL.ARCHITECTURE == "nafnet":
        if cfg.MODEL.NAFNET.ARCHITECTURE_D == "":
            raise ValueError("'MODEL.ARCHITECTURE' is 'nafnet', which always requires a discriminator: set 'MODEL.NAFNET.ARCHITECTURE_D'.")
        loss_names_upper = [str(n).upper() for n in cfg.LOSS.TYPE]
        if "BCE" not in loss_names_upper and "HINGE" not in loss_names_upper:
            raise ValueError("'MODEL.ARCHITECTURE' is 'nafnet', which always requires an adversarial term: include 'BCE' or 'HINGE' in 'LOSS.TYPE'.")

    ### Train ###
    ## Optimizers ##
    if not isinstance(cfg.TRAIN.OPTIMIZER, list):
        raise ValueError("'TRAIN.OPTIMIZER' must be a list")
    if cfg.MODEL.ARCHITECTURE in ['nafnet'] and cfg.MODEL.NAFNET.ARCHITECTURE_D != "":
        if len(cfg.TRAIN.OPTIMIZER) != 2:
            raise ValueError(
                f"Configuration mismatch: You requested {len(cfg.TRAIN.OPTIMIZER)} optimizers, "
                f"but the model has 2 parameter group(s). "
                f"Check your TRAIN.OPTIMIZER list in the config."
            )
    elif len(cfg.TRAIN.OPTIMIZER) > 1:
        raise ValueError(
            "Multiple optimizers were provided but no discriminator architecture is configured. "
            "Either set a discriminator (e.g. 'MODEL.NAFNET.ARCHITECTURE_D') or reduce 'TRAIN.OPTIMIZER' to a single entry."
        )
    for opt in cfg.TRAIN.OPTIMIZER:
        if opt not in ["SGD", "ADAM", "ADAMW"]:
            raise ValueError("'TRAIN.OPTIMIZER' values must be in ['SGD', 'ADAM', 'ADAMW']")

    ## LR ##
    if not isinstance(cfg.TRAIN.LR, list):
        raise ValueError("'TRAIN.LR' must be a list")
    if len(cfg.TRAIN.OPTIMIZER) != len(cfg.TRAIN.LR):
        raise ValueError("'TRAIN.OPTIMIZER' and 'TRAIN.LR' must have the same length")

    ## Betas ##
    if not isinstance(cfg.TRAIN.OPT_BETAS, list):
        raise ValueError("'TRAIN.OPT_BETAS' must be a list")
    for idx, beta_pair in enumerate(cfg.TRAIN.OPT_BETAS):
        if isinstance(beta_pair, str):
            raise ValueError(
                f"Config Error in 'TRAIN.OPT_BETAS': Found a string '{beta_pair}'. "
                f"You must use nested square brackets `[]`. "
                f"Change it to: [[0.9, 0.999]]"
            )
        if not isinstance(beta_pair, list):
            raise ValueError(
                f"Config Error: Each item in 'TRAIN.OPT_BETAS' must be a list. "
                f"Got {type(beta_pair).__name__} at index {idx}."
            )
    if len(cfg.TRAIN.OPT_BETAS) not in [1, len(cfg.TRAIN.OPTIMIZER)]:
        raise ValueError("'TRAIN.OPT_BETAS' must have length 1 or match 'TRAIN.OPTIMIZER' length")
    if len(cfg.TRAIN.OPT_BETAS) == 1 and len(cfg.TRAIN.OPTIMIZER) > 1:
        cfg.TRAIN.OPT_BETAS = cfg.TRAIN.OPT_BETAS * len(cfg.TRAIN.OPTIMIZER)
    for beta_pair in cfg.TRAIN.OPT_BETAS:
        if len(beta_pair) != 2:
            raise ValueError("Each entry in 'TRAIN.OPT_BETAS' must be a tuple/list of length 2")

    if cfg.TRAIN.ENABLE and cfg.TRAIN.LR_SCHEDULER.NAME != "":
        if cfg.TRAIN.LR_SCHEDULER.NAME not in [
            "reduceonplateau",
            "warmupcosine",
            "onecycle",
            "warmupreduceonplateau",
        ]:
            raise ValueError(
                "'TRAIN.LR_SCHEDULER.NAME' must be in ['reduceonplateau', 'warmupcosine', 'onecycle', 'warmupreduceonplateau']"
            )
        if cfg.TRAIN.LR_SCHEDULER.NAME not in ["onecycle", "warmupreduceonplateau"]:
            if not isinstance(cfg.TRAIN.LR_SCHEDULER.MIN_LR, list):
                raise ValueError("'TRAIN.LR_SCHEDULER.MIN_LR' must be a list")
            if len(cfg.TRAIN.LR_SCHEDULER.MIN_LR) not in [1, len(cfg.TRAIN.OPTIMIZER)]:
                raise ValueError("'TRAIN.LR_SCHEDULER.MIN_LR' must have length 1 or match 'TRAIN.OPTIMIZER' length")
            if len(cfg.TRAIN.LR_SCHEDULER.MIN_LR) == 1 and len(cfg.TRAIN.OPTIMIZER) > 1:
                opts.extend(["TRAIN.LR_SCHEDULER.MIN_LR", cfg.TRAIN.LR_SCHEDULER.MIN_LR * len(cfg.TRAIN.OPTIMIZER)])
            if all(x == -1.0 for x in cfg.TRAIN.LR_SCHEDULER.MIN_LR):
                raise ValueError(
                    "'TRAIN.LR_SCHEDULER.MIN_LR' needs to be set when 'TRAIN.LR_SCHEDULER.NAME' is between ['reduceonplateau', 'warmupcosine']"
                )
        elif len(cfg.TRAIN.LR_SCHEDULER.MIN_LR) > 1 and len(cfg.TRAIN.LR_SCHEDULER.MIN_LR) != len(cfg.TRAIN.OPTIMIZER):
            raise ValueError("'TRAIN.LR_SCHEDULER.MIN_LR' must have length 1 or match 'TRAIN.OPTIMIZER' length")

        if cfg.TRAIN.LR_SCHEDULER.NAME not in ["onecycle", "warmupreduceonplateau"] and all(
            x == -1.0 for x in cfg.TRAIN.LR_SCHEDULER.MIN_LR
        ):
            raise ValueError(
                "'TRAIN.LR_SCHEDULER.MIN_LR' needs to be set when 'TRAIN.LR_SCHEDULER.NAME' is between ['reduceonplateau', 'warmupcosine']"
            )

        if cfg.TRAIN.LR_SCHEDULER.NAME == "reduceonplateau":
            if cfg.TRAIN.LR_SCHEDULER.REDUCEONPLATEAU_PATIENCE == -1:
                raise ValueError(
                    "'TRAIN.LR_SCHEDULER.REDUCEONPLATEAU_PATIENCE' needs to be set when 'TRAIN.LR_SCHEDULER.NAME' is 'reduceonplateau'"
                )
            if cfg.TRAIN.PATIENCE != -1 and cfg.TRAIN.LR_SCHEDULER.REDUCEONPLATEAU_PATIENCE >= cfg.TRAIN.PATIENCE:
                raise ValueError(
                    "'TRAIN.LR_SCHEDULER.REDUCEONPLATEAU_PATIENCE' needs to be less than 'TRAIN.PATIENCE' "
                )

        if cfg.TRAIN.LR_SCHEDULER.NAME == "warmupcosine":
            if cfg.TRAIN.LR_SCHEDULER.COSINE_DECAY_FRACTION > 0:
                if cfg.TRAIN.LR_SCHEDULER.COSINE_DECAY_FRACTION > 1.0:
                    raise ValueError("'TRAIN.LR_SCHEDULER.COSINE_DECAY_FRACTION' must be in (0, 1]")
                decay_start_epoch = round(cfg.TRAIN.EPOCHS * (1.0 - cfg.TRAIN.LR_SCHEDULER.COSINE_DECAY_FRACTION))
                if cfg.TRAIN.LR_SCHEDULER.WARMUP_COSINE_DECAY_EPOCHS > decay_start_epoch:
                    raise ValueError(
                        "'TRAIN.LR_SCHEDULER.WARMUP_COSINE_DECAY_EPOCHS' must end before decay starts "
                        "('TRAIN.EPOCHS' * (1 - 'TRAIN.LR_SCHEDULER.COSINE_DECAY_FRACTION'))"
                    )
            elif cfg.TRAIN.LR_SCHEDULER.WARMUP_COSINE_DECAY_EPOCHS == -1:
                raise ValueError(
                    "'TRAIN.LR_SCHEDULER.WARMUP_COSINE_DECAY_EPOCHS' needs to be set when 'TRAIN.LR_SCHEDULER.NAME' is "
                    "'warmupcosine' (or set 'TRAIN.LR_SCHEDULER.COSINE_DECAY_FRACTION' instead)"
                )
            if cfg.TRAIN.LR_SCHEDULER.WARMUP_COSINE_DECAY_EPOCHS > cfg.TRAIN.EPOCHS:
                raise ValueError("'TRAIN.LR_SCHEDULER.WARMUP_COSINE_DECAY_EPOCHS' needs to be less than 'TRAIN.EPOCHS'")

    # Gradient clipping validation
    if not isinstance(cfg.TRAIN.GRADIENT_CLIP_NORM, (int, float)):
        raise ValueError("'TRAIN.GRADIENT_CLIP_NORM' must be a number")
    if cfg.TRAIN.GRADIENT_CLIP_NORM < 0:
        raise ValueError("'TRAIN.GRADIENT_CLIP_NORM' must be non-negative (0 to disable)")

    #### Augmentation ####
    if cfg.AUGMENTOR.ENABLE:
        for prob_key in [k for k in cfg.AUGMENTOR.keys() if k.endswith("_PROB")]:
            if not check_value(cfg.AUGMENTOR[prob_key]):
                raise ValueError(f"AUGMENTOR.{prob_key} not in [0, 1] range")

        if cfg.AUGMENTOR.RANDOM_ROT:
            if not check_value(cfg.AUGMENTOR.RANDOM_ROT_RANGE, (-360, 360)):
                raise ValueError("AUGMENTOR.RANDOM_ROT_RANGE values needs to be between [-360,360]")
        if cfg.AUGMENTOR.SHEAR:
            if not check_value(cfg.AUGMENTOR.SHEAR_RANGE, (-360, 360)):
                raise ValueError("AUGMENTOR.SHEAR_RANGE values needs to be between [-360,360]")
        if cfg.AUGMENTOR.ELASTIC:
            if cfg.AUGMENTOR.E_MODE not in ["constant", "nearest", "reflect", "wrap"]:
                raise ValueError("AUGMENTOR.E_MODE not in ['constant', 'nearest', 'reflect', 'wrap']")
        if cfg.AUGMENTOR.DROPOUT:
            if not check_value(cfg.AUGMENTOR.DROP_RANGE):
                raise ValueError("AUGMENTOR.DROP_RANGE values not in [0, 1] range")
        if cfg.AUGMENTOR.CUTOUT:
            if not check_value(cfg.AUGMENTOR.COUT_SIZE):
                raise ValueError("AUGMENTOR.COUT_SIZE values not in [0, 1] range")
        if cfg.AUGMENTOR.CUTBLUR:
            if not check_value(cfg.AUGMENTOR.CBLUR_SIZE):
                raise ValueError("AUGMENTOR.CBLUR_SIZE values not in [0, 1] range")
            if not check_value(cfg.AUGMENTOR.CBLUR_DOWN_RANGE, (1, 8)):
                raise ValueError("AUGMENTOR.CBLUR_DOWN_RANGE values not in [1, 8] range")
        if cfg.AUGMENTOR.CUTMIX:
            if not check_value(cfg.AUGMENTOR.CMIX_SIZE):
                raise ValueError("AUGMENTOR.CMIX_SIZE values not in [0, 1] range")
        if cfg.AUGMENTOR.CUTNOISE:
            if not check_value(cfg.AUGMENTOR.CNOISE_SCALE):
                raise ValueError("AUGMENTOR.CNOISE_SCALE values not in [0, 1] range")
            if not check_value(cfg.AUGMENTOR.CNOISE_SIZE):
                raise ValueError("AUGMENTOR.CNOISE_SIZE values not in [0, 1] range")
        if cfg.AUGMENTOR.GRIDMASK:
            if not check_value(cfg.AUGMENTOR.GRID_RATIO):
                raise ValueError("AUGMENTOR.GRID_RATIO not in [0, 1] range")
            if cfg.AUGMENTOR.GRID_D_RANGE[0] >= cfg.AUGMENTOR.GRID_D_RANGE[1]:
                raise ValueError(
                    "cfg.AUGMENTOR.GRID_D_RANGE[0] needs to be larger than cfg.AUGMENTOR.GRID_D_RANGE[1]"
                    "Provided {}".format(cfg.AUGMENTOR.GRID_D_RANGE)
                )
            if not check_value(cfg.AUGMENTOR.GRID_D_RANGE):
                raise ValueError("cfg.AUGMENTOR.GRID_D_RANGE values not in [0, 1] range")
            if not check_value(cfg.AUGMENTOR.GRID_ROTATE):
                raise ValueError("AUGMENTOR.GRID_ROTATE not in [0, 1] range")
        if cfg.AUGMENTOR.ZOOM_REFERENCE not in ["native", "image"]:
            raise ValueError("AUGMENTOR.ZOOM_REFERENCE needs to be 'native' or 'image'")
        if cfg.AUGMENTOR.ZOOM and cfg.AUGMENTOR.ZOOM_REFERENCE == "image":
            if dim_count != 2:
                raise ValueError("AUGMENTOR.ZOOM_REFERENCE 'image' is only supported in 2D")
            if cfg.PROBLEM.TYPE == "CLASSIFICATION" or (
                cfg.PROBLEM.TYPE == "SELF_SUPERVISED" and cfg.PROBLEM.SELF_SUPERVISED.PRETEXT_TASK == "masking"
            ):
                raise ValueError("AUGMENTOR.ZOOM_REFERENCE 'image' is not supported in this workflow")
            if cfg.DATA.TRAIN.PATCH_SAMPLING != "random":
                raise ValueError("AUGMENTOR.ZOOM_REFERENCE 'image' requires DATA.TRAIN.PATCH_SAMPLING = 'random'")
            if cfg.DATA.TRAIN.PROBABILITY_MAP:
                raise ValueError("AUGMENTOR.ZOOM_REFERENCE 'image' can't be combined with DATA.TRAIN.PROBABILITY_MAP")
            if cfg.PROBLEM.TYPE == "INSTANCE_SEG" and any(
                c in cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS for c in ("Gv", "Gh", "Gz")
            ):
                raise ValueError(
                    "AUGMENTOR.ZOOM_REFERENCE 'image' can't be used with flow channels: the cells are rescaled to "
                    "PROBLEM.INSTANCE_SEG.CELLPOSE.DIAM_MEAN instead"
                )
            if min(cfg.AUGMENTOR.ZOOM_RANGE) <= 0 or not check_value(cfg.AUGMENTOR.ZOOM_RANGE, (0, 1)):
                raise ValueError("AUGMENTOR.ZOOM_RANGE values need to be in (0, 1] with ZOOM_REFERENCE 'image'")
        elif cfg.AUGMENTOR.ZOOM:
            if not check_value(cfg.AUGMENTOR.ZOOM_RANGE, (0.1, 10)):
                raise ValueError("AUGMENTOR.ZOOM_RANGE values needs to be between [0.1,10]")
            if cfg.AUGMENTOR.ZOOM_IN_Z and dim_count == 2:
                warnings.warn("Ignoring AUGMENTOR.ZOOM_IN_Z in 2D problem")
        assert cfg.AUGMENTOR.AFFINE_MODE in [
            "constant",
            "reflect",
            "wrap",
            "symmetric",
        ], "'AUGMENTOR.AFFINE_MODE' needs to be in ['constant', 'reflect', 'wrap', 'symmetric']"
        if cfg.DATA.NORMALIZATION.TYPE == "zero_mean_unit_variance":
            if cfg.AUGMENTOR.GAMMA_CONTRAST:
                raise ValueError(
                    "'AUGMENTOR.GAMMA_CONTRAST' doesn't work correctly on images with negative values, which 'zero_mean_unit_variance' "
                    "normalization will lead to"
                )
            if cfg.AUGMENTOR.POISSON_NOISE:
                raise ValueError(
                    "'AUGMENTOR.POISSON_NOISE' doesn't work correctly on images with negative values, which 'zero_mean_unit_variance' "
                    "normalization will lead to"
                )
    # BioImage Model Zoo exportation process
    if cfg.MODEL.BMZ.EXPORT.ENABLE:
        if not cfg.MODEL.BMZ.EXPORT.REUSE_BMZ_CONFIG:
            if cfg.MODEL.BMZ.EXPORT.MODEL_NAME == "":
                raise ValueError(
                    "'MODEL.BMZ.EXPORT.MODEL_NAME' must be set. Remember that it should be something meaningful (take other models names in https://bioimage.io/#/ as reference)."
                )

            if cfg.MODEL.BMZ.EXPORT.DESCRIPTION == "":
                raise ValueError(
                    "'MODEL.BMZ.EXPORT.DESCRIPTION' must be set. Remember that it should be meaninful (take other models descriptions in https://bioimage.io/#/ as reference)."
                )
            if len(cfg.MODEL.BMZ.EXPORT.AUTHORS) == 0:
                raise ValueError(
                    "At least one author must be provided in 'MODEL.BMZ.EXPORT.AUTHORS'. Each author must be a dictionary containing 'name' and 'github_user' keys. E.g. [{'name': 'Daniel', 'github_user': 'danifranco'}]"
                )
            if cfg.MODEL.BMZ.EXPORT.LICENSE == "":
                raise ValueError(
                    "'MODEL.BMZ.EXPORT.LICENSE' must be set. Remember that it should be something meaningful (take other models licenses in https://bioimage.io/#/ as reference)."
                )
            if len(cfg.MODEL.BMZ.EXPORT.TAGS) == 0:
                raise ValueError(
                    "'MODEL.BMZ.EXPORT.TAGS' must be set. Remember that it should be something meaningful (take other models tags in https://bioimage.io/#/ as reference)."
                )
            if len(cfg.MODEL.BMZ.EXPORT.CITE) > 0:
                for d in cfg.MODEL.BMZ.EXPORT.CITE:
                    if not isinstance(d, dict):
                        raise ValueError(
                            "'MODEL.BMZ.EXPORT.CITE' needs to be a list of dicts. E.g. [{'text': 'Gizmo et al.', 'doi': '10.1002/xyzacab123'}, {'text': 'training library', 'doi': '10.1038/s41592-025-02699-y'}]"
                        )
                    else:
                        if len(d.keys()) < 2 or "text" not in d:
                            raise ValueError(
                                "'MODEL.BMZ.EXPORT.CITE' malformed. Cite dictionary must have at least 'text' key. E.g. {'text': 'Gizmo et al.', 'doi': '10.1002/xyzacab123'}"
                            )
                        for k in d.keys():
                            if k not in ["text", "doi", "url"]:
                                raise ValueError(
                                    f"'MODEL.BMZ.EXPORT.CITE' malformed. Cite dictionary available keys are: ['text', 'doi', 'url']. Provided {k}. E.g. {'text': 'Gizmo et al.', 'doi': '10.1002/xyzacab123'}"
                                )
            if not isinstance(cfg.MODEL.BMZ.EXPORT.DATASET_INFO, list):
                raise ValueError(
                    "'MODEL.BMZ.EXPORT.DATASET_INFO' must be a list with a single dictionary inside. Keys that must be set in that dict are: ['name', 'doi', 'image_modality'] and optionallly 'dataset_id'"
                )
            elif len(cfg.MODEL.BMZ.EXPORT.DATASET_INFO) != 1:
                raise ValueError(
                    "'MODEL.BMZ.EXPORT.DATASET_INFO' must be a list with a single dictionary inside. Keys that must be set in that dict are: ['name', 'doi', 'image_modality'] and optionallly 'dataset_id'. "
                    "E.g. [{ 'name': 'CartoCell', 'doi': '10.1016/j.crmeth.2023.100597', 'image_modality': 'fluorescence microscopy',  'dataset_id': 'biapy/cartocell_cyst_segmentation' }]"
                )
            else:
                for k in cfg.MODEL.BMZ.EXPORT.DATASET_INFO[0].keys():
                    if k not in ["name", "doi", "image_modality", "dataset_id"]:
                        raise ValueError(
                            f"'MODEL.BMZ.EXPORT.DATASET_INFO' malformed. Cite dictionary available keys are: ['name', 'doi', 'image_modality', 'dataset_id']. Provided {k}. "
                            "E.g. [{ 'name': 'CartoCell', 'doi': '10.1016/j.crmeth.2023.100597', 'image_modality': 'fluorescence microscopy',  'dataset_id': 'biapy/cartocell_cyst_segmentation' }]"
                        )
            if cfg.MODEL.BMZ.EXPORT.DOCUMENTATION == "":
                print(
                    "WARNING: 'MODEL.BMZ.EXPORT.DOCUMENTATION' not set so the model documentation will point to BiaPy doc: https://github.com/BiaPyX/BiaPy/blob/master/README.md"
                )
            elif not os.path.exists(cfg.MODEL.BMZ.EXPORT.DOCUMENTATION):
                raise ValueError(
                    "'MODEL.BMZ.EXPORT.DOCUMENTATION' path provided doesn't point to a file or can't be reached: {}".format(
                        cfg.MODEL.BMZ.EXPORT.DOCUMENTATION
                    )
                )
            elif not str(cfg.MODEL.BMZ.EXPORT.DOCUMENTATION).endswith(".md"):
                raise ValueError("'MODEL.BMZ.EXPORT.DOCUMENTATION' file suffix must be .md")
        else:
            if cfg.MODEL.SOURCE != "bmz":
                raise ValueError(
                    "Seems that you are not loading a BioImage Model Zoo model. Thus, you can not activate 'MODEL.BMZ.EXPORT.REUSE_BMZ_CONFIG' as there will be nothing to reuse."
                )

    #### Post-processing ####
    if cfg.TEST.POST_PROCESSING.REMOVE_CLOSE_POINTS:
        if len(cfg.DATA.TEST.RESOLUTION) == 1:
            raise ValueError("'DATA.TEST.RESOLUTION' must be set when using 'TEST.POST_PROCESSING.REMOVE_CLOSE_POINTS'")
        if len(cfg.DATA.TEST.RESOLUTION) != dim_count:
            raise ValueError(
                "'DATA.TEST.RESOLUTION' must match in length to {}, which is the number of "
                "dimensions".format(dim_count)
            )
        if cfg.TEST.POST_PROCESSING.REMOVE_CLOSE_POINTS_RADIUS == 0:
            raise ValueError(
                "'TEST.POST_PROCESSING.REMOVE_CLOSE_POINTS_RADIUS' needs to be set when 'TEST.POST_PROCESSING.REMOVE_CLOSE_POINTS' is True"
            )

# Helper for common check
def _is_cellpose_dino_weights(weights: str) -> bool:
    """Whether 'MODEL.VIT_PRETRAINED_WEIGHTS' names a Cellpose-DINO checkpoint ("cpdino", "cpdino-vitb" or a copy)."""
    return weights != "" and os.path.basename(weights).startswith("cpdino")


def _check_instance_seg_loss(cfg, loss: List[str], opts: list) -> None:
    """INSTANCE_SEG's LOSS.TYPE: empty or 'CE' (per-channel losses), optionally plus 'CLDICE'."""
    if not loss:
        return
    assert "CE" in loss and set(loss) <= {"CE", "CLDICE"} and len(set(loss)) == len(loss), (
        f"LOSS.TYPE for INSTANCE_SEG must be empty or ['CE'], optionally plus 'CLDICE', got {loss}"
    )
    channels = list(cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS)
    assert "E_offset" not in channels, "LOSS.TYPE must be empty with the EmbedSeg channels"
    if "CLDICE" in loss:
        binary = [c for c in channels if c in ("F", "B", "P", "C", "T", "M")]
        cl_channels = list(cfg.LOSS.CLDICE.CHANNELS) or binary
        assert cl_channels and set(cl_channels) <= set(binary), (
            f"LOSS.CLDICE.CHANNELS must be binary DATA_CHANNELS {binary}, got {cl_channels}"
        )
        opts.extend(["LOSS.CLDICE.CHANNELS", cl_channels])


def _assert_bool(d, k, ctx):
    assert k in d, f"'{ctx}' must have '{k}' key"
    assert isinstance(d[k], bool), f"'{ctx}' '{k}' must be a boolean"

def _assert_int(d, k, ctx, *, min_val=None):
    assert k in d, f"'{ctx}' must have '{k}' key"
    assert isinstance(d[k], int), f"'{ctx}' '{k}' must be an integer"
    if min_val is not None:
        assert d[k] >= min_val, f"'{ctx}' '{k}' must be >= {min_val}"
    
def _assert_float(d, k, ctx, *, min_val=None, max_val=None):
    assert k in d, f"'{ctx}' must have '{k}' key"
    assert isinstance(d[k], float), f"'{ctx}' '{k}' must be a float"
    if min_val is not None:
        assert d[k] >= min_val, f"'{ctx}' '{k}' must be >= {min_val}"
    if max_val is not None:
        assert d[k] <= max_val, f"'{ctx}' '{k}' must be <= {max_val}"

def _assert_list(d, k, ctx, length=2):
    assert k in d, f"'{ctx}' must have '{k}' key"
    assert isinstance(d[k], list), f"'{ctx}' '{k}' must be a list"
    assert len(d[k]) == length, f"'{ctx}' '{k}' must have length {length}"

def _assert_str_in(d, k, allowed, ctx):
    assert k in d, f"'{ctx}' must have '{k}' key"
    assert isinstance(d[k], str), f"'{ctx}' '{k}' must be a string"
    assert d[k] in allowed, f"'{ctx}' '{k}' must be one of {sorted(allowed)}"

def _assert_optional_str_in(d, k, allowed, ctx):
    if k in d:
        assert isinstance(d[k], str), f"'{ctx}' '{k}' must be a string"
        assert d[k] in allowed, f"'{ctx}' '{k}' must be one of {sorted(allowed)}"

def _assert_list_of_pos_ints(x, ctx):
    assert isinstance(x, list) and len(x) > 0, f"'{ctx}' must be a non-empty list"
    for i, v in enumerate(x):
        assert isinstance(v, int) and v > 0, f"'{ctx}[{i}]' must be a positive integer"

def compare_configurations_without_model(actual_cfg, old_cfg, header_message="", old_cfg_version=None):
    """
    Compare two BiaPy configurations and raise an error if critical workflow variables differ.

    This function checks that key configuration variables (such as problem type, patch size,
    number of classes, and data channels) match between the current and previous configuration.
    It ignores model-specific parameters and allows for some backward compatibility.

    Parameters
    ----------
    actual_cfg : yacs.config.CfgNode
        The current configuration object.
    old_cfg : yacs.config.CfgNode or dict
        The previous configuration object to compare against.
    header_message : str, optional
        Message to prepend to any error or warning (default: "").
    old_cfg_version : str or None, optional
        Version string of the old configuration, for backward compatibility (default: None).

    Raises
    ------
    ValueError
        If a critical configuration variable does not match and cannot be ignored.
    """
    print("Comparing configurations . . .")

    vars_to_compare = [
        "PROBLEM.TYPE",
        "PROBLEM.NDIM",
        "DATA.PATCH_SIZE",
        "PROBLEM.INSTANCE_SEG.DATA_CHANNELS",
        "PROBLEM.SUPER_RESOLUTION.UPSCALING",
        "DATA.N_CLASSES",
        "TRAIN.OPTIMIZER", # yeah not so sure how many
    ]

    def get_attribute_recursive(var, attr):
        att = attr.split(".")
        if len(att) == 1:
            return getattr(var, att[0])
        else:
            return get_attribute_recursive(getattr(var, att[0]), ".".join(att[1:]))

    # Old configuration translation
    dim_count = 2 if old_cfg.PROBLEM.NDIM == "2D" else 3
    # BiaPy version less than 3.5.5
    if old_cfg_version is None:
        if isinstance(old_cfg["PROBLEM"]["SUPER_RESOLUTION"]["UPSCALING"], int):
            old_cfg["PROBLEM"]["SUPER_RESOLUTION"]["UPSCALING"] = (
                old_cfg["PROBLEM"]["SUPER_RESOLUTION"]["UPSCALING"],
            ) * dim_count

    for var_to_compare in vars_to_compare:
        current_value = get_attribute_recursive(actual_cfg, var_to_compare)
        old_value = get_attribute_recursive(old_cfg, var_to_compare)
        if current_value != old_value:
            error_message, warning_message = "", ""
            if var_to_compare == "DATA.N_CLASSES":
                if not actual_cfg.MODEL.SKIP_UNMATCHED_LAYERS:
                    error_message = header_message \
                        + f"The '{var_to_compare}' value of the compared configurations does not match: " \
                        + f"{current_value} (current configuration) vs {old_value} (from loaded configuration). " \
                        + "If you want to load all weights from the checkpoint that match in shape with your model " \
                        + "(e.g., to fine-tune the head), set 'MODEL.SKIP_UNMATCHED_LAYERS' to True."
            # Allow SSL pretrainings
            elif not (var_to_compare == "PROBLEM.TYPE" and old_value == "SELF_SUPERVISED"):
                error_message = header_message \
                    + f"The '{var_to_compare}' value of the compared configurations does not match: " \
                    + f"{current_value} (current configuration) vs {old_value} (from loaded configuration)"
            elif var_to_compare == "DATA.PATCH_SIZE" and any([new for new, old in zip(current_value,old_value) if new < old]):
                warning_message = \
                    f"WARNING: The 'DATA.PATCH_SIZE' value used for training the model that you are trying to load was {old_value}." \
                    + f"It seems that one of the values in your 'DATA.PATCH_SIZE', which is {current_value}, is smaller so may be causing " \
                    + "an error during model building process"
                
            if error_message != "":
                raise ValueError( error_message )
            if warning_message != "":
                print( warning_message )
            
    print("Configurations seem to be compatible. Continuing . . .")

def convert_old_model_cfg_to_current_version(old_cfg: dict) -> dict:
    """
    Convert old configuration to the current BiaPy version.
    
    Backward compatibility until commit 6aa291baa9bc5d7fb410454bfcea3a3da0c23604 (version 3.2.0).
    Commit url: https://github.com/BiaPyX/BiaPy/commit/6aa291baa9bc5d7fb410454bfcea3a3da0c23604

    Parameters
    ----------
    old_cfg : dict
        Configuration to update in case old keys are found.

    Returns
    -------
    new_cfg : dict
        Updated configuration to the current BiaPy version.
    """
    if "TRAIN" in old_cfg:
        if "OPTIMIZER" in old_cfg["TRAIN"] and isinstance(old_cfg["TRAIN"]["OPTIMIZER"], str):
            old_cfg["TRAIN"]["OPTIMIZER"] = [old_cfg["TRAIN"]["OPTIMIZER"]]
        if "LR" in old_cfg["TRAIN"] and isinstance(old_cfg["TRAIN"]["LR"], float):
            old_cfg["TRAIN"]["LR"] = [old_cfg["TRAIN"]["LR"]]
        if "OPT_BETAS" in old_cfg["TRAIN"] and isinstance(old_cfg["TRAIN"]["OPT_BETAS"], str):
                clean_str = old_cfg["TRAIN"]["OPT_BETAS"].strip().strip("()")
                number_list = [float(x.strip()) for x in clean_str.split(",")]
                old_cfg["TRAIN"]["OPT_BETAS"] = [number_list]
        if "ACCUM_ITER" in old_cfg["TRAIN"]:
            del old_cfg["TRAIN"]["ACCUM_ITER"]
        if "LR_SCHEDULER" in old_cfg["TRAIN"]:
            if "MIN_LR" in old_cfg["TRAIN"]["LR_SCHEDULER"] and isinstance(old_cfg["TRAIN"]["LR_SCHEDULER"]["MIN_LR"], float):
                old_cfg["TRAIN"]["LR_SCHEDULER"]["MIN_LR"] = [old_cfg["TRAIN"]["LR_SCHEDULER"]["MIN_LR"]] * len(old_cfg["TRAIN"]["OPTIMIZER"])
    workflow = old_cfg.get("PROBLEM", {}).get("TYPE", "SEMANTIC_SEG")
    if "TEST" in old_cfg:
        if "STATS" in old_cfg["TEST"]:
            full_image = old_cfg["TEST"]["STATS"]["FULL_IMG"]
            del old_cfg["TEST"]["STATS"]
            old_cfg["TEST"]["FULL_IMG"] = full_image
        if "EVALUATE" in old_cfg["TEST"]:
            del old_cfg["TEST"]["EVALUATE"]
        if "ANALIZE_2D_IMGS_AS_3D_STACK" in old_cfg["TEST"]:
            if old_cfg["TEST"].pop("ANALIZE_2D_IMGS_AS_3D_STACK"):
                old_cfg["TEST"]["MODEL_2D_ON_3D"] = {
                    **old_cfg["TEST"].get("MODEL_2D_ON_3D", {}), "ENABLE": True, "INPUT": "stacked_2d_images"
                }
        if "DET_IGNORE_POINTS_OUTSIDE_BOX" in old_cfg["TEST"]:
            old_cfg["TEST"]["EVAL_BORDER_CROP"] = old_cfg["TEST"]["DET_IGNORE_POINTS_OUTSIDE_BOX"]
            del old_cfg["TEST"]["DET_IGNORE_POINTS_OUTSIDE_BOX"]
        if "POST_PROCESSING" in old_cfg["TEST"]:
            if "YZ_FILTERING" in old_cfg["TEST"]["POST_PROCESSING"]:
                del old_cfg["TEST"]["POST_PROCESSING"]["YZ_FILTERING"]
                try:
                    fsize = old_cfg["TEST"]["POST_PROCESSING"]["YZ_FILTERING_SIZE"]
                except:
                    fsize = 5
                del old_cfg["TEST"]["POST_PROCESSING"]["YZ_FILTERING_SIZE"]

                old_cfg["TEST"]["POST_PROCESSING"]["MEDIAN_FILTER"] = True
                old_cfg["TEST"]["POST_PROCESSING"]["MEDIAN_FILTER_AXIS"] = ["yz"]
                old_cfg["TEST"]["POST_PROCESSING"]["MEDIAN_FILTER_SIZE"] = [fsize]
            if "Z_FILTERING" in old_cfg["TEST"]["POST_PROCESSING"]:
                del old_cfg["TEST"]["POST_PROCESSING"]["Z_FILTERING"]
                try:
                    fsize = old_cfg["TEST"]["POST_PROCESSING"]["Z_FILTERING_SIZE"]
                except:
                    fsize = 5
                del old_cfg["TEST"]["POST_PROCESSING"]["Z_FILTERING_SIZE"]

                old_cfg["TEST"]["POST_PROCESSING"]["MEDIAN_FILTER"] = True
                old_cfg["TEST"]["POST_PROCESSING"]["MEDIAN_FILTER_AXIS"] = ["z"]
                old_cfg["TEST"]["POST_PROCESSING"]["MEDIAN_FILTER_SIZE"] = [fsize]

            if "MEASURE_PROPERTIES" in old_cfg["TEST"]["POST_PROCESSING"]:
                if "REMOVE_BY_PROPERTIES" in old_cfg["TEST"]["POST_PROCESSING"]["MEASURE_PROPERTIES"]:
                    if "SIGN" in old_cfg["TEST"]["POST_PROCESSING"]["MEASURE_PROPERTIES"]["REMOVE_BY_PROPERTIES"]:
                        old_cfg["TEST"]["POST_PROCESSING"]["MEASURE_PROPERTIES"]["REMOVE_BY_PROPERTIES"]["SIGNS"] = (
                            old_cfg["TEST"]["POST_PROCESSING"]["MEASURE_PROPERTIES"]["REMOVE_BY_PROPERTIES"]["SIGN"]
                        )
                        del old_cfg["TEST"]["POST_PROCESSING"]["MEASURE_PROPERTIES"]["REMOVE_BY_PROPERTIES"]["SIGN"]

            if "REMOVE_BY_PROPERTIES" in old_cfg["TEST"]["POST_PROCESSING"]:
                old_cfg["TEST"]["POST_PROCESSING"]["MEASURE_PROPERTIES"] = {}
                old_cfg["TEST"]["POST_PROCESSING"]["MEASURE_PROPERTIES"]["REMOVE_BY_PROPERTIES"] = {}
                old_cfg["TEST"]["POST_PROCESSING"]["MEASURE_PROPERTIES"]["ENABLE"] = True
                old_cfg["TEST"]["POST_PROCESSING"]["MEASURE_PROPERTIES"]["REMOVE_BY_PROPERTIES"]["ENABLE"] = True
                old_cfg["TEST"]["POST_PROCESSING"]["MEASURE_PROPERTIES"]["REMOVE_BY_PROPERTIES"]["PROPS"] = old_cfg[
                    "TEST"
                ]["POST_PROCESSING"]["REMOVE_BY_PROPERTIES"]
                del old_cfg["TEST"]["POST_PROCESSING"]["REMOVE_BY_PROPERTIES"]
                if "REMOVE_BY_PROPERTIES_VALUES" in old_cfg["TEST"]["POST_PROCESSING"]:
                    old_cfg["TEST"]["POST_PROCESSING"]["MEASURE_PROPERTIES"]["REMOVE_BY_PROPERTIES"]["VALUES"] = (
                        old_cfg["TEST"]["POST_PROCESSING"]["REMOVE_BY_PROPERTIES_VALUES"]
                    )
                    del old_cfg["TEST"]["POST_PROCESSING"]["REMOVE_BY_PROPERTIES_VALUES"]
                if "REMOVE_BY_PROPERTIES_SIGN" in old_cfg["TEST"]["POST_PROCESSING"]:
                    old_cfg["TEST"]["POST_PROCESSING"]["MEASURE_PROPERTIES"]["REMOVE_BY_PROPERTIES"]["SIGNS"] = old_cfg[
                        "TEST"
                    ]["POST_PROCESSING"]["REMOVE_BY_PROPERTIES_SIGN"]
                    del old_cfg["TEST"]["POST_PROCESSING"]["REMOVE_BY_PROPERTIES_SIGN"]

            if "REMOVE_CLOSE_POINTS_RADIUS" in old_cfg["TEST"]["POST_PROCESSING"]:
                if isinstance(old_cfg["TEST"]["POST_PROCESSING"]["REMOVE_CLOSE_POINTS_RADIUS"], list):
                    if len(old_cfg["TEST"]["POST_PROCESSING"]["REMOVE_CLOSE_POINTS_RADIUS"]) > 0:
                        old_cfg["TEST"]["POST_PROCESSING"]["REMOVE_CLOSE_POINTS_RADIUS"] = old_cfg["TEST"][
                            "POST_PROCESSING"
                        ]["REMOVE_CLOSE_POINTS_RADIUS"][0]
                    else:
                        del old_cfg["TEST"]["POST_PROCESSING"]["REMOVE_CLOSE_POINTS_RADIUS"]

            if "DET_WATERSHED_FIRST_DILATION" in old_cfg["TEST"]["POST_PROCESSING"]:
                if (
                    isinstance(old_cfg["TEST"]["POST_PROCESSING"]["DET_WATERSHED_FIRST_DILATION"], list)
                    and len(old_cfg["TEST"]["POST_PROCESSING"]["DET_WATERSHED_FIRST_DILATION"]) > 0
                    and isinstance(old_cfg["TEST"]["POST_PROCESSING"]["DET_WATERSHED_FIRST_DILATION"][0], list)
                ):
                    old_cfg["TEST"]["POST_PROCESSING"]["DET_WATERSHED_FIRST_DILATION"] = old_cfg["TEST"][
                        "POST_PROCESSING"
                    ]["DET_WATERSHED_FIRST_DILATION"][0]

            if "INSTANCE_REFINEMENT" not in old_cfg["TEST"]["POST_PROCESSING"]:
                old_cfg["TEST"]["POST_PROCESSING"]["INSTANCE_REFINEMENT"] = {}
                old_cfg["TEST"]["POST_PROCESSING"]["INSTANCE_REFINEMENT"]["ENABLE"] = False
                old_cfg["TEST"]["POST_PROCESSING"]["INSTANCE_REFINEMENT"]["OPERATIONS"] = []
                old_cfg["TEST"]["POST_PROCESSING"]["INSTANCE_REFINEMENT"]["VALUES"] = []
                
            if "CLEAR_BORDER" in old_cfg["TEST"]["POST_PROCESSING"]:
                old_cfg["TEST"]["POST_PROCESSING"]["INSTANCE_REFINEMENT"]["ENABLE"] = True
                old_cfg["TEST"]["POST_PROCESSING"]["INSTANCE_REFINEMENT"]["OPERATIONS"].append("clear_border")
                old_cfg["TEST"]["POST_PROCESSING"]["INSTANCE_REFINEMENT"]["VALUES"].append('none')
                del old_cfg["TEST"]["POST_PROCESSING"]["CLEAR_BORDER"]
            if "FILL_HOLES" in old_cfg["TEST"]["POST_PROCESSING"]:
                old_cfg["TEST"]["POST_PROCESSING"]["INSTANCE_REFINEMENT"]["ENABLE"] = True
                old_cfg["TEST"]["POST_PROCESSING"]["INSTANCE_REFINEMENT"]["OPERATIONS"].append("fill_holes")
                old_cfg["TEST"]["POST_PROCESSING"]["INSTANCE_REFINEMENT"]["VALUES"].append('none')
                del old_cfg["TEST"]["POST_PROCESSING"]["FILL_HOLES"]

        if "BY_CHUNKS" in old_cfg["TEST"]:
            for i, x in enumerate(old_cfg["TEST"]["BY_CHUNKS"].copy()):
                if x in [
                    "INPUT_IMG_AXES_ORDER",
                    "INPUT_MASK_AXES_ORDER",
                    "INPUT_ZARR_MULTIPLE_DATA",
                    "INPUT_ZARR_MULTIPLE_DATA_RAW_PATH",
                    "INPUT_ZARR_MULTIPLE_DATA_GT_PATH",
                    "INPUT_ZARR_MULTIPLE_DATA_ID_PATH",
                    "INPUT_ZARR_MULTIPLE_DATA_PARTNERS_PATH",
                    "INPUT_ZARR_MULTIPLE_DATA_LOCATIONS_PATH",
                    "INPUT_ZARR_MULTIPLE_DATA_RESOLUTION_PATH",
                ]:
                    # Ensure ["DATA"]["TEST"] exists
                    if i == 0:
                        if "DATA" not in old_cfg:
                            old_cfg["DATA"] = {}
                        if "TEST" not in old_cfg["DATA"]:
                            old_cfg["DATA"]["TEST"] = {}

                    old_cfg["DATA"]["TEST"][x] = old_cfg["TEST"]["BY_CHUNKS"][x]
                    del old_cfg["TEST"]["BY_CHUNKS"][x]

        if "DET_MIN_TH_TO_BE_PEAK" in old_cfg["TEST"]:
            if isinstance(old_cfg["TEST"]["DET_MIN_TH_TO_BE_PEAK"], list):
                if len(old_cfg["TEST"]["DET_MIN_TH_TO_BE_PEAK"]) > 0:
                    old_cfg["TEST"]["DET_MIN_TH_TO_BE_PEAK"] = old_cfg["TEST"]["DET_MIN_TH_TO_BE_PEAK"][0]
                else:
                    del old_cfg["TEST"]["DET_MIN_TH_TO_BE_PEAK"]

        if "DET_TOLERANCE" in old_cfg["TEST"]:
            if isinstance(old_cfg["TEST"]["DET_TOLERANCE"], list):
                if len(old_cfg["TEST"]["DET_TOLERANCE"]) > 0:
                    old_cfg["TEST"]["DET_TOLERANCE"] = old_cfg["TEST"]["DET_TOLERANCE"][0]
                else:
                    del old_cfg["TEST"]["DET_TOLERANCE"]

    if "PROBLEM" in old_cfg:
        ndim = 3 if "NDIM" in old_cfg["PROBLEM"] and old_cfg["PROBLEM"]["NDIM"] == "3D" else 2
        if "DETECTION" in old_cfg["PROBLEM"]:
            if "CENTRAL_POINT_DILATION" in old_cfg["PROBLEM"]["DETECTION"]:
                if isinstance(old_cfg["PROBLEM"]["DETECTION"]["CENTRAL_POINT_DILATION"], int):
                    old_cfg["PROBLEM"]["DETECTION"]["CENTRAL_POINT_DILATION"] = [
                        old_cfg["PROBLEM"]["DETECTION"]["CENTRAL_POINT_DILATION"]
                    ]

        if "SUPER_RESOLUTION" in old_cfg["PROBLEM"]:
            if "UPSCALING" in old_cfg["PROBLEM"]["SUPER_RESOLUTION"]:
                if isinstance(old_cfg["PROBLEM"]["SUPER_RESOLUTION"]["UPSCALING"], int):
                    old_cfg["PROBLEM"]["SUPER_RESOLUTION"]["UPSCALING"] = (
                        old_cfg["PROBLEM"]["SUPER_RESOLUTION"]["UPSCALING"],
                    ) * ndim

        if "INSTANCE_SEG" in old_cfg["PROBLEM"]:
            if "DATA_CHANNELS" in old_cfg["PROBLEM"]["INSTANCE_SEG"] and isinstance(old_cfg["PROBLEM"]["INSTANCE_SEG"]["DATA_CHANNELS"], str):
                if "WATERSHED" not in old_cfg["PROBLEM"]["INSTANCE_SEG"]:
                    old_cfg["PROBLEM"]["INSTANCE_SEG"]["WATERSHED"] = {}

                new_old_channel_map = {
                    "B": "F",
                    "D": "Db",
                    "Dv2": "D",
                    "F": "HVZ",
                }
                old_cfg["PROBLEM"]["INSTANCE_SEG"]["DATA_CHANNELS"] = [x if x not in new_old_channel_map.keys() else new_old_channel_map[x] for x in old_cfg["PROBLEM"]["INSTANCE_SEG"]["DATA_CHANNELS"]]

                if "HVZ" in old_cfg["PROBLEM"]["INSTANCE_SEG"]["DATA_CHANNELS"]:
                    old_cfg["PROBLEM"]["INSTANCE_SEG"]["DATA_CHANNELS"].remove("HVZ")
                    if ndim == 2:
                        old_cfg["PROBLEM"]["INSTANCE_SEG"]["DATA_CHANNELS"].extend(["V", "H"])
                    else:
                        old_cfg["PROBLEM"]["INSTANCE_SEG"]["DATA_CHANNELS"].extend(["Z", "V", "H"])

            if "DISTANCE_CHANNEL_MASK" in old_cfg["PROBLEM"]["INSTANCE_SEG"]:
                if not old_cfg["PROBLEM"]["INSTANCE_SEG"]["DISTANCE_CHANNEL_MASK"]:
                    if "D" in old_cfg["PROBLEM"]["INSTANCE_SEG"]["DATA_CHANNELS"]:
                        old_cfg["PROBLEM"]["INSTANCE_SEG"]["DATA_CHANNELS_EXTRA_OPTS"] = [{"D": {"mask_values": False}}]
                del old_cfg["PROBLEM"]["INSTANCE_SEG"]["DISTANCE_CHANNEL_MASK"]

            # Reset values and fill with the thresholds set by the user
            manual_ths = False
            if "DATA_MW_TH_TYPE" in old_cfg["PROBLEM"]["INSTANCE_SEG"]:
                manual_ths = True if old_cfg["PROBLEM"]["INSTANCE_SEG"]["DATA_MW_TH_TYPE"] == "manual" else False
                del old_cfg["PROBLEM"]["INSTANCE_SEG"]["DATA_MW_TH_TYPE"]
                if manual_ths:
                    old_cfg["PROBLEM"]["INSTANCE_SEG"]["WATERSHED"]["SEED_CHANNELS_THRESH"] = []
                    old_cfg["PROBLEM"]["INSTANCE_SEG"]["WATERSHED"]["GROWTH_MASK_CHANNELS_THRESH"] = []

            if "DATA_MW_TH_BINARY_MASK" in old_cfg["PROBLEM"]["INSTANCE_SEG"]:
                if manual_ths:
                    if "SEED_CHANNELS" not in old_cfg["PROBLEM"]["INSTANCE_SEG"]["WATERSHED"]:
                        old_cfg["PROBLEM"]["INSTANCE_SEG"]["WATERSHED"]["SEED_CHANNELS"] = []
                    if "F" in old_cfg["PROBLEM"]["INSTANCE_SEG"]["DATA_CHANNELS"]:
                        old_cfg["PROBLEM"]["INSTANCE_SEG"]["WATERSHED"]["SEED_CHANNELS"].append("F")
                        old_cfg["PROBLEM"]["INSTANCE_SEG"]["WATERSHED"]["SEED_CHANNELS_THRESH"].append(old_cfg["PROBLEM"]["INSTANCE_SEG"]["DATA_MW_TH_BINARY_MASK"])
                del old_cfg["PROBLEM"]["INSTANCE_SEG"]["DATA_MW_TH_BINARY_MASK"]

            if "DATA_MW_TH_CONTOUR" in old_cfg["PROBLEM"]["INSTANCE_SEG"]:
                if manual_ths and "C" in old_cfg["PROBLEM"]["INSTANCE_SEG"]["DATA_CHANNELS"]:
                    old_cfg["PROBLEM"]["INSTANCE_SEG"]["WATERSHED"]["SEED_CHANNELS"].append("C")
                    old_cfg["PROBLEM"]["INSTANCE_SEG"]["WATERSHED"]["SEED_CHANNELS_THRESH"].append(old_cfg["PROBLEM"]["INSTANCE_SEG"]["DATA_MW_TH_CONTOUR"])
                del old_cfg["PROBLEM"]["INSTANCE_SEG"]["DATA_MW_TH_CONTOUR"]

            if "DATA_MW_TH_DISTANCE" in old_cfg["PROBLEM"]["INSTANCE_SEG"]:
                if manual_ths:
                    add_distance = False
                    if "Dc" in old_cfg["PROBLEM"]["INSTANCE_SEG"]["DATA_CHANNELS"]:
                        old_cfg["PROBLEM"]["INSTANCE_SEG"]["WATERSHED"]["SEED_CHANNELS"].append("Dc")
                        add_distance = True
                    elif "D" in old_cfg["PROBLEM"]["INSTANCE_SEG"]["DATA_CHANNELS"]:
                        old_cfg["PROBLEM"]["INSTANCE_SEG"]["WATERSHED"]["SEED_CHANNELS"].append("D")
                        add_distance = True
                    elif "Db" in old_cfg["PROBLEM"]["INSTANCE_SEG"]["DATA_CHANNELS"]:
                        old_cfg["PROBLEM"]["INSTANCE_SEG"]["WATERSHED"]["SEED_CHANNELS"].append("Db")
                        add_distance = True

                    if add_distance:
                        old_cfg["PROBLEM"]["INSTANCE_SEG"]["WATERSHED"]["SEED_CHANNELS_THRESH"].append(old_cfg["PROBLEM"]["INSTANCE_SEG"]["DATA_MW_TH_DISTANCE"])
                del old_cfg["PROBLEM"]["INSTANCE_SEG"]["DATA_MW_TH_DISTANCE"]

            if "DATA_MW_TH_POINTS" in old_cfg["PROBLEM"]["INSTANCE_SEG"]:
                if manual_ths and "P" in old_cfg["PROBLEM"]["INSTANCE_SEG"]["DATA_CHANNELS"]:
                    old_cfg["PROBLEM"]["INSTANCE_SEG"]["WATERSHED"]["SEED_CHANNELS"].append("P")
                    old_cfg["PROBLEM"]["INSTANCE_SEG"]["WATERSHED"]["SEED_CHANNELS_THRESH"].append(old_cfg["PROBLEM"]["INSTANCE_SEG"]["DATA_MW_TH_POINTS"])
                del old_cfg["PROBLEM"]["INSTANCE_SEG"]["DATA_MW_TH_POINTS"]

            if "DATA_MW_TH_FOREGROUND" in old_cfg["PROBLEM"]["INSTANCE_SEG"]:
                if manual_ths and "F" in old_cfg["PROBLEM"]["INSTANCE_SEG"]["DATA_CHANNELS"]:
                    if "GROWTH_MASK_CHANNELS" not in old_cfg["PROBLEM"]["INSTANCE_SEG"]["WATERSHED"]:
                        old_cfg["PROBLEM"]["INSTANCE_SEG"]["WATERSHED"]["GROWTH_MASK_CHANNELS"] = []
                        old_cfg["PROBLEM"]["INSTANCE_SEG"]["WATERSHED"]["GROWTH_MASK_CHANNELS_THRESH"] = []
                    old_cfg["PROBLEM"]["INSTANCE_SEG"]["WATERSHED"]["GROWTH_MASK_CHANNELS"].append("F")
                    old_cfg["PROBLEM"]["INSTANCE_SEG"]["WATERSHED"]["GROWTH_MASK_CHANNELS_THRESH"].append(old_cfg["PROBLEM"]["INSTANCE_SEG"]["DATA_MW_TH_FOREGROUND"])
                del old_cfg["PROBLEM"]["INSTANCE_SEG"]["DATA_MW_TH_FOREGROUND"]

            if "WATERSHED" not in old_cfg["PROBLEM"]["INSTANCE_SEG"]:
                old_cfg["PROBLEM"]["INSTANCE_SEG"]["WATERSHED"] = {}
            if "SEED_MORPH_SEQUENCE" in old_cfg["PROBLEM"]["INSTANCE_SEG"]:
                old_cfg["PROBLEM"]["INSTANCE_SEG"]["WATERSHED"]["SEED_MORPH_SEQUENCE"] = old_cfg["PROBLEM"]["INSTANCE_SEG"]["SEED_MORPH_SEQUENCE"]
                del old_cfg["PROBLEM"]["INSTANCE_SEG"]["SEED_MORPH_SEQUENCE"]
            if "SEED_MORPH_RADIUS" in old_cfg["PROBLEM"]["INSTANCE_SEG"]:
                old_cfg["PROBLEM"]["INSTANCE_SEG"]["WATERSHED"]["SEED_MORPH_RADIUS"] = old_cfg["PROBLEM"]["INSTANCE_SEG"]["SEED_MORPH_RADIUS"]
                del old_cfg["PROBLEM"]["INSTANCE_SEG"]["SEED_MORPH_RADIUS"]
            if "ERODE_AND_DILATE_GROWTH_MASK" in old_cfg["PROBLEM"]["INSTANCE_SEG"]:
                old_cfg["PROBLEM"]["INSTANCE_SEG"]["WATERSHED"]["ERODE_AND_DILATE_GROWTH_MASK"] = old_cfg["PROBLEM"]["INSTANCE_SEG"]["ERODE_AND_DILATE_GROWTH_MASK"]
                del old_cfg["PROBLEM"]["INSTANCE_SEG"]["ERODE_AND_DILATE_GROWTH_MASK"]
            if "FORE_EROSION_RADIUS" in old_cfg["PROBLEM"]["INSTANCE_SEG"]:
                old_cfg["PROBLEM"]["INSTANCE_SEG"]["WATERSHED"]["FORE_EROSION_RADIUS"] = old_cfg["PROBLEM"]["INSTANCE_SEG"]["FORE_EROSION_RADIUS"]
                del old_cfg["PROBLEM"]["INSTANCE_SEG"]["FORE_EROSION_RADIUS"]
            if "FORE_DILATION_RADIUS" in old_cfg["PROBLEM"]["INSTANCE_SEG"]:
                old_cfg["PROBLEM"]["INSTANCE_SEG"]["WATERSHED"]["FORE_DILATION_RADIUS"] = old_cfg["PROBLEM"]["INSTANCE_SEG"]["FORE_DILATION_RADIUS"]
                del old_cfg["PROBLEM"]["INSTANCE_SEG"]["FORE_DILATION_RADIUS"]
            if "DATA_CHECK_MW" in old_cfg["PROBLEM"]["INSTANCE_SEG"]:
                old_cfg["PROBLEM"]["INSTANCE_SEG"]["WATERSHED"]["DATA_CHECK_MW"] = old_cfg["PROBLEM"]["INSTANCE_SEG"]["DATA_CHECK_MW"]
                del old_cfg["PROBLEM"]["INSTANCE_SEG"]["DATA_CHECK_MW"]
            if "DATA_REMOVE_BEFORE_MW" in old_cfg["PROBLEM"]["INSTANCE_SEG"]:
                old_cfg["PROBLEM"]["INSTANCE_SEG"]["WATERSHED"]["DATA_REMOVE_BEFORE_MW"] = old_cfg["PROBLEM"]["INSTANCE_SEG"]["DATA_REMOVE_BEFORE_MW"]
                del old_cfg["PROBLEM"]["INSTANCE_SEG"]["DATA_REMOVE_BEFORE_MW"]
            if "DATA_REMOVE_SMALL_OBJ_BEFORE" in old_cfg["PROBLEM"]["INSTANCE_SEG"]:
                old_cfg["PROBLEM"]["INSTANCE_SEG"]["WATERSHED"]["DATA_REMOVE_SMALL_OBJ_BEFORE"] = old_cfg["PROBLEM"]["INSTANCE_SEG"]["DATA_REMOVE_SMALL_OBJ_BEFORE"]
                del old_cfg["PROBLEM"]["INSTANCE_SEG"]["DATA_REMOVE_SMALL_OBJ_BEFORE"]
            if "WATERSHED_BY_2D_SLICES" in old_cfg["PROBLEM"]["INSTANCE_SEG"]:
                old_cfg["PROBLEM"]["INSTANCE_SEG"]["WATERSHED"]["BY_2D_SLICES"] = old_cfg["PROBLEM"]["INSTANCE_SEG"]["WATERSHED_BY_2D_SLICES"]
                del old_cfg["PROBLEM"]["INSTANCE_SEG"]["WATERSHED_BY_2D_SLICES"]

            if "SYNAPSES" in old_cfg["PROBLEM"]["INSTANCE_SEG"]:
                if "NORMALIZE_DISTANCES" in old_cfg["PROBLEM"]["INSTANCE_SEG"]["SYNAPSES"]:
                    del old_cfg["PROBLEM"]["INSTANCE_SEG"]["SYNAPSES"]["NORMALIZE_DISTANCES"]
                if "POSTSITE_DILATION_DISTANCE_CHANNELS" in old_cfg["PROBLEM"]["INSTANCE_SEG"]["SYNAPSES"]:
                    del old_cfg["PROBLEM"]["INSTANCE_SEG"]["SYNAPSES"]["POSTSITE_DILATION_DISTANCE_CHANNELS"]
                if "POSTSITE_DILATION" in old_cfg["PROBLEM"]["INSTANCE_SEG"]["SYNAPSES"]:
                    del old_cfg["PROBLEM"]["INSTANCE_SEG"]["SYNAPSES"]["POSTSITE_DILATION"]

    if "DATA" in old_cfg:
        if "EXTRACT_RANDOM_PATCH" in old_cfg["DATA"]:
            old_cfg["DATA"]["TRAIN"]["EXTRACT_RANDOM_PATCH"] = old_cfg["DATA"]["EXTRACT_RANDOM_PATCH"]
            del old_cfg["DATA"]["EXTRACT_RANDOM_PATCH"]
        if "PROBABILITY_MAP" in old_cfg["DATA"]:
            old_cfg["DATA"]["TRAIN"]["PROBABILITY_MAP"] = old_cfg["DATA"]["PROBABILITY_MAP"]
            del old_cfg["DATA"]["PROBABILITY_MAP"]
        if "W_FOREGROUND" in old_cfg["DATA"]:
            old_cfg["DATA"]["TRAIN"]["W_FOREGROUND"] = old_cfg["DATA"]["W_FOREGROUND"]
            del old_cfg["DATA"]["W_FOREGROUND"]
        if "W_BACKGROUND" in old_cfg["DATA"]:
            old_cfg["DATA"]["TRAIN"]["W_BACKGROUND"] = old_cfg["DATA"]["W_BACKGROUND"]
            del old_cfg["DATA"]["W_BACKGROUND"]
        # DATA.TRAIN.EXTRACT_RANDOM_PATCH became DATA.TRAIN.PATCH_SAMPLING ("tiles" / "random")
        if "TRAIN" in old_cfg["DATA"] and "EXTRACT_RANDOM_PATCH" in old_cfg["DATA"]["TRAIN"]:
            random_patch = old_cfg["DATA"]["TRAIN"].pop("EXTRACT_RANDOM_PATCH")
            if "PATCH_SAMPLING" not in old_cfg["DATA"]["TRAIN"]:
                old_cfg["DATA"]["TRAIN"]["PATCH_SAMPLING"] = "random" if random_patch else "tiles"
        if "TRAIN" in old_cfg["DATA"]:
            if "MINIMUM_FOREGROUND_PER" in old_cfg["DATA"]["TRAIN"]:
                min_fore = old_cfg["DATA"]["TRAIN"]["MINIMUM_FOREGROUND_PER"]
                del old_cfg["DATA"]["TRAIN"]["MINIMUM_FOREGROUND_PER"]
                if min_fore != -1:
                    old_cfg["DATA"]["TRAIN"]["FILTER_SAMPLES"] = {}
                    old_cfg["DATA"]["TRAIN"]["FILTER_SAMPLES"]["PROPS"] = [["foreground"]]
                    old_cfg["DATA"]["TRAIN"]["FILTER_SAMPLES"]["VALUES"] = [[min_fore]]
                    old_cfg["DATA"]["TRAIN"]["FILTER_SAMPLES"]["SIGNS"] = [["lt"]]
        if "VAL" in old_cfg["DATA"]:
            if "BINARY_MASKS" in old_cfg["DATA"]["VAL"]:
                del old_cfg["DATA"]["VAL"]["BINARY_MASKS"]
        if "TEST" in old_cfg["DATA"]:
            if "ARGMAX_TO_OUTPUT" in old_cfg["DATA"]["TEST"]:
                del old_cfg["DATA"]["TEST"]["ARGMAX_TO_OUTPUT"]
            if "BINARY_MASKS" in old_cfg["DATA"]["TEST"]:
                bin_masks = old_cfg["DATA"]["TEST"]["BINARY_MASKS"]
                del old_cfg["DATA"]["TEST"]["BINARY_MASKS"]
                apply_mask = old_cfg.get("TEST", {}).get("POST_PROCESSING", {}).get("APPLY_MASK", False)
                if apply_mask:
                    old_cfg["DATA"]["TEST"].setdefault("ROI_MASK", {})
                    old_cfg["DATA"]["TEST"]["ROI_MASK"]["PATH"] = bin_masks
        if "NORMALIZATION" in old_cfg["DATA"]:
            if "PERC_CLIP" in old_cfg["DATA"]["NORMALIZATION"]:
                val = old_cfg["DATA"]["NORMALIZATION"]["PERC_CLIP"]
                if isinstance(val, bool):
                    del old_cfg["DATA"]["NORMALIZATION"]["PERC_CLIP"]
                    old_cfg["DATA"]["NORMALIZATION"]["PERC_CLIP"] = {}
                    old_cfg["DATA"]["NORMALIZATION"]["PERC_CLIP"]["ENABLE"] = val
                    if "PERC_LOWER" in old_cfg["DATA"]["NORMALIZATION"]:
                        old_cfg["DATA"]["NORMALIZATION"]["PERC_CLIP"]["LOWER_PERC"] = old_cfg["DATA"]["NORMALIZATION"][
                            "PERC_LOWER"
                        ]
                        del old_cfg["DATA"]["NORMALIZATION"]["PERC_LOWER"]
                    if "PERC_UPPER" in old_cfg["DATA"]["NORMALIZATION"]:
                        old_cfg["DATA"]["NORMALIZATION"]["PERC_CLIP"]["UPPER_PERC"] = old_cfg["DATA"]["NORMALIZATION"][
                            "PERC_UPPER"
                        ]
                        del old_cfg["DATA"]["NORMALIZATION"]["PERC_UPPER"]

            # These were single values; now they are lists (one value, or one per channel). The wizard passes them
            # as tuples, and configurations it wrote before handling that have them nested ([[-1.0]])
            for group, key in [
                ("PERC_CLIP", "LOWER_VALUE"),
                ("PERC_CLIP", "UPPER_VALUE"),
                ("ZERO_MEAN_UNIT_VAR", "MEAN_VAL"),
                ("ZERO_MEAN_UNIT_VAR", "STD_VAL"),
            ]:
                node = old_cfg["DATA"]["NORMALIZATION"].get(group)
                if not isinstance(node, dict) or key not in node:
                    continue
                val = node[key]
                if not isinstance(val, (list, tuple)):
                    val = [val]
                if len(val) == 1 and isinstance(val[0], (list, tuple)):
                    val = val[0]
                node[key] = list(val)
            if "MEASURE_BY" in old_cfg["DATA"]["NORMALIZATION"]:
                del old_cfg["DATA"]["NORMALIZATION"]["MEASURE_BY"]

            if "TYPE" in old_cfg["DATA"]["NORMALIZATION"] and old_cfg["DATA"]["NORMALIZATION"]["TYPE"] == "custom":
                old_cfg["DATA"]["NORMALIZATION"]["TYPE"] = "zero_mean_unit_variance"
                if "CUSTOM_MEAN" in old_cfg["DATA"]["NORMALIZATION"]:
                    old_cfg["DATA"]["NORMALIZATION"]["ZERO_MEAN_UNIT_VAR"] = {}
                    mean = old_cfg["DATA"]["NORMALIZATION"]["CUSTOM_MEAN"]
                    old_cfg["DATA"]["NORMALIZATION"]["ZERO_MEAN_UNIT_VAR"]["MEAN_VAL"] = [mean]
                    del old_cfg["DATA"]["NORMALIZATION"]["CUSTOM_MEAN"]
                if "CUSTOM_STD" in old_cfg["DATA"]["NORMALIZATION"]:
                    if "ZERO_MEAN_UNIT_VAR" not in old_cfg["DATA"]["NORMALIZATION"]:
                        old_cfg["DATA"]["NORMALIZATION"]["ZERO_MEAN_UNIT_VAR"] = {}
                    std = old_cfg["DATA"]["NORMALIZATION"]["CUSTOM_STD"]
                    old_cfg["DATA"]["NORMALIZATION"]["ZERO_MEAN_UNIT_VAR"]["STD_VAL"] = [std]
                    del old_cfg["DATA"]["NORMALIZATION"]["CUSTOM_STD"]
                if "CUSTOM_MODE" in old_cfg["DATA"]["NORMALIZATION"]:
                    del old_cfg["DATA"]["NORMALIZATION"]["CUSTOM_MODE"]
                if "APPLICATION_MODE" in old_cfg["DATA"]["NORMALIZATION"]:
                    del old_cfg["DATA"]["NORMALIZATION"]["APPLICATION_MODE"]

    # CELLPOSE.SCALE_RANGE and AUGMENTOR.RANDOM_RESIZED_CROP were replaced by AUGMENTOR.ZOOM
    inst = old_cfg.get("PROBLEM", {}).get("INSTANCE_SEG", {})
    cellpose = inst.get("CELLPOSE", {})
    if "SCALE_RANGE" in cellpose:
        scale_range = float(cellpose.pop("SCALE_RANGE"))
        extra = (inst.get("DATA_CHANNELS_EXTRA_OPTS") or [{}])[0] or {}
        omnipose = any((extra.get(c) or {}).get("gradient_type") == "omnipose" for c in ("Gv", "Gh", "Gz"))
        flows = any(c in inst.get("DATA_CHANNELS", []) for c in ("Gv", "Gh", "Gz"))
        if scale_range > 0 and flows and not omnipose and float(cellpose.get("DIAM_MEAN", 30.0)) > 0:
            old_cfg.setdefault("AUGMENTOR", {}).update(
                {"ZOOM": True, "ZOOM_RANGE": (1 - scale_range / 2, 1 + scale_range / 2), "ZOOM_PROB": 1.0}
            )
    aug = old_cfg.get("AUGMENTOR", {})
    rrc_range = aug.pop("RANDOM_RESIZED_CROP_SCALE_RANGE", (0.7, 0.95))
    rrc_prob = aug.pop("RANDOM_RESIZED_CROP_PROB", 0.5)
    if aug.pop("RANDOM_RESIZED_CROP", False):
        aug.update({"ZOOM": True, "ZOOM_REFERENCE": "image", "ZOOM_RANGE": rrc_range, "ZOOM_PROB": rrc_prob})

    if "AUGMENTOR" in old_cfg:
        if "DA_PROB" in old_cfg["AUGMENTOR"]:
            # The single global AUGMENTOR.DA_PROB was replaced by a per-augmentation probability.
            # Carry its value over to every individual *_PROB not already set so the augmentation
            # behaviour of old configs is preserved, then drop the now-removed DA_PROB key.
            da_prob = old_cfg["AUGMENTOR"]["DA_PROB"]
            for prob_key in [
                "ZOOM_PROB", "RANDOM_ROT_PROB", "ROT90_PROB", "SHEAR_PROB", "SHIFT_PROB", "VFLIP_PROB",
                "HFLIP_PROB", "ZFLIP_PROB", "ELASTIC_PROB", "G_BLUR_PROB", "MEDIAN_BLUR_PROB",
                "MOTION_BLUR_PROB", "GAMMA_CONTRAST_PROB", "BRIGHTNESS_PROB", "CONTRAST_PROB",
                "DROPOUT_PROB", "CUTOUT_PROB", "CUTBLUR_PROB", "CUTMIX_PROB", "CUTNOISE_PROB",
                "MISALIGNMENT_PROB", "MISSING_SECTIONS_PROB", "GRAYSCALE_PROB", "CHANNEL_SHUFFLE_PROB",
                "GRIDMASK_PROB", "GAUSSIAN_NOISE_PROB", "POISSON_NOISE_PROB", "SALT_PROB", "PEPPER_PROB",
                "SALT_AND_PEPPER_PROB",
            ]:
                old_cfg["AUGMENTOR"].setdefault(prob_key, da_prob)
            del old_cfg["AUGMENTOR"]["DA_PROB"]
        if "BRIGHTNESS_EM" in old_cfg["AUGMENTOR"]:
            del old_cfg["AUGMENTOR"]["BRIGHTNESS_EM"]
        if "BRIGHTNESS_EM_FACTOR" in old_cfg["AUGMENTOR"]:
            del old_cfg["AUGMENTOR"]["BRIGHTNESS_EM_FACTOR"]
        if "BRIGHTNESS_EM_MODE" in old_cfg["AUGMENTOR"]:
            del old_cfg["AUGMENTOR"]["BRIGHTNESS_EM_MODE"]
        if "CONTRAST_EM" in old_cfg["AUGMENTOR"]:
            del old_cfg["AUGMENTOR"]["CONTRAST_EM"]
        if "CONTRAST_EM_FACTOR" in old_cfg["AUGMENTOR"]:
            del old_cfg["AUGMENTOR"]["CONTRAST_EM_FACTOR"]
        if "CONTRAST_EM_MODE" in old_cfg["AUGMENTOR"]:
            del old_cfg["AUGMENTOR"]["CONTRAST_EM_MODE"]
        if "AFFINE_MODE" in old_cfg["AUGMENTOR"] and old_cfg["AUGMENTOR"]["AFFINE_MODE"] not in ['constant', 'reflect', 'wrap', 'symmetric']:
            del old_cfg["AUGMENTOR"]["AFFINE_MODE"]
        if "BRIGHTNESS_MODE" in old_cfg["AUGMENTOR"]:
            del old_cfg["AUGMENTOR"]["BRIGHTNESS_MODE"]
        if "CONTRAST_MODE" in old_cfg["AUGMENTOR"]:
            del old_cfg["AUGMENTOR"]["CONTRAST_MODE"]

    if "LOSS" in old_cfg and "CLASS_REBALANCE" in old_cfg["LOSS"]:
        if isinstance(old_cfg["LOSS"]["CLASS_REBALANCE"], bool):
            val = bool(old_cfg["LOSS"]["CLASS_REBALANCE"])
            old_cfg["LOSS"]["CLASS_REBALANCE"] = "none"
            if workflow == "INSTANCE_SEG":
                old_cfg["PROBLEM"]["INSTANCE_SEG"]["CLASS_REBALANCE_WITHIN_CHANNELS"] = val
            elif workflow == "DETECTION":
                old_cfg["PROBLEM"]["DETECTION"]["CLASS_REBALANCE_WITHIN_CHANNELS"] = val
            elif workflow == "SEMANTIC_SEG":
                cls_weights = old_cfg.get("LOSS", {}).get("CLASS_WEIGHTS", [])
                if cls_weights != []:
                    old_cfg["LOSS"]["CLASS_REBALANCE"] = "manual"

    if "TEST" in old_cfg and "BY_CHUNKS" in old_cfg["TEST"]:
        if "FORMAT" in old_cfg["TEST"]["BY_CHUNKS"]:
            del old_cfg["TEST"]["BY_CHUNKS"]["FORMAT"]
        if "WORKFLOW_PROCESS" in old_cfg["TEST"]["BY_CHUNKS"]:
            if "INSTANCE_SEG_HALO" in old_cfg["TEST"]["BY_CHUNKS"]["WORKFLOW_PROCESS"]:
                del old_cfg["TEST"]["BY_CHUNKS"]["WORKFLOW_PROCESS"]["INSTANCE_SEG_HALO"]

    if "TEST" in old_cfg and "POST_PROCESSING" in old_cfg["TEST"] and "APPLY_MASK" in old_cfg["TEST"]["POST_PROCESSING"]:
        apply_mask = old_cfg["TEST"]["POST_PROCESSING"]["APPLY_MASK"]
        del old_cfg["TEST"]["POST_PROCESSING"]["APPLY_MASK"]
        if apply_mask:
            old_cfg.setdefault("DATA", {}).setdefault("TEST", {}).setdefault("ROI_MASK", {})["ENABLE"] = True

    if "MODEL" in old_cfg:
        load_checkpoint = True if "LOAD_CHECKPOINT" in old_cfg["MODEL"] and old_cfg["MODEL"]["LOAD_CHECKPOINT"] else False
        if "LOAD_MODEL_FROM_CHECKPOINT" in old_cfg["MODEL"]:
            if old_cfg["MODEL"]["LOAD_MODEL_FROM_CHECKPOINT"] and load_checkpoint:
                old_cfg["MODEL"]["ITEMS_TO_LOAD_FROM_CHECKPOINT"] = ["weights", "norm", "model_arch", "patch_size"]
            del old_cfg["MODEL"]["LOAD_MODEL_FROM_CHECKPOINT"]
        if "LOAD_CHECKPOINT_ONLY_WEIGHTS" in old_cfg["MODEL"]:
            if old_cfg["MODEL"]["LOAD_CHECKPOINT_ONLY_WEIGHTS"]:
                old_cfg["MODEL"]["ITEMS_TO_LOAD_FROM_CHECKPOINT"] = ["weights"]
            del old_cfg["MODEL"]["LOAD_CHECKPOINT_ONLY_WEIGHTS"]
        if "BATCH_NORMALIZATION" in old_cfg["MODEL"]:
            if old_cfg["MODEL"]["BATCH_NORMALIZATION"]:
                old_cfg["MODEL"]["NORMALIZATION"] = "bn"
            del old_cfg["MODEL"]["BATCH_NORMALIZATION"]
        if "CONVNEXT_LAYERS" in old_cfg["MODEL"]:
            old_cfg["MODEL"]["CONV_LAYERS"] = old_cfg["MODEL"]["CONVNEXT_LAYERS"]
            del old_cfg["MODEL"]["CONVNEXT_LAYERS"]
        if "UNETR_DEC_ACTIVATION" in old_cfg["MODEL"]:
            # 'MODEL.UNETR_DEC_ACTIVATION' existed until v3.7.0 and only applied to UNETR (the rest of the
            # models used 'MODEL.ACTIVATION'), so only in that case it replaces 'MODEL.ACTIVATION'
            arch = str(old_cfg["MODEL"].get("ARCHITECTURE", "unet")).lower()
            if arch == "unetr":
                old_cfg["MODEL"]["ACTIVATION"] = old_cfg["MODEL"]["UNETR_DEC_ACTIVATION"]
            del old_cfg["MODEL"]["UNETR_DEC_ACTIVATION"]

            # Before v3.7.0 these models ignored 'MODEL.LARGER_IO' and 'MODEL.ISOTROPY'
            if arch in ["unet", "attention_unet", "resunet++"]:
                if "LARGER_IO" in old_cfg["MODEL"]:
                    old_cfg["MODEL"]["LARGER_IO"] = False
                if "ISOTROPY" in old_cfg["MODEL"]:
                    old_cfg["MODEL"]["ISOTROPY"] = [True] * len(old_cfg["MODEL"]["ISOTROPY"])
        if "UNETR_DEC_KERNEL_SIZE" in old_cfg["MODEL"]:
            old_cfg["MODEL"]["KERNEL_SIZE"] = old_cfg["MODEL"]["UNETR_DEC_KERNEL_SIZE"]
            del old_cfg["MODEL"]["UNETR_DEC_KERNEL_SIZE"]
        if "N_CLASSES" in old_cfg["MODEL"]:
            if "DATA" not in old_cfg:
                old_cfg["DATA"] = {}
            old_cfg["DATA"]["N_CLASSES"] = old_cfg["MODEL"]["N_CLASSES"]
            del old_cfg["MODEL"]["N_CLASSES"]

        if "BMZ" in old_cfg["MODEL"]:
            if "SOURCE_MODEL_DOI" in old_cfg["MODEL"]["BMZ"]:
                model = old_cfg["MODEL"]["BMZ"]["SOURCE_MODEL_DOI"]
                del old_cfg["MODEL"]["BMZ"]["SOURCE_MODEL_DOI"]
                old_cfg["MODEL"]["BMZ"]["SOURCE_MODEL_ID"] = model
            if "EXPORT_MODEL" in old_cfg["MODEL"]["BMZ"]:
                old_cfg["MODEL"]["BMZ"]["EXPORT"] = {}
                try:
                    enabled = old_cfg["MODEL"]["BMZ"]["EXPORT_MODEL"]["ENABLE"]
                except:
                    enabled = False
                old_cfg["MODEL"]["BMZ"]["EXPORT"]["ENABLED"] = enabled
                try:
                    model_name = old_cfg["MODEL"]["BMZ"]["EXPORT_MODEL"]["NAME"]
                except:
                    model_name = ""
                old_cfg["MODEL"]["BMZ"]["EXPORT"]["MODEL_NAME"] = model_name
                try:
                    description = old_cfg["MODEL"]["BMZ"]["EXPORT_MODEL"]["DESCRIPTION"]
                except:
                    description = ""
                old_cfg["MODEL"]["BMZ"]["EXPORT"]["DESCRIPTION"] = description
                try:
                    authors = old_cfg["MODEL"]["BMZ"]["EXPORT_MODEL"]["AUTHORS"]
                except:
                    authors = []
                old_cfg["MODEL"]["BMZ"]["EXPORT"]["AUTHORS"] = authors
                try:
                    license = old_cfg["MODEL"]["BMZ"]["EXPORT_MODEL"]["LICENSE"]
                except:
                    license = "CC-BY-4.0"
                old_cfg["MODEL"]["BMZ"]["EXPORT"]["LICENSE"] = license
                try:
                    doc = old_cfg["MODEL"]["BMZ"]["EXPORT_MODEL"]["DOCUMENTATION"]
                except:
                    doc = ""
                old_cfg["MODEL"]["BMZ"]["EXPORT"]["DOCUMENTATION"] = doc
                try:
                    tags = old_cfg["MODEL"]["BMZ"]["EXPORT_MODEL"]["TAGS"]
                except:
                    tags = []
                old_cfg["MODEL"]["BMZ"]["EXPORT"]["TAGS"] = tags
                try:
                    cite = old_cfg["MODEL"]["BMZ"]["EXPORT_MODEL"]["CITE"]
                except:
                    cite = []
                old_cfg["MODEL"]["BMZ"]["EXPORT"]["CITE"] = cite
                del old_cfg["MODEL"]["BMZ"]["EXPORT_MODEL"]

            if "EXPORT" in old_cfg["MODEL"]["BMZ"]:
                dataset_info_keys = []
                if "DATASET_INFO" in old_cfg["MODEL"]["BMZ"]["EXPORT"]:
                    if isinstance(old_cfg["MODEL"]["BMZ"]["EXPORT"]["DATASET_INFO"], list) and len(old_cfg["MODEL"]["BMZ"]["EXPORT"]["DATASET_INFO"]) > 0:
                        dataset_info_keys = list(old_cfg["MODEL"]["BMZ"]["EXPORT"]["DATASET_INFO"][0].keys())
                    else:
                        old_cfg["MODEL"]["BMZ"]["EXPORT"]["DATASET_INFO"] = [{}]    
                else:
                    old_cfg["MODEL"]["BMZ"]["EXPORT"]["DATASET_INFO"] = [{}]

                # Fill dataset info with necessary keys
                for key in ["name", "doi", "image_modality", "dataset_id"]:
                    if key not in dataset_info_keys:
                        old_cfg["MODEL"]["BMZ"]["EXPORT"]["DATASET_INFO"][0][key] = f'{key}_not_specified'   
        
        if "LAST_ACTIVATION" in old_cfg["MODEL"]:
            del old_cfg["MODEL"]["LAST_ACTIVATION"]

        if "HRNET_64" in old_cfg["MODEL"]:
            old_cfg["MODEL"]["HRNET"] = old_cfg["MODEL"].pop("HRNET_64")
        elif "HRNET_48" in old_cfg["MODEL"]:
            old_cfg["MODEL"]["HRNET"] = old_cfg["MODEL"].pop("HRNET_48")
        elif "HRNET_32" in old_cfg["MODEL"]:
            old_cfg["MODEL"]["HRNET"] = old_cfg["MODEL"].pop("HRNET_32")
        elif "HRNET_18" in old_cfg["MODEL"]:
            old_cfg["MODEL"]["HRNET"] = old_cfg["MODEL"].pop("HRNET_18")

        # 'ARCHITECTURE' may not be present in the old configuration, as it is not a mandatory field
        architecture = old_cfg["MODEL"].get("ARCHITECTURE", "")
        if not isinstance(architecture, str):
            architecture = ""
        if 'hrnet' in architecture.lower() or "HRNET" in old_cfg["MODEL"]:
            if "HRNET" not in old_cfg["MODEL"]:
                old_cfg["MODEL"]["HRNET"] = {}
            hrnet_block = old_cfg["MODEL"]["HRNET"]
            if "STAGE1" in hrnet_block:
                del hrnet_block["STAGE1"]

            variant_str = None
            # 1. Migrate CUSTOM boolean to VARIANT string
            if "CUSTOM" in hrnet_block:
                is_custom = hrnet_block.pop("CUSTOM")
                if is_custom:
                    variant_str = "custom"
            if 'hrnet' in architecture.lower():
                # Extract base channels dynamically (e.g., 'hrnet32' -> 32)
                match = re.search(r'\d+', architecture)
                if match and variant_str != "custom":
                    variant_str = "W" + str(int(match.group()))
                old_cfg["MODEL"]["ARCHITECTURE"] = "hrnet"
                
            # Fallback if variant wasn't explicitly captured from old keys
            if variant_str is None:
                variant_str = hrnet_block.get("VARIANT", "W18")
            
            hrnet_block["VARIANT"] = str(variant_str)
            # 2. Extract nested stages into the new dynamic flat lists
            if "STAGE2" in hrnet_block:
                num_stages = 0
                num_modules = []
                num_branches = []
                num_blocks = []
                num_channels = []
                
                for stage_idx in [2, 3, 4, 5]: # Checking up to STAGE5 just in case
                    stage_key = f"STAGE{stage_idx}"
                    if stage_key in hrnet_block:
                        num_stages += 1
                        stage_cfg = hrnet_block.pop(stage_key)
                        num_modules.append(stage_cfg.get("NUM_MODULES", 1))
                        num_branches.append(stage_cfg.get("NUM_BRANCHES", stage_idx))
                        num_blocks.append(stage_cfg.get("NUM_BLOCKS", [4] * stage_idx))
                        num_channels.append(stage_cfg.get("NUM_CHANNELS", [18 * (2**i) for i in range(stage_idx)]))
                
                if num_stages > 0:
                    hrnet_block["NUM_STAGES"] = num_stages
                    hrnet_block["NUM_MODULES"] = num_modules
                    hrnet_block["NUM_BRANCHES"] = num_branches
                    hrnet_block["NUM_BLOCKS"] = num_blocks
                    hrnet_block["NUM_CHANNELS"] = num_channels
            
            # 3. Migrate Z_DOWN from bool to list and initialize YX_DOWN
            n_stages = hrnet_block.get("NUM_STAGES", 3)
            
            if "Z_DOWN" in hrnet_block:
                z_down_val = hrnet_block["Z_DOWN"]
                if isinstance(z_down_val, bool):
                    hrnet_block["Z_DOWN"] = [2 if z_down_val else 1] * n_stages

    try:
        del old_cfg["PATHS"]["RESULT_DIR"]["BMZ_BUILD"]
    except:
        pass

    if "PATHS" in old_cfg:
        if "MEAN_INFO_FILE" in old_cfg["PATHS"]:
            del old_cfg["PATHS"]["MEAN_INFO_FILE"]
        if "STD_INFO_FILE" in old_cfg["PATHS"]:
            del old_cfg["PATHS"]["STD_INFO_FILE"]
        if "LWR_X_FILE" in old_cfg["PATHS"]:
            del old_cfg["PATHS"]["LWR_X_FILE"]
        if "UPR_X_FILE" in old_cfg["PATHS"]:
            del old_cfg["PATHS"]["UPR_X_FILE"]
        if "LWR_Y_FILE" in old_cfg["PATHS"]:
            del old_cfg["PATHS"]["LWR_Y_FILE"]
        if "UPR_Y_FILE" in old_cfg["PATHS"]:
            del old_cfg["PATHS"]["UPR_Y_FILE"]

    _convert_old_loss_type_to_list(old_cfg)

    return old_cfg


def _convert_old_loss_type_to_list(old_cfg: dict) -> None:
    """
    Convert a pre-list-format ``LOSS.TYPE`` (a single combo string, e.g. ``"W_MAE_SSIM"`` or
    ``"CYCLEGAN"``) into the current list format (``LOSS.TYPE`` a list of individually-weighted
    loss names, ``LOSS.WEIGHTS`` the matching list of weights). No-op if ``LOSS.TYPE`` is absent,
    empty, or already a list. Mutates ``old_cfg`` in place.

    Parameters
    ----------
    old_cfg : dict
        Raw (pre-merge) configuration dict.
    """
    loss_cfg = old_cfg.get("LOSS")
    if not isinstance(loss_cfg, dict):
        return
    old_type = loss_cfg.get("TYPE")
    if not isinstance(old_type, str) or old_type == "":
        return

    old_weights = list(loss_cfg.get("WEIGHTS", []))
    cyclegan_cfg = loss_cfg.get("CYCLEGAN", {})

    def cyclegan_to_list():
        # Converts old LOSS.CYCLEGAN.LAMBDA_*/DELTA_MSE/ALPHA_PERCEPTUAL/GAMMA_SSIM/GAN_TYPE into
        # LOSS.TYPE/LOSS.WEIGHTS. LOSS.CYCLEGAN -> LOSS.GAN, keeping only R1_GAMMA/ADAPTIVE_GAN_WEIGHT.
        defaults = {
            "LAMBDA_GAN": 1.0, "LAMBDA_RECON": 10.0, "LAMBDA_CHARB": 0.0, "DELTA_MSE": 0.0,
            "ALPHA_PERCEPTUAL": 0.0, "LAMBDA_LPIPS": 0.0, "GAMMA_SSIM": 1.0, "LAMBDA_LAP": 0.0,
            "LAMBDA_EDGE": 0.0, "LAMBDA_FFT": 0.0, "LAMBDA_RFFT": 0.0,
        }
        vals = {k: cyclegan_cfg.get(k, v) for k, v in defaults.items()}
        vals["LAMBDA_LAP"] += vals.pop("LAMBDA_EDGE")  # same computation, single "LAPLACIAN" name
        gan_name = str(cyclegan_cfg.get("GAN_TYPE", "bce")).upper()
        name_by_key = {
            "LAMBDA_RECON": "MAE", "LAMBDA_CHARB": "CHARBONNIER", "DELTA_MSE": "MSE",
            "ALPHA_PERCEPTUAL": "VGG", "LAMBDA_LPIPS": "LPIPS", "GAMMA_SSIM": "SSIM",
            "LAMBDA_LAP": "LAPLACIAN", "LAMBDA_FFT": "FFT",
            "LAMBDA_RFFT": "RFFT", "LAMBDA_GAN": gan_name,
        }
        names, weights = [], []
        for key, name in name_by_key.items():
            if vals[key] != 0:
                names.append(name)
                weights.append(vals[key])
        for key in list(defaults) + ["GAN_TYPE"]:
            cyclegan_cfg.pop(key, None)
        loss_cfg.pop("CYCLEGAN", None)
        loss_cfg["GAN"] = cyclegan_cfg
        return names, weights

    new_names, new_weights = None, None
    if old_type == "CYCLEGAN":
        new_names, new_weights = cyclegan_to_list()
    elif old_type == "W_CE_DICE":
        w = (old_weights + [1.0, 1.0])[:2]
        new_names, new_weights = ["DICE", "CE"], w
    elif old_type == "W_MAE_SSIM":
        w = (old_weights + [1.0, 1.0])[:2]
        new_names, new_weights = ["MAE", "SSIM"], w
    elif old_type == "W_MSE_SSIM":
        w = (old_weights + [1.0, 1.0])[:2]
        new_names, new_weights = ["MSE", "SSIM"], w
    else:
        # A single bare name ("CE", "DICE", "MAE", "MSE", "SSIM") -- unambiguous either way.
        new_names, new_weights = [old_type], [1.0]

    loss_cfg["TYPE"] = new_names
    loss_cfg["WEIGHTS"] = new_weights

def diff_between_configs(old_dict: Dict | Config, new_dict: Dict | Config, path: str=""):
    """
    Print differences between two given configurations.

    Parameters
    ----------
    old_dict : Config or Dict
        First dictionary to compare against ``new_dict``.

    new_dict : Config or Dict
        Second dictionary to compare against ``old_dict``.

    path : str
        Path to record the variables. As this function is recursive this will be used 
        automatically to complete the path of the variables.
    """
    if isinstance(old_dict, Config):
        old_dict = old_dict.to_dict()
    if isinstance(new_dict, Config):
        new_dict = new_dict.to_dict()

    for k in old_dict:
        if k not in new_dict:
            print("'" + path + "." + str(k) + "' removed")
    for k in new_dict:
        if k not in old_dict:
            print("'" + path + "." + str(k) + "' added")
        if k in new_dict and k in old_dict and new_dict[k] != old_dict[k]:
            if type(new_dict[k]) not in (dict, list, CN):
                print("'" + path + "." + str(k) + "' changed from '" + str(old_dict[k]) + "' to '" + str(new_dict[k]) + "'")
            else:
                if type(old_dict[k]) != type(new_dict[k]):
                    print("'" + path + "." + str(k) + "' changed to '" + str(new_dict[k]) + "'")
                else:
                    if type(new_dict[k]) in [dict, CN]:
                        path = path + str(k) if path == "" else path + "." + str(k) 
                        diff_between_configs(old_dict[k], new_dict[k], path)
                    elif isinstance(new_dict[k], list):
                        print("'" + path + "." + str(k) + "' changed from '" + str(old_dict[k]) + "' to '" + str(new_dict[k]) + "'")