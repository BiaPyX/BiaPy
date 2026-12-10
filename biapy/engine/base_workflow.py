"""
Base workflow class for BiaPy.

This module defines the Base_Workflow abstract class, which provides the main
structure and utility methods for building training and inference workflows in BiaPy.
It handles configuration, model preparation, data loading, training, testing,
metrics, logging, and post-processing for both 2D and 3D biomedical image analysis.
"""
import math
import os
import re
import datetime
import warnings
import time
import json
import torch
import argparse
import numpy as np
from tqdm import tqdm
from abc import ABCMeta, abstractmethod
import torch.distributed as dist
from typing import Any, Dict, Optional, List, Tuple
from numpy.typing import NDArray
from yacs.config import CfgNode as CN
import pandas as pd

import biapy

from biapy.models import (
    build_model,
    build_torchvision_model,
    build_bmz_model,
    load_bmz_model_description,
    is_biapy_model,
    get_bmz_model_kwargs,
    check_bmz_args,
    get_last_layer_info,
    load_model_arch_from_checkpoint,
)
from biapy.models.blocks import get_activation
from biapy.engine import prepare_optimizer, build_callbacks
from biapy.data.generators import (
    create_train_val_augmentors,
    create_test_generator,
    create_chunked_test_generator,
    check_generator_consistence,
    create_chunked_workflow_process_generator,
)
from biapy.utils.misc import (
    get_world_size,
    get_rank,
    is_main_process,
    save_model,
    time_text,
    load_model_checkpoint,
    TensorboardLogger,
    MetricLogger,
    to_pytorch_format,
    to_numpy_format,
    PREVIEW_LABEL_COLORS,
    activation_value_range,
    build_preview_rows,
    build_preview_spec,
    render_preview_panel,
    is_dist_avail_and_initialized,
    setup_for_distributed,
    update_dict_with_existing_keys,
)
from biapy.engine.check_configuration import (
    convert_old_model_cfg_to_current_version,
    diff_between_configs,
    check_configuration,
)
from biapy.utils.util import (
    create_plots,
    check_downsample_division,
    get_cfg_key_value,
    format_duration,
    PhaseProgress,
)
from biapy.engine.train_engine import train_one_epoch, evaluate
from biapy.engine.metrics import FOREGROUND_METRIC_NAMES, split_outputs
from biapy.data.data_2D_manipulation import (
    crop_data_with_overlap,
    merge_data_with_overlap,
)
from biapy.data.ome_zarr import resolve_axes, report_ome_zarr_images
from biapy.data.chunked_writer import ChunkedZarrWriter, finish_output
from biapy.data.data_3D_manipulation import (
    crop_3D_data_with_overlap,
    merge_3D_data_with_overlap,
    order_dimensions,
    is_chunked,
)
from biapy.data.data_manipulation import (
    load_and_prepare_train_data,
    load_and_prepare_test_data,
    prepare_in_memory_test_data,
    read_img_as_ndarray,
    save_tif,
    resize,
)
from biapy.data.pre_processing import resize_images
from biapy.data.post_processing.post_processing import (
    ensemble_predictions,
)
from biapy.data.post_processing.tta import parse_model_output_channel_names
from biapy.data.roi_mask import load_roi_mask
from biapy.data.post_processing import apply_post_processing
from biapy.data.pre_processing import preprocess_data
from biapy.data.pre_processing import compute_cellpose_diameters
from biapy.data.pre_processing import set_file_resolutions, set_test_file_resolutions
from biapy.data.pre_processing import load_resolution_stats
from biapy.data.norm import normalize_image, target_norm_is_fixed
from biapy.data.generators.chunked_test_pair_data_generator import chunked_test_pair_data_generator
from biapy.engine.chunked_tiles import ChunkedTileProcessor
from biapy.data.dataset import PatchCoords
from biapy.models.memory_bank import MemoryBank


class Base_Workflow(metaclass=ABCMeta):
    """
    Base workflow class. A new workflow should extend this class.

    Parameters
    ----------
    cfg : YACS configuration
        Running configuration.

    Job_identifier : str
        Complete name of the running job.

    device : Torch device
        Device used.

    args : argpase class
        Arguments used in BiaPy's call.
    """

    def __init__(
        self,
        cfg: CN,
        job_identifier: str,
        device: torch.device,
        system_dict: Dict[str, int],
        args: argparse.Namespace,
    ):
        """
        Initialize the Base_Workflow object.

        Sets up configuration, device, job identifier, and initializes
        all workflow attributes and state variables.

        Parameters
        ----------
        cfg : CN
            Running configuration.

        job_identifier : str
            Complete name of the running job.

        device : torch.device
            Device used.

        system_dict : dict
            System dictionary containing:
                * 'cpu_budget': int, Total CPU budget.
                * 'cpu_per_rank': int, CPU budget per rank.
                * 'main_threads': int, Number of main threads.
                * 'num_workers_hint': int, Hint for the number of workers.

        args : argparse.Namespace
            Arguments used in BiaPy's call.
        """
        self.cfg = cfg
        self.args = args
        self.job_identifier = job_identifier
        self.device = device
        self.system_dict = system_dict
        if self.cfg.TEST.METRICS_IN_CPU:
            self.test_device = torch.device("cpu")
        else:
            self.test_device = device
        self.original_test_mask_path = None
        self.test_mask_filenames = None
        self.cross_val_samples_ids = None
        self.post_processing = {}
        self.post_processing["per_image"] = False
        self.post_processing["as_3D_stack"] = False
        self.model = None
        self.model_build_kwargs = None
        self.checkpoint_path = None
        self.optimizer = None
        self.model_prepared = False
        self.dtype = np.float32 if not self.cfg.TEST.REDUCE_MEMORY else np.float16
        self.dtype_str = "float32" if not self.cfg.TEST.REDUCE_MEMORY else "float16"
        self.loss_dtype = torch.float32
        self.dims = 2 if self.cfg.PROBLEM.NDIM == "2D" else 3
        self.apply_activations = True

        self.use_gt = False
        if self.cfg.DATA.TEST.LOAD_GT or self.cfg.DATA.TEST.USE_VAL_AS_TEST:
            self.use_gt = True

        # Save paths in case we need them in a future
        self.orig_train_path = self.cfg.DATA.TRAIN.PATH
        self.orig_train_mask_path = self.cfg.DATA.TRAIN.GT_PATH
        self.orig_val_path = self.cfg.DATA.VAL.PATH
        self.orig_val_mask_path = self.cfg.DATA.VAL.GT_PATH

        self.all_pred = []
        self.all_gt = []

        # True only while the per-epoch validation loop (train_engine.evaluate()) is running, so that
        # workflow-specific metric_calculation() overrides can tell a validation call apart from a
        # training call - both call it identically (metric_logger set, train=True by omission).
        self.in_val_epoch = False

        # In-memory prediction controls (see BiaPy.predict): gate disk writes and collect
        # the produced outputs in self._predictions (tagged with a "raw"/"final"/"post" role).
        self.save_to_disk = True
        self.return_prediction = False
        self._predictions = []
        # Called as test_progress(done, total) after each step of predict_batches_in_test (BiaPy.predict's progress)
        self.test_progress = None

        self.stats = {}

        # Per crop
        self.stats["per_crop"] = {}
        self.stats["patch_by_batch_counter"] = 0

        # Merging the image
        self.stats["merge_patches"] = {}
        self.stats["merge_patches_post"] = {}

        # As 3D stack
        self.stats["as_3D_stack"] = {}
        self.stats["as_3D_stack_post"] = {}

        # Full image
        self.stats["full_image"] = {}
        self.stats["full_image_post"] = {}

        # To store all the metrics for each test file in order to create a final csv file with the results
        self.metrics_per_test_file = [] 

        self.mask_path = ""
        self.is_y_mask = False
        # Median of the training-set per-image Cellpose diameters (pixels). Used at test time as the
        # fallback diameter prior when PROBLEM.INSTANCE_SEG.CELLPOSE.DIAMETER == 0. None if unavailable.
        # The per-patch training rescale uses each file's own DatasetFile.diameter, not this value.
        self.cellpose_diameter = None
        # Padding mode used when tiling the test image. Cellpose flow workflows override to "zeros" (see instance_seg).
        self.padding_type = "reflect"
        self.model_output_channels = []
        self.model_output_channel_info = []
        self.head_activations = []
        self.separated_class_channel = None
        self.train_metrics = []
        self.train_metric_best = []
        self.train_metric_names = []
        self.test_metrics = []
        self.test_metric_best = []
        self.test_metric_names = []
        self.loss = None
        self.memory_bank = None
        self.gt_channels_expected = -1 
        self.train_metrics_message = ""
        self.test_metrics_message = ""
        self.loss_names = ["loss"]
        
        self.resolution: List[int | float] = list(self.cfg.DATA.TEST.RESOLUTION)
        if self.cfg.PROBLEM.NDIM == "2D":
            self.resolution = [
                1,
            ] + self.resolution
        # Per-file resolution override for TEST (test() sets self.resolution from this map per
        # current_sample, falling back to the default above). Only when DATA.TEST.RESOLUTION_FROM_JSON.
        self._default_test_resolution: List[int | float] = list(self.resolution)
        self._test_resolution_map: Dict[str, Tuple[float, ...]] = (
            load_resolution_stats(self.cfg.DATA.TEST.PATH) if self.cfg.DATA.TEST.RESOLUTION_FROM_JSON else {}
        )

        self.world_size = get_world_size()
        self.global_rank = get_rank()

        # Test variables
        if self.cfg.TEST.POST_PROCESSING.MEDIAN_FILTER:
            if self.cfg.PROBLEM.NDIM == "2D":
                if self.cfg.TEST.ANALIZE_2D_IMGS_AS_3D_STACK:
                    self.post_processing["as_3D_stack"] = True
                else:
                    self.post_processing["per_image"] = True
            else:
                self.post_processing["per_image"] = True

        # Define permute shapes to pass from Numpy axis order (Y,X,C) to Pytorch's (C,Y,X)
        self.axes_order = (0, 3, 1, 2) if self.cfg.PROBLEM.NDIM == "2D" else (0, 4, 1, 2, 3)
        self.axes_order_back = (0, 2, 3, 1) if self.cfg.PROBLEM.NDIM == "2D" else (0, 2, 3, 4, 1)

        # Tochvision variables
        self.torchvision_preprocessing = None

        # Load pretrained model configuration if needed and check consistency with current configuration
        self.bmz_config = {}
        if self.cfg.MODEL.SOURCE == "biapy":
            # Obtain model spec from checkpoint
            if self.cfg.MODEL.LOAD_CHECKPOINT:
                # Take cfg from the checkpoint
                saved_cfg, biapy_ckpt_version = load_model_checkpoint(
                    cfg=self.cfg,
                    jobname=self.job_identifier,
                    model_without_ddp=None,
                    device=self.device,
                    just_extract_checkpoint_info=True,
                    skip_unmatched_layers=self.cfg.MODEL.SKIP_UNMATCHED_LAYERS,
                )
                assert isinstance(saved_cfg, CN), "There was an error loading the checkpoint configuration. The loaded configuration is not a YACS CfgNode object but of type {}. Check that the checkpoint file is not corrupted.".format(type(saved_cfg))
                if saved_cfg:
                    if len(self.cfg.MODEL.ITEMS_TO_LOAD_FROM_CHECKPOINT) > 0:
                        print("Checkpoint file loaded. Extracting the following items (if available): {} . Checking consistency with current configuration . . .".format(", ".join(self.cfg.MODEL.ITEMS_TO_LOAD_FROM_CHECKPOINT)))
                        # Checks that this config and previous represent the same workflow
                        header_message = "There is an inconsistency between the configuration loaded from checkpoint and the actual one. Error:\n"
                        tmp_cfg = convert_old_model_cfg_to_current_version(saved_cfg.clone())

                        # Override model specs
                        if self.cfg.PROBLEM.PRINT_OLD_KEY_CHANGES:
                            print("The following changes were made in order to adapt the loaded input configuration from checkpoint into the current configuration version:")
                            diff_between_configs(saved_cfg, tmp_cfg)

                    if "weights" in self.cfg.MODEL.ITEMS_TO_LOAD_FROM_CHECKPOINT and "norm" not in self.cfg.MODEL.ITEMS_TO_LOAD_FROM_CHECKPOINT:
                        warnings.warn("Weights will be loaded from checkpoint but not normalization instructions. This can lead to inconsistent results if the normalization instructions in the current configuration are different from the ones used in the checkpoint. Consider adding 'norm' to 'MODEL.ITEMS_TO_LOAD_FROM_CHECKPOINT' to avoid this issue.")

                    if "norm" in self.cfg.MODEL.ITEMS_TO_LOAD_FROM_CHECKPOINT:
                        print("Normalization instructions will be loaded from checkpoint.")
                        update_dict_with_existing_keys(self.cfg["DATA"]["NORMALIZATION"], tmp_cfg["DATA"]["NORMALIZATION"])

                    if "model_arch" in self.cfg.MODEL.ITEMS_TO_LOAD_FROM_CHECKPOINT:
                        print("Model architecture will be loaded from checkpoint.")
                        load_model_arch_from_checkpoint(self.cfg, tmp_cfg)

                        # Check if the merge is coherent
                        self.cfg["MODEL"]["LOAD_CHECKPOINT"] = True
                        check_configuration(self.cfg, self.job_identifier)
        
        # Load BioImage Model Zoo pretrained model information
        elif self.cfg.MODEL.SOURCE == "bmz":
            self.bmz_config["preprocessing"], opts, _ = check_bmz_args(self.cfg.MODEL.BMZ.SOURCE_MODEL_ID, self.cfg)
            print("[BMZ] Overriding preprocessing steps to the ones fixed in BMZ model: {}".format(self.bmz_config["preprocessing"]))

            # Adapt configuration to match the one defined in the RDF
            option_list = []
            for key, val in opts.items():
                if "DATA.NORMALIZATION" in key and "norm" not in self.cfg.MODEL.ITEMS_TO_LOAD_FROM_CHECKPOINT:
                    continue
                if "DATA.PATCH_SIZE" in key and "patch_size" not in self.cfg.MODEL.ITEMS_TO_LOAD_FROM_CHECKPOINT:
                    continue
                old_val = get_cfg_key_value(cfg, key)
                if old_val != val:
                    print(f"[BMZ] Changed '{key}' from '{old_val}' to '{val}' as defined in the RDF")
                    option_list.append(key)
                    option_list.append(val)

            print("Loading BioImage Model Zoo pretrained model . . .")
            self.bmz_config["original_bmz_config"] = load_bmz_model_description(self.cfg.MODEL.BMZ.SOURCE_MODEL_ID)

            self.cfg.merge_from_list(option_list)

            # Check consistency of the resulting configuration after merging with the BMZ model configuration
            check_configuration(self.cfg, self.job_identifier)

        # Save number of channels to be created by the model
        self.define_activations_and_channels()

        # Define metrics
        self.define_metrics()

        # Normalization checks
        print("Creating normalization module . . .")        
        self.norm_module = {
            "type": cfg.DATA.NORMALIZATION.TYPE,
            "target_type": "mask",
            "out_dtype": "float32",
            "norm_target": False,
            "percentile_clip": cfg.DATA.NORMALIZATION.PERC_CLIP.ENABLE,
            "per_lower_bound": cfg.DATA.NORMALIZATION.PERC_CLIP.LOWER_PERC,
            "per_upper_bound": cfg.DATA.NORMALIZATION.PERC_CLIP.UPPER_PERC,
            "lower_bound_val": cfg.DATA.NORMALIZATION.PERC_CLIP.LOWER_VALUE,
            "upper_bound_val": cfg.DATA.NORMALIZATION.PERC_CLIP.UPPER_VALUE,
            "scale_range_lower_perc": cfg.DATA.NORMALIZATION.SCALE_RANGE.LOWER_PERC,
            "scale_range_upper_perc": cfg.DATA.NORMALIZATION.SCALE_RANGE.UPPER_PERC,
            "mean": cfg.DATA.NORMALIZATION.ZERO_MEAN_UNIT_VAR.MEAN_VAL,
            "std": cfg.DATA.NORMALIZATION.ZERO_MEAN_UNIT_VAR.STD_VAL,
            # None (default) => target normalized like the input, as before. See DATA.NORMALIZATION.TARGET.
            "target_norm_override": (
                {
                    "type": (
                        cfg.DATA.NORMALIZATION.TARGET.TYPE
                        if cfg.DATA.NORMALIZATION.TARGET.TYPE != ""
                        else cfg.DATA.NORMALIZATION.TYPE
                    ),
                    "target_type": "mask",
                    "out_dtype": "float32",
                    "norm_target": False,
                    "percentile_clip": cfg.DATA.NORMALIZATION.TARGET.PERC_CLIP.ENABLE,
                    "per_lower_bound": cfg.DATA.NORMALIZATION.TARGET.PERC_CLIP.LOWER_PERC,
                    "per_upper_bound": cfg.DATA.NORMALIZATION.TARGET.PERC_CLIP.UPPER_PERC,
                    "lower_bound_val": cfg.DATA.NORMALIZATION.TARGET.PERC_CLIP.LOWER_VALUE,
                    "upper_bound_val": cfg.DATA.NORMALIZATION.TARGET.PERC_CLIP.UPPER_VALUE,
                    "mean": cfg.DATA.NORMALIZATION.TARGET.ZERO_MEAN_UNIT_VAR.MEAN_VAL,
                    "std": cfg.DATA.NORMALIZATION.TARGET.ZERO_MEAN_UNIT_VAR.STD_VAL,
                }
                if cfg.DATA.NORMALIZATION.TARGET.ENABLE
                else None
            ),
        }
        if self.norm_module["target_norm_override"] is not None:
            # Per-image target stats come from each GT's dataset info
            self.norm_module["norm_target"] = not target_norm_is_fixed(self.norm_module["target_norm_override"])
        print("Normalization module created with the following configuration:")
        for key, val in self.norm_module.items():
            print(f"  {key}: {val}")

        self.test_norm_module = self.norm_module.copy()
        self.test_norm_module["train_normalization"] = False
        self.test_norm_module["out_dtype"] = "float32" if not cfg.TEST.REDUCE_MEMORY else "float16"
        if self.cfg.MODEL.SOURCE == "torchvision":
            print("Creating normalization module . . .")
            self.torchvision_norm = {
                "type": "scale_range",
                "target_type": "mask",
                "norm_target": False,
                "out_dtype": "float32" if not cfg.TEST.REDUCE_MEMORY else "float16",
                "percentile_clip": cfg.DATA.NORMALIZATION.PERC_CLIP.ENABLE,
                "per_lower_bound": cfg.DATA.NORMALIZATION.PERC_CLIP.LOWER_PERC,
                "per_upper_bound": cfg.DATA.NORMALIZATION.PERC_CLIP.UPPER_PERC,
                "lower_bound_val": cfg.DATA.NORMALIZATION.PERC_CLIP.LOWER_VALUE,
                "upper_bound_val": cfg.DATA.NORMALIZATION.PERC_CLIP.UPPER_VALUE,
            }
            print("Torchvision normalization module created with the following configuration:")
            for key, val in self.torchvision_norm.items():
                print(f"  {key}: {val}")

        # Chunked workflow process generator placeholder
        self.test_chunked_workflow_process_vars = {
            "out_dir": self.cfg.PATHS.RESULT_DIR.PER_IMAGE,
            "dtype_str": self.dtype_str,
        }

        # Set to True by the workflows that can process each tile within the prediction loop, and to the
        # phase of 'TEST.BY_CHUNKS.PHASES' that must be selected for that process to run, if any.
        self.chunked_on_the_fly_process = False
        self.chunked_process_phase = None
        # Set to False by the workflows whose process does not write a file (e.g. detection, which saves
        # the points of each patch into CSV files)
        self.chunked_process_writes_output = True
        # Description of the file created by that process. Set when the prediction loop runs.
        self.chunked_output_info = {}
        self.chunked_tiles = None
        # Set while the Zarr file written by chunks is still going to be modified (e.g. by the merging of
        # the instances), so 'finish_chunked_output' waits until it is final
        self.defer_chunked_output_finish = False

    def _chunked_progress_message(self, progress: float, start_time: float, tiles_to_process: int) -> str:
        """
        Return the progress of this rank in the "by chunks" prediction loop.

        Parameters
        ----------
        progress : float
            Patches of this rank already predicted, between 0 and 1.

        start_time : float
            Time the loop started at.

        tiles_to_process : int
            Tiles this rank has to post-process.

        Returns
        -------
        str
            Message with the percentage done, the tiles written and the time left.
        """
        elapsed = time.time() - start_time
        remaining = (elapsed / progress) - elapsed if progress > 0 else 0

        tiles = ""
        if self.chunked_tiles:
            tiles = f", {self.chunked_tiles.processed_tiles}/{tiles_to_process} tiles processed"

        return (
            f"[Rank {get_rank()} ({os.getpid()})] {progress * 100:.0f}% of its patches predicted{tiles}. "
            f"Elapsed {format_duration(elapsed)}, {format_duration(remaining)} left"
        )

    def process_chunks_on_the_fly(self) -> bool:
        """Whether each tile is post-processed within the prediction loop, instead of reading back the raw predictions."""
        return bool(
            self.chunked_on_the_fly_process
            and not self.cfg.TEST.REUSE_PREDICTIONS
            and self.cfg.TEST.BY_CHUNKS.WORKFLOW_PROCESS.ENABLE
            and self.cfg.TEST.BY_CHUNKS.WORKFLOW_PROCESS.TYPE == "chunk_by_chunk"
            and "prediction" in self.cfg.TEST.BY_CHUNKS.PHASES
            and (self.chunked_process_phase is None or self.chunked_process_phase in self.cfg.TEST.BY_CHUNKS.PHASES)
        )

    def write_raw_chunked_predictions(self) -> bool:
        """Whether the raw model predictions must be written into a Zarr file."""
        return bool(self.cfg.TEST.BY_CHUNKS.WRITE_RAW_PREDICTIONS or not self.process_chunks_on_the_fly())


    def define_activations_and_channels(self):
        """
        Define the activations to be applied to the model output and the channels that the model will output.

        This function must define the following variables:

        self.model_output_channels : List of int
            Number of channels for each output head of the model. E.g. [3] for a model with one head outputting 3 channels, 
            [1, 5] for a model with two heads outputting 1 and 5 channels respectively, etc.

        self.model_output_channel_info : List of str
            Information about the output channels. A value per output head of the model must be defined. 

        self.separated_class_channel : bool
            Whether if we should expect a separated output channel for classification.

        self.head_activations : List of str
            Activations to be applied to the model output. A value per output channel (not output head) of the model must be defined.
            "linear" and "ce_sigmoid" will not be applied. E.g. ["linear"] for a model with one channel, ["linear", "sigmoid"] for a
            model with two channels, etc.

        Example of a correct definition of the function for a model with two output heads: 1) the first one will be predicting foreground
        and contours; 2) the second one will classify into 3 classes the predicted objects. In this case the following definition would
        be correct::

            self.model_output_channels = [1, 3]
            self.model_output_channel_info = ["mask", "class"]
            self.separated_class_channel = True
            self.head_activations = ["ce_sigmoid", "ce_sigmoid", "ce_softmax", "ce_softmax", "ce_softmax"]
        """
        if not self.model_output_channels:
            raise ValueError(
                "'model_output_channels' needs to be defined. Correct define_activations_and_channels() function"
            )
        if not isinstance(self.model_output_channels, list):
            raise ValueError("'self.model_output_channels' must be a list")
        for x in self.model_output_channels:
            if not isinstance(x, int):
                raise ValueError("'self.model_output_channels' must be a list of integers")

        if self.model_output_channel_info is None:
            raise ValueError("'model_output_channel_info' needs to be defined. Correct define_activations_and_channels() function")
        if not isinstance(self.model_output_channel_info, list):
            raise ValueError("'self.model_output_channel_info' must be a list")
        for x in self.model_output_channel_info:
            if not isinstance(x, str):
                raise ValueError("'self.model_output_channel_info' must be a list of strings")

        if self.separated_class_channel is None:
            raise ValueError("'separated_class_channel' needs to be defined. Correct define_activations_and_channels() function")
        if not self.head_activations:
            raise ValueError("'self.head_activations' needs to be defined. Correct define_activations_and_channels() function")
        if not isinstance(self.head_activations, list):
            raise ValueError("'self.head_activations' must be a list of strings")
        for x in self.head_activations:
            if not isinstance(x, str):
                raise ValueError("'self.head_activations' must be a list of strings")

        head_number = sum(self.model_output_channels)
        assert len(self.head_activations) == head_number, "Activations and output channels do not match. "
        "{} activations vs {} output channels".format(len(self.head_activations), head_number)
        assert len(self.model_output_channels) == len(self.model_output_channel_info), "Output channel info and output channels do not match. "
        "{} output channel info vs {} output channels".format(len(self.model_output_channel_info), len(self.model_output_channels))

        if self.gt_channels_expected == -1:
            raise ValueError(
                "'gt_channels_expected' needs to be defined. Correct define_activations_and_channels() function"
            )

    def define_metrics(self):   
        """
        Define the metrics to be calculated during training and test.

        This function must define the following variables:

        self.train_metrics : List of functions
            Metrics to be calculated during model's training.

        self.train_metric_names : List of str
            Names of the metrics calculated during training.

        self.train_metric_best : List of str
            To know which value should be considered as the best one. Options must be: "max" or "min".

        self.test_metrics : List of functions
            Metrics to be calculated during model's test/inference.

        self.test_metric_names : List of str
            Names of the metrics calculated during test/inference.

        self.loss : Function
            Loss function used during training and test.
        """
        if not self.train_metrics:
            raise ValueError("'train_metrics' needs to be defined. Correct define_metrics() function")
        if not self.train_metric_names:
            raise ValueError("'train_metric_names' needs to be defined. Correct define_metrics() function")
        if not self.train_metric_best:
            raise ValueError("'train_metric_best' needs to be defined. Correct define_metrics() function")
        else:
            assert all(
                [True if x in ["max", "min"] else False for x in self.train_metric_best]
            ), "'train_metric_best' needs to be one between ['max', 'min']"
        if not self.test_metrics:
            raise ValueError("'test_metrics' needs to be defined. Correct define_metrics() function")
        if not self.test_metric_names:
            raise ValueError("'test_metric_names' needs to be defined. Correct define_metrics() function")
        if self.loss is None:
            raise ValueError("'loss' needs to be defined. Correct define_metrics() function")
        # Read by the front-ends (e.g. the Fiji plugin's training charts) to name the loss
        print("Loss function: {}".format(self.loss_description()))

    def loss_description(self) -> str:
        """
        Human readable name of the loss, e.g. "Dice + cross-entropy" (from ``LOSS.TYPE`` and ``LOSS.WEIGHTS``).
        Workflows whose loss is not set by ``LOSS.TYPE`` override it.
        """
        names = [str(n) for n in self.cfg.LOSS.TYPE]
        if not names:
            return type(self.loss).__name__
        weights = list(self.cfg.LOSS.WEIGHTS) if len(self.cfg.LOSS.WEIGHTS) == len(names) else [1] * len(names)
        readable = {"CE": "cross-entropy", "DICE": "Dice", "CLDICE": "clDice", "MAE": "MAE (L1)", "MSE": "MSE (L2)"}
        terms = [
            ("{:g} x ".format(w) if len(set(weights)) > 1 else "") + readable.get(n.upper(), n)
            for n, w in zip(names, weights)
        ]
        return " + ".join(terms) + (" + contrastive" if self.cfg.LOSS.CONTRAST.ENABLE else "")

    @abstractmethod
    def metric_calculation(
        self,
        output: NDArray | torch.Tensor,
        targets: NDArray | torch.Tensor,
        train: bool = True,
        metric_logger: Optional[MetricLogger] = None,
    ) -> Dict:
        """
        Execute the calculation of metrics defined in :func:`~define_metrics` function.

        Parameters
        ----------
        output : Torch Tensor
            Prediction of the model.

        targets : Torch Tensor
            Ground truth to compare the prediction with.

        train : bool, optional
            Whether to calculate train or test metrics.

        metric_logger : MetricLogger, optional
            Class to be updated with the new metric(s) value(s) calculated.

        Returns
        -------
        value : float
            Value of the metric for the given prediction.
        """
        raise NotImplementedError

    def prepare_targets(self, targets, batch):
        """
        Location to perform any necessary data transformations to ``targets`` before calculating the loss.

        Parameters
        ----------
        targets : Torch Tensor
            Ground truth to compare the prediction with.

        batch : Torch Tensor
            Prediction of the model. Only used in SSL workflow.

        Returns
        -------
        targets : Torch tensor
            Resulting targets.
        """
        # We do not use 'batch' input but in SSL workflow
        return to_pytorch_format(targets, self.axes_order, self.device, dtype=targets.dtype)

    def load_train_data(self):
        """Load training and validation data."""
        print("##########################")
        print("#   LOAD TRAINING DATA   #")
        print("##########################")
        train_zarr_data_information = {
            "raw_path": self.cfg.DATA.TRAIN.INPUT_ZARR_MULTIPLE_DATA_RAW_PATH,
            "gt_path": self.cfg.DATA.TRAIN.INPUT_ZARR_MULTIPLE_DATA_GT_PATH,
            "use_gt_path": True,
            "multiple_data_within_zarr": self.cfg.DATA.TRAIN.INPUT_ZARR_MULTIPLE_DATA,
            "input_img_axes": self.cfg.DATA.TRAIN.INPUT_IMG_AXES_ORDER,
            "input_mask_axes": self.cfg.DATA.TRAIN.INPUT_MASK_AXES_ORDER,
            "use_ome_metadata": not self.cfg.DATA.OME_ZARR.IGNORE_METADATA,
        }
        val_zarr_data_information = {
            "raw_path": self.cfg.DATA.VAL.INPUT_ZARR_MULTIPLE_DATA_RAW_PATH,
            "gt_path": self.cfg.DATA.VAL.INPUT_ZARR_MULTIPLE_DATA_GT_PATH,
            "use_gt_path": True,
            "multiple_data_within_zarr": self.cfg.DATA.VAL.INPUT_ZARR_MULTIPLE_DATA,
            "input_img_axes": self.cfg.DATA.VAL.INPUT_IMG_AXES_ORDER,
            "input_mask_axes": self.cfg.DATA.VAL.INPUT_MASK_AXES_ORDER,
            "use_ome_metadata": not self.cfg.DATA.OME_ZARR.IGNORE_METADATA,
        }

        # Same GT_PATH override as Instance_Segmentation_Workflow.__init__, mirrored for val.
        val_mask_path = self.cfg.DATA.VAL.GT_PATH
        if (
            self.cfg.PROBLEM.TYPE == "INSTANCE_SEG"
            and self.cfg.PROBLEM.INSTANCE_SEG.TYPE != "synapses"
            and self.cfg.DATA.VAL.INPUT_ZARR_MULTIPLE_DATA
        ):
            val_mask_path = self.cfg.DATA.VAL.PATH

        (
            self.X_train,
            self.Y_train,
            self.X_val,
            self.Y_val,
        ) = load_and_prepare_train_data(
            train_path=self.cfg.DATA.TRAIN.PATH,
            train_mask_path=self.mask_path,
            train_in_memory=self.cfg.DATA.TRAIN.IN_MEMORY,
            train_ov=self.cfg.DATA.TRAIN.OVERLAP,
            train_padding=self.cfg.DATA.TRAIN.PADDING,
            val_path=self.cfg.DATA.VAL.PATH,
            val_mask_path=val_mask_path,
            val_in_memory=self.cfg.DATA.VAL.IN_MEMORY,
            val_ov=self.cfg.DATA.VAL.OVERLAP,
            val_padding=self.cfg.DATA.VAL.PADDING,
            norm_module=self.norm_module,
            crop_shape=self.cfg.DATA.PATCH_SIZE,
            cross_val=self.cfg.DATA.VAL.CROSS_VAL,
            cross_val_nsplits=self.cfg.DATA.VAL.CROSS_VAL_NFOLD,
            cross_val_fold=self.cfg.DATA.VAL.CROSS_VAL_FOLD,
            val_split=self.cfg.DATA.VAL.SPLIT_TRAIN if self.cfg.DATA.VAL.FROM_TRAIN else 0.0,
            seed=self.cfg.SYSTEM.SEED,
            shuffle_val=self.cfg.DATA.VAL.RANDOM,
            train_preprocess_f=preprocess_data if self.cfg.DATA.PREPROCESS.TRAIN else None,
            train_preprocess_cfg=self.cfg.DATA.PREPROCESS if self.cfg.DATA.PREPROCESS.TRAIN else None,
            train_filter_props=(
                self.cfg.DATA.TRAIN.FILTER_SAMPLES.PROPS if self.cfg.DATA.TRAIN.FILTER_SAMPLES.ENABLE else []
            ),
            train_filter_vals=(
                self.cfg.DATA.TRAIN.FILTER_SAMPLES.VALUES if self.cfg.DATA.TRAIN.FILTER_SAMPLES.ENABLE else []
            ),
            train_filter_signs=(
                self.cfg.DATA.TRAIN.FILTER_SAMPLES.SIGNS if self.cfg.DATA.TRAIN.FILTER_SAMPLES.ENABLE else []
            ),
            val_preprocess_f=preprocess_data if self.cfg.DATA.PREPROCESS.VAL else None,
            val_preprocess_cfg=self.cfg.DATA.PREPROCESS if self.cfg.DATA.PREPROCESS.VAL else None,
            val_filter_props=(
                self.cfg.DATA.VAL.FILTER_SAMPLES.PROPS if self.cfg.DATA.VAL.FILTER_SAMPLES.ENABLE else []
            ),
            val_filter_vals=(
                self.cfg.DATA.VAL.FILTER_SAMPLES.VALUES if self.cfg.DATA.VAL.FILTER_SAMPLES.ENABLE else []
            ),
            val_filter_signs=(
                self.cfg.DATA.VAL.FILTER_SAMPLES.SIGNS if self.cfg.DATA.VAL.FILTER_SAMPLES.ENABLE else []
            ),
            filter_by_entire_image=self.cfg.DATA.FILTER_BY_IMAGE,
            norm_before_filter=self.cfg.DATA.TRAIN.FILTER_SAMPLES.NORM_BEFORE,
            random_crops_in_DA=self.cfg.DATA.TRAIN.PATCH_SAMPLING != "tiles",
            y_upscaling=self.cfg.PROBLEM.SUPER_RESOLUTION.UPSCALING,
            gt_channels_expected=self.gt_channels_expected,
            reflect_to_complete_shape=self.cfg.DATA.REFLECT_TO_COMPLETE_SHAPE,
            convert_to_rgb=self.cfg.DATA.FORCE_RGB,
            is_y_mask=self.is_y_mask,
            super_resolution=(self.cfg.PROBLEM.TYPE == "SUPER_RESOLUTION"),
            is_3d=(self.cfg.PROBLEM.NDIM == "3D"),
            train_zarr_data_information=train_zarr_data_information,
            val_zarr_data_information=val_zarr_data_information,
            multiple_raw_images=(
                self.cfg.PROBLEM.TYPE == "IMAGE_TO_IMAGE"
                and self.cfg.PROBLEM.IMAGE_TO_IMAGE.MULTIPLE_RAW_ONE_TARGET_LOADER
            ),
            save_filtered_images=self.cfg.DATA.SAVE_FILTERED_IMAGES,
            save_filtered_images_dir=self.cfg.PATHS.FIL_SAMPLES_DIR,
            save_filtered_images_num=self.cfg.DATA.SAVE_FILTERED_IMAGES_NUM,
        )

        # Attach the per-image Cellpose diameter to each GT DatasetFile so the train generator can
        # rescale each patch by DIAM_MEAN / diameter (mirroring Cellpose's diameter normalization).
        self.cellpose_diameter = compute_cellpose_diameters(self.cfg, self.Y_train, self.Y_val)

        # Attach the per-image physical resolution to each raw DatasetFile (used for 'A'-channel
        # generation when units == 'physical_nm').
        set_file_resolutions(self.cfg, self.X_train, self.X_val)

        # Ensure all the processes have read the data
        if is_dist_avail_and_initialized():
            print("Waiting until all processes have read the data . . .")
            dist.barrier()

    def destroy_train_data(self):
        """Delete training variables to release memory."""
        print("Releasing memory . . .")
        if "X_train" in locals() or "X_train" in globals():
            del self.X_train
        if "Y_train" in locals() or "Y_train" in globals():
            del self.Y_train
        if "X_val" in locals() or "X_val" in globals():
            del self.X_val
        if "Y_val" in locals() or "Y_val" in globals():
            del self.Y_val
        if "train_generator" in locals() or "train_generator" in globals():
            del self.train_generator
        if "val_generator" in locals() or "val_generator" in globals():
            del self.val_generator

    def prepare_train_generators(self):
        """Build training and validation generators."""
        if self.cfg.TRAIN.ENABLE:
            print("##############################")
            print("#  PREPARE TRAIN GENERATORS  #")
            print("##############################")
            (
                self.train_generator,
                self.val_generator,
                self.num_training_steps_per_epoch,
                self.bmz_config["test_input"],
                self.bmz_config["cover_raw"],
                self.bmz_config["cover_gt"],
            ) = create_train_val_augmentors(
                self.cfg,
                system_dict=self.system_dict,
                X_train=self.X_train,
                X_val=self.X_val,
                Y_train=self.Y_train,
                Y_val=self.Y_val,
                norm_module=self.norm_module,
            )
            if self.cfg.DATA.CHECK_GENERATORS and self.cfg.PROBLEM.TYPE != "CLASSIFICATION":
                check_generator_consistence(
                    self.train_generator,
                    self.cfg.PATHS.GEN_CHECKS + "_train",
                    self.cfg.PATHS.GEN_MASK_CHECKS + "_train",
                )
                check_generator_consistence(
                    self.val_generator,
                    self.cfg.PATHS.GEN_CHECKS + "_val",
                    self.cfg.PATHS.GEN_MASK_CHECKS + "_val",
                )

    def bmz_model_call(self, in_img, is_train=False):
        """
        Call BioImage Model Zoo model.

        Parameters
        ----------
        in_img : torch.Tensor
            Input image to pass through the model.

        is_train : bool, optional
            Whether if the call is during training or inference.

        Returns
        -------
        prediction : torch.Tensor
            Image prediction.
        """
        assert self.model
        prediction = self.model(in_img)

        return prediction

    @abstractmethod
    def torchvision_model_call(self, in_img: torch.Tensor, is_train=False) -> torch.Tensor:
        """
        Call a regular Pytorch model.

        Parameters
        ----------
        in_img : torch.Tensor
            Input image to pass through the model.

        is_train : bool, optional
            Whether if the call is during training or inference.

        Returns
        -------
        prediction : torch.Tensor
            Image prediction.
        """
        raise NotImplementedError

    def model_call_func(
        self, in_img: NDArray | torch.Tensor, is_train: bool = False, apply_act: bool = True
    ) -> Any:
        """
        Call a regular Pytorch model.

        Parameters
        ----------
        in_img : torch.Tensor
            Input image to pass through the model.

        is_train : bool, optional
            Whether if the call is during training or inference.

        apply_act : bool, optional
            Whether to apply activations or not.

        Returns
        -------
        prediction : torch.Tensor
            Image prediction.
        """
        in_img = to_pytorch_format(in_img, self.axes_order, self.device)
        assert isinstance(in_img, torch.Tensor)

        if self.cfg.MODEL.SOURCE == "biapy":
            assert self.model
            pred = self.model(in_img)
            outputs = split_outputs(pred)

            # Recover the original shape of the input, as not all the model return a prediction
            # of the same size as the input image
            if (
                len(outputs) == 1
                and not (self.cfg.LOSS.CONTRAST.ENABLE and is_train)
                and not (self.cfg.PROBLEM.TYPE == "SELF_SUPERVISED" and self.cfg.PROBLEM.SELF_SUPERVISED.PRETEXT_TASK.lower() == "masking") 
                and self.cfg.PROBLEM.TYPE not in ["CLASSIFICATION", "SUPER_RESOLUTION"]
            ):
                if isinstance(pred, dict):
                    if "pred" in pred and pred["pred"].shape[2:] != in_img.shape[2:]:
                        mode = "bilinear" if self.cfg.PROBLEM.NDIM == "2D" else "trilinear"
                        sshape = (in_img.shape[0],) + (pred["pred"].shape[1],) + in_img.shape[2:]
                        pred["pred"] = resize(pred["pred"], sshape, mode=mode)
                    if "class" in pred and pred["class"].shape[2:] != in_img.shape[2:]:
                        sshape = (in_img.shape[0],) + (pred["class"].shape[1],) + in_img.shape[2:]
                        pred["class"] = resize(pred["class"], sshape, mode="nearest")
                elif not isinstance(pred, list):
                    if pred.shape[2:] != in_img.shape[2:]:
                        mode = "bilinear" if self.cfg.PROBLEM.NDIM == "2D" else "trilinear"
                        sshape = (in_img.shape[0],) + (pred.shape[1],) + in_img.shape[2:]
                        pred = resize(pred, sshape, mode=mode)
            
            # Allow multiple outputs (see split_outputs)
            if apply_act:
                outputs = [self.apply_model_activations(o, training=is_train) for o in split_outputs(pred)]
                if isinstance(pred, list):
                    pred = outputs
                elif isinstance(pred, dict) and len(outputs) > 1:
                    pred = {k: [o[k] for o in outputs] if isinstance(v, list) else v for k, v in pred.items()}
                else:
                    pred = outputs[0]
        elif self.cfg.MODEL.SOURCE == "bmz":
            pred = self.apply_model_activations(self.bmz_model_call(in_img, is_train), training=is_train)
        elif self.cfg.MODEL.SOURCE == "torchvision":
            pred = self.torchvision_model_call(in_img, is_train)
        
        if not is_train:
            if isinstance(pred, dict):
                for key in pred:
                    if torch.is_tensor(pred[key]):
                        pred[key] = pred[key].to(self.test_device)
            elif torch.is_tensor(pred):
                pred = pred.to(self.test_device)
        return pred

    def prepare_model(self):
        """Build the model."""
        if self.model_prepared:
            print("Model already prepared!")
            return

        print("###############")
        print("# Build model #")
        print("###############")
        
        if self.cfg.MODEL.SOURCE == "biapy":
            (
                self.model,
                self.bmz_config["callable_model"],
                self.bmz_config["collected_sources"],
                self.bmz_config["all_import_lines"],
                self.bmz_config["scanned_files"],
                self.model_build_kwargs,
                self.network_stride,
            ) = build_model(
                self.cfg, 
                self.model_output_channels, 
                self.model_output_channel_info,
                self.head_activations,
                self.device
            )
            self.bmz_config["is_biapy_model"] = True
        elif self.cfg.MODEL.SOURCE == "torchvision":
            self.model, self.torchvision_preprocessing = build_torchvision_model(self.cfg, self.device)
            self.bmz_config["is_biapy_model"] = False
        # BioImage Model Zoo pretrained models
        elif self.cfg.MODEL.SOURCE == "bmz":
            self.model = build_bmz_model(self.cfg, self.bmz_config["original_bmz_config"], self.device)

            # For old BMZ models uploaded in BMZ we need to explicitly insert the sigmoid activation as postprocessing
            self.bmz_config["is_biapy_model"] = is_biapy_model(self.bmz_config["original_bmz_config"])
            bmz_model_kwargs = get_bmz_model_kwargs(self.bmz_config["original_bmz_config"])
            if self.bmz_config["is_biapy_model"] and "explicit_activations" not in bmz_model_kwargs:
                self.bmz_config["postprocessing"] = []
                if self.head_activations[0] in ["ce_sigmoid", "Sigmoid"]:
                    self.bmz_config["postprocessing"].append("sigmoid")

            layer_info = get_last_layer_info(self.model)
            if layer_info['is_activation']:
                print("[BMZ] Disabling manual activations after the model as the last layer of the model is already an activation function ({}).".format(layer_info['layer_type']))
                self.apply_activations = False

        self.model_without_ddp = self.model
        if self.args.distributed:
            self.model = torch.nn.parallel.DistributedDataParallel(
                self.model,
                device_ids=[self.args.gpu],
                find_unused_parameters=self.cfg.MODEL.FIND_UNUSED_PARAMETERS,
            )
            self.model_without_ddp = self.model.module
        self.model_prepared = True

        # Load checkpoint if necessary
        # A BMZ model fine-tuned in BiaPy: the zoo architecture with the weights of its BiaPy checkpoint
        if self.cfg.MODEL.SOURCE in ["biapy", "bmz"] and self.cfg.MODEL.LOAD_CHECKPOINT:
            self.start_epoch, self.checkpoint_path = load_model_checkpoint(
                cfg=self.cfg,
                jobname=self.job_identifier,
                model_without_ddp=self.model_without_ddp,
                device=self.device,
                optimizer=self.optimizer,
                skip_unmatched_layers=self.cfg.MODEL.SKIP_UNMATCHED_LAYERS,
            )
        else:
            self.start_epoch = 0

        # Freeze layers matching the user-supplied regex patterns (applied after checkpoint loading so
        # that the loaded weights are preserved but excluded from gradient updates).
        if self.cfg.MODEL.FREEZE_LAYERS_MATCHING:
            compiled = [re.compile(p) for p in self.cfg.MODEL.FREEZE_LAYERS_MATCHING]
            frozen, trainable = [], []
            for name, param in self.model_without_ddp.named_parameters():
                if any(pat.search(name) for pat in compiled):
                    param.requires_grad_(False)
                    frozen.append(name)
                else:
                    trainable.append(name)
            print(f"Frozen {len(frozen)} parameter tensor(s) matching MODEL.FREEZE_LAYERS_MATCHING:")
            for n in frozen:
                print(f"  [frozen]    {n}")
            print(f"Trainable parameter tensors remaining: {len(trainable)}")

    def prepare_logging_tool(self):
        """Prepare looging tool."""
        print("#######################")
        print("# Prepare logging tool #")
        print("#######################")
        # To start the logging — reuse the timestamp from BiaPy.__init__ when available so
        # that the training log filename matches the stdout/stderr log filename.
        ts = getattr(self, "log_timestamp", None) or datetime.datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
        self.log_file = os.path.join(
            self.cfg.LOG.LOG_DIR,
            self.cfg.LOG.LOG_FILE_PREFIX + "_log_" + ts + "_training_log.json",
        )
        if self.global_rank == 0:
            os.makedirs(self.cfg.LOG.LOG_DIR, exist_ok=True)
            os.makedirs(self.cfg.PATHS.CHECKPOINT, exist_ok=True)
            self.log_writer = TensorboardLogger(log_dir=self.cfg.LOG.TENSORBOARD_LOG_DIR)
        else:
            self.log_writer = None

        self.plot_values = {}
        for loss_name in self.loss_names:
            self.plot_values[loss_name] = []
            self.plot_values[f"val_{loss_name}"] = []
        for i in range(len(self.train_metric_names)):
            self.plot_values[self.train_metric_names[i]] = []
            self.plot_values["val_" + self.train_metric_names[i]] = []

    def _prepare_train_pred_sample_batch(self):
        """Pick a fixed batch (val data if available, else train data), save its input/GT and samples.json."""
        source_generator = self.val_generator if self.val_generator else self.train_generator
        n = self.cfg.TRAIN.SAVE_TRAIN_PREDS_NUM_SAMPLES
        dataset = getattr(source_generator, "dataset", None)
        sample_ids: List[int] = []
        try:
            if dataset is not None and len(dataset) > 0:
                sample_ids, items = self._pick_train_pred_samples(dataset, n)
                images, targets = source_generator.collate_fn(items)
            else:
                images, targets = next(iter(source_generator))
                images = images[:n]
                targets = targets[:n] if targets is not None else None
        except Exception as e:
            print(f"WARNING: could not extract a fixed batch for TRAIN.SAVE_TRAIN_PREDS_FREQ ({e}). Disabling it.")
            self.cfg.defrost()
            self.cfg.TRAIN.SAVE_TRAIN_PREDS_FREQ = -1
            self.cfg.freeze()
            return

        self._train_pred_sample_batch = images
        out_dir = self.cfg.PATHS.TRAIN_PRED_SAMPLES
        images_np = images.cpu().numpy() if torch.is_tensor(images) else np.asarray(images)
        self._train_pred_sample_images_np = images_np
        self._train_pred_sample_targets_np = None
        self._train_pred_sample_targets_raw = None
        save_tif(images_np, os.path.join(out_dir, "input"), verbose=False)
        try:
            targets_np = None
            if targets is not None:
                targets_np = targets.cpu().numpy() if torch.is_tensor(targets) else np.asarray(targets)
                self._train_pred_sample_targets_raw = targets_np
            targets_np = self._train_pred_shown_targets(images_np, targets_np)
            if targets_np is not None and targets_np.ndim == images_np.ndim:
                save_tif(targets_np, os.path.join(out_dir, "gt"), verbose=False)
                self._train_pred_sample_targets_np = targets_np
        except Exception as e:
            print(f"WARNING: could not save ground-truth preview for TRAIN.SAVE_TRAIN_PREDS_FREQ ({e})")

        # A first prediction gives the number of output channels
        n_pred = 0
        try:
            pred_np = self._train_pred_raw_to_numpy(self._predict_train_pred_batch())
            n_pred = pred_np.shape[-1] if pred_np is not None else 0
        except Exception as e:
            print(f"WARNING: could not predict the training prediction samples ({e})")
        targets_np = self._train_pred_sample_targets_np
        panels = self._train_pred_preview_spec(
            images_np.shape[-1], targets_np.shape[-1] if targets_np is not None else None, n_pred
        )
        self._train_pred_preview = {
            "panels": panels,
            "rows": build_preview_rows(panels["input"], panels["gt"], panels["pred"]),
            "columns": self._train_pred_columns(),
        }

        names = [self._train_pred_sample_name(dataset, i) for i in sample_ids]
        info = {
            "workflow": self.cfg.PROBLEM.TYPE,
            "ndim": self.cfg.PROBLEM.NDIM,
            # Same zero-padding as save_tif
            "samples": [
                {"file": str(k).zfill(len(str(len(images_np)))) + ".tif", "image": names[k] if k < len(names) else None}
                for k in range(len(images_np))
            ],
            **self._train_pred_preview,
            "label_colors": PREVIEW_LABEL_COLORS,
        }
        self._train_pred_samples_info(info)
        try:
            tmp = os.path.join(out_dir, "samples.json.tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(info, f, indent=2)
            os.replace(tmp, os.path.join(out_dir, "samples.json"))
        except Exception as e:
            print(f"WARNING: could not save the description of the training prediction samples ({e})")
        print(
            f"Tracking {len(images_np)} fixed sample(s) for periodic training predictions "
            f"(every {self.cfg.TRAIN.SAVE_TRAIN_PREDS_FREQ} epochs) in: {out_dir}"
            + (f" (from: {', '.join(str(x) for x in names)})" if names else "")
        )

    # Samples considered to choose the ones followed by 'TRAIN.SAVE_TRAIN_PREDS_FREQ', and the time spent reading them
    # at most (they are read as in training, which with big images not loaded in memory takes a while)
    TRAIN_PRED_CANDIDATES = 32
    TRAIN_PRED_PICK_SECONDS = 15

    def _pick_train_pred_samples(self, dataset, n: int) -> Tuple[List[int], List[Any]]:
        """
        The ``n`` samples to follow in the training predictions: the most informative (see
        :meth:`_select_train_pred_samples`) among up to ``TRAIN_PRED_CANDIDATES`` spread over the dataset, so they
        show what the model learns (e.g. foreground, not only background). Returns their indexes in the dataset
        and their items, in dataset order.
        """
        total = len(dataset)
        candidates = sorted({int(i) for i in np.linspace(0, total - 1, min(total, max(n, self.TRAIN_PRED_CANDIDATES)))})
        start = time.time()
        ids, items = [], []
        for i in candidates:
            ids.append(i)
            items.append(dataset[i])
            if len(items) >= n and time.time() - start > self.TRAIN_PRED_PICK_SECONDS:
                break
        try:
            chosen = sorted(self._select_train_pred_samples(items, n))
        except Exception as e:
            print(f"WARNING: could not choose the training prediction samples ({e}). Using the first ones")
            chosen = list(range(min(n, len(items))))
        return [ids[k] for k in chosen], [items[k] for k in chosen]

    def _select_train_pred_samples(self, items: List[Any], n: int) -> List[int]:
        """
        Positions in ``items`` (dataset items, i.e. ``(input, target)``) of the ``n`` samples to follow. By default
        the ones whose target varies the most (mean standard deviation of its channels): a mask with foreground and
        background, or with several classes, before one with only background, and a detailed image before a flat one.
        Without targets, the input's.
        """
        def variation(x) -> float:
            a = x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
            a = a.astype(np.float32, copy=False)
            if a.ndim == 0 or a.size == 0:
                return 0.0
            return float(np.mean([np.std(a[..., c]) for c in range(a.shape[-1])]))

        scores = []
        for item in items:
            target = item[1] if isinstance(item, (tuple, list)) and len(item) > 1 else None
            has_target = target is not None and (torch.is_tensor(target) or isinstance(target, np.ndarray)) and target.ndim > 1
            scores.append(variation(target if has_target else item[0]))
        return sorted(range(len(items)), key=lambda k: -scores[k])[:n]

    @staticmethod
    def _train_pred_sample_name(dataset, index: int) -> Optional[str]:
        """File name of the image the ``index``-th sample of ``dataset`` is extracted from, if known."""
        try:
            X = dataset.X
            sample = X.sample_list[index % len(X.sample_list)]
            return os.path.basename(X.dataset_info[sample.fid].path)
        except Exception:
            return None

    def _train_pred_samples_info(self, info: Dict):
        """Add workflow-specific entries to samples.json."""
        pass

    def _train_pred_shown_targets(self, images_np: NDArray, targets_np: Optional[NDArray]) -> Optional[NDArray]:
        """What the GT column of the training prediction samples shows (default: the targets)."""
        return targets_np

    def _train_pred_columns(self) -> Dict[str, Dict[str, str]]:
        """
        Columns ("input"/"gt") that show something else than their default: ``{"title": str, "info": str}`` each,
        the info explaining it to the user (e.g. ``{"gt": {"title": "Masked input", "info": "..."}}``).
        """
        return {}

    def _predict_train_pred_batch(self):
        """Predict the fixed batch in eval mode with a fixed seed (same MAE mask every epoch), restoring the RNG."""
        was_training = self.model.training
        self.model.eval()
        cuda = [torch.cuda.current_device()] if self.device.type == "cuda" else []
        try:
            with torch.no_grad(), torch.random.fork_rng(devices=cuda):
                torch.manual_seed(0)
                return self.model_call_func(self._train_pred_sample_batch, is_train=False)
        finally:
            if was_training:
                self.model.train(True)

    def _save_train_pred_samples(self, epoch: int):
        """Re-predict the fixed sample batch and save the current prediction to disk."""
        try:
            pred_raw = self._predict_train_pred_batch()
            out_dir = os.path.join(self.cfg.PATHS.TRAIN_PRED_SAMPLES, "pred_epoch_{:04d}".format(epoch + 1))
            pred_np = self._train_pred_raw_to_numpy(pred_raw)
            if pred_np is not None:
                save_tif(pred_np, out_dir, verbose=False)
            self._save_train_pred_extra(pred_raw, out_dir)

            if self.cfg.TRAIN.SAVE_TRAIN_PREDS_SHOW:
                self._display_train_pred_samples(epoch, pred_np, self._train_pred_sample_captions(pred_raw))
        except Exception as e:
            print(f"WARNING: could not save training prediction preview at epoch {epoch + 1} ({e})")

    def _train_pred_raw_to_numpy(self, pred_raw) -> Optional[NDArray]:
        """Raw model output as a numpy array (class head appended as last channels), or None to skip it."""
        if isinstance(pred_raw, dict):
            if "pred" in pred_raw and "class" in pred_raw and pred_raw["class"].shape[2:] == pred_raw["pred"].shape[2:]:
                pred_raw = torch.cat([pred_raw["pred"], pred_raw["class"]], dim=1)
            else:
                pred_raw = pred_raw["pred"] if "pred" in pred_raw else next(iter(pred_raw.values()))
        elif isinstance(pred_raw, list):
            pred_raw = pred_raw[0]
        return to_numpy_format(pred_raw, self.axes_order_back)

    def _save_train_pred_extra(self, pred_raw, out_dir: str):
        """Save non-image predictions (e.g. classification scores) in ``out_dir``."""
        pass

    def _train_pred_sample_captions(self, pred_raw) -> Optional[List[str]]:
        """Notebook caption per tracked sample, or None."""
        return None

    def _train_pred_output_channels(self, n_pred: int) -> Tuple[Optional[List[str]], int]:
        """Names of the prediction channels (None if unknown) and number of trailing class-head channels."""
        class_ch = 0
        if getattr(self, "separated_class_channel", False) and "class" in self.model_output_channel_info:
            class_ch = self.model_output_channels[self.model_output_channel_info.index("class")]
        names = parse_model_output_channel_names(self.model_output_channel_info)
        if len(names) + class_ch == n_pred:
            return names + ["class"] * class_ch, class_ch
        if 0 < class_ch < n_pred:
            return None, class_ch
        return None, 0

    def _train_pred_value_ranges(self, n_pred: int) -> List[Optional[Tuple[float, float]]]:
        """Value range of each prediction channel, from its activation."""
        if len(self.head_activations) != n_pred or not self.apply_activations:
            return [None] * n_pred
        return [activation_value_range(a) for a in self.head_activations]

    def _train_pred_gt_channel_names(self, n_gt: int, n_pred: int) -> Optional[List[str]]:
        """Names of the GT channels (None if unknown): the prediction ones with the class head as one channel."""
        names, class_ch = self._train_pred_output_channels(n_pred)
        if names is None:
            return None
        names = names[: len(names) - class_ch] + (["class"] if class_ch else [])
        return names if len(names) == n_gt else None

    def _train_pred_preview_spec(self, n_input: int, n_gt: Optional[int], n_pred: int) -> Dict[str, List[Dict]]:
        """
        Preview panels (see :func:`build_preview_spec`) of the input, GT and prediction, used by the notebook
        display and saved in samples.json (read by the Fiji plugin). Default: input composite, prediction
        split per channel with the class head as one labels panel.
        """
        pred_names, class_ch = self._train_pred_output_channels(n_pred)
        pred = build_preview_spec(
            n_pred, "split", class_channels=class_ch, channel_names=pred_names,
            value_ranges=self._train_pred_value_ranges(n_pred),
        )
        gt: List[Dict] = []
        if n_gt:
            gt = build_preview_spec(n_gt, "split", channel_names=self._train_pred_gt_channel_names(n_gt, n_pred))
            gt = self._match_gt_preview_to_pred(gt, pred)
        return {"input": build_preview_spec(n_input, "composite"), "gt": gt, "pred": pred}

    def _composite_preview_spec(self, n_input: int, n_gt: Optional[int], n_pred: int) -> Dict[str, List[Dict]]:
        """Input, GT and prediction as composite images."""
        pred = build_preview_spec(n_pred, "composite", value_ranges=self._train_pred_value_ranges(n_pred))
        gt = self._match_gt_preview_to_pred(build_preview_spec(n_gt, "composite"), pred) if n_gt else []
        return {"input": build_preview_spec(n_input, "composite"), "gt": gt, "pred": pred}

    @staticmethod
    def _match_gt_preview_to_pred(gt: List[Dict], pred: List[Dict]) -> List[Dict]:
        """Give GT panels the mode/range of the prediction panel with the same key."""
        by_key = {p["key"]: p for p in pred}
        for g in gt:
            p = by_key.get(g["key"])
            if g["key"] in ("class", "instances") or (p is not None and p["mode"] == "labels"):
                g["mode"], g["range"] = "labels", None
            elif p is not None and g["mode"] == p["mode"]:
                g["range"] = p["range"]
        return gt

    def _display_train_pred_samples(self, epoch: int, pred_np: Optional[NDArray], captions: Optional[List[str]] = None):
        """
        Render the tracked sample(s) inline (input | GT | prediction per row). Jupyter/Colab only; any failure
        disables 'TRAIN.SAVE_TRAIN_PREDS_SHOW'.
        """
        try:
            from IPython import get_ipython
            from IPython.display import display
            from ipykernel.zmqshell import ZMQInteractiveShell
            import matplotlib.pyplot as plt

            # isinstance, not a class-name check: Colab's shell subclasses ZMQInteractiveShell.
            shell = get_ipython()
            if not isinstance(shell, ZMQInteractiveShell):
                raise RuntimeError("no notebook frontend available")

            images_np = self._train_pred_sample_images_np
            targets_np = self._train_pred_sample_targets_np
            panels = self._train_pred_preview["panels"]
            rows = self._train_pred_preview["rows"]
            is_3d = self.cfg.PROBLEM.NDIM == "3D"
            n_samples = len(images_np)

            def mid_slice(img: NDArray) -> NDArray:
                return img[img.shape[0] // 2] if is_3d else img

            titles = {k: v["title"] for k, v in self._train_pred_preview.get("columns", {}).items()}
            columns = [("input", images_np, titles.get("input", "input"))]
            if targets_np is not None and panels["gt"]:
                columns.append(("gt", targets_np, titles.get("gt", "GT")))
            if pred_np is not None and panels["pred"]:
                columns.append(("pred", pred_np, f"epoch {epoch + 1}"))

            nrows = n_samples * len(rows)
            ncols = len(columns)
            fig, axes = plt.subplots(nrows, ncols, figsize=(3 * ncols, 3 * nrows), squeeze=False)
            for ax in axes.ravel():
                ax.axis("off")
            for i in range(n_samples):
                for r, row in enumerate(rows):
                    for c, (kind, data, header) in enumerate(columns):
                        if row[kind] is None:
                            continue
                        panel = panels[kind][row[kind]]
                        img = render_preview_panel(mid_slice(data[i]), panel)
                        ax = axes[i * len(rows) + r][c]
                        if img.ndim == 2:
                            vmin, vmax = panel["range"] if panel["range"] is not None else (None, None)
                            ax.imshow(img, cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest")
                        else:
                            ax.imshow(img, interpolation="nearest")
                        title = " ".join(t for t in (f"s{i}" if n_samples > 1 else "", header, panel["title"]) if t)
                        if kind == "input" and captions is not None and i < len(captions):
                            title += "\n" + captions[i]
                        ax.set_title(title, fontsize=8)
            fig.suptitle(f"Epoch {epoch + 1}")
            fig.tight_layout(rect=(0, 0, 1, 0.96))

            display(fig)
            plt.close(fig)
        except Exception as e:
            print(f"WARNING: TRAIN.SAVE_TRAIN_PREDS_SHOW could not render inline ({e}). Disabling it.")
            self.cfg.defrost()
            self.cfg.TRAIN.SAVE_TRAIN_PREDS_SHOW = False
            self.cfg.freeze()

    def train(self):
        """Training phase."""
        self.load_train_data()
        if not self.model_prepared:
            self.prepare_model()
        self.prepare_train_generators()
        self.prepare_logging_tool()
        self.early_stopping = build_callbacks(self.cfg)
        if self.cfg.TRAIN.SAVE_TRAIN_PREDS_FREQ != -1 and is_main_process():
            self._prepare_train_pred_sample_batch()

        assert (
            self.start_epoch is not None and self.model is not None and self.model_without_ddp is not None and self.loss
        )
        assert isinstance(self.start_epoch, int), "'start_epoch' should be an integer"
        self.optimizer, self.lr_scheduler = prepare_optimizer(
            self.cfg, self.model_without_ddp, len(self.train_generator)
        )

        contrast_init_iter = 0
        if self.cfg.LOSS.CONTRAST.ENABLE:
            self.memory_bank = MemoryBank(
                num_classes=self.gt_channels_expected,
                memory_size = self.cfg.LOSS.CONTRAST.MEMORY_SIZE,
                feature_dims = self.cfg.LOSS.CONTRAST.PROJ_DIM,
                network_stride = self.network_stride,
                pixel_update_freq=self.cfg.LOSS.CONTRAST.PIXEL_UPD_FREQ,
                device = self.device,
                ignore_index = self.cfg.LOSS.IGNORE_INDEX,
            )
            self.memory_bank.to(self.device)
            # When to activate the contrastive loss
            contrast_init_iter = self.cfg.LOSS.CONTRAST.MEMORY_SIZE
            if self.cfg.TRAIN.LR_SCHEDULER.NAME == "warmupcosine":
                contrast_init_iter += self.cfg.TRAIN.LR_SCHEDULER.WARMUP_COSINE_DECAY_EPOCHS
        
        print("#####################")
        print("#  TRAIN THE MODEL  #")
        print("#####################")

        print(f"Start training in epoch {self.start_epoch+1} - Total: {self.cfg.TRAIN.EPOCHS}")
        start_time = time.time()
        self.val_best_metric = np.zeros(len(self.train_metric_names), dtype=np.float32)
        self.val_best_loss = np.inf
        total_iters = 0
        for epoch in range(self.start_epoch, self.cfg.TRAIN.EPOCHS):
            print("~~~ Epoch {}/{} ~~~\n".format(epoch + 1, self.cfg.TRAIN.EPOCHS))
            e_start = time.time()

            # A new order of the samples each epoch (the same in every process when distributed)
            batch_sampler = getattr(self.train_generator, "batch_sampler", None)
            if hasattr(batch_sampler, "set_epoch"):  # e.g. foreground oversampling's
                batch_sampler.set_epoch(epoch)  # type: ignore
            elif self.args.distributed:
                self.train_generator.sampler.set_epoch(epoch)  # type: ignore
            # Epoch-dependent losses
            if isinstance(self.loss, torch.nn.Module):
                for module in self.loss.modules():
                    if hasattr(module, "set_epoch"):
                        module.set_epoch(epoch)
            if self.log_writer:
                self.log_writer.set_step(epoch * self.num_training_steps_per_epoch)

            # Train
            train_stats, iterations_done = train_one_epoch(
                self.cfg,
                model=self.model,
                model_call_func=self.model_call_func,
                loss_function=self.loss,
                metric_function=self.metric_calculation,
                prepare_targets=self.prepare_targets,
                data_loader=self.train_generator,
                optimizer=self.optimizer,
                device=self.device,
                epoch=epoch,
                log_writer=self.log_writer,
                lr_scheduler=self.lr_scheduler,
                verbose=self.cfg.TRAIN.VERBOSE,
                memory_bank=self.memory_bank,
                total_iters=total_iters,
                contrast_warmup_iters=contrast_init_iter,
                loss_names=self.loss_names,
            )
            total_iters += iterations_done

            # Save checkpoint
            if self.cfg.MODEL.SAVE_CKPT_FREQ != -1:
                if (
                    (epoch + 1) % self.cfg.MODEL.SAVE_CKPT_FREQ == 0
                    or epoch + 1 == self.cfg.TRAIN.EPOCHS
                    and is_main_process()
                ):
                    save_model(
                        output_dir=self.cfg.PATHS.CHECKPOINT,
                        cfg=self.cfg,
                        biapy_version=biapy.__version__,
                        jobname=self.job_identifier,
                        model_without_ddp=self.model_without_ddp,
                        optimizer=self.optimizer,
                        epoch=epoch + 1,
                        model_build_kwargs=self.model_build_kwargs,
                        extension=self.cfg.MODEL.OUT_CHECKPOINT_FORMAT,
                    )

            # Save/show a preview of the model's predictions
            if self.cfg.TRAIN.SAVE_TRAIN_PREDS_FREQ != -1 and is_main_process():
                if (epoch + 1) % self.cfg.TRAIN.SAVE_TRAIN_PREDS_FREQ == 0 or epoch + 1 == self.cfg.TRAIN.EPOCHS:
                    self._save_train_pred_samples(epoch)

            # Validation
            if self.val_generator:
                self.in_val_epoch = True
                try:
                    test_stats = evaluate(
                        self.cfg,
                        model=self.model,
                        model_call_func=self.model_call_func,
                        loss_function=self.loss,
                        metric_function=self.metric_calculation,
                        prepare_targets=self.prepare_targets,
                        epoch=epoch,
                        data_loader=self.val_generator,
                        lr_scheduler=self.lr_scheduler,
                        memory_bank=self.memory_bank,
                        loss_names=self.loss_names,
                    )
                finally:
                    self.in_val_epoch = False

                # Save checkpoint is val loss improved
                if test_stats["loss"] < self.val_best_loss:
                    f = os.path.join(
                        self.cfg.PATHS.CHECKPOINT,
                        "{}-checkpoint-best.pth".format(self.job_identifier),
                    )
                    print(
                        "Val loss improved from {} to {}, saving model to {}".format(
                            self.val_best_loss, test_stats["loss"], f
                        )
                    )
                    m = " "
                    for i in range(len(self.val_best_metric)):
                        self.val_best_metric[i] = test_stats[self.train_metric_names[i]]
                        m += f"{self.train_metric_names[i]}: {self.val_best_metric[i]:.4f} "
                    self.val_best_loss = test_stats["loss"]

                    if is_main_process():
                        self.checkpoint_path = save_model(
                            output_dir=self.cfg.PATHS.CHECKPOINT,
                            cfg=self.cfg,
                            biapy_version=biapy.__version__,
                            jobname=self.job_identifier,
                            model_without_ddp=self.model_without_ddp,
                            optimizer=self.optimizer,
                            epoch="best",
                            model_build_kwargs=self.model_build_kwargs,
                            extension=self.cfg.MODEL.OUT_CHECKPOINT_FORMAT,
                        )
                print(f"[Val] best loss: {self.val_best_loss:.4f} best " + m)

                # Store validation stats
                if self.log_writer:
                    self.log_writer.update(test_loss=test_stats["loss"], head="perf", step=epoch)
                    for i in range(len(self.train_metric_names)):
                        self.log_writer.update(
                            head="perf",
                            step=epoch,
                            **{"test_" + self.train_metric_names[i]: test_stats[self.train_metric_names[i]]},
                        )

                log_stats = {
                    **{f"train_{k}": v for k, v in train_stats.items()},
                    **{f"test_{k}": v for k, v in test_stats.items()},
                    "epoch": epoch,
                }
            else:
                log_stats = {
                    **{f"train_{k}": v for k, v in train_stats.items()},
                    "epoch": epoch,
                }

            # Write statistics in the logging file
            if is_main_process():
                # Log epoch stats
                if self.log_writer:
                    self.log_writer.flush()
                with open(self.log_file, mode="a", encoding="utf-8") as f:
                    f.write(json.dumps(log_stats) + "\n")

                # Create training plot
                for loss_name in self.loss_names:
                    self.plot_values[loss_name].append(train_stats[loss_name])
                    if self.val_generator:
                        self.plot_values[f"val_{loss_name}"].append(test_stats[loss_name])              
                for i in range(len(self.train_metric_names)):
                    self.plot_values[self.train_metric_names[i]].append(train_stats[self.train_metric_names[i]])
                    if self.val_generator:
                        self.plot_values["val_" + self.train_metric_names[i]].append(
                            test_stats[self.train_metric_names[i]]
                        )
                if (epoch + 1) % self.cfg.LOG.CHART_CREATION_FREQ == 0:
                    create_plots(
                        self.plot_values,
                        self.train_metric_names,
                        self.loss_names,
                        self.job_identifier,
                        self.cfg.PATHS.CHARTS,
                    )

            if self.val_generator and self.early_stopping:
                self.early_stopping(test_stats["loss"])
                if self.early_stopping.early_stop:
                    print("Early stopping")
                    break

            e_end = time.time()
            t_epoch = e_end - e_start
            print(
                "[Time] {} {}/{}\n".format(
                    time_text(t_epoch),
                    time_text(e_end - start_time),
                    time_text((e_end - start_time) + (t_epoch * (self.cfg.TRAIN.EPOCHS - epoch))),
                )
            )

        total_time = time.time() - start_time
        self.total_training_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print("Training time: {}".format(self.total_training_time_str))

        self.train_metrics_message += ("Train loss: {}\n".format(train_stats["loss"]))
        for i in range(len(self.train_metric_names)):
            self.train_metrics_message += ("Train {}: {}\n".format(self.train_metric_names[i], train_stats[self.train_metric_names[i]]))
        if self.val_generator:
            self.train_metrics_message += ("Validation loss: {}\n".format(self.val_best_loss))
            for i in range(len(self.train_metric_names)):
                self.train_metrics_message += ("Validation {}: {}\n".format(self.train_metric_names[i], self.val_best_metric[i]))

        if self.train_metrics_message != "":
            for line in self.train_metrics_message.split("\n"):
                print(line)
        print("Finished Training")

        if is_dist_avail_and_initialized():
            print(f"[Rank {get_rank()} ({os.getpid()})] Process waiting (train finished, step 1) . . . ")
            dist.barrier()

        # After training, clear CHECKPOINT_FILE so subsequent loads (BMZ prep, test phase)
        # use the job's checkpoint directory instead of the fine-tuning source file.
        if self.cfg.PATHS.CHECKPOINT_FILE != "":
            self.cfg.merge_from_list(["PATHS.CHECKPOINT_FILE", ""])

        # Save output sample to export the model to BMZ
        self.latest_checkpoint_loaded = False
        if "test_output" not in self.bmz_config:
            assert self.model_without_ddp
            self.model_without_ddp.eval()
            # Load best checkpoint on validation to ensure it
            _, self.checkpoint_path = load_model_checkpoint(
                cfg=self.cfg,
                jobname=self.job_identifier,
                model_without_ddp=self.model_without_ddp,
                device=self.device,
                skip_unmatched_layers=self.cfg.MODEL.SKIP_UNMATCHED_LAYERS,
            )
            self.latest_checkpoint_loaded = True

            # Save BMZ input/output so the user could export the model to BMZ later
            self.prepare_bmz_data(self.bmz_config["test_input"])

        self.destroy_train_data()

    def load_test_data(self, image=None, gt=None):
        """
        Load test data. If ``image`` (NDArray) is given, build the test dataset from it
        in memory (via :func:`prepare_in_memory_test_data`) instead of ``DATA.TEST.PATH``;
        ``gt`` is the optional in-memory ground truth.
        """
        print("######################")
        print("#   LOAD TEST DATA   #")
        print("######################")

        self.X_test, self.Y_test = None, None

        if image is not None:
            print("Building test data from an in-memory image (skipping disk read)")
            (
                self.X_test,
                self.Y_test,
                self.test_filenames,
            ) = prepare_in_memory_test_data(
                image=image,
                gt=gt if self.use_gt else None,
                is_3d=(self.cfg.PROBLEM.NDIM == "3D"),
            )
            return

        if self.cfg.DATA.TEST.USE_VAL_AS_TEST:
            print("Loading train data information to extract the validation to be used as test")
            self.cfg.merge_from_list(["DATA.TRAIN.IN_MEMORY", False, "DATA.VAL.IN_MEMORY", False])
            self.load_train_data()
            self.X_test = self.X_val.copy()
            if self.Y_val:
                self.Y_test = self.Y_val.copy()
        else:
            # Paths to the raw and gt within the Zarr file. Only used when 'DATA.TEST.INPUT_ZARR_MULTIPLE_DATA' is True.
            test_zarr_data_information = None
            if self.cfg.DATA.TEST.INPUT_ZARR_MULTIPLE_DATA:
                # Synapses take their ground truth from the raw data file (CREMI layout)
                use_gt_path = not (
                    self.cfg.PROBLEM.TYPE == "INSTANCE_SEG" and self.cfg.PROBLEM.INSTANCE_SEG.TYPE == "synapses"
                )
                test_zarr_data_information = {
                    "raw_path": self.cfg.DATA.TEST.INPUT_ZARR_MULTIPLE_DATA_RAW_PATH,
                    "gt_path": self.cfg.DATA.TEST.INPUT_ZARR_MULTIPLE_DATA_GT_PATH,
                    "use_gt_path": use_gt_path,
                }

            test_mask_path = self.cfg.DATA.TEST.GT_PATH
            if (
                self.cfg.PROBLEM.TYPE == "INSTANCE_SEG"
                and self.cfg.PROBLEM.INSTANCE_SEG.TYPE != "synapses"
                and self.cfg.DATA.TEST.INPUT_ZARR_MULTIPLE_DATA
            ):
                test_mask_path = self.cfg.DATA.TEST.PATH

            (
                self.X_test,
                self.Y_test,
                self.test_filenames,
            ) = load_and_prepare_test_data(
                test_path=self.cfg.DATA.TEST.PATH,
                test_mask_path=test_mask_path if self.use_gt else None,
                multiple_raw_images=(
                    self.cfg.PROBLEM.TYPE == "IMAGE_TO_IMAGE"
                    and self.cfg.PROBLEM.IMAGE_TO_IMAGE.MULTIPLE_RAW_ONE_TARGET_LOADER
                ),
                test_zarr_data_information=test_zarr_data_information,
            )

            if self.cfg.DATA.TEST.RESOLUTION_FROM_JSON:
                set_test_file_resolutions(self.cfg, self.X_test)

    def destroy_test_data(self):
        """Delete test variable to release memory."""
        print("Releasing memory . . .")
        if "X_test" in locals() or "X_test" in globals():
            del self.X_test
        if "Y_test" in locals() or "Y_test" in globals():
            del self.Y_test
        if "test_generator" in locals() or "test_generator" in globals():
            del self.test_generator
        if "current_sample" in locals() or "current_sample" in globals():
            del self.current_sample

    def prepare_test_generators(self):
        """Prepare test data generator."""
        if self.cfg.TEST.ENABLE:
            print("############################")
            print("#  PREPARE TEST GENERATOR  #")
            print("############################")
            (
                self.test_generator, 
                test_input, 
                cover_raw, 
                cover_gt,
            ) = create_test_generator(
                cfg=self.cfg,
                X_test=self.X_test,
                Y_test=self.Y_test,
                norm_module=self.test_norm_module,
                complete_shape_mode=self.padding_type,
            )
            # Save BMZ data if not available
            if "cover_raw" not in self.bmz_config or "cover_gt" not in self.bmz_config:
                self.bmz_config["cover_raw"] = cover_raw
                self.bmz_config["cover_gt"] = cover_gt
            if "test_input" not in self.bmz_config:
                self.bmz_config["test_input"] = test_input

    def apply_model_activations(self, pred: torch.Tensor | Dict, training=False) -> torch.Tensor | Dict:
        """
        Apply the last activation (if any) to the model's output.

        Parameters
        ----------
        pred : Torch Tensor
            Predictions of the model.

        training : bool, optional
            To advice the function if this is being applied during training of inference. During training,
            ``ce_sigmoid`` activations will NOT be applied, as ``torch.nn.BCEWithLogitsLoss`` will apply
            ``Sigmoid`` automatically in a way that is more stable numerically
            (`ref <https://pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html>`_).

        Returns
        -------
        pred : Torch tensor
            Resulting predictions after applying last activation(s).
        """
        # Do not apply any activation when using masking as pretext task
        if (
            not self.apply_activations
            or (self.cfg.PROBLEM.TYPE == "SELF_SUPERVISED" and self.cfg.PROBLEM.SELF_SUPERVISED.PRETEXT_TASK.lower() == "masking")
        ):
            return pred

        # 1. Expand channel info to map 1-to-1 with every channel
        all_channel_info = []
        for i, c_info in enumerate(self.model_output_channel_info):
            for _ in range(self.model_output_channels[i]):
                # For semantic segmentation and classification problems, we consider that all the channels are "class" channels
                if self.cfg.PROBLEM.TYPE in ["SEMANTIC_SEG", "CLASSIFICATION"]:
                    c_info = "class"
                all_channel_info.append(c_info)

        def __apply_acts(tensor, acts, c_infos):
            if len(acts) == 0:
                return tensor

            out_slices = []

            # Find the exact index where "class" channels begin
            class_start_idx = len(c_infos)
            for i, info in enumerate(c_infos):
                if "class" in info.lower():
                    class_start_idx = i
                    break
            
            # --- PART A: Process standard channels ---
            # "ce_softmax" channels (e.g. discretized 'Db' bins) are not tagged as "class" but
            # still need a *joint* softmax over their whole group, not a per-channel one (softmax
            # over a lone channel is a no-op that always evaluates to 1.0). So, unlike the other
            # activations here, consecutive "ce_softmax" channels are grouped and processed together.
            part_a_end = min(class_start_idx, tensor.shape[1])
            i = 0
            while i < part_a_end:
                act_str = acts[i].lower()

                # Skip if linear, or if training and it's handled by the loss function
                if act_str == "linear" or (training and act_str in ["ce_sigmoid", "ce_softmax"]):
                    out_slices.append(tensor[:, i : i + 1, ...])
                    i += 1
                elif act_str == "ce_softmax":
                    j = i
                    while j < part_a_end and acts[j].lower() == "ce_softmax":
                        j += 1
                    act_fn = get_activation("softmax")
                    out_slices.append(act_fn(tensor[:, i:j, ...]))
                    i = j
                else:
                    clean_act = "sigmoid" if act_str == "ce_sigmoid" else act_str
                    act_fn = get_activation(clean_act)
                    out_slices.append(act_fn(tensor[:, i : i + 1, ...]))
                    i += 1

            # --- PART B: Process the entire "class" block (all at once) ---
            if class_start_idx < tensor.shape[1]:
                class_chunk = tensor[:, class_start_idx:, ...]
                act_str = acts[class_start_idx].lower()
                
                # Skip if linear, or if training and it's handled by the loss function
                if act_str == "linear" or (training and act_str in ["ce_sigmoid", "ce_softmax"]):
                    out_slices.append(class_chunk)
                else:
                    # Apply a single activation to the whole multidimensional block
                    clean_act = "softmax" if "softmax" in act_str else ("sigmoid" if act_str == "ce_sigmoid" else act_str)
                    act_fn = get_activation(clean_act)
                    out_slices.append(act_fn(class_chunk))

            return torch.cat(out_slices, dim=1) if out_slices else tensor

        # 2. Apply to inputs (handling both Dict and Tensor formats)
        if isinstance(pred, dict):
            pred_len = pred["pred"].shape[1]
            pred["pred"] = __apply_acts(pred["pred"], self.head_activations[:pred_len], all_channel_info[:pred_len])
            
            if "class" in pred:
                class_len = pred["class"].shape[1]
                pred["class"] = __apply_acts(pred["class"], self.head_activations[-class_len:], all_channel_info[-class_len:])
        else:
            pred = __apply_acts(pred, self.head_activations, all_channel_info)
            
        return pred

    @torch.no_grad()
    def test(self, image=None, gt=None):
        """
        Test/Inference step. If ``image`` (NDArray) is given, run inference on it in memory
        instead of the images under ``DATA.TEST.PATH`` (see :meth:`load_test_data`).
        """
        self.load_test_data(image=image, gt=gt)
        # A previous test() (e.g. an earlier predict()) left these filled, or turned them into arrays
        self.all_pred, self.all_gt, self.metrics_per_test_file = [], [], []
        if not self.model_prepared:
            self.prepare_model()
        self.prepare_test_generators()

        # Switch to evaluation mode
        assert self.model_without_ddp
        self.model_without_ddp.eval()

        # When not training was done
        if "test_output" not in self.bmz_config:
            # Save BMZ input/output so the user could export the model to BMZ later
            self.prepare_bmz_data(self.bmz_config["test_input"])

        # Load best checkpoint
        if self.cfg.TRAIN.ENABLE and not self.latest_checkpoint_loaded:
            self.start_epoch, self.checkpoint_path = load_model_checkpoint(
                cfg=self.cfg,
                jobname=self.job_identifier,
                model_without_ddp=self.model_without_ddp,
                device=self.device,
                skip_unmatched_layers=self.cfg.MODEL.SKIP_UNMATCHED_LAYERS,
            )

        # Check possible checkpoint problems
        if self.start_epoch == -1:
            raise ValueError("There was a problem loading the checkpoint. Test phase aborted!")

        image_counter = 0

        print("###############")
        print("#  INFERENCE  #")
        print("###############")
        print("Making predictions on test data . . .")

        # Reactivate prints to see each rank progress
        if self.cfg.TEST.BY_CHUNKS.ENABLE and self.cfg.PROBLEM.NDIM == "3D":
            setup_for_distributed(True)

        # Process all the images
        for i, self.current_sample in enumerate(self.test_generator):  # type: ignore
            # Per-file resolution override: from the OME-Zarr metadata or '_test_resolution_map' (see __init__).
            file_resolution = self._test_resolution_map.get(self.current_sample["X_filename"])
            ome_info = self.current_sample.get("X_ome")
            if ome_info is not None:
                report_ome_zarr_images(
                    {self.current_sample["X_filename"]: ome_info},
                    self.current_sample["X_dir"],
                    ["DATA.TEST.INPUT_IMG_AXES_ORDER", "DATA.TEST.INPUT_MASK_AXES_ORDER", "DATA.TEST.RESOLUTION"],
                )
                file_resolution = ome_info.resolution("ZYX" if self.cfg.PROBLEM.NDIM == "3D" else "YX")
            if file_resolution is not None:
                self.resolution = [1] + list(file_resolution) if self.cfg.PROBLEM.NDIM == "2D" else list(file_resolution)
            else:
                self.resolution = list(self._default_test_resolution)

            self.current_sample_metrics = {"file": self.current_sample["X_filename"]}
            self.f_numbers = [i]
            if "Y" not in self.current_sample:
                self.current_sample["Y"] = None

            # Decide whether to infer by chunks or not
            discarded = False
            if self.cfg.TEST.BY_CHUNKS.ENABLE and self.cfg.PROBLEM.NDIM == "3D":
                by_chunks = True
                x_path = os.path.join(self.current_sample["X_dir"], self.current_sample["X_filename"])
                if not is_chunked(x_path):
                    print(
                        "WARNING: You are not using an image format that can extract patches without loading it entirely into memory. "
                        "The image formats that support this are: '.hdf5', '.hdf', '.h5', '.zarr', '.n5' and Neuroglancer "
                        "precomputed volumes (CloudVolume format). "
                    )
            else:
                by_chunks = False

            if by_chunks:
                me = "[Rank {} ({})] Processing image (by chunks): {}".format(
                    get_rank(), os.getpid(), self.current_sample["X_filename"]
                )
                if "Y_filename" in self.current_sample:
                    me += " (GT: {})".format(self.current_sample["Y_filename"])
                print(me)
                self.process_test_sample_by_chunks()
            else:
                if is_main_process():
                    if self.cfg.PROBLEM.TYPE != "CLASSIFICATION":
                        me = "Processing image: {}".format(self.current_sample["X_filename"])
                        if "Y_filename" in self.current_sample:
                            me += " (GT: {})".format(self.current_sample["Y_filename"])
                        print(me)
                        print("Normalization used: {}".format(self.current_sample["X_norm"]))
                    discarded = self.process_test_sample()

            # If process_test_sample() returns True means that the sample was skipped due to filter set
            # up with: DATA.TEST.FILTER_SAMPLES
            if discarded:
                print(" Skipping image: {}".format(self.current_sample["X_filename"]))
            else:
                image_counter += 1

            self.metrics_per_test_file.append(self.current_sample_metrics)
            
        # Only enable print for the main rank again
        if self.cfg.TEST.BY_CHUNKS.ENABLE and self.cfg.PROBLEM.NDIM == "3D":
            setup_for_distributed(is_main_process())

        self.destroy_test_data()

        if is_main_process():
            self.after_all_images()

            print("#############")
            print("#  RESULTS  #")
            print("#############")
            print("The values below represent the averages across all test samples")
            if self.cfg.TRAIN.ENABLE:
                print("Epoch number: {}".format(len(self.plot_values["val_loss"])))
                print("Train time (s): {}".format(self.total_training_time_str))
                print("Train loss: {}".format(np.min(self.plot_values["loss"])))

                for i in range(len(self.train_metric_names)):
                    metric_name = FOREGROUND_METRIC_NAMES.get(self.train_metric_names[i], self.train_metric_names[i])
                    print(
                        "Train {}: {}".format(
                            metric_name,
                            (
                                np.max(self.plot_values[self.train_metric_names[i]])
                                if self.train_metric_best[i] == "max"
                                else np.min(self.plot_values[self.train_metric_names[i]])
                            ),
                        )
                    )
                print("Validation loss: {}".format(self.val_best_loss))
                for i in range(len(self.train_metric_names)):
                    metric_name = FOREGROUND_METRIC_NAMES.get(self.train_metric_names[i], self.train_metric_names[i])
                    print(
                        "Validation {}: {}".format(
                            metric_name,
                            self.val_best_metric[i],
                        )
                    )
            self.print_stats(image_counter)

    def _log_tta_once(self) -> bool:
        """
        Return ``True`` the first time it is called, ``False`` afterwards.

        Used to make :func:`ensemble_predictions` print which orientations it ended up using (and
        why it dropped any) once per run instead of once per patch.

        Returns
        -------
        bool
            Whether the TTA summary should be printed for this call.
        """
        if getattr(self, "_tta_logged", False):
            return False
        self._tta_logged = True
        return True

    def predict_batches_in_test(
        self, x_batch: NDArray, y_batch: Optional[NDArray], stats_name="per_crop", disable_tqdm: bool = False
    ) -> NDArray:
        """
        Predict data for the test phase.

        Parameters
        ----------
        x_batch : NDArray
            X data. Expected axes are: ``(num_patches, z, y, x, channels)`` for 3D and
            ``(num_patches, y, x, channels)`` for 2D.

        y_batch: NDArray
            Y data. Expected axes are: ``(num_patches, z, y, x, channels)`` for 3D and
            ``(num_patches, y, x, channels)`` for 2D.

        stats_name : str, optional
            Name of the statistics to save.

        disable_tqdm : bool, optional
            Whether to disable tqdm or not.

        Returns
        -------
        pred : NDArray
            Predicted batch.
        """
        if self.cfg.TEST.AUGMENTATION:
            for k in tqdm(range(x_batch.shape[0]), leave=False, disable=disable_tqdm):
                p = ensemble_predictions(
                    x_batch[k],
                    pred_func=self.model_call_func,
                    axes_order_back=self.axes_order_back,
                    axes_order=self.axes_order,
                    device=self.test_device,
                    ndim=2 if self.cfg.PROBLEM.NDIM == "2D" else 3,
                    batch_size_value=self.cfg.TRAIN.BATCH_SIZE,
                    mode=self.cfg.TEST.AUGMENTATION_MODE,
                    tta_spec=getattr(self, "tta_spec", None),
                    group=self.cfg.TEST.AUGMENTATION_GROUP,
                    verbose=self._log_tta_once(),
                )

                # Multi-head concatenation
                if isinstance(p, dict):
                    if "class" in p:
                        p = torch.cat((p["pred"], p["class"]), dim=1)
                    else:
                        p = p["pred"]

                # Calculate the metrics
                if y_batch is not None:                        
                    metric_values = self.metric_calculation(output=p, targets=np.expand_dims(y_batch[k],0), train=False)
                    for metric in metric_values:
                        if str(metric).lower() not in self.stats[stats_name]:
                            self.stats[stats_name][str(metric).lower()] = 0
                        self.stats[stats_name][str(metric).lower()] += metric_values[metric]
                self.stats["patch_by_batch_counter"] += 1

                p = to_numpy_format(p, self.axes_order_back)
                if "pred" not in locals():
                    pred = np.zeros((x_batch.shape[0],) + p.shape[1:], dtype=self.dtype)
                pred[k] = p
                if self.test_progress:
                    self.test_progress(k + 1, x_batch.shape[0])
        else:
            l = int(math.ceil(x_batch.shape[0] / self.cfg.TRAIN.BATCH_SIZE))
            for k in tqdm(range(l), leave=False, disable=disable_tqdm):
                top = (
                    (k + 1) * self.cfg.TRAIN.BATCH_SIZE
                    if (k + 1) * self.cfg.TRAIN.BATCH_SIZE < x_batch.shape[0]
                    else x_batch.shape[0]
                )
                p = self.model_call_func(x_batch[k * self.cfg.TRAIN.BATCH_SIZE : top])

                # Multi-head concatenation
                if isinstance(p, dict):
                    if "class" in p:
                        p = torch.cat((p["pred"], p["class"]), dim=1)
                    else:
                        p = p["pred"]

                # Calculate the metrics
                if y_batch is not None:
                    metric_values = self.metric_calculation(
                        output=p,
                        targets=y_batch[k * self.cfg.TRAIN.BATCH_SIZE : top],
                        train=False,
                    )
                    for metric in metric_values:
                        if str(metric).lower() not in self.stats[stats_name]:
                            self.stats[stats_name][str(metric).lower()] = 0
                        self.stats[stats_name][str(metric).lower()] += metric_values[metric]
                self.stats["patch_by_batch_counter"] += 1

                p = to_numpy_format(p, self.axes_order_back)
                if "pred" not in locals():
                    pred = np.zeros((x_batch.shape[0],) + p.shape[1:], dtype=self.dtype)
                pred[k * self.cfg.TRAIN.BATCH_SIZE : top] = p
                if self.test_progress:
                    self.test_progress(k + 1, l)

        return pred

    def prepare_bmz_data(self, img):
        """
        Prepare required data for exporting a model into BMZ.

        Parameters
        ----------
        img : 4D/5D Numpy array
            Image to save (unnormalized). The axes must be in Torch format already, i.e. ``(b,c,y,x)`` for 2D or
            ``(b,c,z,y,x)`` for 3D.
        """

        def _prepare_bmz_sample(sample_key, img, apply_norm=True):
            """
            Prepare a sample from the given ``img`` using the patch size in the configuration.
            
            It also saves the sample in ``self.bmz_config`` using the ``sample_key``.

            Parameters
            ----------
            sample_key : str
                Key to store the sample into. Must be one between: ``["test_input", "test_output"]``

            img : 4D/5D Numpy array
                Image to extract the sample from. The axes must be in Torch format already, i.e.
                ``(b,c,y,x)`` for 2D or ``(b,c,z,y,x)`` for 3D.
            """
            img = img.astype(np.float32)
            if len(img.shape) == 2:  # Classification
                self.bmz_config[sample_key] = img.copy()
            else:
                self.bmz_config[sample_key] = img[0].copy()

            # Ensure dimensions
            if self.cfg.PROBLEM.NDIM == "2D":
                if self.bmz_config[sample_key].ndim == 3:
                    self.bmz_config[sample_key] = np.expand_dims(self.bmz_config[sample_key], 0)
            else:  # 3D
                if self.bmz_config[sample_key].ndim == 4:
                    self.bmz_config[sample_key] = np.expand_dims(self.bmz_config[sample_key], 0)

            # Apply normalization
            if apply_norm:
                self.bmz_config[sample_key] = self.normalize_bmz_sample(self.bmz_config[sample_key])

        # Save test_input without the normalization if not already saved
        if "test_input" not in self.bmz_config:
            _prepare_bmz_sample("test_input", img, apply_norm=False)

        # Save test_input with the normalization
        if "test_input_norm" not in self.bmz_config:
            _prepare_bmz_sample("test_input_norm", img)

        # Model prediction
        assert isinstance(self.bmz_config["test_input_norm"], np.ndarray)
        pred, p_mask = self._bmz_model_output(self.bmz_config["test_input_norm"])

        # Save output
        _prepare_bmz_sample("test_output", pred.clone().cpu().detach().numpy().astype(np.float32), apply_norm=False)
        if "cover_gt" not in self.bmz_config or ("cover_gt" in self.bmz_config and self.bmz_config["cover_gt"] is None):
            if self.bmz_config["test_output"].ndim == 1:  # Classification
                self.bmz_config["cover_gt"] = self.bmz_config["test_output"].copy()
            elif self.cfg.PROBLEM.TYPE == "SELF_SUPERVISED" and self.cfg.PROBLEM.SELF_SUPERVISED.PRETEXT_TASK.lower() == "masking":
                self.bmz_config["cover_gt"] = p_mask[0].copy()
            else:
                self.bmz_config["cover_gt"] = self.bmz_config["test_output"].copy().transpose(0, *range(2, self.bmz_config["test_output"].ndim), 1)[0]
            if self.cfg.DATA.N_CLASSES > 2 and self.cfg.PROBLEM.TYPE == "SEMANTIC_SEG":
                self.bmz_config["cover_gt"] = np.expand_dims(np.argmax(self.bmz_config["cover_gt"], -1), -1)

    def normalize_bmz_sample(self, img: NDArray) -> NDArray:
        """
        Normalize an image as done to create the BMZ test data.

        Parameters
        ----------
        img : 4D/5D Numpy array
            Unnormalized image in Torch axes order, i.e. ``(b,c,y,x)`` for 2D or ``(b,c,z,y,x)`` for 3D.

        Returns
        -------
        img : 4D/5D Numpy array
            Normalized float32 image, with the same axes.
        """
        if self.cfg.PROBLEM.NDIM == "2D":
            # Transpose to (b,y,x,c) for normalization and back to (b,c,y,x) after
            img, bmz_norm_used = normalize_image(img.transpose(0, 2, 3, 1), self.norm_module)
            img = img.astype(np.float32).transpose(0, 3, 1, 2)
        else:
            # Transpose to (b,z,y,x,c) for normalization and back to (b,c,z,y,x) after
            img, bmz_norm_used = normalize_image(img.transpose(0, 2, 3, 4, 1), self.norm_module)
            img = img.astype(np.float32).transpose(0, 4, 1, 2, 3)
        print("Normalization used in when creating BMZ data: {}".format(bmz_norm_used))
        return img

    @torch.no_grad()
    def _bmz_model_output(self, img_norm: NDArray) -> Tuple[torch.Tensor, Optional[NDArray]]:
        """
        Run the model over a normalized image as done to create the BMZ test output (activations included).

        Parameters
        ----------
        img_norm : 4D/5D Numpy array
            Normalized image in Torch axes order.

        Returns
        -------
        pred : Torch tensor
            Model output.

        p_mask : Numpy array or None
            Masked input of the MAE pretext task, ``None`` otherwise.
        """
        # The model without DDP: when exporting, only the main process runs it
        assert self.model_without_ddp
        model = self.model_without_ddp
        x = torch.from_numpy(img_norm).to(self.device)
        pred = model(x)
        p_mask = None

        # MAE
        if isinstance(pred, dict) and "mask" in pred:
            pred = self.apply_model_activations(pred)
            assert isinstance(pred, dict), "The model output should be a dictionary containing 'pred' and 'mask' for the MAE pretext task."
            assert "pred" in pred and "mask" in pred, "The model output should contain 'pred' and 'mask' for the MAE pretext task."
            mask = pred["mask"]
            pred = pred["pred"]
            pred, p_mask, _ = model.save_images(x, pred, mask, self.dtype)  # type: ignore

            # We call MAE again with "return_just_preds" that sets a seed in the random masking to ensure that the same mask is applied here 
            # and in the BMZ exported model. If not BMZ check will crash reproducing the output 
            pred = model(x, return_just_preds=True)
        else:
            pred = self.apply_model_activations(pred)
            # Multi-head concatenation
            if isinstance(pred, dict):
                if "class" in pred:
                    pred = torch.cat((pred["pred"], torch.argmax(pred["class"], dim=1).unsqueeze(1)), dim=1)
                else:
                    pred = pred["pred"]
        return pred, p_mask

    def predict_bmz_sample(self, img: NDArray) -> NDArray:
        """
        Predict an image as done to create the BMZ test output (BiaPy's normalization, the model and its
        activations), without storing anything. Used for BMZ test inputs not created by BiaPy, e.g. the original
        one of a fine-tuned BMZ model.

        Parameters
        ----------
        img : 4D/5D Numpy array
            Unnormalized image in Torch axes order, i.e. ``(b,c,y,x)`` for 2D or ``(b,c,z,y,x)`` for 3D.

        Returns
        -------
        pred : 4D/5D Numpy array
            float32 prediction in Torch axes order.
        """
        pred, _ = self._bmz_model_output(self.normalize_bmz_sample(img.astype(np.float32)))
        return pred.cpu().numpy().astype(np.float32)

    def apply_roi_mask(self, pred: NDArray) -> NDArray:
        """
        Zero out the prediction outside the ROI mask set in ``DATA.TEST.ROI_MASK``, if enabled.

        Only used in the normal inference. The "by chunks" one discards the patches outside the ROI
        instead (see ``chunked_test_pair_data_generator``).

        Parameters
        ----------
        pred : NDArray
            Prediction of the sample being processed. E.g. ``(b, y, x, c)`` for 2D or
            ``(b, z, y, x, c)`` for 3D (the batch axis is optional).

        Returns
        -------
        NDArray
            Prediction with everything outside the ROI set to 0, or ``pred`` untouched if no ROI
            mask was set.
        """
        if not self.cfg.DATA.TEST.ROI_MASK.ENABLE:
            return pred

        is_3d = self.cfg.PROBLEM.NDIM == "3D"
        filename = self.current_sample["X_filename"]
        # Reuse the mask of the sample along the steps that mask its prediction
        if getattr(self, "_roi_mask_filename", None) != filename:
            spatial_shape = pred.shape[-4:-1] if is_3d else (1,) + pred.shape[-3:-1]
            self._roi_mask = load_roi_mask(
                self.cfg.DATA.TEST.ROI_MASK.PATH,
                data_shape_zyx=spatial_shape,
                sample_filename=filename,
                axes_order=self.cfg.DATA.TEST.ROI_MASK.AXES_ORDER or ("ZYX" if is_3d else "YX"),
                is_3d=is_3d,
                verbose=self.cfg.TEST.VERBOSE,
            )
            self._roi_mask_filename = filename

        return self._roi_mask.apply(pred)

    def process_test_sample(self):
        """Process a sample in the inference phase."""
        # Skip processing image
        if "discard" in self.current_sample and self.current_sample["discard"]:
            return True
            
        #################
        ### PER PATCH ###
        #################
        if not self.cfg.TEST.FULL_IMG or self.cfg.PROBLEM.NDIM == "3D":
            if not self.cfg.TEST.REUSE_PREDICTIONS:
                original_data_shape = self.current_sample["X"].shape

                # Crop if necessary. With 'DATA.TEST.FORCE_PADDING' also images of the patch size, so they get the
                # padding too
                tile_sample = self.current_sample["X"].shape[1:-1] != self.cfg.DATA.PATCH_SIZE[:-1] or (
                    self.cfg.DATA.TEST.FORCE_PADDING and any(p > 0 for p in self.cfg.DATA.TEST.PADDING)
                )
                if tile_sample:
                    # Copy X to be used later in full image
                    if self.cfg.PROBLEM.NDIM != "3D":
                        X_original = self.current_sample["X"].copy()

                    if (
                        self.current_sample["Y"] is not None
                        and self.current_sample["X"].shape[:-1] != self.current_sample["Y"].shape[:-1]
                    ):
                        raise ValueError(
                                "Image {} ({}) and mask {} ({}) differ in shape (without considering the channels, i.e. last dimension). "
                                "Please check the images.".format(
                                    self.current_sample["X"].shape, self.current_sample['X_filename'], 
                                    self.current_sample["Y"].shape, self.current_sample['Y_filename']
                            )
                        )

                    if self.cfg.PROBLEM.NDIM == "2D":
                        obj = crop_data_with_overlap(
                            self.current_sample["X"],
                            self.cfg.DATA.PATCH_SIZE,
                            data_mask=self.current_sample["Y"],
                            overlap=self.cfg.DATA.TEST.OVERLAP,
                            padding=self.cfg.DATA.TEST.PADDING,
                            verbose=self.cfg.TEST.VERBOSE,
                            pad_type=self.padding_type,
                        )
                        if self.current_sample["Y"] is not None:
                            self.current_sample["X"], self.current_sample["Y"], _ = obj  # type: ignore
                        else:
                            self.current_sample["X"], _ = obj  # type: ignore
                        del obj
                    else:
                        if self.cfg.TEST.REDUCE_MEMORY:
                            self.current_sample["X"], _ = crop_3D_data_with_overlap(  # type: ignore
                                self.current_sample["X"][0],
                                self.cfg.DATA.PATCH_SIZE,
                                overlap=self.cfg.DATA.TEST.OVERLAP,
                                padding=self.cfg.DATA.TEST.PADDING,
                                verbose=self.cfg.TEST.VERBOSE,
                                median_padding=self.cfg.DATA.TEST.MEDIAN_PADDING,
                                pad_type=self.padding_type,
                            )
                            if self.current_sample["Y"] is not None:
                                self.current_sample["Y"], _ = crop_3D_data_with_overlap(  # type: ignore
                                    self.current_sample["Y"][0],
                                    self.cfg.DATA.PATCH_SIZE[:-1] + (self.current_sample["Y"].shape[-1],),
                                    overlap=self.cfg.DATA.TEST.OVERLAP,
                                    padding=self.cfg.DATA.TEST.PADDING,
                                    verbose=self.cfg.TEST.VERBOSE,
                                    median_padding=self.cfg.DATA.TEST.MEDIAN_PADDING,
                                    pad_type=self.padding_type,
                                )
                        else:
                            if self.current_sample["Y"] is not None:
                                self.current_sample["Y"] = self.current_sample["Y"][0]
                            obj = crop_3D_data_with_overlap(
                                self.current_sample["X"][0],
                                self.cfg.DATA.PATCH_SIZE,
                                data_mask=self.current_sample["Y"],
                                overlap=self.cfg.DATA.TEST.OVERLAP,
                                padding=self.cfg.DATA.TEST.PADDING,
                                verbose=self.cfg.TEST.VERBOSE,
                                median_padding=self.cfg.DATA.TEST.MEDIAN_PADDING,
                                pad_type=self.padding_type,
                            )
                            if self.current_sample["Y"] is not None:
                                self.current_sample["X"], self.current_sample["Y"], _ = obj  # type: ignore
                            else:
                                self.current_sample["X"], _ = obj  # type: ignore
                            del obj

                pred = self.predict_batches_in_test(self.current_sample["X"], self.current_sample["Y"])

                # Reconstruct the predictions
                if tile_sample:
                    if self.cfg.PROBLEM.NDIM == "3D":
                        original_data_shape = original_data_shape[1:]
                    f_name = merge_data_with_overlap if self.cfg.PROBLEM.NDIM == "2D" else merge_3D_data_with_overlap

                    if self.cfg.TEST.REDUCE_MEMORY:
                        pred = f_name(
                            pred,
                            original_data_shape[:-1] + (pred.shape[-1],),
                            padding=self.cfg.DATA.TEST.PADDING,
                            overlap=self.cfg.DATA.TEST.OVERLAP,
                            verbose=self.cfg.TEST.VERBOSE,
                        )
                        if self.current_sample["Y"] is not None:
                            self.current_sample["Y"] = f_name(
                                self.current_sample["Y"],
                                original_data_shape[:-1] + (self.current_sample["Y"].shape[-1],),
                                padding=self.cfg.DATA.TEST.PADDING,
                                overlap=self.cfg.DATA.TEST.OVERLAP,
                                verbose=self.cfg.TEST.VERBOSE,
                            )
                    else:
                        obj = f_name(
                            pred,
                            original_data_shape[:-1] + (pred.shape[-1],),
                            data_mask=self.current_sample["Y"],
                            padding=self.cfg.DATA.TEST.PADDING,
                            overlap=self.cfg.DATA.TEST.OVERLAP,
                            verbose=self.cfg.TEST.VERBOSE,
                        )
                        if self.current_sample["Y"] is not None:
                            pred, self.current_sample["Y"] = obj
                        else:
                            pred = obj
                        del obj
                    self.current_sample["X"] = f_name(
                        self.current_sample["X"],
                        original_data_shape[:-1] + (self.current_sample["X"].shape[-1],),
                        padding=self.cfg.DATA.TEST.PADDING,
                        overlap=self.cfg.DATA.TEST.OVERLAP,
                        verbose=self.cfg.TEST.VERBOSE,
                    )
                    assert isinstance(pred, np.ndarray)
                    if self.cfg.PROBLEM.NDIM != "3D":
                        self.current_sample["X"] = X_original.copy()
                        del X_original
                    else:
                        pred = np.expand_dims(pred, 0)
                        self.current_sample["X"] = np.expand_dims(self.current_sample["X"], 0)
                        if self.current_sample["Y"] is not None:
                            self.current_sample["Y"] = np.expand_dims(self.current_sample["Y"], 0)

                # Resize prediction (and X/Y) back to the native image shape before saving/metrics.
                _cp_native = self.current_sample.get("cellpose_orig_shape")
                if self.cfg.DATA.PREPROCESS.TEST and "rescaled_shape" in self.current_sample:
                    rescaled_shape = (1,) + self.current_sample["rescaled_shape"][:-1]+(pred.shape[-1],)
                    if self.cfg.TEST.VERBOSE:
                        print(
                            "Resizing prediction from {} to {}".format(
                                pred.shape, rescaled_shape
                            )
                        )
                    pred = resize_images(
                        [pred],
                        output_shape=rescaled_shape,
                        order=self.cfg.DATA.PREPROCESS.RESIZE.ORDER,
                        mode=self.cfg.DATA.PREPROCESS.RESIZE.MODE,
                        cval=self.cfg.DATA.PREPROCESS.RESIZE.CVAL,
                        clip=self.cfg.DATA.PREPROCESS.RESIZE.CLIP,
                        preserve_range=self.cfg.DATA.PREPROCESS.RESIZE.PRESERVE_RANGE,
                        anti_aliasing=self.cfg.DATA.PREPROCESS.RESIZE.ANTI_ALIASING,
                    )[0]
                    self.current_sample["X"] = resize_images(
                        [self.current_sample["X"]],
                        output_shape=rescaled_shape,
                        order=self.cfg.DATA.PREPROCESS.RESIZE.ORDER,
                        mode=self.cfg.DATA.PREPROCESS.RESIZE.MODE,
                        cval=self.cfg.DATA.PREPROCESS.RESIZE.CVAL,
                        clip=self.cfg.DATA.PREPROCESS.RESIZE.CLIP,
                        preserve_range=self.cfg.DATA.PREPROCESS.RESIZE.PRESERVE_RANGE,
                        anti_aliasing=self.cfg.DATA.PREPROCESS.RESIZE.ANTI_ALIASING,
                    )[0]

                    if self.current_sample["Y"] is not None:
                        self.current_sample["Y"] = resize_images(
                            [self.current_sample["Y"]],
                            output_shape=(1,) + self.current_sample["rescaled_shape"][:-1] + (self.current_sample["Y"].shape[-1],),
                            order=0,
                            mode=self.cfg.DATA.PREPROCESS.RESIZE.MODE,
                            cval=self.cfg.DATA.PREPROCESS.RESIZE.CVAL,
                            clip=self.cfg.DATA.PREPROCESS.RESIZE.CLIP,
                            preserve_range=self.cfg.DATA.PREPROCESS.RESIZE.PRESERVE_RANGE,
                            anti_aliasing=self.cfg.DATA.PREPROCESS.RESIZE.ANTI_ALIASING,
                        )[0]
                elif _cp_native is not None:
                    # Cellpose test rescale: crop the zero-padding (valid region at the bottom-right)
                    # and resize the flows/foreground back to native, so the saved raw output is native.
                    _resized = self.current_sample.get("cellpose_resized_shape")
                    if _resized is not None:
                        ry = int(_resized[0] if self.dims == 2 else _resized[1])
                        rx = int(_resized[1] if self.dims == 2 else _resized[2])
                        if pred.shape[-3] > ry or pred.shape[-2] > rx:
                            pred = pred[..., -ry:, -rx:, :]
                            self.current_sample["X"] = self.current_sample["X"][..., -ry:, -rx:, :]
                            if self.current_sample["Y"] is not None:
                                self.current_sample["Y"] = self.current_sample["Y"][..., -ry:, -rx:, :]
                    native_spatial = tuple(int(s) for s in _cp_native[:-1])
                    if self.cfg.TEST.VERBOSE:
                        print("Resizing Cellpose prediction from {} to native {}".format(pred.shape, native_spatial))
                    # Linear resize of the flows/foreground back to native (Cellpose resample=True).
                    _rk = dict(mode="reflect", cval=0, clip=True, preserve_range=True, anti_aliasing=False)
                    pred = resize_images(
                        [pred], output_shape=(1,) + native_spatial + (pred.shape[-1],), order=1, **_rk
                    )[0]
                    self.current_sample["X"] = resize_images(
                        [self.current_sample["X"]],
                        output_shape=(1,) + native_spatial + (self.current_sample["X"].shape[-1],),
                        order=1, **_rk,
                    )[0]
                    if self.current_sample["Y"] is not None:
                        self.current_sample["Y"] = resize_images(
                            [self.current_sample["Y"]],
                            output_shape=(1,) + native_spatial + (self.current_sample["Y"].shape[-1],),
                            order=0, **_rk,
                        )[0]

                if self.cfg.DATA.REFLECT_TO_COMPLETE_SHAPE and _cp_native is None:
                    # Skipped for the Cellpose rescale path (the elif above already resized to native).
                    reflected_orig_shape = (1,) + self.current_sample["reflected_orig_shape"]
                    if reflected_orig_shape != pred.shape:
                        if self.cfg.TEST.VERBOSE:
                            print(
                                "Cropping prediction to original shape {}".format(
                                    self.current_sample["reflected_orig_shape"]
                                )
                            )
                        if self.cfg.PROBLEM.NDIM == "2D":
                            pred = pred[:, -reflected_orig_shape[1] :, -reflected_orig_shape[2] :]
                            self.current_sample["X"] = self.current_sample["X"][
                                :,
                                -reflected_orig_shape[1] :,
                                -reflected_orig_shape[2] :,
                            ]
                            if self.current_sample["Y"] is not None:
                                self.current_sample["Y"] = self.current_sample["Y"][
                                    :,
                                    -reflected_orig_shape[1] :,
                                    -reflected_orig_shape[2] :,
                                ]
                        else:
                            pred = pred[
                                :,
                                -reflected_orig_shape[1] :,
                                -reflected_orig_shape[2] :,
                                -reflected_orig_shape[3] :,
                            ]
                            self.current_sample["X"] = self.current_sample["X"][
                                :,
                                -reflected_orig_shape[1] :,
                                -reflected_orig_shape[2] :,
                                -reflected_orig_shape[3] :,
                            ]
                            if self.current_sample["Y"] is not None:
                                self.current_sample["Y"] = self.current_sample["Y"][
                                    :,
                                    -reflected_orig_shape[1] :,
                                    -reflected_orig_shape[2] :,
                                    -reflected_orig_shape[3] :,
                                ]

                pred = self.apply_roi_mask(pred)

                if self.separated_class_channel:
                    class_idx = self.model_output_channel_info.index("class") if "class" in self.model_output_channel_info else -1
                    pred = np.concatenate( 
                        (
                            pred[...,:-self.model_output_channels[class_idx]],  
                            np.expand_dims(np.argmax(pred[..., -self.model_output_channels[class_idx]:], axis=-1), axis=-1)
                        ), axis=-1)                            

                if self.return_prediction:
                    self._predictions.append({"role": "raw", "data": np.array(pred)})

                # Save image
                if self.cfg.PATHS.RESULT_DIR.PER_IMAGE != "" and self.cfg.TEST.SAVE_MODEL_RAW_OUTPUT:
                    if self.save_to_disk:
                        save_tif(
                            pred,
                            self.cfg.PATHS.RESULT_DIR.PER_IMAGE,
                            [self.current_sample["X_filename"]],
                            verbose=self.cfg.TEST.VERBOSE,
                            meta=self.current_sample.get("img_meta"),
                        )

                # Calculate the metrics
                if self.current_sample["Y"] is not None:
                    metric_values = self.metric_calculation(output=pred, targets=self.current_sample["Y"], train=False)
                    for metric in metric_values:
                        if str(metric).lower() not in self.stats["merge_patches"]:
                            self.stats["merge_patches"][str(metric).lower()] = 0
                        self.stats["merge_patches"][str(metric).lower()] += metric_values[metric]
                        self.current_sample_metrics[str(metric).lower()] = metric_values[metric]

                ############################
                ### POST-PROCESSING (3D) ###
                ############################
                if self.post_processing["per_image"]:
                    pred = apply_post_processing(self.cfg, pred)

                    # Calculate the metrics
                    if self.current_sample["Y"] is not None:
                        metric_values = self.metric_calculation(
                            output=pred, targets=self.current_sample["Y"], train=False
                        )
                        for metric in metric_values:
                            if str(metric).lower() not in self.stats["merge_patches_post"]:
                                self.stats["merge_patches_post"][str(metric).lower()] = 0
                            self.stats["merge_patches_post"][str(metric).lower()] += metric_values[metric]
                            self.current_sample_metrics[str(metric).lower() + " (post-processing)"] = metric_values[metric]
                    if self.return_prediction:
                        self._predictions.append({"role": "post", "data": np.array(pred)})
                    if self.save_to_disk:
                        save_tif(
                            pred,
                            self.cfg.PATHS.RESULT_DIR.PER_IMAGE_POST_PROCESSING,
                            [self.current_sample["X_filename"]],
                            verbose=self.cfg.TEST.VERBOSE,
                            meta=self.current_sample.get("img_meta"),
                        )
            else:
                # Load prediction from file
                folder = (
                    self.cfg.PATHS.RESULT_DIR.PER_IMAGE_POST_PROCESSING
                    if self.post_processing["per_image"]
                    else self.cfg.PATHS.RESULT_DIR.PER_IMAGE
                )
                # read file created by 'save_tif' (it always has .tif extension)
                test_file = os.path.join(folder, os.path.splitext(self.current_sample["X_filename"])[0]+'.tif')
                pred = read_img_as_ndarray(test_file, is_3d=self.cfg.PROBLEM.NDIM == "3D")
                pred = np.expand_dims(pred, 0)  # expand dimensions to include "batch"

                # Calculate the metrics
                if self.current_sample["Y"] is not None:
                    metric_values = self.metric_calculation(output=pred, targets=self.current_sample["Y"], train=False)
                    for metric in metric_values:
                        if str(metric).lower() not in self.stats["merge_patches"]:
                            self.stats["merge_patches"][str(metric).lower()] = 0
                        self.stats["merge_patches"][str(metric).lower()] += metric_values[metric]
                        self.current_sample_metrics[str(metric).lower()] = metric_values[metric]

            self.after_merge_patches(pred)

            if self.cfg.TEST.ANALIZE_2D_IMGS_AS_3D_STACK:
                assert isinstance(self.all_pred, list) and isinstance(self.all_gt, list)
                self.all_pred.append(pred)
                if self.current_sample["Y"] is not None and self.all_gt is not None:
                    self.all_gt.append(self.current_sample["Y"])

        ##################
        ### FULL IMAGE ###
        ##################
        if self.cfg.TEST.FULL_IMG and self.cfg.PROBLEM.NDIM == "2D":
            self.current_sample["X"], o_test_shape = check_downsample_division(
                self.current_sample["X"], len(self.cfg.MODEL.FEATURE_MAPS) - 1
            )
            if not self.cfg.TEST.REUSE_PREDICTIONS:
                if self.current_sample["Y"] is not None:
                    self.current_sample["Y"], _ = check_downsample_division(
                        self.current_sample["Y"], len(self.cfg.MODEL.FEATURE_MAPS) - 1
                    )

                # Make the prediction
                if self.cfg.TEST.AUGMENTATION:
                    pred = ensemble_predictions(
                        self.current_sample["X"][0],
                        pred_func=self.model_call_func,
                        axes_order_back=self.axes_order_back,
                        axes_order=self.axes_order,
                        device=self.test_device,
                        ndim=2 if self.cfg.PROBLEM.NDIM == "2D" else 3,
                        batch_size_value=self.cfg.TRAIN.BATCH_SIZE,
                        mode=self.cfg.TEST.AUGMENTATION_MODE,
                        tta_spec=getattr(self, "tta_spec", None),
                        group=self.cfg.TEST.AUGMENTATION_GROUP,
                        verbose=self._log_tta_once(),
                    )
                else:
                    pred = self.model_call_func(self.current_sample["X"])

                # Multi-head concatenation
                if isinstance(pred, dict):
                    if "class" in pred:
                        pred = torch.cat((pred["pred"], torch.argmax(pred["class"], dim=1).unsqueeze(1)), dim=1)
                    else:
                        pred = pred["pred"]

                pred = to_numpy_format(pred, self.axes_order_back)
                del self.current_sample["X"]

                # Recover original shape if padded with check_downsample_division
                pred = pred[:, : o_test_shape[1], : o_test_shape[2]]
                if self.current_sample["Y"] is not None:
                    self.current_sample["Y"] = self.current_sample["Y"][:, : o_test_shape[1], : o_test_shape[2]]

                if self.return_prediction:
                    self._predictions.append({"role": "raw", "data": np.array(pred)})

                # Save image
                if self.save_to_disk:
                    save_tif(
                        pred,
                        self.cfg.PATHS.RESULT_DIR.FULL_IMAGE,
                        [self.current_sample["X_filename"]],
                        verbose=self.cfg.TEST.VERBOSE,
                        meta=self.current_sample.get("img_meta"),
                    )

                pred = self.apply_roi_mask(pred)

            else:
                # load prediction from file
                # read file created by 'save_tif' (it always has .tif extension)
                test_file = os.path.join(self.cfg.PATHS.RESULT_DIR.FULL_IMAGE, os.path.splitext(self.current_sample["X_filename"])[0]+'.tif')
                pred = read_img_as_ndarray(test_file, is_3d=self.cfg.PROBLEM.NDIM == "3D")
                pred = np.expand_dims(pred, 0)  # expand dimensions to include "batch"

            # Calculate the metrics
            if self.current_sample["Y"] is not None:
                metric_values = self.metric_calculation(output=pred, targets=self.current_sample["Y"], train=False)
                for metric in metric_values:
                    if str(metric).lower() not in self.stats["full_image"]:
                        self.stats["full_image"][str(metric).lower()] = 0
                    self.stats["full_image"][str(metric).lower()] += metric_values[metric]
                    self.current_sample_metrics[str(metric).lower()] = metric_values[metric]

            if self.cfg.TEST.ANALIZE_2D_IMGS_AS_3D_STACK:
                assert isinstance(self.all_pred, list) and isinstance(self.all_gt, list)
                self.all_pred.append(pred)
                if self.current_sample["Y"] is not None and self.all_gt is not None:
                    self.all_gt.append(self.current_sample["Y"])

            self.after_full_image(pred)

    def normalize_stats(self, image_counter):
        """
        Normalize statistics.

        Parameters
        ----------
        image_counter : int
            Number of images to average the metrics.
        """
        # Per crop
        for metric in self.stats["per_crop"]:
            self.stats["per_crop"][metric] = (
                self.stats["per_crop"][metric] / self.stats["patch_by_batch_counter"]
                if self.stats["patch_by_batch_counter"] != 0
                else 0
            )

        # Merge patches
        for metric in self.stats["merge_patches"]:
            self.stats["merge_patches"][metric] = (
                self.stats["merge_patches"][metric] / image_counter if image_counter != 0 else 0
            )

        # Full image
        for metric in self.stats["full_image"]:
            self.stats["full_image"][metric] = (
                self.stats["full_image"][metric] / image_counter if image_counter != 0 else 0
            )

        if self.post_processing["per_image"]:
            for metric in self.stats["merge_patches_post"]:
                self.stats["merge_patches_post"][metric] = (
                    self.stats["merge_patches_post"][metric] / image_counter if image_counter != 0 else 0
                )

    def print_stats(self, image_counter):
        """
        Print statistics.

        Parameters
        ----------
        image_counter : int
            Number of images to call ``normalize_stats``.
        """
        self.normalize_stats(image_counter)
        if self.cfg.DATA.TEST.LOAD_GT:
            if not self.cfg.TEST.FULL_IMG or (len(self.stats["per_crop"]) > 0 or len(self.stats["merge_patches"]) > 0):
                if len(self.stats["per_crop"]) > 0:
                    for metric in self.test_metric_names:
                        if metric.lower() in self.stats["per_crop"]:
                            metric_name = FOREGROUND_METRIC_NAMES.get(metric, metric)
                            self.test_metrics_message += (
                                "Test {} (per patch): {}\n".format(
                                    metric_name,
                                    self.stats["per_crop"][metric.lower()],
                                )
                            )

                if len(self.stats["merge_patches"]) > 0:
                    for metric in self.test_metric_names:
                        if metric.lower() in self.stats["merge_patches"]:
                            metric_name = FOREGROUND_METRIC_NAMES.get(metric, metric)
                            self.test_metrics_message += (
                                "Test {} (merge patches): {}\n".format(
                                    metric_name,
                                    self.stats["merge_patches"][metric.lower()],
                                )
                            )
            else:
                if len(self.stats["full_image"]) > 0:
                    for metric in self.test_metric_names:
                        if metric.lower() in self.stats["full_image"]:
                            metric_name = FOREGROUND_METRIC_NAMES.get(metric, metric)
                            self.test_metrics_message += (
                                "Test {} (per image): {}\n".format(
                                    metric_name,
                                    self.stats["full_image"][metric.lower()],
                                )
                            )

            if self.post_processing["per_image"] and len(self.stats["merge_patches_post"]) > 0:
                for metric in self.test_metric_names:
                    if metric.lower() in self.stats["merge_patches_post"]:
                        metric_name = FOREGROUND_METRIC_NAMES.get(metric, metric)
                        self.test_metrics_message += (
                            "Test {} (merge patches - post-processing): {}\n".format(
                                metric_name,
                                self.stats["merge_patches_post"][metric.lower()],
                            )
                        )

            if self.post_processing["as_3D_stack"] and len(self.stats["as_3D_stack_post"]) > 0:
                for metric in self.test_metric_names:
                    if metric.lower() in self.stats["as_3D_stack_post"]:
                        metric_name = FOREGROUND_METRIC_NAMES.get(metric, metric)
                        self.test_metrics_message += (
                            "Test {} (as 3D stack - post-processing): {}\n".format(
                                metric_name,
                                self.stats["as_3D_stack_post"][metric.lower()],
                            )
                        )

            if self.test_metrics_message != "":
                for line in self.test_metrics_message.split("\n"):
                    print(line)
            df_metrics = pd.DataFrame(self.metrics_per_test_file)
            if self.save_to_disk:
                os.makedirs(self.cfg.PATHS.RESULT_DIR.PATH, exist_ok=True)
                df_metrics.to_csv(
                    os.path.join(
                        self.cfg.PATHS.RESULT_DIR.PATH,
                        "test_results_metrics.csv",
                    ),
                    index=False,
                )

    @abstractmethod
    def after_merge_patches(self, pred):
        """
        Place any code that needs to be done after merging all predicted patches into the original image.

        Parameters
        ----------
        pred : Torch Tensor
            Model prediction.
        """
        raise NotImplementedError

    @abstractmethod
    def after_full_image(self, pred: NDArray):
        """
        Place here any code that must be executed after generating the prediction by supplying the entire image to the model.
        
        To enable this, the model should be convolutional, and the image(s) should be in a 2D format. Using 3D images as
        direct inputs to the model is not feasible due to their large size.

        Parameters
        ----------
        pred : NDArray
            Model prediction.
        """
        raise NotImplementedError

    def after_all_images(self):
        """Place here any code that must be done after predicting all images."""
        ############################
        ### POST-PROCESSING (2D) ###
        ############################
        if self.post_processing["as_3D_stack"]:
            self.all_pred = np.expand_dims(np.concatenate(self.all_pred), 0)
            if self.cfg.DATA.TEST.LOAD_GT and self.all_gt is not None:
                self.all_gt = np.expand_dims(np.concatenate(self.all_gt), 0)

            if self.save_to_disk:
                save_tif(
                    self.all_pred,
                    self.cfg.PATHS.RESULT_DIR.AS_3D_STACK,
                    verbose=self.cfg.TEST.VERBOSE,
                )
            if self.save_to_disk:
                save_tif(
                    (self.all_pred > 0.5).astype(np.uint8),
                    self.cfg.PATHS.RESULT_DIR.AS_3D_STACK_BIN,
                    verbose=self.cfg.TEST.VERBOSE,
                )

            self.all_pred = apply_post_processing(self.cfg, self.all_pred)

            # Calculate the metrics
            if self.cfg.DATA.TEST.LOAD_GT:
                metric_values = self.metric_calculation(output=self.all_pred[0], targets=self.all_gt[0], train=False)
                for metric in metric_values:
                    self.stats["as_3D_stack_post"][str(metric).lower()] = metric_values[metric]
                    self.current_sample_metrics[str(metric).lower() + " as 3D stack (post-processing)"] = metric_values[metric]

            if self.save_to_disk:
                save_tif(
                    self.all_pred,
                    self.cfg.PATHS.RESULT_DIR.AS_3D_STACK_POST_PROCESSING,
                    verbose=self.cfg.TEST.VERBOSE,
                )


    #########################
    ### BY CHUNKS METHODS ###
    #########################
    # The order of the execution of the "by chunks" methods is the following:
    #   * 'process_test_sample_by_chunks': process a sample in the inference phase in "by chunks" setting, this is the main method 
    #      that calls the other three methods below
    #           1. 'after_one_chunk_raw_prediction': after predicting one chunk
    #      Once the predictions for all the chunks are generated each workflow will process the generated zarr in an specific way. The 
    #      process is the following:
    #           2. 'after_all_chunk_prediction_workflow_process': process to be done after predicting all the chunks in all ranks
    #              2.1 'after_one_chunk_workflow_process': process a list of chunks
    #           3. 'after_all_chunk_prediction_workflow_process_master_rank': process to be done after predicting all the chunks 
    #              but only on the master rank.
    # 
    def process_test_sample_by_chunks(self):
        """
        Process a sample in the inference phase.
        
        A final H5/Zarr file is created in "TZCYX" or "TZYXC" order
        depending on ``DATA.TEST.INPUT_IMG_AXES_ORDER`` ('T' is always included).
        """
        if not self.cfg.TEST.REUSE_PREDICTIONS and "prediction" in self.cfg.TEST.BY_CHUNKS.PHASES:
            # Create the generator
            self.test_generator = create_chunked_test_generator(
                self.cfg,
                system_dict=self.system_dict,
                current_sample=self.current_sample,
                norm_module=self.norm_module,
                out_dir=self.cfg.PATHS.RESULT_DIR.PER_IMAGE,
                dtype_str=self.dtype_str,
            )
            tgen: chunked_test_pair_data_generator = self.test_generator.dataset  # type: ignore

            # Get parallel data shape is ZYX
            _, z_dim, _, y_dim, x_dim = order_dimensions(tgen.X_parallel_data.shape, tgen.input_axes)
            self.parallel_data_shape = [z_dim, y_dim, x_dim]

            # Same path 'ChunkedZarrWriter' (on-the-fly post-processing) and the raw-predictions
            # writer (see 'after_all_chunk_prediction_workflow_process') both write to.
            self.chunked_output_zarr_path = os.path.join(
                self.cfg.PATHS.RESULT_DIR.PER_IMAGE, os.path.splitext(tgen.filename)[0] + ".zarr"
            )
            if is_main_process():
                print(f"Predictions for this sample will be stored in: {self.chunked_output_zarr_path}")

            write_raw = self.write_raw_chunked_predictions()
            process_on_the_fly = self.process_chunks_on_the_fly()
            self.chunked_tiles = (
                ChunkedTileProcessor(self, tgen)
                if process_on_the_fly and self.chunked_process_writes_output
                else None
            )
            self.prepare_chunked_outputs(
                ([tgen.writer] if write_raw else []) + ([self.chunked_tiles.writer] if self.chunked_tiles else [])
            )

            # The tiles are distributed among the ranks, so each of them reports the progress of its own share
            patches_to_process, tiles_to_process = tgen.rank_workload(
                self.test_generator.num_workers, get_world_size(), get_rank()
            )
            progress_start, progress_reported, last_progress_print = time.time(), 0.0, time.time()
            # Always print at least a starting line, regardless of how small this rank's share turns
            # out to be (e.g. a narrow 'TEST.BY_CHUNKS.Z_START'/'Z_END' range combined with
            # 'DATA.TEST.ROI_MASK' can leave very few patches, too few to ever cross the 5% steps
            # the periodic message below is printed at).
            print(
                f"[Rank {get_rank()} ({os.getpid()})] Starting by-chunks prediction: "
                f"{patches_to_process} patches ({tiles_to_process} tiles) assigned to this rank."
            )

            samples_visited = set()
            for obj_list in self.test_generator:
                sampler_ids, tile_info, img, mask, patch_in_data, added_pad, norm_extra_info = obj_list

                if self.cfg.TEST.VERBOSE:
                    print(
                        "[Rank {} ({})] Patch number {} processing patches {} from {}".format(
                            get_rank(), os.getpid(), sampler_ids, patch_in_data, self.parallel_data_shape
                        )
                    )

                # Pass the batch through the model
                pred = self.predict_batches_in_test(img, mask, disable_tqdm=True)

                if self.separated_class_channel:
                    class_idx = self.model_output_channel_info.index("class") if "class" in self.model_output_channel_info else -1
                    pred = np.concatenate(
                        (
                            pred[...,:-self.model_output_channels[class_idx]],
                            np.expand_dims(np.argmax(pred[..., -self.model_output_channels[class_idx]:], axis=-1), axis=-1)
                        ), axis=-1)

                for i in range(pred.shape[0]):
                    # Samples repeated to complete the last batch are predicted but not used
                    if sampler_ids[i] in samples_visited:
                        if self.cfg.TEST.VERBOSE:
                            print(
                                "[Rank {} ({})] Patch {} discarded as it was already processed".format(
                                    get_rank(), os.getpid(), sampler_ids[i]
                                )
                            )
                        continue
                    samples_visited.add(sampler_ids[i])

                    single_pred = pred[i]
                    single_pred_pad = added_pad[i]
                    single_patch_in_data = patch_in_data[i]
                    self.after_one_chunk_raw_prediction(
                        sampler_ids[i], single_pred, single_patch_in_data, single_pred_pad
                    )

                    if self.chunked_tiles:
                        self.chunked_tiles.add_patch(single_pred, single_patch_in_data, tile_info[i])

                    if write_raw:
                        # Remove padding if added
                        raw_pred = single_pred[
                            single_pred_pad[0][0] : single_pred.shape[0] - single_pred_pad[0][1],
                            single_pred_pad[1][0] : single_pred.shape[1] - single_pred_pad[1][1],
                            single_pred_pad[2][0] : single_pred.shape[2] - single_pred_pad[2][1],
                        ]
                        # Insert into the data
                        tgen.insert_patch_in_file(raw_pred, single_patch_in_data)

                progress = len(samples_visited) / patches_to_process if patches_to_process else 1
                now = time.time()
                # Print on every 5% step, at completion, and at least once a minute regardless of
                # percentage granularity -- so a 'tail -f' always has a fresh ETA to look at, even
                # with few patches per rank or slow per-patch inference.
                if progress - progress_reported >= 0.05 or progress >= 1 or now - last_progress_print >= 60:
                    progress_reported = progress
                    last_progress_print = now
                    print(self._chunked_progress_message(progress, progress_start, tiles_to_process))

            if self.chunked_tiles:
                self.chunked_tiles.flush_all()

            # Always print a final line with the real, observed count, regardless of whether the
            # periodic 5%-step message above ever fired (it relies on 'patches_to_process', an
            # estimate computed up front by 'rank_workload', which is not guaranteed to line up
            # exactly with the samples this rank actually visited).
            tiles_msg = f", {self.chunked_tiles.processed_tiles}/{tiles_to_process} tiles processed" if self.chunked_tiles else ""
            elapsed = time.time() - progress_start
            print(
                f"[Rank {get_rank()} ({os.getpid()})] Finished by-chunks prediction: "
                f"{len(samples_visited)}/{patches_to_process} patches predicted{tiles_msg}. "
                f"Elapsed {format_duration(elapsed)}"
            )

            # Wait until all threads are done so the main thread can create the full size image
            if self.cfg.SYSTEM.NUM_GPUS > 1 and is_dist_avail_and_initialized():
                if self.cfg.TEST.VERBOSE:
                    print(
                        f"[Rank {get_rank()} ({os.getpid()})] Finished predicting patches. Waiting for all ranks . . ."
                    )
                dist.barrier()

            tgen.close_open_files()

            if write_raw:
                self.finish_chunked_output(tgen.writer.path)

        self.after_all_chunk_prediction_workflow_process()

        if is_main_process():
            self.after_all_chunk_prediction_workflow_process_master_rank()

        # Wait until all threads are done so the main thread can create the full size image
        if self.cfg.SYSTEM.NUM_GPUS > 1 and is_dist_avail_and_initialized():
            if self.cfg.TEST.VERBOSE:
                print(f"[Rank {get_rank()} ({os.getpid()})] Finished predicting sample. Waiting for all ranks . . .")
            dist.barrier()

    def prepare_chunked_outputs(self, writers: List[ChunkedZarrWriter]):
        """
        Before the ranks write the Zarr files of the "by chunks" setting: the main rank removes those left by a
        previous run whose chunks are not aligned to the tiles written now (see
        ``ChunkedZarrWriter.remove_if_misaligned``), while the rest wait.

        Parameters
        ----------
        writers : list of ChunkedZarrWriter
            Writers of the files.
        """
        if is_main_process():
            for writer in writers:
                writer.remove_if_misaligned()
        if self.cfg.SYSTEM.NUM_GPUS > 1 and is_dist_avail_and_initialized():
            dist.barrier()

    def finish_chunked_output(self, path: str):
        """
        Finish a Zarr file written by all the ranks in the "by chunks" setting, once they are all done: create its
        lower resolution levels (``DATA.OME_ZARR.PYRAMID_LEVELS``) and save it as TIF if
        ``TEST.BY_CHUNKS.SAVE_OUT_TIF`` is set. The main rank does it while the rest wait. Nothing is done while
        ``self.defer_chunked_output_finish`` is set, i.e. while the file is still going to be modified.

        Parameters
        ----------
        path : str
            Path to the Zarr file.
        """
        if self.defer_chunked_output_finish:
            return
        if self.cfg.SYSTEM.NUM_GPUS > 1 and is_dist_avail_and_initialized():
            dist.barrier()
        if is_main_process():
            finish_output(
                path,
                self.chunked_output_axes(path),
                pyramid_levels=self.cfg.DATA.OME_ZARR.PYRAMID_LEVELS,
                save_as_tif=self.cfg.TEST.BY_CHUNKS.SAVE_OUT_TIF,
            )
        if self.cfg.SYSTEM.NUM_GPUS > 1 and is_dist_avail_and_initialized():
            dist.barrier()

    def chunked_output_axes(self, path: str) -> str:
        """
        Axes of a Zarr file written by the "by chunks" inference: from its OME-Zarr metadata or, if an older BiaPy
        version wrote it, those of the test images plus the channel axis.

        Parameters
        ----------
        path : str
            Path to the Zarr file.

        Returns
        -------
        axes : str
            Axes of the file, e.g. ``'CZYX'``.
        """
        axes = self.cfg.DATA.TEST.INPUT_IMG_AXES_ORDER
        return resolve_axes(path, axes if "C" in axes else axes + "C")[0]

    def after_one_chunk_raw_prediction(
        self, chunk_id: int, chunk: NDArray, chunk_in_data: PatchCoords, added_pad: List[List[int]]
    ):
        """
        Place any code that needs to be done after predicting one chunk of data in "by chunks" setting.

        Parameters
        ----------
        chunk_id: int
            Chunk identifier.

        chunk : NDArray
            Predicted chunk

        patch_in_data : PatchCoords
            Global coordinates of the chunk.
        
        added_pad: List of list of ints
            Padding added to the chunk in each dimension. The order of dimensions is the same as the input 
            image, and the order of the list is: [[pad_before_dim1, pad_after_dim1], [pad_before_dim2, pad_after_dim2], ...]. 
        """
        raise NotImplementedError

    def after_one_chunk_workflow_process(
        self, chunks: List[NDArray], patch_in_data: List, added_pad: Optional[List] = None
    ) -> Optional[List[NDArray]]:
        """
        Process a list of chunks during inference in "by chunks" setting. Each workflow should have
        its own implementation of this method.

        Parameters
        ----------
        chunks : List[NDArray]
            List of chunks. Expected axes are: ``(z, y, x, channels)`` for 3D and
            ``(y, x, channels)`` for 2D.

        patch_in_data : List[PatchCoords]
            Spatial coordinates of each chunk in the full volume.

        added_pad : List, optional
            Context, in ``[[before, after], ...]`` per axis, that each chunk carries around the
            coordinates given. It is removed from the returned chunks by the caller. ``None`` when the
            chunks come from the raw predictions file, which carries no context.

        Returns
        -------
        chunks : Optional[List[NDArray]]
            Processed chunks.
        """
        raise NotImplementedError

    def after_all_chunk_prediction_workflow_process(self):
        """
        Place any code that needs to be done after predicting all patches in "by chunks" setting.
        This function is called on all ranks.
        """
        if self.process_chunks_on_the_fly():
            if self.chunked_tiles:
                self.finish_chunked_output(self.chunked_tiles.writer.path)
            return

        # Create the generator
        fpath = os.path.join(
            self.cfg.PATHS.RESULT_DIR.PER_IMAGE, os.path.splitext(self.current_sample["X_filename"])[0] + ".zarr"
        )
        self.test_generator = create_chunked_workflow_process_generator(
            self.cfg,
            system_dict=self.system_dict,
            model_predictions=fpath,
            out_dir=self.test_chunked_workflow_process_vars["out_dir"],
            dtype_str=self.test_chunked_workflow_process_vars["dtype_str"],
        )
        tgen: chunked_workflow_process_generator = self.test_generator.dataset  # type: ignore
        self.prepare_chunked_outputs([tgen.writer])

        # Get parallel data shape is ZYX
        _, z_dim, _, y_dim, x_dim = order_dimensions(tgen.X_parallel_data.shape, tgen.input_axes)
        self.parallel_data_shape = [z_dim, y_dim, x_dim]

        # The DistributedSampler behind this generator (shuffle=False, drop_last=False) pads its
        # indices to be evenly divisible, so every worker/rank gets exactly this many chunks.
        workers = max(1, int(self.test_generator.num_workers))
        replicas = workers * max(1, get_world_size())
        rank_total = math.ceil(len(tgen) / replicas) if len(tgen) else 0
        progress = PhaseProgress(rank_total)
        print(
            f"[Rank {get_rank()} ({os.getpid()})] Processing generated predictions: "
            f"{rank_total}/{len(tgen)} chunks assigned to this rank . . ."
        )

        samples_visited = {}
        for obj_list in self.test_generator:
            sampler_ids, chunks, patch_in_data = obj_list

            if self.cfg.TEST.VERBOSE:
                print(
                    "[Rank {} ({})] Patch number {} processing patches {} from {}".format(
                        get_rank(), os.getpid(), sampler_ids, patch_in_data, self.parallel_data_shape
                    )
                )

            processed_chunks = self.after_one_chunk_workflow_process(chunks, patch_in_data)
            assert processed_chunks is not None, "The after_one_chunk_workflow_process() method must return a value."

            lbreaked = False
            for i in range(len(processed_chunks)):
                # Break the loop as those samples were created just to complete the last batch
                if sampler_ids[i] < sampler_ids[0] or sampler_ids[i] in samples_visited:
                    print(
                        "[Rank {} ({})] Patch {} discarded".format(
                            get_rank(),
                            os.getpid(),
                            sampler_ids[i],
                        )
                    )
                    lbreaked = True
                    break

                tgen.insert_patch_in_file(processed_chunks[i], patch_in_data[i])
                samples_visited[sampler_ids[i]] = True

            if lbreaked and sampler_ids[i] in samples_visited:
                print(
                    "[Rank {} ({})] Finishing the loop. Seems that the patches are starting to repeat".format(
                        get_rank(),
                        os.getpid(),
                    )
                )
                break

            if progress.should_print(len(samples_visited)):
                print(
                    progress.message(
                        len(samples_visited), f"[Rank {get_rank()} ({os.getpid()})] Processing generated predictions:"
                    )
                )

        print(
            progress.message(
                len(samples_visited), f"[Rank {get_rank()} ({os.getpid()})] Finished processing generated predictions:"
            )
        )

        # Wait until all threads are done so the main thread can create the full size image
        if self.cfg.SYSTEM.NUM_GPUS > 1 and is_dist_avail_and_initialized():
            if self.cfg.TEST.VERBOSE:
                print(
                    f"[Rank {get_rank()} ({os.getpid()})] Finished predicting patches. Waiting for all ranks . . ."
                )
            dist.barrier()

        tgen.close_open_files()
        self.finish_chunked_output(tgen.writer.path)

    def after_all_chunk_prediction_workflow_process_master_rank(self):
        """
        Place any code that needs to be done after predicting all the patches in the "by chunks" setting.
        This function is only called on the master rank.
        """
        raise NotImplementedError

