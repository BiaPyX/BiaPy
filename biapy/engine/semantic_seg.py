"""
Semantic segmentation workflow for BiaPy.

This module defines the Semantic_Segmentation_Workflow class, which implements the
training, validation, and inference pipeline for semantic segmentation tasks in BiaPy.
It handles data preparation, model setup, metrics, predictions, post-processing,
and result saving for assigning a class to each pixel in 2D and 3D images.
"""
import torch
import os
import numpy as np
from skimage.transform import resize
from typing import Dict, List, Optional
from numpy.typing import NDArray
from skimage.filters import threshold_otsu

from biapy.data.data_3D_manipulation import read_chunked_data
from biapy.data.dataset import PatchCoords
from biapy.engine.base_workflow import Base_Workflow
from biapy.data.data_manipulation import check_masks, save_tif
from biapy.utils.misc import to_pytorch_format, to_numpy_format, crop_border_tensor, MetricLogger, build_preview_spec
from biapy.engine.metrics import (
    segmentation_metric,
    normalize_seg_metric_names,
    SEG_METRIC_DISPLAY_NAMES,
    CrossEntropyLoss_wrapper,
    DiceCELoss,
    DiceLoss,
    ContrastCELoss,
    CLDiceComponentPenaltyLoss,
    WeightedCompositeLoss,
)


class Semantic_Segmentation_Workflow(Base_Workflow):
    """
    Semantic segmentation workflow where the goal is to assign a class to each pixel of the input image.

    More details in `our documentation <https://biapy.readthedocs.io/en/latest/workflows/semantic_segmentation.html>`_.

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

    def __init__(self, cfg, job_identifier, device, system_dict, args, **kwargs):
        """
        Initialize the Semantic_Segmentation_Workflow.

        Sets up configuration, device, job identifier, and initializes
        workflow-specific attributes for semantic segmentation tasks.

        Parameters
        ----------
        cfg : YACS configuration
            Running configuration.
        job_identifier : str
            Complete name of the running job.
        device : torch.device
            Device used.
        args : argparse.Namespace
            Arguments used in BiaPy's call.
        **kwargs : dict
            Additional keyword arguments.
        """
        super(Semantic_Segmentation_Workflow, self).__init__(cfg, job_identifier, device, system_dict, args, **kwargs)

        if cfg.TRAIN.ENABLE and cfg.DATA.TRAIN.CHECK_DATA:
            check_masks(cfg.DATA.TRAIN.GT_PATH, n_classes=cfg.DATA.N_CLASSES, is_3d=(self.cfg.PROBLEM.NDIM == "3D"))
            if not cfg.DATA.VAL.FROM_TRAIN:
                check_masks(cfg.DATA.VAL.GT_PATH, n_classes=cfg.DATA.N_CLASSES, is_3d=(self.cfg.PROBLEM.NDIM == "3D"))
        if cfg.TEST.ENABLE and cfg.DATA.TEST.LOAD_GT and cfg.DATA.TEST.CHECK_DATA:
            check_masks(cfg.DATA.TEST.GT_PATH, n_classes=cfg.DATA.N_CLASSES, is_3d=(self.cfg.PROBLEM.NDIM == "3D"))

        # From now on, no modification of the cfg will be allowed
        self.cfg.freeze()

        # Workflow specific training variables
        self.mask_path = cfg.DATA.TRAIN.GT_PATH
        self.is_y_mask = True

        self.load_Y_val = True
        self.loss_dtype = torch.float32

        # Chunked workflow process generator placeholder
        self.test_chunked_workflow_process_vars = {
            "out_dir": self.cfg.PATHS.RESULT_DIR.PER_IMAGE_BIN,
            "dtype_str": "uint8" if not self.cfg.DATA.N_CLASSES > 255 else "uint16",
        }
        self.chunked_on_the_fly_process = True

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
        self.model_output_channels = [1 if self.cfg.DATA.N_CLASSES <= 2 else self.cfg.DATA.N_CLASSES]
        self.gt_channels_expected = self.cfg.DATA.N_CLASSES
        self.separated_class_channel = False
        self.head_activations = []
        for i in range(self.model_output_channels[0]):
            self.head_activations.append("ce_softmax" if self.cfg.DATA.N_CLASSES > 2 else "ce_sigmoid")
        self.model_output_channel_info = ["pred{}".format(i) for i in range(len(self.model_output_channels))]
        super().define_activations_and_channels()

    def define_metrics(self):
        """
        Define the metrics to be calculated during training and test/inference.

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
        self.train_metrics = []
        self.train_metric_names = []
        self.train_metric_best = []
        for metric in normalize_seg_metric_names(self.cfg.TRAIN.METRICS):
            self.train_metrics.append(
                segmentation_metric(
                    num_classes=self.cfg.DATA.N_CLASSES,
                    device=self.device,
                    metric=metric,
                    model_source=self.cfg.MODEL.SOURCE,
                    ndim=self.dims,
                    ignore_index=self.cfg.LOSS.IGNORE_INDEX,
                )
            )
            self.train_metric_names.append(SEG_METRIC_DISPLAY_NAMES[metric])
            self.train_metric_best.append("max")

        self.test_metrics = []
        self.test_metric_names = []
        for metric in normalize_seg_metric_names(self.cfg.TEST.METRICS):
            self.test_metrics.append(
                segmentation_metric(
                    num_classes=self.cfg.DATA.N_CLASSES,
                    device=self.test_device,
                    metric=metric,
                    model_source=self.cfg.MODEL.SOURCE,
                    ndim=self.dims,
                    ignore_index=self.cfg.LOSS.IGNORE_INDEX,
                )
            )
            self.test_metric_names.append(SEG_METRIC_DISPLAY_NAMES[metric])

        names = [str(n).upper() for n in self.cfg.LOSS.TYPE]
        weights = list(self.cfg.LOSS.WEIGHTS)
        assert len(names) == len(weights), (
            f"'LOSS.TYPE' and 'LOSS.WEIGHTS' must have the same length, got {len(names)} vs {len(weights)}"
        )
        by_name = dict(zip(names, weights))
        cldice_w = by_name.pop("CLDICE", 0.0)
        names = [n for n in names if n != "CLDICE"]
        if set(names) == {"DICE", "CE"}:
            # Fused DiceCELoss, not decomposed: shares softmax/rebalancing/ignore_index across both terms.
            semantic_loss = DiceCELoss(
                num_classes=self.cfg.DATA.N_CLASSES,
                ndim=self.dims,
                batch_dice=True,
                separated_class_channel=self.separated_class_channel,
                model_source=self.cfg.MODEL.SOURCE,
                class_rebalance=self.cfg.LOSS.CLASS_REBALANCE,
                ignore_index=self.cfg.LOSS.IGNORE_INDEX,
                class_weights=self.cfg.LOSS.CLASS_WEIGHTS,
                w_dice=by_name["DICE"],
                w_ce=by_name["CE"],
                device=self.device,
            )
        elif names == ["CE"]:
            semantic_loss = CrossEntropyLoss_wrapper(
                num_classes=self.cfg.DATA.N_CLASSES,
                ndim=self.dims,
                class_rebalance=self.cfg.LOSS.CLASS_REBALANCE,
                class_weights=self.cfg.LOSS.CLASS_WEIGHTS,
                ignore_index=self.cfg.LOSS.IGNORE_INDEX,
                device=self.device,
            )
        elif names == ["DICE"]:
            semantic_loss = DiceLoss()
        else:
            raise ValueError(
                f"LOSS.TYPE {self.cfg.LOSS.TYPE} not supported for SEMANTIC_SEG; options: ['CE'], "
                "['DICE'], or ['DICE', 'CE'] together, optionally plus 'CLDICE'"
            )
        if cldice_w > 0:
            ignore_index = None if self.cfg.LOSS.IGNORE_INDEX == -1 else self.cfg.LOSS.IGNORE_INDEX
            cldice = CLDiceComponentPenaltyLoss(
                component_weight=0.0,
                ignore_index=ignore_index,
                semantic=True,
                kernel_size=self.cfg.LOSS.CLDICE.KERNEL_SIZE,
            )
            semantic_loss = WeightedCompositeLoss([(1.0, semantic_loss), (cldice_w, cldice)])

        if self.cfg.LOSS.CONTRAST.ENABLE: 
            self.loss = ContrastCELoss(
                main_loss=semantic_loss, # type: ignore
                ndim=self.dims,
                ignore_index=self.cfg.LOSS.IGNORE_INDEX,
            )
        else:
            self.loss = semantic_loss

        super().define_metrics()

    def process_test_sample(self):
        """Process a sample in the inference phase."""
        if self.cfg.MODEL.SOURCE != "torchvision":
            super().process_test_sample()
        else:
            # Skip processing image
            if "discard" in self.current_sample and self.current_sample["discard"]:
                return True

            ##################
            ### FULL IMAGE ###
            ##################
            # Make the prediction
            pred = self.model_call_func(self.current_sample["X"])
            pred = to_numpy_format(pred, self.axes_order_back)
            del self.current_sample["X"]

            if self.cfg.DATA.REFLECT_TO_COMPLETE_SHAPE:
                reflected_orig_shape = (1,) + self.current_sample["reflected_orig_shape"]
                if reflected_orig_shape != pred.shape:
                    if self.cfg.PROBLEM.NDIM == "2D":
                        pred = pred[:, -reflected_orig_shape[1] :, -reflected_orig_shape[2] :]
                    else:
                        pred = pred[
                            :,
                            -reflected_orig_shape[1] :,
                            -reflected_orig_shape[2] :,
                            -reflected_orig_shape[3] :,
                        ]

            pred = self.apply_roi_mask(pred)

            if self.current_sample["Y"] is not None:
                if pred.shape[1:-1] != self.current_sample["Y"].shape[1:-1]:
                    sshape = (pred.shape[0],) + self.current_sample["Y"].shape[1:-1] + (pred.shape[-1],)
                    pred = resize(pred, sshape, order=1)

                metric_values = self.metric_calculation(output=pred, targets=self.current_sample["Y"], train=False)
                for metric in metric_values:
                    if str(metric).lower() not in self.stats["full_image"]:
                        self.stats["full_image"][str(metric).lower()] = 0
                    self.stats["full_image"][str(metric).lower()] += metric_values[metric]
                    self.current_sample_metrics[str(metric).lower()] = metric_values[metric]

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
        assert self.torchvision_preprocessing and self.model

        # Convert first to 0-255 range if uint16
        if in_img.dtype == torch.float32:
            if torch.max(in_img) > 1:
                in_img = (self.torchvision_norm.apply_image_norm(in_img)[0] * 255).to(torch.uint8)  # type: ignore
            in_img = in_img.to(torch.uint8)

        # Apply TorchVision pre-processing
        in_img = self.torchvision_preprocessing(in_img)

        pred = self.model_call_func(in_img)
        key = "aux" if "aux" in pred else "out"

        # Save masks
        if not is_train:
            masks = np.expand_dims(np.argmax(pred[key].cpu().numpy().transpose(0, 2, 3, 1), axis=-1), -1)
            if self.save_to_disk:
                save_tif(
                    masks,
                    self.cfg.PATHS.RESULT_DIR.FULL_IMAGE,
                    [self.current_sample["X_filename"]],
                    verbose=self.cfg.TEST.VERBOSE,
                    meta=self.current_sample.get("img_meta"),
                )

        return pred[key]

    def metric_calculation(
        self,
        output: NDArray | torch.Tensor,
        targets: NDArray | torch.Tensor,
        train: bool = True,
        metric_logger: Optional[MetricLogger] = None,
    ) -> Dict:
        """
        Calculate the metrics defined in :func:`~define_metrics` function.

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
        out_metrics : dict
            Value of the metrics for the given prediction.
        """
        if isinstance(output, np.ndarray):
            _output = to_pytorch_format(
                output.copy(),
                self.axes_order,
                self.device if train else self.test_device,
                dtype=self.loss_dtype,
            )
        else:  # torch.Tensor
            if not train:
                _output = output.clone()
            else:
                _output = output

        if isinstance(targets, np.ndarray):
            _targets = to_pytorch_format(
                targets.copy(),
                self.axes_order,
                self.device if train else self.test_device,
                dtype=self.loss_dtype,
            )
        else:  # torch.Tensor
            if not train:
                _targets = targets.clone()
            else:
                _targets = targets

        # Exclude the border region from the metric computation (see 'TEST.EVAL_BORDER_CROP').
        # Train-time patches are small already and never carry this crop.
        if not train and self.cfg.TEST.EVAL_BORDER_CROP:
            border = list(self.cfg.TEST.EVAL_BORDER_CROP)
            _output = crop_border_tensor(_output, border)
            _targets = crop_border_tensor(_targets, border)

        out_metrics = {}
        list_to_use = self.train_metrics if train else self.test_metrics
        list_names_to_use = self.train_metric_names if train else self.test_metric_names

        with torch.no_grad():
            for i, metric in enumerate(list_to_use):
                val = metric(_output, _targets)
                val = val.item() if not torch.isnan(val) else 0
                out_metrics[list_names_to_use[i]] = val

                if metric_logger:
                    metric_logger.meters[list_names_to_use[i]].update(val)
        return out_metrics

    def _train_pred_preview_spec(self, n_input: int, n_gt: Optional[int], n_pred: int) -> Dict[str, List[Dict]]:
        """Prediction as one label map (argmax) and GT as labels; binary problems in gray [0, 1]."""
        pred = build_preview_spec(n_pred, "argmax", value_ranges=self._train_pred_value_ranges(n_pred))
        gt: List[Dict] = []
        if n_gt:
            if n_gt == 1 and self.cfg.DATA.N_CLASSES <= 2:
                gt = build_preview_spec(1, "split", value_ranges=[(0.0, 1.0)])
            else:
                gt = build_preview_spec(n_gt, "argmax" if n_gt > 1 else "labels")
        return {"input": build_preview_spec(n_input, "composite"), "gt": gt, "pred": pred}

    def prepare_targets(self, targets, batch):
        """
        Prepare the targets for the loss calculation.
        
        This function is used to convert the targets to the correct format
        and device, ensuring they match the model's expected input format.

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
        return to_pytorch_format(targets, self.axes_order, self.device, dtype=self.loss_dtype)

    def after_merge_patches(self, pred):
        """
        Execute steps needed after merging all predicted patches into the original image.

        Parameters
        ----------
        pred : Torch Tensor
            Model prediction.
        """
        # Save simple binarization of predictions
        if self.cfg.DATA.N_CLASSES <= 2:
            th = threshold_otsu(pred)
            pred = (pred > th).astype(np.uint8)
        else:
            _type = np.uint8 if self.cfg.DATA.N_CLASSES < 255 else np.uint16
            pred = np.expand_dims(np.argmax(pred, -1), -1).astype(_type)
        if self.return_prediction:
            self._predictions.append({"role": "final", "data": np.array(pred)})

        if self.save_to_disk:
            save_tif(
                pred,
                self.cfg.PATHS.RESULT_DIR.PER_IMAGE_BIN,
                [self.current_sample["X_filename"]],
                verbose=self.cfg.TEST.VERBOSE,
                meta=self.current_sample.get("img_meta"),
            )

    def after_full_image(self, pred: NDArray):
        """
        Execute steps needed after generating the prediction by supplying the entire image to the model.

        Parameters
        ----------
        pred : NDArray
            Model prediction.
        """
        # Save simple binarization of predictions
        if self.cfg.DATA.N_CLASSES <= 2:
            th = threshold_otsu(pred)
            pred = (pred > th).astype(np.uint8)
        else:
            _type = np.uint8 if self.cfg.DATA.N_CLASSES < 255 else np.uint16
            pred = np.expand_dims(np.argmax(pred, -1), -1).astype(_type)
        if self.return_prediction:
            self._predictions.append({"role": "final", "data": np.array(pred)})

        # Save simple binarization of predictions
        if self.save_to_disk:
            save_tif(
                pred,
                self.cfg.PATHS.RESULT_DIR.FULL_IMAGE_BIN,
                [self.current_sample["X_filename"]],
                verbose=self.cfg.TEST.VERBOSE,
                meta=self.current_sample.get("img_meta"),
            )

    def after_all_images(self):
        """Execute steps needed after predicting all images."""
        super().after_all_images()


    #########################
    ### BY CHUNKS METHODS ###
    #########################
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
            image, and the order of the list is: [[pad_before_dim1, pad_after_dim1], [pad_before_dim2, pad_after_dim2], .... 
        """
        pass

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

        added_pad : List, optional
            Context each chunk carries around its coordinates. Not needed here, as the binarization is
            done voxel by voxel, and it is removed from the returned chunks by the caller.

        Returns
        -------
        chunks : Optional[List[NDArray]]
            Processed chunks.
        """
        for i in range(len(chunks)):
            if self.cfg.DATA.N_CLASSES <= 2:
                # Otsu thresholding is not applied here because it is not working well in those cases where there
                # is no foreground mask in the patch, so we will just apply a simple binarization with a fixed 
                # threshold of 0.5
                # th = threshold_otsu(chunks[i])
                chunks[i] = (chunks[i] > 0.5).astype(np.uint8)
            else:
                chunks[i] = np.expand_dims(np.argmax(chunks[i], axis=-1), -1)

        return chunks

    def after_all_chunk_prediction_workflow_process_master_rank(self):
        """
        Place any code that needs to be done after predicting all the patches in the "by chunks" setting.
        This function is only called on the master rank.
        """
        # Nothing is needed here for semantic segmentation as the binarization is done after each patch prediction
        pass
