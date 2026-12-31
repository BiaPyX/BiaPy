"""
Synapse detection (PROBLEM.INSTANCE_SEG.TYPE 'synapses'): pre/post-synaptic sites or clefts as points.

``Synapse_Detection_Workflow`` is an ``Instance_Segmentation_Workflow`` (same model, channels and losses) whose
targets are painted from CREMI-like point annotations and whose predictions are turned into points, not instances.
"""
import os
from typing import Dict, List, Optional

import h5py
import numpy as np
import torch.distributed as dist
from numpy.typing import NDArray
from skimage.filters import threshold_otsu
from skimage.morphology import ball, dilation

from biapy.data.data_3D_manipulation import load_synapse_gt_points, read_chunked_data
from biapy.data.data_manipulation import save_tif
from biapy.data.dataset import PatchCoords
from biapy.data.ome_zarr import ngff_axes_order
from biapy.data.post_processing.post_processing import (
    collect_point_type_csv_files,
    connect_pre_post_synapse_points_by_distance,
    extract_points_in_predictions,
    extract_synful_synapses,
    remove_close_points,
    remove_close_points_by_mask,
)
from biapy.data.pre_processing import create_instance_channels
from biapy.engine.instance_seg import Instance_Segmentation_Workflow as _Instance_Segmentation_Workflow
from biapy.engine.metrics import detection_metrics
from biapy.utils.misc import is_dist_avail_and_initialized


class Synapse_Detection_Workflow(_Instance_Segmentation_Workflow):
    """Instance segmentation with point targets, point extraction and detection metrics."""

    def __init__(self, cfg, job_identifier, device, system_dict, args, **kwargs):
        """Initialize the workflow. The targets are read from the folder made in ``prepare_instance_data``."""
        super().__init__(cfg, job_identifier, device, system_dict, args, **kwargs)
        self.mask_path = cfg.DATA.TRAIN.GT_PATH
        self.chunked_on_the_fly_process = False
        self.synful = "Z" in cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS

        syn = cfg.PROBLEM.INSTANCE_SEG.SYNAPSES
        if syn.REMOVE_CLOSE_PRE_POINTS_RADIUS > 0 or syn.REMOVE_CLOSE_POST_POINTS_RADIUS > 0:
            self.post_processing["per_image"] = True
            if self.synful or not cfg.TEST.BY_CHUNKS.ENABLE:
                print("WARNING: close points are only removed with 'TEST.BY_CHUNKS.ENABLE', and not from 'F_post'+'Z'+'V'+'H'")

    def define_metrics(self):
        """INSTANCE_SEG's, plus the detection metrics of each type of point."""
        super().define_metrics()
        self.test_extra_metrics = [
            f"{m} ({x}-points)" for x in ["pre", "post", "cleft"] for m in ["Precision", "Recall", "F1", "TP", "FP", "FN"]
        ]
        self.test_metric_names += self.test_extra_metrics

    def prepare_instance_data(self):
        """
        Create the target channels from the point annotations (once, in ``DATA.<SPLIT>.INSTANCE_CHANNELS_MASK_DIR``)
        and point ``DATA.<SPLIT>.GT_PATH`` to them.

        Returns
        -------
        original_test_path, original_test_mask_path : str
            Test data and ground truth paths before the change.
        """
        data = self.cfg.DATA
        original_paths = data.TEST.PATH, data.TEST.PATH if data.TEST.INPUT_ZARR_MULTIPLE_DATA else data.TEST.GT_PATH
        train = self.cfg.TRAIN.ENABLE or data.TEST.USE_VAL_AS_TEST
        splits = {
            "TRAIN": train,
            "VAL": train and not data.VAL.FROM_TRAIN,
            "TEST": self.cfg.TEST.ENABLE and not data.TEST.USE_VAL_AS_TEST and data.TEST.LOAD_GT,
        }
        opts = []
        for tag in [t for t, used in splits.items() if used]:
            split = getattr(data, tag)
            if not os.path.isdir(split.INSTANCE_CHANNELS_MASK_DIR):
                # Some ranks may check the folder after it is created
                if is_dist_avail_and_initialized():
                    dist.barrier()
                print(f"Creating {tag} synapse channels in {split.INSTANCE_CHANNELS_MASK_DIR} (done just once)")
                create_instance_channels(self.cfg, data_type=tag.lower())
            opts += [f"DATA.{tag}.GT_PATH", split.INSTANCE_CHANNELS_MASK_DIR]
            if split.INPUT_ZARR_MULTIPLE_DATA:
                opts += [f"DATA.{tag}.INPUT_MASK_AXES_ORDER", ngff_axes_order(split.INPUT_IMG_AXES_ORDER)]
        if is_dist_avail_and_initialized():
            dist.barrier()
        for key, value in zip(opts[::2], opts[1::2]):
            print(f"{key} changed to {value}")
        self.cfg.merge_from_list(opts)

        return original_paths

    def _load_gt_info(self) -> Dict:
        """Ground truth points of the current sample and data resolution (``DATA.TEST.RESOLUTION`` without GT)."""
        if not self.use_gt:
            return {"resolution": self.resolution}
        test = self.cfg.DATA.TEST
        return load_synapse_gt_points(
            locations_path=test.INPUT_ZARR_MULTIPLE_DATA_LOCATIONS_PATH,
            resolution_path=test.INPUT_ZARR_MULTIPLE_DATA_RESOLUTION_PATH,
            partners_path=test.INPUT_ZARR_MULTIPLE_DATA_PARTNERS_PATH,
            id_path=test.INPUT_ZARR_MULTIPLE_DATA_ID_PATH,
            data_filename=os.path.join(self.current_sample["X_dir"], self.current_sample["X_filename"]),
        )

    def _extract_points(
        self, pred: NDArray, filenames: Optional[List[str]] = None, out_dir: Optional[str] = None
    ) -> Dict[str, Dict]:
        """
        Extract the points of a prediction.

        Parameters
        ----------
        pred : 4D Numpy array
            Model prediction. E.g. ``(z, y, x, channels)``.

        filenames : List of str, optional
            Name of the image saved with the points.

        out_dir : str, optional
            Directory to save the points into. Nothing is saved if not set.

        Returns
        -------
        points : dict
            ``"points"`` and ``"df"`` of each type of point (``"pre"``, ``"post"`` or ``"cleft"``).
        """
        channels = self.cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS
        syn = self.cfg.PROBLEM.INSTANCE_SEG.SYNAPSES
        if self.synful:
            pre_df, pre, post_df, post = extract_synful_synapses(
                data=pred, channels=channels, cluster_distance=5.0, out_dir=out_dir, verbose=self.cfg.TEST.VERBOSE
            )
            return {"pre": {"points": pre, "df": pre_df}, "post": {"points": post, "df": post_df}}

        points = {}
        for c, channel in enumerate(channels):
            key = channel.replace("F_", "")
            df, coords = extract_points_in_predictions(
                data=pred[..., c],
                point_type=key,
                point_creation_func=syn.POINT_CREATION_FUNCTION,
                min_th_to_be_peak=threshold_otsu(pred[..., c]) if syn.TH_TYPE == "auto" else syn.MIN_TH_TO_BE_PEAK,
                min_distance=syn.PEAK_LOCAL_MAX_MIN_DISTANCE,
                min_sigma=syn.BLOB_LOG_MIN_SIGMA,
                max_sigma=syn.BLOB_LOG_MAX_SIGMA,
                num_sigma=syn.BLOB_LOG_NUM_SIGMA,
                exclude_border=syn.EXCLUDE_BORDER,
                relative_th_value=syn.TH_TYPE in ["relative", "relative_by_patch"],
                out_dir=out_dir,
                filenames=filenames,
                verbose=self.cfg.TEST.VERBOSE,
            )
            points[key] = {"points": coords, "df": df}
        return points

    def _connect_points(self, points: Dict[str, Dict], resolution: List[int | float], out_file: str):
        """Save in ``out_file`` the pre point of each post one, if both types are available."""
        if "pre" in points and "post" in points:
            connect_pre_post_synapse_points_by_distance(
                points["pre"]["df"], points["pre"]["points"], points["post"]["df"], points["post"]["points"], resolution, out_file
            )

    def _measure_points(self, points: Dict[str, Dict], gt_info: Dict, out_dir: str, post_processing: bool = False):
        """
        Detection metrics of each type of point. Adds ``"gt"``, ``"gt_assoc"`` and ``"fps"`` to each one.

        Parameters
        ----------
        points : dict
            Points, as returned by :meth:`_extract_points`.

        gt_info : dict
            Ground truth, as returned by :meth:`_load_gt_info`.

        out_dir : str
            Directory to save the associations between ground truth and predicted points, and the false positives.

        post_processing : bool, optional
            Whether the points have been post-processed.
        """
        stats = self.stats["merge_patches_post" if post_processing else "merge_patches"]
        for key, p in points.items():
            p["gt"] = gt_info[key]
            d_metrics, p["gt_assoc"], p["fps"] = detection_metrics(
                true_points=p["gt"],
                pred_points=p["points"],
                tolerance=self.cfg.TEST.DET_TOLERANCE,
                resolution=gt_info["resolution"],
                verbose=True,
            )
            print(f"Synapse detection ({key} points) metrics{' (post-processing)' if post_processing else ''}: {d_metrics}")
            for metric, value in zip([x.lower() for x in self.test_extra_metrics if key in x], d_metrics.values()):
                stats[metric] = stats.get(metric, 0) + value
                self.current_sample_metrics[
                    f"{metric} ({key} points{', post-processing' if post_processing else ''})"
                ] = value
            if self.save_to_disk:
                prefix = os.path.join(out_dir, f"{self.current_sample['X_filename']}_pred_{key}_locations")
                p["gt_assoc"].to_csv(prefix + "_gt_assoc.csv", index=False)
                p["fps"].to_csv(prefix + "_fp.csv", index=False)

    def instance_seg_process(self, pred, filenames, out_dir, out_dir_post_proc, calculate_metrics: bool = True):
        """Extract and measure the points of a whole image. There are no instance matching results to return."""
        gt_info = self._load_gt_info()
        points = self._extract_points(pred, filenames, out_dir)
        if not self.synful:  # already connected
            self._connect_points(points, gt_info["resolution"], os.path.join(out_dir, "pre_post_mapping.csv"))
        if calculate_metrics and self.use_gt:
            self._measure_points(points, gt_info, out_dir)
        return None, None, None, None

    def after_one_chunk_raw_prediction(
        self, chunk_id: int, chunk: NDArray, chunk_in_data: PatchCoords, added_pad: List[List[int]]
    ):
        """
        Save the points of a chunk in global coordinates, one CSV per type of point.

        Parameters
        ----------
        chunk_id: int
            Chunk identifier.

        chunk : NDArray
            Predicted chunk

        chunk_in_data : PatchCoords
            Global coordinates of the chunk.

        added_pad: List of list of ints
            Padding added to the chunk, in ``[[before, after], ...]`` per axis.
        """
        # Synful needs the whole prediction to cluster the pre points
        if self.synful:
            return
        out_dir = self.cfg.PATHS.RESULT_DIR.DET_LOCAL_MAX_COORDS_CHECK
        filename = os.path.splitext(self.current_sample["X_filename"])[0]
        patch = str(chunk_id).zfill(len(str(len(self.test_generator))))
        starts = [chunk_in_data.z_start, chunk_in_data.y_start, chunk_in_data.x_start]
        for key, p in self._extract_points(chunk).items():
            df = p["df"]
            for i, (start, (before, after)) in enumerate(zip(starts, added_pad)):
                # Discard the points in the padding
                df = df[(df[f"axis-{i}"] >= before) & (df[f"axis-{i}"] < chunk.shape[i] - after)].copy()
                df[f"axis-{i}"] += start - before
            if self.save_to_disk:
                os.makedirs(out_dir, exist_ok=True)
                df.to_csv(os.path.join(out_dir, f"{filename}_patch{patch}_{key}_points.csv"), index=False)

    def after_all_chunk_prediction_workflow_process(self):
        """Nothing to do here: the points of all the chunks are gathered by the main rank."""
        pass

    def after_all_chunk_prediction_workflow_process_master_rank(self):
        """Gather the points of all the chunks, remove the close ones, connect them and measure the metrics."""
        if self.synful:
            if self.cfg.TEST.BY_CHUNKS.WORKFLOW_PROCESS.TYPE == "chunk_by_chunk":
                raise NotImplementedError
            return super().after_all_chunk_prediction_workflow_process_master_rank()

        inst = self.cfg.PROBLEM.INSTANCE_SEG
        filename = self.current_sample["X_filename"]
        stem = os.path.splitext(filename)[0]
        out_dir = self.cfg.PATHS.RESULT_DIR.DET_LOCAL_MAX_COORDS_CHECK
        gt_info = self._load_gt_info()
        resolution = gt_info["resolution"]

        points = {}
        for channel in inst.DATA_CHANNELS:
            key = channel.replace("F_", "")
            info = collect_point_type_csv_files(
                csv_dir=out_dir,
                filename=stem,
                point_type=key,
                min_th_to_be_peak=inst.SYNAPSES.MIN_TH_TO_BE_PEAK,
                th_type=inst.SYNAPSES.TH_TYPE,
            )
            coords = info["df"][["axis-0", "axis-1", "axis-2"]].to_numpy()
            points[key] = {"points": coords, "df": info["df"], "th": info["th"]}
        self._connect_points(points, resolution, os.path.join(out_dir, stem + "_pre_post_mapping.csv"))
        if self.use_gt:
            self._measure_points(points, gt_info, out_dir)

        if self.post_processing["per_image"]:
            out_dir = self.cfg.PATHS.RESULT_DIR.DET_LOCAL_MAX_COORDS_CHECK_POST_PROCESSING
            os.makedirs(out_dir, exist_ok=True)
            for key, p in points.items():
                radius = (
                    inst.SYNAPSES.REMOVE_CLOSE_PRE_POINTS_RADIUS
                    if key == "pre"
                    else inst.SYNAPSES.REMOVE_CLOSE_POST_POINTS_RADIUS
                )
                if radius > 0:
                    if inst.SYNAPSES.REMOVE_CLOSE_POINTS_RADIUS_BY_MASK:
                        fpath = os.path.join(self.cfg.PATHS.RESULT_DIR.PER_IMAGE, stem + ".zarr")
                        pred_file, pred = read_chunked_data(fpath)
                        p["points"], dropped = remove_close_points_by_mask(
                            points=p["points"],
                            radius=radius,
                            raw_predictions=pred,
                            bin_th=p["th"],
                            resolution=resolution,
                            channel_to_look_into=inst.DATA_CHANNELS.index("F_" + key),
                            data_axes_order=self.chunked_output_axes(fpath),
                            return_drops=True,
                        )
                        if isinstance(pred_file, h5py.File):
                            pred_file.close()
                    else:
                        p["points"], dropped = remove_close_points(p["points"], radius, resolution, return_drops=True)
                    p["df"] = p["df"].drop(p["df"].index[dropped])
                if self.save_to_disk:
                    p["df"].to_csv(os.path.join(out_dir, f"{filename}_pred_{key}_locations.csv"), index=False)
            self._connect_points(points, resolution, os.path.join(out_dir, f"{filename}_pre_post_mapping.csv"))
            if self.use_gt:
                self._measure_points(points, gt_info, out_dir, post_processing=True)

        if self.cfg.TEST.BY_CHUNKS.SAVE_OUT_TIF and self.save_to_disk:
            self._save_points_as_tif(points, out_dir)

    def _save_points_as_tif(self, points: Dict[str, Dict], out_dir: str):
        """
        Save images to check the points: predicted ids and, with ground truth, its ids and the TPs (green), FNs (red)
        and FPs (blue) of each type of point.

        Parameters
        ----------
        points : dict
            Points of :meth:`after_all_chunk_prediction_workflow_process_master_rank`.

        out_dir : str
            Directory to save the images into.
        """
        shape = tuple(self.current_sample["X"].shape[:3])

        def paint(coords, values, channels, dtype):
            """Paint each point with its value(s), skipping those outside the image, and dilate them."""
            img = np.zeros(shape + (channels,), dtype=dtype)
            for coord, value in zip(coords, values):
                coord = tuple(int(x) for x in coord)
                if all(0 <= x < s for x, s in zip(coord, shape)):
                    img[coord] = value
            return np.stack([dilation(img[..., c], ball(3)) for c in range(channels)], axis=-1)

        images = {
            "points": np.concatenate([paint(p["points"], p["df"][f"{k}_id"], 1, np.uint16) for k, p in points.items()], -1)
        }
        if self.use_gt:
            gt = {k: [np.array(c) - 1 for c in p["gt"]] for k, p in points.items()}
            images["gt_ids"] = np.concatenate([paint(c, range(1, len(c) + 1), 1, np.uint16) for c in gt.values()], -1)
            for key, p in points.items():
                tags = p["gt_assoc"].sort_values("gt_id")["tag"]
                fps = p["fps"][["axis-0", "axis-1", "axis-2"]].to_numpy()
                images[f"{key}_point_assoc"] = paint(
                    gt[key] + list(fps),
                    [(0, 255, 0) if t == "TP" else (255, 0, 0) for t in tags] + [(0, 0, 255)] * len(fps),
                    3,
                    np.uint8,
                )
        for name, img in images.items():
            save_tif(
                np.expand_dims(img, 0),
                out_dir,
                [f"{self.current_sample['X_filename']}_{name}.tif"],
                verbose=self.cfg.TEST.VERBOSE,
                meta=self.current_sample.get("img_meta"),
            )
