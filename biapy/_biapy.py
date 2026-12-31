import copy
import csv
import io
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
import re
import socket
import subprocess
import sys
import threading
import time
import argparse
import datetime
import ntpath
import yaml
import warnings
import torch
import pooch
import torch.distributed as dist
from shutil import copyfile
import numpy as np
import importlib
import importlib.util
from importlib.resources import files
from yacs.config import CfgNode as CN
from typing import (
    Any,
    Optional,
    Dict,
    List,
    Tuple,
    Union,
)
from bioimageio.spec.model.v0_5 import (
    Author,
    Maintainer,
    CiteEntry,
    Doi,
    HttpUrl,
    LicenseId,
    PytorchStateDictWeightsDescr,
    AxisId,
    BatchAxis,
    ChannelAxis,
    FileDescr,
    Identifier,
    InputTensorDescr,
    OutputTensorDescr,
    IntervalOrRatioDataDescr,
    SpaceInputAxis,
    SpaceOutputAxis,
    SpaceOutputAxisWithHalo,
    SizeReference,
    TensorId,
    WeightsDescr,
    ArchitectureFromFileDescr,
    ModelDescr,
    FileDescr_dependencies,
)
from packaging.version import Version
from bioimageio.spec.common import Sha256
from bioimageio.spec import save_bioimageio_package
from bioimageio.spec.dataset.v0_3 import LinkedDataset

import biapy
from biapy.utils.misc import (
    init_devices,
    is_dist_avail_and_initialized,
    set_seed,
    get_rank,
    is_main_process,
    get_world_size,
    setup_for_distributed,
    compute_threads_and_workers,
    load_checkpoint_file,
    restore_std_streams_on_error,
)
from biapy.models.bmz_utils import (
    create_model_doc,
    create_environment_file_for_model,
    create_model_cover,
    get_bmz_model_info,
    bmz_output_codes,
    bmz_output_channel_names,
    cellpose_export_kwargs,
    cellpose_labels,
    cellpose_head_reorder,
    trained_model_test_outputs,
)
from biapy.models import adapt_bmz_model_kwargs, BMZ_CELLPOSE_CHANNELS, BMZ_CELLPOSE_POSTPROCESSING
from biapy.config.config import Config, update_dependencies, filter_cfg_to_schema, remove_job_paths
from biapy.engine.check_configuration import (
    check_configuration,
    convert_old_model_cfg_to_current_version,
    diff_between_configs,
)
from biapy.utils.util import create_file_sha256sum
from biapy.data.data_manipulation import ensure_2d_shape, ensure_3d_shape, imread, to_biapy_shape
from biapy.models.bmz_search import list_compatible_bmz_models
from biapy.wizard.config_builder import WizardError, _check_targets, write_config
from biapy.wizard.config_builder import build_config as build_wizard_config  # not BiaPy's build_config below
from biapy.wizard.data_check import check_folder


class _Tee:
    """
    Replaces stdout/stderr to write to several streams at once (e.g. mirror them to a log file), but only for the
    thread that installed it: the other threads (e.g. the program BiaPy is embedded in, which may talk to its host
    through stdout) keep writing to the stream it replaced.
    """

    def __init__(self, replaced, *streams):
        self._replaced = replaced._replaced if isinstance(replaced, _Tee) else replaced
        self._streams = streams
        self._owner = threading.get_ident()

    def redirects_current_thread(self):
        """Whether what the current thread writes goes to BiaPy's streams (see ``_biapy_print``)."""
        return threading.get_ident() == self._owner

    def _targets(self):
        return self._streams if self.redirects_current_thread() else (self._replaced,)

    def write(self, data):
        for s in self._targets():
            s.write(data)
            s.flush()

    def flush(self):
        for s in self._targets():
            s.flush()

    def fileno(self):
        try:
            return self._targets()[0].fileno()
        except (AttributeError, OSError) as e:
            raise io.UnsupportedOperation("redirected stream has no fileno") from e

    def isatty(self):
        return not self.redirects_current_thread() and self._replaced.isatty()


GpuArg = Union[str, int, List[Union[str, int]], Tuple[Union[str, int], ...], None]


def _normalize_gpu_arg(gpu: GpuArg) -> str:
    """Normalize 'gpu' (str, int, or list/tuple of either) into a CUDA_VISIBLE_DEVICES-style string."""
    if gpu is None:
        return ""
    if isinstance(gpu, str):
        return gpu.strip()
    if isinstance(gpu, int):
        return str(gpu)
    if isinstance(gpu, (list, tuple)):
        return ",".join(str(g).strip() for g in gpu)
    raise TypeError(
        f"'gpu' must be a str, int, list or tuple (got {type(gpu).__name__}). "
        "Examples: gpu=0, gpu='0', gpu='0,1', gpu=[0, 1]."
    )


def _as_file_descr(source: Any) -> Any:
    """Wrap a path/URL as a BMZ file description (required by bioimageio.spec >= 0.5.12)."""
    if isinstance(source, (str, Path)):
        return {"source": source}
    return source


class BiaPy:
    @restore_std_streams_on_error
    def __init__(
        self,
        config: Union[str, dict, CN],
        result_dir: Optional[str] = None,
        name: Optional[str] = "unknown_job",
        run_id: Optional[int] = 1,
        gpu: GpuArg = "",
        world_size: Optional[int] = 1,
        local_rank: Optional[int] = -1,
        dist_on_itp: Optional[bool] = False,
        dist_url: Optional[str] = "env://",
        dist_backend: Optional[str] = "nccl",
        verbose: Optional[bool] = False,
        save_files: Optional[bool] = None,
    ):
        """
        Run the main functionality of the job.

        Parameters
        ----------
        config: str or dict or CfgNode
            Configuration source. It can be a path to a YAML file, a dict of overrides (e.g.
            from :func:`biapy.build_config`), a YACS ``CfgNode``, or a path to a BiaPy ``.pth``
            checkpoint (the configuration is embedded in it, so the workflow is rebuilt for
            inference). The in-memory forms allow running BiaPy without a YAML file on disk.

        result_dir: str, optional
            Path where the job outputs (results, checkpoints, logs, config backup) are stored.
            If omitted, BiaPy runs ephemerally (nothing is written to disk) and only in-memory
            prediction is available; operations that must write then raise a clear error. See
            ``save_files``.

        name: str, optional
            Job name. Defaults to "unknown_job".

        run_id: int, optional
            Run number of the same job. Defaults to 1.

        gpu: str, int, list or tuple, optional
            GPU number(s) according to 'nvidia-smi' command, or "mps" for Apple Silicon. Accepts
            a single value (``0`` or ``"0"``) or multiple (``"0,1"``, ``[0, 1]``, ``(0, 1)``).
            Defaults to "" (CPU).

        world_size: int, optional
            Number of distributed processes. Defaults to 1.

        local_rank: int, optional
            Node rank for distributed training. Necessary for using the torch.distributed.launch utility. Defaults to -1.

        dist_on_itp: bool, optional
            If True, distributed training is performed. Defaults to False.

        dist_url: str, optional
            URL used to set up distributed training. Defaults to 'env://'.

        dist_backend: str, optional
            Backend to use in distributed mode. Should be either 'nccl' or 'gloo'. Defaults to 'nccl'.

        verbose: bool, optional
            Whether to mirror BiaPy's regular output to the console while building the
            workflow. Defaults to ``False`` so that constructing a :class:`BiaPy` through the
            Python API is quiet (everything is still written to the run log file). The CLI
            entry point sets it to ``True``. Regardless of this flag, running the workflow
            (:meth:`train`, :meth:`test`, :meth:`predict`, :meth:`run_job`) mirrors its output
            to the console. Use :meth:`print_config` / ``print(biapy)`` to inspect the
            configuration on demand.

        save_files: bool, optional
            Whether BiaPy is allowed to write files to disk (config backup, run log, ...).
            Defaults to ``None``, meaning it follows ``result_dir``: it writes when a
            ``result_dir`` is given and stays ephemeral (nothing written) when it is not. Pass
            ``True`` to force writing (a ``result_dir`` is then required) or ``False`` to force
            an ephemeral run even when a ``result_dir`` is given.
        """
        self.verbose = bool(verbose)

        # Real console streams, captured before anything redirects them. Used instead of
        # sys.__stdout__/__stderr__ so output reaches Jupyter's live OutStream, not just the
        # process-level stream (which a notebook cell doesn't render until it's closed/flushed).
        self._console_stdout = sys.stdout
        self._console_stderr = sys.stderr

        # Third instantiation option: a model checkpoint as the configuration source. A BiaPy
        # '.pth' embeds the whole configuration, so the workflow is rebuilt from it (see
        # BiaPy.load_workflow_from_model for BMZ ids). '.safetensors' has no embedded config.
        if isinstance(config, str) and (config.endswith(".pth") or config.endswith(".safetensors")):
            config = self._config_from_checkpoint(config)

        if dist_backend not in ["nccl", "gloo"]:
            raise ValueError("Invalid value for 'dist_backend'. Should be either 'nccl' or 'gloo'.")

        # File writing follows result_dir: with a result_dir we write there, without one we run
        # ephemerally (nothing on disk), which is enough to load a model and predict in memory.
        # save_files can force it either way; forcing writes without a result_dir is an error.
        self._result_dir_provided = result_dir is not None and result_dir != ""
        if save_files is None:
            self.save_files = self._result_dir_provided
        else:
            self.save_files = bool(save_files)
        if self.save_files and not self._result_dir_provided:
            raise ValueError(
                "save_files=True needs a 'result_dir' to write results, checkpoints and logs. "
                "Pass result_dir=..., or omit save_files (it defaults to writing only when a "
                "result_dir is given)."
            )
        if not self._result_dir_provided:
            # Throwaway base for the internal path strings; nothing is ever written there.
            result_dir = os.path.join(tempfile.gettempdir(), "biapy_ephemeral")

        self.args = argparse.Namespace(
            config=config,
            result_dir=result_dir,
            name=name,
            run_id=run_id,
            gpu=_normalize_gpu_arg(gpu),
            world_size=world_size,
            local_rank=local_rank,
            dist_on_itp=dist_on_itp,
            dist_url=dist_url,
            dist_backend=dist_backend,
        )

        ############
        #  CHECKS  #
        ############

        # Job complete name
        self.job_identifier = self.args.name + "_" + str(self.args.run_id)

        # Prepare working dir
        self.job_dir = os.path.join(self.args.result_dir, self.args.name)
        self.cfg_bck_dir = os.path.join(self.job_dir, "config_files")
        if self.save_files:
            os.makedirs(self.cfg_bck_dir, exist_ok=True)
        if isinstance(self.args.config, str):
            head, tail = ntpath.split(self.args.config)
            self.cfg_filename = tail if tail else ntpath.basename(head)
        else:
            # In-memory config (dict/CfgNode): synthesize a filename for logs and backups.
            self.cfg_filename = str(self.args.name) + ".yaml"

        now = datetime.datetime.now()
        self.log_timestamp = now.strftime("%Y_%m_%d_%H_%M_%S")
        self._stdout_log_file = None
        self._stdout_log_path = None
        self._null_stream = None

        # Config and log share run_id + timestamp so each run has a matching pair.
        cfg_root, cfg_ext = os.path.splitext(self.cfg_filename)
        self.cfg_file = os.path.join(
            self.cfg_bck_dir, f"{cfg_root}_{self.args.run_id}_{self.log_timestamp}{cfg_ext}"
        )

        # Buffer output until we know the rank 0 log file. In quiet mode it is not mirrored to
        # the console, so building the workflow is silent.
        _early_buf = io.StringIO()
        if self.verbose:
            sys.stdout = _Tee(sys.stdout, self._console_stdout, _early_buf)
            sys.stderr = _Tee(sys.stderr, self._console_stderr, _early_buf)
        else:
            sys.stdout = _Tee(sys.stdout, _early_buf)
            sys.stderr = _Tee(sys.stderr, _early_buf)

        print("Date     : {}".format(now.strftime("%Y-%m-%d %H:%M:%S")))
        print("Arguments: {}".format(self.args))
        print("Job      : {}".format(self.job_identifier))
        print("BiaPy    : {}".format(biapy.__version__))
        print("Python   : {}".format(sys.version.split("\n")[0]))
        print("PyTorch  : {}".format(torch.__version__))

        # Load the raw config from the source (YAML path, dict or CfgNode)
        original_cfg = self._load_raw_config(self.args.config)

        # Back up the config file when a path was given (in-memory configs are backed up later)
        if self.save_files and is_main_process() and isinstance(self.args.config, str):
            copyfile(self.args.config, self.cfg_file)

        # Merge configuration file with the default settings
        cfg_manager = Config(self.job_dir, self.job_identifier)

        # Translates the input config it to current version
        temp_cfg = CN(convert_old_model_cfg_to_current_version(original_cfg))
        if cfg_manager._C.PROBLEM.PRINT_OLD_KEY_CHANGES:
            print("The following changes were made in order to adapt the input configuration:")
            diff_between_configs(original_cfg, temp_cfg)
        del original_cfg
        cfg_manager._C.merge_from_other_cfg(temp_cfg)
        update_dependencies(cfg_manager)

        # GPU selection
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = self.args.gpu

        opts = []
        if self.args.gpu != "" and torch.cuda.is_available() and torch.cuda.device_count() > 0:
            os.environ["CUDA_VISIBLE_DEVICES"] = self.args.gpu
            self.num_gpus = len(np.unique(np.array(self.args.gpu.strip().split(","))))
            opts.extend(["SYSTEM.NUM_GPUS", self.num_gpus])
        else:
            self.num_gpus = 0
            opts.extend(["SYSTEM.NUM_GPUS", self.num_gpus])

        # GPU management — distributed rank is known after this call
        self.device = init_devices(self.args, cfg_manager.get_cfg_defaults())
        cfg_manager._C.merge_from_list(opts)
        self.cfg: CN = cfg_manager.get_cfg_defaults()

        # Back up in-memory configs once fully resolved (mirrors the copyfile done for paths).
        # The output locations derived from this job are left out, so running the backup again
        # with another result_dir/name writes there instead of into this job's folders.
        if self.save_files and is_main_process() and not isinstance(self.args.config, str):
            cfg_backup = filter_cfg_to_schema(
                self._load_raw_config(self.cfg), Config(self.job_dir, self.job_identifier).get_cfg_defaults()
            )
            remove_job_paths(cfg_backup, self.job_dir, self.job_identifier)
            with open(self.cfg_file, "w", encoding="utf8") as stream:
                yaml.safe_dump(cfg_backup, stream, default_flow_style=False)

        # Rank is settled: on rank 0 open the log file (unless disabled) and flush the buffer
        # into it. In verbose mode the buffer was already shown live on the console.
        sys.stdout = self._console_stdout
        sys.stderr = self._console_stderr
        if self.save_files and is_main_process():
            logs_dir = self.cfg.LOG.LOG_DIR
            os.makedirs(logs_dir, exist_ok=True)
            self._stdout_log_path = os.path.join(
                logs_dir,
                f"{self.job_identifier}_log_{self.args.run_id}_{self.log_timestamp}.txt",
            )
            self._stdout_log_file = open(self._stdout_log_path, "w", encoding="utf-8", buffering=1)
            self._stdout_log_file.write(_early_buf.getvalue())
            self._stdout_log_file.flush()
        _early_buf.close()
        # Route the rest of construction: silent unless verbose (see _route).
        self._route(mirror_console=self.verbose)

        # Reproducibility
        set_seed(self.cfg.SYSTEM.SEED)

        # Number of CPU calculation
        cpu_budget, cpu_per_rank, main_threads, num_workers = compute_threads_and_workers(
            user_num_cpus=self.cfg.SYSTEM.NUM_CPUS,
            world_size=get_world_size(),
            training_samples=None,
            max_workers_cap=8,  # To avoid too many workers that can lead to memory issues
        )
        # Set threads for the main (rank) process
        torch.set_num_threads(main_threads)
        # 'set_num_interop_threads' can only be set once per process; guard it so several
        # BiaPy instances can be created in the same process (e.g. multi-workflow predict).
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        self.cfg.merge_from_list(["SYSTEM.NUM_CPUS", cpu_budget])

        print(
            f"CPU budget(total)={cpu_budget} | per_rank={cpu_per_rank} | "
            f"main_threads={main_threads} | num_workers(per_rank)={num_workers} | "
            f"world_size={get_world_size()}"
        )
        
        merge_bmz_workflow_options(self.cfg)
        check_configuration(self.cfg, self.job_identifier)
        print("Configuration details:")
        print(self.cfg)

        # System resources resolved above; kept so the workflow can be rebuilt after a config
        # change (see update_config / _build_workflow) without recomputing them.
        self._system_dict = {
            "cpu_budget": cpu_budget,
            "cpu_per_rank": cpu_per_rank,
            "main_threads": main_threads,
            "num_workers_hint": num_workers,
        }

        ##########################
        #       TRAIN/TEST       #
        ##########################
        self._build_workflow()

        # Quiet (API) mode: give the console back so the interactive session stays clean;
        # each run re-attaches output via _run_output. Verbose (CLI) keeps the tee until run_job.
        if not self.verbose:
            self._restore_std_streams()

    def _build_workflow(self):
        """
        Instantiate the workflow object from the current :attr:`cfg`.

        Resolves the workflow class from ``PROBLEM.TYPE`` and constructs it. This is where much
        config-derived state is decided (dimensionality, resolution, axes order, post-processing
        flags, checkpoint consistency, metrics, ...) and where ``cfg`` gets frozen, so
        :meth:`update_config` calls it again to refresh that state. Expects a defrosted ``cfg``.
        """
        workflowname = str(self.cfg.PROBLEM.TYPE).lower()
        # INSTANCE_SEG variants with their own module, all of them an Instance_Segmentation_Workflow
        if self.cfg.PROBLEM.TYPE == "INSTANCE_SEG": 
            if self.cfg.PROBLEM.INSTANCE_SEG.MEMBRANE_REPAIR.ENABLE:
                workflowname = "membrane_repair"
            elif self.cfg.PROBLEM.INSTANCE_SEG.TYPE == "synapses":
                workflowname = "synapse_detection"
            elif self.cfg.PROBLEM.TRACKING.ENABLE:
                workflowname = "tracking"
        mdl = importlib.import_module("biapy.engine." + workflowname)
        names = [x for x in mdl.__dict__ if not x.startswith("_")]
        globals().update({k: getattr(mdl, k) for k in names})
        name = [x for x in names if "Base" not in x and "Workflow" in x][0]

        print("*~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~*")
        print(f"Initializing {name}")
        print("*~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~*\n")
        self.workflow = getattr(mdl, name)(
            self.cfg,
            self.job_identifier,
            self.device,
            system_dict=self._system_dict,
            args=self.args,
        )
        self.workflow.log_timestamp = self.log_timestamp

    def _null_sink(self):
        """Lazily-opened /dev/null writer used to discard output (keeps a valid fileno)."""
        if self._null_stream is None:
            self._null_stream = open(os.devnull, "w")
        return self._null_stream

    def _route(self, mirror_console: bool):
        """
        Point stdout/stderr where output should go: to the console (plus the log file when
        one exists) if ``mirror_console``, otherwise silently (log file only, or /dev/null
        when no file is written).
        """
        log = self._stdout_log_file
        if mirror_console:
            extra = [log] if log is not None else []
            sys.stdout = _Tee(sys.stdout, self._console_stdout, *extra)
            sys.stderr = _Tee(sys.stderr, self._console_stderr, *extra)
        else:
            target = log if log is not None else self._null_sink()
            sys.stdout = _Tee(sys.stdout, target)
            sys.stderr = _Tee(sys.stderr, target)

    def _restore_std_streams(self):
        """Give stdout/stderr back to the real console."""
        sys.stdout = self._console_stdout
        sys.stderr = self._console_stderr

    @contextmanager
    def _run_output(self, mirror_console: bool = True):
        """
        Route BiaPy's output for the duration of a run, restoring the previous streams after.

        ``mirror_console`` shows the output on the console (and log file); when ``False`` the
        run is silent (log file only, or discarded when no file is written).
        """
        prev_out, prev_err = sys.stdout, sys.stderr
        self._route(mirror_console=mirror_console)
        try:
            yield
        finally:
            if self._stdout_log_file is not None:
                self._stdout_log_file.flush()
            sys.stdout, sys.stderr = prev_out, prev_err

    def print_config(self):
        """
        Print the full resolved configuration of the workflow to the console.

        This is the configuration dump that BiaPy prints automatically when run from the CLI;
        through the Python API construction is quiet, so call this to inspect it on demand.
        Use ``print(biapy)`` (or :meth:`__repr__`) for a short summary instead.
        """
        print("Configuration details:")
        print(self.cfg)

    @staticmethod
    def _render_table(header: str, rows) -> str:
        """Render a ``header`` plus aligned ``(label, value)`` rows as a boxed text block."""
        rows = [(str(label), str(value)) for label, value in rows]
        label_w = max((len(label) for label, _ in rows), default=0)
        value_w = max((len(value) for _, value in rows), default=0)
        width = max(len(header), label_w + 2 + value_w)
        lines = [header, "=" * width]
        lines += ["{}: {}".format(label.ljust(label_w), value) for label, value in rows]
        return "\n".join(lines)

    def _model_desc(self) -> str:
        """Short model description: BMZ id, torchvision or BiaPy architecture (no details)."""
        cfg = self.cfg
        source = str(cfg.MODEL.SOURCE).lower()
        if source == "bmz":
            return "BMZ: {}".format(cfg.MODEL.BMZ.SOURCE_MODEL_ID)
        if source == "torchvision":
            return "torchvision: {}".format(cfg.MODEL.ARCHITECTURE)
        return str(cfg.MODEL.ARCHITECTURE)

    def _enabled_augmentations(self):
        """List the augmentation toggles that are switched on (each has a sibling ``*_PROB``)."""
        aug = self.cfg.AUGMENTOR
        enabled = []
        for key in aug.keys():
            if isinstance(aug[key], bool) and aug[key] and (key + "_PROB") in aug:
                enabled.append(key)
        return enabled

    def _enabled_postprocessing(self):
        """List enabled TEST.POST_PROCESSING methods (top-level bools and nested ``.ENABLE`` groups)."""
        pp = self.cfg.TEST.POST_PROCESSING
        enabled = []
        for key in pp.keys():
            value = pp[key]
            if isinstance(value, bool) and value:
                enabled.append(key)
            elif isinstance(value, CN) and bool(getattr(value, "ENABLE", False)):
                enabled.append(key)
        return enabled

    def _device_desc(self) -> str:
        """Human-readable compute target: GPU count and device, or CPU."""
        num_gpus = int(getattr(self, "num_gpus", 0) or 0)
        device = str(getattr(self, "device", "?"))
        if num_gpus > 0:
            return "{} GPU(s) [{}]".format(num_gpus, device)
        return "CPU [{}]".format(device)

    def _file_rows(self):
        """Rows describing the files being written (empty when file writing is disabled)."""
        if not self.save_files:
            return [("Files", "disabled (save_files=False)")]
        rows = []
        if self._stdout_log_path:
            rows.append(("Log file", str(self._stdout_log_path)))
        if getattr(self, "cfg_file", None):
            rows.append(("Config file", str(self.cfg_file)))
        return rows

    def _require_writable_output(self, action: str):
        """Raise a clear error if ``action`` needs to write to disk but no output dir is available."""
        if self._result_dir_provided and self.save_files:
            return
        reasons = []
        if not self._result_dir_provided:
            reasons.append("no 'result_dir' was provided")
        if not self.save_files:
            reasons.append("file writing is disabled (save_files=False)")
        raise ValueError(
            "{} needs to write files to disk, but {}. Rebuild the BiaPy object with "
            "result_dir=... and save_files=True.".format(action, " and ".join(reasons))
        )

    def _task_requires_disk(self) -> bool:
        """Workflows that must write intermediate files to complete (synapse detection, by-chunks)."""
        cfg = self.cfg
        if cfg.PROBLEM.TYPE == "INSTANCE_SEG" and str(cfg.PROBLEM.INSTANCE_SEG.TYPE) == "synapses":
            return True
        if cfg.TEST.BY_CHUNKS.ENABLE:
            return True
        return False

    def _summary(self) -> str:
        """Build a human-readable, multi-line summary of the configured workflow."""
        cfg = self.cfg

        # Workflow class name (e.g. "Instance_Segmentation_Workflow"), falling back to PROBLEM.TYPE.
        workflow_cls = type(getattr(self, "workflow", None)).__name__
        if not getattr(self, "workflow", None):
            workflow_cls = str(cfg.PROBLEM.TYPE)

        # Enabled phases.
        phases = []
        if cfg.TRAIN.ENABLE:
            phases.append("train")
        if cfg.TEST.ENABLE:
            phases.append("test")
        phases = ", ".join(phases) if phases else "none"

        rows = [
            ("Job", "{} (run {})".format(self.args.name, self.args.run_id)),
            ("Workflow", "{}  [{}]".format(cfg.PROBLEM.TYPE, workflow_cls)),
            ("Dimensions", str(cfg.PROBLEM.NDIM)),
            ("Patch size", str(tuple(cfg.DATA.PATCH_SIZE))),
            ("Classes", str(cfg.DATA.N_CLASSES)),
            ("Model", self._model_desc()),
            ("Phases enabled", phases),
        ]

        # Checkpoint that will be / was loaded (useful after load_workflow_from_model).
        if cfg.MODEL.LOAD_CHECKPOINT and cfg.PATHS.CHECKPOINT_FILE:
            rows.append(("Checkpoint", str(cfg.PATHS.CHECKPOINT_FILE)))

        rows.append(("Device", self._device_desc()))
        rows.append(("BiaPy version", str(biapy.__version__)))
        return self._render_table("BiaPy workflow", rows)

    def print_train_info(self):
        """
        Print a concise overview of the training configuration.

        Shows the model (without architecture details) and its source, the patch size, the
        compute device(s), number of epochs, learning rate, optimizer, batch size and the
        enabled augmentations. Use :meth:`print_config` for the full configuration dump.
        """
        cfg = self.cfg
        augs = self._enabled_augmentations()
        if not cfg.AUGMENTOR.ENABLE:
            augs_desc = "disabled"
        elif augs:
            augs_desc = "{} ({})".format(len(augs), ", ".join(augs))
        else:
            augs_desc = "enabled (none selected)"

        # LR / optimizer are stored as single-element lists in the config.
        lr = cfg.TRAIN.LR[0] if isinstance(cfg.TRAIN.LR, (list, tuple)) and cfg.TRAIN.LR else cfg.TRAIN.LR
        optimizer = (
            cfg.TRAIN.OPTIMIZER[0]
            if isinstance(cfg.TRAIN.OPTIMIZER, (list, tuple)) and cfg.TRAIN.OPTIMIZER
            else cfg.TRAIN.OPTIMIZER
        )
        scheduler = cfg.TRAIN.LR_SCHEDULER.NAME if cfg.TRAIN.LR_SCHEDULER.NAME else "none"

        rows = [
            ("Enabled", str(cfg.TRAIN.ENABLE)),
            ("Model", self._model_desc()),
            ("Model source", str(cfg.MODEL.SOURCE)),
            ("Patch size", str(tuple(cfg.DATA.PATCH_SIZE))),
            ("Device", self._device_desc()),
            ("Epochs", str(cfg.TRAIN.EPOCHS)),
            ("Batch size", str(cfg.TRAIN.BATCH_SIZE)),
            ("Learning rate", str(lr)),
            ("Optimizer", str(optimizer)),
            ("LR scheduler", str(scheduler)),
            ("Patience", str(cfg.TRAIN.PATIENCE)),
            ("Train data", str(cfg.DATA.TRAIN.PATH)),
            ("Augmentations", augs_desc),
        ]
        rows += self._file_rows()
        print(self._render_table("BiaPy training configuration", rows))

    def print_test_info(self):
        """
        Print a concise overview of the inference/test configuration.

        Shows the test data path, whether ground truth is provided, the patch overlap and
        padding used to stitch predictions, and the enabled post-processing methods. Use
        :meth:`print_config` for the full configuration dump.
        """
        cfg = self.cfg
        load_gt = bool(cfg.DATA.TEST.LOAD_GT)
        gt_desc = "yes ({})".format(cfg.DATA.TEST.GT_PATH) if load_gt else "no"

        pp = self._enabled_postprocessing()
        pp_desc = ", ".join(pp) if pp else "none"

        rows = [
            ("Enabled", str(cfg.TEST.ENABLE)),
            ("Test data", str(cfg.DATA.TEST.PATH)),
            ("Ground truth", gt_desc),
            ("Patch size", str(tuple(cfg.DATA.PATCH_SIZE))),
            ("Overlap", str(tuple(cfg.DATA.TEST.OVERLAP))),
            ("Padding", str(tuple(cfg.DATA.TEST.PADDING))),
            ("Device", self._device_desc()),
            ("Post-processing", pp_desc),
        ]
        rows += self._file_rows()
        print(self._render_table("BiaPy test configuration", rows))

    def update_config(
        self,
        updates: Optional[dict] = None,
        check: bool = False,
        rebuild: bool = True,
        **kwargs,
    ):
        """
        Update configuration values on an already-built :class:`BiaPy` instance.

        Values are applied in place to :attr:`cfg` (the workflow shares the same object), so
        this is the way to tweak the configuration after construction, e.g. to enable a phase
        or change training hyper-parameters before calling :meth:`train` / :meth:`test`.

        By default the workflow is **rebuilt** afterwards (see ``rebuild``). This matters
        because the workflow object decides a lot of state from the configuration at
        construction time and then freezes ``cfg`` (dimensionality, resolution, axes order,
        post-processing flags, checkpoint consistency, metrics, ...). Editing ``cfg`` alone
        would leave that cached state stale, so a structural change (``PROBLEM.*``, ``MODEL.*``,
        ``DATA.PATCH_SIZE``, ``DATA.N_CLASSES``, ``TEST.POST_PROCESSING.*``, ...) could crash
        later. Rebuilding re-derives it from the new configuration.

        Parameters
        ----------
        updates : dict, optional
            Mapping of dotted config keys to values, e.g.
            ``{"TRAIN.ENABLE": True, "TRAIN.EPOCHS": 100}``.

        check : bool, optional
            When ``True``, re-run :func:`check_configuration` after applying the changes so
            inconsistencies are reported immediately. Defaults to ``False``. Note that
            rebuilding the workflow (the default) already re-validates a good part of the
            configuration.

        rebuild : bool, optional
            When ``True`` (default), rebuild the workflow object so its construction-time
            cached state reflects the new configuration. Set to ``False`` only for changes you
            know are read fresh at run time (e.g. ``TRAIN.EPOCHS``, ``TRAIN.LR``, data paths)
            to avoid the cost of reconstruction (which also drops any already-prepared model).

        kwargs : optional
            Convenience form where ``__`` in a keyword is turned into ``.`` (e.g.
            ``TRAIN__EPOCHS=100`` is ``"TRAIN.EPOCHS"``).

        Returns
        -------
        CfgNode
            The updated configuration (also available as :attr:`cfg`).

        Notes
        -----
        ``SYSTEM.*`` options (GPUs, CPUs, seed, distributed backend) and the compute device
        are resolved once when the :class:`BiaPy` object is created, before the workflow
        exists, so they cannot be changed here — build a new ``BiaPy(config, gpu=...)`` for
        that. The training/test data pipelines themselves are built lazily inside
        :meth:`train` / :meth:`test`, so enabling a phase and pointing it at the data is
        enough to run it.
        """
        merged = dict(updates) if updates else {}
        for key, value in kwargs.items():
            merged[key.replace("__", ".")] = value
        if not merged:
            return self.cfg

        # SYSTEM.* / device are fixed at object creation and can't be reflected by rebuilding
        # only the workflow, so reject them instead of silently ignoring the change.
        process_keys = [k for k in merged if str(k).split(".")[0] == "SYSTEM"]
        if process_keys:
            raise ValueError(
                "SYSTEM.* options (GPUs, CPUs, seed, distributed backend) are decided when the "
                "BiaPy object is created and cannot be changed with update_config (offending "
                "keys: {}). Build a new BiaPy(config, gpu=..., ...) instead.".format(
                    ", ".join(sorted(process_keys))
                )
            )

        opts = []
        for key, value in merged.items():
            opts.extend([key, value])

        was_frozen = self.cfg.is_frozen()
        self.cfg.defrost()
        try:
            # merge_from_list validates key names/types and raises a clear error on typos.
            self.cfg.merge_from_list(opts)
            update_dependencies(self.cfg)
            if any(str(k).startswith("MODEL.") for k in merged):
                merge_bmz_workflow_options(self.cfg)
            if check:
                check_configuration(self.cfg, self.job_identifier)
            if rebuild:
                # Rebuild the workflow so its cached construction-time state matches the new
                # config (quiet unless verbose, like the initial build).
                with self._run_output(mirror_console=self.verbose):
                    self._build_workflow()
        finally:
            # The workflow build usually freezes cfg, but not every workflow does.
            if was_frozen and not self.cfg.is_frozen():
                self.cfg.freeze()
        return self.cfg

    def __repr__(self) -> str:
        """Return a readable summary of the workflow instead of the default object id."""
        return self._summary()

    def __str__(self) -> str:
        """Return the same readable summary as :meth:`__repr__`."""
        return self._summary()

    @staticmethod
    def _load_raw_config(config: Union[str, dict, CN]) -> dict:
        """Return the raw config as a plain dict from a YAML path, a dict or a CfgNode."""
        if isinstance(config, CN):
            return yaml.safe_load(config.dump())
        if isinstance(config, dict):
            return copy.deepcopy(config)
        if isinstance(config, str):
            if not os.path.exists(config):
                raise FileNotFoundError("Provided {} config file does not exist".format(config))
            with open(config, "r", encoding="utf8") as stream:
                try:
                    cfg_content = stream.read()
                    if "\t" in cfg_content:
                        cfg_content = cfg_content.replace("\t", "  ")
                    return yaml.safe_load(cfg_content)
                except yaml.YAMLError as exc:
                    raise ValueError(
                        "Error reading the configuration file. Please check the file format: {}".format(exc)
                    )
        raise TypeError(
            "'config' must be a path to a YAML file (str), a dict or a YACS CfgNode. Provided: {}".format(type(config))
        )

    @classmethod
    def _config_from_checkpoint(cls, source: str) -> dict:
        """
        Rebuild an inference configuration dict from a BiaPy model checkpoint path.

        A ``.pth`` embeds the configuration (``checkpoint["cfg"]``); it is filtered to the
        current schema (dropping runtime-derived keys and stale ``PATHS``) and switched to
        inference (test enabled, training disabled, checkpoint loaded). ``.safetensors`` has
        no embedded config and is rejected.
        """
        if source.endswith(".safetensors"):
            raise ValueError(
                "'.safetensors' checkpoints do not embed the BiaPy configuration, so the "
                "workflow cannot be inferred from them. Build the configuration explicitly with "
                "build_config(...) and pass it to BiaPy(...) (with the checkpoint in "
                "'PATHS.CHECKPOINT_FILE' and 'MODEL.LOAD_CHECKPOINT' enabled)."
            )
        if not os.path.isfile(source):
            raise FileNotFoundError("Checkpoint file not found: {}".format(source))

        checkpoint = load_checkpoint_file(source, map_location="cpu")
        if "cfg" not in checkpoint:
            raise ValueError(
                "Checkpoint '{}' does not embed a BiaPy configuration; the workflow cannot be "
                "rebuilt from it. Build the configuration explicitly with build_config(...) and "
                "pass it to BiaPy(...) instead.".format(source)
            )

        defaults = Config("load_workflow", "load_workflow").get_cfg_defaults()
        cfg_dict = filter_cfg_to_schema(cls._load_raw_config(checkpoint["cfg"]), defaults)
        # Drop the embedded output and log locations (they point to the original training job,
        # e.g. '/content/...' when trained on Colab) so they are re-derived from the new
        # result_dir/name at construction time.
        remove_job_paths(cfg_dict)
        _deep_merge(
            cfg_dict,
            {
                "TRAIN": {"ENABLE": False},
                "TEST": {"ENABLE": True},
                "DATA": {"TEST": {"LOAD_GT": False, "USE_VAL_AS_TEST": False}},
                "MODEL": {"SOURCE": "biapy", "LOAD_CHECKPOINT": True},
                "PATHS": {"CHECKPOINT_FILE": source},
            },
        )
        return cfg_dict

    @classmethod
    def load_workflow_from_model(cls, source: str, **run_kwargs):
        """
        Build a ready-to-infer :class:`BiaPy` from a trained model, inferring the workflow.

        The workflow (and the rest of the configuration) is recovered automatically from the
        ``source``:

        - A BiaPy ``.pth`` checkpoint: the configuration is embedded inside it, so the whole
          workflow is rebuilt from it (handled by the constructor).
        - A BioImage Model Zoo id/nickname: the workflow and dimensionality are inferred from
          the model's RDF via :func:`biapy.models.check_bmz_args`.

        A ``.safetensors`` checkpoint does not embed the configuration; build it explicitly with
        :func:`build_config` and pass it to :class:`BiaPy` instead.

        Parameters
        ----------
        source : str
            Path to a ``.pth`` BiaPy checkpoint, or a BMZ model id/nickname.

        run_kwargs : dict, optional
            Extra run arguments forwarded to the constructor (``result_dir``, ``name``,
            ``gpu``, ...).

        Returns
        -------
        BiaPy
            A test-enabled BiaPy instance ready to run :meth:`predict`.
        """
        # File checkpoints ('.pth' / '.safetensors') are handled by the constructor directly.
        if isinstance(source, str) and (source.endswith(".pth") or source.endswith(".safetensors")):
            return cls(source, **run_kwargs)

        # Otherwise treat 'source' as a BMZ id/nickname and infer the workflow from its RDF.
        from biapy.models import check_bmz_args

        _, _, workflow_info = check_bmz_args(source)
        workflow = workflow_info.get("workflow_type")
        if not workflow:
            raise ValueError(
                "Could not infer the workflow from the BMZ model '{}'. Build the configuration "
                "explicitly with build_config(...) and pass it to BiaPy(...).".format(source)
            )
        cfg_dict = {
            "PROBLEM": {"TYPE": workflow, "NDIM": workflow_info.get("ndim", "2D")},
            "MODEL": {"SOURCE": "bmz", "BMZ": {"SOURCE_MODEL_ID": source}},
            "TRAIN": {"ENABLE": False},
            "TEST": {"ENABLE": True},
            "DATA": {"TEST": {"LOAD_GT": False, "USE_VAL_AS_TEST": False}},
        }
        # The model's instance channels, classes... are set by the constructor (merge_bmz_workflow_options)
        return cls(cfg_dict, **run_kwargs)

    def train(self):
        """Call training phase."""
        # Training always writes checkpoints and logs, so a writable output dir is mandatory.
        self._require_writable_output("Training")
        if is_dist_avail_and_initialized():
            setup_for_distributed(is_main_process())

        if self.cfg.TRAIN.ENABLE:
            with self._run_output():
                self.workflow.train()
        else:
            raise ValueError(
                "Training is not enabled ('TRAIN.ENABLE' is False), so train() cannot run. "
                "This usually means the instance was built for inference (e.g. via "
                "BiaPy.load_workflow_from_model). Enable training and point it at your data, e.g.:\n"
                "    biapy.update_config({'TRAIN.ENABLE': True, "
                "'DATA.TRAIN.PATH': '/path/to/x', 'DATA.TRAIN.GT_PATH': '/path/to/y'})\n"
                "Then call biapy.train(). See biapy.print_train_info() for the current training "
                "settings."
            )

        if is_dist_avail_and_initialized():
            setup_for_distributed(True)
            print(f"[Rank {get_rank()} ({os.getpid()})] Process waiting (train finished, step 2) . . . ")
            dist.barrier()

    def test(self):
        """Call test phase."""
        # test() writes its results (metrics, output images) to disk, so it needs an output dir.
        self._require_writable_output("Testing")
        if is_dist_avail_and_initialized():
            setup_for_distributed(is_main_process())

        if self.cfg.TEST.ENABLE:
            with self._run_output():
                self.workflow.test()
        else:
            raise ValueError(
                "Testing is not enabled ('TEST.ENABLE' is False), so test() cannot run. "
                "Enable it and point it at your data, e.g.:\n"
                "    biapy.update_config({'TEST.ENABLE': True, 'DATA.TEST.PATH': '/path/to/x'})\n"
                "Then call biapy.test(). See biapy.print_test_info() for the current test settings."
            )

        # if is_dist_avail_and_initialized():
        #     setup_for_distributed(True)
        #     print(f"[Rank {get_rank()} ({os.getpid()})] Process waiting (test finished) . . . ")
        #     self.wait_and_stop_ddp()

    def predict(
        self, image, gt=None, return_prediction=True, verbose=False, output=None, progress=None, planes=None,
        anisotropy=None,
    ):
        """
        Run inference over an in-memory image (NumPy array) without writing it to disk.

        The model is prepared automatically if it has not been loaded yet.

        Parameters
        ----------
        image : NDArray
            Input image to predict over: ``(Y, X, C)`` in 2D, ``(Z, Y, X, C)`` in 3D (C optional).

        gt : NDArray, optional
            Ground truth associated to ``image``. Only used when metrics are requested
            (``DATA.TEST.LOAD_GT`` enabled).

        return_prediction : bool, optional
            When ``True`` (default), the produced prediction is returned as a NumPy array
            and nothing is written to disk. When ``False``, the normal on-disk outputs are
            produced and ``None`` is returned.

        verbose : bool, optional
            When ``True``, show BiaPy's inference output on the console. Defaults to ``False``
            so repeated predictions stay quiet (output still goes to the log file if enabled).

        output : str or list of str, optional
            Which output to return, by name:

            - ``"raw"``: the model's output (e.g. class probabilities, the instance channels,
              the denoised image).
            - ``"final"``: the workflow's result: classes (semantic segmentation), instances
              (instance segmentation), the points as a ``pandas.DataFrame`` (detection) or the
              class (classification).
            - ``"post"``: the post-processed prediction (only if post-processing is enabled).

            A list returns a dict ``{name: output}`` with the outputs of the list the workflow
            produced. ``None`` (default) returns the last output produced, the most processed one.
        progress : callable, optional
            Called as ``progress(done, total)`` after each step (a batch of patches, or a patch with
            test-time augmentation) of the model's prediction. Merging the patches and post-processing
            come after the last step.
        planes : list of str, optional
            Applies a 2D model to a 3D ``image`` (``(Z, Y, X, C)``), giving 3D outputs: the planes its slices are
            taken along, ``["xy"]`` or ``["xy", "xz", "yz"]`` (``TEST.MODEL_2D_ON_3D.PLANES``, with the "volumes"
            input). Only for this call. ``None`` (default): as the configuration says.
        anisotropy : float, optional
            With ``planes``: the image's Z/XY voxel size ratio (``TEST.MODEL_2D_ON_3D.ANISOTROPY``). ``None`` takes
            it from ``DATA.TEST.RESOLUTION``.

        Returns
        -------
        NDArray, pandas.DataFrame, int, dict or None
            The output(s) asked for (images as BiaPy writes them to disk, ``(Y, X, C)`` in 2D and
            ``(Z, Y, X, C)`` in 3D) when ``return_prediction`` is ``True``, otherwise ``None``.
        """
        names = [output] if isinstance(output, str) else list(output or [])
        unknown = [n for n in names if n not in ("raw", "final", "post")]
        if unknown:
            raise ValueError(f"Unknown output {unknown}: choose among 'raw', 'final' and 'post'.")
        ssl_masking = (
            self.cfg.PROBLEM.TYPE == "SELF_SUPERVISED" and self.cfg.PROBLEM.SELF_SUPERVISED.PRETEXT_TASK == "masking"
        )
        if gt is None and self.workflow.use_gt and not ssl_masking:
            key = "DATA.TEST.LOAD_GT" if self.cfg.DATA.TEST.LOAD_GT else "DATA.TEST.USE_VAL_AS_TEST"
            raise ValueError(
                f"'{key}' is enabled, so predict() needs the ground truth of 'image' to compute the test metrics: "
                f"pass it with 'gt', or create BiaPy with '{key}' disabled to only predict."
            )
        # Output-dir requirements: writing results to disk (return_prediction=False) or a
        # workflow that must write intermediate files (synapse detection / by-chunks).
        if not return_prediction:
            self._require_writable_output("predict(return_prediction=False)")
        elif self._task_requires_disk():
            self._require_writable_output("This workflow (synapse detection / by-chunks)")

        was_frozen = self.cfg.is_frozen()
        self.cfg.defrost()
        self.cfg.merge_from_list(["TEST.ENABLE", True, "TEST.BY_CHUNKS.ENABLE", False])
        m2d3d = self.cfg.TEST.MODEL_2D_ON_3D.clone()
        if planes is not None:
            opts = ["TEST.MODEL_2D_ON_3D.ENABLE", True, "TEST.MODEL_2D_ON_3D.INPUT", "volumes",
                    "TEST.MODEL_2D_ON_3D.PLANES", list(planes)]
            if anisotropy is not None:
                opts += ["TEST.MODEL_2D_ON_3D.ANISOTROPY", float(anisotropy)]
            self.cfg.merge_from_list(opts)
            try:
                check_configuration(self.cfg, self.job_identifier, check_data_paths=False)
            except Exception:
                self.cfg.TEST.MODEL_2D_ON_3D = m2d3d
                if was_frozen:
                    self.cfg.freeze()
                raise
        if was_frozen:
            self.cfg.freeze()

        prev_return = self.workflow.return_prediction
        prev_save = self.workflow.save_to_disk
        self.workflow.return_prediction = bool(return_prediction)
        self.workflow.save_to_disk = not bool(return_prediction)
        self.workflow._predictions = []
        self.workflow.test_progress = progress

        try:
            with self._run_output(mirror_console=verbose):
                if not self.workflow.model_prepared:
                    self.workflow.prepare_model()
                self.workflow.test(image=image, gt=gt)
        finally:
            self.workflow.return_prediction = prev_return
            self.workflow.save_to_disk = prev_save
            self.workflow.test_progress = None
            if planes is not None:
                frozen = self.cfg.is_frozen()
                self.cfg.defrost()
                self.cfg.TEST.MODEL_2D_ON_3D = m2d3d
                if frozen:
                    self.cfg.freeze()

        if not return_prediction:
            return None

        preds = self.workflow._predictions
        if not preds:
            print("WARNING: 'predict' did not capture any prediction to return.")
            return None

        def single(data):  # without the batch axis: one image was predicted
            return data[0] if isinstance(data, np.ndarray) and data.ndim >= 1 and data.shape[0] == 1 else data

        if output is None:
            return single(preds[-1]["data"])
        produced = {e["role"]: single(e["data"]) for e in preds}  # the last of each
        if isinstance(output, str):
            if output not in produced:
                raise ValueError(f"This workflow gave no '{output}' output (it gave: {', '.join(produced)}).")
            return produced[output]
        return {n: produced[n] for n in names if n in produced}

    def export_model_to_bmz(
        self,
        building_dir: str,
        bmz_cfg: Optional[Dict] = {},
        reuse_original_bmz_config: Optional[bool] = False,
    ):
        """
        Export a model into Bioimage Model Zoo format.

        Parameters
        ----------
        building_dir : path
            Path to store files and the build of BMZ package.

        bmz_cfg : dict, optional
            BMZ configuration to export the model. Here multiple keys need to be declared:

            model_source : str
                Source file of the model. E.g. "models/unet.py".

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
                    * ``dataset_id`` (optional): id of the dataset in `BMZ page <https://bioimage.io/#/?type=dataset>`__.

            maintainers : list of dicts, optional
                Maintainers of the model. Need to be a list of dicts. E.g. ``[{"name": "Gizmo"}]``. If not
                provided the authors will be set as maintainers.

            cite : List of dicts, optional
                List of dictionaries of citations associated. E.g.
                ``[{"text": "Gizmo et al.", "doi": "10.1002/xyzacab123"}]``

            input_axes : List of str, optional
                Axis order of the input file. E.g. ["bcyx"].

            output_axes : List of str, optional
                Axis order of the output file. E.g. ["bcyx"].

            test_input : 4D/5D Torch tensor, optional
                Test input image sample. It is crucial to give the expected axes as follows:
                E.g. ``(batch, channels, y, x)`` or ``(batch, channels, z, y, x)``.

            test_output : 4D/5D Torch tensor, optional
                Test output image sample. It is crucial to give the expected axes as follows:
                E.g. ``(batch, channels, y, x)`` or ``(batch, channels, z, y, x)``.

            covers : List of str, optional
                A list of cover images provided by either a relative path to the model folder, or
                a hyperlink starting with 'http[s]'. Please use an image smaller than 500KB and an
                aspect ratio width to height of 2:1. The supported image formats are: 'jpg', 'png', 'gif'.

            doc_path : str, optional
                Path to the documentation file.

            version : str, optional
                Version of the model. If not provided it will be ``"0.1.0"``.

        reuse_original_bmz_config : bool, optional
            Whether to reuse the original BMZ fields. This option can only be used if the model to export
            was previously loaded from BMZ.

        """
        # Exporting builds a package on disk, so writing must be enabled and an output dir set.
        self._require_writable_output("Exporting a model to BMZ")
        if not is_main_process():
            return

        if bmz_cfg is None:
            bmz_cfg = {}
        if reuse_original_bmz_config and "original_bmz_config" not in self.workflow.bmz_config:
            raise ValueError("The model to export was not previously loaded from BMZ, so there is no config to reuse.")
        if not reuse_original_bmz_config and len(bmz_cfg) == 0:
            raise ValueError("'bmz_cfg' arg must be provided if 'reuse_original_bmz_config' is False.")

        if "original_bmz_config" in self.workflow.bmz_config:
            original_model_version = Version(self.workflow.bmz_config["original_bmz_config"].format_version)

        # Check keys
        if not reuse_original_bmz_config:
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

        # Check if BiaPy has been run so some of the variables have been created
        if not self.workflow.model_prepared:
            raise ValueError(
                "You need first to call train(), test() or run_job() functions so the model can be built"
            )
        
        if not reuse_original_bmz_config:
            error = False
            # If the model was loaded from BMZ we will still use the file that describes the model
            if "original_bmz_config" not in self.workflow.bmz_config:
                if "collected_sources" not in self.workflow.bmz_config:
                    raise ValueError(
                        "You need first to call train(), test() or run_job() functions so the model can be built"
                    )

                if self.workflow.checkpoint_path is None:
                    raise ValueError(
                        "Seems that you have forgoten to activate 'MODEL.LOAD_CHECKPOINT' to True"
                    )
                
            if self.workflow.bmz_config["test_input"] is None:
                if "test_input" not in bmz_cfg:
                    error = True
                elif bmz_cfg["test_input"] is None:
                    error = True
                if error:
                    raise ValueError(
                        "No bmz_cfg['test_input'] available. You can: 1) provide it using bmz_config['test_input'] "
                        "or run the training phase, by calling train() or run_job() functions."
                    )
            if self.workflow.bmz_config["test_output"] is None:
                if "test_output" not in bmz_cfg:
                    error = True
                elif bmz_cfg["test_output"] is None:
                    error = True
                if error:
                    raise ValueError(
                        "No bmz_cfg['test_output'] available. You can: 1) provide it using bmz_config['test_output'] "
                        "or run the training phase, by calling train() or run_job() functions."
                    )

        # Check BMZ dictionary keys and values
        if not reuse_original_bmz_config:
            if bmz_cfg["description"] == "":
                raise ValueError("'bmz_cfg['description']' can not be empty.")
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
            if bmz_cfg["license"] == "":
                raise ValueError("'bmz_cfg['license']' can not be empty. E.g. 'CC-BY-4.0'")
            if not isinstance(bmz_cfg["tags"], list):
                raise ValueError(
                    "'bmz_cfg['tags']' needs to be a list of str. E.g. ['electron-microscopy', 'mitochondria']"
                )
            else:
                if len(bmz_cfg["tags"]) == 0:
                    raise ValueError("'bmz_cfg['tags']' can not be empty")
                for d in bmz_cfg["tags"]:
                    if not isinstance(d, str):
                        raise ValueError(
                            "'bmz_cfg['tags']' must be a list of str. E.g. ['electron-microscopy', 'mitochondria']"
                        )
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

            if "doc_path" in bmz_cfg:
                if not os.path.exists(bmz_cfg["doc_path"]):
                    raise ValueError("Documentation file {} does not exist".format(bmz_cfg["doc_path"]))
                if not bmz_cfg["doc_path"].endswith(".md"):
                    raise ValueError(
                        "Documentation file {} has no .md extension, please change it".format(bmz_cfg["doc_path"])
                    )

            if "maintainers" in bmz_cfg:
                if len(bmz_cfg["maintainers"]) == 0:
                    raise ValueError("'bmz_cfg['maintainers']' can not be empty.")
                for d in bmz_cfg["maintainers"]:
                    if not isinstance(d, dict):
                        raise ValueError("'bmz_cfg['maintainers']' must be a list of dicts. E.g. [{'name': 'Daniel'}]")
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
            else:
                bmz_cfg["maintainers"] = bmz_cfg["authors"]

            if "cite" in bmz_cfg:
                if not isinstance(bmz_cfg["cite"], list):
                    raise ValueError(
                        "'bmz_cfg['cite']' needs to be a list of dicts. E.g. [{'text': 'Gizmo et al.', 'doi': '10.1002/xyzacab123'}]"
                    )
                else:
                    for d in bmz_cfg["cite"]:
                        if not isinstance(d, dict):
                            raise ValueError(
                                "'bmz_cfg['cite']' needs to be a list of dicts. E.g. [{'text': 'Gizmo et al.', 'doi': '10.1002/xyzacab123'}]"
                            )
                        else:
                            if len(d.keys()) < 2 or "text" not in d:
                                raise ValueError("Cite dictionary must have at least 'text' key")
                            for k in d.keys():
                                if k not in ["text", "doi", "url"]:
                                    raise ValueError(
                                        f"Cite dictionary available keys are: ['text', 'doi', 'url']. Provided {k}"
                                    )

            if "input_axes" in bmz_cfg:
                if not isinstance(bmz_cfg["input_axes"], list):
                    raise ValueError(
                        "'bmz_cfg['input_axes']' needs to be a list containing just one str. E.g. ['bcyx']."
                    )
                if len(bmz_cfg["input_axes"]) != 1:
                    raise ValueError(
                        "'bmz_cfg['input_axes']' needs to be a list containing just one str. E.g. ['bcyx']."
                    )
                if not isinstance(bmz_cfg["input_axes"][0], str):
                    raise ValueError(
                        "'bmz_cfg['input_axes']' needs to be a list containing just one str. E.g. ['bcyx']."
                    )
            if "output_axes" in bmz_cfg:
                if not isinstance(bmz_cfg["output_axes"], list):
                    raise ValueError(
                        "'bmz_cfg['output_axes']' needs to be a list containing just one str. E.g. ['bcyx']."
                    )
                if len(bmz_cfg["output_axes"]) != 1:
                    raise ValueError(
                        "'bmz_cfg['output_axes']' needs to be a list containing just one str. E.g. ['bcyx']."
                    )
                if not isinstance(bmz_cfg["output_axes"][0], str):
                    raise ValueError(
                        "'bmz_cfg['output_axes']' needs to be a list containing just one str. E.g. ['bcyx']."
                    )
            if "test_input" in bmz_cfg and not torch.is_tensor(bmz_cfg["test_input"]):
                raise ValueError("'bmz_cfg['test_input']' needs to be a Tensor")
            if "test_output" in bmz_cfg and not torch.is_tensor(bmz_cfg["test_output"]):
                raise ValueError("'bmz_cfg['test_output']' needs to be a Tensor")
            if "covers" in bmz_cfg:
                if not isinstance(bmz_cfg["covers"], list):
                    raise ValueError("'bmz_cfg['covers']' needs to be a list containing strings.")
            else:
                if (
                    "cover_raw" not in self.workflow.bmz_config 
                    or self.workflow.bmz_config["cover_raw"] is None 
                    or "cover_gt" not in self.workflow.bmz_config 
                    or self.workflow.bmz_config["cover_gt"] is None
                ):
                    raise ValueError(
                        "There is no information about covers. You can: 1) provide it using bmz_config['covers'] or run the training phase, by calling train() or run_job() functions, so a cover can be generated."
                    )

        # BiaPy computes the normalization statistics on the clipped data, as bioimageio.core >= 0.12 does. The
        # 'scale_range' percentiles are clamped to the clip ones, which gives the same result also in older consumers
        # that compute every statistic on the raw input.
        preprocessing = []
        axes = list("zyx") if self.cfg.PROBLEM.NDIM == "3D" else list("yx")
        norm_cfg = self.cfg.DATA.NORMALIZATION
        clip_percentiles = None
        if norm_cfg.PERC_CLIP.ENABLE:
            min_percentile = max(norm_cfg.PERC_CLIP.LOWER_PERC, 0)
            max_percentile = min(norm_cfg.PERC_CLIP.UPPER_PERC, 100)
            if min_percentile != 0 or max_percentile != 100:
                clip_percentiles = (min_percentile, max_percentile)
                preprocessing.append(
                    {
                        "id": "clip",
                        "kwargs": {
                            "max_percentile": max_percentile,
                            "min_percentile": min_percentile,
                            "axes": axes,
                        },
                    }
                )
            else:
                # BMZ's clip takes a single value for all channels
                clip_values = {}
                for key, values in [("min", norm_cfg.PERC_CLIP.LOWER_VALUE), ("max", norm_cfg.PERC_CLIP.UPPER_VALUE)]:
                    values = [v for v in values if v != -1]
                    if len(set(values)) > 1:
                        raise ValueError(
                            "BMZ export does not support a different clipping value per channel "
                            f"('DATA.NORMALIZATION.PERC_CLIP.{'LOWER' if key == 'min' else 'UPPER'}_VALUE')"
                        )
                    if values:
                        clip_values[key] = float(values[0])
                if clip_values:
                    preprocessing.append({"id": "clip", "kwargs": clip_values})

        if self.cfg.DATA.NORMALIZATION.TYPE == "div":
            max_val = 255
            if not reuse_original_bmz_config:
                test_input = (
                    self.workflow.bmz_config["test_input"] if "test_input" not in bmz_cfg else bmz_cfg["test_input"]
                )
                if test_input.max() == 1:
                    max_val = 1
                elif test_input.max() > 255:
                    max_val = 65535

            if max_val != 1:
                preprocessing.append(
                    {
                        "id": "scale_linear",
                        "kwargs": {"gain": float(1 / max_val), "offset": 0},
                    }
                )
        elif self.cfg.DATA.NORMALIZATION.TYPE == "scale_range":
            min_percentile = norm_cfg.SCALE_RANGE.LOWER_PERC
            max_percentile = norm_cfg.SCALE_RANGE.UPPER_PERC
            if clip_percentiles is not None:
                min_percentile = max(min_percentile, clip_percentiles[0])
                max_percentile = min(max_percentile, clip_percentiles[1])
            preprocessing.append(
                {
                    "id": "scale_range",
                    "kwargs": {
                        "max_percentile": max_percentile,
                        "min_percentile": min_percentile,
                        "axes": axes,
                    },
                }
            )
        else:  # zero_mean_unit_variance
            custom_mean = self.cfg.DATA.NORMALIZATION.ZERO_MEAN_UNIT_VAR.MEAN_VAL
            custom_std = self.cfg.DATA.NORMALIZATION.ZERO_MEAN_UNIT_VAR.STD_VAL

            if custom_mean != [-1] and custom_std != [-1]:
                if len(custom_mean) == 1 and len(custom_std) == 1:
                    fixed_kwargs = {"mean": float(custom_mean[0]), "std": float(custom_std[0])}
                else:
                    fixed_kwargs = {
                        "mean": [float(v) for v in custom_mean],
                        "std": [float(v) for v in custom_std],
                        "axis": "channel",
                    }
                preprocessing.append({"id": "fixed_zero_mean_unit_variance", "kwargs": fixed_kwargs})
            else:
                preprocessing.append(
                    {
                        "id": "zero_mean_unit_variance",
                        "kwargs": {
                            "axes": axes,
                        },
                    }
                )

        print("Pre-processing: {}".format(preprocessing))

        # Post-processing activated only for old BiaPy models uploaded to BMZ without no "explicit_activations" field
        postprocessing = []
        if "postprocessing" in self.workflow.bmz_config:
            for post in self.workflow.bmz_config["postprocessing"]:
                if post == "sigmoid":
                    postprocessing.append(
                        {
                            "id": "sigmoid",
                        }
                    )
        # Cellpose flows: add the 'cellpose_flow_dynamics' post-processing, which reads the output as Gv, Gh, F
        cellpose_kwargs, head_reorder = None, None
        if not reuse_original_bmz_config and not postprocessing:
            cellpose_kwargs = cellpose_export_kwargs(self.cfg, getattr(self.workflow, "model_output_channels", []))
        if cellpose_kwargs is not None and bmz_output_codes(self.cfg) != BMZ_CELLPOSE_CHANNELS:
            if "collected_sources" in self.workflow.bmz_config and self.workflow.checkpoint_path is not None:
                checkpoint = load_checkpoint_file(Path(self.workflow.checkpoint_path), map_location="cpu")
                test_input = bmz_cfg["test_input"] if "test_input" in bmz_cfg else self.workflow.bmz_config["test_input"]
                x = self.workflow.normalize_bmz_sample(test_input.astype(np.float32))
                head_reorder = cellpose_head_reorder(
                    self.workflow.model_without_ddp,
                    checkpoint["model"] if "model" in checkpoint else checkpoint,
                    bmz_output_codes(self.cfg),
                    torch.from_numpy(x).to(self.workflow.device),
                )
                del checkpoint
            if head_reorder is None:
                cellpose_kwargs = None
                warnings.warn(
                    f"Cellpose flows exported raw: 'cellpose_flow_dynamics' reads them as {BMZ_CELLPOSE_CHANNELS} "
                    f"and the output of this model ({bmz_output_codes(self.cfg)}) could not be reordered"
                )
        if cellpose_kwargs is not None:
            postprocessing = [
                {"id": BMZ_CELLPOSE_POSTPROCESSING, "kwargs": cellpose_kwargs},
                {"id": "ensure_dtype", "kwargs": {"dtype": "float32"}},
            ]
        print("Post-processing: {}".format(postprocessing))

        # Save input/output samples
        os.makedirs(building_dir, exist_ok=True)
        test_input_path = os.path.join(building_dir, "test-input.npy")
        test_output_path = os.path.join(building_dir, "test-output.npy")
        if not reuse_original_bmz_config:
            test_input = (
                self.workflow.bmz_config["test_input"] if "test_input" not in bmz_cfg else bmz_cfg["test_input"]
            )
            input_axes = [
                BatchAxis(size=1),
                ChannelAxis(channel_names=[Identifier("channel" + str(i)) for i in range(test_input.shape[1])]),
            ]
            np.save(test_input_path, test_input)
            # Fixed-size axes, not declared tileable: the test input is a single patch, so bioimageio.core (spec >= 0.5.15
            # makes axes 'reproducible' by default) could not test blockwise reproducibility
            if test_input.ndim == 4:
                input_axes += [
                    SpaceInputAxis(id=AxisId("y"), size=self.cfg.DATA.PATCH_SIZE[0], concatenable=False),
                    SpaceInputAxis(id=AxisId("x"), size=self.cfg.DATA.PATCH_SIZE[1], concatenable=False),
                ]
            else:
                input_axes += [
                    SpaceInputAxis(id=AxisId("z"), size=self.cfg.DATA.PATCH_SIZE[0], concatenable=False),
                    SpaceInputAxis(id=AxisId("y"), size=self.cfg.DATA.PATCH_SIZE[1], concatenable=False),
                    SpaceInputAxis(id=AxisId("x"), size=self.cfg.DATA.PATCH_SIZE[2], concatenable=False),
                ]
            data_descr = IntervalOrRatioDataDescr(type="float32")
            input_descr = InputTensorDescr(
                id=TensorId("input0"),
                axes=input_axes,
                test_tensor=FileDescr(source=Path(test_input_path)),
                data=data_descr,
                preprocessing=preprocessing,  # type: ignore
            )
            inputs = [input_descr]

            test_output = (
                self.workflow.bmz_config["test_output"] if "test_output" not in bmz_cfg else bmz_cfg["test_output"]
            )
            if cellpose_kwargs is not None:
                codes = bmz_output_codes(self.cfg)
                test_output = cellpose_labels(test_output[:, [codes.index(c) for c in BMZ_CELLPOSE_CHANNELS]], cellpose_kwargs)
            np.save(test_output_path, test_output)
            # Classification workflow
            if len(test_output.shape) == 2:
                output_axes = [
                    BatchAxis(size=1),
                    SpaceOutputAxis(id=AxisId("z"), size=self.cfg.DATA.N_CLASSES)
                ]
            else:
                output_axes = [
                    BatchAxis(size=1),
                    ChannelAxis(
                        channel_names=[
                            Identifier(n)
                            for n in (
                                ["labels"] if cellpose_kwargs is not None
                                else bmz_output_channel_names(self.cfg, test_output.shape[1])
                            )
                        ]
                    ),
                ]
                if self.cfg.PROBLEM.NDIM == "3D":
                    if test_output.shape[test_output.ndim-3] >= 20:
                        output_axes += [
                            SpaceOutputAxisWithHalo(
                                halo=(test_output.shape[test_output.ndim-3]//8) & ~1, 
                                    id=AxisId("z"), 
                                    size=SizeReference(
                                        tensor_id='input0', # type: ignore
                                        axis_id='z', # type: ignore
                                        offset=0,
                                    ),
                                scale=float(test_input.shape[test_input.ndim-3]/test_output.shape[test_output.ndim-3]),
                            )
                        ]
                    else:
                        output_axes += [SpaceOutputAxis(id=AxisId("z"), size=test_output.shape[test_output.ndim-3])]
                output_axes += [
                    SpaceOutputAxisWithHalo(
                        halo=(test_output.shape[test_output.ndim-2]//8) & ~1, 
                        id=AxisId("y"), 
                        size=SizeReference(
                            tensor_id='input0', # type: ignore
                            axis_id='y', # type: ignore
                            offset=0,
                        ),
                        scale=float(test_input.shape[test_input.ndim-2]/test_output.shape[test_output.ndim-2]),
                    )
                ]
                output_axes += [
                    SpaceOutputAxisWithHalo(
                        halo=(test_output.shape[test_output.ndim-1]//8) & ~1,  
                        id=AxisId("x"),
                        size=SizeReference(
                            tensor_id='input0', # type: ignore
                            axis_id='x', # type: ignore
                            offset=0,
                        ),
                        scale=float(test_input.shape[test_input.ndim-1]/test_output.shape[test_output.ndim-1]),
                    ),
                ]
            data_descr = IntervalOrRatioDataDescr(type="float32")
            output_descr = OutputTensorDescr(
                id=TensorId("output0"),
                axes=output_axes,
                test_tensor=FileDescr(source=Path(test_output_path)),
                data=data_descr,
                postprocessing=postprocessing,
            )
            outputs = [output_descr]
        else:
            inputs = []
            input_shapes = []
            for i, input in enumerate(self.workflow.bmz_config["original_bmz_config"].inputs):
                if type(input) != InputTensorDescr:
                    # Read tensor
                    test_tensor_local_path = pooch.retrieve(
                        self.workflow.bmz_config["original_bmz_config"].test_inputs[i].absolute(), known_hash=None
                    )
                    test_tensor = np.load(test_tensor_local_path).squeeze()
                    if self.cfg.PROBLEM.NDIM == "2D":
                        test_tensor = ensure_2d_shape(test_tensor, test_tensor_local_path)
                    else:
                        test_tensor = ensure_3d_shape(test_tensor, test_tensor_local_path)
                    input_shapes.append(test_tensor.shape)

                    # Create axes object
                    input_axes = []
                    for letter in input.axes:
                        if letter == "b":
                            input_axes.append(BatchAxis())
                        elif letter == "c":
                            input_axes.append(
                                ChannelAxis(
                                    channel_names=[Identifier("channel" + str(i)) for i in range(test_tensor.shape[-1])]
                                ),
                            )
                        elif letter == "z":
                            input_axes.append(SpaceInputAxis(id=AxisId(str(letter)), size=test_tensor.shape[0], concatenable=False))
                        elif letter == "y":
                            if self.cfg.PROBLEM.NDIM == "2D":
                                input_axes.append(SpaceInputAxis(id=AxisId(str(letter)), size=test_tensor.shape[0], concatenable=False))
                            else:
                                input_axes.append(SpaceInputAxis(id=AxisId(str(letter)), size=test_tensor.shape[1], concatenable=False))
                        elif letter == "x":
                            if self.cfg.PROBLEM.NDIM == "2D":
                                input_axes.append(SpaceInputAxis(id=AxisId(str(letter)), size=test_tensor.shape[1], concatenable=False))
                            else:
                                input_axes.append(SpaceInputAxis(id=AxisId(str(letter)), size=test_tensor.shape[2], concatenable=False))

                    input_descr = InputTensorDescr(
                        id=TensorId(input.name),
                        axes=input_axes,
                        test_tensor=FileDescr(source=Path(test_tensor_local_path)),
                        data=IntervalOrRatioDataDescr(type=input.data_type),
                        preprocessing=preprocessing,  # type: ignore
                    )
                    inputs.append(input_descr)
                else:
                    inputs.append(input)

            outputs = []
            for i, output in enumerate(self.workflow.bmz_config["original_bmz_config"].outputs):
                if type(output) != OutputTensorDescr:
                    # Read tensor
                    test_tensor_local_path = pooch.retrieve(
                        self.workflow.bmz_config["original_bmz_config"].test_outputs[i].absolute(), known_hash=None
                    )
                    test_tensor = np.load(test_tensor_local_path).squeeze()
                    if self.cfg.PROBLEM.NDIM == "2D":
                        test_tensor = ensure_2d_shape(test_tensor, test_tensor_local_path)
                    else:
                        test_tensor = ensure_3d_shape(test_tensor, test_tensor_local_path)

                    input_shape = input_shapes[i] if i < len(input_shapes) else input_shapes[0]
                    # Create axes object
                    output_axes = []
                    for letter in output.axes:
                        if letter == "b":
                            output_axes.append(BatchAxis())
                        elif letter == "c":
                            output_axes.append(
                                ChannelAxis(
                                    channel_names=[Identifier("channel" + str(i)) for i in range(test_tensor.shape[-1])]
                                ),
                            )
                        elif letter == "z":
                            output_axes.append(
                                SpaceOutputAxisWithHalo(
                                    halo=(input_shape.shape[0]//8) & ~1, 
                                        id=AxisId(str(letter)), 
                                        size=SizeReference(
                                            tensor_id='input0', # type: ignore
                                            axis_id='z', # type: ignore
                                            offset=0,
                                        )
                                )
                            )
                        elif letter == "y":
                            output_axes.append(
                                SpaceOutputAxisWithHalo(
                                    halo=(input_shape.shape[1]//8) & ~1, 
                                    id=AxisId(str(letter)), 
                                    size=SizeReference(
                                        tensor_id='input0', # type: ignore
                                        axis_id='y', # type: ignore
                                        offset=0,
                                    )
                                )
                            )
                        elif letter == "x":
                            output_axes.append(
                                SpaceOutputAxisWithHalo(
                                halo=(input_shape.shape[2]//8) & ~1, 
                                id=AxisId(str(letter)), 
                                size=SizeReference(
                                        tensor_id='input0', # type: ignore
                                        axis_id='x', # type: ignore
                                        offset=0,
                                    )
                                )
                            )
                            
                    output_descr = OutputTensorDescr(
                        id=TensorId(output.name),
                        axes=output_axes,
                        test_tensor=FileDescr(source=Path(test_tensor_local_path)),
                        data=IntervalOrRatioDataDescr(type=output.data_type),
                        postprocessing=postprocessing,
                    )
                    outputs.append(output_descr)
                else:
                    outputs.append(output)

            # The weights exported are the trained ones (see below), so the original test output, produced with the
            # original weights, is replaced by BiaPy's prediction over the original test input
            if self.workflow.checkpoint_path is not None:
                outputs = trained_model_test_outputs(self.workflow, inputs, outputs, building_dir)

        # Name of the model
        if not reuse_original_bmz_config:
            model_name = bmz_cfg["model_name"]
        else:
            model_name = self.workflow.bmz_config["original_bmz_config"].name

        # Configure tags
        workflow = self.cfg.PROBLEM.TYPE.lower().replace("_", "-").replace("seg", "segmentation")
        if not reuse_original_bmz_config:
            tags = bmz_cfg["tags"]
            if "2d" not in tags and "3d" not in tags:
                tags += [str(self.cfg.PROBLEM.NDIM.lower())]
            if "pytorch" not in tags:
                tags += ["pytorch"]
            if "biapy" not in tags:
                tags += ["biapy"]
            if workflow not in tags:
                tags += [workflow]
            arch_used = self.cfg.MODEL.ARCHITECTURE.lower().replace("_", "-")
            if arch_used not in tags:
                tags += [arch_used]
        else:
            tags = self.workflow.bmz_config["original_bmz_config"].tags

        # Description
        if not reuse_original_bmz_config:
            description = bmz_cfg["description"]
        else:
            description = self.workflow.bmz_config["original_bmz_config"].description

        # Authors & maintainers
        authors, maintainers = [], []
        if not reuse_original_bmz_config:
            for author in bmz_cfg["authors"]:
                args = dict(name=author["name"], github_user=author["github_user"])
                if "affiliation" in author:
                    args["affiliation"] = author["affiliation"]
                if "orcid" in author:
                    args["orcid"] = author["orcid"]
                if "email" in author:
                    args["email"] = author["email"]
                authors.append(Author(**args))
                maintainers.append(Maintainer(**args))
        else:
            _authors = self.workflow.bmz_config["original_bmz_config"].authors
            for author in _authors:
                if type(author) != Author:
                    args = dict(name=author.name, github_user=author.github_user)
                    if author.affiliation:
                        args["affiliation"] = author.affiliation
                    if author.orcid:
                        args["orcid"] = author.orcid
                    if author.email:
                        args["email"] = author.email
                    authors.append(Author(**args))
                else:
                    authors.append(author)
            _maintainers = self.workflow.bmz_config["original_bmz_config"].maintainers
            for author in _maintainers:
                if type(author) != Maintainer:
                    args = dict(name=author.name, github_user=author.github_user)
                    if author.affiliation:
                        args["affiliation"] = author.affiliation
                    if author.orcid:
                        args["orcid"] = author.orcid
                    if author.email:
                        args["email"] = author.email
                    maintainers.append(Maintainer(**args))
                else:
                    maintainers.append(author)

        # License
        if not reuse_original_bmz_config:
            license = LicenseId(bmz_cfg["license"])
        else:
            license = self.workflow.bmz_config["original_bmz_config"].license

        # Doc
        if not reuse_original_bmz_config:
            if "doc_path" in bmz_cfg:
                doc = bmz_cfg["doc_path"]
            else:
                print("Autogenerating documentation . . .")
                doc = os.path.join(building_dir, "documentation.md")
                create_model_doc(
                    biapy_obj=self,
                    bmz_cfg=bmz_cfg,
                    cfg_file=self.cfg_file,
                    task_description=description,
                    doc_output_path=doc,
                )
        else:
            doc = self.workflow.bmz_config["original_bmz_config"].documentation

        # Cite: the ones given (or the original model's), then the works to cite for this configuration
        # (biapy/citations/references.yaml: BiaPy, the architecture, the methods used...) that are not there yet
        citations = []
        if not reuse_original_bmz_config:
            for cite in bmz_cfg.get("cite", []):
                args = dict(text=cite["text"])
                if "url" in cite:
                    args["url"] = cite["url"]
                if "doi" in cite:
                    args["doi"] = Doi(re.sub(r"^.*?10", "10", cite["doi"]))
                citations.append(CiteEntry(**args))
        else:
            _citations = self.workflow.bmz_config["original_bmz_config"].cite
            for cite in _citations:
                if type(cite) != CiteEntry:
                    args = dict(text=cite.text)
                    if cite.url:
                        args["url"] = cite.url
                    if cite.doi:
                        args["doi"] = Doi(cite.doi)
                    citations.append(CiteEntry(**args))
                else:
                    citations.append(cite)

        from biapy.citations import get_citations

        cited = {(str(c.doi).lower() if c.doi else c.text.lower()) for c in citations}
        for c in get_citations(self.cfg, for_model=True):
            if (c.doi or c.title.lower()) in cited or c.title.lower() in cited:
                continue
            # The title as the text: BiaPy's own is how the Model Zoo models trained with BiaPy are recognized
            # (biapy.models.is_biapy_model)
            args = dict(text=c.title)
            if c.doi:
                args["doi"] = Doi(c.doi)
            elif c.url:
                args["url"] = HttpUrl(c.url)
            else:
                continue
            citations.append(CiteEntry(**args))

        # Cover
        covers = []
        if not reuse_original_bmz_config and "covers" in bmz_cfg:
            covers = bmz_cfg["covers"]
        elif (
            "original_bmz_config" in self.workflow.bmz_config
            and "covers" in self.workflow.bmz_config["original_bmz_config"]
        ):
            covers = self.workflow.bmz_config["original_bmz_config"].covers
        else:  # create_model_cover
            cover_gt = self.workflow.bmz_config["cover_gt"]
            cover_path = create_model_cover(
                self.workflow.bmz_config["cover_raw"], 
                cover_gt, 
                building_dir, 
                is_3d=self.cfg.PROBLEM.NDIM == "3D", 
                workflow=workflow,
                channel_names=(
                    bmz_output_channel_names(self.cfg, cover_gt.shape[-1]) if isinstance(cover_gt, np.ndarray) else None
                ),
            )
            covers.append(Path(cover_path))

        def _checkpoint_state_dict():
            """Weights of ``self.workflow.checkpoint_path``: the model's state dict, permuted as ``head_reorder`` says."""
            state_dict_source = Path(self.workflow.checkpoint_path)
            checkpoint = load_checkpoint_file(state_dict_source, map_location="cpu")
            if "model" in checkpoint or head_reorder is not None:
                state_dict = checkpoint["model"] if "model" in checkpoint else checkpoint
                if head_reorder is not None:
                    keys, perm = head_reorder
                    state_dict = {**state_dict, **{k: state_dict[k][perm] for k in keys}}
                state_dict_source = os.path.join(building_dir, "checkpoint.pth")
                os.makedirs(building_dir, exist_ok=True)
                torch.save(state_dict, state_dict_source)
            return state_dict_source

        # Weights + architecture
        # If it's a BiaPy model
        env_descriptor = None
        if not reuse_original_bmz_config and "collected_sources" in self.workflow.bmz_config:
            arch_file_path = os.path.join(building_dir, "model.py")
            with open(arch_file_path, "w") as f:
                f.write("# This file was automatically generated by BiaPy ({})\n".format(biapy.__version__))
                f.write("\n")
                f.write("# The files scanned were these:\n")
                for line in self.workflow.bmz_config["scanned_files"]:
                    f.write("#     - " + line + "\n")
                f.write("\n\n")  
                for line in self.workflow.bmz_config["all_import_lines"]:
                    f.write(line + "\n")
                f.write("\n")
                for _, src in self.workflow.bmz_config["collected_sources"].items():
                    f.write(src + "\n\n")

            print("✅ model.py created with {} components.".format(len(self.workflow.bmz_config["collected_sources"])))

            arch_file_sha256 = create_file_sha256sum(arch_file_path)
            model_kwargs = self.workflow.model_build_kwargs.copy()
            model_kwargs = adapt_bmz_model_kwargs(model_kwargs, model_to_consume=False)
            if head_reorder is not None:
                perm = head_reorder[1]
                model_kwargs["output_channel_info"] = ["+".join(BMZ_CELLPOSE_CHANNELS)]
                if len(model_kwargs.get("head_activations") or []) == len(perm):
                    model_kwargs["head_activations"] = [model_kwargs["head_activations"][i] for i in perm]

            pytorch_architecture = ArchitectureFromFileDescr(
                source=Path(arch_file_path),
                sha256=Sha256(arch_file_sha256),
                callable=self.workflow.bmz_config["callable_model"],
                kwargs=model_kwargs,
            )
            state_dict_source = _checkpoint_state_dict()
            state_dict_sha256 = None

            # Environment file only if timm (architecture) or cellpose (post-processing) are needed
            needs_timm = any([x for x in self.workflow.bmz_config["all_import_lines"] if "timm" in x])
            if needs_timm or cellpose_kwargs is not None:
                env_file_path = create_environment_file_for_model(
                    building_dir, timm=needs_timm, cellpose=cellpose_kwargs is not None
                )
                env_descriptor = FileDescr_dependencies(
                    source=Path(env_file_path), sha256=Sha256(create_file_sha256sum(env_file_path))
                )
        else:
            state_dict_source, state_dict_sha256, pytorch_architecture = get_bmz_model_info(
                self.workflow.bmz_config["original_bmz_config"],
                original_model_version,
            )
            # Keep the original architecture, but if the model was trained (fine-tuned) export those weights
            # instead of the original ones
            if self.workflow.checkpoint_path is not None:
                state_dict_source = _checkpoint_state_dict()
                state_dict_sha256 = None
            # And its environment, copied as its source is relative to the original package
            if original_model_version >= Version("0.5.0"):
                original_weights = self.workflow.bmz_config["original_bmz_config"].weights.pytorch_state_dict
                if original_weights is not None and original_weights.dependencies is not None:
                    env_file_path = os.path.join(building_dir, "environment.yaml")
                    os.makedirs(building_dir, exist_ok=True)
                    with open(env_file_path, "wb") as f:
                        f.write(original_weights.dependencies.get_reader().read())
                    env_descriptor = FileDescr_dependencies(
                        source=Path(env_file_path), sha256=Sha256(create_file_sha256sum(env_file_path))
                    )

        # Only exporting in pytorch_state_dict
        pytorch_state_dict = PytorchStateDictWeightsDescr(
            source=state_dict_source,  # type: ignore
            sha256=state_dict_sha256,
            architecture=pytorch_architecture,
            pytorch_version=torch.__version__,  # type: ignore
            dependencies=env_descriptor.model_dump() if env_descriptor else None,  # type: ignore
        )

        # torchscript = TorchscriptWeightsDescr(
        #     source=self.workflow.bmz_config['original_bmz_config'].weights.torchscript.source,
        #     sha256=self.workflow.bmz_config['original_bmz_config'].weights.torchscript.sha256,
        #     pytorch_version=Version(torch.__version__),
        #     parent="pytorch_state_dict", # these weights were converted from the pytorch_state_dict weights ones.
        # ),

        dataset_id = None
        if "data" in bmz_cfg and "dataset_id" in bmz_cfg["data"] and isinstance(bmz_cfg["data"]["dataset_id"], str):
            dataset_id = LinkedDataset(id=bmz_cfg["data"]["dataset_id"])

        version = "0.1.0"
        if "version" in bmz_cfg and isinstance(bmz_cfg["version"], str):
            version = bmz_cfg["version"]

        # Export model to BMZ format
        model_descr = ModelDescr(
            name=model_name,
            description=description,
            authors=authors,
            cite=citations,
            license=license,
            documentation=_as_file_descr(doc),  # type: ignore
            git_repo=HttpUrl("https://github.com/BiaPyX/BiaPy"),
            inputs=inputs,
            outputs=outputs,
            weights=WeightsDescr(
                pytorch_state_dict=pytorch_state_dict,
                # torchscript,
            ),
            tags=tags,
            covers=[_as_file_descr(c) for c in covers],
            maintainers=maintainers,
            training_data=dataset_id,
            version=version,  # type: ignore
        )

        # print(f"Building BMZ package: {args}")
        print(f"Created '{model_descr.name}'")

        # Checking model consistency
        from bioimageio.core import test_model

        # 'cellpose_flow_dynamics' needs cellpose, which BiaPy does not install
        needs_cellpose = any(
            getattr(step, "id", None) == BMZ_CELLPOSE_POSTPROCESSING
            for out in model_descr.outputs
            for step in (getattr(out, "postprocessing", None) or [])
        )
        if needs_cellpose and importlib.util.find_spec("cellpose") is None:
            print(
                "Skipping test_model(): 'cellpose_flow_dynamics' needs cellpose, not installed. Run "
                "'bioimageio test <package>.zip' where it is installed"
            )
        else:
            summary = test_model(model_descr, absolute_tolerance=1e-3, relative_tolerance=1e-3)
            summary.display()

        # Saving the model into BMZ format
        model_path = os.path.join(building_dir, model_name + ".zip")
        print(
            "Package path:",
            save_bioimageio_package(model_descr, output_path=Path(model_path)),
        )

        print("FINISHED JOB {} !!".format(self.job_identifier))

    def citations(self) -> List[Dict[str, Any]]:
        """
        Works to cite for this job (BiaPy, the model architecture, the methods used...), from
        ``biapy/citations/references.yaml``, and the references of the BioImage Model Zoo model it uses, if any.
        Each one as a dict (see :meth:`biapy.citations.Citation.to_dict`).
        """
        from biapy.citations import get_citations

        return [c.to_dict() for c in get_citations(self.cfg, extra=self._bmz_model_citations())]

    def save_citations(self):
        """Writes the works to cite for this job (CITATIONS.md and citations.bib) in its results folder and lists them."""
        try:
            from biapy.citations import citations_summary, get_citations, write_citations

            out_dir = self.cfg.PATHS.RESULT_DIR.PATH
            if self.save_files:
                citations = write_citations(self.cfg, out_dir, extra=self._bmz_model_citations())
                where = " (details in {})".format(os.path.join(out_dir, "CITATIONS.md"))
            else:
                citations = get_citations(self.cfg, extra=self._bmz_model_citations())
                where = ""
            print("If you use these results in your work, please cite{}:\n{}".format(where, citations_summary(citations)))
        except Exception as e:
            print("WARNING: could not gather the works to cite for this job ({})".format(e))

    def _bmz_model_citations(self) -> List[Dict[str, Any]]:
        """References of the BioImage Model Zoo model the job uses (none for BiaPy's own models)."""
        bmz_config = getattr(getattr(self, "workflow", None), "bmz_config", None) or {}
        if "original_bmz_config" not in bmz_config:
            return []
        model_id = self.cfg.MODEL.BMZ.SOURCE_MODEL_ID
        out = []
        for cite in getattr(bmz_config["original_bmz_config"], "cite", None) or []:
            text = getattr(cite, "text", None)
            if text:
                out.append(
                    {
                        "text": str(text),
                        "doi": str(cite.doi) if getattr(cite, "doi", None) else None,
                        "url": str(cite.url) if getattr(cite, "url", None) else None,
                        "reason": "Pretrained model from the BioImage Model Zoo: its own references",
                        # Shown together: their texts are often just their roles (e.g. "training library", "data")
                        "group": "The references of the BioImage Model Zoo model '{}'".format(model_id),
                        "group_url": "https://bioimage.io/#/artifacts/{}".format(model_id),
                    }
                )
        return out

    def wait_and_stop_ddp(self):
        if is_dist_avail_and_initialized():
            dist.barrier()
            print(f"[Rank {get_rank()} ({os.getpid()})] stopping DDP . . . ")
            dist.destroy_process_group()

    def run_job(self):
        """Run a complete BiaPy workflow."""
        if self.cfg.TRAIN.ENABLE:
            self.train()

        if self.cfg.TEST.ENABLE:
            self.test()

        if self.cfg.MODEL.BMZ.EXPORT.ENABLE:
            if self.cfg.MODEL.BMZ.EXPORT.REUSE_BMZ_CONFIG:
                self.export_model_to_bmz(self.cfg.PATHS.BMZ_EXPORT_PATH, reuse_original_bmz_config=True)
            else:
                # Create a dict with all BMZ requirements
                bmz_cfg = {}
                bmz_cfg["description"] = self.cfg.MODEL.BMZ.EXPORT.DESCRIPTION
                bmz_cfg["authors"] = self.cfg.MODEL.BMZ.EXPORT.AUTHORS
                bmz_cfg["license"] = self.cfg.MODEL.BMZ.EXPORT.LICENSE
                bmz_cfg["tags"] = self.cfg.MODEL.BMZ.EXPORT.TAGS
                bmz_cfg["cite"] = self.cfg.MODEL.BMZ.EXPORT.CITE
                bmz_cfg["doc"] = self.cfg.MODEL.BMZ.EXPORT.DOCUMENTATION
                bmz_cfg["model_name"] = self.cfg.MODEL.BMZ.EXPORT.MODEL_NAME
                bmz_cfg["data"] = self.cfg.MODEL.BMZ.EXPORT.DATASET_INFO[0]
                bmz_cfg["version"] = self.cfg.MODEL.BMZ.EXPORT.MODEL_VERSION

                self.export_model_to_bmz(self.cfg.PATHS.BMZ_EXPORT_PATH, bmz_cfg=bmz_cfg)

        # # Wait until the main process is done
        # self.wait_and_stop_ddp()

        if is_main_process():
            self.save_citations()

        print("FINISHED JOB {} !!".format(self.job_identifier))

        if self._stdout_log_file is not None:
            sys.stdout = self._console_stdout
            sys.stderr = self._console_stderr
            self._stdout_log_file.flush()
            self._stdout_log_file.close()
            self._stdout_log_file = None
        if self._null_stream is not None:
            self._null_stream.close()
            self._null_stream = None


# Workflows accepted by ``build_config`` (must match the values validated in
# ``biapy.engine.check_configuration``).
VALID_WORKFLOWS = [
    "SEMANTIC_SEG",
    "INSTANCE_SEG",
    "CLASSIFICATION",
    "DETECTION",
    "DENOISING",
    "SUPER_RESOLUTION",
    "SELF_SUPERVISED",
    "IMAGE_TO_IMAGE",
]


def _check_workflow_and_ndim(workflow: str, ndim: str, ndim_name: str = "ndim", allow_all: bool = False) -> tuple:
    """
    ``workflow`` and ``ndim`` upper-cased, checked against :data:`VALID_WORKFLOWS` and 2D/3D ("all" too, for both,
    if ``allow_all``). ``ndim_name`` is the name of the argument in the error message.
    """
    workflow, ndim = str(workflow).upper(), str(ndim).upper()
    workflows = VALID_WORKFLOWS + (["ALL"] if allow_all else [])
    ndims = ["2D", "3D"] + (["ALL"] if allow_all else [])
    if workflow not in workflows:
        raise ValueError("'workflow' must be one of {}. Provided: {}".format(workflows, workflow))
    if ndim not in ndims:
        raise ValueError("'{}' must be one of {}. Provided: {}".format(ndim_name, ndims, ndim))
    return workflow, ndim


# Folder (and file name suffix) of each workflow's basic templates in biapy/config/templates,
# e.g. semantic_segmentation/2d_semantic_segmentation.yaml
TEMPLATE_NAMES = {
    "SEMANTIC_SEG": "semantic_segmentation",
    "INSTANCE_SEG": "instance_segmentation",
    "CLASSIFICATION": "classification",
    "DETECTION": "detection",
    "DENOISING": "denoising",
    "SUPER_RESOLUTION": "super-resolution",
    "SELF_SUPERVISED": "self-supervised",
    "IMAGE_TO_IMAGE": "image-to-image",
}


def list_workflows() -> List[str]:
    """
    List the workflows available in BiaPy, i.e. the values ``PROBLEM.TYPE`` can take.

    Returns
    -------
    list of str
        The workflows, e.g. ``["SEMANTIC_SEG", "INSTANCE_SEG", ...]``.
    """
    return list(VALID_WORKFLOWS)


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` into ``base`` in-place (nested dicts merged) and return ``base``."""
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_merge(base[k], v)
        else:
            base[k] = v
    return base


def merge_bmz_workflow_options(cfg: CN):
    """
    With a BioImage Model Zoo model (``MODEL.SOURCE: bmz``), set in ``cfg`` the options of its RDF that define the
    workflow (e.g. the instance channels, ``DATA.N_CLASSES``), which the workflow imposes anyway when it is built. The
    configuration is checked before that, and the user's values or the defaults (e.g. 'B'+'C' channels with their
    empty watershed options) may not pass the check.

    Parameters
    ----------
    cfg : YACS configuration
        Configuration to update (not frozen).
    """
    if cfg.MODEL.SOURCE != "bmz" or not cfg.MODEL.BMZ.SOURCE_MODEL_ID:
        return
    from biapy.models import check_bmz_args

    _, opts, _ = check_bmz_args(cfg.MODEL.BMZ.SOURCE_MODEL_ID, cfg)
    cfg.merge_from_list(
        [x for key, val in opts.items() if key.startswith("PROBLEM.") or key == "DATA.N_CLASSES" for x in (key, val)]
    )
    # Paths named after the channels, among others
    update_dependencies(cfg)


def build_config(
    workflow: str,
    dims: str,
    phase: str = "both",
    patch_size: Optional[tuple] = None,
    model: Optional[dict] = None,
    train_data: Optional[dict] = None,
    val_data: Optional[dict] = None,
    test_data: Optional[dict] = None,
    extra_config: Optional[dict] = None,
) -> dict:
    """
    Build a BiaPy config-overrides dict from high-level arguments, ready to pass to :class:`BiaPy`.

    The returned dict only contains the keys derived from the arguments and is merged on top
    of the BiaPy defaults by :class:`BiaPy`. Only the minimal inputs are validated here; the
    full validation still happens at construction time via ``check_configuration``.

    Parameters
    ----------
    workflow : str
        Workflow/problem type (maps to ``PROBLEM.TYPE``). One of ``SEMANTIC_SEG``,
        ``INSTANCE_SEG``, ``CLASSIFICATION``, ``DETECTION``, ``DENOISING``,
        ``SUPER_RESOLUTION``, ``SELF_SUPERVISED``, ``IMAGE_TO_IMAGE`` (case-insensitive).

    dims : str
        Data dimensionality, ``2D`` or ``3D`` (maps to ``PROBLEM.NDIM``).

    phase : str, optional
        Phases to enable: ``train``, ``test`` or ``both`` (default). Maps to
        ``TRAIN.ENABLE`` / ``TEST.ENABLE``.

    patch_size : tuple, optional
        Patch size, e.g. ``(256, 256, 1)`` in 2D. Maps to ``DATA.PATCH_SIZE``.

    model, train_data, val_data, test_data : dict, optional
        Settings whose keys are upper-cased onto ``MODEL``, ``DATA.TRAIN``, ``DATA.VAL`` and
        ``DATA.TEST`` respectively, e.g. ``model={"architecture": "unet"}``.

    extra_config : dict, optional
        Escape hatch of raw (upper-case) config keys, deep-merged last, able to override
        anything set above (e.g. ``{"TRAIN": {"EPOCHS": 100}}``).

    Returns
    -------
    dict
        Configuration overrides ready to be passed to :class:`BiaPy`.
    """
    workflow, dims = _check_workflow_and_ndim(workflow, dims, ndim_name="dims")

    phase = str(phase).lower()
    if phase not in ["train", "test", "both"]:
        raise ValueError("'phase' must be one of ['train', 'test', 'both']. Provided: {}".format(phase))

    def _upper_keys(d: dict) -> dict:
        return {str(k).upper(): v for k, v in d.items()}

    cfg: dict = {
        "PROBLEM": {"TYPE": workflow, "NDIM": dims},
        "TRAIN": {"ENABLE": phase in ("train", "both")},
        "TEST": {"ENABLE": phase in ("test", "both")},
    }

    if patch_size is not None:
        cfg.setdefault("DATA", {})["PATCH_SIZE"] = tuple(patch_size)

    if model:
        cfg["MODEL"] = _upper_keys(model)

    if train_data or val_data or test_data:
        data_node = cfg.setdefault("DATA", {})
        if train_data:
            data_node["TRAIN"] = _upper_keys(train_data)
        if val_data:
            data_node["VAL"] = _upper_keys(val_data)
        if test_data:
            data_node["TEST"] = _upper_keys(test_data)

    if extra_config:
        _deep_merge(cfg, copy.deepcopy(extra_config))

    return cfg


def validate_config(config: Union[str, dict, CN], check_data_paths: bool = True) -> CN:
    """
    Validate a BiaPy configuration without running anything.

    Parameters
    ----------
    config: str or dict or CfgNode
        Path to a YAML config file, or a dict/CfgNode with the confguration.
    
    check_data_paths: bool, optional
        If True, check that the data paths exist. Default: True.

    Returns
    -------
    CfgNode
        The validated configuration.

    Raises
    ------
    ValueError, AssertionError, FileNotFoundError, KeyError
        If the configuration is not valid; the message names the wrong key.
    """
    raw_cfg = BiaPy._load_raw_config(config)

    cfg_manager = Config("validate", "validate")
    cfg_manager._C.merge_from_other_cfg(CN(convert_old_model_cfg_to_current_version(raw_cfg)))
    update_dependencies(cfg_manager)

    cfg = cfg_manager.get_cfg_defaults()
    merge_bmz_workflow_options(cfg)
    check_configuration(cfg, "validate", check_data_paths=check_data_paths)
    return cfg


def _targets_required(cfg: CN) -> bool:
    """Whether the workflow reads targets from DATA.*.GT_PATH (the rule of check_configuration's data path checks)."""
    if cfg.PROBLEM.TYPE in ["CLASSIFICATION", "SELF_SUPERVISED"]:
        return False
    if cfg.PROBLEM.TYPE == "DENOISING":
        # Supervised denoising needs targets; unsupervised does not
        loss_type_upper = [str(n).upper() for n in cfg.LOSS.TYPE]
        return cfg.PROBLEM.DENOISING.LOAD_GT_DATA or "BCE" in loss_type_upper or "HINGE" in loss_type_upper 
    return True


def _data_statistics(sample_info: dict) -> Optional[dict]:
    """
    The statistics of a data folder, for the reports of :func:`check_data` and :func:`create_config`: the fingerprint
    the wizard builds while checking it (see :mod:`biapy.wizard.fingerprint`), without NaN and without the distance
    from each detection point to the nearest one (too long). None if the folder could not be analyzed.
    """
    fingerprint = (sample_info or {}).get("fingerprint")
    if not fingerprint:
        return None
    return _without_nan({k: v for k, v in fingerprint.items() if k != "nn_vectors"})


def _check_folders(
    to_check: list, 
    workflow: str, 
    ndim: str, 
    percentage: float, 
    tracking: bool = False, 
    upscaling: tuple = None,
    answers: dict = None,
    test_input: Optional[str] = None,
) -> tuple:
    """
    Check each ``(key, folder, data_path)`` as the wizard does: each folder with ``check_folder`` (the other raw
    images with the channels of the training ones, which come first), then each raw
    image against its target with ``_check_targets`` (same number of files and matching shapes; in
    super-resolution, the targets ``upscaling`` times the raw images, or the first pair's factor if None). 
    ``answers``, if given, gets what the wizard needs to build a configuration from the data: each folder under its
    variable, and ``data_constraints`` and ``sample_info`` of all the folders. ``test_input``: see ``check_folder``.
    Returns the report of :func:`check_data` (``ok`` still to be set) and the upscaling (or None).
    """
    report = {"ok": True, "errors": [], "warnings": [], "folders": {}}
    constraints = {}  # all the folders' constraints together, as the wizard keeps them in its answers
    train_channels = None  # the other raw images (validation, test) must have the training images' channels
    for key, folder, data_path in to_check:
        res = check_folder(folder, key, workflow, ndim, percentage=percentage, data_path=data_path, tracking=tracking,
                           train_channels=None if key == "DATA.TRAIN.PATH" else train_channels, test_input=test_input)
        found = res["data_constraints"]
        if key == "DATA.TRAIN.PATH" and not res["error"]:
            train_channels = found.get("DATA.PATCH_SIZE_C")
        report["folders"][key] = {
            "folder": folder,
            "n_files": found.get(key),
            "channels": found.get("DATA.PATCH_SIZE_C"),
            "classes": found.get("DATA.N_CLASSES"),
            "statistics": _data_statistics(res["sample_info"]),
        }
        if res["error"]:
            report["errors"].append(f"{key}: {res['error_message']}")
        else:
            constraints.update(found)
            if answers is not None:  # what the wizard needs to build a configuration from the data
                answers[key] = folder
                answers["sample_info"][key] = res["sample_info"]
    if answers is not None:
        answers["data_constraints"] = constraints

    # Each raw image against its target, in the phases whose folders could be read
    for phase in dict.fromkeys(key.split(".")[1] for key, _, _ in to_check):
        if f"DATA.{phase}.PATH" in constraints and f"DATA.{phase}.GT_PATH" in constraints:
            try:
                upscaling = _check_targets(workflow, phase, constraints, upscaling)
            except WizardError as e:
                report["errors"].append(str(e))
    return report, upscaling


def check_data(config: Union[str, dict, CN], percentage: float = 100) -> dict:
    """
    Check that the data of a BiaPy configuration can be used by its workflow, without running anything.

    The configuration is read (and validated) with :func:`validate_config`. Then the data folders the job would read
    are checked as the wizard does: each folder with :func:`biapy.wizard.data_check.check_folder` (images can be
    read, all have the same channels and data range, masks have the right channels...) and each raw image against
    its target (same number of files and matching shapes, upscaled by ``PROBLEM.SUPER_RESOLUTION.UPSCALING`` in
    super-resolution). Finally, the channels found are compared with ``DATA.PATCH_SIZE`` and the classes with
    ``DATA.N_CLASSES``.

    To check data before having a configuration, see :func:`check_data_for_workflow`.

    Parameters
    ----------
    config: str or dict or CfgNode
        Path to a YAML config file, or a dict/CfgNode with the configuration.

    percentage: float, optional
        Percentage of each Zarr/H5 image to check, in random blocks. Other images are always read whole.
        Default: 100.

    Returns
    -------
    dict
        * ``ok``: whether the data can be used with the configuration.
        * ``errors``: list of str, what is wrong (empty if ``ok``).
        * ``warnings``: list of str, what could not be checked.
        * ``folders``: for each variable checked (e.g. ``DATA.TRAIN.PATH``), its ``folder``, number of files
          (``n_files``), the ``channels`` and ``classes`` found (None when they don't apply) and its ``statistics``,
          as the wizard measures them on up to 64 files (None if the folder could not be analyzed). Its ``kind``
          says what they describe: raw images (``images``: sizes, voxel size in ``spacing``, data type and
          ``intensity`` by channel), semantic masks (``semantic_masks``: ``labels``, voxels of each class, foreground
          and size of the objects of each class), instance masks (``instance_masks``: instances by image, their size
          and shape) or detection points (``detection_points``: points by image, classes). They have the same keys
          as the ``statistics`` of the predictions in :func:`inspect_results`, so both can be compared.
        * ``upscaling``: super-resolution, the upscaling of the targets (one factor per axis), or None.

    Raises
    ------
    ValueError, AssertionError, FileNotFoundError, KeyError
        If the configuration itself is not valid (see :func:`validate_config`).
    """
    return _check_config_data(validate_config(config, check_data_paths=True), percentage)


def _check_config_data(cfg: CN, percentage: float = 100, answers: Optional[dict] = None) -> dict:
    """
    :func:`check_data` of a configuration already validated. ``answers``, if given, gets what the wizard needs to plan
    from the data (see :func:`_check_folders`): e.g. ``answers["sample_info"]``, the fingerprint of each folder.
    """
    warnings_found = []

    # Phases whose data the job reads
    phases = []
    if cfg.TRAIN.ENABLE:
        phases.append("TRAIN")
        if not cfg.DATA.VAL.FROM_TRAIN:
            phases.append("VAL")
    if cfg.TEST.ENABLE:
        if cfg.DATA.TEST.USE_VAL_AS_TEST:
            warnings_found.append("DATA.TEST: DATA.TEST.USE_VAL_AS_TEST is set, the validation data is used as test")
        else:
            phases.append("TEST")

    # Folders to check, as (key, folder, data_path)
    to_check = []
    for phase in phases:
        data = cfg.DATA[phase]
        # Raw images and targets may be within the same Zarr/H5 files (e.g. an OME-Zarr image and its labels)
        zarr = data.INPUT_ZARR_MULTIPLE_DATA
        to_check.append((f"DATA.{phase}.PATH", data.PATH, data.INPUT_ZARR_MULTIPLE_DATA_RAW_PATH if zarr else ""))
        if not _targets_required(cfg) or (phase == "TEST" and not cfg.DATA.TEST.LOAD_GT):
            continue
        if zarr and cfg.PROBLEM.INSTANCE_SEG.TYPE == "synapses":
            warnings_found.append(f"DATA.{phase}.GT_PATH: the targets of synapses are not checked yet")
            continue
        if zarr:
            to_check.append((f"DATA.{phase}.GT_PATH", data.PATH, data.INPUT_ZARR_MULTIPLE_DATA_GT_PATH))
        else:
            to_check.append((f"DATA.{phase}.GT_PATH", data.GT_PATH, ""))

    sr_upscaling = tuple(cfg.PROBLEM.SUPER_RESOLUTION.UPSCALING) if cfg.PROBLEM.TYPE == "SUPER_RESOLUTION" else None
    m2d3d = cfg.TEST.MODEL_2D_ON_3D
    report, upscaling = _check_folders(
        to_check, cfg.PROBLEM.TYPE, cfg.PROBLEM.NDIM, percentage, cfg.PROBLEM.TRACKING.ENABLE, sr_upscaling, answers,
        test_input=m2d3d.INPUT if m2d3d.ENABLE else None,
    )
    report["warnings"] = warnings_found + report["warnings"]
    report["upscaling"] = upscaling

    # What the data says against the configuration
    for key, found in report["folders"].items():
        if found["channels"] is not None and found["channels"] != cfg.DATA.PATCH_SIZE[-1]:
            report["errors"].append(
                f"{key}: the images have {found['channels']} channels, but the last value of DATA.PATCH_SIZE "
                f"(the channels) is {cfg.DATA.PATCH_SIZE[-1]}"
            )
        if found["classes"] is not None and found["classes"] != cfg.DATA.N_CLASSES:
            report["errors"].append(
                f"{key}: the data has {found['classes']} classes, but DATA.N_CLASSES is {cfg.DATA.N_CLASSES}"
            )

    report["ok"] = not report["errors"]
    return report


def check_data_for_workflow(workflow: str, ndim: str, raw: str, gt: str = "", percentage: float = 100) -> dict:
    """
    Check that a data folder (and its targets) can be used by a workflow, before having a configuration.

    The same as the wizard does once the workflow and the dimensions are answered: the folders are checked with
    :func:`biapy.wizard.data_check.check_folder` and each raw image against its target. What is found
    (``channels``, ``classes``, ``upscaling``) is what ``DATA.PATCH_SIZE`` (last value), ``DATA.N_CLASSES`` and
    ``PROBLEM.SUPER_RESOLUTION.UPSCALING`` must be set to in the configuration.

    Parameters
    ----------
    workflow: str
        ``PROBLEM.TYPE``, e.g. "SEMANTIC_SEG". One of :data:`VALID_WORKFLOWS`.
    ndim: str
        "2D" or "3D".
    raw: str
        Folder with the raw images (for classification, one subfolder per class).
    gt: str, optional
        Folder with the targets (masks, CSV files, images...), if the workflow uses them.
    percentage: float, optional
        Percentage of each Zarr/H5 image to check. Default: 100.

    Returns
    -------
    dict
        Same keys as :func:`check_data`.

    Raises
    ------
    ValueError
        If ``workflow`` or ``ndim`` are not valid.
    """
    workflow, ndim = _check_workflow_and_ndim(workflow, ndim)

    to_check = [("DATA.TRAIN.PATH", raw, "")]
    if gt:
        to_check.append(("DATA.TRAIN.GT_PATH", gt, ""))

    report, upscaling = _check_folders(to_check, workflow, ndim, percentage)
    report["upscaling"] = upscaling
    report["ok"] = not report["errors"]
    return report


def create_config(
    workflow: str,
    ndim: str,
    train_raw: str,
    train_gt: str = "",
    test_raw: str = "",
    test_gt: str = "",
    training_length: str = "full",
    store_yaml: Optional[str] = None,
) -> dict:
    """
    Create a configuration adapted to the data, as the wizard does, to train a model from scratch.

    The data is checked first, as :func:`check_data_for_workflow` does. If it can be used, the configuration is built
    by the wizard (:func:`biapy.wizard.config_builder.build_config`), which plans it from the data, as nnU-Net does:
    channels, classes, patch size, network, batch size for the GPU available, training length...

    Parameters
    ----------
    workflow : str
        ``PROBLEM.TYPE``, e.g. "SEMANTIC_SEG". One of :data:`VALID_WORKFLOWS`.
    ndim : str
        "2D" or "3D".
    train_raw : str
        Folder with the training raw images (for classification, one subfolder per class).
    train_gt : str, optional
        Folder with the training targets, if the workflow uses them.
    test_raw, test_gt : str, optional
        Folders with the test raw images and their targets, to also test the model trained.
    training_length : str, optional
        "full" (as long as nnU-Net trains) or "quick" (to check that everything works).
    store_yaml : str, optional
        Path of a YAML file to write the configuration to, with the summary of what was decided on top.

    Returns
    -------
    dict
        * ``ok``, ``errors`` and ``warnings``, as :func:`check_data`. With errors in the data, no configuration.
        * ``folders``: what was found in each folder, as :func:`check_data`.
        * ``config``: the configuration (None if ``ok`` is False).
        * ``summary``: list of str, what the wizard decided and why.

    Raises
    ------
    ValueError
        If ``workflow`` or ``ndim`` are not valid.
    """
    workflow, ndim = _check_workflow_and_ndim(workflow, ndim)

    # The wizard's answers: what it asks, plus what the data checks gather
    answers = {
        "PROBLEM.TYPE": workflow,
        "PROBLEM.NDIM": ndim,
        "TRAIN.ENABLE": True,
        "TEST.ENABLE": bool(test_raw),
        "DATA.TEST.LOAD_GT": bool(test_raw and test_gt),
        "MODEL.SOURCE": "biapy",  # a model trained from scratch
        "MODEL.LOAD_CHECKPOINT": False,
        "training_length": training_length,
        "data_constraints": {},
        "sample_info": {},
    }
    to_check = []
    for phase, raw, gt in (("TRAIN", train_raw, train_gt), ("TEST", test_raw, test_gt)):
        if raw:
            to_check.append((f"DATA.{phase}.PATH", raw, ""))
            if gt:
                to_check.append((f"DATA.{phase}.GT_PATH", gt, ""))
    report, _ = _check_folders(to_check, workflow, ndim, 100, answers=answers)
    report.update({"config": None, "summary": []})

    if not report["errors"]:  # no configuration for data BiaPy can't use
        try:
            cfg, plan = build_wizard_config(answers)
        except WizardError as e:
            report["errors"].append(str(e))
        else:
            report["config"], report["summary"] = cfg, plan.get("lines", [])
            if not plan.get("applied"):
                report["warnings"].append(f"The configuration is not adapted to the data: {plan.get('reason')}")
            if store_yaml:
                write_config(cfg, plan, store_yaml)
    report["ok"] = not report["errors"]
    return report


def inspect_image(path: str) -> dict:
    """
    Describe an image as BiaPy reads it, to know whether it is 2D or 3D before writing a configuration.

    Images with 3 dimensions can be read both ways (e.g. a ZYX stack read as 2D gives one channel per slice), so the
    suggested ``PROBLEM.NDIM`` is taken from the axes stored in the file, when it has them (e.g. TIFF).

    Parameters
    ----------
    path : str
        Path to the image (TIFF, PNG...).

    Returns
    -------
    dict
        * ``stored``: ``shape``, ``axes`` (None if not in the file) and ``dtype`` as stored in the file.
        * ``2D`` and ``3D``: the ``shape`` BiaPy reads, ``(y, x, c)`` and ``(z, y, x, c)``, or ``error``.
        * ``axes_known``: whether the stored axes are real (tifffile names unknown axes Q or I).
        * ``suggested_ndim``: "3D" if the stored axes have Z, "2D" if they don't. Without real stored axes, the
          only reading that is possible, or None if both are.
    """
    img, axes = imread(path)
    report = {"stored": {"shape": tuple(img.shape), "axes": axes, "dtype": str(img.dtype)}}
    for ndim in ("2D", "3D"):
        try:
            report[ndim] = {"shape": tuple(to_biapy_shape(img, ndim == "3D", path, axes_order=axes).shape)}
        except ValueError as e:
            report[ndim] = {"error": str(e)}
    # Images with 3 dimensions can be read both ways: the axes stored in the file tell which one is right.
    # tifffile names unknown axes Q (unknown) or I (sequence of images): those don't say it
    report["axes_known"] = bool(axes) and not set(axes) & set("QI")
    if report["axes_known"]:
        report["suggested_ndim"] = "3D" if "Z" in axes else "2D"
    else:  # without real axes, only when one of the readings is not possible
        possible = [ndim for ndim in ("2D", "3D") if "shape" in report[ndim]]
        report["suggested_ndim"] = possible[0] if len(possible) == 1 else None
    return report


def get_config_template(
    workflow: Optional[str] = None,
    ndim: Optional[str] = None,
    store_yaml: Optional[str] = None,
    template: Optional[str] = None,
) -> dict:
    """
    Get a configuration template of ``biapy/config/templates``: the basic one of a workflow (``workflow`` and
    ``ndim``), or any of them by its name (``template``, from :func:`list_templates`).

    Its data paths are placeholders (``/path/to/data``) to replace before running it. To create a configuration
    adapted to some data instead, as the wizard does, see :func:`create_config`.

    Parameters
    ----------
    workflow : str, optional
        ``PROBLEM.TYPE``, e.g. "SEMANTIC_SEG". One of :data:`VALID_WORKFLOWS`. With ``ndim``.
    ndim : str, optional
        "2D" or "3D". With ``workflow``.
    store_yaml : str, optional
        Path of a YAML file to write the template to, as it is (with its comments).
    template : str, optional
        Name of a template, as :func:`list_templates` gives it, e.g. ``"instance_segmentation/2d_cellpose_sam"``.
        Instead of ``workflow`` and ``ndim``.

    Returns
    -------
    dict
        The configuration of the template. Each call returns a new one.

    Raises
    ------
    ValueError
        If ``workflow`` or ``ndim`` are not valid, if ``template`` doesn't exist, or if neither or both ways of
        choosing the template are given.
    """
    if template is not None:
        if workflow is not None or ndim is not None:
            raise ValueError("Give 'template', or 'workflow' and 'ndim', not both")
        templates = _template_files()
        if template not in templates:
            raise ValueError(
                f"There is no template '{template}'. See the ones BiaPy has with list_templates() "
                "('biapy list-templates')"
            )
        path = templates[template]
    else:
        if workflow is None or ndim is None:
            raise ValueError("Give 'workflow' and 'ndim', or 'template'")
        workflow, ndim = _check_workflow_and_ndim(workflow, ndim)
        name = TEMPLATE_NAMES[workflow]
        path = files("biapy.config") / "templates" / name / f"{ndim.lower()}_{name}.yaml"

    text = path.read_text(encoding="utf-8")
    if store_yaml:
        os.makedirs(os.path.dirname(os.path.abspath(store_yaml)), exist_ok=True)
        with open(store_yaml, "w", encoding="utf-8") as f:
            f.write(text)  # as it is, with the template's comments
    return yaml.safe_load(text)


def _template_files() -> Dict[str, Path]:
    """The YAML templates in ``biapy/config/templates``, by name: their path in it without ``.yaml``."""
    root = Path(str(files("biapy.config") / "templates"))
    return {path.relative_to(root).with_suffix("").as_posix(): path for path in sorted(root.rglob("*.yaml"))}


def _template_pretrained(model: dict) -> Optional[str]:
    """What the ``MODEL`` part of a template loads already trained (see :func:`list_templates`), or None."""
    source = str(model.get("SOURCE", "biapy")).lower()
    if source == "bmz":
        return (model.get("BMZ") or {}).get("SOURCE_MODEL_ID") or None
    if source == "torchvision":
        return model.get("TORCHVISION_MODEL_NAME") or None
    if model.get("VIT_PRETRAINED_WEIGHTS"):
        return model["VIT_PRETRAINED_WEIGHTS"]
    if model.get("LOAD_CHECKPOINT"):
        return "checkpoint"
    return None


def _template_description(text: str) -> Optional[str]:
    """The comments at the top of a template (but its ``# BiaPy version`` line), joined, or None."""
    lines = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if not line.startswith("#"):
            break
        if not line.lower().startswith("# biapy version"):
            lines.append(line.lstrip("#").strip())
    return " ".join(lines) or None


def list_templates(workflow: str = "all", ndim: str = "all") -> List[dict]:
    """
    List the configuration templates BiaPy has, in ``biapy/config/templates``: the basic one of each workflow and
    others, some of which run a pretrained model with no training (e.g. Cellpose-SAM).

    Everything is read from each template, so new templates are listed with no change here.

    Parameters
    ----------
    workflow : str, optional
        Only those of this ``PROBLEM.TYPE``, e.g. "INSTANCE_SEG", or "all".
    ndim : str, optional
        Only those of "2D" or "3D", or "all".

    Returns
    -------
    list of dict
        One for each template, sorted by name:

        * ``name``: what :func:`get_config_template` takes as ``template``, e.g.
          ``"instance_segmentation/2d_cellpose_sam"``.
        * ``workflow`` and ``ndim``: its ``PROBLEM.TYPE`` and ``PROBLEM.NDIM``.
        * ``trains``: whether it trains a model (``TRAIN.ENABLE``); if not, it only predicts.
        * ``architecture``: its ``MODEL.ARCHITECTURE``.
        * ``pretrained``: what it loads already trained, or None: the weights of a ViT (e.g. ``"cpsam_v2"``,
          Cellpose-SAM's), a BioImage Model Zoo model (its ID), a torchvision model, or ``"checkpoint"`` (a
          checkpoint file of yours, ``PATHS.CHECKPOINT_FILE``).
        * ``description``: the comments at its top, or None.

    Raises
    ------
    ValueError
        If ``workflow`` or ``ndim`` are not valid.
    """
    workflow, ndim = _check_workflow_and_ndim(workflow, ndim, allow_all=True)

    templates = []
    for name, path in _template_files().items():
        text = path.read_text(encoding="utf-8")
        config = yaml.safe_load(text) or {}
        problem, model = config.get("PROBLEM") or {}, config.get("MODEL") or {}
        template = {
            "name": name,
            "workflow": problem.get("TYPE"),
            "ndim": problem.get("NDIM"),
            "trains": bool((config.get("TRAIN") or {}).get("ENABLE", False)),
            "architecture": model.get("ARCHITECTURE", "unet"),
            "pretrained": _template_pretrained(model),
            "description": _template_description(text),
        }
        if workflow in ("ALL", template["workflow"]) and ndim in ("ALL", template["ndim"]):
            templates.append(template)
    return templates


def search_bmz_models(
    workflow: str = "all",
    ndim: str = "all",
    nclasses="all",
    nchannels="all",
    query: Optional[str] = None,
) -> List[dict]:
    """
    Search the BioImage Model Zoo for pretrained models BiaPy can use, filtered by what the data needs.

    It uses :func:`biapy.models.bmz_search.list_compatible_bmz_models` (shared with BiaPy's notebooks and
    BiaPy-Fiji), which checks each model's compatibility with BiaPy. It needs internet and may take a minute.

    Parameters
    ----------
    workflow : str, optional
        ``PROBLEM.TYPE``, e.g. "INSTANCE_SEG", or "all".
    ndim : str, optional
        "2D", "3D" or "all".
    nclasses : int or str, optional
        Classes of the data (``DATA.N_CLASSES``), or "all".
    nchannels : int or str, optional
        Channels of the images (e.g. 1 for grayscale, 3 for RGB), or "all".
    query : str, optional
        Words that must all appear in the model's name, description or tags, e.g. "nuclei".

    Returns
    -------
    list of dict
        The compatible models (see :func:`biapy.models.bmz_search.bmz_model_info`): ``id`` (what
        ``MODEL.BMZ.SOURCE_MODEL_ID`` takes), ``name``, ``description``, ``tags``, ``url``, ``workflow_type``,
        ``ndim`` and ``opts`` (the configuration the model imposes, e.g. ``DATA.PATCH_SIZE``), among others.

    Raises
    ------
    ValueError
        If ``workflow`` or ``ndim`` are not valid.
    """
    workflow, ndim = _check_workflow_and_ndim(workflow, ndim, allow_all=True)

    models = list_compatible_bmz_models(
        workflow="all" if workflow == "ALL" else workflow,
        ndim="all" if ndim == "ALL" else ndim,
        nclasses=nclasses,
        nchannels=nchannels,
    )
    if query:
        # Every word of the query in the model's name, description or tags (e.g. "nuclei fluorescence")
        words = query.lower().split()
        models = [
            m for m in models
            if all(w in " ".join([m["name"], m["description"]] + m["tags"]).lower() for w in words)
        ]
    return models


# Date and time in the names of the files BiaPy writes for each run, e.g. "..._2026_09_25_10_21_35.txt"
_TIMESTAMP = r"\d{4}_\d{2}_\d{2}_\d{2}_\d{2}_\d{2}"


def _latest(paths: List[str]) -> Optional[str]:
    """The file written last of ``paths``, by the date and time in its name, or None if there are none."""
    return max(paths, key=lambda p: re.findall(_TIMESTAMP, os.path.basename(p))[-1], default=None)


def _files_in(folder: str, pattern: str) -> List[str]:
    """The files in ``folder`` whose name fully matches the regular expression ``pattern``, sorted."""
    if not os.path.isdir(folder):
        return []
    return sorted(os.path.join(folder, f) for f in os.listdir(folder) if re.fullmatch(pattern, f))


def _tail(path: str, size: int = 65536) -> str:
    """The last ``size`` bytes of a text file (logs can be large: progress bars are written to them)."""
    with open(path, "rb") as f:
        f.seek(max(0, os.path.getsize(path) - size))
        return f.read().decode("utf-8", errors="replace")


def _no_nan(values: dict) -> dict:
    """``values`` with NaN as None: JSON has no NaN (e.g. the loss of a training that diverged)."""
    return {k: None if isinstance(v, float) and np.isnan(v) else v for k, v in values.items()}


def _test_results(log: str) -> Dict[str, Optional[float]]:
    """
    The test metrics BiaPy printed at the end of the test, in the "RESULTS" part of ``log`` (it doesn't save them to a
    file), named as BiaPy prints them, e.g. ``{"PSNR (merge patches)": 18.19, "accuracy": 0.9}``.

    The lines are ``Test <metric> (<how it was computed>): <value>``, or ``Test <metric>: <value>`` in classification.
    The matching metrics of instance segmentation are printed by IoU threshold and way of computing them (``IoU
    TH=0.5``, ``Merge patches:``, ``DatasetMatching(f1=..., ...)``), and are named as ``f1 (IoU 0.5, merge patches)``.
    """
    with open(log, encoding="utf-8", errors="replace") as f:
        text = f.read()
    results = {}
    threshold = way = None
    if "#  RESULTS  #" in text:
        for line in text.split("#  RESULTS  #")[-1].splitlines():
            line = line.rstrip()
            found = re.search(r"(?:^|\] )Test (.+): (\S+)$", line)
            if found:
                try:
                    results[found.group(1)] = float(found.group(2))
                except ValueError:  # not a number
                    pass
            elif re.search(r"IoU (?:\(post-processing\) )?TH=(\S+)$", line):
                threshold = re.search(r"TH=(\S+)$", line).group(1)
            elif re.search(r"\] {2,}([A-Za-z0-9 ()-]+):$", line):  # e.g. "      Merge patches:"
                way = re.search(r"\] {2,}([A-Za-z0-9 ()-]+):$", line).group(1).lower()
            elif "DatasetMatching(" in line and threshold and way:
                values = re.findall(r"(\w+)=(?:np\.\w+\()?([-+\d.eE]+|nan|inf)\)?", line)
                for key, value in values:
                    if key != "thresh":
                        results[f"{key} (IoU {threshold}, {way})"] = float(value)
    return _no_nan(results)


def _per_image_metrics(path: str) -> Dict[str, dict]:
    """
    The metrics of each test image in ``path`` (``test_results_metrics.csv``, one row by image), summarized: for each
    metric, its ``mean``, ``min`` and ``max``, and the images with the lowest and highest values (``min_file`` and
    ``max_file``). Which one is the worst depends on the metric: the lowest for IoU or F1, the highest for MAE or FP.
    """
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    name = next(iter(rows[0]))  # the first column is the image
    summary = {}
    for metric in list(rows[0])[1:]:
        values = []
        for row in rows:
            try:
                value = float(row[metric])
            except (TypeError, ValueError):  # empty (e.g. an image without points) or not a number
                continue
            if not np.isnan(value):
                values.append((value, row[name]))
        if values:
            low, high = min(values), max(values)
            summary[metric] = {
                "mean": float(np.mean([v for v, _ in values])),
                "min": low[0],
                "min_file": low[1],
                "max": high[0],
                "max_file": high[1],
            }
    return summary


def _first_folder(folders: List[str]) -> Optional[str]:
    """The first of ``folders`` that exists and is not empty."""
    return next((f for f in folders if os.path.isdir(f) and os.listdir(f)), None)


def _without_nan(value):
    """``value`` (a dict, list or number, nested) with NaN as None: JSON has no NaN."""
    if isinstance(value, dict):
        return {k: _without_nan(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_without_nan(v) for v in value]
    return None if isinstance(value, float) and np.isnan(value) else value


def _fingerprint(folder: str, kind: str, ndim: str) -> Optional[dict]:
    """
    The fingerprint of the images BiaPy predicted in ``folder``, as :func:`check_data` computes it for the data (the
    wizard's, on up to 64 images): of masks (``kind`` "semantic" or "instance") or of images ("images"). Only the
    predictions are read (TIFF, or Zarr/H5 for large images): the folder can have other files, e.g. the measures of
    each object (``*_full_stats.csv``, with ``TEST.POST_PROCESSING.MEASURE_PROPERTIES``). None if it has none.
    """
    from biapy.wizard import fingerprint as fpr
    from biapy.wizard.data_check import image_parts

    is_3d = ndim == "3D"
    names = sorted(f for f in os.listdir(folder) if f.lower().endswith((".tif", ".tiff", ".zarr", ".h5", ".hdf5")))
    if not names:
        return None
    kinds = {
        "semantic": fpr.SemanticMasksFingerprint,
        "instance": fpr.InstanceMasksFingerprint,
        "images": fpr.ImagesFingerprint,
    }
    accumulator = kinds[kind](len(names), is_3d)
    shapes = []
    for i, name in enumerate(names):
        parts, shape, meta = image_parts(os.path.join(folder, name), is_3d)
        shapes.append(shape[:-1])
        for image in parts:
            accumulator.add(i, image, meta) if kind == "images" else accumulator.add(i, image)
    fingerprint = accumulator.result()
    fingerprint.update(fpr.shape_stats(shapes))  # the size of the images
    return fingerprint


def _prediction_statistics(
    workflow: str, ndim: str, paths: CN, n_classes: Optional[int]
) -> Tuple[Optional[dict], List[str]]:
    """
    Statistics of the predictions of a job and warnings about what is plainly wrong in them (e.g. images predicted as
    only background), or None if the job wrote no predictions.

    The predicted masks and images are analyzed as :func:`check_data` analyzes the data (see :func:`_fingerprint`), so
    their statistics have the same keys as those of the test data and can be compared: the predictions of semantic
    and instance segmentation as masks, the points of detection as points, and the images of the other workflows as
    raw images. In classification, the images by predicted class and by true class.
    """
    from biapy.wizard import fingerprint as fpr

    r = paths.PATHS.RESULT_DIR
    warnings_found = []

    if workflow == "CLASSIFICATION":
        classes_file = os.path.join(r.PATH, "predictions.csv")
        if not os.path.isfile(classes_file):
            return None, []
        with open(classes_file, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

        def count(classes):
            return {c: classes.count(c) for c in sorted(set(classes), key=lambda c: (len(c), c))}

        predicted = count([row["class"] for row in rows])
        # With targets, the test images are in a folder by class ('<test path>/<class>/<image>')
        folders = [os.path.basename(os.path.dirname(row["filename"])) for row in rows]
        true = count(folders) if folders and all(f.isdigit() for f in folders) else None
        never = [str(c) for c in range(n_classes or 0) if str(c) not in predicted]
        if never:
            warnings_found.append(f"No test image was predicted as class {', '.join(never)}")
        statistics = {"images": len(rows), "classes": predicted, "true_classes": true, "never_predicted": never}
        return {"source": classes_file, **statistics}, warnings_found

    if workflow == "DETECTION":
        from biapy.data.data_manipulation import read_points_csv

        folder = _first_folder([r.DET_LOCAL_MAX_COORDS_CHECK_POST_PROCESSING, r.DET_LOCAL_MAX_COORDS_CHECK])
        if folder is None:
            return None, []
        # The folder also has the images of the points: only their CSV files are read
        files = sorted(f for f in os.listdir(folder) if f.endswith("_points.csv"))
        points = fpr.PointsFingerprint(len(files))
        axes = ["axis-0", "axis-1", "axis-2"] if ndim == "3D" else ["axis-0", "axis-1"]
        for f in files:
            points.add(read_points_csv(os.path.join(folder, f), is_3d=ndim == "3D")[axes].to_numpy(dtype=float))
        if not files:
            return None, []
        fingerprint = points.result()
        fingerprint.pop("nn_vectors", None)  # the distance from each point to the nearest one: too long
        without = points.counts.count(0)
        if without:
            warnings_found.append(f"{without} of the {len(files)} test images have no point detected")
    else:
        if workflow == "SEMANTIC_SEG":
            kind, folders = "semantic", [r.PER_IMAGE_BIN, r.FULL_IMAGE_BIN, r.AS_3D_STACK_BIN]
        elif workflow == "INSTANCE_SEG":
            # The instances before post-processing: 'per_image_post_processing' can also hold the post-processed
            # probabilities instead (TEST.POST_PROCESSING.MEDIAN_FILTER), which are not instances
            kind, folders = "instance", [r.PER_IMAGE_INSTANCES, r.FULL_IMAGE_INSTANCES, r.AS_3D_STACK_INSTANCES]
        else:  # denoising, super-resolution, self-supervised, image to image: the predicted images
            kind, folders = "images", [r.PER_IMAGE, r.FULL_IMAGE, r.AS_3D_STACK]
        folder = _first_folder(folders)
        if folder is None:
            return None, []
        if folder in (r.AS_3D_STACK, r.AS_3D_STACK_BIN, r.AS_3D_STACK_INSTANCES):  # 2D images as a 3D stack
            ndim = "3D"
        try:
            fingerprint = _fingerprint(folder, kind, ndim)
        except Exception as e:  # e.g. an image being written: the rest of the results can be given anyway
            return None, [f"The predictions in {folder} could not be analyzed ({type(e).__name__}: {e})"]
        if fingerprint is None:
            return None, []
        fingerprint = _without_nan(fingerprint)
        if "error" in fingerprint:  # e.g. masks with more than 1000 labels
            return None, [f"The predictions in {folder} could not be analyzed in detail ({fingerprint['error']})"]
        if (fingerprint.get("foreground_fraction") or {}).get("min") == 0:
            nothing = "are predicted as only background" if workflow == "SEMANTIC_SEG" else "have no object"
            warnings_found.append(f"Some of the {fingerprint['n_analyzed']} test images analyzed {nothing}")
        for channel in fingerprint.get("intensity", []):
            if channel["mean"] is None:
                warnings_found.append("The predicted images have NaN values")
            elif channel["std"] == 0:
                warnings_found.append("The predicted images have the same value everywhere")
    return {"source": folder, **fingerprint}, warnings_found


def inspect_results(job_dir: str, run_id: Optional[int] = None, statistics: bool = True) -> dict:
    """
    Describe what a BiaPy job left in its folder: whether it finished, its training, test metrics, checkpoints and
    predictions.

    A job's folder is ``<result_dir>/<name>`` (the ``--result_dir`` and ``--name`` it was run with). It can hold
    several runs (``--run_id``); when it was run more than once with the same run id (e.g. to train, then to test),
    the latest log and configuration of that run are used.

    Parameters
    ----------
    job_dir : str
        Folder of the job, ``<result_dir>/<name>``.
    run_id : int, optional
        Run to describe. By default, the one run last.
    statistics : bool, optional
        Whether to compute the ``statistics`` of the predictions, which reads them all (it can take a while with
        large images). Without them, ``statistics`` is None.

    Returns
    -------
    dict
        * ``job``: identifier of the run, ``<name>_<run_id>``, and ``run_id``.
        * ``finished``: whether its last execution ended (``biapy --config ...`` writes ``FINISHED JOB`` at the end
          of the log). False if it stopped with an error, and also while it is still running. Jobs run with the Python
          API (``train()``, ``test()``) don't write it, so they are not finished.
        * ``log``: the log of its last execution.
        * ``config``: ``path``, ``workflow`` and ``ndim`` of the configuration of its last execution, or None.
        * ``training``: ``log``, the ``epochs`` reached of the ``planned_epochs`` (``TRAIN.EPOCHS``), whether it
          ``stopped_early`` by early stopping (None while it may still be training), the values of the ``last``
          epoch and of the ``best`` one, as in BiaPy's training log (``train_*``, ``test_*`` for the validation, and
          ``epoch``, counted from 0), and the ``history`` of the losses: ``epoch``, ``train_loss`` and ``test_loss``
          (None without validation), one value by epoch. The best is the one with the lowest validation loss, saved
          in the best checkpoint, or None without validation. None if it didn't train.
        * ``test``: the test ``metrics`` BiaPy printed at the end of its last execution, named as it prints them
          (e.g. ``{"PSNR (merge patches)": 18.19}``; see :func:`_test_results`), the ``metrics_file`` with the
          metrics of each image, and those metrics summarized in ``per_image`` (see :func:`_per_image_metrics`), or
          None if it didn't test with targets.
        * ``checkpoints``: ``best`` (or None) and ``all`` the checkpoints of the run.
        * ``predictions``: for each output folder that exists (e.g. ``per_image``), its ``path`` and ``n_files``;
          in classification, ``predictions.csv`` with the number of images in ``n_files``.
        * ``statistics``: statistics of the predictions (see :func:`_prediction_statistics`), with the same keys
          :func:`check_data` gives for the data, or None if it wrote none: e.g. the fraction of each class, the
          objects or points by image, the shapes of the images and their intensity. Its ``source`` is the folder (or
          file) they are computed from.
        * ``charts``: the plots of the loss and metrics during training.
        * ``warnings``: what is plainly wrong in the results, e.g. a NaN loss, or images predicted as only
          background or without objects.

    Raises
    ------
    FileNotFoundError
        If ``job_dir`` is not a folder or holds no run (or not ``run_id``).
    """
    job_dir = os.path.abspath(job_dir)
    if not os.path.isdir(job_dir):
        raise FileNotFoundError(f"Job folder not found: {job_dir}")
    name = os.path.basename(job_dir)
    logs_dir = os.path.join(job_dir, "logs")

    # Each execution writes the log '<name>_<run_id>_log_<run_id>_<date>.txt'
    logs = _files_in(logs_dir, rf"{re.escape(name)}_(\d+)_log_\d+_{_TIMESTAMP}\.txt")
    if run_id is None:
        if not logs:
            raise FileNotFoundError(f"No BiaPy run found in {job_dir} (no logs in {logs_dir})")
        run_id = int(re.fullmatch(rf"{re.escape(name)}_(\d+)_.*", os.path.basename(_latest(logs))).group(1))
    job = f"{name}_{run_id}"
    log = _latest([p for p in logs if os.path.basename(p).startswith(f"{job}_log_")])
    if log is None:
        raise FileNotFoundError(f"Run {run_id} not found in {job_dir} (no {job}_log_* in {logs_dir})")

    # The folders of the job, as BiaPy builds them
    paths = Config(job_dir, job).get_cfg_defaults()

    # The error of a run that stopped is not in its log: Python prints it after BiaPy gives the console back
    finished = f"FINISHED JOB {job}" in _tail(log)

    # Each execution also saves its configuration, '<config name>_<run_id>_<date>.yaml', with the date of its log
    config_files = _files_in(os.path.join(job_dir, "config_files"), rf".+_{run_id}_{_TIMESTAMP}\.ya?ml")

    def read_config(path):
        with open(path, encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    config = None
    config_file = _latest(config_files)
    if config_file:
        problem = read_config(config_file).get("PROBLEM", {})
        config = {"path": config_file, "workflow": problem.get("TYPE"), "ndim": problem.get("NDIM")}

    training = None
    training_log = _latest(_files_in(paths.LOG.LOG_DIR, rf"{re.escape(job)}_log_{_TIMESTAMP}_training_log\.json"))
    if training_log:
        with open(training_log, encoding="utf-8") as f:
            epochs = [_no_nan(json.loads(line)) for line in f if line.strip()]
        # The configuration and the log of the execution that trained have the date of its training log
        date = re.findall(_TIMESTAMP, os.path.basename(training_log))[-1]
        train_config = next((read_config(p) for p in config_files if date in os.path.basename(p)), {})
        text_log = next((p for p in logs if date in os.path.basename(p) and f"{job}_log_" in p), None)
        # The training ended if the job finished, or if it was done by an earlier execution than the last one.
        # Then, BiaPy printed 'Early stopping' if it stopped before TRAIN.EPOCHS
        stopped_early = None
        if text_log and (finished or text_log != log):
            with open(text_log, encoding="utf-8", errors="replace") as f:
                stopped_early = any(line.rstrip().endswith("Early stopping") for line in f)
        validated = [e for e in epochs if e.get("test_loss") is not None]
        training = {
            "log": training_log,
            # Resumed from a checkpoint, the training log starts at the epoch of the checkpoint
            "epochs": epochs[-1]["epoch"] + 1 if epochs else 0,
            "planned_epochs": train_config.get("TRAIN", {}).get("EPOCHS", paths.TRAIN.EPOCHS),
            "stopped_early": stopped_early,
            "last": epochs[-1] if epochs else None,
            # BiaPy saves the best checkpoint when the validation loss is lower than in all the epochs before
            # (never when it is NaN)
            "best": min(validated, key=lambda e: e["test_loss"], default=None),
            # The losses of every epoch, to see how the training went (still going down, stuck, unstable...)
            "history": {
                "epoch": [e["epoch"] for e in epochs],
                "train_loss": [e.get("train_loss") for e in epochs],
                "test_loss": [e.get("test_loss") for e in epochs],
            },
        }

    test = None
    metrics = _test_results(log)
    metrics_file = os.path.join(paths.PATHS.RESULT_DIR.PATH, "test_results_metrics.csv")
    if metrics:
        has_file = os.path.isfile(metrics_file)
        test = {
            "metrics": metrics,
            "metrics_file": metrics_file if has_file else None,
            "per_image": _per_image_metrics(metrics_file) if has_file else None,
        }

    checkpoints = _files_in(paths.PATHS.CHECKPOINT, rf"{re.escape(job)}-checkpoint-.+")
    best = [p for p in checkpoints if re.search(r"-checkpoint-best\.\w+$", p)]

    predictions = {}
    for key, folder in paths.PATHS.RESULT_DIR.items():
        if key != "PATH" and os.path.isdir(folder):
            predictions[os.path.basename(folder)] = {"path": folder, "n_files": len(os.listdir(folder))}
    # Classification writes its predictions to a file instead, one row per image
    classes_file = os.path.join(paths.PATHS.RESULT_DIR.PATH, "predictions.csv")
    if os.path.isfile(classes_file):
        with open(classes_file, newline="", encoding="utf-8") as f:
            predictions["predictions.csv"] = {"path": classes_file, "n_files": len(list(csv.DictReader(f)))}

    warnings_found = []
    if training:
        for key in ("train_loss", "test_loss"):
            nan = next((e["epoch"] for e in epochs if key in e and e[key] is None), None)
            if nan is not None:
                which = "training" if key == "train_loss" else "validation"
                warnings_found.append(f"The {which} loss is NaN from epoch {nan + 1}")
    prediction_statistics = None
    if statistics and config and config["workflow"]:
        raw_cfg = read_config(config_file)
        n_classes = raw_cfg.get("DATA", {}).get("N_CLASSES")
        ndim = config["ndim"] or "2D"
        if (raw_cfg.get("TEST", {}).get("MODEL_2D_ON_3D") or {}).get("ENABLE"):  # a 2D model on 3D test data
            ndim = "3D"
        prediction_statistics, found = _prediction_statistics(config["workflow"], ndim, paths, n_classes)
        warnings_found += found

    return {
        "job": job,
        "run_id": run_id,
        "finished": finished,
        "log": log,
        "config": config,
        "training": training,
        "test": test,
        "checkpoints": {"best": best[0] if best else None, "all": checkpoints},
        "predictions": predictions,
        "statistics": prediction_statistics,
        "charts": _files_in(paths.PATHS.CHARTS, r".+\.png"),
        "warnings": warnings_found,
    }


def plan_job(
    config: Union[str, dict, CN],
    result_dir: Optional[str] = None,
    name: str = "unknown_job",
    run_id: int = 1,
    percentage: float = 100,
) -> dict:
    """
    Describe what running a configuration would do, without running anything: no data is loaded for training, no
    model is built and nothing is written.

    It is what ``biapy --config <config> --result_dir <result_dir> --name <name> --run_id <run_id>`` would do: the
    configuration is validated (:func:`validate_config`), its data checked (:func:`check_data`), and this computer's
    GPUs and RAM and the resources the job would need (as :func:`create_config` estimates them) are given. With
    ``result_dir``, also the folders the job would write and whether that run already exists.

    Parameters
    ----------
    config : str or dict or CfgNode
        Path to a YAML config file, or a dict/CfgNode with the configuration.
    result_dir : str, optional
        Folder where the job would write (``--result_dir``). Without it, the folders are not given.
    name : str, optional
        Name of the job (``--name``).
    run_id : int, optional
        Run of the job (``--run_id``).
    percentage : float, optional
        Percentage of each Zarr/H5 image to check (see :func:`check_data`).

    Returns
    -------
    dict
        * ``ok``, ``errors`` and ``warnings``: whether the data can be used with the configuration, as
          :func:`check_data` says, and the warnings (e.g. that the run already exists and would be written over).
        * ``workflow``, ``ndim`` and ``phases``: ``train`` and ``test``, whether the job would do them.
        * ``job``: ``job_dir`` (``<result_dir>/<name>``), ``job`` (``<name>_<run_id>``), ``run_id``, whether it
          ``exists`` already (its outputs would be written over), and the ``outputs`` folders it would write; None
          without ``result_dir``.
        * ``data``: for each data folder, what :func:`check_data` found (``folder``, ``n_files``, ``channels``,
          ``classes``) and the ``min_shape`` and ``max_shape`` of its images; ``upscaling`` in super-resolution.
        * ``model``: ``architecture``, ``source`` (biapy, bmz, torchvision) and the ``checkpoint`` it would load.
        * ``training``: ``epochs``, ``batch_size``, ``optimizer``, ``lr``, ``patience`` and ``patch_size``, or None
          if it doesn't train.
        * ``hardware``: the NVIDIA ``gpus`` found (``index``, ``name``, ``memory_mb``) and the ``ram_bytes`` of this
          computer, measured now.
        * ``estimates``: estimates, not guarantees, of the RAM to train (``ram_train``) and test (``ram_test``) and
          of the disk the job would write (``disk_total``, by item in ``disk``), in bytes; None if not estimated. The
          GPU memory is not estimated.

    Raises
    ------
    ValueError, AssertionError, FileNotFoundError, KeyError
        If the configuration itself is not valid (see :func:`validate_config`).
    """
    from biapy.wizard.inference import host_ram_bytes, plan_inference
    from biapy.wizard.planning import query_gpus
    from biapy.wizard.resources import estimate_resources

    cfg = validate_config(config, check_data_paths=False)
    answers = {"sample_info": {}}
    report = _check_config_data(cfg, percentage, answers)
    warnings_found = list(report["warnings"])

    job_info = None
    if result_dir:
        job_dir = os.path.abspath(os.path.join(result_dir, name))
        job = f"{name}_{run_id}"
        paths = Config(job_dir, job).get_cfg_defaults()
        exists = os.path.isdir(paths.PATHS.RESULT_DIR.PATH) or bool(
            _files_in(paths.LOG.LOG_DIR, rf"{re.escape(job)}_log_.+")
        )
        if exists:
            warnings_found.append(f"The run {job} already exists in {job_dir}: running it would write over its outputs")
        job_info = {
            "job_dir": job_dir,
            "job": job,
            "run_id": run_id,
            "exists": exists,
            "outputs": {
                "logs": paths.LOG.LOG_DIR,
                "checkpoints": paths.PATHS.CHECKPOINT,
                "results": paths.PATHS.RESULT_DIR.PATH,
            },
        }

    data = {}
    for key, found in report["folders"].items():
        fp = (answers["sample_info"].get(key) or {}).get("fingerprint") or {}
        found = {k: v for k, v in found.items() if k != "statistics"}  # given by check_data, not repeated here
        data[key] = {**found, "min_shape": fp.get("min_shape"), "max_shape": fp.get("max_shape")}

    training = None
    if cfg.TRAIN.ENABLE:
        training = {
            "epochs": cfg.TRAIN.EPOCHS,
            "batch_size": cfg.TRAIN.BATCH_SIZE,
            "optimizer": cfg.TRAIN.OPTIMIZER,
            "lr": cfg.TRAIN.LR,
            "patience": cfg.TRAIN.PATIENCE,
            "patch_size": tuple(cfg.DATA.PATCH_SIZE),
        }

    ram = host_ram_bytes()
    estimates = None
    try:  # only informative, as in create_config
        # The wizard's estimators read (and plan_inference changes) a plain configuration dictionary
        cfg_dict = yaml.safe_load(cfg.dump())
        resources = estimate_resources(
            cfg_dict, answers["sample_info"], {}, plan_inference(cfg_dict, answers["sample_info"], [], ram), ram
        )
        estimates = {k: resources[k] for k in ("ram_train", "ram_test", "disk_total", "disk")}
    except Exception as e:
        warnings_found.append(f"The resources the job needs could not be estimated ({e})")

    return {
        "ok": report["ok"],
        "errors": report["errors"],
        "warnings": warnings_found,
        "workflow": cfg.PROBLEM.TYPE,
        "ndim": cfg.PROBLEM.NDIM,
        "phases": {"train": bool(cfg.TRAIN.ENABLE), "test": bool(cfg.TEST.ENABLE)},
        "job": job_info,
        "data": data,
        "upscaling": report["upscaling"],
        "model": {
            "architecture": cfg.MODEL.ARCHITECTURE,
            "source": cfg.MODEL.SOURCE,
            "checkpoint": (cfg.PATHS.CHECKPOINT_FILE or "the job's own") if cfg.MODEL.LOAD_CHECKPOINT else None,
        },
        "training": training,
        "hardware": {"gpus": query_gpus(), "ram_bytes": ram},
        "estimates": estimates,
    }


# How run_job starts BiaPy: with the Python running this, as the 'biapy' command does (tests change it)
_BIAPY_COMMAND = [sys.executable, "-u", "-c", "from biapy import main; main()"]


def _job_files(job_dir: str, job: str) -> Tuple[str, str]:
    """The state of a run launched with :func:`run_job`, and the file with all it printed (errors too)."""
    return os.path.join(job_dir, "jobs", f"{job}.json"), os.path.join(job_dir, "jobs", f"{job}.out")


def _read_state(path: str) -> Optional[dict]:
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _write_state(path: str, state: dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def _job_process(state: dict):
    """The process of a run launched with :func:`run_job` (a ``psutil.Process``), or None if it is not running."""
    import psutil

    if state["create_time"] is None:  # it ended right after it started
        return None
    try:
        process = psutil.Process(state["pid"])
        # When a process ends, the system can give its PID to another one: it must have started when the run did
        if abs(process.create_time() - state["create_time"]) < 1 and process.status() != psutil.STATUS_ZOMBIE:
            return process
    except psutil.Error:
        pass
    return None


def _launched_run(job_dir: str) -> Optional[int]:
    """The run id of the run of ``job_dir`` launched last with :func:`run_job`, or None."""
    name = os.path.basename(job_dir)
    states = _files_in(os.path.join(job_dir, "jobs"), rf"{re.escape(name)}_\d+\.json")
    if not states:
        return None
    latest = os.path.basename(max(states, key=os.path.getmtime))
    return int(re.fullmatch(rf"{re.escape(name)}_(\d+)\.json", latest).group(1))


def run_job(
    config: Union[str, dict, CN],
    result_dir: str,
    name: str = "unknown_job",
    run_id: int = 1,
    gpu: GpuArg = None,
    overwrite: bool = False,
) -> dict:
    """
    Run a BiaPy job in the background and return at once, as ``biapy --config <config> --result_dir <result_dir>
    --name <name> --run_id <run_id> --gpu <gpu>`` would run it. Follow it with :func:`job_status` and stop it with
    :func:`stop_job`, from this or any other process.

    It is first checked as :func:`plan_job` does, and not run if its configuration or data can't be used, if the run
    is already running, or if it already exists (unless ``overwrite``). The job keeps running if the terminal or the
    program that launched it is closed. What it prints, errors included, goes to ``<job_dir>/jobs/<job>.out``.

    Parameters
    ----------
    config : str or dict or CfgNode
        Path to a YAML config file, or a dict/CfgNode with the configuration (saved then to
        ``<job_dir>/jobs/<job>.yaml``).
    result_dir : str
        Folder where the job writes (``--result_dir``).
    name : str, optional
        Name of the job (``--name``).
    run_id : int, optional
        Run of the job (``--run_id``).
    gpu : str or int or list, optional
        GPU(s) to use (``--gpu``), e.g. ``0``, ``"0,1"`` (one process per GPU) or ``"mps"``. By default, the CPU.
    overwrite : bool, optional
        Run it even if the run already exists, writing over its outputs.

    Returns
    -------
    dict
        * ``ok``, ``errors`` and ``warnings``: whether it was run and, if not, why (with the errors of
          :func:`plan_job`), and the warnings of :func:`plan_job`.
        * ``job_dir`` (``<result_dir>/<name>``), ``job`` (``<name>_<run_id>``) and ``run_id``.
        * ``pid``: the process of the job, ``command``: how it was run, and ``output``: the file with all it prints.
          None if it was not run.

    Raises
    ------
    ValueError, AssertionError, FileNotFoundError, KeyError
        If the configuration itself is not valid (see :func:`validate_config`).
    """
    import psutil

    plan = plan_job(config, result_dir, name, run_id)
    job_dir, job = plan["job"]["job_dir"], plan["job"]["job"]
    state_file, output = _job_files(job_dir, job)
    result = {
        "ok": False,
        "errors": list(plan["errors"]),
        "warnings": list(plan["warnings"]),
        "job_dir": job_dir,
        "job": job,
        "run_id": run_id,
        "pid": None,
        "command": None,
        "output": None,
    }
    state = _read_state(state_file)
    if state and _job_process(state):
        result["errors"].append(f"The run {job} is already running (process {state['pid']}): stop it first")
    elif plan["job"]["exists"] and not overwrite:
        result["errors"].append(f"The run {job} already exists in {job_dir}: give another run id, or overwrite it")
    if result["errors"]:
        return result

    os.makedirs(os.path.dirname(state_file), exist_ok=True)
    if isinstance(config, str):
        config_file = os.path.abspath(config)
    else:  # the job reads its configuration from a file
        config_file = os.path.join(os.path.dirname(state_file), f"{job}.yaml")
        with open(config_file, "w", encoding="utf-8") as f:
            f.write((config if isinstance(config, CN) else CN(config)).dump())

    gpu = _normalize_gpu_arg(gpu)
    args = ["--config", config_file, "--result_dir", os.path.abspath(result_dir), "--name", name]
    args += ["--run_id", str(run_id)]
    if gpu:
        args += ["--gpu", gpu]
    n_gpus = len(gpu.split(",")) if gpu else 1
    if n_gpus > 1:  # one process per GPU, with torch.distributed.run as BiaPy's documentation does
        with socket.socket() as s:  # a free port for those processes to talk
            s.bind(("", 0))
            port = s.getsockname()[1]
        command = [
            sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={n_gpus}", f"--master_port={port}",
            "--no-python", *_BIAPY_COMMAND, *args
        ]
    else:
        command = [*_BIAPY_COMMAND, *args]

    if os.name == "nt":  # Windows: Ctrl+C in this console doesn't stop it, and it opens no window
        detached = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
    else:  # Linux and macOS: in its own session, so closing this terminal doesn't stop it
        detached = {"start_new_session": True}
    # In UTF-8, as it is read (on Windows, Python writes to files in the system's encoding, which may not print all)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    with open(output, "wb") as out:  # the job keeps the file open, this process doesn't need it
        process = subprocess.Popen(
            command, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, **detached
        )
    # Reap it when it ends: otherwise, while this process lives (e.g. the MCP server), it stays a zombie that seems
    # to be running to anyone checking its pid
    threading.Thread(target=process.wait, daemon=True).start()
    try:
        create_time = psutil.Process(process.pid).create_time()
    except psutil.Error:  # it already ended
        create_time = None
    # How many test images there are (plan counted them), to tell how far the test is
    test_images = (plan["data"].get("DATA.TEST.PATH") or {}).get("n_files") if plan["phases"]["test"] else None
    _write_state(
        state_file,
        {
            "job": job,
            "pid": process.pid,
            "create_time": create_time,
            "command": command,
            "output": output,
            "started": datetime.datetime.now().isoformat(timespec="seconds"),
            "stopped_by_user": False,
            "test_images": test_images,
        },
    )
    result.update(ok=True, pid=process.pid, command=command, output=output)
    return result


def _progress(text: str, test_total: Optional[int] = None) -> dict:
    """
    Where a job is, from what BiaPy printed (``text``): the same lines BiaPy-GUI follows.

    * ``phase``: ``"test"`` once it started loading the test data, ``"train"`` once it started the first epoch, or
      None before.
    * ``epoch`` and ``epochs``: the epoch it is in, of ``TRAIN.EPOCHS`` (``~~~ Epoch 12/100 ~~~``, counted from 1).
    * ``elapsed`` and ``estimated_total``: the training time so far and the estimated total, as BiaPy prints them
      after each epoch (``[Time] <epoch> <elapsed>/<estimated total>``, e.g. ``"38.8m"`` and ``"21.7h"``).
    * ``test_images``: the test images processed so far (not printed in classification).
    * ``test_total``: the test images, if known (``test_total`` given); ``seconds_per_image`` that the test takes,
      from the times BiaPy prints with each image; and ``test_remaining_seconds``, the estimated time it needs to
      end. None while not known.
    """
    epochs = re.findall(r"~~~ Epoch (\d+)/(\d+) ~~~", text)
    times = re.findall(r"\[Time\] \S+ (\S+)/(\S+)", text)
    test_start = text.rfind("#   LOAD TEST DATA   #")
    test_images = text.count("Processing image", test_start) if test_start >= 0 else None
    # BiaPy prints the time of each line: the time between the first and the last image started, per image
    seconds_per_image = None
    if test_start >= 0:
        image_times = re.findall(r"\[(\d+):(\d+):([\d.]+)\] Processing image", text[test_start:])
        starts = [int(h) * 3600 + int(m) * 60 + float(s) for h, m, s in image_times]
        if len(starts) > 1:
            # The clock goes back to 0 at midnight
            seconds_per_image = round(((starts[-1] - starts[0]) % 86400) / (len(starts) - 1), 1)
    remaining = None
    if test_total and test_images and seconds_per_image:
        remaining = round(max(test_total - test_images + 1, 0) * seconds_per_image)
    return {
        "phase": "test" if test_start >= 0 else "train" if epochs else None,
        "epoch": int(epochs[-1][0]) if epochs else None,
        "epochs": int(epochs[-1][1]) if epochs else None,
        "elapsed": times[-1][0] if times else None,
        "estimated_total": times[-1][1] if times else None,
        "test_images": test_images,
        "test_total": test_total,
        "seconds_per_image": seconds_per_image,
        "test_remaining_seconds": remaining,
    }


def _resources(process) -> dict:
    """The CPU, RAM and GPU memory used now by ``process`` (a ``psutil.Process``) and the processes it started."""
    import psutil

    try:
        children = process.children(recursive=True)
    except psutil.Error:  # it ended meanwhile
        children = []
    processes = [process] + children
    for p in processes:  # the CPU used is measured from here
        try:
            p.cpu_percent()
        except psutil.Error:  # it ended meanwhile
            continue
    time.sleep(0.1)
    cpu, ram = 0.0, 0
    for p in processes:
        try:
            cpu += p.cpu_percent()
            ram += p.memory_info().rss
        except psutil.Error:
            continue
    gpu_memory = None
    try:
        found = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        ).stdout
        pids = {p.pid for p in processes}
        used = [line.split(",") for line in found.splitlines() if line.strip()]
        gpu_memory = sum(int(mb) for pid, mb in used if int(pid) in pids)
    except (OSError, ValueError, subprocess.SubprocessError):  # no NVIDIA GPU, or nvidia-smi not found
        pass
    return {"cpu_percent": round(cpu, 1), "ram_bytes": ram, "gpu_memory_mb": gpu_memory}


# States of a job that is running, and how often job_status checks it while it waits for it to end
_RUNNING_STATES = ("starting", "training", "testing")
_WAIT_INTERVAL = 5


def job_status(job_dir: str, run_id: Optional[int] = None, wait: float = 0) -> dict:
    """
    Say whether a BiaPy job is running, where it is (training epoch, test images) and, if it failed, why.

    It works best with the jobs launched with :func:`run_job`. Of the jobs run otherwise (``biapy --config ...``,
    BiaPy-GUI), it only knows what their log says: whether they finished and where they are.

    Parameters
    ----------
    job_dir : str
        Folder of the job, ``<result_dir>/<name>``.
    run_id : int, optional
        Run to describe. By default, the one launched last with :func:`run_job`, or else the one run last.
    wait : float, optional
        Seconds to wait, at most, for the job to end (``completed``, ``failed`` or ``stopped``) before answering. It
        answers as soon as it ends, or after ``wait`` seconds with the job still running. 0 (default): at once. It
        doesn't wait for a job in state ``unknown`` (not launched with :func:`run_job`).

    Returns
    -------
    dict
        * ``job`` (``<name>_<run_id>``) and ``run_id``.
        * ``state``: ``"starting"`` (loading data, building the model), ``"training"`` or ``"testing"`` while it
          runs; ``"completed"`` (it printed ``FINISHED JOB``), ``"stopped"`` (by :func:`stop_job`) or ``"failed"``
          after. ``"unknown"`` for a job not launched with :func:`run_job` that didn't finish: it may be running or
          have stopped.
        * ``pid``: its process, or None if it is not running.
        * ``progress``: where it is, from what it printed (see :func:`_progress`; in the test, also the time per
          image and the time left), and the values of its ``last`` epoch, as in :func:`inspect_results`.
        * ``resources``: ``cpu_percent``, ``ram_bytes`` and ``gpu_memory_mb`` it uses now, or None if it is not
          running.
        * ``error``: if it failed, the end of what it printed (the error), or None.
        * ``output``: the file with all it printed (errors too), or its log if it was not launched with
          :func:`run_job`.

    Raises
    ------
    FileNotFoundError
        If ``job_dir`` is not a folder, or it holds no run (or not ``run_id``).
    """
    deadline = time.monotonic() + wait
    status = _job_status_now(job_dir, run_id)
    while status["state"] in _RUNNING_STATES and time.monotonic() < deadline:
        time.sleep(max(0, min(_WAIT_INTERVAL, deadline - time.monotonic())))
        # The same run: another one may be started meanwhile
        status = _job_status_now(job_dir, status["run_id"])
    return status


def _job_status_now(job_dir: str, run_id: Optional[int] = None) -> dict:
    """What :func:`job_status` says of a job now, without waiting."""
    job_dir = os.path.abspath(job_dir)
    if not os.path.isdir(job_dir):
        raise FileNotFoundError(f"Job folder not found: {job_dir}")
    if run_id is None:
        run_id = _launched_run(job_dir)
    if run_id is None:
        run_id = inspect_results(job_dir, statistics=False)["run_id"]
    job = f"{os.path.basename(job_dir)}_{run_id}"
    state_file, output = _job_files(job_dir, job)
    state = _read_state(state_file)
    process = _job_process(state) if state else None

    try:
        results = inspect_results(job_dir, run_id, statistics=False)
    except FileNotFoundError:  # no log yet
        if not state:
            raise
        results = None
    # The log of an earlier execution of this run (written over by this one) doesn't tell about this one
    if results and state and os.path.getmtime(results["log"]) < (state["create_time"] or 0):
        results = None

    text_file = output if state else results["log"]
    text = ""
    if os.path.isfile(text_file):
        with open(text_file, encoding="utf-8", errors="replace") as f:
            text = f.read()
    progress = _progress(text, state.get("test_images") if state else None)
    if results and (results["config"] or {}).get("workflow") == "CLASSIFICATION":
        # it doesn't print the images it processes
        progress.update(test_images=None, seconds_per_image=None, test_remaining_seconds=None)
    training = results["training"] if results else None
    progress["last"] = training["last"] if training else None

    if results and results["finished"]:
        status = "completed"
    elif process:
        status = {"test": "testing", "train": "training"}.get(progress["phase"], "starting")
    elif state:
        status = "stopped" if state["stopped_by_user"] else "failed"
    else:
        status = "unknown"

    error = None
    if status == "failed":
        # Python prints the error last: from its last 'Traceback', or the last lines
        start = text.rfind("Traceback (most recent call last)")
        error = "\n".join(text[max(start, 0):].strip().splitlines()[-30:]) or None

    return {
        "job": job,
        "run_id": run_id,
        "state": status,
        "pid": process.pid if process else None,
        "progress": progress,
        "resources": _resources(process) if process else None,
        "error": error,
        "output": text_file,
    }


def stop_job(job_dir: str, run_id: Optional[int] = None, timeout: float = 30) -> dict:
    """
    Stop a job launched with :func:`run_job`, and the processes it started (e.g. one per GPU).

    It is asked to end and, if it is still running after ``timeout`` seconds, killed. BiaPy doesn't save anything when
    asked to end: the checkpoints are the ones it saved before (a checkpoint being written at that moment may be left
    incomplete). :func:`job_status` says ``"stopped"`` afterwards.

    Parameters
    ----------
    job_dir : str
        Folder of the job, ``<result_dir>/<name>``.
    run_id : int, optional
        Run to stop. By default, the one launched last with :func:`run_job`.
    timeout : float, optional
        Seconds to wait for it to end before killing it.

    Returns
    -------
    dict
        * ``job`` (``<name>_<run_id>``) and ``run_id``.
        * ``was_running``: whether it was running (if not, nothing was done).
        * ``killed``: whether it had to be killed, because it didn't end within ``timeout``.

    Raises
    ------
    FileNotFoundError
        If no run of ``job_dir`` (or not ``run_id``) was launched with :func:`run_job`.
    """
    import psutil

    job_dir = os.path.abspath(job_dir)
    if run_id is None:
        run_id = _launched_run(job_dir)
    job = f"{os.path.basename(job_dir)}_{run_id}"
    state_file, _ = _job_files(job_dir, job)
    state = _read_state(state_file) if run_id is not None else None
    if state is None:
        if run_id is None:
            raise FileNotFoundError(f"No run of {job_dir} was launched with 'biapy run'")
        raise FileNotFoundError(f"Run {run_id} of {job_dir} was not launched with 'biapy run'")

    process = _job_process(state)
    if process is None:
        return {"job": job, "run_id": run_id, "was_running": False, "killed": False}

    # Before stopping it, so that job_status never says it failed
    state["stopped_by_user"] = True
    _write_state(state_file, state)
    processes = [process] + process.children(recursive=True)
    for p in processes:  # SIGTERM on Linux and macOS, TerminateProcess on Windows
        try:
            p.terminate()
        except psutil.Error:
            continue
    _, alive = psutil.wait_procs(processes, timeout=timeout)
    for p in alive:
        try:
            p.kill()
        except psutil.Error:
            continue
    psutil.wait_procs(alive, timeout=5)
    return {"job": job, "run_id": run_id, "was_running": True, "killed": bool(alive)}
