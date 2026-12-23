"""
Tests of the subcommands of the ``biapy`` command (``validate-config``, ``check-data``, ``list-workflows``,
``inspect-image``, ``get-config-template``, ``list-templates``, ``create-config``, ``search-bmz-models``,
``inspect-results``, ``plan``, ``run``, ``job-status`` and ``stop-job``):
their ``--json`` output (``schema_version``, ``ok``, ``errors``, ``warnings`` and ``data``), their text output and their
exit codes.

How to run
----------
No GPU, no internet and no real data are needed: the data is small and synthetic, written to a temporary folder, and
``run`` starts a small script that prints what BiaPy prints instead of BiaPy.
The subcommands run in this process (``biapy.main`` with ``sys.argv``), so BiaPy is loaded once for all the tests::

    pytest tests/test_cli.py -q
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import pytest
import tifffile
import yaml

from biapy import main
from biapy._biapy import TEMPLATE_NAMES, VALID_WORKFLOWS, validate_config

REPORT_KEYS = ["schema_version", "ok", "errors", "warnings", "data"]


###########
# Helpers #
###########
def _run(monkeypatch, capsys, *args):
    """Runs ``biapy <args>`` in this process and returns its exit code, standard output and standard error."""
    monkeypatch.setattr(sys, "argv", ["biapy", *args])
    with pytest.raises(SystemExit) as e:
        main()
    out = capsys.readouterr()
    return e.value.code, out.out, out.err


def _run_json(monkeypatch, capsys, *args):
    """Runs ``biapy <args> --json``, checks that its output has the common keys and returns its exit code and report."""
    code, out, _ = _run(monkeypatch, capsys, *args, "--json")
    report = json.loads(out)  # stdout holds only the JSON
    assert list(report) == REPORT_KEYS
    assert report["ok"] == (code == 0)
    assert report["ok"] or report["errors"]  # a failure always says why
    return code, report


def _semantic_2d(tmp_path, n=6, missing_masks=0):
    """``n`` grayscale images and their masks with labels 0, 1 and 2, minus the last ``missing_masks`` masks."""
    rng = np.random.default_rng(0)
    x, y = tmp_path / "x", tmp_path / "y"
    x.mkdir()
    y.mkdir()
    for i in range(n):
        tifffile.imwrite(str(x / f"{i}.tif"), rng.integers(0, 255, (128, 128), dtype=np.uint8))
        if i < n - missing_masks:
            mask = np.zeros((128, 128), np.uint8)
            mask[20:50, 20:50] = 1
            mask[70:110, 60:100] = 2
            tifffile.imwrite(str(y / f"{i}.tif"), mask)
    return str(x), str(y)


#########################
# Common to all of them #
#########################
@pytest.mark.parametrize(
    "args",
    [
        ["validate-config"],
        ["check-data"],
        ["inspect-image"],
        ["get-config-template"],
        ["create-config"],
        ["inspect-results"],
        ["plan"],
        ["run"],
        ["job-status"],
        ["stop-job"],
    ],
)
def test_wrong_arguments(monkeypatch, capsys, args):
    """Missing required arguments: argparse's exit code 2."""
    code, _, _ = _run(monkeypatch, capsys, *args)
    assert code == 2


def test_text_errors_go_to_stderr(monkeypatch, capsys, tmp_path):
    code, out, err = _run(monkeypatch, capsys, "inspect-image", str(tmp_path / "missing.tif"))
    assert code == 1
    assert out == ""
    assert "ERROR:" in err


##################
# list-workflows #
##################
def test_list_workflows(monkeypatch, capsys):
    code, report = _run_json(monkeypatch, capsys, "list-workflows")
    assert code == 0
    assert report["data"]["workflows"] == VALID_WORKFLOWS

    code, out, _ = _run(monkeypatch, capsys, "list-workflows")
    assert code == 0
    assert out.split() == VALID_WORKFLOWS


#################
# inspect-image #
#################
@pytest.mark.parametrize(
    "shape,metadata,suggested,axes_known",
    [
        ((40, 50), None, "2D", True),  # YX
        ((6, 40, 50), {"axes": "ZYX"}, "3D", True),  # ImageJ stack with its axes
        ((40, 50, 3), None, "2D", True),  # RGB (YXS)
        ((6, 40, 50), "none", None, False),  # 3D stack saved without axes (QYX/IYX): both readings are possible
    ],
)
def test_inspect_image(monkeypatch, capsys, tmp_path, shape, metadata, suggested, axes_known):
    path = str(tmp_path / "image.tif")
    if metadata == "none":
        tifffile.imwrite(path, np.zeros(shape, np.uint8), metadata=None)
    elif metadata:
        tifffile.imwrite(path, np.zeros(shape, np.uint8), imagej=True, metadata=metadata)
    else:
        tifffile.imwrite(path, np.zeros(shape, np.uint8))

    code, report = _run_json(monkeypatch, capsys, "inspect-image", path)
    assert code == 0
    data = report["data"]
    assert data["suggested_ndim"] == suggested
    assert data["axes_known"] == axes_known
    assert tuple(data["stored"]["shape"]) == shape


def test_inspect_missing_image(monkeypatch, capsys, tmp_path):
    code, report = _run_json(monkeypatch, capsys, "inspect-image", str(tmp_path / "missing.tif"))
    assert code == 1
    assert set(report["data"]) == {"stored", "2D", "3D", "axes_known", "suggested_ndim"}  # same keys when it fails


#######################
# get-config-template #
#######################
@pytest.mark.parametrize("ndim", ["2D", "3D"])
@pytest.mark.parametrize("workflow", VALID_WORKFLOWS)
def test_get_config_template(monkeypatch, capsys, workflow, ndim):
    code, report = _run_json(monkeypatch, capsys, "get-config-template", "--workflow", workflow, "--ndim", ndim)
    assert code == 0
    assert report["data"]["config"]["PROBLEM"]["TYPE"] == workflow
    assert report["data"]["config"]["PROBLEM"]["NDIM"] == ndim


def test_get_config_template_store(monkeypatch, capsys, tmp_path):
    path = tmp_path / "config.yaml"
    code, report = _run_json(
        monkeypatch, capsys, "get-config-template", "--workflow", "SEMANTIC_SEG", "--ndim", "2D", "--store", str(path)
    )
    assert code == 0
    assert report["data"]["stored_in"] == str(path)
    assert "SEMANTIC_SEG" in path.read_text()


def test_get_config_template_wrong_workflow(monkeypatch, capsys):
    code, report = _run_json(monkeypatch, capsys, "get-config-template", "--workflow", "FOO", "--ndim", "2D")
    assert code == 1
    assert report["data"]["config"] is None


def test_get_config_template_by_name(monkeypatch, capsys, tmp_path):
    path = tmp_path / "config.yaml"
    code, report = _run_json(
        monkeypatch, capsys, "get-config-template", "--template", "instance_segmentation/2d_cellpose_sam",
        "--store", str(path),
    )
    assert code == 0
    assert report["data"]["config"]["MODEL"]["VIT_PRETRAINED_WEIGHTS"] == "cpsam_v2"
    assert "Cellpose-SAM" in path.read_text()  # as it is, with its comments


def test_get_config_template_wrong_name(monkeypatch, capsys):
    """Only the templates BiaPy has: no other file can be read."""
    code, report = _run_json(monkeypatch, capsys, "get-config-template", "--template", "../config")
    assert code == 1
    assert "list-templates" in report["errors"][0]


@pytest.mark.parametrize(
    "args", [["--template", "x", "--workflow", "SEMANTIC_SEG"], ["--workflow", "SEMANTIC_SEG"], ["--ndim", "2D"]]
)
def test_get_config_template_wrong_arguments(monkeypatch, capsys, args):
    """--template, or --workflow and --ndim: one of them."""
    code, _, _ = _run(monkeypatch, capsys, "get-config-template", *args)
    assert code == 2


##################
# list-templates #
##################
def test_list_templates(monkeypatch, capsys):
    code, report = _run_json(monkeypatch, capsys, "list-templates")
    assert code == 0
    templates = {t["name"]: t for t in report["data"]["templates"]}
    # The basic template of each workflow, the one get-config-template --workflow gives
    for workflow, folder in TEMPLATE_NAMES.items():
        for ndim in ("2D", "3D"):
            template = templates[f"{folder}/{ndim.lower()}_{folder}"]
            assert template["workflow"] == workflow and template["ndim"] == ndim
    cellpose = templates["instance_segmentation/2d_cellpose_sam"]
    assert not cellpose["trains"]
    assert cellpose["pretrained"] == "cpsam_v2"
    assert "Cellpose-SAM" in cellpose["description"]


def test_list_templates_all_valid(monkeypatch, capsys):
    """Every template says its workflow and dimensions, so that it is found by them (a new one too)."""
    _, report = _run_json(monkeypatch, capsys, "list-templates")
    for template in report["data"]["templates"]:
        assert template["workflow"] in VALID_WORKFLOWS, template["name"]
        assert template["ndim"] in ("2D", "3D"), template["name"]


def test_list_templates_filter(monkeypatch, capsys):
    code, report = _run_json(monkeypatch, capsys, "list-templates", "--workflow", "instance_seg", "--ndim", "2D")
    assert code == 0
    assert {(t["workflow"], t["ndim"]) for t in report["data"]["templates"]} == {("INSTANCE_SEG", "2D")}

    code, report = _run_json(monkeypatch, capsys, "list-templates", "--workflow", "FOO")
    assert code == 1
    assert report["data"]["templates"] == []


###################
# validate-config #
###################
def test_validate_config(monkeypatch, capsys, tmp_path):
    path = str(tmp_path / "config.yaml")
    _run(monkeypatch, capsys, "get-config-template", "--workflow", "SEMANTIC_SEG", "--ndim", "2D", "--store", path)

    code, report = _run_json(monkeypatch, capsys, "validate-config", path, "--no-data-check")
    assert code == 0
    assert report["data"] == {"workflow": "SEMANTIC_SEG", "ndim": "2D"}

    # The template's data paths (/path/to/data) don't exist
    code, report = _run_json(monkeypatch, capsys, "validate-config", path)
    assert code == 1


def test_validate_missing_config(monkeypatch, capsys, tmp_path):
    code, report = _run_json(monkeypatch, capsys, "validate-config", str(tmp_path / "missing.yaml"))
    assert code == 1


##############
# check-data #
##############
def test_check_data(monkeypatch, capsys, tmp_path):
    x, y = _semantic_2d(tmp_path)
    code, report = _run_json(
        monkeypatch, capsys, "check-data", "--workflow", "SEMANTIC_SEG", "--ndim", "2D", "--raw", x, "--gt", y
    )
    assert code == 0
    folders = report["data"]["folders"]
    assert folders["DATA.TRAIN.PATH"]["n_files"] == 6
    assert folders["DATA.TRAIN.PATH"]["channels"] == 1
    assert folders["DATA.TRAIN.GT_PATH"]["classes"] == 3
    # The statistics of each folder, as the wizard measures them
    images = folders["DATA.TRAIN.PATH"]["statistics"]
    assert images["kind"] == "images"
    assert images["median_shape"] == [128, 128]
    assert images["dtype"] == ["uint8"]
    assert 0 <= images["intensity"][0]["min"] <= images["intensity"][0]["max"] <= 255
    masks = folders["DATA.TRAIN.GT_PATH"]["statistics"]
    assert masks["kind"] == "semantic_masks"
    assert masks["labels"] == [0, 1, 2]
    assert masks["objects"]["1"] == {"count": 6, "extent_p10": [30, 30], "extent_median": [30, 30],
                                     "extent_p90": [30, 30]}

    code, out, _ = _run(
        monkeypatch, capsys, "check-data", "--workflow", "SEMANTIC_SEG", "--ndim", "2D", "--raw", x, "--gt", y
    )
    assert code == 0
    assert "uint8, shape 128x128" in out
    assert "class 1: 6 objects of median size 30x30" in out


def test_check_data_missing_mask(monkeypatch, capsys, tmp_path):
    x, y = _semantic_2d(tmp_path, missing_masks=1)
    code, report = _run_json(
        monkeypatch, capsys, "check-data", "--workflow", "SEMANTIC_SEG", "--ndim", "2D", "--raw", x, "--gt", y
    )
    assert code == 1


def test_check_data_config_and_folders_together(monkeypatch, capsys, tmp_path):
    """A configuration or the folders of a workflow, not both."""
    code, _, _ = _run(monkeypatch, capsys, "check-data", str(tmp_path / "c.yaml"), "--workflow", "SEMANTIC_SEG")
    assert code == 2


#################
# create-config #
#################
def test_create_config(monkeypatch, capsys, tmp_path):
    x, y = _semantic_2d(tmp_path)
    path = tmp_path / "config.yaml"
    code, report = _run_json(
        monkeypatch, capsys, "create-config", "--workflow", "SEMANTIC_SEG", "--ndim", "2D",
        "--train-raw", x, "--train-gt", y, "--quick", "--store", str(path),
    )
    assert code == 0
    data = report["data"]
    assert data["config"]["PROBLEM"]["TYPE"] == "SEMANTIC_SEG"
    assert data["config"]["DATA"]["N_CLASSES"] == 3
    assert data["summary"]  # what the wizard decided
    # The configuration written is valid for BiaPy, with the data paths that exist
    cfg = validate_config(str(path), check_data_paths=True)
    assert cfg.PROBLEM.TYPE == "SEMANTIC_SEG"


def test_create_config_data_error(monkeypatch, capsys, tmp_path):
    x, y = _semantic_2d(tmp_path, missing_masks=1)
    code, report = _run_json(
        monkeypatch, capsys, "create-config", "--workflow", "SEMANTIC_SEG", "--ndim", "2D",
        "--train-raw", x, "--train-gt", y,
    )
    assert code == 1
    assert report["data"]["config"] is None  # no configuration for data that can't be used


#####################
# search-bmz-models #
#####################
def test_search_bmz_models_wrong_ndim(monkeypatch, capsys):
    """Checked before searching, so no internet is needed (a real search is not tested: it needs internet)."""
    code, report = _run_json(monkeypatch, capsys, "search-bmz-models", "--ndim", "4D")
    assert code == 1
    assert report["data"]["models"] == []


def _fake_bmz(monkeypatch, n=3):
    """Makes the search find ``n`` models, with no internet."""
    model = {
        "id": "affable-shark", "nickname": "affable-shark", "nickname_icon": "🦈", "name": "Nuclei model",
        "description": "x" * 500, "tags": ["nuclei"], "cover": "https://cover", "url": "https://bioimage.io/x",
        "workflow_type": "INSTANCE_SEG", "ndim": "2D", "opts": {"DATA.PATCH_SIZE": (256, 256, 1)},
        "channels": ["F", "Gv", "Gh"], "representation": "Flows",
    }
    models = [dict(model, id=f"model-{i}") for i in range(n)]
    monkeypatch.setattr("biapy._biapy.list_compatible_bmz_models", lambda **kwargs: models)


def test_search_bmz_models_brief(monkeypatch, capsys):
    _fake_bmz(monkeypatch)
    code, report = _run_json(monkeypatch, capsys, "search-bmz-models")
    assert code == 0
    model = report["data"]["models"][0]
    assert "opts" not in model and "cover" not in model
    assert model["input_channels"] == 1
    assert len(model["description"]) <= 203  # cut, with "..."

    code, report = _run_json(monkeypatch, capsys, "search-bmz-models", "--full")
    assert "opts" in report["data"]["models"][0]
    assert len(report["data"]["models"][0]["description"]) == 500


def test_search_bmz_models_limit(monkeypatch, capsys):
    _fake_bmz(monkeypatch, n=3)
    code, report = _run_json(monkeypatch, capsys, "search-bmz-models", "--limit", "2")
    assert code == 0
    assert len(report["data"]["models"]) == 2
    assert "1 more models" in report["warnings"][0]

    code, out, _ = _run(monkeypatch, capsys, "search-bmz-models")
    assert "model-0" in out and "1 channel(s)" in out  # the text, with the brief fields


###################
# inspect-results #
###################
def _job(
    tmp_path, run_id=1, date="2026_01_01_10_00_00", finished=True, train=True, test=True, first_epoch=0,
    workflow="SEMANTIC_SEG",
):
    """
    A job's folder as BiaPy leaves it: one run of ``my_job`` with its log, configuration and outputs. It trains 3 of
    its 5 epochs, the best one is the second, and it stops by early stopping, unless it resumes the training from
    ``first_epoch``. Its test predicts 2 images of 8x8, with a square of class 1 (of 16 pixels) in each one.
    """
    job, name = tmp_path / "my_job", f"my_job_{run_id}"
    logs, results = job / "logs", job / "results" / name
    for folder in (logs, job / "config_files", job / "checkpoints", results / "per_image"):
        folder.mkdir(parents=True, exist_ok=True)
    log = "[10:00:00.000000] ~~~ Epoch 1/5 ~~~\n"
    if train and not first_epoch:
        log += "[10:00:01.000000] Early stopping\n"
    if test:
        log += "[10:00:02.000000] #  RESULTS  #\n[10:00:02.000000] Test Foreground IoU (merge patches): 0.6\n"
    if finished:
        log += f"[10:00:02.000000] FINISHED JOB {name} !!\n"
    (logs / f"{name}_log_{run_id}_{date}.txt").write_text(log)
    config = f"PROBLEM:\n  TYPE: {workflow}\n  NDIM: 2D\nDATA:\n  N_CLASSES: 3\nTRAIN:\n  EPOCHS: 5\n"
    (job / "config_files" / f"my_config_{run_id}_{date}.yaml").write_text(config)
    if train:
        losses = [0.6, 0.4, 0.5]
        epochs = [{"train_loss": 0.5, "test_loss": loss, "epoch": first_epoch + e} for e, loss in enumerate(losses)]
        (logs / f"{name}_log_{date}_training_log.json").write_text("\n".join(json.dumps(e) for e in epochs) + "\n")
        (job / "checkpoints" / f"{name}-checkpoint-best.pth").write_bytes(b"")
    if test:
        (results / "test_results_metrics.csv").write_text("file,iou\na.tif,0.5\nb.tif,0.7\n")
        (results / "per_image_binarized").mkdir()
        labels = np.zeros((8, 8), np.uint8)
        labels[2:6, 2:6] = 1
        for f in ("a.tif", "b.tif"):
            tifffile.imwrite(results / "per_image" / f, labels.astype(np.float32) * 0.9)  # the probabilities
            tifffile.imwrite(results / "per_image_binarized" / f, labels)
    return str(job)


def test_inspect_results(monkeypatch, capsys, tmp_path):
    job = _job(tmp_path)
    code, report = _run_json(monkeypatch, capsys, "inspect-results", job)
    assert code == 0
    data = report["data"]
    assert data["job"] == "my_job_1"
    assert data["finished"]
    assert data["config"]["workflow"] == "SEMANTIC_SEG"
    assert data["training"]["epochs"] == 3
    assert data["training"]["planned_epochs"] == 5
    assert data["training"]["stopped_early"]
    assert data["training"]["last"]["epoch"] == 2  # counted from 0, as in BiaPy's training log
    assert data["training"]["best"]["epoch"] == 1  # the lowest validation loss
    assert data["test"]["metrics"] == {"Foreground IoU (merge patches)": 0.6}
    assert data["test"]["metrics_file"].endswith("test_results_metrics.csv")
    assert data["test"]["per_image"] == {
        "iou": {"mean": 0.6, "min": 0.5, "min_file": "a.tif", "max": 0.7, "max_file": "b.tif"}
    }
    assert data["training"]["history"] == {"epoch": [0, 1, 2], "train_loss": [0.5] * 3, "test_loss": [0.6, 0.4, 0.5]}
    assert data["checkpoints"]["best"].endswith("my_job_1-checkpoint-best.pth")
    assert data["predictions"]["per_image"]["n_files"] == 2
    # The predicted masks, analyzed as check-data analyzes the targets
    statistics = data["statistics"]
    assert statistics["source"].endswith("per_image_binarized")
    assert statistics["kind"] == "semantic_masks"
    assert statistics["median_shape"] == [8, 8]
    assert statistics["class_voxel_fraction"] == {"0": 0.75, "1": 0.25}
    assert statistics["foreground_fraction"]["min"] == 0.25
    assert report["warnings"] == []

    code, out, _ = _run(monkeypatch, capsys, "inspect-results", job)
    assert code == 0
    assert "best:      epoch 2:" in out  # counted from 1, as BiaPy shows them
    assert "Foreground IoU (merge patches)=0.6" in out
    summary = "foreground 0.25 of the image (min 0.25, max 0.25); class 1: 2 objects of median size 4x4, shape 8x8"
    assert f"Statistics:  {summary}" in out
    assert "By image:    iou 0.5 to 0.7" in out


def test_inspect_results_per_image_empty_values(monkeypatch, capsys, tmp_path):
    """Images without a value of a metric (e.g. detection, an image without points) are left out of its summary."""
    job = _job(tmp_path)
    metrics = tmp_path / "my_job" / "results" / "my_job_1" / "test_results_metrics.csv"
    metrics.write_text("file,iou,f1\na.tif,0.5,\nb.tif,0.7,0.9\nc.tif,nan,0.8\n")
    _, report = _run_json(monkeypatch, capsys, "inspect-results", job)
    per_image = report["data"]["test"]["per_image"]
    assert per_image["iou"]["min"] == 0.5 and per_image["iou"]["max"] == 0.7
    assert per_image["f1"] == {
        "mean": pytest.approx(0.85), "min": 0.8, "min_file": "c.tif", "max": 0.9, "max_file": "b.tif"
    }


def test_inspect_results_only_background(monkeypatch, capsys, tmp_path):
    """A test image predicted as only background: said in the statistics and as a warning."""
    job = _job(tmp_path)
    binarized = tmp_path / "my_job" / "results" / "my_job_1" / "per_image_binarized"
    tifffile.imwrite(binarized / "b.tif", np.zeros((8, 8), np.uint8))
    _, report = _run_json(monkeypatch, capsys, "inspect-results", job)
    assert report["data"]["statistics"]["foreground_fraction"]["min"] == 0
    assert report["warnings"] == ["Some of the 2 test images analyzed are predicted as only background"]


def test_inspect_results_unreadable_image(monkeypatch, capsys, tmp_path):
    """Predictions that can't be read (e.g. being written): no statistics, and a warning that says why."""
    job = _job(tmp_path)
    (tmp_path / "my_job" / "results" / "my_job_1" / "per_image_binarized" / "b.tif").write_bytes(b"")
    code, report = _run_json(monkeypatch, capsys, "inspect-results", job)
    assert code == 0
    assert report["data"]["statistics"] is None
    assert "could not be analyzed" in report["warnings"][0]


def test_inspect_results_as_3d_stack(monkeypatch, capsys, tmp_path):
    """2D images analyzed as a 3D stack (TEST.ANALIZE_2D_IMGS_AS_3D_STACK): the stack is read as a 3D image."""
    job = tmp_path / "my_job"
    _job(tmp_path, test=False)
    stack = job / "results" / "my_job_1" / "as_3d_stack_binarized"
    stack.mkdir(parents=True)
    labels = np.zeros((4, 8, 8), np.uint8)
    labels[:, 2:6, 2:6] = 1
    tifffile.imwrite(stack / "stack.tif", labels, photometric="minisblack", metadata={"axes": "ZYX"})
    _, report = _run_json(monkeypatch, capsys, "inspect-results", str(job))
    assert report["data"]["statistics"]["median_shape"] == [4, 8, 8]
    assert report["data"]["statistics"]["class_voxel_fraction"]["1"] == 0.25


def test_inspect_results_not_analyzed(monkeypatch, capsys, tmp_path):
    """Predictions the wizard can't analyze in detail (more than 1000 labels): no statistics, and a warning."""
    job = _job(tmp_path)
    binarized = tmp_path / "my_job" / "results" / "my_job_1" / "per_image_binarized"
    tifffile.imwrite(binarized / "a.tif", np.arange(40 * 40, dtype=np.uint16).reshape(40, 40))
    _, report = _run_json(monkeypatch, capsys, "inspect-results", job)
    assert report["data"]["statistics"] is None
    assert "could not be analyzed in detail" in report["warnings"][0]

    code, out, _ = _run(monkeypatch, capsys, "inspect-results", job)
    assert code == 0
    assert "Statistics:" not in out


def test_inspect_results_instance(monkeypatch, capsys, tmp_path):
    """Instance segmentation: the objects of each image and the matching metrics."""
    job = tmp_path / "my_job"
    _job(tmp_path, workflow="INSTANCE_SEG")
    instances = job / "results" / "my_job_1" / "per_image_instances"
    instances.mkdir()
    labels = np.zeros((8, 8), np.uint16)
    labels[0:2, 0:2], labels[4:8, 4:8] = 1, 2  # 2 objects, of 4 and 16 pixels
    tifffile.imwrite(instances / "a.tif", labels)
    tifffile.imwrite(instances / "b.tif", np.zeros((8, 8), np.uint16))  # no object
    # With TEST.POST_PROCESSING.MEASURE_PROPERTIES, the measures of each object too: not an image
    (instances / "a_full_stats.csv").write_text("label,axis-0,axis-1,npixels\n1,0,0,4\n2,5,5,16\n")
    # With TEST.POST_PROCESSING.MEDIAN_FILTER, the post-processed probabilities, not instances: not used
    post = job / "results" / "my_job_1" / "per_image_post_processing"
    post.mkdir()
    tifffile.imwrite(post / "a.tif", np.full((8, 8, 2), 0.5, np.float32))
    log = job / "logs" / "my_job_1_log_1_2026_01_01_10_00_00.txt"
    log.write_text(
        "[10:00:01.000000] #  RESULTS  #\n"
        "[10:00:01.000000] Test IoU (F channel) (merge patches): 0.8\n"
        "[10:00:01.000000] Instance segmentation specific metrics:\n"
        "[10:00:01.000000] IoU TH=0.5\n"
        "[10:00:01.000000]       Merge patches:\n"
        "[10:00:01.000000]       DatasetMatching(criterion='iou', thresh=0.5, fp=np.int64(4), tp=np.int64(41), "
        "fn=np.int64(1), precision=np.float64(0.91), f1=np.float64(0.94), n_true=42, "
        "mean_true_score=np.float32(0.71), panoptic_quality=np.float64(0.69), by_image=True)\n"
        "[10:00:02.000000] FINISHED JOB my_job_1 !!\n"
    )
    code, report = _run_json(monkeypatch, capsys, "inspect-results", str(job))
    metrics = report["data"]["test"]["metrics"]
    assert metrics["IoU (F channel) (merge patches)"] == 0.8
    assert metrics["f1 (IoU 0.5, merge patches)"] == 0.94
    assert metrics["tp (IoU 0.5, merge patches)"] == 41
    assert metrics["n_true (IoU 0.5, merge patches)"] == 42
    assert metrics["mean_true_score (IoU 0.5, merge patches)"] == 0.71
    assert "thresh (IoU 0.5, merge patches)" not in metrics
    statistics = report["data"]["statistics"]
    assert statistics["source"].endswith("per_image_instances")
    assert statistics["kind"] == "instance_masks"
    assert statistics["n_instances"] == 2
    assert statistics["instances_per_image"] == {"median": 1.0, "max": 2}
    assert report["warnings"] == ["Some of the 2 test images analyzed have no object"]

    code, out, _ = _run(monkeypatch, capsys, "inspect-results", str(job))
    assert "Matching:    IoU 0.5, merge patches: precision=0.91, f1=0.94, panoptic_quality=0.69" in out


def test_inspect_results_detection(monkeypatch, capsys, tmp_path):
    """Detection: the points found in each image."""
    job = tmp_path / "my_job"
    _job(tmp_path, workflow="DETECTION")
    points = job / "results" / "my_job_1" / "per_image_local_max_check_post_processing"
    points.mkdir()
    (points / "a_points.csv").write_text("pred_id,axis-0,axis-1,probability\n1,0,5,[0.5]\n2,3,4,[0.9]\n")
    (points / "b_points.csv").write_text("pred_id,axis-0,axis-1,probability\n")
    _, report = _run_json(monkeypatch, capsys, "inspect-results", str(job))
    statistics = report["data"]["statistics"]
    assert statistics["points_per_image"] == {"median": 1.0, "max": 2, "total": 2}
    assert report["warnings"] == ["1 of the 2 test images have no point detected"]


def test_inspect_results_image_outputs(monkeypatch, capsys, tmp_path):
    """Workflows that predict images (denoising, super-resolution...): their intensity, as of raw images."""
    job = tmp_path / "my_job"
    _job(tmp_path, workflow="DENOISING")
    per_image = job / "results" / "my_job_1" / "per_image"
    tifffile.imwrite(per_image / "a.tif", np.arange(4, dtype=np.float32).reshape(2, 2))  # 0 to 3
    tifffile.imwrite(per_image / "b.tif", np.full((2, 2), 3, np.float32))
    _, report = _run_json(monkeypatch, capsys, "inspect-results", str(job))
    intensity = report["data"]["statistics"]["intensity"][0]  # of a random sample of the pixels, as for raw images
    assert 0 <= intensity["min"] <= intensity["mean"] <= intensity["max"] <= 3
    assert intensity["std"] > 0
    assert report["warnings"] == []

    # The same value everywhere
    tifffile.imwrite(per_image / "a.tif", np.full((2, 2), 3, np.float32))
    _, report = _run_json(monkeypatch, capsys, "inspect-results", str(job))
    assert report["warnings"] == ["The predicted images have the same value everywhere"]


def test_inspect_results_resumed(monkeypatch, capsys, tmp_path):
    """Training resumed from the checkpoint of epoch 2: its log has epochs 2-4, and it didn't stop early."""
    code, report = _run_json(monkeypatch, capsys, "inspect-results", _job(tmp_path, first_epoch=2))
    training = report["data"]["training"]
    assert training["epochs"] == 5
    assert training["stopped_early"] is False


def test_inspect_results_test_metrics(monkeypatch, capsys, tmp_path):
    """The test metrics BiaPy printed after "RESULTS" in the last execution, named as it prints them."""
    job = tmp_path / "my_job"
    _job(tmp_path)
    (job / "logs" / "my_job_1_log_1_2026_01_01_10_00_00.txt").write_text(
        "[10:00:00.000000] Test IoU (merge patches): 0.1\n"  # before RESULTS: not a result
        "[10:00:01.000000] #  RESULTS  #\n"
        "[10:00:01.000000] Train loss: 0.2\n"
        "[10:00:01.000000] Test Foreground IoU (per patch): 0.5\n"
        "[10:00:01.000000] Test Foreground IoU (merge patches): 0.6\n"
        "[10:00:01.000000] Test Foreground IoU (merge patches - post-processing): 0.65\n"
        "[10:00:01.000000] Test accuracy: 0.9\n"  # classification: without how it was computed
        "[10:00:01.000000] Test Confusion matrix: [[1 0]\n"  # not a number
        "[10:00:01.000000] Test Dice (merge patches): nan\n"
        "[10:00:02.000000] FINISHED JOB my_job_1 !!\n"
    )
    code, out, _ = _run(monkeypatch, capsys, "inspect-results", str(job), "--json")
    assert "NaN" not in out
    assert json.loads(out)["data"]["test"]["metrics"] == {
        "Foreground IoU (per patch)": 0.5,
        "Foreground IoU (merge patches)": 0.6,
        "Foreground IoU (merge patches - post-processing)": 0.65,
        "accuracy": 0.9,
        "Dice (merge patches)": None,
    }


def test_inspect_results_classification_predictions(monkeypatch, capsys, tmp_path):
    """
    Classification writes its predictions to predictions.csv, not to a folder. With targets, the test images are in a
    folder by class: the true classes are known too.
    """
    job = tmp_path / "my_job"
    _job(tmp_path, train=False, test=False, workflow="CLASSIFICATION")
    (job / "results" / "my_job_1" / "predictions.csv").write_text(
        "filename,class\n/test/0/a.png,0\n/test/1/b.png,1\n/test/2/c.png,1\n"
    )
    code, report = _run_json(monkeypatch, capsys, "inspect-results", str(job))
    assert report["data"]["predictions"]["predictions.csv"]["n_files"] == 3
    statistics = report["data"]["statistics"]
    assert statistics["classes"] == {"0": 1, "1": 2}
    assert statistics["true_classes"] == {"0": 1, "1": 1, "2": 1}
    assert statistics["never_predicted"] == ["2"]  # of DATA.N_CLASSES 3
    assert report["warnings"] == ["No test image was predicted as class 2"]

    code, out, _ = _run(monkeypatch, capsys, "inspect-results", str(job))
    assert "predictions.csv: 3 images" in out
    assert "class 2: 0 (true: 1)" in out


def test_inspect_results_nan(monkeypatch, capsys, tmp_path):
    """A training that diverged (NaN loss): valid JSON, without NaN."""
    job = tmp_path / "my_job"
    _job(tmp_path)
    nan = float("nan")
    epochs = [{"train_loss": 0.5, "test_loss": 0.4, "epoch": 0}, {"train_loss": nan, "test_loss": nan, "epoch": 1}]
    (job / "logs" / "my_job_1_log_2026_01_01_10_00_00_training_log.json").write_text(
        "\n".join(json.dumps(e) for e in epochs) + "\n"  # json.dumps writes NaN, as BiaPy does
    )

    code, out, _ = _run(monkeypatch, capsys, "inspect-results", str(job), "--json")
    assert code == 0
    report = json.loads(out, parse_constant=lambda value: pytest.fail(f"{value} in the JSON"))
    data = report["data"]
    assert data["training"]["last"]["test_loss"] is None
    assert data["training"]["best"]["epoch"] == 0  # BiaPy never saves the best checkpoint with a NaN loss
    assert report["warnings"] == ["The training loss is NaN from epoch 2", "The validation loss is NaN from epoch 2"]


def test_inspect_results_not_finished(monkeypatch, capsys, tmp_path):
    """A run that stopped (or is still running), before testing: described, but not finished."""
    code, report = _run_json(monkeypatch, capsys, "inspect-results", _job(tmp_path, finished=False, test=False))
    assert code == 0
    assert not report["data"]["finished"]
    assert report["data"]["training"]["stopped_early"] is None  # it may still be training
    assert report["data"]["test"] is None


def test_inspect_results_runs(monkeypatch, capsys, tmp_path):
    """By default, the run done last; another one with --run-id."""
    _job(tmp_path, run_id=1, date="2026_01_01_10_00_00")
    job = _job(tmp_path, run_id=2, date="2026_01_02_10_00_00", train=False)
    code, report = _run_json(monkeypatch, capsys, "inspect-results", job)
    assert report["data"]["job"] == "my_job_2"
    assert report["data"]["training"] is None

    code, report = _run_json(monkeypatch, capsys, "inspect-results", job, "--run-id", "1")
    assert report["data"]["job"] == "my_job_1"
    assert report["data"]["training"]["epochs"] == 3

    code, report = _run_json(monkeypatch, capsys, "inspect-results", job, "--run-id", "3")
    assert code == 1


def test_inspect_results_no_job(monkeypatch, capsys, tmp_path):
    code, report = _run_json(monkeypatch, capsys, "inspect-results", str(tmp_path / "missing"))
    assert code == 1
    code, report = _run_json(monkeypatch, capsys, "inspect-results", str(tmp_path))  # a folder, but not a job's
    assert code == 1


########
# plan #
########
def _plan_config(monkeypatch, capsys, tmp_path, missing_masks=0):
    """The configuration create-config makes for ``_semantic_2d`` data, with a test set."""
    x, y = _semantic_2d(tmp_path, missing_masks=missing_masks)
    path = str(tmp_path / "config.yaml")
    _run(
        monkeypatch, capsys, "create-config", "--workflow", "SEMANTIC_SEG", "--ndim", "2D", "--train-raw", x,
        "--train-gt", y, "--test-raw", x, "--test-gt", y, "--quick", "--store", path,
    )
    return path


def test_plan(monkeypatch, capsys, tmp_path):
    config = _plan_config(monkeypatch, capsys, tmp_path)
    result_dir = tmp_path / "output"
    code, report = _run_json(monkeypatch, capsys, "plan", config, "--result_dir", str(result_dir), "--name", "my_job")
    assert code == 0
    data = report["data"]
    assert data["workflow"] == "SEMANTIC_SEG"
    assert data["phases"] == {"train": True, "test": True}
    assert data["job"]["job"] == "my_job_1"
    assert not data["job"]["exists"]
    assert data["data"]["DATA.TRAIN.PATH"]["n_files"] == 6
    assert data["data"]["DATA.TRAIN.PATH"]["max_shape"] == [128, 128]
    assert data["data"]["DATA.TRAIN.GT_PATH"]["classes"] == 3
    assert data["model"]["source"] == "biapy"
    assert data["training"]["epochs"] > 0
    assert data["hardware"]["ram_bytes"] > 0
    assert data["estimates"]["ram_train"] > 0
    assert not result_dir.exists()  # nothing written

    code, out, _ = _run(monkeypatch, capsys, "plan", config, "--result_dir", str(result_dir), "--name", "my_job")
    assert code == 0
    assert "Job:         my_job_1 (SEMANTIC_SEG 2D): train and test" in out


def test_plan_without_result_dir(monkeypatch, capsys, tmp_path):
    """Only the configuration: everything but the folders the job would write."""
    config = _plan_config(monkeypatch, capsys, tmp_path)
    code, report = _run_json(monkeypatch, capsys, "plan", config)
    assert code == 0
    assert report["data"]["job"] is None
    assert report["data"]["data"]["DATA.TRAIN.PATH"]["n_files"] == 6


def test_plan_existing_run(monkeypatch, capsys, tmp_path):
    """The run already exists: it can be run, but it would be written over."""
    config = _plan_config(monkeypatch, capsys, tmp_path)
    (tmp_path / "output" / "my_job" / "results" / "my_job_1").mkdir(parents=True)
    code, report = _run_json(
        monkeypatch, capsys, "plan", config, "--result_dir", str(tmp_path / "output"), "--name", "my_job"
    )
    assert code == 0
    assert report["data"]["job"]["exists"]
    assert any("would write over" in w for w in report["warnings"])


def test_plan_data_error(monkeypatch, capsys, tmp_path):
    """The data can't be used: the plan says why, and the job can't be run."""
    config = _plan_config(monkeypatch, capsys, tmp_path)
    (tmp_path / "y" / "5.tif").unlink()  # a mask missing
    code, report = _run_json(monkeypatch, capsys, "plan", config, "--result_dir", str(tmp_path / "output"))
    assert code == 1
    assert report["data"]["workflow"] == "SEMANTIC_SEG"  # the rest of the plan is still given


def test_plan_missing_config(monkeypatch, capsys, tmp_path):
    code, report = _run_json(
        monkeypatch, capsys, "plan", str(tmp_path / "missing.yaml"), "--result_dir", str(tmp_path / "output")
    )
    assert code == 1
    assert report["data"]["job"] is None


################################
# run, job-status and stop-job #
################################
# Started by 'run' instead of BiaPy: it prints the lines BiaPy prints (to its output and its log), and then it
# finishes ("finish"), fails ("fail") or keeps training until it is stopped ("slow")
FAKE_BIAPY = """
import argparse, os, sys, time
parser = argparse.ArgumentParser()
for arg in ("--config", "--result_dir", "--name", "--run_id", "--gpu"):
    parser.add_argument(arg)
args = parser.parse_args(sys.argv[2:])
job = f"{args.name}_{args.run_id}"
logs = os.path.join(args.result_dir, args.name, "logs")
os.makedirs(logs, exist_ok=True)
log = open(os.path.join(logs, f"{job}_log_{args.run_id}_{time.strftime('%Y_%m_%d_%H_%M_%S')}.txt"), "w")

def say(line):
    print(line, flush=True)
    log.write(line + "\\n")
    log.flush()

say("~~~ Epoch 1/2 ~~~")
say("[Time] 1.0s 1.0s/2.0s")
if sys.argv[1] == "fail":
    raise RuntimeError("CUDA out of memory")
if sys.argv[1] == "slow":
    time.sleep(120)
say("#   LOAD TEST DATA   #")
say("Processing image: a.tif")
say(f"FINISHED JOB {job} !!")
"""


def _fake_biapy(monkeypatch, tmp_path, mode="finish"):
    """Makes 'run' start FAKE_BIAPY instead of BiaPy."""
    script = tmp_path / "fake_biapy.py"
    script.write_text(FAKE_BIAPY)
    monkeypatch.setattr("biapy._biapy._BIAPY_COMMAND", [sys.executable, "-u", str(script), mode])


def _wait(monkeypatch, capsys, job_dir, until=("completed", "failed", "stopped")):
    """Runs 'job-status' until the job is in one of the states ``until``, and returns its report."""
    for _ in range(100):
        _, report = _run_json(monkeypatch, capsys, "job-status", job_dir)
        if report["data"]["state"] in until:
            return report
        time.sleep(0.2)
    raise AssertionError(f"The job didn't get to {until}: {report}")


def test_run(monkeypatch, capsys, tmp_path):
    config = _plan_config(monkeypatch, capsys, tmp_path)
    _fake_biapy(monkeypatch, tmp_path)
    output = tmp_path / "output"
    code, report = _run_json(monkeypatch, capsys, "run", config, "--result_dir", str(output), "--name", "my_job")
    assert code == 0
    data = report["data"]
    pid = data["pid"]
    assert data["job"] == "my_job_1"
    assert data["pid"] > 0
    assert "--result_dir" in data["command"]

    data = _wait(monkeypatch, capsys, data["job_dir"])["data"]
    assert data["state"] == "completed"
    assert data["pid"] is None
    assert data["progress"]["phase"] == "test"
    assert data["progress"]["epoch"] == 1 and data["progress"]["epochs"] == 2
    assert data["progress"]["elapsed"] == "1.0s" and data["progress"]["estimated_total"] == "2.0s"
    assert data["progress"]["test_images"] == 1
    assert data["progress"]["test_total"] == 6
    assert data["error"] is None

    code, out, _ = _run(monkeypatch, capsys, "job-status", str(output / "my_job"))
    assert code == 0
    assert "my_job_1: completed" in out

    # It was reaped when it ended: it isn't left a zombie while this process lives, as the MCP server
    for _ in range(50):
        if not psutil.pid_exists(pid):
            break
        time.sleep(0.1)
    assert not psutil.pid_exists(pid)


def test_run_failed(monkeypatch, capsys, tmp_path):
    """The job fails: job-status says so, with the error (which BiaPy doesn't write to its log)."""
    config = _plan_config(monkeypatch, capsys, tmp_path)
    _fake_biapy(monkeypatch, tmp_path, "fail")
    _, report = _run_json(monkeypatch, capsys, "run", config, "--result_dir", str(tmp_path / "output"))
    data = _wait(monkeypatch, capsys, report["data"]["job_dir"])["data"]
    assert data["state"] == "failed"
    assert data["progress"]["phase"] == "train"
    assert "CUDA out of memory" in data["error"]


def test_stop_job(monkeypatch, capsys, tmp_path):
    config = _plan_config(monkeypatch, capsys, tmp_path)
    _fake_biapy(monkeypatch, tmp_path, "slow")
    _, report = _run_json(monkeypatch, capsys, "run", config, "--result_dir", str(tmp_path / "output"))
    job_dir = report["data"]["job_dir"]
    data = _wait(monkeypatch, capsys, job_dir, until=("training",))["data"]
    assert data["pid"] == report["data"]["pid"]
    assert data["resources"]["ram_bytes"] > 0

    code, report = _run_json(monkeypatch, capsys, "stop-job", job_dir)
    assert code == 0
    assert report["data"]["was_running"]
    assert _wait(monkeypatch, capsys, job_dir)["data"]["state"] == "stopped"

    # Not running any more: nothing to do
    code, report = _run_json(monkeypatch, capsys, "stop-job", job_dir)
    assert code == 0
    assert not report["data"]["was_running"]
    assert report["warnings"]


def test_job_status_wait(monkeypatch, capsys, tmp_path):
    """With --wait, job-status answers when the job ends: one call."""
    monkeypatch.setattr("biapy._biapy._WAIT_INTERVAL", 0.2)
    config = _plan_config(monkeypatch, capsys, tmp_path)
    _fake_biapy(monkeypatch, tmp_path)
    _, report = _run_json(monkeypatch, capsys, "run", config, "--result_dir", str(tmp_path / "output"))
    code, report = _run_json(monkeypatch, capsys, "job-status", report["data"]["job_dir"], "--wait", "60")
    assert code == 0
    assert report["data"]["state"] == "completed"


def test_job_status_wait_timeout(monkeypatch, capsys, tmp_path):
    """The job doesn't end in time: job-status answers after --wait seconds, with the job still running."""
    monkeypatch.setattr("biapy._biapy._WAIT_INTERVAL", 0.2)
    config = _plan_config(monkeypatch, capsys, tmp_path)
    _fake_biapy(monkeypatch, tmp_path, "slow")
    _, report = _run_json(monkeypatch, capsys, "run", config, "--result_dir", str(tmp_path / "output"))
    job_dir = report["data"]["job_dir"]
    _wait(monkeypatch, capsys, job_dir, until=("training",))

    start = time.monotonic()
    code, report = _run_json(monkeypatch, capsys, "job-status", job_dir, "--wait", "1")
    assert code == 0
    assert report["data"]["state"] == "training"
    assert 1 <= time.monotonic() - start < 10
    _run_json(monkeypatch, capsys, "stop-job", job_dir)


def test_progress_test_time():
    """The time per test image and the time left, from the times BiaPy prints."""
    from biapy._biapy import _progress

    text = "#   LOAD TEST DATA   #\n" + "".join(f"[10:0{i}:00.000000] Processing image: {i}.tif\n" for i in range(3))
    progress = _progress(text, test_total=10)
    assert progress["test_images"] == 3
    assert progress["seconds_per_image"] == 60
    assert progress["test_remaining_seconds"] == 8 * 60
    assert _progress(text)["test_remaining_seconds"] is None  # total unknown


def test_run_existing_run(monkeypatch, capsys, tmp_path):
    """The run exists: it is not run again unless --overwrite is given."""
    config = _plan_config(monkeypatch, capsys, tmp_path)
    _fake_biapy(monkeypatch, tmp_path)
    args = ["run", config, "--result_dir", str(tmp_path / "output"), "--name", "my_job"]
    _, report = _run_json(monkeypatch, capsys, *args)
    _wait(monkeypatch, capsys, report["data"]["job_dir"])

    code, report = _run_json(monkeypatch, capsys, *args)
    assert code == 1
    assert "already exists" in report["errors"][-1]
    assert report["data"]["pid"] is None

    code, report = _run_json(monkeypatch, capsys, *args, "--overwrite")
    assert code == 0
    assert _wait(monkeypatch, capsys, report["data"]["job_dir"])["data"]["state"] == "completed"


def test_run_data_error(monkeypatch, capsys, tmp_path):
    """The data can't be used (as plan says): the job is not run."""
    config = _plan_config(monkeypatch, capsys, tmp_path)
    (tmp_path / "y" / "5.tif").unlink()  # a mask missing
    _fake_biapy(monkeypatch, tmp_path)
    code, report = _run_json(monkeypatch, capsys, "run", config, "--result_dir", str(tmp_path / "output"))
    assert code == 1
    assert report["data"]["pid"] is None
    assert not (tmp_path / "output").exists()


def test_job_status_not_run_with_run(monkeypatch, capsys, tmp_path):
    """A job run otherwise (biapy --config, BiaPy-GUI): only its log is known."""
    code, report = _run_json(monkeypatch, capsys, "job-status", _job(tmp_path))
    assert code == 0
    assert report["data"]["state"] == "completed"
    assert report["data"]["progress"]["last"]["test_loss"] == 0.5

    _, report = _run_json(
        monkeypatch, capsys, "job-status", _job(tmp_path, run_id=2, finished=False), "--run-id", "2"
    )
    assert report["data"]["state"] == "unknown"  # it may be running, or have stopped


def test_job_status_no_job(monkeypatch, capsys, tmp_path):
    code, report = _run_json(monkeypatch, capsys, "job-status", str(tmp_path / "missing"))
    assert code == 1
    assert report["data"]["state"] is None


def test_stop_job_not_run_with_run(monkeypatch, capsys, tmp_path):
    """Only the jobs started with 'run' can be stopped."""
    code, report = _run_json(monkeypatch, capsys, "stop-job", _job(tmp_path))
    assert code == 1
    assert report["data"]["was_running"] is None


def test_skill_file():
    import biapy

    text = (Path(biapy.__file__).parent / "agent" / "skill" / "SKILL.md").read_text()
    front = yaml.safe_load(text.split("---")[1])
    assert front["name"] == "biapy"
    assert front["description"]
