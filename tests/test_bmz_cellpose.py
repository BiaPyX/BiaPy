"""
BMZ models with Cellpose's flow post-processing ('cellpose_flow_dynamics'), without the network: which ones BiaPy
consumes (only its own, with a raw Gv+Gh+F output and an architecture that does not import 'cellpose', even if their
environment lists it for bioimageio.core) and the channels it takes from them.
"""
import copy
import importlib.util
import io
from types import SimpleNamespace

import pytest

import biapy.models as bmz

ENV_WITH_CELLPOSE = b"name: biapy\ndependencies:\n- python>=3.11\n- pip\n- pip:\n  - timm==1.0.14\n  - cellpose==4.2.1.1\n"

# As fixed/<id>/bioimageio.yaml of BiaPy's Cellpose models, without what these checks do not read
RDF = {
    "name": "Cellpose-DINO ViT-B (cpdino-vitb) grayscale",
    "description": "Cellpose model re-implemented with BiaPy.\nrepresentation: Gv+Gh+F",
    "tags": ["cellpose", "2d", "pytorch", "biapy", "instance-segmentation"],
    "format_version": "0.5.12",
    "type": "model",
    "inputs": [
        {
            "id": "input0",
            "axes": [
                {"type": "batch", "size": 1},
                {"type": "channel", "channel_names": ["channel0"]},
                {"size": 384, "id": "y", "type": "space"},
                {"size": 384, "id": "x", "type": "space"},
            ],
            "preprocessing": [
                {"id": "ensure_dtype", "kwargs": {"dtype": "float32"}},
                {"id": "scale_range", "kwargs": {"axes": ["y", "x"], "min_percentile": 1, "max_percentile": 99}},
                {"id": "ensure_dtype", "kwargs": {"dtype": "float32"}},
            ],
        }
    ],
    "outputs": [
        {
            "id": "output0",
            "axes": [
                {"type": "batch", "size": 1},
                {"type": "channel", "channel_names": ["labels"]},
                {"halo": 48, "size": {"tensor_id": "input0", "axis_id": "y", "offset": 0}, "id": "y", "type": "space"},
                {"halo": 48, "size": {"tensor_id": "input0", "axis_id": "x", "offset": 0}, "id": "x", "type": "space"},
            ],
            "postprocessing": [
                {
                    "id": "cellpose_flow_dynamics",
                    "kwargs": {"cellprob_threshold": 0.5, "flow_threshold": 0.4, "do_3D": False, "min_size": 15},
                },
                {"id": "ensure_dtype", "kwargs": {"dtype": "float32"}},
            ],
        }
    ],
    "weights": {
        "pytorch_state_dict": {
            "source": "checkpoint.pth",
            "architecture": {
                "source": "model.py",
                "callable": "ViTReadout",
                "kwargs": {
                    "input_shape": [384, 384, 1],
                    "output_channels": [3],
                    "output_channel_info": ["Gv+Gh+F"],
                    "head_activations": ["linear", "linear", "ce_sigmoid"],
                    "explicit_activations": True,
                },
            },
            "dependencies": {"source": "environment.yaml"},
        }
    },
}


@pytest.fixture
def described(monkeypatch):
    """Serve the model's description (environment, architecture) without the network; returns what was loaded."""
    loaded = []

    def _load(source, **kwargs):
        loaded.append(source)
        deps = SimpleNamespace(get_reader=lambda: io.BytesIO(ENV_WITH_CELLPOSE))
        return SimpleNamespace(weights=SimpleNamespace(pytorch_state_dict=SimpleNamespace(dependencies=deps)))

    monkeypatch.setattr(bmz, "_load_description", _load)
    return loaded


def _check(rdf, arch_imports_cellpose=False, monkeypatch=None):
    if monkeypatch is not None:
        monkeypatch.setattr(bmz, "bmz_architecture_imports_module", lambda model, module: arch_imports_cellpose)
    return bmz.check_bmz_model_compatibility({"nickname": "nice-flamingo", "raw": {"manifest": rdf}})


def test_source_imports_module():
    assert bmz.source_imports_module("import cellpose", "cellpose")
    assert bmz.source_imports_module("import numpy, cellpose.models as m", "cellpose")
    assert bmz.source_imports_module("from cellpose.vit import CPSAM", "cellpose")
    assert bmz.source_imports_module("def f():\n    from cellpose import dynamics\n", "cellpose")
    assert bmz.source_imports_module("import importlib\nimportlib.import_module('cellpose.models')", "cellpose")
    assert bmz.source_imports_module("m = __import__('cellpose')", "cellpose")
    assert bmz.source_imports_module("def broken(:", "cellpose")  # can't be parsed: assumed to import it
    # Mentions that are not imports
    assert not bmz.source_imports_module(
        '"""Like cellpose."""\nimport cellpose_sam_vit\nfrom .cellpose import x\n# import cellpose\ns = "cellpose"',
        "cellpose",
    )
    assert not bmz.source_imports_module("from cellposex import y", "cellpose")


def test_channel_codes():
    assert bmz._bmz_cellpose_channel_codes(RDF) == ["Gv", "Gh", "F"]
    assert bmz._bmz_instance_channel_codes(RDF) == ["Gv", "Gh", "F"]  # not the 'labels' of its output description
    raw = copy.deepcopy(RDF)  # v0.1.0 of those models: raw output, its channels named with BiaPy's codes
    raw["outputs"][0]["postprocessing"] = [{"id": "ensure_dtype", "kwargs": {"dtype": "float32"}}]
    raw["outputs"][0]["axes"][1]["channel_names"] = ["F", "Gv", "Gh"]
    raw["weights"]["pytorch_state_dict"]["architecture"]["kwargs"]["output_channel_info"] = ["F+Gv+Gh"]
    assert bmz._bmz_cellpose_channel_codes(raw) is None
    assert bmz._bmz_instance_channel_codes(raw) == ["F", "Gv", "Gh"]


def test_channel_codes_from_description():
    # Architectures without 'output_channel_info' (e.g. a model.py not written by BiaPy): from 'representation:'
    rdf = copy.deepcopy(RDF)
    del rdf["weights"]["pytorch_state_dict"]["architecture"]["kwargs"]["output_channel_info"]
    assert bmz._bmz_cellpose_channel_codes(rdf) == ["Gv", "Gh", "F"]
    rdf["description"] = "Cellpose model.\n\nrepresentation: F+Gv+Gh\n"
    assert bmz._bmz_cellpose_channel_codes(rdf) == ["F", "Gv", "Gh"]  # read as is: rejected later for its order
    rdf["description"] = "Cellpose model without its representation."
    assert bmz._bmz_cellpose_channel_codes(rdf) is None


def test_biapy_cellpose_model_accepted(described, monkeypatch):
    r = _check(RDF, arch_imports_cellpose=False, monkeypatch=monkeypatch)
    assert not r["error"], r["reason_message"]
    assert r["opts"]["PROBLEM.INSTANCE_SEG.DATA_CHANNELS"] == ["Gv", "Gh", "F"]
    assert described == ["nice-flamingo"]  # its environment (listing cellpose) was checked


def test_architecture_importing_cellpose_rejected(described, monkeypatch):
    r = _check(RDF, arch_imports_cellpose=True, monkeypatch=monkeypatch)
    assert r["error"] and "imports 'cellpose'" in r["reason_message"]


def test_unreadable_architecture_rejected(described, monkeypatch):
    r = _check(RDF, arch_imports_cellpose=None, monkeypatch=monkeypatch)
    assert r["error"] and "Couldn't read the architecture" in r["reason_message"]


def test_non_biapy_cellpose_model_rejected(described, monkeypatch):
    rdf = copy.deepcopy(RDF)
    rdf["tags"] = [t for t in rdf["tags"] if t != "biapy"]
    r = _check(rdf, monkeypatch=monkeypatch)
    assert r["error"] and "only supported in BiaPy models" in r["reason_message"]
    assert described == []  # rejected before loading anything


@pytest.mark.parametrize("info", [["F+Gv+Gh"], ["Gv+Gh"], ["Gv+Gh+F+C"], ["Gv+Gh", "F"]])
def test_wrong_raw_channels_rejected(described, monkeypatch, info):
    rdf = copy.deepcopy(RDF)
    rdf["weights"]["pytorch_state_dict"]["architecture"]["kwargs"]["output_channel_info"] = info
    r = _check(rdf, monkeypatch=monkeypatch)
    assert r["error"] and "Gv+Gh+F, in this order" in r["reason_message"]


@pytest.mark.skipif(importlib.util.find_spec("cellpose") is not None, reason="cellpose is installed")
def test_cellpose_dependency_without_postprocessing_rejected(described, monkeypatch):
    # 'cellpose' in the environment is only allowed for the post-processing: without it the model is not accepted
    rdf = copy.deepcopy(RDF)
    rdf["outputs"][0]["postprocessing"] = [{"id": "ensure_dtype", "kwargs": {"dtype": "float32"}}]
    rdf["outputs"][0]["axes"][1]["channel_names"] = ["Gv", "Gh", "F"]
    r = _check(rdf, monkeypatch=monkeypatch)
    assert r["error"] and "incompatible dependencies: cellpose" in r["reason_message"]
