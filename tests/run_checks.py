# conda activate biapy_env_test, which is biapy_env and the following packages:
# pip install gdown==5.1.0 --quiet
import sys
import os
import gdown
import urllib
import yaml
from zipfile import ZipFile
import subprocess
from subprocess import Popen
import numpy as np
import argparse
import time 
import requests
import collections.abc
import re
import ast
import socket
import json
import tifffile

from gpu_utils import DEFAULT_MAX_USED_MEMORY_MB, free_gpus, gpu_report

# ---------------------------------------------------------
# ARGUMENT PARSING
# ---------------------------------------------------------
parser = argparse.ArgumentParser(description="Check BiaPy code consistency",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument("--out_folder", type=str, help="Output folder")
parser.add_argument("--gpus", type=str, default="",
                    help="GPUs the checks can use, e.g. '0,1,2,3'. Empty to consider all the GPUs of the machine. Right before "
                    "each check the free ones among them are taken (see --max_gpus), and the check is skipped if none is free")
parser.add_argument("--max_gpus", type=int, default=2,
                    help="GPUs taken by the multi-GPU checks (fewer if not so many are free)")
parser.add_argument("--max_used_memory", type=int, default=DEFAULT_MAX_USED_MEMORY_MB,
                    help="Memory in use (MiB) from which a GPU is considered busy (by other jobs)")
parser.add_argument("--biapy_folder", default="", help="BiaPy code directory to test")
args = parser.parse_args()

CANDIDATE_GPUS = [g.strip() for g in args.gpus.split(",") if g.strip()] or None
MAX_GPUS = args.max_gpus
MAX_USED_MEMORY_MB = args.max_used_memory
print(f"GPUs considered: {'all' if CANDIDATE_GPUS is None else CANDIDATE_GPUS} ; up to {MAX_GPUS} per multi-GPU "
      f"check, taking only those with no process and less than {MAX_USED_MEMORY_MB} MiB in use")

data_folder = os.path.join(os.getcwd(), args.out_folder) 
BIAPY_FOLDER = os.getcwd() if args.biapy_folder == "" else args.biapy_folder

print(f"Out folder: {data_folder}")
print(f"Running in folder: {BIAPY_FOLDER}")

BMZ_FOLDER = os.path.join(data_folder, "bmz_files")
bmz_script = os.path.join(BIAPY_FOLDER, "tests", "export_bmz_test.py")
bmz_reproducibility_script = os.path.join(BIAPY_FOLDER, "tests", "bmz_reproducibility.py")
# Fraction of the elements of a BMZ test output that may disagree with the expected ones (small numerical differences
# that do not affect the model performance)
MAX_BMZ_DISAGREEMENT = 0.15
# Printed when a check marked "warn_only" fails. Used for the BMZ reproducibility of the tests that combine percentile
# clipping with 'zero_mean_unit_variance': bioimageio.core computes the mean/std on the unclipped image while BiaPy
# uses the clipped one, so the outputs may disagree. Make those checks strict again once BMZ fixes it.
BMZ_CLIP_WARNING = (
    "  Known BMZ issue (percentile clip + zero_mean_unit_variance normalize differently in bioimageio.core): "
    "not counted as a failure until BMZ fixes it."
)
RESULTS_FOLDER = os.path.join(data_folder, "output")

if not os.path.exists(BIAPY_FOLDER):
    raise ValueError(f"BiaPy not found in: {BIAPY_FOLDER}")

def update_nested_dict(d, u):
    """
    Recursively updates a nested dictionary. 
    Allows overwriting specific YAML keys without clearing out the rest of the parent block.
    """
    for k, v in u.items():
        if isinstance(v, collections.abc.Mapping):
            d[k] = update_nested_dict(d.get(k, {}), v)
        else:
            if isinstance(v, str) and any(x for x in ["[", "]"] if x in v):
                try:
                    d[k] = ast.literal_eval(v)
                except (ValueError, SyntaxError):
                    d[k] = v
            else:
                d[k] = v
    return d


# ---------------------------------------------------------
# TEST DEFINITIONS
# ---------------------------------------------------------       
all_test_info = {}
all_test_info["Test1"] = {
    "enable": True,
    "jobname": "test1",
    "description": "2D Semantic seg. Lucchi++. Basic DA. hrnet32. Random patch sampling with probability map. "
        "IoU + Dice + accuracy metrics. Test images stacked as one volume (TEST.MODEL_2D_ON_3D, 'stacked_2d_images'). "
        "Post-proc: z-filtering. BMZ export through YAML.",
    "template_path": os.path.join(data_folder, "semantic_seg", "2d_semantic_segmentation.yaml"),
    "yaml": "test1.yaml",
    "yaml_modifications": {
        "DATA": {
            "TRAIN": {
                "PATH": os.path.join(data_folder, "semantic_seg", "fibsem_epfl_2D", "data", "train", "raw"),
                "GT_PATH": os.path.join(data_folder, "semantic_seg", "fibsem_epfl_2D", "data", "train", "label"),
                "IN_MEMORY": True,
                # One patch per image and time, centred on the mitochondria most of the times (~12 tiles per image)
                "PATCH_SAMPLING": "random",
                "PROBABILITY_MAP": True,
                "REPLICATE": 12,
            },
            "TEST": {
                "PATH": os.path.join(data_folder, "semantic_seg", "fibsem_epfl_2D", "data", "test", "raw"),
                "GT_PATH": os.path.join(data_folder, "semantic_seg", "fibsem_epfl_2D", "data", "test", "label"),
                "IN_MEMORY": False,
                "LOAD_GT": True,
            },
        },
        "AUGMENTOR": {
            "CONTRAST": True,
            "BRIGHTNESS": True
        },
        "TRAIN": {
            "ENABLE": True,
            "EPOCHS": 4,
            "PATIENCE": -1,
            "METRICS": ["iou", "dice", "accuracy"],
        },
        "MODEL": {
            "ARCHITECTURE": "hrnet32",
            "BMZ": {
                "EXPORT": {
                    "ENABLE": True,
                    "MODEL_NAME": "lucchi2Dsegmentation",
                    "DESCRIPTION": "2D mitochondria segmentation",
                    "AUTHORS": [{"name": "Daniel Franco-Barranco", "github_user": "danifranco"}],
                    'TAGS': ["mitochondria",  "electron microscopy"],
                    "CITE": [{"text": "model", "doi": "10.1109/TPAMI.2020.2983686"}, {"text": "training library", "doi": "10.1038/s41592-025-02699-y"}],
                    'DATASET_INFO': [{"name": "lucchi++", "doi": "10.5281/zenodo.17829532", "image_modality": "electron microscopy"}],
                    'MODEL_VERSION': "0.1.0"
                },  
            },
        },
        "LOSS": {   
            "TYPE": "W_CE_DICE",
        },
        "TEST": {
            "ENABLE": True,
            "AUGMENTATION": True,
            "FULL_IMG": True,
            "MODEL_2D_ON_3D": {
                "ENABLE": True,
                "INPUT": "stacked_2d_images",
            },
            "METRICS": ["iou", "dice", "accuracy"],
            "POST_PROCESSING": {
                "MEDIAN_FILTER": True,
                "MEDIAN_FILTER_AXIS": ["z"],
                "MEDIAN_FILTER_SIZE": [5]
            },
        },
    },
    "internal_checks": [
        {"type": "regular", "pattern": "Test Foreground IoU (merge patches)", "gt": True, "value": 0.7},
        {"type": "regular", "pattern": "Test Foreground Dice (merge patches)", "gt": True, "value": 0.8},
        # ~0.94 predicting only background
        {"type": "regular", "pattern": "Test Accuracy (merge patches)", "gt": True, "value": 0.97},
        {"type": "regular", "pattern": "Test Foreground IoU (merge patches - post-processing)", "gt": True, "value": 0.7},
        {"type": "file", "path": os.path.join("results", "test1_1", "as_3d_stack_post_processing", "3D_stack.tif")},
        {"type": "BMZ", "pattern": "Package path:", "bmz_package_name":  "lucchi2Dsegmentation.zip"},
        {"type": "BMZ_weight_agreement", "pattern": "weights.pytorch_state_dict", "value": "✔️"},     
    ],
}


def inference_variant(parent, jobname, description, yaml_modifications, internal_checks, trained=True):
    """
    Inference-only test that reuses the config generated for test ``parent`` (so it must run after it) and, if
    ``trained``, the model that test trained.
    """
    p = all_test_info[parent]
    base = {"TRAIN": {"ENABLE": False}, "MODEL": {"BMZ": {"EXPORT": {"ENABLE": False}}}}
    if trained:
        base["MODEL"]["LOAD_CHECKPOINT"] = True
        base["PATHS"] = {
            "CHECKPOINT_FILE": os.path.join(RESULTS_FOLDER, p["jobname"], "checkpoints", f"{p['jobname']}_1-checkpoint-best.pth")
        }
    return {
        "enable": p.get("enable", True),
        "jobname": jobname,
        "description": description,
        "template_path": os.path.join(data_folder, p["yaml"]),
        "yaml": f"{jobname}.yaml",
        "multigpu": p.get("multigpu", True),
        "yaml_modifications": update_nested_dict(base, yaml_modifications),
        "internal_checks": internal_checks,
    }


# Thresholds of the MODEL_2D_ON_3D variants (Test1b, Test3b, Test34b) not measured yet: set to catch a broken pipeline
all_test_info["Test1b"] = inference_variant(
    "Test1",
    "test1b",
    "2D Semantic seg. Test1's model on the Lucchi++ 3D test volume (TEST.MODEL_2D_ON_3D, 'volumes'): xy, xz and yz "
    "planes averaged. Post-proc: z-filtering.",
    {
        "DATA": {
            "TEST": {
                "PATH": os.path.join(data_folder, "semantic_seg", "fibsem_epfl_3D", "data", "test", "raw"),
                "GT_PATH": os.path.join(data_folder, "semantic_seg", "fibsem_epfl_3D", "data", "test", "label"),
            },
        },
        "TEST": {
            "AUGMENTATION": False,
            "MODEL_2D_ON_3D": {
                "INPUT": "volumes",
                "PLANES": ["xy", "xz", "yz"],
            },
        },
    },
    [
        {"type": "regular", "pattern": "Test Foreground IoU (merge patches)", "gt": True, "value": 0.6},
        {"type": "regular", "pattern": "Test Foreground IoU (merge patches - post-processing)", "gt": True, "value": 0.6},
    ],
)

all_test_info["Test2"] = {
    "enable": True,
    "jobname": "test2",
    "description": "3D Semantic seg. Lucchi++. stunet (pretrained, deep supervision). Basic DA.",
    "template_path": os.path.join(data_folder, "semantic_seg", "3d_semantic_segmentation.yaml"),
    "yaml": "test2.yaml",
    "yaml_modifications": {
        "AUGMENTOR": {
            "CONTRAST": True,
            "BRIGHTNESS": True
        },
        "DATA": {
            "TRAIN": {
                "PATH": os.path.join(data_folder, "semantic_seg", "fibsem_epfl_3D", "data", "train", "raw"),
                "GT_PATH": os.path.join(data_folder, "semantic_seg", "fibsem_epfl_3D", "data", "train", "label"),
                "IN_MEMORY": True,
            },
            "TEST": {
                "PATH": os.path.join(data_folder, "semantic_seg", "fibsem_epfl_3D", "data", "test", "raw"),
                "GT_PATH": os.path.join(data_folder, "semantic_seg", "fibsem_epfl_3D", "data", "test", "label"),
                "IN_MEMORY": False,
                "LOAD_GT": True,
            },
        },
        "TRAIN": {
            "ENABLE": True,
            "EPOCHS": 5,
            "PATIENCE": -1,
        },
        "MODEL": {
            "ARCHITECTURE": "stunet",
            "STUNET": {
                "VARIANT": "base",
                "PRETRAINED": True,
                "DEEP_SUPERVISION": True,
            },
        },
        "TEST": {
            "ENABLE": True,
            "REDUCE_MEMORY": True,
        }
    },
    "bmz_by_command": True,
    "bmz_package": "lucchi3Dsegmentation.zip",
    "internal_checks": [
        {"type": "regular", "pattern": "Test Foreground IoU (merge patches)", "gt": True, "value": 0.50},
        {"type": "BMZ", "pattern": "Package path:", "bmz_package_name":  "lucchi3Dsegmentation.zip"},
        {"type": "BMZ_weight_agreement", "pattern": "weights.pytorch_state_dict", "value": "✔️"},    
    ]
}

all_test_info["Test3"] = {
    "enable": True,
    "jobname": "test3",
    "description": "2D Instance seg. Stardist 2D data. Basic DA. BC (auto). resunet++. "
        "Post-proc: Clear border + remove instances by properties.",
    "template_path": os.path.join(data_folder, "instance_seg", "2d_instance_segmentation.yaml"),
    "yaml": "test3.yaml",
    "yaml_modifications": {
        "PROBLEM": {
            "TYPE": "INSTANCE_SEG",
            "INSTANCE_SEG": {
                "DATA_CHANNELS": "BC",
                "DATA_MW_TH_TYPE": "auto",
                "DATA_CHANNEL_WEIGHTS": "(0.5, 1)",
                "WATERSHED": {
                    "DATA_REMOVE_BEFORE_MW": True,
                    "DATA_REMOVE_SMALL_OBJ_BEFORE": 10,
                },
            },  
        },      
        "DATA": {
            "TRAIN": {
                "PATH": os.path.join(data_folder, "instance_seg", "Stardist_v2_2D", "data", "train", "raw"),
                "GT_PATH": os.path.join(data_folder, "instance_seg", "Stardist_v2_2D", "data", "train", "label"),
                "IN_MEMORY": True,
            },
            "TEST": {
                "PATH": os.path.join(data_folder, "instance_seg", "Stardist_v2_2D", "data", "test", "raw"),
                "GT_PATH": os.path.join(data_folder, "instance_seg", "Stardist_v2_2D", "data", "test", "label"),
                "IN_MEMORY": False,
                "LOAD_GT": True,
            },
        },
        "TRAIN": {
            "ENABLE": True,
            "EPOCHS": 20,
            "PATIENCE": -1,
        },
        "AUGMENTOR": {
            "CONTRAST": True,
            "BRIGHTNESS": True
        },
        "MODEL": {
            "ARCHITECTURE": "resunet++",
        },
        "TEST": {
            "ENABLE": True,
            "FULL_IMG": False,
            "POST_PROCESSING": {
                "CLEAR_BORDER": True, 
                "MEASURE_PROPERTIES": {
                    "ENABLE": True,
                    "REMOVE_BY_PROPERTIES": {
                        "ENABLE": True,
                        "PROPS": [['circularity', 'area']],
                        "VALUES": [[0.2, 100]],
                        "SIGNS": [['lt', 'lt']]
                    }
                }
            },
        },        
    },
    "bmz_by_command": True,
    "bmz_package": "stardist2D_instance_segmentation.zip",
    "internal_checks": [
        {"type": "regular", "pattern": "Test IoU (F channel) (merge patches):", "gt": True, "value": 0.4},
        {"type": "DatasetMatching", "pattern": "DatasetMatching(criterion='iou', thresh=0.3,", "nApparition": 1, "metric": "f1", "gt": True, "value": 0.8},
        {"type": "DatasetMatching", "pattern": "DatasetMatching(criterion='iou', thresh=0.3,", "nApparition": 2, "metric": "f1", "gt": True, "value": 0.7},
        {"type": "BMZ", "pattern": "Package path:", "bmz_package_name":  "stardist2D_instance_segmentation.zip"},
        {"type": "BMZ_weight_agreement", "pattern": "weights.pytorch_state_dict", "value": "✔️"},  
    ]
}

all_test_info["Test3b"] = inference_variant(
    "Test3",
    "test3b",
    "2D Instance seg. Test3's model on the demo 3D test volumes (TEST.MODEL_2D_ON_3D, 'volumes'): xy planes, "
    "instances created per slice and stitched in z. Post-proc: Clear border + remove instances by properties.",
    {
        "DATA": {
            "TEST": {
                "PATH": os.path.join(data_folder, "instance_seg", "demo3D_3D", "data", "test", "raw"),
                "GT_PATH": os.path.join(data_folder, "instance_seg", "demo3D_3D", "data", "test", "label"),
            },
        },
        "TEST": {
            "MODEL_2D_ON_3D": {
                "ENABLE": True,
                "INPUT": "volumes",
                "DECODE": "per_slice",
            },
        },
    },
    [
        {"type": "regular", "pattern": "Test IoU (F channel) (merge patches):", "gt": True, "value": 0.35},
        {"type": "DatasetMatching", "pattern": "DatasetMatching(criterion='iou', thresh=0.3,", "nApparition": 1, "metric": "f1", "gt": True, "value": 0.03},
    ],
)

all_test_info["Test4"] = {
    "enable": True,
    "jobname": "test4",
    "description": "3D Instance seg. Demo 3D data. Basic DA. BCD (manual). resunet. Watershed multiple options. Post-proc: Clear border",
    "template_path": os.path.join(data_folder, "instance_seg", "3d_instance_segmentation.yaml"),
    "yaml": "test4.yaml",
    "yaml_modifications": {
        "PROBLEM": {
            "TYPE": "INSTANCE_SEG",
            "INSTANCE_SEG": {
                "DATA_CHANNELS": "BCD",
                "DATA_MW_TH_TYPE": "manual",
                "DATA_CHANNEL_WEIGHTS": "(0.5, 1, 1)",
                "DATA_MW_TH_BINARY_MASK": 0.4,
                "DATA_MW_TH_CONTOUR": 0.25, 
                "DATA_MW_TH_DISTANCE": 0.5,
                "DATA_REMOVE_SMALL_OBJ_BEFORE": 20,
                "DATA_REMOVE_BEFORE_MW": True,
                "SEED_MORPH_SEQUENCE": ['erode','dilate'],
                "SEED_MORPH_RADIUS": [2,2],
                "FORE_EROSION_RADIUS": 4,
                "FORE_DILATION_RADIUS": 4,
                "DATA_CHECK_MW": True,
                "WATERSHED_BY_2D_SLICES": True
            }
        },
        "AUGMENTOR": {
            "ELASTIC": True
        },
        "DATA": {
            "TRAIN": {
                "PATH": os.path.join(data_folder, "instance_seg", "demo3D_3D", "data", "train", "raw"),
                "GT_PATH": os.path.join(data_folder, "instance_seg", "demo3D_3D", "data", "train", "label"),
                "IN_MEMORY": True,
            },
            "TEST": {
                "PATH": os.path.join(data_folder, "instance_seg", "demo3D_3D", "data", "test", "raw"),
                "GT_PATH": os.path.join(data_folder, "instance_seg", "demo3D_3D", "data", "test", "label"),
                "IN_MEMORY": False,
                "LOAD_GT": True
            }
        },
        "TRAIN": {
            "ENABLE": True,
            "EPOCHS": 20,
            "PATIENCE": -1,
        },
        "MODEL": {
            "ARCHITECTURE": "resunet++",
        },
        "TEST": {
            "ENABLE": True,
            "FULL_IMG": False,
            "POST_PROCESSING": {
                "CLEAR_BORDER": True
            }
        },
    },
    "bmz_by_command": True,
    "bmz_package": "demo3D_instance_segmentation.zip",
    "internal_checks": [
        {"type": "DatasetMatching", "pattern": "DatasetMatching(criterion='iou', thresh=0.3,", "nApparition": 1, "metric": "f1",
            "gt": True, "value": 0.7},
        {"type": "DatasetMatching", "pattern": "DatasetMatching(criterion='iou', thresh=0.3,", "nApparition": 2, "metric": "f1",
            "gt": True, "value": 0.7}, # Post-processing
        {"type": "BMZ", "pattern": "Package path:", "bmz_package_name":  "demo3D_instance_segmentation.zip"},
        {"type": "BMZ_weight_agreement", "pattern": "weights.pytorch_state_dict", "value": "✔️"},  
    ]
}

all_test_info["Test5"] = {
    "enable": True,
    "jobname": "test5",
    "description": "3D Instance seg. Cyst data. Basic DA. BCM (auto). resunet. Foreground oversampling (nnU-Net). "
        "Post-proc: Clear border + Voronoi + remove by props",
    "template_path": os.path.join(data_folder, "instance_seg", "3d_instance_segmentation.yaml"),
    "yaml": "test5.yaml",
    "yaml_modifications": {
        'PROBLEM': {
            'INSTANCE_SEG': {
                'DATA_CHANNELS': 'BCM',
                'DATA_MW_TH_TYPE': "auto",
                'DATA_REMOVE_SMALL_OBJ_BEFORE': 10,
                'DATA_REMOVE_BEFORE_MW': True,
                'SEED_MORPH_SEQUENCE': ['erode','dilate'],
                'SEED_MORPH_RADIUS': [2,2],
                'FORE_EROSION_RADIUS': 4,
                'FORE_DILATION_RADIUS': 4,
            },
        },
        "DATA": {
            'REFLECT_TO_COMPLETE_SHAPE': True,
            'PATCH_SIZE': "(80, 80, 80, 1)",
            "TRAIN": {
                "PATH": os.path.join(data_folder, "instance_seg", "CartoCell", "CartoCell", "train_M2", "x"),
                "GT_PATH": os.path.join(data_folder, "instance_seg", "CartoCell", "CartoCell", "train_M2", "y"),
                "IN_MEMORY": True,
                "PATCH_SAMPLING": "foreground_oversampling",
                "REPLICATE": 2,
            },
            "VAL": {
                "PATH": os.path.join(data_folder, "instance_seg", "CartoCell", "CartoCell", "validation", "x"),
                "GT_PATH": os.path.join(data_folder, "instance_seg", "CartoCell", "CartoCell", "validation", "y"),
                "IN_MEMORY": True,
                "FROM_TRAIN": False
            },
            "TEST": {
                "PATH": os.path.join(data_folder, "instance_seg", "CartoCell", "CartoCell", "validation", "x"),
                "GT_PATH": os.path.join(data_folder, "instance_seg", "CartoCell", "CartoCell", "validation", "y"),
                "IN_MEMORY": False,
                "LOAD_GT": True
            },
        },
        "TRAIN": {
            "ENABLE": True,
            "EPOCHS": 3,
            "PATIENCE": -1,
        },
        "MODEL": {
            "ARCHITECTURE": "resunet",
        },
        "TEST": {
            "ENABLE": True,
            "FULL_IMG": False,
            "POST_PROCESSING": {
                "CLEAR_BORDER": True,
                "VORONOI_ON_MASK": True,
                "MEASURE_PROPERTIES": {
                    "ENABLE": True,
                    "REMOVE_BY_PROPERTIES": {
                        "ENABLE": True,
                        "PROPS": [['sphericity'], ['area']],
                        "VALUES": [[0.2], [100]],
                        "SIGNS": [['lt'], ['lt']]
                    }
                }
            }
        },    
    },
    "internal_checks": [
        # 0.98 and 0.94 measured
        {"type": "DatasetMatching", "pattern": "DatasetMatching(criterion='iou', thresh=0.3,", "nApparition": 1, "metric": "f1",
            "gt": True, "value": 0.85},
        {"type": "DatasetMatching", "pattern": "DatasetMatching(criterion='iou', thresh=0.3,", "nApparition": 2, "metric": "f1",
            "gt": True, "value": 0.8}, # Post-processing
    ]
}

all_test_info["Test6"] = {
    "enable": True,
    "jobname": "test6",
    "description": "2D Detection. Stardist v2 2D data. zero_mean_unit_variance norm, percentile clip. Basic DA. Export model to BMZ. "
        "multiresunet. Post-proc: remove close points + det watershed",
    "template_path": os.path.join(data_folder, "detection", "2d_detection.yaml"),
    "yaml": "test6.yaml",
    "yaml_modifications": {
        "PROBLEM": {
            "TYPE": "DETECTION",
            "DETECTION": {
                "CENTRAL_POINT_DILATION": [3],
                "CHECK_POINTS_CREATED": False,
                "DATA_CHECK_MW": True
            },
        },
        "DATA": {
            "NORMALIZATION": {
                "PERC_CLIP": {
                    "ENABLE": True,
                    "LOWER_PERC": 0.1,
                    "UPPER_PERC": 99.8
                },
                "TYPE": "zero_mean_unit_variance"
            },
            "TRAIN": {
                "PATH": os.path.join(data_folder, "detection", "Stardist_v2_detection", "data", "train", "raw"),
                "GT_PATH": os.path.join(data_folder, "detection", "Stardist_v2_detection", "data", "train", "label"),
                "IN_MEMORY": True,
            },
            "TEST": {
                "PATH": os.path.join(data_folder, "detection", "Stardist_v2_detection", "data", "test", "raw"),
                "GT_PATH": os.path.join(data_folder, "detection", "Stardist_v2_detection", "data", "test", "label"),
                "IN_MEMORY": False,
                "LOAD_GT": True,
            },
        },
        "TRAIN": {
            "ENABLE": True,
            "EPOCHS": 20,
            "PATIENCE": -1,
        },
        "MODEL": {
            "ARCHITECTURE": "multiresunet",
            "LOAD_CHECKPOINT": False,
        },
        "TEST": {
            "ENABLE": True,
            "FULL_IMG": False,
            "DET_POINT_CREATION_FUNCTION": "peak_local_max",
            "DET_PEAK_LOCAL_MAX_MIN_DISTANCE": 1,
            "DET_MIN_TH_TO_BE_PEAK": 0.7,
            "POST_PROCESSING": {
                "REMOVE_CLOSE_POINTS": True,
                "REMOVE_CLOSE_POINTS_RADIUS": 5,
                "DET_WATERSHED": True,
                "DET_WATERSHED_FIRST_DILATION": [2,2],
                "MEASURE_PROPERTIES": {
                    "ENABLE": True,
                    "REMOVE_BY_PROPERTIES": {
                        "ENABLE": True,
                        "PROPS": [['circularity']],
                        "VALUES": [[0.4]],
                        "SIGNS": [['lt']]
                    }
                }
            }
        },
    },
    "bmz_by_command": True,
    "bmz_package": "biapy_model.zip",
    "internal_checks": [
        {"type": "regular", "pattern": "Test Foreground IoU (merge patches):", "gt": True, "value": 0.35},
        {"type": "regular", "pattern": "Test F1 (merge patches)", "gt": True, "value": 0.85},
        {"type": "BMZ", "pattern": "Package path:", "bmz_package_name":  "biapy_model.zip"},
        {"type": "BMZ_weight_agreement", "pattern": "weights.pytorch_state_dict", "value": "✔️",
            "warn_only": True},  # percentile clip + zero_mean_unit_variance: see BMZ_CLIP_WARNING
    ]
}

all_test_info["Test8"] = {
    "enable": True,
    "jobname": "test8",
    "description": "3D Detection. NucMM-Z 3D data. zero_mean_unit_variance norm, percentile clip. Basic DA. "
        "unetr. Post-proc: remove close points + det watershed",
    "template_path": os.path.join(data_folder, "detection", "3d_detection.yaml"),
    "yaml": "test8.yaml",
    "yaml_modifications": {
        "PROBLEM": {
            "DETECTION": {
                "CENTRAL_POINT_DILATION": [3],
                "CHECK_POINTS_CREATED": False,
                "DATA_CHECK_MW": True
            },
        },
       "DATA": {
            "NORMALIZATION": {
                "PERC_CLIP": {
                    "ENABLE": True,
                    "LOWER_PERC": 0.1,
                    "UPPER_PERC": 99.8
                },
                "TYPE": "zero_mean_unit_variance"
            },
            "TRAIN": {
                "PATH": os.path.join(data_folder, "detection", "NucMM-Z_training", "data", "train", "raw"),
                "GT_PATH": os.path.join(data_folder, "detection", "NucMM-Z_training", "data", "train", "label"),
                "IN_MEMORY": True,
            },
            "TEST": {
                "PATH": os.path.join(data_folder, "detection", "NucMM-Z_training", "data", "test", "raw"),
                "GT_PATH": os.path.join(data_folder, "detection", "NucMM-Z_training", "data", "test", "label"),
                "IN_MEMORY": False,
                "LOAD_GT": True,
            },
        },
        "TRAIN": {
            "ENABLE": True,
            "EPOCHS": 20,
            "PATIENCE": -1,
        },
        "MODEL": {
            "ARCHITECTURE": "unetr",
            "LOAD_CHECKPOINT": False,
        },
        "TEST": {
            "ENABLE": True,
            "FULL_IMG": False,
            "DET_POINT_CREATION_FUNCTION": "blob_log",
            "DET_PEAK_LOCAL_MAX_MIN_DISTANCE": 1,
            "DET_MIN_TH_TO_BE_PEAK": 0.7,
            "DET_TOLERANCE": 8,
            "POST_PROCESSING": {
                "REMOVE_CLOSE_POINTS": True,
                "REMOVE_CLOSE_POINTS_RADIUS": 3,
                "DET_WATERSHED": True,
                "DET_WATERSHED_FIRST_DILATION": [2,2,1],
                "MEASURE_PROPERTIES": {
                    "ENABLE": True,
                    "REMOVE_BY_PROPERTIES": {
                        "ENABLE": True,
                        "PROPS": [['sphericity']],
                        "VALUES": [[0.5]],
                        "SIGNS": [['lt']]
                    }
                }
            }
        },
    },
    "bmz_by_command": True,
    "bmz_package": "NucMM-Z_3D_detection.zip",
    "internal_checks": [
        {"type": "regular", "pattern": "Test F1 (merge patches)", "gt": True, "value": 0.2},
        {"type": "BMZ", "pattern": "Package path:", "bmz_package_name":  "NucMM-Z_3D_detection.zip"},
        {"type": "BMZ_weight_agreement", "pattern": "weights.pytorch_state_dict", "value": "✔️",
            "warn_only": True},  # percentile clip + zero_mean_unit_variance: see BMZ_CLIP_WARNING
    ]
}

all_test_info["Test9"] = {
    "enable": True,
    "jobname": "test9",
    "description": "3D Detection. Zarr 3D data (Brainglobe). zero_mean_unit_variance norm, percentile norm, per image. "
        "filter samples: foreground + mean. warmupcosine. Basic DA. resunet. test by chunks: Zarr. Post-proc: remove close points",
    "template_path": os.path.join(data_folder, "detection", "3d_detection.yaml"),
    "yaml": "test9.yaml",
    "yaml_modifications": {
        "PROBLEM": {
            "DETECTION": {
                "CENTRAL_POINT_DILATION": [2],
                "CHECK_POINTS_CREATED": False,
            },
        },
       "DATA": {
            "PATCH_SIZE": "(8, 128, 128, 2)",
            "NORMALIZATION": {
                "TYPE": "zero_mean_unit_variance",
                "PERC_CLIP": {
                    "ENABLE": True,
                    "LOWER_PERC": 0.1,
                    "UPPER_PERC": 99.8
                }
            },
            "TRAIN": {
                "INPUT_IMG_AXES_ORDER": 'ZYXC',
                "FILTER_SAMPLES": {
                    "ENABLE": True,
                    "PROPS": [['foreground'], ["mean"]],
                    "VALUES": [[1.0e-22], [0.1]],
                    "SIGNS": [["lt"], ["lt"]]
                },
                "PATH": os.path.join(data_folder, "detection", "brainglobe_small_data", "data", "3D_ch2ch4_Zarr"),
                "GT_PATH": os.path.join(data_folder, "detection", "brainglobe_small_data", "data", "y"),   
                "IN_MEMORY": True,
            },
            "VAL": {
                "SPLIT_TRAIN": 0.1
            },
            "TEST": {
                "PATH": os.path.join(data_folder, "detection", "brainglobe_small_data", "data", "3D_ch2ch4_Zarr"),
                "GT_PATH": os.path.join(data_folder, "detection", "brainglobe_small_data", "data", "y"),    
                "IN_MEMORY": False,
                "LOAD_GT": True,
                "PADDING": "(1,18,18)"  
            },
        },
        "TRAIN": {
            "ENABLE": True,
            "EPOCHS": 100,
            "BATCH_SIZE": 2,
            "PATIENCE": 40,
            "LR": 0.0001,
            "LR_SCHEDULER": {
                "NAME": 'warmupcosine',
                "MIN_LR": 5.E-5,
                "WARMUP_COSINE_DECAY_EPOCHS": 5
            },
        },
        "MODEL": { 
            "ARCHITECTURE": "hrnet18",
            "HRNET": {
                "Z_DOWN": False
            },
            "LOAD_CHECKPOINT": False,
        },
        "LOSS": {
            "CLASS_REBALANCE": True
        },
        "AUGMENTOR": {
            "RANDOM_ROT": True,
            "AFFINE_MODE": 'reflect',
            "ZFLIP": True
        },
        "TEST": {
            "ENABLE": True,
            "FULL_IMG": False,
            "DET_MIN_TH_TO_BE_PEAK": 0.2,
            "DET_TOLERANCE": 8,
            "VERBOSE": True,
            "BY_CHUNKS": {
                "ENABLE": True,
                "FORMAT": "Zarr",
                "SAVE_OUT_TIF": True,
                "INPUT_IMG_AXES_ORDER": 'ZYXC',
                "WORKFLOW_PROCESS": {
                    "ENABLE": True,
                    "TYPE": "chunk_by_chunk"
                }
            },
            "POST_PROCESSING": {
                "REMOVE_CLOSE_POINTS": True,
                "REMOVE_CLOSE_POINTS_RADIUS": 3,
            },
        },
    },
    "internal_checks": [
        {"type": "regular", "pattern": "Test F1 (merge patches)", "gt": True, "value": 0.10},
    ]
}

all_test_info["Test10"] = {
    "enable": True,
    "jobname": "test10",
    "description": "2D Denoising. LongBeach data (N2V RGB data). zero_mean_unit_variance norm. Basic DA.",
    "template_path": os.path.join(data_folder, "denoising", "2d_denoising.yaml"),
    "yaml": "test10.yaml",
    "yaml_modifications": {
        "PROBLEM": {
            "DENOISING": {
                "N2V_STRUCTMASK": True,
            },
        },
        "DATA": {
            "PATCH_SIZE": "(64, 64, 3)",
            "NORMALIZATION": {
                "TYPE": "zero_mean_unit_variance"
            },
            "TRAIN": {
                "PATH": os.path.join(data_folder, "denoising", "Noise2Void_RGB", "Noise2Void_RGB"),
                "IN_MEMORY": False,
            },
            "TEST": {
                "PATH": os.path.join(data_folder, "denoising", "Noise2Void_RGB", "Noise2Void_RGB"),
                "IN_MEMORY": False,
            },
        },
        "TRAIN": {
            "ENABLE": True,
            "EPOCHS": 10,
            "PATIENCE": -1,
        },
        "MODEL": {
            "ARCHITECTURE": "unet",
            "LOAD_CHECKPOINT": False,
        },
        "TEST": {
            "ENABLE": True,
            "FULL_IMG": False,
        },
    }, 
    "bmz_by_command": True,
    "bmz_package": "long_beach_denoising.zip",
    "internal_checks": [
        {"type": "regular", "pattern": "Validation MSE:", "gt": False, "value": 0.9},
        {"type": "BMZ", "pattern": "Package path:", "bmz_package_name":  "long_beach_denoising.zip"},
        {"type": "BMZ_weight_agreement", "pattern": "weights.pytorch_state_dict", "value": "✔️"}, 
    ]
}

all_test_info["Test11"] = {
    "enable": True,
    "jobname": "test11",
    "description": "3D Denoising. Flywing 3D data. zero_mean_unit_variance norm. Basic DA. "
        "resunet. Post-proc: remove close points + det watershed",
    "template_path": os.path.join(data_folder, "denoising", "3d_denoising.yaml"),
    "yaml": "test11.yaml",
    "yaml_modifications": {
        "PROBLEM": {
            "DENOISING": {
                "N2V_STRUCTMASK": True,
            },
        },
        "DATA": {
            "NORMALIZATION": {
                "TYPE": "zero_mean_unit_variance"
            },
            "TRAIN": {
                "PATH": os.path.join(data_folder, "denoising", "flywing3D", "data", "train"),
                "IN_MEMORY": True,
            },
            "TEST": {
                "PATH": os.path.join(data_folder, "denoising", "flywing3D", "data", "test"),
                "IN_MEMORY": True,
            },
        },
        "TRAIN": {
            "ENABLE": True,
            "EPOCHS": 10,
            "PATIENCE": -1,
        },
        "MODEL": {
            "ARCHITECTURE": "unet",
            "FEATURE_MAPS": [16, 32, 64, 128, 256],
            "LOAD_CHECKPOINT": False,
        },
        "TEST": {
            "ENABLE": True,
            "FULL_IMG": False,
        },
    },
    "bmz_by_command": True,
    "bmz_package": "flywing3D.zip",
    "internal_checks": [
        {"type": "regular", "pattern": "Validation MSE:", "gt": False, "value": 0.9},
        {"type": "BMZ", "pattern": "Package path:", "bmz_package_name":  "flywing3D.zip"},
        {"type": "BMZ_weight_agreement", "pattern": "weights.pytorch_state_dict", "value": "✔️"},    
    ]
}

all_test_info["Test12"] = {
    "enable": True,
    "jobname": "test12",
    "description": "2D super-resolution. SR 2D data. Cross-val. Basic DA. DFCAN",
    "template_path": os.path.join(data_folder, "sr", "2d_super_resolution.yaml"),
    "yaml": "test12.yaml",
    "yaml_modifications": {
        "DATA": {
            "TRAIN": {
                "PATH": os.path.join(data_folder, "sr", "sr_data_2D", "data", "train", "LR"),
                "GT_PATH": os.path.join(data_folder, "sr", "sr_data_2D", "data", "train", "HR"),
                "IN_MEMORY": True,
                "FILTER_SAMPLES": {
                    "ENABLE": True,
                    "PROPS": [['mean']],
                    "VALUES": [[10000]],
                    "SIGNS": [["lt"]]
                }
            },
            "VAL": {
                "CROSS_VAL": True,
                "CROSS_VAL_NFOLD": 5,
                "CROSS_VAL_FOLD": 2
            },
            "TEST": {
                "PATH": os.path.join(data_folder, "sr", "sr_data_2D", "data", "test", "LR"),
                "GT_PATH": os.path.join(data_folder, "sr", "sr_data_2D", "data", "test", "HR"),
                "IN_MEMORY": False,
                "USE_VAL_AS_TEST": True
            },
        },
        "TRAIN": {
            "ENABLE": True,
            "EPOCHS": 20,
            "PATIENCE": -1,
        },
        "MODEL": {
            "ARCHITECTURE": "dfcan",
            "LOAD_CHECKPOINT": False,
        },
        "TEST": {
            "ENABLE": True,
            "FULL_IMG": False,
        },
    },
    "bmz_by_command": True,
    "bmz_package": "biapy_model.zip",
    "internal_checks": [
        {"type": "regular", "pattern": "Validation PSNR:", "gt": True, "value": 22.0},
        {"type": "regular", "pattern": "Test PSNR (merge patches)", "gt": True, "value": 23.0},
        {"type": "BMZ", "pattern": "Package path:", "bmz_package_name":  "biapy_model.zip"},
        {"type": "BMZ_weight_agreement", "pattern": "weights.pytorch_state_dict", "value": "✔️"},
    ]
}

all_test_info["Test13"] = {
    "enable": True,
    "jobname": "test13",
    "description": "3D super-resolution. SR 3D data. Cross-val. Basic DA. resunet. one-cycle",
    "template_path": os.path.join(data_folder, "sr", "3d_super_resolution.yaml"),
    "yaml": "test13.yaml",
    "yaml_modifications": {
        "PROBLEM": {
            "SUPER_RESOLUTION": {
                "UPSCALING": "(1,1,1)"
            }
        },
        "DATA": {
            "PATCH_SIZE": "(6,128,128,1)",
            "TRAIN": {
                "PATH": os.path.join(data_folder, "sr", "sr_data_3D", "data", "train", "LR"),
                "GT_PATH": os.path.join(data_folder, "sr", "sr_data_3D", "data", "train", "HR"),
                "IN_MEMORY": True,
            },
            "VAL": {
                "CROSS_VAL": True,
                "CROSS_VAL_NFOLD": 5,
                "CROSS_VAL_FOLD": 4
            },
            "TEST": {
                "PATH": os.path.join(data_folder, "sr", "sr_data_3D", "data", "test", "LR"),
                "GT_PATH": os.path.join(data_folder, "sr", "sr_data_3D", "data", "test", "HR"),
                "IN_MEMORY": False,
                "USE_VAL_AS_TEST": True
            },
        },
        "TRAIN": {
            "ENABLE": True,
            "EPOCHS": 20,
            "PATIENCE": -1,
            "LR_SCHEDULER": {
                "NAME": 'onecycle'
            },
            "LR": 0.001,
            "BATCH_SIZE": 16
        },
        "MODEL": {
            "ARCHITECTURE": "resunet",
            "Z_DOWN": [1,1],
            "LOAD_CHECKPOINT": False,
            "UNET_SR_UPSAMPLE_POSITION": "post",
            "FEATURE_MAPS": [32, 64, 128]    
        },
        "TEST": {
            "ENABLE": True,
            "FULL_IMG": False,
        },
    },
    "bmz_by_command": True,
    "bmz_package": "biapy_model.zip",
    "internal_checks": [
        {"type": "regular", "pattern": "Validation PSNR:", "gt": True, "value": 20.0},
        {"type": "regular", "pattern": "Test PSNR (merge patches)", "gt": True, "value": 20.0},
        {"type": "BMZ", "pattern": "Package path:", "bmz_package_name":  "biapy_model.zip"},
        {"type": "BMZ_weight_agreement", "pattern": "weights.pytorch_state_dict", "value": "✔️"},
    ]
}

all_test_info["Test14"] = {
    "enable": True,
    "jobname": "test14",
    "description": "2D self-supervision. Lucchi data. Cross-val. Basic DA. rcan. Export BMZ model.",
    "template_path": os.path.join(data_folder, "ssl", "2d_self_supervision.yaml"),
    "yaml": "test14.yaml",
    "yaml_modifications": {
        "DATA": {
            "NORMALIZATION": {
                "TYPE": "div",
            },
            "PATCH_SIZE": "(256,256,1)",
            "TRAIN": {
                "PATH": os.path.join(data_folder, "ssl", "fibsem_epfl_2D", "data", "train", "raw"),
                "IN_MEMORY": True,
            },
            "VAL": {
                "CROSS_VAL": True,
                "CROSS_VAL_NFOLD": 5,
                "CROSS_VAL_FOLD": 1
            },
            "TEST": {
                "PATH": os.path.join(data_folder, "ssl", "fibsem_epfl_2D", "data", "test", "raw"),
                "IN_MEMORY": False,
                "USE_VAL_AS_TEST": True,
                "LOAD_GT": True
            },
        },
        "TRAIN": {
            "ENABLE": True,
            "EPOCHS": 1,
            "PATIENCE": 1,
            "BATCH_SIZE": 2
        },
        "MODEL": {
            "ARCHITECTURE": "rcan",
            "LOAD_CHECKPOINT": True,
            "SKIP_UNMATCHED_LAYERS": True,
            "ITEMS_TO_LOAD_FROM_CHECKPOINT": ['weights', 'norm'],
        },
        "TEST": {
            "ENABLE": True,
        },
        "PATHS": {
            "CHECKPOINT_FILE": os.path.join(data_folder, "ssl", "test14_checkpoint", "test14_checkpoint.pth")
        }
    },
    "bmz_by_command": True,
    "bmz_package": "biapy_model.zip",
    "internal_checks": [
        {"type": "regular", "pattern": "Validation PSNR:", "gt": True, "value": 19.0},
        {"type": "regular", "pattern": "Test PSNR (merge patches):", "gt": True, "value": 22.0},
        {"type": "BMZ", "pattern": "Package path:", "bmz_package_name":  "biapy_model.zip"},
        {"type": "BMZ_weight_agreement", "pattern": "weights.pytorch_state_dict", "value": "✔️"},
    ]
}

all_test_info["Test15"] = {
    "enable": True,
    "jobname": "test15",
    "description": "2D self-supervision. Lucchi data. Cross-val. Basic DA. mae, masking: random",
    "template_path": os.path.join(data_folder, "ssl", "2d_self_supervision.yaml"),
    "yaml": "test15.yaml",
    "yaml_modifications": {
        "PROBLEM": {
            "SELF_SUPERVISED": {
                "PRETEXT_TASK": "masking",
            }
        },
        "DATA": {
            "PATCH_SIZE": "(128,128,1)",
            "TRAIN": {
                "PATH": os.path.join(data_folder, "ssl", "fibsem_epfl_2D", "data", "train", "raw"),
                "IN_MEMORY": True,
            },
            "VAL": {
                "CROSS_VAL": True,
                "CROSS_VAL_NFOLD": 5,
                "CROSS_VAL_FOLD": 1
            },
            "TEST": {
                "IN_MEMORY": False,
                "USE_VAL_AS_TEST": True,
                "LOAD_GT": True
            },
        },
        "TRAIN": {
            "ENABLE": True,
            "EPOCHS": 20,
            "PATIENCE": -1,
        },
        "MODEL": {
            "ARCHITECTURE": "mae",
            "MAE_MASK_TYPE": "random",
            "LOAD_CHECKPOINT": False,
        },
        "TEST": {
            "ENABLE": True,
        },
    },
    "bmz_by_command": True,
    "bmz_package": "biapy_model.zip",
    "internal_checks": [
        {"type": "regular", "pattern": "Validation PSNR:", "gt": True, "value": 12},
        {"type": "BMZ", "pattern": "Package path:", "bmz_package_name":  "biapy_model.zip"},
        {"type": "BMZ_weight_agreement", "pattern": "weights.pytorch_state_dict", "value": "✔️"},
    ]
}

all_test_info["Test16"] = {
    "enable": True,
    "jobname": "test16",
    "description": "2D self-supervision. Lucchi data. Cross-val. Basic DA. mae, masking: grid",
    "template_path": os.path.join(data_folder, "ssl", "2d_self_supervision.yaml"),
    "yaml": "test16.yaml",
    "yaml_modifications": {
        "PROBLEM": {
            "SELF_SUPERVISED": {
                "PRETEXT_TASK": "masking",
            }
        },
        "DATA": {
            "PATCH_SIZE": "(128,128,1)",
            "TRAIN": {
                "PATH": os.path.join(data_folder, "ssl", "fibsem_epfl_2D", "data", "train", "raw"),
                "IN_MEMORY": True,
            },
            "VAL": {
                "CROSS_VAL": True,
                "CROSS_VAL_NFOLD": 5,
                "CROSS_VAL_FOLD": 1
            },
            "TEST": {
                "PATH": os.path.join(data_folder, "ssl", "fibsem_epfl_2D", "data", "test", "raw"),
                "IN_MEMORY": False,
                "USE_VAL_AS_TEST": True,
                "LOAD_GT": True
            },
        },
        "TRAIN": {
            "ENABLE": True,
            "EPOCHS": 20,
            "PATIENCE": -1,
        },
        "MODEL": {
            "ARCHITECTURE": "mae",
            "MAE_MASK_TYPE": "grid",
            "LOAD_CHECKPOINT": False,
        },
        "TEST": {
            "ENABLE": True,
        },
    },
    "bmz_by_command": True,
    "bmz_package": "biapy_model.zip",
    "internal_checks": [
        {"type": "regular", "pattern": "Validation PSNR:", "gt": True, "value": 12},
        {"type": "BMZ", "pattern": "Package path:", "bmz_package_name":  "biapy_model.zip"},
        {"type": "BMZ_weight_agreement", "pattern": "weights.pytorch_state_dict", "value": "✔️"},
    ]
}

all_test_info["Test17"] = {
    "enable": True,
    "jobname": "test17",
    "description": "3D self-supervision. Lucchi data. Basic DA. resunet++",
    "template_path": os.path.join(data_folder, "ssl", "3d_self_supervision.yaml"),
    "yaml": "test17.yaml",
    "yaml_modifications": {
        'PROBLEM': {
            'SELF_SUPERVISED': {
                'PRETEXT_TASK': 'crappify',
            }
        },
        'DATA': { 
            'PATCH_SIZE': "(20,128,128,1)",
            'TRAIN': {
                'PATH': os.path.join(data_folder, "ssl", "fibsem_epfl_3D", "data", "train", "raw"),
                'IN_MEMORY': True,
            },
            'TEST': {
                'PATH': os.path.join(data_folder, "ssl", "fibsem_epfl_3D", "data", "test", "raw"),
                'IN_MEMORY': False,
                'PADDING': "(4,16,16)"
            },
        },
        'TRAIN': {
            'ENABLE': True,
            'EPOCHS': 20, 
            'BATCH_SIZE': 1,
            'PATIENCE': -1
        },
        'MODEL': {
            'ARCHITECTURE': 'resunet++',
            'Z_DOWN': [1,1,1,1],
            'LOAD_CHECKPOINT': False
        },
        'TEST': {
            'ENABLE': True,
        }
    },
    "bmz_by_command": True,
    "bmz_package": "biapy_model.zip",
    "internal_checks": [
        {"type": "regular", "pattern": "Validation PSNR:", "gt": True, "value": 10.0},
        {"type": "BMZ", "pattern": "Package path:", "bmz_package_name":  "biapy_model.zip"},
        {"type": "BMZ_weight_agreement", "pattern": "weights.pytorch_state_dict", "value": "✔️"},
    ]
}

all_test_info["Test18"] = {
    "enable": True,
    "jobname": "test18",
    "description": "3D self-supervision. Lucchi data. Cross-val. Basic DA. mae, masking: random",
    "template_path": os.path.join(data_folder, "ssl", "3d_self_supervision.yaml"),
    "yaml": "test18.yaml",
    "yaml_modifications": {
        "PROBLEM": {
            "SELF_SUPERVISED": {
                "PRETEXT_TASK": "masking",
            }
        },
        "DATA": {
            "PATCH_SIZE": "(80,80,80,1)",
            "TRAIN": {
                "PATH": os.path.join(data_folder, "ssl", "fibsem_epfl_3D", "data", "train", "raw"),
                "IN_MEMORY": True,
            },
            "TEST": {
                "PATH": os.path.join(data_folder, "ssl", "fibsem_epfl_3D", "data", "test", "raw"),
                "IN_MEMORY": False,
                "PADDING": "(0,0,0)"
            },
        },
        "TRAIN": {
            "ENABLE": True,
            "EPOCHS": 20,
            "PATIENCE": -1,
        },
        "MODEL": {
            "ARCHITECTURE": "mae",
            "MAE_MASK_TYPE": "random",
            "LOAD_CHECKPOINT": False,
        },
        "AUGMENTOR": {
            "ENABLE": True,
            "RANDOM_ROT": True,
        },
        "TEST": {
            "ENABLE": True,
        },
    },
    "bmz_by_command": True,
    "bmz_package": "biapy_model.zip",
    "internal_checks": [
        {"type": "regular", "pattern": "Validation PSNR:", "gt": True, "value": 13.0},
        {"type": "BMZ", "pattern": "Package path:", "bmz_package_name":  "biapy_model.zip"},
        {"type": "BMZ_weight_agreement", "pattern": "weights.pytorch_state_dict", "value": "✔️"},
    ]
}

all_test_info["Test19"] = {
    "enable": True,
    "jobname": "test19",
    "description": "2D classification. DermaMNIST 2D data. preprocess: resize, Cross-val. Basic DA. ViT with a "
        "pretrained DINOv3 ViT-B backbone (Cellpose-DINO weights, downloaded by URL).",
    "template_path": os.path.join(data_folder, "classification", "2d_classification.yaml"),
    "yaml": "test19.yaml",
    "yaml_modifications": {
        "DATA": {
            "PREPROCESS": {
                "TRAIN": True,
                "VAL": True,
                "TEST": True,
                "RESIZE": {
                    "ENABLE": True,
                    # Multiple of DINOv3's 16x16 tokens
                    "OUTPUT_SHAPE": "(64,64)"
                }
            },
            "PATCH_SIZE": "(64,64,3)",
            "TRAIN": {
                "PATH": os.path.join(data_folder, "classification", "DermaMNIST_2D", "data", "train"),
                "IN_MEMORY": True,
            },
            "VAL": {
                "FROM_TRAIN": True,
                "CROSS_VAL": True,
                "CROSS_VAL_NFOLD": 5,
                "CROSS_VAL_FOLD": 1
            },
            "TEST": {
                "PATH": os.path.join(data_folder, "classification", "DermaMNIST_2D", "data", "test"),
                "IN_MEMORY": True,
                "USE_VAL_AS_TEST": True,
            },
        },
        "TRAIN": {
            "ENABLE": True,
            "EPOCHS": 5,
            "PATIENCE": -1,
        },
        "MODEL": {
            "ARCHITECTURE": "vit",
            "VIT_MODEL": "dinov3_vitb",
            "VIT_PRETRAINED_WEIGHTS": "cpdino-vitb",
            "LOAD_CHECKPOINT": False,
            "N_CLASSES": 7
        },
        "TEST": {
            "ENABLE": True,
        },
    },
    "bmz_by_command": True,
    "bmz_package": "biapy_model.zip",
    "internal_checks": [
        {"type": "regular", "pattern": "Validation Top 5 accuracy:", "gt": True, "value": 0.8},
        # Every backbone tensor found in the checkpoint
        {"type": "not_in_log", "pattern": "tensors were NOT found in the checkpoint"},
        {"type": "BMZ", "pattern": "Package path:", "bmz_package_name":  "biapy_model.zip"},
        {"type": "BMZ_weight_agreement", "pattern": "weights.pytorch_state_dict", "value": "✔️"},
    ]
}

all_test_info["Test20"] = {
    "enable": True,
    "jobname": "test20",
    "description": "2D classification. butterfly data. preprocess: resize. Basic DA. efficientnet_b1",
    "template_path": os.path.join(data_folder, "classification", "2d_classification.yaml"),
    "yaml": "test20.yaml",
    "yaml_modifications": {
        "DATA": {
             "PREPROCESS": {
                "TRAIN": True,
                "VAL": True,
                "TEST": True,   
                "RESIZE": {
                    "ENABLE": True,
                    "OUTPUT_SHAPE": "(56,56)"
                }
            },
            "PATCH_SIZE": "(56,56,3)",
            "TRAIN": {
                "PATH": os.path.join(data_folder, "classification", "butterfly_data", "data", "train"),
                "IN_MEMORY": True,
            },
            "VAL": {
                "FROM_TRAIN": True,
            },
            "TEST": {
                "PATH": os.path.join(data_folder, "classification", "butterfly_data", "data", "test"),
                "IN_MEMORY": True,
            },
        },
        "TRAIN": {
            "ENABLE": True,
            "EPOCHS": 10,
            "PATIENCE": -1,
            "OPTIMIZER": "ADAMW",
            "LR": 0.001,
            "LR_SCHEDULER": {
                "NAME": 'onecycle'
            } 
        },
        "MODEL": {
            "ARCHITECTURE": "efficientnet_b1",
            "LOAD_CHECKPOINT": False,
            "N_CLASSES": 75
        },
        "TEST": {   
            "ENABLE": True,
        },
    },
    "internal_checks": [
        {"type": "regular", "pattern": "Validation Top 5 accuracy:", "gt": True, "value": 0.7},
    ]
}

all_test_info["Test21"] = {
    "enable": True,
    "jobname": "test21",
    "description": "3D classification. DermaMNIST 3D data. preprocess: resize, Cross-val. Basic DA. simple_cnn",
    "template_path": os.path.join(data_folder, "classification", "3d_classification.yaml"),
    "yaml": "test21.yaml",
    "yaml_modifications": {
        "DATA": {
             "PREPROCESS": {
                "TRAIN": True,
                "VAL": True,
                "TEST": True,
                "RESIZE": {
                    "ENABLE": True,
                    "OUTPUT_SHAPE": "(56,56,56)"
                }
            },
            "PATCH_SIZE": "(56,56,56,1)",
            "TRAIN": {
                "PATH": os.path.join(data_folder, "classification", "DermaMNIST_3D", "data", "train"),
                "IN_MEMORY": True,
            },
            "VAL": {
                "FROM_TRAIN": True,
                "CROSS_VAL": True,
                "CROSS_VAL_NFOLD": 5,
                "CROSS_VAL_FOLD": 3
            },
            "TEST": {
                "PATH": os.path.join(data_folder, "classification", "DermaMNIST_3D", "data", "test"),
                "IN_MEMORY": True,
                "USE_VAL_AS_TEST": True,
            },
        },
        "TRAIN": {
            "ENABLE": True,
            "EPOCHS": 5,
            "PATIENCE": -1,
        },
        "MODEL": {
            "ARCHITECTURE": "simple_cnn",
            "LOAD_CHECKPOINT": False,
            "N_CLASSES": 11
        },
        "TEST": {
            "ENABLE": True,
        },
    },
    "bmz_by_command": True,
    "bmz_package": "biapy_model.zip",
    "internal_checks": [
        {"type": "regular", "pattern": "Validation Top 5 accuracy:", "gt": True, "value": 0.7},
        {"type": "BMZ", "pattern": "Package path:", "bmz_package_name":  "biapy_model.zip"},
        {"type": "BMZ_weight_agreement", "pattern": "weights.pytorch_state_dict", "value": "✔️"},
    ]
}

all_test_info["Test22"] = {
    "enable": True,
    "jobname": "test22",
    "description": "2D image to image. Dapi 2D data. Random patch sampling + random resized crop (ZOOM_REFERENCE "
        "'image'). Test images resized whole to the patch size (metrics against the native GT). Basic DA. multiresunet",
    "template_path": os.path.join(data_folder, "image_to_image", "2d_image_to_image.yaml"),
    "yaml": "test22.yaml",
    "yaml_modifications": {
        "DATA": {
             "NORMALIZATION": {
                "TYPE": "div",
            },
            # The 1024x1024 test images are resized whole to the patch size, as the training patches cover 60-100% of
            # the image area (ZOOM_REFERENCE 'image' below)
            "PREPROCESS": {
                "TEST": True,
                "RESIZE": {
                    "ENABLE": True,
                    "OUTPUT_SHAPE": "(256,256)"
                }
            },
            "PATCH_SIZE": "(256,256,1)",
            "TRAIN": {
                "PATH": os.path.join(data_folder, "image_to_image", "Dapi_dataset", "data", "train", "raw"),
                "GT_PATH": os.path.join(data_folder, "image_to_image", "Dapi_dataset", "data", "train", "target"),
                "IN_MEMORY": True,
                "PATCH_SAMPLING": "random",
                "REPLICATE": 4,
            },
            "VAL": {
                "FROM_TRAIN": True,
                "CROSS_VAL": False,
            },
            "TEST": {
                "PATH": os.path.join(data_folder, "image_to_image", "Dapi_dataset", "data", "test", "raw"),
                "GT_PATH": os.path.join(data_folder, "image_to_image", "Dapi_dataset", "data", "test", "target"),
                "IN_MEMORY": True,
                "PADDING": "(40,40)"
            }
        },
        "TRAIN": {
            "ENABLE": True,
            "EPOCHS": 10,
            "PATIENCE": -1,
        },
        "AUGMENTOR": {
            "ENABLE": True,
            "ZOOM": True,
            "ZOOM_REFERENCE": "image",
            "ZOOM_RANGE": "(0.6, 1.0)",
            "ZOOM_PROB": 1.0,
        },
        "MODEL": {
            "ARCHITECTURE": "multiresunet",
            "LOAD_CHECKPOINT": False,
        },
        "TEST": {
            "ENABLE": True,
        },
    },
    "bmz_by_command": True,
    "bmz_package": "biapy_model.zip",
    "internal_checks": [
        # 26.2 measured
        {"type": "regular", "pattern": "Test PSNR (merge patches):", "gt": True, "value": 23.0},
        {"type": "BMZ", "pattern": "Package path:", "bmz_package_name":  "biapy_model.zip"},
        {"type": "BMZ_weight_agreement", "pattern": "weights.pytorch_state_dict", "value": "✔️"},
    ]
}

all_test_info["Test23"] = {
    "enable": True,
    "jobname": "test23",
    "description": "2D image to image. lightmycells 2D data. extract random. val and train not in memory. Basic DA. UNETR",
    "template_path": os.path.join(data_folder, "image_to_image", "2d_image_to_image_light.yaml"),
    "yaml": "test23.yaml",
    "yaml_modifications": {
        "DATA": {
             "NORMALIZATION": {
                "TYPE": "zero_mean_unit_variance"
            },
            "REFLECT_TO_COMPLETE_SHAPE": True,
            "PATCH_SIZE": "(1024, 1024, 1)",
            "TRAIN": {
                "PATH": os.path.join(data_folder, "image_to_image", "reduced_actin_lightmycells", "reduced_actin_lightmycells","actin", "raw"),
                "GT_PATH": os.path.join(data_folder, "image_to_image", "reduced_actin_lightmycells", "reduced_actin_lightmycells","actin", "label"),
                "IN_MEMORY": False,
            },
            "VAL": {
                "FROM_TRAIN": False,
                "PATH": os.path.join(data_folder, "image_to_image", "reduced_actin_lightmycells", "reduced_actin_lightmycells","actin", "raw"),
                "GT_PATH": os.path.join(data_folder,"image_to_image", "reduced_actin_lightmycells", "reduced_actin_lightmycells","actin", "label"),
            },
            "TEST": {
                "PATH": os.path.join(data_folder, "image_to_image", "reduced_actin_lightmycells", "reduced_actin_lightmycells","actin", "raw"),
                "GT_PATH": os.path.join(data_folder, "image_to_image", "reduced_actin_lightmycells", "reduced_actin_lightmycells","actin", "label"),
                "IN_MEMORY": False,
                "PADDING": "(200,200)"
            }
        },
        "TRAIN": {
            "ENABLE": True,
            "EPOCHS": 10,
            "PATIENCE": -1,
            "LR_SCHEDULER": {
                "WARMUP_COSINE_DECAY_EPOCHS": 5
            }
        },
        "AUGMENTOR": {
            "GRIDMASK": False,
            "ROT90": True
        },
        "MODEL": {
            "ARCHITECTURE": "unetr",
            "LOAD_CHECKPOINT": False,
            # The BMZ model (vengeful-zebra) has a 'norm' layer not used in its forward, which DDP rejects otherwise
            "FIND_UNUSED_PARAMETERS": True,
        },
        "TEST": {
            "ENABLE": True,
        },
        "PATHS": {
            "CHECKPOINT_FILE": "",
        },
    },
    "bmz_by_command": True,
    "bmz_package": "lightmycells_model.zip",
    "internal_checks": [
        {"type": "regular", "pattern": "Validation PSNR:", "gt": True, "value": 5.5},
        {"type": "BMZ", "pattern": "Package path:", "bmz_package_name":  "lightmycells_model.zip"},
        {"type": "BMZ_weight_agreement", "pattern": "weights.pytorch_state_dict", "value": "✔️"},
    ]
}

all_test_info["Test24"] = {
    "enable": True,
    "jobname": "test24",
    "description": "3D Instance seg. Zarr 3D data SNEMI. in memory false. input zarr multiple data raw: 'volumes.raw'"
        " warmupcosine. inference, by chunks, zarr multiple data, workflow process: entire pred.",
    "template_path": os.path.join(data_folder, "instance_seg", "3d_instance_segmentation.yaml"),
    "yaml": "test24.yaml",
    "yaml_modifications": {
        "PROBLEM": {
            "INSTANCE_SEG": {
                "DATA_CHANNELS": 'BC',
                "DATA_MW_TH_TYPE": "manual",
                "DATA_MW_TH_BINARY_MASK": 0.9,
                "DATA_MW_TH_CONTOUR": 0.1,
                "DATA_REMOVE_SMALL_OBJ_BEFORE": 20,
                "DATA_REMOVE_BEFORE_MW": True,
                "DATA_CHANNEL_WEIGHTS": "(0.3, 1)"
            },
        },
        "DATA": {
            "PATCH_SIZE": "(20, 256, 256, 1)",
            "TRAIN": {
                "PATH": os.path.join(data_folder, "instance_seg", "snemi_zarr", "data", "train", "zarr"),
                "IN_MEMORY": False,
                "INPUT_IMG_AXES_ORDER": 'ZYX',
                "INPUT_MASK_AXES_ORDER": 'ZYX',
                "INPUT_ZARR_MULTIPLE_DATA": True,
                "INPUT_ZARR_MULTIPLE_DATA_RAW_PATH": 'volumes.raw',
                "INPUT_ZARR_MULTIPLE_DATA_GT_PATH": 'volumes.labels.neuron_ids'
            },
            "VAL": {
                "FROM_TRAIN": True, 
                "IN_MEMORY": False,
                "SPLIT_TRAIN": 0.1
            },
            "TEST": {
                "PATH": os.path.join(data_folder, "instance_seg", "snemi_zarr", "data", "train", "zarr"),
                "IN_MEMORY": False,
                "LOAD_GT": True,
                "INPUT_IMG_AXES_ORDER": 'ZYX',
                "INPUT_MASK_AXES_ORDER": 'ZYX',
                "INPUT_ZARR_MULTIPLE_DATA": True,
                "INPUT_ZARR_MULTIPLE_DATA_RAW_PATH": 'volumes.raw',
                "INPUT_ZARR_MULTIPLE_DATA_GT_PATH": 'volumes.labels.neuron_ids'
            },
        },
        "TRAIN": {
            "ENABLE": True,
            "EPOCHS": 80,
            "PATIENCE": -1,
            "OPTIMIZER": "ADAMW",
            "LR": 1.E-4,
            "LR_SCHEDULER": {
                "NAME": 'warmupcosine',
                "MIN_LR": 5.E-6,
                "WARMUP_COSINE_DECAY_EPOCHS": 15
            }
        },
        "MODEL": {
            "ARCHITECTURE": 'hrnet32',
            "HRNET": {
                "Z_DOWN": False
            }
        },
        "AUGMENTOR": {
            "BRIGHTNESS": True,
            "CONTRAST": True,
            "MISALIGNMENT": True,
            "MISSING_SECTIONS": True,
            "ELASTIC": True
        },
        "TEST": {
            "ENABLE": True,
            "BY_CHUNKS": {
                "ENABLE": True,
                "FORMAT": "Zarr",
                "SAVE_OUT_TIF": False,
                "INPUT_IMG_AXES_ORDER": 'ZYX',
                "INPUT_ZARR_MULTIPLE_DATA": True,   
                "INPUT_ZARR_MULTIPLE_DATA_RAW_PATH": 'volumes.raw',
                "INPUT_ZARR_MULTIPLE_DATA_GT_PATH": 'volumes.labels.neuron_ids',
                "WORKFLOW_PROCESS": {
                    "ENABLE": True,
                    "TYPE": "entire_pred"
                }
            }
        },
    },
    "bmz_by_command": True,
    "bmz_package": "biapy_model.zip",
    "internal_checks": [
        {"type": "DatasetMatching", "pattern": "DatasetMatching(criterion='iou', thresh=0.3,", "nApparition": 1, "metric": "f1", "gt": True, "value": 0.25},
        {"type": "BMZ", "pattern": "Package path:", "bmz_package_name":  "biapy_model.zip"},
        {"type": "BMZ_weight_agreement", "pattern": "weights.pytorch_state_dict", "value": "✔️"},
    ]
}

all_test_info["Test25"] = {
    "enable": True,
    "jobname": "test25",
    "description": "3D Image to image. Nuclear_Pore_complex_3D data. in memory true. val 0.1 of train.",
    "template_path": os.path.join(data_folder, "image_to_image", "3d_image_to_image.yaml"),
    "yaml": "test25.yaml",
    "yaml_modifications": {
        "DATA": {
             "PATCH_SIZE": "(6,128,128,1)",
             "TRAIN": {
                "PATH": os.path.join(data_folder, "image_to_image", "Nuclear_Pore_complex_3D", "Nuclear_Pore_complex_3D", "data", "train", "raw"),
                "GT_PATH": os.path.join(data_folder, "image_to_image", "Nuclear_Pore_complex_3D", "Nuclear_Pore_complex_3D", "data", "train", "label"),  
                "IN_MEMORY": True,
            },
            "VAL": {
                "FROM_TRAIN": True,
                "SPLIT_TRAIN": 0.1,
            },
            "TEST": {
                "PATH": os.path.join(data_folder, "image_to_image", "Nuclear_Pore_complex_3D", "Nuclear_Pore_complex_3D", "data", "test", "raw"),
                "GT_PATH": os.path.join(data_folder, "image_to_image", "Nuclear_Pore_complex_3D", "Nuclear_Pore_complex_3D", "data", "test", "label"),
                "IN_MEMORY": False,
                "PADDING": "(0,24,24)"
            },
        },
        "TRAIN": {
            "ENABLE": True,
            "EPOCHS": 15,
            "PATIENCE": -1,
        },
        "MODEL": {
            "ARCHITECTURE": 'resunet',
            "Z_DOWN": [1,1,1,1],
            "LOAD_CHECKPOINT": False
        },
        "TEST": {
            "ENABLE": True,
        },
    },
    "bmz_by_command": True,
    "bmz_package": "biapy_model.zip",
    "internal_checks": [
        {"type": "regular", "pattern": "Validation PSNR:", "gt": True, "value": 17.0},
        {"type": "BMZ", "pattern": "Package path:", "bmz_package_name":  "biapy_model.zip"},
        {"type": "BMZ_weight_agreement", "pattern": "weights.pytorch_state_dict", "value": "✔️"},
    ]
}

all_test_info["Test26"] = {
    "enable": True,
    "jobname": "test26",
    "description": "2D instance segmentation. BMZ 'stupendous-blowfish' model import, inference and export. "
        "zero_mean_unit_variance + format_version: 0.5.3 ",
    "template_path": os.path.join(data_folder, "instance_seg", "2d_instance_segmentation.yaml"),
    "yaml": "test26.yaml",
    "yaml_modifications": {
        "PROBLEM": {
            "INSTANCE_SEG": {
                "DATA_CHANNELS": "['F', 'Db']",
                "DATA_MW_TH_TYPE": "auto",
            },
        },
        "DATA": {
            "TEST": {
                "PATH": os.path.join(data_folder, "instance_seg", "dsb2018", "dsb2018", "test", "images"),
                "GT_PATH": os.path.join(data_folder, "instance_seg", "dsb2018", "dsb2018", "test", "masks"),
                "IN_MEMORY": False,
                "LOAD_GT": True
            },
        },
        "TRAIN": {
            "ENABLE": False,
        },
        "MODEL": {
            "SOURCE": 'bmz',
            "BMZ": {
                "SOURCE_MODEL_ID": 'stupendous-blowfish'
            }
        },
        "TEST": {
            "ENABLE": True,
            "FULL_IMG": False,
        },
    }, 
    "bmz_by_command": True,
    "bmz_package": "test_model_stupendous-blowfish.zip",
    "internal_checks": [
        {"type": "regular", "pattern": "Test IoU (F channel) (merge patches):", "gt": True, "value": 0.6},
        {"type": "DatasetMatching", "pattern": "DatasetMatching(criterion='iou', thresh=0.3,", "nApparition": 1, "metric": "f1", "gt": True, "value": 0.85},
        {"type": "BMZ", "pattern": "Package path:", "bmz_package_name": "test_model_stupendous-blowfish.zip"},
        {"type": "BMZ_weight_agreement", "pattern": "weights.pytorch_state_dict", "value": "✔️"},
    ]
}

all_test_info["Test27"] = {
    "enable": True,
    "jobname": "test27",
    "description": "2D instance segmentation. BMZ 'hiding-blowfish' model import, inference and export."
        "scale_range + format_version: 0.4.10",
    "template_path": os.path.join(data_folder, "instance_seg", "2d_instance_segmentation.yaml"),
    "yaml": "test27.yaml",
    "yaml_modifications": {
        "PROBLEM": {
            "INSTANCE_SEG": {
                "DATA_CHANNELS": "['Db']",
                "DATA_MW_TH_TYPE": "auto",
            },
        },
        "DATA": {
            "TEST": {
                "PATH": os.path.join(data_folder, "instance_seg", "MitoEM_human_2d_toy_data", "MitoEM_human_2d_toy_data", "toy", "train", "raw"),
                "GT_PATH": os.path.join(data_folder, "instance_seg", "MitoEM_human_2d_toy_data", "MitoEM_human_2d_toy_data", "toy", "train", "label"),
                "IN_MEMORY": False,
                "LOAD_GT": True
            },
        },
        "TRAIN": {
            "ENABLE": False,
        },
        "MODEL": {
            "SOURCE": 'bmz',
            "BMZ": {
                "SOURCE_MODEL_ID": 'hiding-blowfish'
            }
        },
        "TEST": {
            "ENABLE": True,
            "FULL_IMG": False,
        },
    },
    "bmz_by_command": True,
    "bmz_package": "test_model_hiding-blowfish.zip",
    "internal_checks": [
        {"type": "BMZ", "pattern": "Package path:", "bmz_package_name": "test_model_hiding-blowfish.zip"},
        {"type": "BMZ_weight_agreement", "pattern": "weights.pytorch_state_dict", "value": "✔️"},
    ]
}

all_test_info["Test28"] = {
    "enable": True,
    "jobname": "test28",
    "description": "2D Instance seg. Fine-tuning of a pretrained Cellpose-SAM model from the BMZ ('passionate-rhino', "
        "cpsam_v2 grayscale), as users do from the Fiji plugin/notebooks: generic template, so the Cellpose settings "
        "and channels must come from the BMZ model. Cellpose flows (F, Gv, Gh) created from the masks for training, ViT-L. Export "
        "reusing the model's original info (the trained weights + a test output predicted by BiaPy).",
    "template_path": os.path.join(data_folder, "instance_seg", "2d_instance_segmentation.yaml"),
    "yaml": "test28.yaml",
    "yaml_modifications": {
        # No DATA_CHANNELS: the template's ones must be replaced by the model's (F, Gv, Gh) before the config is checked
        "DATA": {
            "TRAIN": {
                "PATH": os.path.join(data_folder, "instance_seg", "dsb2018", "dsb2018", "train", "images"),
                "GT_PATH": os.path.join(data_folder, "instance_seg", "dsb2018", "dsb2018", "train", "masks"),
                "IN_MEMORY": True,
            },
            "TEST": {
                "PATH": os.path.join(data_folder, "instance_seg", "dsb2018", "dsb2018", "test", "images"),
                "GT_PATH": os.path.join(data_folder, "instance_seg", "dsb2018", "dsb2018", "test", "masks"),
                "IN_MEMORY": True,
                "LOAD_GT": True,
            },
        },
        "TRAIN": {
            "ENABLE": True,
            "EPOCHS": 2,
            "PATIENCE": -1,
            # A ViT-L: more does not fit in the 11 GB GPUs
            "BATCH_SIZE": 1,
        },
        "MODEL": {
            "SOURCE": 'bmz',
            "BMZ": {
                "SOURCE_MODEL_ID": 'passionate-rhino'
            }
        },
        "TEST": {
            "ENABLE": True,
            "FULL_IMG": False,
        },
    },
    "bmz_by_command": True,
    "bmz_package": "Cellpose-SAM (cpsam_v2) grayscale.zip",
    "reuse_original_bmz_config": True,
    "internal_checks": [
        {"type": "regular", "pattern": "Test IoU (F channel) (merge patches):", "gt": True, "value": 0.7},
        # 0.87 measured with 2 GPUs (0.91 with 1); a broken flow creation or weights loading drops it far lower
        {"type": "DatasetMatching", "pattern": "DatasetMatching(criterion='iou', thresh=0.3,", "nApparition": 1, "metric": "f1", "gt": True, "value": 0.80},
        {"type": "BMZ", "pattern": "Package path:", "bmz_package_name": "Cellpose-SAM (cpsam_v2) grayscale.zip"},
        {"type": "BMZ_weight_agreement", "pattern": "weights.pytorch_state_dict", "value": "✔️"},
    ]
}


all_test_info["Test29"] = {
    "enable": True,
    "jobname": "test29",
    "description": "2D Instance seg. Conic 2D data (multihead). Basic DA. BC (auto). resunet++. ",
    "template_path": os.path.join(data_folder, "instance_seg", "2d_instance_segmentation.yaml"),
    "yaml": "test29.yaml",
    "yaml_modifications": {
        "PROBLEM": {
            "INSTANCE_SEG": {
                 "DATA_CHANNELS": 'BC',
                 "DATA_MW_TH_TYPE": "auto"
            },
        },
        "DATA": {
             "PATCH_SIZE": "(256,256,3)",
             "NORMALIZATION": {
                "TYPE": "zero_mean_unit_variance"
            },
            "TRAIN": {
                "PATH": os.path.join(data_folder, "instance_seg", "Conic", "conic_instance_subset", "train", "raw"),
                "GT_PATH": os.path.join(data_folder, "instance_seg", "Conic", "conic_instance_subset", "train", "label"),
                "IN_MEMORY": True,
            },
            "TEST": {
                "PATH": os.path.join(data_folder, "instance_seg", "Conic", "conic_instance_subset", "tiny_test", "raw"),
                "GT_PATH": os.path.join(data_folder, "instance_seg", "Conic", "conic_instance_subset", "tiny_test", "label"),
                "IN_MEMORY": False,
                "LOAD_GT": True
            },
        },
        "TRAIN": {
            "ENABLE": True,
            "EPOCHS": 20,
            "PATIENCE": 5,
            "BATCH_SIZE": 6,
            "LR": 0.001,
            "LR_SCHEDULER": {
                "NAME": 'onecycle'
            }
        },
        "MODEL": {
            "ARCHITECTURE": 'unext_v1',
            "N_CLASSES": 7,
        },
        "TEST": {
            "ENABLE": True,
            "FULL_IMG": False,
        },
    },
    "bmz_by_command": True,
    "bmz_package": "Conic_segmentation_model.zip",
    "internal_checks": [
        {"type": "regular", "pattern": "Test IoU (F channel) (merge patches):", "gt": True, "value": 0.35},
        {"type": "regular", "pattern": "Merge patches classification IoU:", "gt": True, "value": 0.1},
        {"type": "DatasetMatching", "pattern": "DatasetMatching(criterion='iou', thresh=0.3,", "nApparition": 1, "metric": "f1", "gt": True, "value": 0.3},
        {"type": "BMZ", "pattern": "Package path:", "bmz_package_name": "Conic_segmentation_model.zip"},
        {"type": "BMZ_weight_agreement", "pattern": "weights.pytorch_state_dict", "value": "✔️"},
    ]
}

all_test_info["Test30"] = {
    "enable": True,
    "jobname": "test30",
    "description": "3D Instance seg. Cyst data. BCM. BMZ pretrained model: 'venomous-swan'. Post-proc: Clear border + Voronoi",
    "template_path": os.path.join(data_folder, "instance_seg", "3d_instance_segmentation.yaml"),
    "yaml": "test30.yaml",
    "yaml_modifications": {
        "PROBLEM": {
            "INSTANCE_SEG": {
                "DATA_MW_TH_TYPE": "auto",
            },
        },
        "DATA": {
            "REFLECT_TO_COMPLETE_SHAPE": True,
            "PATCH_SIZE": "(80, 80, 80, 1)",
            "TEST": {
                "PATH": os.path.join(data_folder, "instance_seg", "CartoCell", "CartoCell", "validation", "x"),
                "GT_PATH": os.path.join(data_folder, "instance_seg", "CartoCell", "CartoCell", "validation", "y"),
                "IN_MEMORY": True,
                "LOAD_GT": True
            },
        },
        "TRAIN": {
            "ENABLE": False,
        },
        "MODEL": {
            "SOURCE": 'bmz',
            "BMZ": {
                "SOURCE_MODEL_ID": 'venomous-swan'
            }
        },
        "TEST": {
            "ENABLE": True,
            "FULL_IMG": False,
            "POST_PROCESSING": {
                "CLEAR_BORDER": True,
                "VORONOI_ON_MASK": True
            }
        },
    },
    "internal_checks": [
        {"type": "DatasetMatching", "pattern": "DatasetMatching(criterion='iou', thresh=0.3,", "nApparition": 1, "metric": "f1", "gt": True, "value": 0.8},
        {"type": "DatasetMatching", "pattern": "DatasetMatching(criterion='iou', thresh=0.3,", "nApparition": 2, "metric": "f1", "gt": True, "value": 0.85}, # Post-processing
    ]
}

all_test_info["Test31"] = {
    "enable": True,
    "jobname": "test31",
    "description": "3D Detection. Achucarro data. points+classes. Export model to BMZ",
    "template_path": os.path.join(data_folder, "detection", "3d_detection.yaml"),
    "yaml": "test31.yaml",
    "yaml_modifications": {
        "PROBLEM": {
            "DETECTION": {
                "CENTRAL_POINT_DILATION": [3],
                "CHECK_POINTS_CREATED": False,
                "DATA_CHECK_MW": False,
                "DATA_CHANNEL_WEIGHTS": "(2, 1)",
                "CLASS_REBALANCE_WITHIN_CHANNELS": True
            }
        },
        "DATA": {
            "NORMALIZATION": {
                "PERC_CLIP": {
                    "ENABLE": True,
                    "LOWER_PERC": 0.1,
                    "UPPER_PERC": 99.8
                },
                "TYPE": 'zero_mean_unit_variance'
            },
            "PATCH_SIZE": "(20, 256, 256, 3)",
            "N_CLASSES": 3,
            "TRAIN": {
                "PATH": os.path.join(data_folder, "detection", "achucarro_data", "data", "train", "raw"),
                "GT_PATH": os.path.join(data_folder, "detection", "achucarro_data", "data", "train", "label"),
                "IN_MEMORY": True,
                "FILTER_SAMPLES": {
                    "ENABLE": True,
                    "PROPS": [['foreground']],
                    "VALUES": [[1.0e-22]],
                    "SIGNS": [["lt"]]
                },
            },
            "TEST": {
                "PATH": os.path.join(data_folder, "detection", "achucarro_data", "data", "test", "raw"),
                "GT_PATH": os.path.join(data_folder, "detection", "achucarro_data", "data", "test", "label"),
                "IN_MEMORY": False,
                "LOAD_GT": True,
                "PADDING": "(4,18,18)"
            },
        },
        "TRAIN": {
            "ENABLE": True,
            "EPOCHS": 70,
            "BATCH_SIZE": 4,
            "PATIENCE": -1,
            "LR": 0.0001,
            "LR_SCHEDULER": {
                "NAME": 'warmupcosine',
                "MIN_LR": 0.0001,
                "WARMUP_COSINE_DECAY_EPOCHS": 2
            },
        },
        "MODEL": {
            "ARCHITECTURE": 'unet',
            "Z_DOWN": [1,1,1],
            "LOAD_CHECKPOINT": False
        },
        "TEST": {
            "ENABLE": True,
            "FULL_IMG": False,
            "DET_PEAK_LOCAL_MAX_MIN_DISTANCE": 15,
            "DET_MIN_TH_TO_BE_PEAK": 0.7,
            "DET_TOLERANCE": 20
        },
    },
    "bmz_by_command": True,
    "bmz_package": "achucarro_det_classes_model.zip",
    "internal_checks": [
        {"type": "regular", "pattern": "Test F1 (merge patches)", "gt": True, "value": 0.43},
        {"type": "BMZ", "pattern": "Package path:", "bmz_package_name":  "achucarro_det_classes_model.zip"},
        {"type": "BMZ_weight_agreement", "pattern": "weights.pytorch_state_dict", "value": "✔️",
            "warn_only": True},  # percentile clip + zero_mean_unit_variance: see BMZ_CLIP_WARNING
    ]
}

all_test_info["Test32"] = {
    "enable": True,
    "jobname": "test32",
    "description": "2D Denoising. NAFNet (GAN-based CycleGAN). scale_range norm. Basic DA.",
    "template_path": os.path.join(data_folder, "denoising", "2d_denoising.yaml"),
    "yaml": "test32.yaml",
    "yaml_modifications": {
        "PROBLEM": {
            "TYPE": "DENOISING",
            "NDIM": "2D",
            "DENOISING": {
                "LOAD_GT_DATA": True,
            },
        },
        "DATA": {
            "PATCH_SIZE": "(128, 128, 1)",
            "TRAIN": {
                "PATH": os.path.join(data_folder, "denoising", "NAFNet_denoising_data", "NAFNet_denoising_data", "train", "noisy"),
                "GT_PATH": os.path.join(data_folder, "denoising", "NAFNet_denoising_data", "NAFNet_denoising_data", "train", "gt"),
                "IN_MEMORY": True,
            },
            "TEST": {
                "PATH": os.path.join(data_folder, "denoising", "NAFNet_denoising_data", "NAFNet_denoising_data", "test", "noisy"),
                "GT_PATH": os.path.join(data_folder, "denoising", "NAFNet_denoising_data", "NAFNet_denoising_data", "test", "gt"),
                "LOAD_GT": True,
            },
            "VAL": {
                "FROM_TRAIN": False,
                "PATH": os.path.join(data_folder, "denoising", "NAFNet_denoising_data", "NAFNet_denoising_data", "val", "noisy"),
                "GT_PATH": os.path.join(data_folder, "denoising", "NAFNet_denoising_data", "NAFNet_denoising_data", "val", "gt"),
                "IN_MEMORY": True,
            },
            "NORMALIZATION": {
                "TYPE": "scale_range",
            },
        },
        "AUGMENTOR": {
            "ENABLE": True,
            "VFLIP": True,
            "HFLIP": True,
        },
        "MODEL": {
            "ARCHITECTURE": "nafnet",
            "NAFNET": {
                "MIDDLE_BLK_NUM": 12,
                "ENC_BLK_NUMS": [2, 2, 4, 8],
                "DEC_BLK_NUMS": [2, 2, 2, 2],
                "DW_EXPAND": 2,
                "FFN_EXPAND": 2,
                "ARCHITECTURE_D": "patchgan",
                "PATCHGAN": {
                    "BASE_FILTERS": 64,
                },
            },
        },
        "LOSS": {
            "TYPE": "CYCLEGAN",
            "CYCLEGAN": {
                "LAMBDA_GAN": 1.0,
                "LAMBDA_RECON": 1.0,
                "ALPHA_PERCEPTUAL": 100.0,
                "GAMMA_SSIM": 10.0,
                "DELTA_MSE": 1.0,
            },
        },
        "TRAIN": {
            "ENABLE": True,
            "GRADIENT_CLIP_NORM": 1.0,
            "OPTIMIZER": ["ADAM", "ADAM"],
            "LR": [1e-3, 1e-3],
            "OPT_BETAS": "(0.5, 0.999)",
            "BATCH_SIZE": 16,
            "EPOCHS": 8,
            "W_DECAY": 0.0,
            "LR_SCHEDULER": {
                "NAME": "warmupcosine",
                "MIN_LR": [1.0e-6, 1.0e-6],
                "WARMUP_COSINE_DECAY_EPOCHS": 0,
            },
        },
        "TEST": {
            "ENABLE": True,
            "FULL_IMG": True,
            "METRICS": ["mae", "mse"],
        },
    },
    "internal_checks": [
        {"type": "regular", "pattern": "Train MAE:", "gt": False, "value": 0.1},
        {"type": "regular", "pattern": "Validation MAE:", "gt": False, "value": 0.1},
        {"type": "regular", "pattern": "Validation loss:", "gt": False, "value": 55},
        {"type": "regular", "pattern": "Test MAE (merge patches):", "gt": False, "value": 6000},
    ]
}


all_test_info["Test33"] = {
    "enable": True,
    "jobname": "test33",
    "description": "3D Semantic seg. OME-Zarr data (Lucchi++). Train: OME-Zarr 0.5 with the GT as its label image "
        "'mito', in memory false. Test: OME-Zarr 0.4 with a channel axis and the GT in another OME-Zarr, by chunks. "
        "Axes taken from the metadata (the ones set do not match the test images). Output: OME-Zarr 0.5 with 3 "
        "resolution levels + TIF (binarized masks, processed by chunks).",
    "template_path": os.path.join(data_folder, "semantic_seg", "3d_semantic_segmentation.yaml"),
    "yaml": "test33.yaml",
    "yaml_modifications": {
        "DATA": {
            "PATCH_SIZE": "(32, 128, 128, 1)",
            "OME_ZARR": {
                "VERSION": 0.5,
                "PYRAMID_LEVELS": 3,
            },
            "TRAIN": {
                "PATH": os.path.join(data_folder, "semantic_seg", "lucchi_ome_zarr", "data", "train", "x"),
                "GT_PATH": os.path.join(data_folder, "semantic_seg", "lucchi_ome_zarr", "data", "train", "x"),
                "IN_MEMORY": False,
                "INPUT_ZARR_MULTIPLE_DATA": True,
                "INPUT_ZARR_MULTIPLE_DATA_RAW_PATH": "",
                "INPUT_ZARR_MULTIPLE_DATA_GT_PATH": "labels.mito",
            },
            "VAL": {
                "FROM_TRAIN": True,
                "SPLIT_TRAIN": 0.1,
            },
            "TEST": {
                "PATH": os.path.join(data_folder, "semantic_seg", "lucchi_ome_zarr", "data", "test", "x"),
                "GT_PATH": os.path.join(data_folder, "semantic_seg", "lucchi_ome_zarr", "data", "test", "y"),
                "IN_MEMORY": False,
                "LOAD_GT": True,
                # The test images are 'CZYX' OME-Zarr images, so their metadata must be used instead of this
                "INPUT_IMG_AXES_ORDER": "ZYXC",
                "PADDING": "(4, 16, 16)",
            },
        },
        "AUGMENTOR": {
            "ENABLE": True,
            "VFLIP": True,
            "HFLIP": True,
        },
        "MODEL": {
            "ARCHITECTURE": "unet",
            "FEATURE_MAPS": "[16, 32, 64, 128]",
            "Z_DOWN": "[1, 2, 2]",
        },
        "TRAIN": {
            "ENABLE": True,
            "OPTIMIZER": "ADAMW",
            "LR": 1.E-3,
            "BATCH_SIZE": 4,
            "EPOCHS": 20,
            "PATIENCE": -1,
            "LR_SCHEDULER": {
                "NAME": "onecycle",
            },
        },
        "TEST": {
            "ENABLE": True,
            "FULL_IMG": False,
            "BY_CHUNKS": {
                "ENABLE": True,
                "FORMAT": "Zarr",
                "SAVE_OUT_TIF": True,
            },
        },
    },
    "internal_checks": [
        {"type": "regular", "pattern": "Test Foreground IoU (per patch)", "gt": True, "value": 0.35},
        {"type": "OME-Zarr", "path": os.path.join("results", "test33_1", "per_image_binarized", "testing.zarr"),
            "version": "0.5", "axes": "czyx", "levels": 3},
        {"type": "file", "path": os.path.join("results", "test33_1", "per_image_binarized", "testing.tif")},
    ]
}


all_test_info["Test34"] = {
    "enable": True,
    "jobname": "test34",
    "description": "2D Instance seg. Cellpose-SAM inference (no training) on DSB2018 with the Cellpose-SAM template: "
        "pretrained ViT backbone downloaded by URL, 'vit_readout' architecture, Cellpose flows (F, Gv, Gh), test "
        "padding forced for images of the patch size, instance refinement.",
    "template_path": os.path.join(data_folder, "instance_seg", "2d_cellpose_sam.yaml"),
    "yaml": "test34.yaml",
    "yaml_modifications": {
        "DATA": {
            "TEST": {
                "PATH": os.path.join(data_folder, "instance_seg", "dsb2018", "dsb2018", "test", "images"),
                "GT_PATH": os.path.join(data_folder, "instance_seg", "dsb2018", "dsb2018", "test", "masks"),
                "LOAD_GT": True,
            },
        },
    },
    "internal_checks": [
        # 0.96 measured (Cellpose's own pipeline gives the same within 0.01)
        {"type": "DatasetMatching", "pattern": "DatasetMatching(criterion='iou', thresh=0.3,", "nApparition": 1, "metric": "f1", "gt": True, "value": 0.93},
        # Every Cellpose-SAM tensor found in the checkpoint
        {"type": "not_in_log", "pattern": "tensors were NOT found in the checkpoint"},
    ]
}

all_test_info["Test34b"] = inference_variant(
    "Test34",
    "test34b",
    "2D Instance seg. Cellpose-SAM inference (no training) on the demo 3D test volumes (TEST.MODEL_2D_ON_3D, "
    "'volumes'): flows of the xy, xz and yz planes averaged into 3D flows, followed in 3D.",
    {
        "DATA": {
            "TEST": {
                "PATH": os.path.join(data_folder, "instance_seg", "demo3D_3D", "data", "test", "raw"),
                "GT_PATH": os.path.join(data_folder, "instance_seg", "demo3D_3D", "data", "test", "label"),
            },
        },
        "TEST": {
            "MODEL_2D_ON_3D": {
                "ENABLE": True,
                "INPUT": "volumes",
                "PLANES": ["xy", "xz", "yz"],
            },
        },
    },
    [
        {"type": "DatasetMatching", "pattern": "DatasetMatching(criterion='iou', thresh=0.3,", "nApparition": 1, "metric": "f1", "gt": True, "value": 0.5},
        {"type": "not_in_log", "pattern": "tensors were NOT found in the checkpoint"},
    ],
    trained=False,
)

all_test_info["Test35"] = {
    "enable": True,
    "jobname": "test35",
    "description": "2D Tracking with the masks given (no segmentation). Trackastra's HeLa example (CTC "
        "Fluo-N2DL-HeLa 02, 20 frames) and its ERR_SEG masks, linked by 'trackastra_general_2d' (greedy, divisions).",
    "template_path": os.path.join(BIAPY_FOLDER, "biapy", "config", "templates", "instance_segmentation", "2d_tracking.yaml"),
    "yaml": "test35.yaml",
    "multigpu": False,
    "yaml_modifications": {
        "PROBLEM": {
            "TRACKING": {
                "MASKS_PATH": os.path.join(data_folder, "tracking", "hela", "masks"),
            },
        },
        "DATA": {
            "TEST": {
                "PATH": os.path.join(data_folder, "tracking", "hela", "frames"),
            },
        },
        "TRAIN": {
            "ENABLE": False,
        },
    },
    "internal_checks": [
        # The trackastra package gives 269 tracks and 61 divisions on these masks (BiaPy's port is identical)
        {"type": "regular", "pattern": "Number of tracks:", "gt": True, "value": 266},
        {"type": "regular", "pattern": "Number of tracks:", "gt": False, "value": 273},
        {"type": "regular", "pattern": "Number of divisions:", "gt": True, "value": 59},
        {"type": "regular", "pattern": "Number of divisions:", "gt": False, "value": 64},
        {"type": "file", "path": os.path.join("results", "test35_1", "tracking", "res_track.txt")},
        {"type": "file", "path": os.path.join("results", "test35_1", "tracking", "mask019.tif")},
        {"type": "file", "path": os.path.join("results", "test35_1", "tracking", "tracks.geff", ".zattrs")},
    ]
}

all_test_info["Test36"] = {
    "enable": True,
    "jobname": "test36",
    "description": "2D Tracking. Instance seg. model (BC, unet) trained on the frames of Trackastra's HeLa example "
        "with its ERR_SEG masks as GT, then each frame segmented and the instances linked by 'trackastra_general_2d'. "
        "Tracking metrics against the tracks of Test35 (no CTC GT: the CTC data server is not reachable from the "
        "runner). BMZ export of the instance seg. model.",
    "template_path": os.path.join(BIAPY_FOLDER, "biapy", "config", "templates", "instance_segmentation", "2d_tracking.yaml"),
    "yaml": "test36.yaml",
    "yaml_modifications": {
        "PROBLEM": {
            "INSTANCE_SEG": {
                "WATERSHED": {
                    "DATA_REMOVE_BEFORE_MW": True,
                    "DATA_REMOVE_SMALL_OBJ_BEFORE": 50,
                },
            },
            "TRACKING": {
                "GT_PATH": os.path.join(RESULTS_FOLDER, "test35", "results", "test35_1", "tracking"),
            },
        },
        "DATA": {
            "TRAIN": {
                "PATH": os.path.join(data_folder, "tracking", "hela", "frames"),
                "GT_PATH": os.path.join(data_folder, "tracking", "hela", "masks"),
            },
            "TEST": {
                "PATH": os.path.join(data_folder, "tracking", "hela", "frames"),
                "GT_PATH": os.path.join(data_folder, "tracking", "hela", "masks"),
                "LOAD_GT": True,
            },
        },
        "TRAIN": {
            "EPOCHS": 50,
            "PATIENCE": -1,
        },
    },
    "bmz_by_command": True,
    "bmz_package": "tracking_hela_instance_segmentation.zip",
    "internal_checks": [
        {"type": "DatasetMatching", "pattern": "DatasetMatching(criterion='iou', thresh=0.5,", "nApparition": 1, "metric": "f1", "gt": True, "value": 0.8},
        # 312 measured (269 with the ERR_SEG masks, Test35); over-segmented frames give thousands
        {"type": "regular", "pattern": "Number of tracks:", "gt": True, "value": 250},
        {"type": "regular", "pattern": "Number of tracks:", "gt": False, "value": 400},
        # 0.983 / 0.982 / 0.928 measured (same as py-ctcmetrics for DET and TRA)
        {"type": "regular", "pattern": "Tracking DET:", "gt": True, "value": 0.95},
        {"type": "regular", "pattern": "Tracking TRA:", "gt": True, "value": 0.95},
        {"type": "regular", "pattern": "Tracking link_f1:", "gt": True, "value": 0.85},
        {"type": "file", "path": os.path.join("results", "test36_1", "tracking", "res_track.txt")},
        {"type": "BMZ", "pattern": "Package path:", "bmz_package_name": "tracking_hela_instance_segmentation.zip"},
        {"type": "BMZ_weight_agreement", "pattern": "weights.pytorch_state_dict", "value": "✔️"},
        # The exported model is the instance segmentation one
        {"type": "BMZ_tags", "has": ["instance-segmentation"], "has_not": ["tracking"]},
    ]
}

all_test_info["Test37"] = {
    "enable": True,
    "jobname": "test37",
    "description": "3D Tracking with the masks given (no segmentation). Trackastra's 3D example (CTC "
        "Fluo-N3DH-CHO 02, 20 frames) and its ERR_SEG masks, linked by 'trackastra_ctc'.",
    "template_path": os.path.join(BIAPY_FOLDER, "biapy", "config", "templates", "instance_segmentation", "3d_tracking.yaml"),
    "yaml": "test37.yaml",
    "multigpu": False,
    "yaml_modifications": {
        "PROBLEM": {
            "TRACKING": {
                "MASKS_PATH": os.path.join(data_folder, "tracking", "cho", "masks"),
            },
        },
        "DATA": {
            "TEST": {
                "PATH": os.path.join(data_folder, "tracking", "cho", "frames"),
            },
        },
        "TRAIN": {
            "ENABLE": False,
        },
    },
    "internal_checks": [
        # The trackastra package gives 10 tracks and no divisions on these masks (BiaPy's port is identical)
        {"type": "regular", "pattern": "Number of tracks:", "gt": True, "value": 10},
        {"type": "regular", "pattern": "Number of tracks:", "gt": False, "value": 11},
        {"type": "file", "path": os.path.join("results", "test37_1", "tracking", "res_track.txt")},
        {"type": "file", "path": os.path.join("results", "test37_1", "tracking", "tracks.geff", ".zattrs")},
    ]
}


# ---------------------------------------------------------
# 4. DATASET DEFINITIONS
# ---------------------------------------------------------
DATASETS = [
    {
        "folder_name": "semantic_seg",
        "data": [
            {
                "url": "https://raw.githubusercontent.com/BiaPyX/BiaPy/master/biapy/config/templates/semantic_segmentation/2d_semantic_segmentation.yaml",
                "filename": "2d_semantic_segmentation.yaml",
            },
            {
                "url": "https://drive.google.com/uc?id=1DfUoVHf__xk-s4BWSKbkfKYMnES-9RJt",
                "filename": "fibsem_epfl_2D.zip",
            },
            {
                "url": "https://raw.githubusercontent.com/BiaPyX/BiaPy/master/biapy/config/templates/semantic_segmentation/3d_semantic_segmentation.yaml",
                "filename": "3d_semantic_segmentation.yaml",
            },
            {
                "url": "https://drive.google.com/uc?id=10Cf11PtERq4pDHCJroekxu_hf10EZzwG",
                "filename": "fibsem_epfl_3D.zip",
            },
            {
                "url": "https://drive.google.com/uc?id=1nta4FwJp2V9t3ThCn5TzAgSc60iqtriD",
                "filename": "lucchi_ome_zarr.zip",
            }
        ]
    },
    {
        "folder_name": "instance_seg",
        "data": [
            {
                "url": "https://raw.githubusercontent.com/BiaPyX/BiaPy/master/biapy/config/templates/instance_segmentation/2d_instance_segmentation.yaml",
                "filename": "2d_instance_segmentation.yaml",
            },
            {
                "url": "https://drive.google.com/uc?id=1b7_WDDGEEaEoIpO_1EefVr0w0VQaetmg",
                "filename": "Stardist_v2_2D.zip",
            },
            {
                "url": "https://github.com/stardist/stardist/releases/download/0.1.0/dsb2018.zip",
                "filename": "dsb2018.zip",
            },
            {
                "url": "https://raw.githubusercontent.com/BiaPyX/BiaPy/master/biapy/config/templates/instance_segmentation/3d_instance_segmentation.yaml",
                "filename": "3d_instance_segmentation.yaml",
            },
            {
                "url": "https://drive.google.com/uc?id=1fdL35ZTNw5hhiKau1gadaGu-rc5ZU_C7",
                "filename": "demo3D_3D.zip",
            },
            {
                "url": "https://zenodo.org/records/10973241/files/CartoCell.zip?download=1",
                "filename": "CartoCell.zip",
            },
            {
                "url": "https://drive.google.com/uc?id=1Ralex5SvYUZbXoDkWoaCjb6d_iWuuOHp",
                "filename": "snemi_zarr.zip",
            },
            {
                "url": "https://drive.google.com/uc?id=1xrSsK23-2KfxCanaNJD7dldewWboKIw5",
                "filename": "MitoEM_human_2d_toy_data.zip",
            },
            {
                "url": "https://drive.google.com/uc?id=1QGV0gP8N8B8-EmcAPNQAudr2dqXYzhss",
                "filename": "Conic.zip",
            },
            {
                "url": "https://raw.githubusercontent.com/BiaPyX/BiaPy/master/biapy/config/templates/instance_segmentation/2d_cellpose_sam.yaml",
                "filename": "2d_cellpose_sam.yaml",
            }
        ]
    },
    {
        "folder_name": "detection",
        "data": [
            {
                "url": "https://raw.githubusercontent.com/BiaPyX/BiaPy/master/biapy/config/templates/detection/2d_detection.yaml",
                "filename": "2d_detection.yaml",
            },
            {
                "url": "https://drive.google.com/uc?id=1pWqQhcWY15b5fVLZDkPS-vnE-RU6NlYf",
                "filename": "Stardist_v2_detection.zip",
            },
            {
                "url": "https://raw.githubusercontent.com/BiaPyX/BiaPy/master/biapy/config/templates/detection/3d_detection.yaml",
                "filename": "3d_detection.yaml",
            },
            {
                "url": "https://drive.google.com/uc?id=19P4AcvBPJXeW7QRj92Jh1keunGa5fi8d",
                "filename": "NucMM-Z_training.zip",
            },
            {
                "url": "https://drive.google.com/uc?id=1veBueUuYi_mWbSky_4mtzfKBpO00SvWR",
                "filename": "brainglobe_small_data.zip",
            },
            {
                "url": "https://upvehueus-my.sharepoint.com/:u:/g/personal/ignacio_arganda_ehu_eus/IQDcqg87-HIaTKsCdzT3_cyDAbNsr6WDiuvFsSfz_gisO-s?e=hcrpIG&download=1",
                "filename": "achucarro_data.zip",
            }
        ]
    },
    {
        "folder_name": "denoising",
        "data": [
            {
                "url": "https://raw.githubusercontent.com/BiaPyX/BiaPy/master/biapy/config/templates/denoising/2d_denoising.yaml",
                "filename": "2d_denoising.yaml",
            },
            {
                "url": "https://drive.google.com/uc?id=1ZCNBWkOJc4XOtfKHP7M0g1yIVzqtwS76",
                "filename": "Noise2Void_RGB.zip",
            },
            {
                "url": "https://raw.githubusercontent.com/BiaPyX/BiaPy/master/biapy/config/templates/denoising/3d_denoising.yaml",
                "filename": "3d_denoising.yaml",
            },
            {
                "url": "https://drive.google.com/uc?id=1OIjnUoJKdnbClBlpzk7V5R8wtoLont-r",
                "filename": "flywing3D.zip",
            },
            {
                "url": "https://upvehueus-my.sharepoint.com/:u:/g/personal/ignacio_arganda_ehu_eus/IQAdIV2dalIJSbKznwwmhbtOASlNWTUdztnGtLGTm33wchY?e=fXBaSy&download=1",
                "filename": "NAFNet_denoising_data.zip",
            }
        ]
    },
    {
        "folder_name": "sr",
        "data": [
            {
                "url": "https://raw.githubusercontent.com/BiaPyX/BiaPy/master/biapy/config/templates/super-resolution/2d_super-resolution.yaml",
                "filename": "2d_super_resolution.yaml",
            },
            {
                "url": "https://drive.google.com/uc?id=1rtrR_jt8hcBEqvwx_amFBNR7CMP5NXLo",
                "filename": "sr_data_2D.zip",
            },
            {
                "url": "https://raw.githubusercontent.com/BiaPyX/BiaPy/master/biapy/config/templates/super-resolution/3d_super-resolution.yaml",
                "filename": "3d_super_resolution.yaml",
            },
            {
                "url": "https://drive.google.com/uc?id=1TfQVK7arJiRAVmKHRebsfi8NEas8ni4s",
                "filename": "sr_data_3D.zip",
            }
        ]
    },
    {
        "folder_name": "ssl",
        "data": [
            {
                "url": "https://raw.githubusercontent.com/BiaPyX/BiaPy/master/biapy/config/templates/self-supervised/2d_self-supervised.yaml",
                "filename": "2d_self_supervision.yaml",
            },
            {
                "url": "https://drive.google.com/uc?id=1DfUoVHf__xk-s4BWSKbkfKYMnES-9RJt",
                "filename": "fibsem_epfl_2D.zip",
            },
            {
                "url": "https://drive.google.com/uc?id=1bLB-oYx0JFAvSGv1Fa0F-vK26U_HlPtQ",
                "filename": "test14_checkpoint.pth",
            },
            {
                "url": "https://raw.githubusercontent.com/BiaPyX/BiaPy/master/biapy/config/templates/self-supervised/3d_self-supervised.yaml",
                "filename": "3d_self_supervision.yaml",
            },
            {
                "url": "https://drive.google.com/uc?id=10Cf11PtERq4pDHCJroekxu_hf10EZzwG",
                "filename": "fibsem_epfl_3D.zip",
            }
        ]
    },
    {
        "folder_name": "classification",
        "data": [
            {
                "url": "https://raw.githubusercontent.com/BiaPyX/BiaPy/master/biapy/config/templates/classification/2d_classification.yaml",
                "filename": "2d_classification.yaml",
            },
            {
                "url": "https://drive.google.com/uc?id=15_pnH4_tJcwhOhNqFsm26NQuJbNbFSIN",
                "filename": "DermaMNIST_2D.zip",
            },
            {
                "url": "https://drive.google.com/uc?id=1m4_3UAgUsZ8FDjB4HyfA50Sht7_XkfdB",
                "filename": "butterfly_data.zip",
            },
            {
                "url": "https://raw.githubusercontent.com/BiaPyX/BiaPy/master/biapy/config/templates/classification/3d_classification.yaml",
                "filename": "3d_classification.yaml",
            },
            {
                "url": "https://drive.google.com/uc?id=1pypWJ4Z9sRLPlVHbG6zpwmS6COkm3wUg",
                "filename": "DermaMNIST_3D.zip",
            }
        ]
    },
    {
        "folder_name": "image_to_image",
        "data": [
            {
                "url": "https://raw.githubusercontent.com/BiaPyX/BiaPy/master/biapy/config/templates/image-to-image/2d_image-to-image.yaml",
                "filename": "2d_image_to_image.yaml",
            },
            {
                "url": "https://drive.google.com/uc?id=1L8AXNjh0_updVI3-v1duf6CbcZb8uZK7",
                "filename": "Dapi_dataset.zip",
            },
            {
                "url": "https://raw.githubusercontent.com/BiaPyX/BiaPy/master/biapy/config/templates/image-to-image/lightmycells/lightmycells_actin.yaml",
                "filename": "2d_image_to_image_light.yaml",
            },
            {
                "url": "https://drive.google.com/uc?id=1SU4u-bcM1ZaDzEYg-d8W3zP6Yq2o8eKV",
                "filename": "reduced_actin_lightmycells.zip",
            },
            {
                "url": "https://raw.githubusercontent.com/BiaPyX/BiaPy/master/biapy/config/templates/image-to-image/3d_image-to-image.yaml",
                "filename": "3d_image_to_image.yaml",
            },
            {
                "url": "https://drive.google.com/uc?id=1jL0bn2X3OFaV5T-6KR1g6fPDllH-LWzm",
                "filename": "Nuclear_Pore_complex_3D.zip",
            }
        ]
    },
    {
        # Trackastra's example sequences (subsets of CTC Fluo-N2DL-HeLa 02 and Fluo-N3DH-CHO 02), (T, (Z), Y, X)
        # stacks split into frames below
        "folder_name": "tracking",
        "data": [
            {
                "url": "https://raw.githubusercontent.com/weigertlab/trackastra/aa57a95160002e0fc70b915ab74178b39c99fd6a/trackastra/data/resources/Fluo-N3DH-CHO_02_img.tif",
                "filename": "Fluo-N3DH-CHO_02_img.tif",
            },
            {
                "url": "https://raw.githubusercontent.com/weigertlab/trackastra/aa57a95160002e0fc70b915ab74178b39c99fd6a/trackastra/data/resources/Fluo-N3DH-CHO_02_ERR_SEG.tif",
                "filename": "Fluo-N3DH-CHO_02_ERR_SEG.tif",
            },
            {
                "url": "https://raw.githubusercontent.com/weigertlab/trackastra/aa57a95160002e0fc70b915ab74178b39c99fd6a/trackastra/data/resources/Fluo_Hela_02_img.tif",
                "filename": "Fluo_Hela_02_img.tif",
            },
            {
                "url": "https://raw.githubusercontent.com/weigertlab/trackastra/aa57a95160002e0fc70b915ab74178b39c99fd6a/trackastra/data/resources/Fluo_Hela_02_ERR_SEG.tif",
                "filename": "Fluo_Hela_02_ERR_SEG.tif",
            },
        ]
    }
]


# ---------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------
def download_drive_file(drive_link, out_filename, attempts=5):
    """ Try a few times to download a file from Drive using gdown """
    for i in range(attempts):
        print(f"Trying to download {drive_link} (attempt {i+1})")
        try:
            gdown.download(drive_link, out_filename, quiet=True)
        except Exception as e:
            print(e)
            time.sleep(5)
        if os.path.exists(out_filename):
            break

def download_onedrive_file(drive_link, out_filename, attempts=5):
    for i in range(attempts):
        print(f"Trying to download {drive_link} (attempt {i+1})")
        try:
            response = requests.get(drive_link, stream=True)
            if response.status_code == 200:
                with open(out_filename, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
            else:
                print(f"Failed to download. Status code: {response.status_code}")
        except Exception as e:
            print(e)
            time.sleep(5)
        if os.path.exists(out_filename):
            break

def download_url_file(url, out_filename, attempts=5):
    """ Try a few times to download a file with urllib (used for Zenodo/GitHub raw links) """
    for i in range(attempts):
        print(f"Trying to download {url} (attempt {i+1})")
        try:
            urllib.request.urlretrieve(url, filename=out_filename)
        except Exception as e:
            print(e)
            time.sleep(5)
        if os.path.exists(out_filename):
            break

def check_bmz_file_created(last_lines, pattern_to_find):
    """
    Checks BMZ model creation. E.g. "Package path: *.zip"
    """
    for line in last_lines:
        if pattern_to_find in line and "zip" in line:
            return True
    return False

def check_bmz_weight_agreement(last_lines, pattern_to_find, gpu=None):
    """
    Checks that the exported BMZ package reproduces its test outputs. Instead of parsing bioimageio's validation
    message (its wording changes between versions), the package of the "Package path:" line is run again with
    bioimageio.core by ``bmz_reproducibility_script``, which reports the disagreeing output elements as JSON.
    Small numerical differences are accepted: it fails only if more than ``MAX_BMZ_DISAGREEMENT`` of the
    elements of an output disagree.

    ``pattern_to_find`` names the weights to run, e.g. "weights.pytorch_state_dict". The model runs on ``gpu``
    (id) if given, on the CPU otherwise.
    """
    package_lines = [line for line in last_lines if "Package path:" in line]
    if len(package_lines) == 0:
        print("BMZ agreement check: no 'Package path:' line found in the log")
        return False
    package = package_lines[-1].split("Package path:", 1)[1].strip()
    weight_format = pattern_to_find.split("weights.", 1)[-1]

    env = dict(os.environ)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    process = subprocess.run(
        [sys.executable, "-u", bmz_reproducibility_script, package, "--weight_format", weight_format,
         "--device", "cuda" if gpu is not None else "cpu"],
        capture_output=True, text=True, env=env,
    )
    result_lines = [line for line in process.stdout.splitlines() if line.startswith("BMZ_REPRODUCIBILITY ")]
    if process.returncode != 0 or len(result_lines) == 0:
        print(f"BMZ agreement check: could not run {package}:\n{process.stderr[-3000:]}")
        return False

    outputs = json.loads(result_lines[-1].split(" ", 1)[1])["outputs"]
    agreement = True
    for name, out in outputs.items():
        if "error" in out:
            print(f"BMZ agreement check: {out['error']}")
            agreement = False
        else:
            print(f"BMZ agreement check: output '{name}': {out['mismatched']} of {out['total']} elements disagree "
                  f"({100 * out['fraction']:.2f}%, max abs diff {out['max_abs_diff']:.3g})")
            if out["fraction"] > MAX_BMZ_DISAGREEMENT:
                agreement = False
    return agreement

def check_bmz_tags(last_lines, has, has_not):
    """Checks the tags of the BMZ package named in the log's "Package path:" line."""
    package_lines = [line for line in last_lines if "Package path:" in line]
    if len(package_lines) == 0:
        print("BMZ tags check: no 'Package path:' line found in the log")
        return False
    with ZipFile(package_lines[-1].split("Package path:", 1)[1].strip()) as z:
        tags = yaml.safe_load(z.read("rdf.yaml"))["tags"]
    print(f"BMZ tags: {tags}")
    return all(t in tags for t in has) and not any(t in tags for t in has_not)

def check_value(last_lines, pattern_to_find, ref_value, gt=True):
    """
    Checks just one value. E.g. 'Test Foreground IoU (merge patches): 0.45622628648145197' "
    """
    finished_good = False
    for line in last_lines:
        if pattern_to_find in line:
            val = float(line.split(' ')[-1].replace('\n',''))
            if gt and val >= ref_value:
                finished_good = True
            elif not gt and val < ref_value:
                finished_good = True
            break
    return finished_good

def check_DatasetMatching(last_lines, pattern_to_find, ref_value, gt=True, value_to_check=1, metric="f1"):
    """
    Check just one value that can appear more than once (control the one you want to check with 'value_to_check').
    E.g.:
        DatasetMatching(criterion='iou', thresh=0.3, fp=1262, tp=357, fn=78, precision=0.2205064854848672,
        recall=0.8206896551724138, accuracy=0.2103712433706541, f1=0.3476144109055501, n_true=435,
        n_pred=1619, mean_true_score=0.5633060849946121, mean_matched_score=0.6863813640690651,
        panoptic_quality=0.23859605352741603, by_image=False)
    """
    finished_good = False
    c = 1
    for line in last_lines:
        if pattern_to_find in line:
            if c == value_to_check:
                # The value may be printed wrapped by its NumPy type, e.g. 'f1=np.float64(0.34)' (NumPy >= 2)
                match = re.search(r'\b' + re.escape(metric) + r'=(?:np\.\w+\()?([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)', line)
                if match is None:
                    print(f"Could not find '{metric}' in: {line.strip()}")
                    break
                val = float(match.group(1))
                if gt and val >= ref_value:
                    finished_good = True
                elif not gt and val < ref_value:
                    finished_good = True
                break
            else:
                c += 1
    return finished_good

def check_ome_zarr(path, version, axes, levels):
    """
    Checks that 'path' is an OME-Zarr image of the version, axes (e.g. 'czyx') and number of resolution levels given.
    """
    try:
        if version == "0.5":
            with open(os.path.join(path, "zarr.json")) as f:
                ome = json.load(f)["attributes"]["ome"]
            found_version, multiscales = ome["version"], ome["multiscales"][0]
        else:
            with open(os.path.join(path, ".zattrs")) as f:
                multiscales = json.load(f)["multiscales"][0]
            found_version = multiscales["version"]
    except (OSError, KeyError, ValueError) as e:
        print(f"Could not read the OME-Zarr metadata of {path}: {e}")
        return False
    found_axes = "".join(a["name"] for a in multiscales["axes"])
    found_levels = [d["path"] for d in multiscales["datasets"]]
    print(f"OME-Zarr {found_version} image found in {path}: axes '{found_axes}', resolution levels {found_levels}")
    return (
        found_version == version
        and found_axes == axes
        and len(found_levels) == levels
        and all(os.path.isdir(os.path.join(path, p)) for p in found_levels)
    )

def check_not_in_log(test_info, pattern_to_find):
    """
    Checks that 'pattern_to_find' does not appear anywhere in the log (not only in its last lines, as the rest of
    checks), e.g. warnings printed when the model is built.
    """
    jobout_file = os.path.join(RESULTS_FOLDER, test_info["jobname"], test_info["jobname"] + "_1")
    with open(jobout_file, 'r') as logfile:
        for line in logfile:
            if pattern_to_find in line:
                print(f"Found in the log: {line.strip()}")
                return False
    return True

def check_finished(test_info):
    # get the last lines of the output file
    jobdir = os.path.join(RESULTS_FOLDER, test_info["jobname"])
    jobout_file = os.path.join(jobdir, test_info["jobname"]+"_1")
    logfile = open(jobout_file, 'r')
    last_lines = logfile.readlines()
    last_lines = last_lines[-min(300,len(last_lines)):]

    # Check if the final message appears there
    finished_good = False
    for line in last_lines:
        if "FINISHED JOB" in line:
            finished_good = True
            break
    logfile.close()

    return finished_good, last_lines

def print_result(finished_good, jobname, int_checks):
    # Print the final message to the user accordingly
    if all(finished_good):
        print(f"** {jobname} job: [OK] ({int_checks} internal checks passed)")
    else:
        print(f"** {jobname} job: [ERROR] ({sum(finished_good)} of {int_checks} internal checks passed)")


_used_master_ports = set()

def _get_free_master_port(low=1500, high=7000):
    """Return a port that is both unused by this session and not currently bound."""
    while True:
        port = int(np.random.randint(low=low, high=high, size=1)[0])
        if port in _used_master_ports:
            continue
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("", port))
            except OSError:
                continue
        _used_master_ports.add(port)
        return port


def runjob(test_info, yaml_file, gpus, bmz_by_command=False, bmz_package=None, reuse_original_bmz_config=False):
    """Runs the job of a test on the GPUs ``gpus`` (list of ids), with DDP if there is more than one."""
    multigpu = len(gpus) > 1
    ngpus = len(gpus)
    gpus = ",".join(gpus)
    # Declare the log file
    jobdir = os.path.join(RESULTS_FOLDER, test_info["jobname"])
    jobout_file = os.path.join(jobdir, test_info["jobname"]+"_1")
    os.makedirs(jobdir, exist_ok=True)
    logfile = open(jobout_file, 'w')
    
    # Run the process and wait until finishes
    os.chdir(BIAPY_FOLDER)
    print(f"Log: {jobout_file}")
    if bmz_by_command and bmz_package is not None:
        os.makedirs(BMZ_FOLDER, exist_ok=True)
        cmd = ["python", "-u"]
        if multigpu:
            cmd.extend(["-m", "torch.distributed.run", "--nproc_per_node="+str(ngpus),
                f"--master-port={_get_free_master_port()}"])
        cmd.extend([bmz_script, 
            "--code_dir", BIAPY_FOLDER,
            "--jobname", test_info["jobname"],
            "--config", yaml_file, 
            "--result_dir", RESULTS_FOLDER, 
            "--model_name", str(bmz_package.split(".")[:-1][0]),
            "--bmz_folder", BMZ_FOLDER,
            "--gpu", gpus
        ])

        if reuse_original_bmz_config:
            cmd += ["--reuse_original_bmz_config"]
    else:
        if multigpu:
            cmd = ["python", "-u", "-m", "torch.distributed.run", "--nproc_per_node="+str(ngpus),
                f"--master-port={_get_free_master_port()}", "main.py",
                "--config", yaml_file, "--result_dir", RESULTS_FOLDER, "--name", test_info["jobname"], "--run_id", "1",
                "--gpu", gpus]
        else:
            cmd = ["python", "-u", "main.py", "--config", yaml_file, "--result_dir", RESULTS_FOLDER, "--name",
                test_info["jobname"], "--run_id", "1", "--gpu", gpus]
            
    print(f"Command: {' '.join(cmd)}")
    print("Running job . . .")
    process = Popen(cmd, stdout=logfile, stderr=logfile)
    process.wait()

    logfile.close()

# Universal Data Preparation Loop
for category in DATASETS:
    target_folder = os.path.join(data_folder, category["folder_name"])
    os.makedirs(target_folder, exist_ok=True)
    
    for item in category["data"]:
        out_filename = os.path.join(target_folder, item["filename"])
        outpath, fextension = os.path.splitext(item["filename"])
        out_path = os.path.join(target_folder, outpath)

        # For zip archives check whether the extracted directory exists; for all other
        # files (yaml, pth, safetensors, …) check the file itself.
        existence_path = out_path if fextension == ".zip" else out_filename

        if not os.path.exists(existence_path):
            if fextension in ['.pth', '.safetensors']:
                os.makedirs(out_path, exist_ok=True)
                download_drive_file(item["url"], os.path.join(out_path, item["filename"]))
            else:
                url = item.get("url", "")
                if "onedrive" in url.lower() or "sharepoint" in url.lower():
                    download_onedrive_file(url, out_filename)
                elif "zenodo" in url.lower() or "raw.githubusercontent.com" in url.lower():
                    download_url_file(url, out_filename)
                else:
                    download_drive_file(url, out_filename)

                # Unzip if downloaded file is a zip archive
                if os.path.exists(out_filename) and fextension == ".zip":
                    with ZipFile(out_filename, 'r') as zip_ref:
                        zip_ref.extractall(out_path)
        else:
            print(f"Data already exists at {existence_path}, skipping download.")

for seq, subfolder, stack in (
    ("hela", "frames", "Fluo_Hela_02_img.tif"),
    ("hela", "masks", "Fluo_Hela_02_ERR_SEG.tif"),
    ("cho", "frames", "Fluo-N3DH-CHO_02_img.tif"),
    ("cho", "masks", "Fluo-N3DH-CHO_02_ERR_SEG.tif"),
):
    frames_dir = os.path.join(data_folder, "tracking", seq, subfolder)
    if not os.path.exists(frames_dir):
        os.makedirs(frames_dir)
        for t, frame in enumerate(tifffile.imread(os.path.join(data_folder, "tracking", stack))):
            tifffile.imwrite(os.path.join(frames_dir, f"t{t:03d}.tif"), frame)

# ---------------------------------------------------------
# 5. TEST EXECUTION LOOP
# ---------------------------------------------------------
test_results = []
skipped_tests = []
warned_tests = []
count_correct = 0

# Dynamic Loop: runs every test in all_test_info
for test_key, test_info in all_test_info.items():
    if not test_info.get("enable", True):
        print(f"Skipping {test_key} as it is not enabled.")
        continue
        
    print(f"\n==============================================")
    print(f"Running {test_key}: {test_info['description']}")
    print(f"==============================================")

    try:
        correct = True
        results = []
        
        # 0. Adapt paths and templates based on test info
        yaml_out_file = os.path.join(data_folder, test_info["yaml"])
        template_file = test_info["template_path"]
        
        # Load the base template
        with open(template_file, 'r') as f:
            biapy_config = yaml.safe_load(f)
            
        # Update with specific test modifications
        if "yaml_modifications" in test_info:
            biapy_config = update_nested_dict(biapy_config, test_info["yaml_modifications"])
            
        # Save the specific YAML for this test
        with open(yaml_out_file, 'w') as f:
            yaml.dump(biapy_config, f, default_flow_style=False)
        print(f"Generated specific config: {yaml_out_file}")

        # 1. Run the BiaPy Execution, on the GPUs free right now (skipped if there are none, so it neither crashes for
        # lack of memory nor disturbs the jobs running on them)
        gpus_free = free_gpus(CANDIDATE_GPUS, MAX_USED_MEMORY_MB)
        if len(gpus_free) == 0:
            print(f"** {test_info['jobname']} job: [SKIPPED] no free GPU at the moment:\n{gpu_report()}")
            skipped_tests.append(test_key)
            continue
        gpus_job = gpus_free[: MAX_GPUS if test_info.get("multigpu", True) else 1]
        print(f"Free GPUs: {gpus_free} ; using {gpus_job}")
        args = {
            "test_info": test_info,
            "yaml_file": yaml_out_file,
            "gpus": gpus_job,
            "bmz_by_command": test_info.get("bmz_by_command", False),
            "bmz_package": test_info.get("bmz_package", None),
            "reuse_original_bmz_config": test_info.get("reuse_original_bmz_config", False)
        }
        runjob(**args)
        
        # Verify BiaPy process finished successfully
        res, last_lines = check_finished(test_info)
        if not res:
            correct = False
            print("Internal check not passed: seems that it didn't finish")
        results.append(res)

        # 2. Dynamic Checking Loop
        int_checks = 1
        for checks in test_info["internal_checks"]:
            if checks["type"] == "regular":
                results.append(check_value(last_lines, checks["pattern"], checks["value"], checks["gt"]))
            elif checks["type"] == "DatasetMatching":
                results.append(check_DatasetMatching(last_lines, checks["pattern"], checks["value"], 
                                                     gt=checks["gt"], value_to_check=checks["nApparition"], 
                                                     metric=checks["metric"]))
            elif checks["type"] == "BMZ":
                results.append(check_bmz_file_created(last_lines, checks["pattern"]))
            elif checks["type"] == "BMZ_weight_agreement":
                results.append(check_bmz_weight_agreement(last_lines, checks["pattern"], gpu=gpus_job[0]))
            elif checks["type"] == "BMZ_tags":
                results.append(check_bmz_tags(last_lines, checks["has"], checks["has_not"]))
            elif checks["type"] == "OME-Zarr":
                results.append(check_ome_zarr(os.path.join(RESULTS_FOLDER, test_info["jobname"], checks["path"]),
                                              checks["version"], checks["axes"], checks["levels"]))
            elif checks["type"] == "file":
                results.append(os.path.exists(os.path.join(RESULTS_FOLDER, test_info["jobname"], checks["path"])))
            elif checks["type"] == "not_in_log":
                results.append(check_not_in_log(test_info, checks["pattern"]))

            int_checks += 1
            if not results[-1] and checks.get("warn_only", False):
                # Known issue outside BiaPy: reported, but the test does not fail because of it
                results[-1] = True
                warned_tests.append(test_key)
                print("WARNING: internal check not passed (warning only): {} {}\n{}".format(
                    checks.get("pattern", checks.get("path")), checks.get("value", ""), BMZ_CLIP_WARNING
                ))
            elif not results[-1]:
                correct = False
                print("Internal check not passed: {} {} {}".format(
                    checks.get("pattern", checks.get("path")), checks.get("gt", ""), checks.get("value", "")
                ))

        # 3. Print test results and append to main list
        print_result(results, test_info["jobname"], int_checks)
        test_results.append(correct)

    except Exception as e:
        print(f"An error occurred during {test_key} execution.")
        print(e)
        test_results.append(False)

# ---------------------------------------------------------
# 6. FINAL SUMMARY
# ---------------------------------------------------------
print("\nFinish tests!!")
for res in test_results:
    if res:
        count_correct += 1

print(f"Test passed: ({count_correct}/{len(test_results)})")
if warned_tests:
    print(f"Tests with warnings ({len(warned_tests)}): {', '.join(sorted(set(warned_tests)))}")
if skipped_tests:
    # Not run, so not known to pass: reported as a failure of the whole check
    print(f"Tests skipped as there was no free GPU ({len(skipped_tests)}): {', '.join(skipped_tests)}")

if count_correct == len(test_results) and not skipped_tests:
    sys.exit(0)
else:
    sys.exit(1)
