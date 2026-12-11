"""BiaPy.predict: progress reported after each step of the patches' prediction (predict_batches_in_test), and its checks."""

from types import SimpleNamespace

import numpy as np
import torch

from biapy.engine.base_workflow import Base_Workflow


def test_progress_after_each_batch():
    calls = []
    wf = SimpleNamespace(
        cfg=SimpleNamespace(TEST=SimpleNamespace(AUGMENTATION=False), TRAIN=SimpleNamespace(BATCH_SIZE=2)),
        model_call_func=lambda x: torch.as_tensor(x).permute(0, 3, 1, 2),
        axes_order_back=(0, 2, 3, 1),
        dtype=np.float32,
        stats={"patch_by_batch_counter": 0},
        test_progress=lambda done, total: calls.append((done, total)),
    )
    x = np.random.rand(5, 4, 4, 1).astype(np.float32)
    pred = Base_Workflow.predict_batches_in_test(wf, x, None)
    assert calls == [(1, 3), (2, 3), (3, 3)]
    assert np.allclose(pred, x)

    wf.test_progress = None
    Base_Workflow.predict_batches_in_test(wf, x, None)


def test_predict_without_gt_when_loading_gt():
    import pytest
    from yacs.config import CfgNode as CN

    from biapy._biapy import BiaPy

    cfg = CN({"DATA": {"TEST": {"LOAD_GT": True, "USE_VAL_AS_TEST": False}},
              "PROBLEM": {"TYPE": "SEMANTIC_SEG", "SELF_SUPERVISED": {"PRETEXT_TASK": "crappify"}}})
    bp = SimpleNamespace(cfg=cfg, workflow=SimpleNamespace(use_gt=True))
    with pytest.raises(ValueError, match="'DATA.TEST.LOAD_GT' is enabled, so predict\\(\\) needs the ground truth"):
        BiaPy.predict(bp, np.zeros((8, 8, 1)))
