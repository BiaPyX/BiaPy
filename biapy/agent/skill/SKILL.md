---
name: biapy
description: >-
  Train or apply deep-learning models to microscopy and other biomedical images with BiaPy: semantic and instance
  segmentation, detection, denoising, super-resolution, self-supervised learning, classification and image to image,
  in 2D and 3D. Use it whenever a task on such images can be solved with one of these workflows, even if BiaPy is
  not named, and before creating a BiaPy configuration.
---

# Working with BiaPy

Use BiaPy's MCP tools when they are available, and follow the order their instructions give; otherwise the same
steps exist as `biapy` commands (`biapy -h`, then `biapy <command> -h`; e.g. the tool inspect_image is
`biapy inspect-image`). A job is one YAML configuration, run by BiaPy itself: no other package is needed, also for
the pretrained models of its templates.

## Choosing
Having labels doesn't by itself mean you should train:
- **A trained model is given** (a BiaPy checkpoint or a BioImage Model Zoo model): apply it, don't retrain. With
  labels, evaluate it on them.
- **A model to improve** with labels: fine-tune it from its weights instead of training from scratch.
- **Labels, and a pretrained model that fits the task**: apply it first and evaluate it on the labels; train only
  if it is not good enough.
- **Labels, and no model that fits**: train with `create_config`. Keep some labeled images apart to test on.
- **No labels**: a pretrained model (a template or the BioImage Model Zoo). If none fits, say so and what would be
  needed (e.g. some labeled images) instead of switching to other software.
- **Unclear whether to train or only predict**: ask the user, or say which you chose and why.

## Configuration keys you will need
What each key means and its allowed values: the comment above it in `biapy/config/config.py` (in the installed
package).
- Phases: `TRAIN.ENABLE`, `TEST.ENABLE`. Metrics against labels: `DATA.TEST.LOAD_GT` and `DATA.TEST.GT_PATH`.
- Apply or fine-tune a BiaPy model, also one you have just trained: `MODEL.LOAD_CHECKPOINT: True` and
  `PATHS.CHECKPOINT_FILE` (the `.pth` file in the job's `checkpoints` folder); to fine-tune, also
  `TRAIN.ENABLE: True`. A BioImage Model Zoo model: `MODEL.SOURCE: "bmz"` and `MODEL.BMZ.SOURCE_MODEL_ID`.
- Validation: taken from the training data by default (`DATA.VAL.FROM_TRAIN`, `DATA.VAL.SPLIT_TRAIN`).
- Remove small or odd objects after instance segmentation or detection:
  `TEST.POST_PROCESSING.MEASURE_PROPERTIES.ENABLE: True` and its `REMOVE_BY_PROPERTIES` (`PROPS`, `VALUES`,
  `SIGNS`, e.g. `[['npixels']]`, `[[50]]`, `[['lt']]`).
- Don't enable options that the template or `create_config` left off unless their comment says they fit your model
  and data: some only work with some architectures and fail when the job runs, not in `plan`.

## Rules
- **Look at the data before choosing anything.** `inspect_image` on one image, and on one label if there are any:
  how it is read as 2D and as 3D, its axes, channels and type. Don't assume the first axis is spatial: it can be
  channels or Z. Count the images, see which sets exist (train, validation, test) and whether there are labels.
- **Change the configuration as little as possible.** What `create_config` plans and what the templates set already
  work together. Every other change needs a reason you saw in the data or in a result; write it down. Changes made
  "to improve it" often make the job much slower or worse.
- **`plan` before every run**, also when you change a configuration or reuse one for prediction; and **a short run
  first**: `create_config` with `quick`, or predict on 1-2 images. Check its output, then do the real run.
- **Mind the time.** Aim for good results in as little time as possible. Get a complete first result early and keep
  it, then improve it. After a few epochs, estimate from `job_status` how long the job will take (time per epoch ×
  epochs), and check whether the GPU is busy (e.g. `nvidia-smi`). If it is slow, find out why before waiting: the
  speed can often be raised without changing the result, by loading the data in memory (`DATA.TRAIN.IN_MEMORY`,
  `DATA.VAL.IN_MEMORY`), with more data-loading workers (`SYSTEM.NUM_WORKERS`) when the GPU waits for the data, or a
  larger batch when GPU memory is left. If it would still take too long, stop it and train less (fewer
  `TRAIN.EPOCHS`, or fewer patches per epoch with `DATA.TRAIN.REPLICATE`). Do other work while a job runs.
- **When a job fails**: read its error (`job_status`) and decide whether it comes from the configuration, the data,
  the environment or the hardware (e.g. out of GPU memory). Make the smallest change that fixes it, `plan` again and
  retry with a short run. If you can't fix it, report the error and what you tried instead of switching to other
  software.
- **Judge the results.** A job that finished is not necessarily good: read the warnings of `inspect_results` and look
  at some predictions next to their images. To measure a trained model, test it on labeled images it was not
  trained on, as different from the training ones as the images it will be applied to. In training, a validation
  loss going up while the training loss goes down means overfitting.
- **Don't overwrite**: give each run a new `name` or `run_id` unless asked to repeat one.
- **Clean up.** Keep everything, `result_dir` included, in your working directory.

## Reporting
Say which workflow you used and why; whether you trained, fine-tuned or applied a pretrained model, and which one;
the configuration file and the changes you made to it with their reason; where the results are; the metrics and what
you checked by eye; and the warnings and limitations. Keep the configurations of the runs you report.

## Where to look
- A workflow's data format and options: its page in the documentation, https://biapy.readthedocs.io/en/latest/llms.txt.
- A configuration key: its comment in `biapy/config/config.py`.
