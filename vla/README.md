# Lightweight VLA with Conditional Flow Matching

This repository contains an independently trained, SmolVLM-inspired policy. A
frozen or LoRA-adapted SmolVLM backbone provides contextual image and language
tokens; a new bidirectional transformer action expert predicts a velocity field
for 10-step, 7-dimensional LIBERO action chunks.

The current implementation is organized as:

```text
vla/
├── model/       # backbone, action expert, flow matching, policy
├── training/    # trainer, validation, checkpointing, LIBERO evaluation
├── data/        # LeRobot LIBERO metadata, episode splits, windows, stats
├── config.yaml
├── train.py
├── requirements.txt
└── tests/
```

## Setup

Use Python 3.11 and uv:

```bash
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -r vla/requirements.txt
```

The checked environment uses PyTorch 2.10.0, torchvision 0.25.0,
Transformers 4.57.6, PEFT 0.22.0, LeRobot 0.4.4, and the LeRobot v3.0
dataset format. `uv pip check` should report no conflicts.

## Tests and smoke checks

The offline tests do not download model weights, video data, or MuJoCo:

```bash
uv run --no-sync python -m pytest -q
```

They verify flow-path endpoints and sign, masked padding, Euler integration,
episode-safe windows and train-only statistics, expert shapes and gradients,
configured dimensions, a fixed-batch overfit, and frozen versus LoRA backbone
gradients. The current CPU suite has eleven passing tests. A tiny randomly
initialized SmolVLM also passes the feature extraction and PEFT target-resolution
smoke check. The pretrained model and dataset have since passed one-example
integration checks; full simulator evaluation still requires Linux LIBERO.

The pretrained `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` backbone was
downloaded and run once on CPU with one real LIBERO observation (main and wrist
images plus its instruction). The resolved model revision was
`4cde9d208e19519c36917aa170fffc7e381aa0ad`; the returned contextual features
had shape `[1, 2288, 960]`, the attention mask had shape `[1, 2288]`, and all
feature values were finite. This is a setup smoke check only, not a training or
task-performance result. `num2words` is listed as a dependency because the
installed Transformers SmolVLM processor requires it.

The full policy was also run once without training, using that VLM output and
the randomly initialized flow-matching action expert. With the default 10 Euler
steps it returned a finite normalized action chunk of shape `[1, 10, 7]`,
matching one example, a 10-action horizon, and 7 control values per action.
These random actions only verify model wiring and tensor dimensions; they are
not usable robot commands or a performance result.

A one-update CPU training smoke check also passed on frame 0 of LIBERO episode
1272 with LoRA disabled. It used one real sample, FP32, and updated the 4.67M
parameter action expert with finite loss (`2.386`) and gradient norm (`31.08`).
This check skipped validation and checkpoint saving; one update is not a trained
policy or a measure of learning progress.

The action expert also passed a fixed-example overfit check on the same
observation: with cached frozen VLM features, fixed Gaussian noise, fixed flow
time `0.5`, and 100 expert-only updates, flow loss fell from `2.4235` to
`0.000334`. No checkpoint was saved. This confirms the expert can fit one
real-data flow-matching target; it does not test generalization, stochastic
noise coverage, or simulator success.

A wider diagnostic overfit check used 12 evenly spaced frames from episode
1272, microbatch size 1, and gradient accumulation over 4 samples per update.
The VLM features, Gaussian noise, and per-frame flow times were fixed; after 100
expert updates, the valid-coordinate mean flow loss fell from `2.4680` to
`0.01124` (99.54% reduction). This is still one episode and one task, and no
checkpoint was saved; it checks optimization over several observations but not
generalization or rollout performance.

Text-plus-vision LoRA is now supported and selected by
`scope: text_and_vision` when `--lora true` is used. On the downloaded backbone, this
matched 128 text attention projections under
`text_model.layers.*.self_attn.{q,k,v,o}_proj` and 48 vision projections under
`vision_model.encoder.layers.*.self_attn.{q,k,v,out}_proj`. Set the scope to
`text_transformer` to run the text-only condition.

The joint adapter path passed an actual one-update CPU training and checkpoint
reload check on episode 1272, frame 0. One update trained 6,894,599 parameters
(expert plus adapters); both text and vision adapter weights received updates.
The saved checkpoint is `runs/vision_lora_smoke/checkpoint`. Reloaded inference
returned finite `[1, 10, 7]` actions. Offline comparison against that same
training frame reported mean normalized action MAE `0.993` and physical MAE
`0.350`. This is a one-update training-frame diagnostic, not held-out evaluation
or simulator success. The report is in
`runs/vision_lora_smoke/offline_evaluation.json`.

## Data inspection

The loader resolves the actual dataset revision and task table before selecting
episodes. LeRobot v3 episode metadata omits task IDs, so it reads the compact
parquet `episode_index` and `task_index` columns to map the requested task to
episodes. It fetches the parquet files together, then asks LeRobot to load the
selected episode videos. The default dataset uses `observation.images.image` and
`observation.images.image2`, 8-dimensional state, 7-dimensional actions, and
10 FPS. Splits are deterministic by episode and task, and statistics use only
training episodes.

```bash
uv run --no-sync python -m vla.data.libero \
  --config vla/config.yaml --output runs/inspection
```

This downloads metadata and one selected episode when they are not cached. It
writes a side-by-side MP4 of the full episode, a frame/action plot, and a JSON
shape and split report.

## Training

```bash
uv run --no-sync python -m vla.train \
  --config vla/config.yaml --lora false --output-dir runs/frozen

uv run --no-sync python -m vla.train \
  --config vla/config.yaml --lora true --output-dir runs/lora
```

Useful overrides are supplied as `--set key=value`, for example
`--set training.max_steps=10 --set data.root=/data/libero`. CPU execution
explicitly resolves precision to FP32. CUDA BF16 and FP16 are selected only
when explicitly supported; unsupported precision raises an error.

Each run records resolved configuration, package versions, dataset revision,
task-to-dataset mapping, episode IDs, trainable parameter names, runtime,
hardware, and peak GPU memory. `best/` and `latest/` checkpoints include the
expert, optimizer, scheduler, scaler, RNG state, normalization statistics, and
LoRA adapter when enabled.

## LIBERO evaluation

The evaluator follows the installed LeRobot LIBERO adapter: relative control,
official initial states, stabilization no-op steps, image rotation, quaternion
to axis-angle conversion, suite task limits, action clipping, success versus
timeout, GIFs for selected episodes, Wilson intervals, and p50/p95 policy
latency.

```bash
MUJOCO_GL=egl uv run --no-sync python -m vla.training.evaluate \
  --checkpoint runs/frozen/best --suite libero_spatial --episodes 20 \
  --output runs/frozen/evaluation
```

The simulator dependency is Linux-only. No benchmark result is included in
this repository until a full rollout has actually run.

Known limitations: v1 supports LIBERO-Spatial task IDs and two cameras only;
feature caching is intentionally disabled; resume restores model, optimizer,
scheduler, scaler, and RNG state but starts a fresh shuffled data epoch; the
demonstration-action replay alignment check still needs a real simulator run.
