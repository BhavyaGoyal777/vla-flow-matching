# Lightweight VLA with Conditional Flow Matching

A SmolVLM-based imitation-learning policy for LIBERO. The pretrained vision-language model encodes the current camera views and instruction. A separate transformer action expert uses those features and the robot state to predict a 10-action chunk with conditional flow matching.

## Repository layout

```text
model/       VLM backbone, action expert, flow matching, policy
training/    trainer, checkpointing, offline validation, LIBERO evaluator
data/        LeRobot LIBERO loader and normalization
config.yaml  model, data, training, and rollout settings
train.py     training entry point
requirements.txt
tests/       CPU unit tests
```

Run commands from the repository root. `model/`, `data/`, and `training/` are the importable Python packages.

## Setup

Use Python 3.11 or 3.12 and `uv`:

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

Run the CPU tests with:

```bash
uv run --no-sync python -m pytest -q
```

## Data

The default config selects LIBERO-Spatial task 0, which maps to dataset task ID 34. It uses `observation.images.image` and `observation.images.image2`, an 8-value state, and 7-value actions. Episodes are split before action windows are made; normalization statistics are fit on training episodes only.

Inspect one episode and make its side-by-side video:

```bash
uv run --no-sync python -m data.libero --config config.yaml --output runs/inspection
```

## Training

Frozen VLM baseline:

```bash
uv run --no-sync python train.py --config config.yaml --lora false --output-dir runs/frozen
```

Text-plus-vision LoRA:

```bash
uv run --no-sync python train.py --config config.yaml --lora true --output-dir runs/lora
```

With LoRA enabled, `scope: text_and_vision` adapts attention projections in the text transformer and vision encoder. Use `scope: text_transformer` for the text-only comparison. The starting config uses batch size 4, gradient accumulation 4, and 10,000 optimizer updates; these settings are not tuned results. Override settings with `--set key=value`.

Training saves `latest/` at `save_every` and `best/` when validation improves. Checkpoints include action normalization statistics and, when enabled, the PEFT adapter.

## Evaluation

Offline validation runs during training every `eval_every` updates. LIBERO simulator evaluation requires the optional Linux dependencies:

```bash
uv pip install --python .venv/bin/python -e '.[sim]'
MUJOCO_GL=egl uv run --no-sync python -m training.evaluate \
  --checkpoint runs/frozen/best --suite libero_spatial --episodes 20 \
  --output runs/frozen/evaluation
```

A real LIBERO observation passed the pretrained backbone smoke check with features `[1, 2288, 960]`. The policy produced finite action chunks `[1, 10, 7]`; a one-update text-plus-vision LoRA checkpoint also reloaded and ran offline inference. These are integration checks, not benchmark results. No simulator success rate or full-training result has been measured.
