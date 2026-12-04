# ============================================================
# HOW THIS FILE WORKS
# ============================================================
#
# This is the command-line entrance to training. Inputs are a YAML config path,
# optional resume checkpoint, optional true/false LoRA switch, output path,
# device choice, and any --set nested.key=value overrides.
#
# 1. Parse options. Reject LoRA values other than true or false.
# 2. If resuming, use the checkpoint's saved config; otherwise parse YAML.
# 3. For every --set override, follow its dot-separated key through existing
#    dictionaries, parse the value as YAML, and reject unknown keys. Apply the
#    LoRA and output-directory options after the generic overrides.
# 4. Hand the resulting config to the trainer. It loads demonstrations,
#    creates [B,8] state and [B,H,7] action batches, trains the model and saves
#    checkpoints. This file does not compute gradients or sample actions.
# ============================================================
"""CLI: uv run python -m vla.train --config vla/config.yaml --lora false."""
import argparse
from pathlib import Path
import yaml
from vla.training.trainer import read_checkpoint, train


def parse_bool(value):
    if value.lower() not in ('true', 'false'):
        raise argparse.ArgumentTypeError('Use true or false')
    return value.lower() == 'true'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='vla/config.yaml')
    parser.add_argument('--lora', type=parse_bool)
    parser.add_argument('--output-dir')
    parser.add_argument('--resume')
    parser.add_argument('--device', choices=['cpu', 'cuda'])
    parser.add_argument('--set', action='append', default=[], metavar='KEY=VALUE',
                        help='Override an existing YAML key, e.g. training.max_steps=10')
    args = parser.parse_args()
    config = read_checkpoint(args.resume)['config'] if args.resume else yaml.safe_load(Path(args.config).read_text())
    for assignment in args.set:
        key, value = assignment.split('=', 1)
        target = config
        parts = key.split('.')
        for part in parts[:-1]:
            target = target[part]
        if parts[-1] not in target:
            parser.error(f'Unknown config key {key}')
        target[parts[-1]] = yaml.safe_load(value)
    if args.lora is not None:
        config['backbone']['lora']['enabled'] = args.lora
    if args.output_dir:
        config['training']['output_dir'] = args.output_dir
    train(config, args.resume, args.device)


if __name__ == '__main__':
    main()
