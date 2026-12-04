# ============================================================
# HOW THIS FILE WORKS
# ============================================================
#
# This file turns demonstration batches into model updates and saved runs.
# Inputs are the resolved YAML settings, an optional checkpoint to resume,
# and LeRobot data returned as images, task text, state [B,8], normalized
# actions [B,H,7], and a True=real-action mask [B,H].
#
# 1. PREPARE A RUN
#    Check supported objective, solver, normalization and positive step counts.
#    Choose CUDA if present, otherwise CPU. On CPU explicitly use FP32; on
#    CUDA require that requested BF16 is supported, or use requested FP16/FP32.
#    Seed Python, NumPy and PyTorch. Build training/validation loaders from
#    whole episodes and compute scales from training frames only. Build the
#    policy: the expert is always trainable; pretrained backbone weights stay
#    frozen; selected text and optional vision attention LoRA matrices are
#    trainable only when enabled.
#    Put the two sets of trainable weights in separate AdamW groups with their
#    configured learning rates. The warmup/cosine schedule changes those rates
#    after each successful optimizer update. Record versions, revisions, split
#    IDs, parameter counts, device and effective batch size.
#
# 2. MAKE ONE OPTIMIZER UPDATE
#    Fetch grad_accum_steps microbatches. Count all valid action coordinates
#    over those batches: sum(valid action slots)*7. For each microbatch, move
#    numeric tensors to the device and optionally enter CUDA autocast. The
#    policy converts image pairs and text to context [B,N,960], draws one flow
#    time per example plus Gaussian noise [B,H,7], and asks the expert to
#    predict the direction from noise to demonstration. Sum squared FP32 errors
#    only at valid positions. Divide each microbatch's sum by the total count
#    before backward, so long and padded chunks contribute in proportion to
#    their actual valid coordinates. The MSE objective instead predicts clean
#    actions from zero action queries.
#
# 3. APPLY THE UPDATE SAFELY
#    If FP16 is active, unscale gradients first. Reject any missing, NaN or
#    infinite trainable gradient, and require nonzero adapter gradients when
#    LoRA is on. Clip the joint gradient norm, run AdamW, update the FP16
#    scaler if used, then advance the learning-rate schedule. Log loss, gradient
#    norm, learning rate, throughput, elapsed time and peak GPU memory.
#
# 4. VALIDATE AND SAVE
#    At configured intervals, switch to evaluation mode and encode each held-
#    out batch once. With fixed random seeds, compute flow loss and sample
#    chunks. Compare sampled actions to demonstrations only in valid slots;
#    accumulate per-dimension absolute and squared errors in normalized units
#    and physical units (multiply error by saved action std). Average the
#    values and choose the best checkpoint by mean normalized action MAE.
#    Save expert weights, optimizer, schedule, scaler, step, RNG states,
#    statistics, config and metadata. With LoRA, save PEFT adapter weights
#    separately. Resume checks config, dataset split and statistics before
#    restoring state; the next loader begins a new shuffle, so resume data
#    order is documented as non-exact. Offline loss is only a diagnostic.
# ============================================================
"""Training, reproducible offline validation, and resumable adapter-only checkpoints."""
from contextlib import nullcontext
from pathlib import Path
import importlib.metadata
import json
import math
import os
import platform
import random
import subprocess
import time
import warnings

import numpy as np
import torch
import yaml

from vla.data.libero import Statistics, build_loaders
from vla.model.flow_matching import loss_terms, sample_actions
from vla.model.vla import VLA


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def validate_config(config):
    if config['flow']['solver'] != 'euler':
        raise ValueError('Only Euler integration is implemented')
    if config['expert']['objective'] not in ('flow_matching', 'mse'):
        raise ValueError('Unknown objective')
    if config['data']['normalization'] != 'zscore':
        raise ValueError('Only zscore normalization is implemented')
    if config['backbone']['cache_features']:
        raise ValueError('Set cache_features=false; caching is intentionally unsupported')
    if config['backbone']['dtype'] not in ('bf16', 'fp16', 'fp32'):
        raise ValueError('Unknown backbone dtype')
    if config['training']['precision'] not in ('bf16', 'fp16', 'fp32'):
        raise ValueError('Unknown training precision')
    if not 1 <= config['rollout']['execute_steps'] <= config['expert']['horizon']:
        raise ValueError('execute_steps must be between 1 and horizon')
    for key in ('batch_size', 'grad_accum_steps', 'max_steps', 'eval_every', 'save_every'):
        if config['training'][key] <= 0:
            raise ValueError(f'{key} must be positive')
    if config['training']['warmup_steps'] < 0 or config['training']['num_workers'] < 0:
        raise ValueError('Negative warmup_steps or num_workers')
    if not config['training']['validation_seeds'] or config['flow']['inference_steps'] <= 0:
        raise ValueError('Need validation seeds and positive inference steps')


def resolve_precision(config, device):
    """CPU is explicitly FP32. Unsupported CUDA BF16 raises rather than silently falling back."""
    if device.type == 'cpu':
        if config['training']['precision'] != 'fp32' or config['backbone']['dtype'] != 'fp32':
            print('CPU execution: explicitly resolving backbone and training precision to FP32')
        config['training']['precision'] = config['backbone']['dtype'] = 'fp32'
    elif device.type != 'cuda':
        raise ValueError('This research implementation supports CPU or CUDA only')
    if device.type == 'cuda':
        if 'bf16' in (config['training']['precision'], config['backbone']['dtype']) and not torch.cuda.is_bf16_supported():
            raise ValueError('BF16 unsupported; explicitly select fp16 or fp32 for both precision settings')
        if config['backbone']['dtype'] != config['training']['precision']:
            raise ValueError('Use matching backbone dtype and training precision on CUDA')
    return config['training']['precision']


def autocast_context(device, precision):
    if precision == 'fp32':
        return nullcontext()
    return torch.autocast(device_type=device.type,
                          dtype=torch.bfloat16 if precision == 'bf16' else torch.float16)


def move_batch(batch, device):
    return {key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()}


def make_optimizer(policy, config):
    expert = [p for p in policy.expert.parameters() if p.requires_grad]
    adapters = [p for p in policy.backbone.parameters() if p.requires_grad]
    names = [name for name, p in policy.backbone.named_parameters() if p.requires_grad]
    if any('lora_' not in name for name in names):
        raise ValueError('A non-adapter backbone parameter is trainable')
    if bool(adapters) != config['backbone']['lora']['enabled']:
        raise ValueError('Adapter configuration and trainable parameters disagree')
    groups = [{'params': expert, 'lr': config['training']['expert_lr'], 'name': 'expert'}]
    if adapters:
        groups.append({'params': adapters, 'lr': config['training']['lora_lr'], 'name': 'lora'})
    identities = [id(p) for group in groups for p in group['params']]
    if len(identities) != len(set(identities)):
        raise ValueError('Duplicate optimizer parameters')
    return torch.optim.AdamW(groups, weight_decay=config['training']['weight_decay'])


def make_scheduler(optimizer, warmup, max_steps):
    def multiplier(completed_updates):
        if completed_updates < warmup:
            return (completed_updates + 1) / max(1, warmup)
        progress = (completed_updates - warmup) / max(1, max_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def train_update(policy, batches, optimizer, scaler, device, precision, grad_clip):
    """One update, with exact valid-scalar weighting across all microbatches."""
    policy.train()
    optimizer.zero_grad(set_to_none=True)
    denominator = sum(int(batch['action_valid'].sum()) * batch['actions'].shape[-1] for batch in batches)
    if denominator == 0:
        raise ValueError('Training update contains no valid actions')
    total_loss = 0.0
    for batch in batches:
        batch = move_batch(batch, device)
        with autocast_context(device, precision):
            numerator, _ = policy(batch)
            loss = numerator / denominator
        scaler.scale(loss).backward()
        total_loss += float(loss.detach())
    scaler.unscale_(optimizer)
    parameters = [p for group in optimizer.param_groups for p in group['params']]
    if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters):
        raise FloatingPointError('Missing or non-finite trainable gradients; optimizer was not stepped')
    adapters = [p for name, p in policy.backbone.named_parameters() if p.requires_grad]
    # LoRA A gradients may be zero on the first update because B starts at zero.
    if adapters and not any(p.grad.abs().sum() > 0 for p in adapters):
        raise RuntimeError('All adapter gradients are zero')
    norm = torch.nn.utils.clip_grad_norm_(parameters, grad_clip, error_if_nonfinite=True)
    scaler.step(optimizer)
    scaler.update()
    return total_loss, float(norm)


@torch.no_grad()
def validate(policy, loader, stats, config, device):
    """Fixed-seed mean-of-sample errors, never best-of-N checkpoint selection."""
    policy.eval()
    dimension = config['expert']['action_dim']
    seeds = config['training']['validation_seeds']
    generators = [torch.Generator(device=device).manual_seed(seed) for seed in seeds]
    sample_generators = [torch.Generator(device=device).manual_seed(seed + 10000) for seed in seeds]
    total_loss, loss_count, count = 0.0, 0, 0
    sums = {key: torch.zeros(dimension, device=device) for key in
            ('normalized_mae', 'normalized_mse', 'physical_mae', 'physical_mse')}
    for raw in loader:
        batch = move_batch(raw, device)
        with autocast_context(device, config['training']['precision']):
            context, mask = policy.encode(batch['images'], batch['instructions'])
            for generator, sample_generator in zip(generators, sample_generators):
                numerator, denominator = loss_terms(policy.expert, context, mask, batch['state'],
                    batch['actions'], batch['action_valid'], objective=policy.objective, generator=generator)
                prediction = sample_actions(policy.expert, context, mask, batch['state'],
                    steps=policy.inference_steps, generator=sample_generator, objective=policy.objective)
                total_loss += float(numerator)
                loss_count += int(denominator)
                valid = batch['action_valid'][..., None]
                error = (prediction.float() - batch['actions']).masked_fill(~valid, 0)
                physical_error = error * stats.action_std.to(error)
                sums['normalized_mae'] += error.abs().sum((0, 1))
                sums['normalized_mse'] += error.square().sum((0, 1))
                sums['physical_mae'] += physical_error.abs().sum((0, 1))
                sums['physical_mse'] += physical_error.square().sum((0, 1))
                count += int(batch['action_valid'].sum())
    if not count:
        raise ValueError('Empty validation set')
    result = {key: (value / count).cpu().tolist() for key, value in sums.items()}
    result['loss'] = total_loss / loss_count
    result['mean_normalized_mae'] = sum(result['normalized_mae']) / dimension
    result['sampling_seeds'] = seeds
    return result


def runtime_metadata(policy, device):
    try:
        git_commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], stderr=subprocess.DEVNULL,
                                             text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        git_commit = None
    packages = ('torch', 'torchvision', 'transformers', 'peft', 'lerobot', 'numpy', 'huggingface-hub')
    names = {name: p.numel() for name, p in policy.named_parameters() if p.requires_grad}
    return {'versions': {name: importlib.metadata.version(name) for name in packages},
            'git_commit': git_commit, 'python': platform.python_version(), 'platform': platform.platform(),
            'device': str(device), 'hardware': torch.cuda.get_device_name(device) if device.type == 'cuda' else platform.processor(),
            'trainable_parameters': sum(names.values()), 'trainable_parameter_names': names,
            'total_parameters': sum(p.numel() for p in policy.parameters()),
            'lora_target_modules': getattr(policy.backbone, 'target_names', []),
            'resume_data_order': 'non-exact: resumes from a fresh shuffled epoch; RNG and optimizer restored'}


def save_checkpoint(path, policy, optimizer, scheduler, scaler, step, stats, config, metadata, best):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    if config['backbone']['lora']['enabled']:
        policy.backbone.model.save_pretrained(path / 'adapter', safe_serialization=True)
    payload = {'expert': policy.expert.state_dict(), 'optimizer': optimizer.state_dict(),
               'scheduler': scheduler.state_dict(), 'scaler': scaler.state_dict(), 'step': step,
               'stats': stats.state_dict(), 'config': config, 'metadata': metadata, 'best': best,
               'rng': {'python': random.getstate(), 'numpy': np.random.get_state(),
                       'torch': torch.get_rng_state(),
                       'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}}
    temporary = path / 'checkpoint.tmp'
    torch.save(payload, temporary)
    os.replace(temporary, path / 'checkpoint.pt')
    (path / 'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    (path / 'metadata.json').write_text(json.dumps(metadata, indent=2))


def read_checkpoint(path):
    # Optimizer/RNG checkpoints contain Python objects; only load trusted local runs.
    return torch.load(Path(path) / 'checkpoint.pt', map_location='cpu', weights_only=False)


def restore_weights(path, policy, payload):
    policy.expert.load_state_dict(payload['expert'])
    if payload['config']['backbone']['lora']['enabled']:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        set_peft_model_state_dict(policy.backbone.model,
                                  load_file(str(Path(path) / 'adapter' / 'adapter_model.safetensors')))


def restore_training(path, policy, optimizer, scheduler, scaler, payload):
    restore_weights(path, policy, payload)
    optimizer.load_state_dict(payload['optimizer'])
    scheduler.load_state_dict(payload['scheduler'])
    scaler.load_state_dict(payload['scaler'])
    rng = payload['rng']
    random.setstate(rng['python'])
    np.random.set_state(rng['numpy'])
    torch.set_rng_state(rng['torch'])
    if torch.cuda.is_available() and rng['cuda'] is not None:
        torch.cuda.set_rng_state_all(rng['cuda'])
    warnings.warn('Resume restores model/optimizer/RNG, but starts a new shuffled data epoch (non-exact order)')


def train(config, resume=None, device_name=None):
    validate_config(config)
    device = torch.device(device_name or ('cuda' if torch.cuda.is_available() else 'cpu'))
    precision = resolve_precision(config, device)
    seed_everything(config['seed'])
    output = Path(config['training']['output_dir'])
    output.mkdir(parents=True, exist_ok=True)
    train_loader, val_loader, stats, data_report = build_loaders(config)
    policy = VLA(config, device)
    optimizer = make_optimizer(policy, config)
    scheduler = make_scheduler(optimizer, config['training']['warmup_steps'], config['training']['max_steps'])
    scaler = torch.amp.GradScaler('cuda', enabled=precision == 'fp16')
    metadata = runtime_metadata(policy, device)
    metadata['data'] = data_report
    metadata['effective_batch_size'] = config['training']['batch_size'] * config['training']['grad_accum_steps']
    print(json.dumps(metadata, indent=2))
    (output / 'resolved_config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2))
    step, best = 0, float('inf')
    if resume:
        payload = read_checkpoint(resume)
        if payload['config'] != config:
            raise ValueError('Resume requires the saved resolved config (only output_dir may be changed via CLI before loading)')
        if payload['metadata']['data'] != data_report:
            raise ValueError('Dataset revision/split differs from checkpoint')
        for key, value in stats.state_dict().items():
            torch.testing.assert_close(value, payload['stats'][key])
        restore_training(resume, policy, optimizer, scheduler, scaler, payload)
        step, best = payload['step'], payload['best']
    iterator = iter(train_loader)
    started = time.perf_counter()
    prior_runtime = metadata.get('runtime_seconds', 0)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    while step < config['training']['max_steps']:
        batches = []
        for _ in range(config['training']['grad_accum_steps']):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(train_loader)
                batch = next(iterator)
            batches.append(batch)
        update_started = time.perf_counter()
        loss, grad_norm = train_update(policy, batches, optimizer, scaler, device,
                                      precision, config['training']['grad_clip'])
        scheduler.step()
        step += 1
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        log = {'step': step, 'loss': loss, 'grad_norm': grad_norm,
               'lr': [group['lr'] for group in optimizer.param_groups],
               'samples_per_second': sum(len(b['state']) for b in batches) / (time.perf_counter() - update_started)}
        improved = False
        if step % config['training']['eval_every'] == 0 or step == config['training']['max_steps']:
            log['validation'] = validate(policy, val_loader, stats, config, device)
            score = log['validation']['mean_normalized_mae']
            improved = score < best
            best = min(best, score)
        metadata['runtime_seconds'] = prior_runtime + time.perf_counter() - started
        metadata['peak_gpu_memory_bytes'] = torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else 0
        log['peak_gpu_memory_bytes'] = metadata['peak_gpu_memory_bytes']
        print(json.dumps(log))
        with (output / 'metrics.jsonl').open('a') as handle:
            handle.write(json.dumps(log) + '\n')
        if improved:
            save_checkpoint(output / 'best', policy, optimizer, scheduler, scaler, step, stats, config, metadata, best)
        if step % config['training']['save_every'] == 0 or step == config['training']['max_steps']:
            save_checkpoint(output / 'latest', policy, optimizer, scheduler, scaler, step, stats, config, metadata, best)
    return policy
