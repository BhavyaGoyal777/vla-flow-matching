# ============================================================
# HOW THIS FILE WORKS
# ============================================================
#
# This file measures whether a saved policy finishes LIBERO-Spatial tasks.
# Inputs are a checkpoint, suite name, number of official start states per
# task, output path, and optional results from another policy for comparison.
#
# 1. LOAD THE POLICY AND BENCHMARK
#    Use EGL on headless Linux unless a renderer was already chosen. Load saved
#    config, expert weights, optional LoRA adapter and training-only means/stds.
#    Rebuild the matching Spatial benchmark and verify that each suite-local
#    task instruction agrees with the dataset mapping. Use its official task
#    step limit unless the checkpoint specifies an override. Reject requests
#    for more trials than available official initial states.
#
# 2. PREPARE ONE OBSERVATION
#    Reset one environment in relative action-control mode to a chosen official
#    initial state, with a fixed seed and configured stabilization no-op steps.
#    Read main and wrist uint8 HWC camera arrays. LeRobot's LIBERO processor
#    rotates both images 180 degrees and turns the robot's xyzw quaternion
#    into a three-value axis-angle rotation. Concatenate end-effector position
#    (3), rotation (3) and gripper positions (2) into state [1,8]. Convert the
#    images into RGB PIL and normalize state by (state-mean)/std from training.
#    These are the same input conventions used by the training data.
#
# 3. GENERATE AND EXECUTE ACTIONS
#    Warm up policy inference without advancing simulation. Then measure the
#    synchronized time to encode current images/text and sample one normalized
#    chunk [1,H,7]. In flow mode this starts from Gaussian noise and takes the
#    configured number of Euler steps. Reverse normalization using action
#    mean/std, reject non-finite values, clip only to the verified [-1,1]
#    controller bounds, and execute at most execute_steps actions. Read the
#    success signal after each step. If no terminal condition occurs, observe
#    the new scene and repeat; old queued actions are discarded at each replan.
#    Stop when success, termination, truncation or the task limit is reached.
#
# 4. RECORD AND SUMMARIZE TRIALS
#    Write task ID, start-state ID, seed, success, step count, timeout and how
#    often actions were clipped. Save GIFs for selected trials. For each task,
#    divide successes by trials and compute a 95% Wilson interval, which uses
#    a corrected binomial center and width so small trial counts are reported
#    honestly. Average task rates for the suite. Report p50/p95 policy latency
#    separately from simulator time and peak GPU memory. If another results
#    file is supplied, pair trials only when task/start/seed keys match exactly,
#    then count shared and one-sided successes. Save a JSON report for analysis.
# ============================================================
"""LIBERO rollouts with official initial states, synchronized latency and Wilson intervals."""
import argparse
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

from vla.data.libero import SPATIAL_TASKS, Statistics, rgb_image
from vla.model.vla import VLA
from vla.training.trainer import (autocast_context, read_checkpoint, resolve_precision,
                                   restore_weights, seed_everything)


def wilson_interval(successes, trials):
    if trials <= 0:
        raise ValueError('Need at least one trial')
    z = 1.959963984540054
    p = successes / trials
    denominator = 1 + z * z / trials
    middle = (p + z * z / (2 * trials)) / denominator
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denominator
    return [max(0.0, middle - half), min(1.0, middle + half)]


def prepare_observation(observation, camera_keys, stats, device):
    """Use installed LeRobot's 180-degree image rotation and xyzw -> axis-angle conversion."""
    from lerobot.processor.env_processor import LiberoProcessorStep
    robot = observation['robot_state']
    tensors = {'observation.robot_state': {
        'eef': {key: torch.as_tensor(robot['eef'][key]).unsqueeze(0) for key in ('pos', 'quat')},
        'gripper': {'qpos': torch.as_tensor(robot['gripper']['qpos']).unsqueeze(0)}}}
    for key in camera_keys:
        image = np.asarray(observation['pixels'][key.rsplit('.', 1)[-1]])
        tensors[key] = torch.from_numpy(image.copy()).permute(2, 0, 1).unsqueeze(0)
    processed = LiberoProcessorStep()._process_observation(tensors)
    images = [[rgb_image(processed[key][0]) for key in camera_keys]]
    state = processed['observation.state'].to(device)
    if state.shape != (1, 8):
        raise ValueError('Simulator state is not [1,8]')
    return images, stats.normalize_state(state)


def paired_comparison(current, previous):
    """Only compare identical task/init-state/seed trial keys."""
    def key(row):
        return row['task_id'], row['initial_state_id'], row['seed']
    left, right = {key(row): row['success'] for row in current}, {key(row): row['success'] for row in previous}
    if left.keys() != right.keys():
        raise ValueError('Paired runs must contain exactly the same tasks, initial states, and seeds')
    return {'trials': len(left), 'both_success': sum(left[k] and right[k] for k in left),
            'current_only': sum(left[k] and not right[k] for k in left),
            'previous_only': sum(right[k] and not left[k] for k in left),
            'success_rate_difference': sum(int(left[k]) - int(right[k]) for k in left) / len(left)}


@torch.no_grad()
def evaluate(checkpoint, suite_name, episodes, output, device_name=None, compare=None):
    # Linux headless default; an explicitly configured backend is preserved.
    if os.name == 'posix' and os.uname().sysname == 'Linux':
        os.environ.setdefault('MUJOCO_GL', 'egl')
    from libero.libero import benchmark
    from lerobot.envs.libero import LiberoEnv, TASK_SUITE_MAX_STEPS, get_task_init_states
    payload = read_checkpoint(checkpoint)
    config = payload['config']
    if suite_name != config['data']['suite'] or suite_name != 'libero_spatial':
        raise ValueError('Evaluation suite must match this checkpoint and the supported Spatial mapping')
    if episodes <= 0:
        raise ValueError('Episode count must be positive')
    device = torch.device(device_name or ('cuda' if torch.cuda.is_available() else 'cpu'))
    precision = resolve_precision(config, device)
    seed_everything(config['rollout']['seed'])
    policy = VLA(config, device)
    restore_weights(checkpoint, policy, payload)
    policy.eval()
    stats = Statistics(**payload['stats'])
    suite = benchmark.get_benchmark_dict()[suite_name](task_order_index=0)
    limit = config['rollout']['max_steps'] or TASK_SUITE_MAX_STEPS[suite_name]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    records, latencies = [], []
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    for task_id in config['data']['task_ids']:
        instruction = suite.get_task(task_id).language
        if instruction != SPATIAL_TASKS[task_id]:
            raise ValueError('Installed benchmark task order differs from dataset mapping')
        initial_states = get_task_init_states(suite, task_id)
        if episodes > len(initial_states):
            raise ValueError('Requested more trials than available official initial states')
        for initial_state_id in range(episodes):
            seed = config['rollout']['seed'] + task_id * 10000 + initial_state_id
            env = LiberoEnv(task_suite=suite, task_id=task_id, task_suite_name=suite_name,
                            obs_type='pixels_agent_pos', init_states=True, episode_index=initial_state_id,
                            num_steps_wait=config['rollout']['stabilization_steps'],
                            control_mode='relative', episode_length=limit)
            frames = []
            try:
                observation, _ = env.reset(seed=seed)
                if not np.all(env.action_space.low == -1) or not np.all(env.action_space.high == 1):
                    raise ValueError('Unexpected controller limits')
                generator = torch.Generator(device=device).manual_seed(seed)
                steps, success, terminated, truncated, clipped = 0, False, False, False, 0
                # Warmup does not advance simulation or consume the measured rollout RNG.
                images, state = prepare_observation(observation, config['data']['camera_keys'], stats, device)
                if not latencies:
                    with autocast_context(device, precision):
                        for _ in range(2):
                            policy.predict(images, [instruction], state,
                                           torch.Generator(device=device).manual_seed(seed))
                while steps < limit and not (success or terminated or truncated):
                    images, state = prepare_observation(observation, config['data']['camera_keys'], stats, device)
                    if device.type == 'cuda':
                        torch.cuda.synchronize(device)
                    start = time.perf_counter()
                    with autocast_context(device, precision):
                        normalized = policy.predict(images, [instruction], state, generator)
                    if device.type == 'cuda':
                        torch.cuda.synchronize(device)
                    latencies.append(time.perf_counter() - start)
                    chunk = stats.denormalize_action(normalized)[0].cpu().numpy()
                    if not np.isfinite(chunk).all():
                        raise FloatingPointError('Non-finite sampled action')
                    for action in chunk[:config['rollout']['execute_steps']]:
                        clipped += int(np.any((action < env.action_space.low) | (action > env.action_space.high)))
                        observation, _, terminated, truncated, info = env.step(
                            np.clip(action, env.action_space.low, env.action_space.high).astype(np.float32))
                        steps += 1
                        success = success or bool(info['is_success'])
                        if initial_state_id < config['rollout']['video_episodes']:
                            image_pair, _ = prepare_observation(observation, config['data']['camera_keys'], stats, device)
                            frames.append(image_pair[0][0])
                        if success or terminated or truncated or steps >= limit:
                            break
                record = {'task_id': task_id, 'instruction': instruction, 'initial_state_id': initial_state_id,
                          'seed': seed, 'success': success, 'steps': steps, 'terminated': bool(terminated),
                          'truncated': bool(truncated), 'timeout': steps >= limit and not success,
                          'stabilization_steps': config['rollout']['stabilization_steps'],
                          'clipped_action_steps': clipped}
                records.append(record)
                if frames:
                    # GIF needs no ffmpeg and retains exact simulator frames for inspection.
                    frames[0].save(output / f'task{task_id}_init{initial_state_id}_{"success" if success else "failure"}.gif',
                                   save_all=True, append_images=frames[1:], duration=100, loop=0)
                with (output / 'episodes.jsonl').open('a') as handle:
                    handle.write(json.dumps(record) + '\n')
            finally:
                env.close()
    tasks = {}
    for task_id in config['data']['task_ids']:
        results = [row for row in records if row['task_id'] == task_id]
        successes = sum(row['success'] for row in results)
        tasks[task_id] = {'successes': successes, 'trials': len(results),
                          'success_rate': successes / len(results),
                          'wilson_95': wilson_interval(successes, len(results))}
    report = {'tasks': tasks, 'suite_mean': float(np.mean([row['success_rate'] for row in tasks.values()])),
              'episodes': records, 'checkpoint': str(checkpoint), 'task_limit': limit,
              'latency_p50_ms': float(np.percentile(latencies, 50) * 1000),
              'latency_p95_ms': float(np.percentile(latencies, 95) * 1000), 'latency_batch_size': 1,
              'trainable_parameters': payload['metadata']['trainable_parameters'],
              'peak_gpu_memory_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else 0,
              'alignment': 'LeRobot processor conventions; demonstration reset replay has not been validated'}
    if compare:
        other = json.loads(Path(compare).read_text())
        report['paired_comparison'] = paired_comparison(records, other['episodes'])
    (output / 'results.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--suite', default='libero_spatial')
    parser.add_argument('--episodes', type=int, default=20)
    parser.add_argument('--output', default='runs/evaluation')
    parser.add_argument('--device', choices=['cpu', 'cuda'])
    parser.add_argument('--compare', help='Previous results.json with the same initial states and seeds')
    args = parser.parse_args()
    evaluate(args.checkpoint, args.suite, args.episodes, args.output, args.device, args.compare)


if __name__ == '__main__':
    main()
