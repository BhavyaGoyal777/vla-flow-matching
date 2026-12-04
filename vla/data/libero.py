# ============================================================
# HOW THIS FILE WORKS
# ============================================================
#
# This file turns LIBERO recordings into examples where the model sees the
# present and must predict the next H controls. Inputs are configuration,
# LeRobot v3 metadata, numerical frame rows and videos. Output is train/valid
# batches with two RGB images, task text, state [B,8], actions [B,H,7], and a
# Boolean mask [B,H] marking which action slots came from the recording.
#
# 1. IDENTIFY REAL TASKS AND EPISODES
#    Pin the dataset revision. Check state/action widths and both camera keys
#    against metadata. Map each requested suite-local Spatial task number to
#    its instruction in LeRobot's task table; use the table's actual task_index
#    rather than assuming suite-local number equals dataset number. LeRobot v3
#    episode metadata does not store task names or IDs, so fetch the compact
#    data parquet files and read their episode_index/task_index columns to find
#    matching episodes. Inspection stops after the first match; training keeps
#    every match. LeRobot then reads selected numerical rows and decodes selected
#    videos lazily for requested frames.
#    For every episode, sort rows by frame_index, require a contiguous sequence
#    0..length-1 and one task_index, then store state/action tensors and source
#    row locations. No future image is decoded or given to a sample.
#
# 2. SPLIT BEFORE MAKING WINDOWS
#    Group episodes by task_index, shuffle each group with seed+task_index, and
#    reserve about val_fraction, but at least one episode, for validation. An
#    episode belongs to exactly one split. Concatenate unique state and action
#    frames from training episodes only. For each numeric dimension compute
#    mean and population standard deviation; replace std below std_floor by
#    the floor. Normalize with (value-mean)/std and save those statistics so
#    inference can later reverse action scaling with value*std+mean.
#
# 3. BUILD ONE EXAMPLE AT FRAME t
#    The index lists every (episode, t) pair. Fetch state[t] and decode only
#    the two video frames at that source row. Convert LeRobot float CHW images
#    in [0,1] to uint8 HWC RGB PIL; simulator uint8 HWC follows the same path.
#    Reject wrong ranges or channel counts so image preprocessing is not done
#    twice. Select actions[t:t+H] within this episode. Normalize existing
#    actions, put them at the start of a zero-filled [H,7] tensor and mark their
#    slots True. End-of-episode padding remains zero in normalized space; no
#    action from the next episode can leak into this example.
#
# 4. BATCH AND INSPECT
#    Keep raw image pairs and instructions in lists for the VLM processor.
#    Stack states, action chunks and masks as [B,8], [B,H,7], and [B,H]. Make
#    shuffled training and ordered validation loaders from the separate episode
#    lists. Return loaders, statistics and a report of revisions, mapping and
#    split IDs. Inspection decodes every frame of one episode, places the two
#    RGB views side by side into an MP4 at dataset FPS, plots action dimensions,
#    and saves a JSON report.
# ============================================================
"""Episode-safe LeRobot LIBERO windows and train-only normalization.

Only numerical columns are materialized. Camera frames are decoded lazily by
LeRobotDataset.__getitem__ for the current observation, never future frames.
"""
from dataclasses import dataclass, asdict
from pathlib import Path
import argparse
import json
import random

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader

# Official LIBERO task_order_index=0. Match language to dataset metadata, not global IDs.
SPATIAL_TASKS = [
    'pick up the black bowl between the plate and the ramekin and place it on the plate',
    'pick up the black bowl next to the ramekin and place it on the plate',
    'pick up the black bowl from table center and place it on the plate',
    'pick up the black bowl on the cookie box and place it on the plate',
    'pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate',
    'pick up the black bowl on the ramekin and place it on the plate',
    'pick up the black bowl next to the cookie box and place it on the plate',
    'pick up the black bowl on the stove and place it on the plate',
    'pick up the black bowl next to the plate and place it on the plate',
    'pick up the black bowl on the wooden cabinet and place it on the plate',
]


def rgb_image(value):
    """LeRobot float CHW [0,1] or simulator uint8 HWC -> RGB PIL, once."""
    if isinstance(value, Image.Image):
        return value.convert('RGB')
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    value = np.asarray(value)
    if value.ndim != 3:
        raise ValueError('Image must have three dimensions')
    if value.shape[0] == 3 and value.shape[-1] != 3:
        value = np.moveaxis(value, 0, -1)
    if value.shape[-1] != 3:
        raise ValueError('Expected three RGB channels')
    if np.issubdtype(value.dtype, np.floating):
        if not np.isfinite(value).all() or value.min() < 0 or value.max() > 1:
            raise ValueError('Floating images must be in [0,1], not pre-normalized')
        value = np.rint(value * 255).astype(np.uint8)
    elif value.dtype != np.uint8:
        raise ValueError('Integer images must be uint8')
    return Image.fromarray(np.ascontiguousarray(value)).convert('RGB')


@dataclass
class Statistics:
    state_mean: torch.Tensor
    state_std: torch.Tensor
    action_mean: torch.Tensor
    action_std: torch.Tensor

    @classmethod
    def fit(cls, episodes, std_floor):
        if std_floor <= 0 or not episodes:
            raise ValueError('Need training episodes and a positive std floor')
        states = torch.cat([episode['state'] for episode in episodes]).float()
        actions = torch.cat([episode['actions'] for episode in episodes]).float()
        if not torch.isfinite(states).all() or not torch.isfinite(actions).all():
            raise ValueError('Non-finite dataset values')
        return cls(states.mean(0), states.std(0, correction=0).clamp_min(std_floor),
                   actions.mean(0), actions.std(0, correction=0).clamp_min(std_floor))

    def normalize_state(self, value):
        return (value - self.state_mean.to(value)) / self.state_std.to(value)

    def normalize_action(self, value):
        return (value - self.action_mean.to(value)) / self.action_std.to(value)

    def denormalize_action(self, value):
        return value * self.action_std.to(value) + self.action_mean.to(value)

    def state_dict(self):
        return asdict(self)


def split_episodes(episodes, fraction, seed):
    """Deterministic per-task episode split before any windows or statistics."""
    if not 0 < fraction < 1:
        raise ValueError('val_fraction must be between 0 and 1')
    train, validation = [], []
    for task in sorted({episode['task_id'] for episode in episodes}):
        group = sorted([e for e in episodes if e['task_id'] == task], key=lambda e: e['id'])
        if len(group) < 2:
            raise ValueError(f'Task {task} needs at least two episodes for a leakage-free split')
        random.Random(seed + task).shuffle(group)
        count = max(1, min(len(group) - 1, round(len(group) * fraction)))
        validation.extend(group[:count])
        train.extend(group[count:])
    return train, validation


class ActionWindows(Dataset):
    def __init__(self, episodes, stats, horizon, source=None, camera_keys=None):
        self.episodes, self.stats, self.horizon = episodes, stats, horizon
        self.source, self.camera_keys = source, camera_keys
        if horizon <= 0:
            raise ValueError('Horizon must be positive')
        self.index = [(i, t) for i, ep in enumerate(episodes) for t in range(len(ep['actions']))]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        episode_index, frame = self.index[index]
        episode = self.episodes[episode_index]
        raw_actions = episode['actions'][frame:frame + self.horizon]
        count = len(raw_actions)
        actions = torch.zeros(self.horizon, raw_actions.shape[-1])
        actions[:count] = self.stats.normalize_action(raw_actions)
        if self.source is None:
            images = episode['images'][frame]
        else:
            row = self.source[episode['rows'][frame]]
            images = [rgb_image(row[key]) for key in self.camera_keys]
        return {'images': images, 'instruction': episode['instruction'],
                'state': self.stats.normalize_state(episode['state'][frame]),
                'actions': actions, 'action_valid': torch.arange(self.horizon) < count,
                'episode_id': episode['id'], 'frame_index': frame}


def collate_samples(samples):
    return {'images': [x['images'] for x in samples],
            'instructions': [x['instruction'] for x in samples],
            **{key: torch.stack([x[key] for x in samples])
               for key in ('state', 'actions', 'action_valid')}}


def load_episodes(config, max_episodes=None):
    from huggingface_hub import HfApi, snapshot_download
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    import pyarrow.parquet as pq
    data = config['data']
    if data['suite'] != 'libero_spatial':
        raise ValueError('v1 supports LIBERO-Spatial; add a verified task mapping for other suites')
    if any(t < 0 or t >= len(SPATIAL_TASKS) for t in data['task_ids']):
        raise ValueError('Suite-local task id out of range')
    if data['revision'] is None:
        data['revision'] = HfApi().dataset_info(data['repo_id']).sha
    # Separate cache directories by revision, avoiding accidental use of stale local metadata.
    root = Path(data['root'] or f".cache/libero/{data['revision']}")
    meta = LeRobotDatasetMetadata(data['repo_id'], root=root, revision=data['revision'])
    expected = {'observation.state': [config['expert']['state_dim']],
                'action': [config['expert']['action_dim']]}
    for key, shape in expected.items():
        if list(meta.features[key]['shape']) != shape:
            raise ValueError(f'{key} dimension differs from configuration')
    for key in data['camera_keys']:
        if key not in meta.features:
            raise ValueError(f'Missing camera {key}; available: {list(meta.features)}')
    if len(data['camera_keys']) != 2:
        raise ValueError('Exactly two cameras are required')
    mapping = {}
    # LeRobot v3 stores task text in the DataFrame index and task_index in a column.
    if meta.tasks is None or 'task_index' not in meta.tasks.columns:
        raise ValueError('LeRobot metadata has no task_index task table')
    task_to_index = {str(name).strip(): int(row['task_index'])
                     for name, row in meta.tasks.iterrows()}
    for local_id in data['task_ids']:
        instruction = SPATIAL_TASKS[local_id]
        if instruction not in task_to_index:
            raise ValueError(f'Cannot uniquely map task {local_id}: {instruction}')
        mapping[local_id] = {'dataset_task_id': task_to_index[instruction], 'instruction': instruction}
    # LeRobot v3 episode metadata has no task field. Read only the task_index
    # column from each referenced parquet file to map episodes to task IDs.
    target_task_ids = {entry['dataset_task_id'] for entry in mapping.values()}
    # Episode metadata does not contain task IDs. Fetch the compact numerical
    # parquet files together, then inspect task_index locally. Downloading one
    # tiny file at a time would require hundreds of serial network requests.
    snapshot_download(data['repo_id'], repo_type='dataset', revision=data['revision'],
                      local_dir=str(root), allow_patterns=['data/*/*.parquet'])
    selected = []
    seen_files = set()
    for episode in meta.episodes:
        data_key = (int(episode['data/chunk_index']), int(episode['data/file_index']))
        if data_key in seen_files:
            continue
        seen_files.add(data_key)
        chunk_index, file_index = data_key
        parquet_path = root / f'data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet'
        parquet = pq.read_table(parquet_path, columns=['episode_index', 'task_index'])
        rows = parquet.to_pydict()
        selected.extend(int(episode_id) for episode_id, task_id in
                        zip(rows['episode_index'], rows['task_index'])
                        if int(task_id) in target_task_ids)
        if max_episodes is not None and len(set(selected)) >= max_episodes:
            break
    selected = sorted(set(selected))
    if max_episodes is not None:
        if max_episodes <= 0:
            raise ValueError('max_episodes must be positive')
        selected = selected[:max_episodes]
    if not selected:
        raise ValueError('No matching episodes')
    source = LeRobotDataset(data['repo_id'], root=root, episodes=selected,
                           revision=data['revision'], video_backend=data['video_backend'])
    # Read parquet numerical columns; this path does not decode any videos.
    table = source.hf_dataset.with_format(None)
    columns = {key: table[key] for key in ('episode_index', 'frame_index', 'task_index',
                                         'observation.state', 'action')}
    episodes = []
    for episode_id in selected:
        rows = [i for i, value in enumerate(columns['episode_index']) if int(value) == episode_id]
        rows.sort(key=lambda i: int(columns['frame_index'][i]))
        if [int(columns['frame_index'][i]) for i in rows] != list(range(len(rows))):
            raise ValueError('Non-contiguous episode frames')
        task_ids = {int(columns['task_index'][i]) for i in rows}
        if len(task_ids) != 1:
            raise ValueError('An episode has multiple task IDs')
        task_id = next(iter(task_ids))
        instruction = next(v['instruction'] for v in mapping.values() if v['dataset_task_id'] == task_id)
        episodes.append({'id': episode_id, 'task_id': task_id, 'instruction': instruction, 'rows': rows,
                         'state': torch.tensor([columns['observation.state'][i] for i in rows]),
                         'actions': torch.tensor([columns['action'][i] for i in rows])})
    report = {'dataset_revision': data['revision'], 'fps': meta.fps, 'task_mapping': mapping,
              'camera_keys': data['camera_keys'], 'padding': 'zeros in normalized space',
              'episode_count': len(episodes), 'features': meta.features}
    return source, episodes, report


def build_loaders(config):
    source, episodes, report = load_episodes(config)
    train, val = split_episodes(episodes, config['data']['val_fraction'], config['seed'])
    stats = Statistics.fit(train, config['data']['std_floor'])
    report['train_episode_ids'] = [ep['id'] for ep in train]
    report['val_episode_ids'] = [ep['id'] for ep in val]
    train_set = ActionWindows(train, stats, config['expert']['horizon'], source, config['data']['camera_keys'])
    val_set = ActionWindows(val, stats, config['expert']['horizon'], source, config['data']['camera_keys'])
    generator = torch.Generator().manual_seed(config['seed'])
    kwargs = dict(batch_size=config['training']['batch_size'],
                  num_workers=config['training']['num_workers'], collate_fn=collate_samples)
    return (DataLoader(train_set, shuffle=True, generator=generator, **kwargs),
            DataLoader(val_set, shuffle=False, **kwargs), stats, report)


def inspect_data(config, output):
    """Save a side-by-side camera MP4, action plot and metadata for one episode."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import imageio.v2 as imageio
    source, episodes, report = load_episodes(config, max_episodes=1)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    episode = episodes[0]
    row = source[episode['rows'][0]]
    video_path = output / 'episode.mp4'
    fps = report['fps']
    with imageio.get_writer(video_path, fps=fps, codec='libx264', quality=8) as video:
        for source_row in episode['rows']:
            frame = source[source_row]
            views = [np.asarray(rgb_image(frame[key])) for key in config['data']['camera_keys']]
            video.append_data(np.concatenate(views, axis=1))
    figure, axes = plt.subplots(3, 1, figsize=(10, 12))
    for axis, key in zip(axes[:2], config['data']['camera_keys']):
        axis.imshow(rgb_image(row[key]))
        axis.set_title(key)
        axis.axis('off')
    axes[2].plot(episode['actions'].numpy())
    axes[2].legend([f'action {i}' for i in range(episode['actions'].shape[1])])
    axes[2].set_xlabel('Frame (action chunk starts at this frame)')
    figure.suptitle(episode['instruction'])
    figure.tight_layout()
    figure.savefig(output / 'episode.png')
    plt.close(figure)
    report['inspected_episode'] = episode['id']
    report['state_shape'] = list(episode['state'].shape)
    report['action_shape'] = list(episode['actions'].shape)
    report['video_path'] = str(video_path)
    report['video_fps'] = fps
    report['video_layout'] = 'main camera left, wrist camera right'
    (output / 'report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    import yaml
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='vla/config.yaml')
    parser.add_argument('--output', default='runs/inspection')
    args = parser.parse_args()
    inspect_data(yaml.safe_load(Path(args.config).read_text()), args.output)
