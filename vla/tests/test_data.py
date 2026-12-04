# ============================================================
# HOW THIS FILE WORKS
# ============================================================
# 1. Make synthetic episodes whose frame t has eight state values, seven action
#    values, an ID, a task number and two placeholder images. Offsets make
#    different recordings easy to distinguish.
# 2. Shuffle and split whole episodes at a fixed seed. Check training and
#    validation IDs do not overlap. Fit per-coordinate means and stds from
#    training episodes and check the std floor prevents division by zero.
# 3. Build H=4 action windows. At the final frame of a two-frame episode,
#    exactly one action may be real; three positions must be zero with False
#    validity bits. The following window must start the next episode.
# 4. Collate two examples and check [B,8] state, [B,H,7] actions and Boolean
#    mask shapes, which is the numerical interface consumed by the trainer.
# ============================================================
import torch

from vla.data.libero import ActionWindows, Statistics, collate_samples, split_episodes


def make_episode(identifier, task_id, length, offset=0.0):
    state = torch.arange(length * 8, dtype=torch.float32).reshape(length, 8) + offset
    actions = torch.arange(length * 7, dtype=torch.float32).reshape(length, 7) + offset
    return {
        "id": identifier,
        "task_id": task_id,
        "instruction": f"task {task_id}",
        "state": state,
        "actions": actions,
        "images": [[None, None] for _ in range(length)],
    }


def test_episode_split_and_training_only_statistics():
    episodes = [make_episode(i, 0, 4, i * 100) for i in range(5)]
    train, validation = split_episodes(episodes, 0.2, 42)
    assert {episode["id"] for episode in train}.isdisjoint({episode["id"] for episode in validation})
    stats = Statistics.fit(train, 0.001)
    assert stats.state_mean.max() < 300
    assert stats.action_std.min() >= 0.001


def test_windows_pad_without_crossing_episode():
    episodes = [make_episode(0, 0, 2), make_episode(1, 0, 3, 100)]
    stats = Statistics.fit(episodes, 0.001)
    dataset = ActionWindows(episodes, stats, horizon=4)
    # Last frame of episode 0 has exactly one valid action, and padding is zero.
    sample = dataset[1]
    assert sample["episode_id"] == 0
    assert sample["frame_index"] == 1
    assert sample["action_valid"].tolist() == [True, False, False, False]
    assert torch.equal(sample["actions"][1:], torch.zeros(3, 7))
    assert dataset[2]["episode_id"] == 1
    batch = collate_samples([dataset[0], dataset[1]])
    assert batch["state"].shape == (2, 8)
    assert batch["actions"].shape == (2, 4, 7)
    assert batch["action_valid"].dtype == torch.bool
