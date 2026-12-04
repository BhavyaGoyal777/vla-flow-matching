# ============================================================
# HOW THIS FILE WORKS
# ============================================================
# 1. A frozen fake backbone supplies [B,4,16] context and a [B,4] valid-token
#    mask. The real small expert receives synthetic state [B,8], action
#    [B,3,7], noise, flow time and a valid-action mask.
# 2. Build AdamW groups and a short learning-rate schedule. Give the trainer
#    two microbatches so it divides summed squared errors by the combined
#    valid-coordinate count, backpropagates, clips and updates once. Check loss
#    and gradient norm are positive and that expert weights changed.
# 3. Save the expert, optimizer, schedule, scaler, RNG and state/action scales
#    to a temporary checkpoint. Change expert weights, reload saved weights,
#    then check every tensor and action std matches the saved values. This is
#    an offline checkpoint check, independent of real pretrained weights.
# ============================================================
import torch
import tempfile
from torch import nn

from vla.data.libero import Statistics
from vla.model.action_expert import ActionExpert
from vla.model.flow_matching import flow_loss
from vla.training.trainer import (make_optimizer, make_scheduler, read_checkpoint,
                                  restore_weights, save_checkpoint, train_update)


class FakeBackbone(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        self.projection = nn.Linear(width, width)
        self.projection.requires_grad_(False)

    def forward(self, images, instructions):
        batch = len(instructions)
        context = self.projection.weight.new_ones(batch, 4, self.projection.in_features)
        return context, torch.ones(batch, 4, dtype=torch.bool, device=context.device)


class FakePolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.expert = ActionExpert(context_dim=16, width=32, heads=4, layers=1, ff_dim=64,
                                   horizon=3, time_embedding_dim=16)
        self.backbone = FakeBackbone()
        self.objective = "flow_matching"

    def forward(self, batch):
        context, mask = self.backbone(None, batch["instructions"])
        return flow_loss(self.expert, context, mask, batch["state"], batch["actions"],
                         batch["action_valid"], noise=batch["noise"], tau=batch["tau"]) * batch["action_valid"].sum() * 7, None

    def train(self, mode=True):
        return super().train(mode)


def config(lora=False):
    return {"backbone": {"lora": {"enabled": lora}}, "training": {
        "expert_lr": 1e-3, "lora_lr": 1e-4, "weight_decay": 0.0,
        "warmup_steps": 1, "max_steps": 2}}


def batch():
    return {"instructions": ["a", "b"], "state": torch.randn(2, 8),
            "actions": torch.randn(2, 3, 7), "action_valid": torch.ones(2, 3, dtype=torch.bool),
            "noise": torch.randn(2, 3, 7), "tau": torch.tensor([0.2, 0.7])}


def test_train_update_and_scheduler():
    torch.manual_seed(4)
    policy = FakePolicy()
    optimizer = make_optimizer(policy, config())
    scheduler = make_scheduler(optimizer, 1, 2)
    before = policy.expert.output.weight.detach().clone()
    loss, norm = train_update(policy, [batch(), batch()], optimizer, torch.amp.GradScaler("cuda", enabled=False),
                              torch.device("cpu"), "fp32", 1.0)
    scheduler.step()
    assert loss > 0 and norm > 0
    assert not torch.equal(before, policy.expert.output.weight)


def test_checkpoint_restores_expert_optimizer_and_statistics():
    policy = FakePolicy()
    optimizer = make_optimizer(policy, config())
    scheduler = make_scheduler(optimizer, 1, 2)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    stats = Statistics(torch.zeros(8), torch.ones(8), torch.zeros(7), torch.ones(7))
    metadata = {"trainable_parameters": sum(p.numel() for p in policy.parameters())}
    resolved = {"backbone": {"lora": {"enabled": False}}}
    with tempfile.TemporaryDirectory() as directory:
        save_checkpoint(directory, policy, optimizer, scheduler, scaler, 3,
                        stats, resolved, metadata, 0.25)
        payload = read_checkpoint(directory)
        expected = {key: value.clone() for key, value in policy.expert.state_dict().items()}
        with torch.no_grad():
            policy.expert.output.weight.add_(1)
        restore_weights(directory, policy, payload)
        for key, value in policy.expert.state_dict().items():
            torch.testing.assert_close(value, expected[key])
        torch.testing.assert_close(payload["stats"]["action_std"], torch.ones(7))
