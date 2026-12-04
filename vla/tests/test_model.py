# ============================================================
# HOW THIS FILE WORKS
# ============================================================
# 1. Build a small expert and make artificial context [2,5,16], state [2,8],
#    action [2,3,7], flow time [2], and context/action validity masks.
# 2. Call the expert and require [2,3,7] output. Change only masked input
#    values to extreme numbers and require identical valid output; then compute
#    flow loss and require finite nonzero parameter gradients.
# 3. Hold one tiny batch, its Gaussian noise and its flow times fixed. Update
#    the expert 60 times and require large loss reduction; then draw fresh
#    random noise/time once to ensure gradients remain finite.
# 4. Read actual YAML dimensions, build the configured expert, run a full
#    [4,10,7] forward/backward/optimizer step, and sample with configured Euler
#    steps. Check final shape, FP32 dtype and finite values. These are synthetic
#    checks of shape and math, not real LIBERO success measurements.
# ============================================================
import torch
from vla.model.action_expert import ActionExpert
from vla.model.flow_matching import flow_loss


def small_expert():
    return ActionExpert(context_dim=16, width=32, heads=4, layers=2, ff_dim=64,
                        horizon=3, time_embedding_dim=16)


def test_forward_backward_and_padding_isolation():
    torch.manual_seed(42)
    model = small_expert()
    context, state, x = torch.randn(2, 5, 16), torch.randn(2, 8), torch.randn(2, 3, 7)
    cm = torch.tensor([[True, True, True, False, False]] * 2)
    am = torch.tensor([[True, True, False]] * 2)
    tau = torch.rand(2)
    output = model(context, cm, state, x, tau, am)
    assert output.shape == x.shape
    altered_context, altered_x = context.clone(), x.clone()
    altered_context[~cm], altered_x[~am] = 9999, -9999
    torch.testing.assert_close(output, model(altered_context, cm, state, altered_x, tau, am))
    loss = flow_loss(model, context, cm, state, x, am)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert sum(p.grad.abs().sum() for p in model.parameters()) > 0


def test_fixed_batch_overfit():
    torch.manual_seed(1)
    model = small_expert()
    context, state, actions = torch.randn(2, 4, 16), torch.randn(2, 8), torch.randn(2, 3, 7)
    cm, am = torch.ones(2, 4, dtype=torch.bool), torch.ones(2, 3, dtype=torch.bool)
    noise, tau = torch.randn_like(actions), torch.tensor([0.2, 0.7])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    losses = []
    for _ in range(60):
        optimizer.zero_grad()
        loss = flow_loss(model, context, cm, state, actions, am, noise=noise, tau=tau)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] * 0.1
    optimizer.zero_grad()
    flow_loss(model, context, cm, state, actions, am).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


def test_base_config_shapes_backward_and_sampling():
    """Exercise the actual configured expert, not just the reduced test model."""
    from pathlib import Path
    import yaml
    from vla.model.flow_matching import sample_actions

    config = yaml.safe_load((Path(__file__).parents[1] / "config.yaml").read_text())
    expert_config = dict(config["expert"])
    objective = expert_config.pop("objective")
    model = ActionExpert(context_dim=config["backbone"]["hidden_size"],
                         time_embedding_dim=config["flow"]["time_embedding_dim"],
                         **expert_config)
    batch, tokens = config["training"]["batch_size"], 17
    context = torch.randn(batch, tokens, config["backbone"]["hidden_size"])
    state = torch.randn(batch, expert_config["state_dim"])
    actions = torch.randn(batch, expert_config["horizon"], expert_config["action_dim"])
    context_valid = torch.ones(batch, tokens, dtype=torch.bool)
    context_valid[0, -3:] = False
    action_valid = torch.ones(batch, expert_config["horizon"], dtype=torch.bool)
    action_valid[0, -4:] = False
    output = model(context, context_valid, state, actions, torch.rand(batch), action_valid)
    assert output.shape == (4, 10, 7)
    loss = flow_loss(model, context, context_valid, state, actions, action_valid, objective=objective)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert sum(p.grad.abs().sum() for p in model.parameters()) > 0
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["training"]["expert_lr"])
    before = model.output.weight.detach().clone()
    optimizer.step()
    assert not torch.equal(before, model.output.weight)
    model.eval()
    sample = sample_actions(model, context, context_valid, state,
                            steps=config["flow"]["inference_steps"],
                            generator=torch.Generator().manual_seed(42))
    assert sample.shape == (4, 10, 7)
    assert sample.dtype == torch.float32 and torch.isfinite(sample).all()
