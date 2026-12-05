# ============================================================
# HOW THIS FILE WORKS
# ============================================================
#
# This file defines both the learning target and the sampling rule for actions.
# B examples each contain H future actions with A control values: [B,H,A].
# The expert also receives context [B,N,D], a context mask [B,N], and state
# [B,S]; those inputs tell it what scene and robot condition the actions.
#
# 1. MAKE A TRAINING EXAMPLE
#    For each example draw one tau uniformly between 0 and 1. Draw independent
#    standard Gaussian noise e with the same shape as clean normalized actions
#    a. Form x_tau=(1-tau)*e+tau*a. At tau=0 this is pure noise; at tau=1 it is
#    the demonstration. Differentiating this straight line gives target
#    velocity a-e, so its sign must point from noise to data. The tau value
#    broadcasts over all H actions and A coordinates in one example.
#
# 2. HANDLE SHORT EPISODE ENDS AND MEASURE ERROR
#    The [B,H] validity mask marks action slots that actually exist. Set both
#    noisy input and target velocity to zero at invalid slots. Ask the expert
#    for predicted velocity [B,H,A], subtract the target in FP32, square each
#    difference, and ignore invalid positions. Return summed squared error and
#    count=(number of valid slots)*A. The trainer divides sums by counts so
#    examples with more padding do not receive the same weight as full chunks.
#    A helper also returns this quotient directly for simple uses.
#
# 3. OPTIONAL DIRECT-PREDICTION BRANCH
#    If objective is "mse", feed an all-zero action query and all-zero flow
#    time to the same expert. Compare its [B,H,A] output with clean actions
#    using the same mask and error calculation. Reject unknown objectives.
#
# 4. GENERATE AN ACTION CHUNK
#    With gradients disabled, draw Gaussian x_0 [B,H,A], unless a starting
#    noise tensor was supplied. For K positive Euler steps, set tau=k/K, ask
#    the expert for velocity at the current x, and update x=x+velocity/K in
#    FP32. K such steps approximate the continuous equation dx/dtau=v from
#    time zero to one. Return normalized x_1 [B,H,A]. The MSE branch instead
#    makes one prediction from zero queries. The policy later reverses action
#    normalization before sending controls to LIBERO.
# ============================================================
"""Conditional flow matching with time 0 = noise, time 1 = demonstration."""
import torch


def interpolate(actions, noise, tau, action_valid):
    """Straight conditional path and its positive-time velocity, both [B,H,A]."""
    valid = action_valid[..., None]
    time = tau.float()[:, None, None]
    x = (1 - time) * noise.float() + time * actions.float()
    return x.masked_fill(~valid, 0), (actions.float() - noise.float()).masked_fill(~valid, 0)


def masked_error(prediction, target, action_valid):
    """Return FP32 SSE and valid scalar count for exact accumulation weighting."""
    if prediction.shape != target.shape or action_valid.shape != target.shape[:2]:
        raise ValueError("Loss shapes do not agree")
    if action_valid.dtype != torch.bool:
        raise ValueError("Loss validity mask must be bool")
    error = (prediction.float() - target.float()).masked_fill(~action_valid[..., None], 0)
    return error.square().sum(), action_valid.sum() * target.shape[-1]


def loss_terms(expert, context, context_valid, state, actions, action_valid,
               objective="flow_matching", generator=None, noise=None, tau=None):
    batch = actions.shape[0]
    if objective == "flow_matching":
        if tau is None:
            tau = torch.rand(batch, device=actions.device, generator=generator)
        if noise is None:
            noise = torch.randn(actions.shape, device=actions.device, generator=generator)
        x, target = interpolate(actions, noise, tau, action_valid)
    elif objective == "mse":
        x, target = torch.zeros_like(actions), actions
        tau = torch.zeros(batch, device=actions.device)
    else:
        raise ValueError(f"Unknown objective: {objective}")
    prediction = expert(context, context_valid, state, x, tau, action_valid)
    return masked_error(prediction, target, action_valid)


def flow_loss(expert, context, context_valid, state, actions, action_valid, **kwargs):
    numerator, denominator = loss_terms(expert, context, context_valid, state, actions, action_valid, **kwargs)
    return numerator / denominator.clamp_min(1)


@torch.no_grad()
def sample_actions(expert, context, context_valid, state, steps=10, generator=None,
                   objective="flow_matching", initial_noise=None):
    """Euler integration in FP32. Context must already be encoded exactly once."""
    if steps <= 0:
        raise ValueError("Euler steps must be positive")
    shape = (state.shape[0], expert.horizon, expert.action_dim)
    if objective == "mse":
        return expert(context, context_valid, state, torch.zeros(shape, device=state.device),
                      torch.zeros(shape[0], device=state.device)).float()
    if objective != "flow_matching":
        raise ValueError(f"Unknown objective: {objective}")
    x = (torch.randn(shape, device=state.device, generator=generator) if initial_noise is None
         else initial_noise.to(device=state.device, dtype=torch.float32).clone())
    if x.shape != shape:
        raise ValueError("Initial noise shape mismatch")
    for index in range(steps):
        tau = torch.full((shape[0],), index / steps, device=state.device)
        x = x + expert(context, context_valid, state, x, tau).float() / steps
    return x
