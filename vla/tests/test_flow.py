# ============================================================
# HOW THIS FILE WORKS
# ============================================================
# 1. Draw artificial action and noise chunks [2,3,7] and a validity mask.
#    Evaluate x_tau=(1-tau)*noise+tau*action at tau=0 and tau=1. Those endpoints
#    must equal noise and action, and their difference must equal action-noise.
#    Invalid slots must stay zero.
# 2. Give the loss a huge prediction error only at a padded action. It must
#    count and sum only seven valid coordinates, proving padding cannot dominate
#    the training objective.
# 3. Use an oracle that always predicts velocity 2. Starting from known noise,
#    ten Euler updates of size 1/10 should add 2 to every action coordinate.
#    This checks the inference time direction and integration step size.
# ============================================================
import torch
from vla.model.flow_matching import interpolate, masked_error, sample_actions


def test_endpoints_and_sign():
    actions, noise = torch.randn(2, 3, 7), torch.randn(2, 3, 7)
    valid = torch.tensor([[True, True, False], [True, True, True]])
    x0, velocity = interpolate(actions, noise, torch.zeros(2), valid)
    x1, _ = interpolate(actions, noise, torch.ones(2), valid)
    torch.testing.assert_close(x0[valid], noise[valid])
    torch.testing.assert_close(x1[valid], actions[valid])
    torch.testing.assert_close((x1 - x0)[valid], velocity[valid])
    assert (x0[~valid] == 0).all()


def test_masked_loss():
    target = torch.zeros(1, 2, 7)
    pred = torch.ones_like(target)
    pred[:, 1] = 1e6
    total, count = masked_error(pred, target, torch.tensor([[True, False]]))
    assert total.item() == count.item() == 7


def test_euler_oracle():
    class Oracle:
        horizon, action_dim = 3, 7
        def __call__(self, context, mask, state, x, tau):
            return torch.full_like(x, 2.0)
    x0 = torch.randn(2, 3, 7)
    result = sample_actions(Oracle(), None, None, torch.zeros(2, 8), steps=10, initial_noise=x0)
    torch.testing.assert_close(result, x0 + 2)
