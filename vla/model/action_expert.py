# ============================================================
# HOW THIS FILE WORKS
# ============================================================
#
# This network predicts the velocity that moves a whole noisy action chunk
# toward useful robot actions. B is batch size, N is context-token count,
# H is the number of future actions, A is action width, and W is model width.
# Defaults are D=960, S=8, H=10, A=7, W=256, with four blocks and eight heads.
#
# 1. RECEIVE AND CHECK INPUTS
#    Context [B,N,D] comes from the image-language backbone. Its Boolean mask
#    [B,N] marks real tokens. State [B,S] describes the current robot pose.
#    Noisy actions [B,H,A] are the current point on the noise-to-data path.
#    Flow time tau [B] says where each example lies on that path. An optional
#    Boolean mask [B,H] marks real actions near an episode boundary. Check the
#    dimensions and require at least one real context token per example.
#
# 2. REPRESENT FLOW TIME
#    For each tau, multiply by geometrically spaced frequencies and take sine
#    and cosine: [B] -> [B,time_embedding_dim]. The different frequencies let
#    the network distinguish nearby and distant times. A two-layer MLP maps
#    this code to [B,W]. The same time vector is added to every action token;
#    tau is generation time, not the robot's frame number.
#
# 3. BUILD STATE, CONTEXT AND ACTION TOKENS
#    A linear layer maps every context vector D -> W, giving [B,N,W]. Two
#    linear layers with GELU map state [B,S] -> [B,W], then insert one token
#    dimension to get [B,1,W]. Replace padded noisy actions by zeros, then map
#    every action A -> W to get [B,H,W]. Add a learned vector for each future
#    position and the time vector to those action tokens. The state remains a
#    separate token: it is NOT added to every action. Concatenate state and
#    actions to get [B,H+1,W]. Mark the state token valid; append action mask.
#
# 4. UPDATE TOKENS THROUGH EACH TRANSFORMER BLOCK
#    First normalize tokens. In bidirectional self-attention, learned linear
#    maps create queries, keys and values from the state/action tokens. Each
#    query scores every unmasked key by a scaled dot product; softmax turns the
#    scores into weights; weighted values let the state and all actions exchange
#    information. There is no causal mask. Add this result to the old tokens.
#    Next normalize again. Cross-attention makes queries from state/action
#    tokens and keys/values from context [B,N,W], so each action can select
#    relevant image and instruction information. Padded context keys receive
#    no weight. Add this result too. Finally normalize, run W -> ff_dim -> W
#    with GELU and dropout, and add that result. Repeat for all configured
#    blocks; each step keeps the tensor shape [B,H+1,W].
#
# 5. PREDICT VELOCITIES
#    Drop the state token, normalize the remaining [B,H,W], and map W -> A.
#    Zero outputs at padded slots. Return [B,H,A]. During training these values
#    are compared with the known direction from sampled noise to demonstrations.
#    During inference the flow sampler calls this network at successive times
#    and adds small velocity steps to the noisy actions.
# ============================================================
"""Bidirectional action-chunk transformer, conditioned on contextual VLM tokens."""
import math

import torch
from torch import nn


def sinusoidal_time(tau: torch.Tensor, dim: int) -> torch.Tensor:
    """[B] flow times -> [B,dim]; this is not robot-frame positional encoding."""
    if dim < 4 or dim % 2:
        raise ValueError("Time embedding dimension must be even and >= 4")
    frequencies = torch.exp(-math.log(10000.0) * torch.arange(
        dim // 2, device=tau.device, dtype=torch.float32) / (dim // 2 - 1))
    angles = tau.float()[:, None] * 1000.0 * frequencies[None]
    return torch.cat((angles.sin(), angles.cos()), dim=-1)


class ExpertBlock(nn.Module):
    def __init__(self, width: int, heads: int, ff_dim: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.norm3 = nn.LayerNorm(width)
        self.self_attn = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(width, ff_dim), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(ff_dim, width))

    def forward(self, tokens, context, token_valid, context_valid):
        query = self.norm1(tokens)
        tokens = tokens + self.self_attn(query, query, query,
                                        key_padding_mask=~token_valid, need_weights=False)[0]
        tokens = tokens + self.cross_attn(self.norm2(tokens), context, context,
                                         key_padding_mask=~context_valid, need_weights=False)[0]
        return tokens + self.ff(self.norm3(tokens))


class ActionExpert(nn.Module):
    def __init__(self, context_dim=960, state_dim=8, action_dim=7, horizon=10,
                 width=256, heads=8, layers=4, ff_dim=1024, dropout=0.0,
                 time_embedding_dim=256):
        super().__init__()
        if width % heads or min(horizon, layers, state_dim, action_dim) <= 0:
            raise ValueError("Invalid expert dimensions")
        if time_embedding_dim < 4 or time_embedding_dim % 2:
            raise ValueError("Time embedding dimension must be even and >= 4")
        self.horizon, self.action_dim = horizon, action_dim
        self.state_dim, self.context_dim = state_dim, context_dim
        self.time_embedding_dim = time_embedding_dim
        self.context_proj = nn.Linear(context_dim, width)
        self.state_proj = nn.Sequential(nn.Linear(state_dim, width), nn.GELU(), nn.Linear(width, width))
        self.action_proj = nn.Linear(action_dim, width)
        self.position = nn.Parameter(torch.randn(1, horizon, width) * 0.02)
        self.time_mlp = nn.Sequential(nn.Linear(time_embedding_dim, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList([ExpertBlock(width, heads, ff_dim, dropout) for _ in range(layers)])
        self.final_norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, action_dim)

    def forward(self, context, context_valid, state, noisy_actions, tau, action_valid=None):
        """C [B,N,D], s [B,S], x [B,H,A], tau [B] -> velocity [B,H,A].

        True means valid in public masks; MultiheadAttention uses the inverse.
        Invalid keys cannot influence valid queries in any transformer block.
        """
        batch = state.shape[0]
        if state.shape != (batch, self.state_dim) or noisy_actions.shape != (batch, self.horizon, self.action_dim):
            raise ValueError("State or action shape mismatch")
        if context.ndim != 3 or context.shape[0] != batch or context.shape[2] != self.context_dim:
            raise ValueError("Context shape mismatch")
        if context_valid.dtype != torch.bool or context_valid.shape != context.shape[:2]:
            raise ValueError("Context mask must be bool [B,N]")
        if not context_valid.any(dim=1).all() or tau.shape != (batch,):
            raise ValueError("Empty context row or invalid flow time shape")
        if action_valid is None:
            action_valid = torch.ones(batch, self.horizon, dtype=torch.bool, device=state.device)
        if action_valid.dtype != torch.bool or action_valid.shape != noisy_actions.shape[:2]:
            raise ValueError("Action mask must be bool [B,H]")
        # Cast inputs to parameter dtype; autocast may subsequently choose a lower precision.
        dtype = self.context_proj.weight.dtype
        context = self.context_proj(context.to(dtype))
        state_token = self.state_proj(state.to(dtype))[:, None]
        time = self.time_mlp(sinusoidal_time(tau, self.time_embedding_dim).to(dtype))[:, None]
        clean_input = noisy_actions.masked_fill(~action_valid[..., None], 0).to(dtype)
        action_tokens = self.action_proj(clean_input) + self.position + time
        tokens = torch.cat((state_token, action_tokens), dim=1)
        token_valid = torch.cat((torch.ones(batch, 1, dtype=torch.bool, device=state.device), action_valid), dim=1)
        for block in self.blocks:
            tokens = block(tokens, context, token_valid, context_valid)
        return self.output(self.final_norm(tokens[:, 1:])).masked_fill(~action_valid[..., None], 0)
