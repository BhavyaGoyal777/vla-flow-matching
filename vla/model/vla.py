# ============================================================
# HOW THIS FILE WORKS
# ============================================================
#
# This file joins perception to action generation. It does not perform image
# preprocessing or simulator control itself; it connects their tensor outputs.
#
# 1. CONSTRUCT THE POLICY
#    Read expert dimensions, objective and Euler step count from configuration.
#    Build the randomly initialized action expert first, so frozen and LoRA
#    runs start its weights from the same seed. Then create or accept the image
#    and language backbone. The expert is the same architecture in both runs.
#
# 2. TRAINING CALL
#    Receive two images and an instruction per example, normalized state
#    [B,S], target actions [B,H,A], and validity mask [B,H]. Encode images and
#    text once into context [B,N,D] and its Boolean [B,N] padding mask. Send
#    context, state, actions and masks to flow_matching.loss_terms. In flow
#    mode it mixes demonstrated actions with Gaussian noise at random times,
#    asks the expert for velocity and returns squared-error sum plus the count
#    of valid action coordinates. The trainer divides by the count and updates
#    the expert and, if enabled, text attention LoRA weights. MSE mode sends
#    zero action queries and directly predicts the demonstrated chunk.
#
# 3. INFERENCE CALL
#    Receive current image pair, instruction and normalized state. Encode the
#    images/text once; reuse [B,N,D] context for every Euler step. The sampler
#    starts from Gaussian actions [B,H,A], repeatedly asks the expert for a
#    direction at the current flow time, and adds that direction divided by
#    the step count. MSE mode makes one direct prediction. Return normalized
#    [B,H,A] actions; the evaluator inverse-scales them before execution.
# ============================================================
"""Policy composition: encode once, then train or integrate the action expert."""
from torch import nn
from vla.model.action_expert import ActionExpert
from vla.model.backbone import Backbone
from vla.model.flow_matching import loss_terms, sample_actions


class VLA(nn.Module):
    def __init__(self, config, device='cpu', backbone=None):
        super().__init__()
        expert_config = dict(config['expert'])
        self.objective = expert_config.pop('objective')
        self.inference_steps = config['flow']['inference_steps']
        # Initialize expert BEFORE loading/wrapping backbone so frozen/LoRA use identical weights.
        self.expert = ActionExpert(context_dim=config['backbone']['hidden_size'],
            time_embedding_dim=config['flow']['time_embedding_dim'], **expert_config).to(device)
        self.backbone = backbone if backbone is not None else Backbone(config['backbone'], device)

    def encode(self, images, instructions):
        return self.backbone(images, instructions)

    def forward(self, batch, generator=None):
        context, mask = self.encode(batch['images'], batch['instructions'])
        return loss_terms(self.expert, context, mask, batch['state'], batch['actions'],
                          batch['action_valid'], objective=self.objective, generator=generator)

    def predict(self, images, instructions, state, generator=None):
        context, mask = self.encode(images, instructions)
        return sample_actions(self.expert, context, mask, state, steps=self.inference_steps,
                              generator=generator, objective=self.objective)
