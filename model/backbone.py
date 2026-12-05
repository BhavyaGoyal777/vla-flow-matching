# ============================================================
# HOW THIS FILE WORKS
# ============================================================
#
# This file gives the action network a numerical description of the current
# images and task instruction. It never predicts action text or vocabulary
# logits. B is batch size, N is processed token count, D is text width (960).
#
# 1. LOAD AND CHECK THE PRETRAINED MODEL
#    Read model ID, revision, width, dtype and LoRA settings. If no model was
#    injected for testing, resolve a commit hash, load its image/text processor
#    and pretrained SmolVLM, then keep only its multimodal base. On CPU load
#    FP32; otherwise use the chosen FP32/BF16/FP16 dtype. Verify its language
#    width equals D and freeze all pretrained parameters. Reject unsupported
#    feature caching or LoRA scopes instead of silently ignoring them.
#
# 2. OPTIONAL TEXT AND VISION ATTENTION ADAPTERS
#    When LoRA is on, inspect full module names and select only linear q_proj,
#    k_proj, v_proj and o_proj inside text_model attention layers. For
#    text_and_vision scope, also match q/k/v/out_proj in each vision encoder
#    attention layer. Match complete paths so similarly named modules elsewhere
#    stay untouched. PEFT adds small A and B matrices beside each frozen
#    projection. Keep the vision encoder in training mode only when its adapters
#    are enabled; keep the frozen connector in evaluation mode. With LoRA off,
#    keep the entire backbone in evaluation mode during policy training.
#    If configured, gradient checkpointing saves selected layer activations
#    and recomputes them during backpropagation, trading extra compute for less
#    GPU memory. This is especially useful when both encoders have adapters.
#
# 3. PREPARE EACH CURRENT OBSERVATION
#    Receive exactly two RGB images and one instruction per batch item. Build
#    a chat prompt with main-image marker, wrist-image marker, then task text.
#    The processor converts text to token IDs, images to pixel tensors, and
#    pads sequences to a common N while making attention_mask [B,N]. Transfer
#    integer IDs and image tensors to the model device; cast floating pixels
#    to model dtype. SmolVLM's vision encoder converts image patches to vectors,
#    merges them at image-token positions, and its text layers mix these vectors
#    with instruction tokens. The processor and model own those internal patch
#    counts; this wrapper checks the resulting token count instead of assuming
#    one image token per image.
#
# 4. RETURN CONTEXT FOR ACTIONS
#    Frozen mode runs under no_grad to save memory. LoRA mode preserves the
#    gradient path into adapters. Disable generation cache, run the base model,
#    select its final hidden state or requested intermediate layer, and confirm
#    shape [B,N,D] matches the Boolean attention mask [B,N]. Every row must
#    have a real token. Return both tensors for the action expert's attention.
# ============================================================
"""SmolVLM contextual features with optional text and vision PEFT adapters."""
from contextlib import nullcontext
import re

import torch
from torch import nn

PROMPT = "Perform the following robot task: {instruction}"


def resolve_text_attention_linear_names(model, projections):
    """Match complete paths on the multimodal base, never vision suffixes."""
    pattern = re.compile(r"text_model\.layers\.\d+\.self_attn\.(" +
                         "|".join(re.escape(x) for x in projections) + r")$")
    names = [name for name, module in model.named_modules()
             if pattern.fullmatch(name) and isinstance(module, nn.Linear)]
    if not names or set(name.rsplit('.', 1)[-1] for name in names) != set(projections):
        raise ValueError("Cannot resolve all text attention projections in this backbone")
    return names


def resolve_vision_attention_linear_names(model, projections):
    """Match only q/k/v/out projections inside the SmolVLM vision encoder."""
    pattern = re.compile(r"vision_model\.encoder\.layers\.\d+\.self_attn\.({})$".format(
        "|".join(re.escape(name) for name in projections)))
    names = [name for name, module in model.named_modules()
             if pattern.fullmatch(name) and isinstance(module, nn.Linear)]
    if not names or set(name.rsplit('.', 1)[-1] for name in names) != set(projections):
        raise ValueError("Cannot resolve all vision attention projections in this backbone")
    return names


class Backbone(nn.Module):
    def __init__(self, config, device, *, model=None, processor=None):
        super().__init__()
        self.config = config
        self.lora_enabled = config['lora']['enabled']
        self.feature_layer = config['feature_layer']
        if config['cache_features']:
            raise ValueError("Feature caching is not enabled in this implementation; set cache_features=false")
        self.lora_scope = config['lora']['scope']
        if self.lora_scope not in ('text_transformer', 'text_and_vision'):
            raise ValueError("LoRA scope must be text_transformer or text_and_vision")
        if model is None:
            from huggingface_hub import HfApi
            from transformers import AutoProcessor, SmolVLMForConditionalGeneration
            revision = config['revision']
            if revision is None or not re.fullmatch(r'[0-9a-f]{40}', revision):
                revision = HfApi().model_info(config['model_id'], revision=revision).sha
            config['revision'] = revision
            dtype = torch.float32 if torch.device(device).type == 'cpu' else {
                'fp32': torch.float32, 'bf16': torch.bfloat16, 'fp16': torch.float16}[config['dtype']]
            processor = AutoProcessor.from_pretrained(config['model_id'], revision=revision)
            # Retain only the multimodal base. Its forward does not allocate vocabulary logits.
            model = SmolVLMForConditionalGeneration.from_pretrained(
                config['model_id'], revision=revision, dtype=dtype).model
        if model.config.text_config.hidden_size != config['hidden_size']:
            raise ValueError("Configured hidden_size does not match model text width")
        self.processor = processor
        model.requires_grad_(False)
        self.target_names = []
        if self.lora_enabled:
            from peft import LoraConfig, get_peft_model
            lora = config['lora']
            self.target_names = resolve_text_attention_linear_names(model, lora['target_modules'])
            if self.lora_scope == 'text_and_vision':
                self.target_names.extend(resolve_vision_attention_linear_names(
                    model, lora['vision_target_modules']))
            if lora.get('gradient_checkpointing', False):
                if not hasattr(model, 'gradient_checkpointing_enable'):
                    raise ValueError('This backbone does not support gradient checkpointing')
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={'use_reentrant': False})
            model = get_peft_model(model, LoraConfig(r=lora['rank'], lora_alpha=lora['alpha'],
                                    lora_dropout=lora['dropout'], target_modules=self.target_names,
                                    bias='none'))
        self.model = model.to(device)
        self.train(False)

    def train(self, mode=True):
        super().train(mode)
        if not self.lora_enabled:
            self.model.eval()
        else:
            base = self.model.get_base_model()
            if self.lora_scope == 'text_and_vision':
                base.vision_model.train(mode)
            else:
                base.vision_model.eval()
            base.connector.eval()
        return self

    def forward(self, images, instructions):
        """Two RGB images per example -> all contextual tokens [B,N,D], mask [B,N]."""
        if len(images) != len(instructions) or any(len(pair) != 2 for pair in images):
            raise ValueError("Expected a main/wrist image pair for each instruction")
        prompts = []
        for instruction in instructions:
            messages = [{'role': 'user', 'content': [
                {'type': 'image'}, {'type': 'image'},
                {'type': 'text', 'text': PROMPT.format(instruction=instruction)}]}]
            prompts.append(self.processor.apply_chat_template(messages, tokenize=False,
                                                               add_generation_prompt=True))
        inputs = self.processor(text=prompts, images=images, padding=True, return_tensors='pt')
        parameter = next(self.model.parameters())
        inputs = {key: value.to(device=parameter.device,
                  dtype=parameter.dtype if value.is_floating_point() else value.dtype)
                  for key, value in inputs.items()}
        with nullcontext() if self.lora_enabled else torch.no_grad():
            outputs = self.model(**inputs, use_cache=False, return_dict=True,
                                 output_hidden_states=self.feature_layer != -1)
        # hidden_states[0] is the embedding output; positive k means after block k.
        features = (outputs.last_hidden_state if self.feature_layer == -1
                    else outputs.hidden_states[self.feature_layer])
        mask = inputs['attention_mask'].bool()
        if features.shape[:2] != mask.shape or features.shape[-1] != self.config['hidden_size']:
            raise ValueError("Backbone token/mask/width mismatch")
        if not mask.any(dim=1).all():
            raise ValueError("Empty contextual sequence")
        return features, mask
