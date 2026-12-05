# ============================================================
# HOW THIS FILE WORKS
# ============================================================
# 1. Build a tiny randomly initialized SmolVLM with one vision and one text
#    layer, so the actual Transformers model code can run without downloads.
# 2. A fake processor checks that each prompt has two image placeholders and
#    supplies five text token IDs and a five-position mask per example.
# 3. In frozen mode, pass one image pair and instruction into Backbone. Check
#    that context is [1,5,32], its mask is [1,5], and no weights can learn.
# 4. Test text-only LoRA and text-plus-vision LoRA separately. Confirm only
#    adapter matrices can train, vision targets use the encoder's actual
#    attention projections, the vision adapter path has finite gradients, and
#    the vision encoder's train/eval mode follows its adapter scope. These tests
#    check wrapper wiring, not behavior of downloaded pretrained weights.
# ============================================================
import torch
from transformers import SmolVLMConfig, SmolVLMModel
from transformers.models.llama.configuration_llama import LlamaConfig
from transformers.models.smolvlm.configuration_smolvlm import SmolVLMVisionConfig

from model.backbone import Backbone


class FakeProcessor:
    def __init__(self):
        self.pixel_values = None

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        assert sum(item["type"] == "image" for item in messages[0]["content"]) == 2
        return "prompt"

    def __call__(self, text, images, padding=True, return_tensors="pt"):
        assert len(text) == len(images)
        ids = torch.ones(len(text), 5, dtype=torch.long)
        self.pixel_values = torch.rand(len(text), 2, 3, 32, 32)
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids),
                "pixel_values": self.pixel_values}


def tiny_model():
    return SmolVLMModel(SmolVLMConfig(
        vision_config=SmolVLMVisionConfig(hidden_size=64, intermediate_size=128,
                                          num_hidden_layers=1, num_attention_heads=4,
                                          image_size=32, patch_size=16),
        text_config=LlamaConfig(hidden_size=32, intermediate_size=64,
                                num_hidden_layers=1, num_attention_heads=4,
                                vocab_size=1000)))


def config(lora, scope="text_transformer"):
    return {"hidden_size": 32, "feature_layer": -1, "cache_features": False,
            "lora": {"enabled": lora, "scope": scope, "rank": 2,
                     "alpha": 4, "dropout": 0.0,
                     "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
                     "vision_target_modules": ["q_proj", "k_proj", "v_proj", "out_proj"],
                     "gradient_checkpointing": scope == "text_and_vision"}}


def test_frozen_backbone_features_and_masks():
    backbone = Backbone(config(False), "cpu", model=tiny_model(), processor=FakeProcessor())
    features, mask = backbone([[object(), object()]], ["move the bowl"])
    assert features.shape == (1, 5, 32)
    assert mask.shape == (1, 5) and mask.all()
    assert not any(parameter.requires_grad for parameter in backbone.parameters())


def test_lora_only_text_attention_is_trainable():
    backbone = Backbone(config(True), "cpu", model=tiny_model(), processor=FakeProcessor())
    trainable = {name for name, parameter in backbone.named_parameters() if parameter.requires_grad}
    assert trainable and all("lora_" in name for name in trainable)
    features, _ = backbone([[object(), object()]], ["move the bowl"])
    features.sum().backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
               for name, parameter in backbone.named_parameters() if parameter.requires_grad)


def test_text_and_vision_lora_targets_both_encoders_and_trains_vision_adapters():
    processor = FakeProcessor()
    backbone = Backbone(config(True, "text_and_vision"), "cpu", model=tiny_model(), processor=processor)
    trainable = {name for name, parameter in backbone.named_parameters() if parameter.requires_grad}
    assert any("text_model.layers.0.self_attn" in name for name in trainable)
    assert any("vision_model.encoder.layers.0.self_attn" in name for name in trainable)
    assert trainable and all("lora_" in name for name in trainable)
    assert not any("connector" in name and parameter.requires_grad
                   for name, parameter in backbone.named_parameters())

    backbone.train()
    features, _ = backbone([[object(), object()]], ["move the bowl"])
    vision_features = backbone.model.get_base_model().get_image_features(processor.pixel_values)
    (features.sum() + vision_features.sum()).backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
               for name, parameter in backbone.named_parameters() if parameter.requires_grad)
    vision_adapter_gradients = [parameter.grad for name, parameter in backbone.named_parameters()
                                if "vision_model" in name and "lora_" in name]
    assert any(gradient.abs().sum() > 0 for gradient in vision_adapter_gradients)

    backbone.train()
    assert backbone.model.get_base_model().vision_model.training
    backbone.eval()
    assert not backbone.model.get_base_model().vision_model.training
