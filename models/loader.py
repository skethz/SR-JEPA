"""Build the released architectures and strictly validate learned tensors."""

import json
from pathlib import Path

import torch

from .network_multiscale_srjepa import MultiScaleSRJEPA, normalize_checkpoint_state


def build_model(config):
    objective = config["objective"]
    return MultiScaleSRJEPA(
        config["netG"],
        scales=tuple(objective["scales"]),
        adapter_bottleneck=objective.get("adapter_bottleneck", 64),
        adapter_layout=objective.get("adapter_layout", "final"),
        stage_adapter_bottleneck=objective.get("stage_adapter_bottleneck", 0),
        predictor_cfg=objective.get("predictor"),
        predictive_reconstruction_cfg=objective.get("predictive_reconstruction"),
    )


def load_model(config_path, checkpoint_path, device="cpu"):
    config = json.loads(Path(config_path).read_text())
    model = build_model(config)
    state = normalize_checkpoint_state(
        torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    )
    result = model.load_state_dict(state, strict=False)
    regenerated = ("attn_mask", "aligned_relative_position_index")
    missing = [key for key in result.missing_keys if not key.endswith(regenerated)]
    unexpected = [key for key in result.unexpected_keys if not key.endswith(regenerated)]
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    model.eval().to(device=device, dtype=torch.float32)
    return model, config


def parameter_counts(model):
    stored = sum(parameter.numel() for parameter in model.parameters())
    inactive = 0
    if not getattr(model.encoder, "dictionary_attention_active", True):
        inactive = sum(
            parameter.numel()
            for name, parameter in model.named_parameters()
            if name.startswith(("encoder.dictionary_attentions.", "encoder.global_token_dictionary"))
        )
    return {"stored_parameters": stored, "inference_parameters": stored - inactive}


def clear_mask_caches(model):
    for module in model.modules():
        cache = getattr(module, "_mask_cache", None)
        if isinstance(cache, dict):
            cache.clear()
