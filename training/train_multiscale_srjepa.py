#!/usr/bin/env python3
"""Eight-GPU trainer for one-checkpoint x2/x3/x4 multi-scale SR-JEPA.

The default 12-step schedule is scale balanced:

* nine fixed-LR pixel steps: x2,x3,x4 repeated three times;
* three same-region JEPA steps: x2,x3,x4 with one shared HR crop identity.

Every update includes RGB L1.  JEPA is therefore an intermittent auxiliary
objective and the model remains a functional multi-scale SR network throughout
training.
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import math
import os
import random
import re
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.optim import Optimizer
from torch.utils.data import DataLoader, Sampler

from training.data.select_dataset import define_Dataset
from models.network_multiscale_srjepa import (
    MultiScaleSRJEPAObjective,
    normalize_checkpoint_state,
)
from training.utils import utils_image as util
from training.utils import utils_logger
from training.utils import utils_option as option
from training.utils.utils_dist import get_dist_info, init_dist


def _mimuon_adjust_lr(lr, adjust_lr_fn, parameter_shape):
    """Apply the same matrix-shape LR adjustment as torch.optim.Muon."""
    rows, columns = parameter_shape[:2]
    if adjust_lr_fn is None or adjust_lr_fn == "original":
        ratio = math.sqrt(max(1.0, rows / columns))
    elif adjust_lr_fn == "match_rms_adamw":
        ratio = 0.2 * math.sqrt(max(rows, columns))
    else:
        ratio = 1.0
    return float(lr) * ratio


def _mimuon_zeropower_newton_schulz(
        matrix, coefficients, steps, epsilon):
    """Match PyTorch Muon's Newton--Schulz orthogonalization."""
    if steps >= 100:
        raise ValueError(
            "Number of Newton--Schulz steps must be less than 100")
    if matrix.ndim != 2:
        raise ValueError("MiMuon only supports 2D matrix parameters")
    if len(coefficients) != 3:
        raise ValueError(
            "Newton--Schulz coefficients must contain exactly 3 values")
    a, b, c = coefficients
    orthogonal = matrix.bfloat16()
    transpose = matrix.shape[0] > matrix.shape[1]
    if transpose:
        orthogonal = orthogonal.T
    orthogonal.div_(orthogonal.norm().clamp(min=epsilon))
    for _ in range(steps):
        gram = orthogonal @ orthogonal.T
        gram_update = torch.addmm(
            gram, gram, gram, beta=b, alpha=c)
        orthogonal = torch.addmm(
            orthogonal, gram_update, orthogonal, beta=a)
    if transpose:
        orthogonal = orthogonal.T
    return orthogonal


class MiMuon(Optimizer):
    """Mixed Muon/SGDM optimizer from MiMuon (arXiv:2605.19619).

    The momentum-buffer Frobenius norm selects the update independently for
    each matrix.  Norms at or above ``threshold`` use the standard PyTorch
    Muon Newton--Schulz path; smaller norms use the raw momentum buffer as the
    paper's momentum-SGD fallback.
    """

    def __init__(
            self, params, lr=1e-3, weight_decay=0.0, momentum=0.95,
            nesterov=True, ns_coefficients=(3.4445, -4.7750, 2.0315),
            eps=1e-7, ns_steps=5, adjust_lr_fn=None, threshold=1e-6,
            sgdm_lr_multiplier=1.0, diagnostics_interval=500):
        if not 0.0 <= float(lr):
            raise ValueError("Learning rate must be non-negative")
        if not 0.0 <= float(momentum):
            raise ValueError("Momentum must be non-negative")
        if not 0.0 <= float(weight_decay):
            raise ValueError("Weight decay must be non-negative")
        if not 0.0 <= float(threshold):
            raise ValueError("MiMuon threshold must be non-negative")
        if not 0.0 <= float(sgdm_lr_multiplier):
            raise ValueError(
                "MiMuon SGDM LR multiplier must be non-negative")
        if int(diagnostics_interval) < 0:
            raise ValueError(
                "MiMuon diagnostics interval must be non-negative")
        if adjust_lr_fn not in (None, "original", "match_rms_adamw"):
            raise ValueError(
                "Unsupported Muon LR adjustment: {}".format(adjust_lr_fn))
        defaults = {
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "momentum": float(momentum),
            "nesterov": bool(nesterov),
            "ns_coefficients": tuple(float(v) for v in ns_coefficients),
            "eps": float(eps),
            "ns_steps": int(ns_steps),
            "adjust_lr_fn": adjust_lr_fn,
            "threshold": float(threshold),
            "sgdm_lr_multiplier": float(sgdm_lr_multiplier),
        }
        super().__init__(params, defaults)
        for group in self.param_groups:
            for parameter in group["params"]:
                if parameter.ndim != 2:
                    raise ValueError(
                        "MiMuon only supports 2D parameters; found {}".format(
                            tuple(parameter.shape)))
        self._configured_threshold = float(threshold)
        self._configured_sgdm_lr_multiplier = float(sgdm_lr_multiplier)
        self._diagnostics_interval = int(diagnostics_interval)
        self._optimizer_step = 0
        self._diagnostics = self._empty_diagnostics()

    @staticmethod
    def _empty_diagnostics():
        return {
            "muon_tensors": 0,
            "sgdm_tensors": 0,
            "momentum_norm_sum": 0.0,
            "sgdm_update_norm_sum": 0.0,
            "muon_update_norm_sum": 0.0,
            "muon_update_norm_count": 0,
            "momentum_norm_min": float("inf"),
            "momentum_norm_max": 0.0,
        }

    def get_mimuon_diagnostics(self, reset=False):
        """Return cumulative branch counts and momentum-norm statistics."""
        result = dict(self._diagnostics)
        tensor_count = result["muon_tensors"] + result["sgdm_tensors"]
        result["total_tensors"] = tensor_count
        result["muon_fraction"] = (
            result["muon_tensors"] / tensor_count
            if tensor_count else 0.0)
        result["momentum_norm_mean"] = (
            result["momentum_norm_sum"] / tensor_count
            if tensor_count else 0.0)
        result["sgdm_update_norm_mean"] = (
            result["sgdm_update_norm_sum"] / result["sgdm_tensors"]
            if result["sgdm_tensors"] else 0.0)
        result["muon_update_norm_mean"] = (
            result["muon_update_norm_sum"] /
            result["muon_update_norm_count"]
            if result["muon_update_norm_count"] else 0.0)
        if tensor_count == 0:
            result["momentum_norm_min"] = 0.0
        if reset:
            self._diagnostics = self._empty_diagnostics()
        return result

    def load_state_dict(self, state_dict):
        # A native Muon state has the same momentum_buffer layout. Preserve
        # the current experiment's MiMuon controls when migrating it.
        super().load_state_dict(state_dict)
        for group in self.param_groups:
            group["threshold"] = self._configured_threshold
            group["sgdm_lr_multiplier"] = (
                self._configured_sgdm_lr_multiplier)
        self._diagnostics = self._empty_diagnostics()

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self._optimizer_step += 1
        sample_update_norms = bool(
            self._diagnostics_interval > 0 and
            self._optimizer_step % self._diagnostics_interval == 0)
        sampled_muon_update_norms = []
        for group in self.param_groups:
            parameters = []
            gradients = []
            momentum_buffers = []
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                if torch.is_complex(parameter):
                    raise RuntimeError(
                        "MiMuon does not support complex parameters")
                if parameter.grad.is_sparse:
                    raise RuntimeError(
                        "MiMuon does not support sparse gradients")
                if parameter.grad.ndim != 2:
                    raise ValueError(
                        "MiMuon gradients must be 2D matrices")
                state = self.state[parameter]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(
                        parameter.grad,
                        memory_format=torch.preserve_format)
                parameters.append(parameter)
                gradients.append(parameter.grad)
                momentum_buffers.append(state["momentum_buffer"])

            if not parameters:
                continue

            momentum = float(group["momentum"])
            for buffer, gradient in zip(momentum_buffers, gradients):
                buffer.lerp_(gradient, 1.0 - momentum)

            # One device-to-host synchronization selects all matrix branches;
            # avoid one .item() synchronization per parameter.
            try:
                norm_tensors = torch._foreach_norm(momentum_buffers)
            except (AttributeError, RuntimeError):
                norm_tensors = [
                    buffer.norm() for buffer in momentum_buffers]
            momentum_norms = torch.stack(
                tuple(norm_tensors)).detach().cpu().tolist()

            threshold = float(group["threshold"])
            lr = float(group["lr"])
            weight_decay = float(group["weight_decay"])
            sgdm_lr_multiplier = float(group["sgdm_lr_multiplier"])
            for parameter, gradient, buffer, buffer_norm in zip(
                    parameters, gradients, momentum_buffers,
                    momentum_norms):
                use_muon = float(buffer_norm) >= threshold
                if use_muon:
                    update_input = (
                        gradient.lerp(buffer, momentum)
                        if group["nesterov"] else buffer)
                    update = _mimuon_zeropower_newton_schulz(
                        update_input, group["ns_coefficients"],
                        int(group["ns_steps"]), float(group["eps"]))
                    update_lr = _mimuon_adjust_lr(
                        lr, group["adjust_lr_fn"], parameter.shape)
                    self._diagnostics["muon_tensors"] += 1
                    if sample_update_norms:
                        sampled_muon_update_norms.append(
                            update.float().norm() * abs(update_lr))
                else:
                    # Algorithm 2 uses base-lr * M_t in the SGDM branch.
                    update = buffer
                    update_lr = lr * sgdm_lr_multiplier
                    self._diagnostics["sgdm_tensors"] += 1
                    self._diagnostics["sgdm_update_norm_sum"] += (
                        update_lr * float(buffer_norm))

                parameter.mul_(1.0 - lr * weight_decay)
                parameter.add_(update, alpha=-update_lr)
                self._diagnostics["momentum_norm_sum"] += float(buffer_norm)
                self._diagnostics["momentum_norm_min"] = min(
                    self._diagnostics["momentum_norm_min"],
                    float(buffer_norm))
                self._diagnostics["momentum_norm_max"] = max(
                    self._diagnostics["momentum_norm_max"],
                    float(buffer_norm))
        if sampled_muon_update_norms:
            sampled_norms = torch.stack(
                sampled_muon_update_norms).detach().cpu()
            self._diagnostics["muon_update_norm_sum"] += float(
                sampled_norms.sum())
            self._diagnostics["muon_update_norm_count"] += int(
                sampled_norms.numel())
        return loss


class HybridMuonAdam:
    """Muon for encoder Linear weights and Adam for all other parameters."""

    def __init__(self, muon_group, adam_groups, optimizer_cfg):
        self.muon = torch.optim.Muon(
            [muon_group],
            lr=float(muon_group["initial_lr"]),
            momentum=float(optimizer_cfg.get("muon_momentum", 0.95)),
            nesterov=bool(optimizer_cfg.get("muon_nesterov", True)),
            ns_steps=int(optimizer_cfg.get("muon_ns_steps", 5)),
            adjust_lr_fn=optimizer_cfg.get("muon_adjust_lr_fn"),
            weight_decay=float(optimizer_cfg.get("muon_weight_decay", 0.0)))
        self.adam = torch.optim.Adam(
            adam_groups,
            lr=float(optimizer_cfg["encoder_lr"]),
            betas=tuple(float(v) for v in optimizer_cfg.get(
                "betas", (0.9, 0.999))),
            weight_decay=float(optimizer_cfg.get("weight_decay", 0.0)),
            foreach=bool(optimizer_cfg.get("foreach", True)))
        # Keep the same interface used by LR scheduling, clipping, and AMP.
        self.param_groups = self.muon.param_groups + self.adam.param_groups

    def zero_grad(self, set_to_none=True):
        self.muon.zero_grad(set_to_none=set_to_none)
        self.adam.zero_grad(set_to_none=set_to_none)

    def step(self, closure=None):
        if closure is not None:
            raise ValueError("HybridMuonAdam does not support closures")
        self.muon.step()
        self.adam.step()

    def state_dict(self):
        return {
            "optimizer_type": "hybrid_muon_adam",
            "muon": self.muon.state_dict(),
            "adam": self.adam.state_dict(),
        }

    def load_state_dict(self, state_dict):
        optimizer_type = state_dict.get("optimizer_type")
        if optimizer_type == "hybrid_muon_adam":
            muon_state = state_dict["muon"]
        elif optimizer_type == "hybrid_mimuon_adam":
            muon_state = state_dict.get(
                "mimuon", state_dict.get("muon"))
        else:
            raise ValueError(
                "Checkpoint does not contain compatible hybrid "
                "Muon/MiMuon state")
        if muon_state is None:
            raise ValueError("Checkpoint is missing Muon matrix state")
        self.muon.load_state_dict(muon_state)
        self.adam.load_state_dict(state_dict["adam"])
        self.param_groups = self.muon.param_groups + self.adam.param_groups

    def discard_state(self, parameter):
        self.muon.state.pop(parameter, None)
        self.adam.state.pop(parameter, None)


class HybridMiMuonAdam:
    """MiMuon for encoder Linear weights and Adam for all other parameters."""

    def __init__(self, mimuon_group, adam_groups, optimizer_cfg):
        if "mimuon_threshold" not in optimizer_cfg:
            raise ValueError(
                "hybrid_mimuon_adam requires an explicit "
                "mimuon_threshold because its scale is task-dependent")
        self.mimuon = MiMuon(
            [mimuon_group],
            lr=float(mimuon_group["initial_lr"]),
            momentum=float(optimizer_cfg.get("muon_momentum", 0.95)),
            nesterov=bool(optimizer_cfg.get("muon_nesterov", True)),
            ns_coefficients=tuple(float(v) for v in optimizer_cfg.get(
                "muon_ns_coefficients", (3.4445, -4.7750, 2.0315))),
            ns_steps=int(optimizer_cfg.get("muon_ns_steps", 5)),
            adjust_lr_fn=optimizer_cfg.get("muon_adjust_lr_fn"),
            weight_decay=float(optimizer_cfg.get(
                "muon_weight_decay", 0.0)),
            threshold=float(optimizer_cfg["mimuon_threshold"]),
            sgdm_lr_multiplier=float(optimizer_cfg.get(
                "mimuon_sgdm_lr_multiplier", 1.0)),
            diagnostics_interval=int(optimizer_cfg.get(
                "mimuon_diagnostics_interval", 500)))
        self.adam = torch.optim.Adam(
            adam_groups,
            lr=float(optimizer_cfg["encoder_lr"]),
            betas=tuple(float(v) for v in optimizer_cfg.get(
                "betas", (0.9, 0.999))),
            weight_decay=float(optimizer_cfg.get("weight_decay", 0.0)),
            foreach=bool(optimizer_cfg.get("foreach", True)))
        self.param_groups = self.mimuon.param_groups + self.adam.param_groups

    def zero_grad(self, set_to_none=True):
        self.mimuon.zero_grad(set_to_none=set_to_none)
        self.adam.zero_grad(set_to_none=set_to_none)

    def step(self, closure=None):
        if closure is not None:
            raise ValueError("HybridMiMuonAdam does not support closures")
        self.mimuon.step()
        self.adam.step()

    def state_dict(self):
        return {
            "optimizer_type": "hybrid_mimuon_adam",
            "mimuon": self.mimuon.state_dict(),
            "adam": self.adam.state_dict(),
        }

    def load_state_dict(self, state_dict):
        optimizer_type = state_dict.get("optimizer_type")
        if optimizer_type == "hybrid_mimuon_adam":
            mimuon_state = state_dict.get(
                "mimuon", state_dict.get("muon"))
        elif optimizer_type == "hybrid_muon_adam":
            mimuon_state = state_dict["muon"]
        else:
            raise ValueError(
                "Checkpoint does not contain compatible hybrid "
                "Muon/MiMuon state")
        if mimuon_state is None:
            raise ValueError("Checkpoint is missing MiMuon matrix state")
        self.mimuon.load_state_dict(mimuon_state)
        self.adam.load_state_dict(state_dict["adam"])
        self.param_groups = (
            self.mimuon.param_groups + self.adam.param_groups)

    def discard_state(self, parameter):
        self.mimuon.state.pop(parameter, None)
        self.adam.state.pop(parameter, None)

    def get_mimuon_diagnostics(self, reset=False):
        return self.mimuon.get_mimuon_diagnostics(reset=reset)


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = str(value).strip().lower()
    if value in ("1", "true", "yes", "y", "on"):
        return True
    if value in ("0", "false", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected")


class InfiniteBalancedMultiScaleBatchSampler(Sampler):
    """Deterministic normal/JEPA batch schedule with exact resume replay."""

    def __init__(self, dataset_size, global_batch_sizes, aligned_batch_size,
                 scales, num_replicas, rank, seed, normal_steps=9,
                 start_step=0, use_aligned_steps=True):
        self.dataset_size = int(dataset_size)
        self.scales = tuple(int(scale) for scale in scales)
        self.global_batch_sizes = {
            scale: int(
                global_batch_sizes[str(scale)]
                if str(scale) in global_batch_sizes
                else global_batch_sizes[scale])
            for scale in self.scales
        }
        self.aligned_batch_size = int(aligned_batch_size)
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.seed = int(seed)
        self.normal_steps = int(normal_steps)
        self.use_aligned_steps = bool(use_aligned_steps)
        self.start_step = int(start_step)
        if self.normal_steps < 0 or self.normal_steps % len(self.scales):
            raise ValueError(
                "normal_steps must be a non-negative multiple of {}".format(
                    len(self.scales)))
        self.cycle_steps = self.normal_steps + (
            len(self.scales) if self.use_aligned_steps else 0)
        checked_batch_sizes = list(self.global_batch_sizes.items())
        if self.use_aligned_steps:
            checked_batch_sizes.append(("aligned", self.aligned_batch_size))
        for label, batch_size in checked_batch_sizes:
            if batch_size < 1 or batch_size > self.dataset_size:
                raise ValueError(
                    "{} batch {} is invalid for dataset size {}".format(
                        label, batch_size, self.dataset_size))
            if batch_size % self.num_replicas:
                raise ValueError(
                    "{} global batch {} is not divisible by world size {}".format(
                        label, batch_size, self.num_replicas))

    def _permutation(self, stream, epoch):
        generator = torch.Generator()
        generator.manual_seed(
            self.seed + 1_000_003 * int(stream) + 10_000_019 * int(epoch))
        return torch.randperm(self.dataset_size, generator=generator)

    @staticmethod
    def _crop_seed(seed, step, index, aligned):
        value = (
            int(seed) * 6364136223846793005 +
            int(step) * 1442695040888963407 +
            int(index) * 1_000_003 +
            (97_003 if aligned else 0))
        return value % (2 ** 63 - 1)

    def __iter__(self):
        # Independent streams prevent a large x2 batch from changing which
        # samples x3/x4 see.  Stream 99 supplies common indices for each aligned
        # three-scale burst.
        streams = list(self.scales)
        if self.use_aligned_steps:
            streams.append(99)
        epochs = {stream: 0 for stream in streams}
        permutations = {
            stream: self._permutation(stream, 0) for stream in streams}
        cursors = {stream: 0 for stream in streams}
        aligned_indices = None
        aligned_seeds = None

        def draw_indices(stream, batch_size):
            cursor = cursors[stream]
            if cursor + batch_size > self.dataset_size:
                epochs[stream] += 1
                permutations[stream] = self._permutation(
                    stream, epochs[stream])
                cursor = 0
            values = permutations[stream][cursor:cursor + batch_size]
            cursors[stream] = cursor + batch_size
            return values

        def draw(step):
            nonlocal aligned_indices, aligned_seeds
            position = step % self.cycle_steps
            if position < self.normal_steps:
                scale = self.scales[position % len(self.scales)]
                indices = draw_indices(
                    scale, self.global_batch_sizes[scale])
                seeds = [
                    self._crop_seed(self.seed, step, int(index), False)
                    for index in indices]
                aligned = False
            else:
                aligned_position = position - self.normal_steps
                scale = self.scales[aligned_position]
                if aligned_position == 0:
                    aligned_indices = draw_indices(
                        99, self.aligned_batch_size)
                    # Use the cycle identity rather than the scale-step identity,
                    # making all three scales choose the identical HR crop.
                    cycle = step // self.cycle_steps
                    aligned_seeds = [
                        self._crop_seed(
                            self.seed, cycle, int(index), True)
                        for index in aligned_indices]
                if aligned_indices is None or aligned_seeds is None:
                    raise RuntimeError("Aligned sampler state was not initialized")
                indices = aligned_indices
                seeds = aligned_seeds
                aligned = True

            local_indices = indices[
                self.rank:len(indices):self.num_replicas]
            local_seeds = seeds[
                self.rank:len(seeds):self.num_replicas]
            requests = [
                (int(index), scale, int(aligned), int(crop_seed))
                for index, crop_seed in zip(local_indices, local_seeds)]
            if aligned and position == self.cycle_steps - 1:
                aligned_indices = None
                aligned_seeds = None
            return requests

        for skipped in range(self.start_step):
            draw(skipped)
        step = self.start_step
        while True:
            yield draw(step)
            step += 1

    def __len__(self):
        return 2 ** 31


def _bare_model(model):
    while isinstance(model, DistributedDataParallel) or hasattr(model, "_orig_mod"):
        if isinstance(model, DistributedDataParallel):
            model = model.module
        else:
            model = model._orig_mod
    return model


def _find_latest_state(models_dir):
    parsed = []
    for path in glob.glob(os.path.join(models_dir, "*_state.pth")):
        match = re.search(r"(\d+)_state\.pth$", os.path.basename(path))
        if match:
            parsed.append((int(match.group(1)), path))
    return max(parsed)[1] if parsed else None


def _should_load_optimizer(setting, resume_path, models_dir):
    """Resolve optimizer resume policy for external architectural warm starts."""
    if isinstance(setting, str):
        policy = setting.strip().lower()
        if policy in ("same_task", "auto"):
            return (
                os.path.realpath(os.path.dirname(resume_path)) ==
                os.path.realpath(models_dir))
        if policy in ("true", "yes", "1", "on"):
            return True
        if policy in ("false", "no", "0", "off"):
            return False
        raise ValueError(
            "resume_optimizer must be a boolean or 'same_task', got {!r}"
            .format(setting))
    return bool(setting)


def _atomic_torch_save(value, path):
    temporary = path + ".tmp"
    torch.save(value, temporary)
    os.replace(temporary, path)


def _cpu_state_dict(module):
    return {
        key: value.detach().cpu()
        for key, value in module.state_dict().items()
        if (not key.endswith("attn_mask") and
            not key.endswith("aligned_relative_position_index"))
    }


def _is_window_buffer(key):
    return key.endswith("attn_mask") or key.endswith(
        "aligned_relative_position_index")


def _is_grouped_history_lambda_upgrade(key, source, target):
    """Let HistoryAttention expand a legacy scalar lambda per group."""
    return (
        key.endswith("historyattention.lambda_s") and
        source.ndim == 1 and target.ndim == 2 and
        source.shape[0] == target.shape[0])


def _is_new_dictionary_attention_parameter(key):
    return (
        key.endswith("global_token_dictionary") or
        ".dictionary_attentions." in key or
        key.startswith("dictionary_attentions."))


def _is_new_scale_conditioning_parameter(key):
    return (
        key.endswith("historyattention.scale_eta_delta") or
        key.endswith("historyattention.scale_lambda_delta") or
        ".scale_stage_adapters." in key or
        key.startswith("scale_stage_adapters."))


def _is_new_predictive_reconstruction_parameter(key):
    return (
        key.startswith("predictor.") or
        key.startswith("predictive_reconstruction.") or
        ".predictor." in key or
        ".predictive_reconstruction." in key)


def _has_complete_embedded_module(state, prefix, module, label):
    """Return whether a checkpoint contains a complete embedded submodule."""
    normalized = normalize_checkpoint_state(state)
    prefix = str(prefix).rstrip(".") + "."
    present = {
        key[len(prefix):]
        for key in normalized
        if key.startswith(prefix) and not _is_window_buffer(key)
    }
    if not present:
        return False
    expected = {
        key for key in module.state_dict()
        if not _is_window_buffer(key)
    }
    missing = sorted(expected - present)
    if missing:
        raise RuntimeError(
            "{} contains a partial {}: missing={}".format(
                label, prefix.rstrip("."), missing[:12]))
    return True


def _resize_relative_position_bias(source, target, key):
    if source.ndim != 2 or target.ndim != 2:
        raise RuntimeError(
            "Cannot resize {} from {} to {}".format(
                key, tuple(source.shape), tuple(target.shape)))
    if source.shape[1] != target.shape[1]:
        raise RuntimeError(
            "Head-count mismatch for {}: {} versus {}".format(
                key, source.shape[1], target.shape[1]))
    source_side = math.isqrt(source.shape[0])
    target_side = math.isqrt(target.shape[0])
    if (source_side * source_side != source.shape[0] or
            target_side * target_side != target.shape[0]):
        raise RuntimeError(
            "Relative-position table is not square for {}: {} -> {}".format(
                key, tuple(source.shape), tuple(target.shape)))
    resized = F.interpolate(
        source.float().transpose(0, 1).reshape(
            1, source.shape[1], source_side, source_side),
        size=(target_side, target_side), mode="bicubic",
        align_corners=False)
    return resized.reshape(source.shape[1], -1).transpose(0, 1).to(
        dtype=target.dtype)


def _adapt_checkpoint_tensor(source, target, key):
    adapted = target.clone()
    if source.ndim != target.ndim:
        raise RuntimeError(
            "Cannot warm-start {} from {} to {}".format(
                key, tuple(source.shape), tuple(target.shape)))
    # PSA stores K and V in the two halves of the output dimension. Preserve
    # both halves when changing the spatial-to-channel reduction factor.
    if (key.endswith(".attn.kv.weight") or
            key.endswith(".attn.kv.bias")) and source.shape[0] % 2 == 0:
        source_half = source.shape[0] // 2
        target_half = target.shape[0] // 2
        for branch in range(2):
            source_slices = [
                slice(branch * source_half,
                      branch * source_half + min(source_half, target_half))]
            target_slices = [
                slice(branch * target_half,
                      branch * target_half + min(source_half, target_half))]
            for dimension in range(1, source.ndim):
                extent = min(source.shape[dimension], target.shape[dimension])
                source_slices.append(slice(0, extent))
                target_slices.append(slice(0, extent))
            adapted[tuple(target_slices)] = source[tuple(source_slices)].to(
                dtype=target.dtype)
        return adapted
    slices = tuple(
        slice(0, min(source_extent, target_extent))
        for source_extent, target_extent in zip(source.shape, target.shape))
    adapted[slices] = source[slices].to(dtype=target.dtype)
    return adapted


def _load_module_state(
        module, state, label, allow_shape_adaptation=False,
        allow_new_dictionary_attention=False,
        allow_new_scale_conditioning=False,
        allow_new_predictive_reconstruction=False):
    state = normalize_checkpoint_state(state)
    current = module.state_dict()
    resized = []
    adapted = []
    for key in list(state):
        if _is_window_buffer(key):
            state.pop(key)
            continue
        if (key.endswith("relative_position_bias_table") and
                key in current and state[key].shape != current[key].shape):
            state[key] = _resize_relative_position_bias(
                state[key], current[key], key)
            resized.append(key)
        elif (key in current and
              state[key].shape != current[key].shape and
              not _is_grouped_history_lambda_upgrade(
                  key, state[key], current[key]) and
              allow_shape_adaptation):
            state[key] = _adapt_checkpoint_tensor(
                state[key], current[key], key)
            adapted.append(key)
    result = module.load_state_dict(state, strict=False)
    bad_missing = [
        key for key in result.missing_keys
        if (not _is_window_buffer(key) and
            not (allow_new_dictionary_attention and
                 _is_new_dictionary_attention_parameter(key)) and
            not (allow_new_scale_conditioning and
                 _is_new_scale_conditioning_parameter(key)) and
            not (allow_new_predictive_reconstruction and
                 _is_new_predictive_reconstruction_parameter(key)))]
    if bad_missing or result.unexpected_keys:
        raise RuntimeError(
            "{} state mismatch: missing={} unexpected={}".format(
                label, bad_missing[:12], result.unexpected_keys[:12]))
    if resized:
        logging.getLogger("multiscale_srjepa").info(
            "Interpolated %d %s relative-position bias tables",
            len(resized), label)
    if adapted:
        logging.getLogger("multiscale_srjepa").info(
            "Shape-adapted %d %s tensors for channel warm start",
            len(adapted), label)


def _save_checkpoint(models_dir, model, optimizer, scaler, step, rank,
                     distributed):
    if distributed:
        dist.barrier()
    if rank == 0:
        bare = _bare_model(model)
        filenames = {
            "student": "{}_G.pth".format(step),
            "ema": "{}_E.pth".format(step),
            "predictor": "{}_P.pth".format(step),
            "optimizer": "{}_optimizerG.pth".format(step),
            "state": "{}_state.pth".format(step),
        }
        _atomic_torch_save(
            _cpu_state_dict(bare.student),
            os.path.join(models_dir, filenames["student"]))
        _atomic_torch_save(
            _cpu_state_dict(bare.student_ema),
            os.path.join(models_dir, filenames["ema"]))
        _atomic_torch_save(
            _cpu_state_dict(bare.predictor),
            os.path.join(models_dir, filenames["predictor"]))
        _atomic_torch_save(
            optimizer.state_dict(),
            os.path.join(models_dir, filenames["optimizer"]))
        state = {
            "step": int(step),
            "files": filenames,
            "scaler": scaler.state_dict() if scaler.is_enabled() else None,
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
        }
        _atomic_torch_save(
            state, os.path.join(models_dir, filenames["state"]))
    if distributed:
        dist.barrier()


def _load_checkpoint(state_path, model, optimizer, scaler, device,
                     load_optimizer=True, allow_shape_adaptation=False,
                     allow_new_dictionary_attention=False,
                     allow_new_scale_conditioning=False,
                     allow_new_predictive_reconstruction=False,
                     load_legacy_predictor=True):
    state = torch.load(state_path, map_location="cpu", weights_only=False)
    models_dir = os.path.dirname(state_path)
    files = state["files"]
    bare = _bare_model(model)
    student_state = torch.load(
        os.path.join(models_dir, files["student"]),
        map_location="cpu", weights_only=True)
    ema_state = torch.load(
        os.path.join(models_dir, files["ema"]),
        map_location="cpu", weights_only=True)
    if bare.predictive_reconstruction_enabled:
        student_has_predictor = _has_complete_embedded_module(
            student_state, "predictor", bare.student.predictor, "student")
        ema_has_predictor = _has_complete_embedded_module(
            ema_state, "predictor", bare.student_ema.predictor, "EMA")
        _has_complete_embedded_module(
            student_state, "predictive_reconstruction",
            bare.student.predictive_reconstruction, "student")
        _has_complete_embedded_module(
            ema_state, "predictive_reconstruction",
            bare.student_ema.predictive_reconstruction, "EMA")
    else:
        student_has_predictor = False
        ema_has_predictor = False
    _load_module_state(
        bare.student,
        student_state,
        "student", allow_shape_adaptation=allow_shape_adaptation,
        allow_new_dictionary_attention=allow_new_dictionary_attention,
        allow_new_scale_conditioning=allow_new_scale_conditioning,
        allow_new_predictive_reconstruction=(
            allow_new_predictive_reconstruction))
    _load_module_state(
        bare.student_ema,
        ema_state,
        "EMA", allow_shape_adaptation=allow_shape_adaptation,
        allow_new_dictionary_attention=allow_new_dictionary_attention,
        allow_new_scale_conditioning=allow_new_scale_conditioning,
        allow_new_predictive_reconstruction=(
            allow_new_predictive_reconstruction))
    if bare.predictive_reconstruction_enabled:
        # Legacy G/E checkpoints stored the predictor only in *_P.pth.  Seed
        # both online and EMA deployable predictors from that file.  New
        # checkpoints embed their respective predictor states in G/E, so do
        # not overwrite the EMA predictor with the online P state on resume.
        if ((not student_has_predictor or not ema_has_predictor) and
                load_legacy_predictor):
            predictor_state = torch.load(
                os.path.join(models_dir, files["predictor"]),
                map_location="cpu", weights_only=True)
        if not student_has_predictor and load_legacy_predictor:
            _load_module_state(
                bare.student.predictor, predictor_state,
                "student predictor",
                allow_shape_adaptation=allow_shape_adaptation)
        if not ema_has_predictor and load_legacy_predictor:
            _load_module_state(
                bare.student_ema.predictor, predictor_state,
                "EMA predictor",
                allow_shape_adaptation=allow_shape_adaptation)
    else:
        predictor_state = torch.load(
            os.path.join(models_dir, files["predictor"]),
            map_location="cpu", weights_only=True)
        _load_module_state(
            bare.predictor, predictor_state,
            "predictor", allow_shape_adaptation=allow_shape_adaptation)
    if load_optimizer:
        optimizer.load_state_dict(torch.load(
            os.path.join(models_dir, files["optimizer"]),
            map_location=device, weights_only=False))
    if (load_optimizer and scaler.is_enabled() and
            state.get("scaler") is not None):
        scaler.load_state_dict(state["scaler"])
    random.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])
    torch.set_rng_state(state["torch_rng"])
    bare._ema_student_params = None
    bare._ema_target_params = None
    return int(state["step"])


def _load_initial_weights(model, initialization_cfg):
    if initialization_cfg.get("from_scratch", False):
        if initialization_cfg.get("encoder") or initialization_cfg.get("heads"):
            raise ValueError("from_scratch cannot be combined with pretrained weights")
        model.student_ema.load_state_dict(model.student.state_dict(), strict=True)
        return {"from_scratch": True}
    encoder_path = initialization_cfg.get("encoder")
    head_paths = initialization_cfg.get("heads") or {}
    if not encoder_path:
        raise ValueError("initialization.encoder is required for a fresh run")
    missing = [
        scale for scale in model.scales
        if str(scale) not in head_paths and scale not in head_paths]
    if missing:
        raise ValueError("Missing initial head paths for {}".format(missing))
    encoder_state = torch.load(
        encoder_path, map_location="cpu", weights_only=True)
    heads = {
        scale: torch.load(
            head_paths.get(str(scale), head_paths.get(scale)),
            map_location="cpu", weights_only=True)
        for scale in model.scales
    }
    return model.initialize(encoder_state, heads)


def _compile_training_paths(model, compile_cfg):
    if isinstance(compile_cfg, dict):
        enabled = bool(compile_cfg.get("enable", False))
        backend = str(compile_cfg.get("backend", "inductor"))
        mode = str(compile_cfg.get("mode", "reduce-overhead"))
        fullgraph = bool(compile_cfg.get("fullgraph", False))
        dynamic = bool(compile_cfg.get("dynamic", False))
        compile_predictor = bool(compile_cfg.get("predictor", True))
        recompile_limit = compile_cfg.get("recompile_limit")
    else:
        enabled = bool(compile_cfg)
        backend, mode, fullgraph, dynamic = (
            "inductor", "reduce-overhead", False, False)
        compile_predictor = True
        recompile_limit = None
    if not enabled:
        return False
    if not hasattr(torch, "compile"):
        raise RuntimeError("torch.compile is unavailable")
    if recompile_limit is not None:
        recompile_limit = int(recompile_limit)
        if recompile_limit < 1:
            raise ValueError("torch.compile recompile_limit must be >= 1")
        # Distributed stage adapters specialize the encoder by both scale and
        # spatial shape: three fixed-LR graphs, three aligned-LR graphs, and
        # three no-grad EMA/HR target graphs.  PyTorch's default limit of eight
        # makes the final target graph fall back to eager execution.
        torch._dynamo.config.recompile_limit = recompile_limit
    kwargs = {
        "backend": backend,
        "mode": mode,
        "fullgraph": fullgraph,
        "dynamic": dynamic,
    }
    model.student.encode_padded = torch.compile(
        model.student.encode_padded, **kwargs)
    model.student_ema.encode_padded = torch.compile(
        model.student_ema.encode_padded, **kwargs)
    if compile_predictor:
        model.predictor.forward = torch.compile(
            model.predictor.forward, **kwargs)
    return True


def _make_grad_scaler(enabled):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=enabled)
        except TypeError:
            return torch.amp.GradScaler(enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def _cosine_factor(step, total_steps, warmup_steps, min_factor):
    if warmup_steps > 0 and step <= warmup_steps:
        return float(step) / float(warmup_steps)
    progress = float(step - warmup_steps) / float(
        max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    return float(min_factor) + 0.5 * (1.0 - float(min_factor)) * (
        1.0 + math.cos(math.pi * progress))


def _ema_momentum(step, total_steps, start, end):
    progress = min(max(float(step) / float(max(1, total_steps)), 0.0), 1.0)
    return float(end) - 0.5 * (float(end) - float(start)) * (
        1.0 + math.cos(math.pi * progress))


def _jepa_weight(step, cfg):
    maximum = float(cfg.get("weight", 0.0))
    start = int(cfg.get("start_step", 0))
    ramp = max(0, int(cfg.get("ramp_steps", 0)))
    if maximum <= 0.0 or step < start:
        return 0.0
    if ramp == 0:
        return maximum
    return maximum * min(1.0, float(step - start + 1) / float(ramp))


def _latent_gradient_controller(outputs, scheduled_weight, ratio_cap,
                                minimum_cosine, distributed):
    """Cap/gate JEPA using gradients at the common dense encoder latent."""
    if scheduled_weight <= 0.0:
        return 0.0, float("nan"), 0.0, 0.0, 0.0, False
    anchor = outputs["gradient_anchor"]
    pixel_grad = torch.autograd.grad(
        outputs["pixel_loss"], anchor, retain_graph=True,
        create_graph=False)[0]
    jepa_grad = torch.autograd.grad(
        outputs["prediction_loss"], anchor, retain_graph=True,
        create_graph=False)[0]
    pixel_grad = pixel_grad.detach().float()
    jepa_grad = jepa_grad.detach().float()
    statistics = torch.stack((
        (pixel_grad * jepa_grad).sum(),
        pixel_grad.square().sum(),
        jepa_grad.square().sum(),
    ))
    if distributed:
        dist.all_reduce(statistics, op=dist.ReduceOp.SUM)
    dot, pixel_sq, jepa_sq = statistics
    eps = torch.finfo(torch.float32).eps
    cosine = dot / (pixel_sq.sqrt() * jepa_sq.sqrt()).clamp_min(eps)
    raw_ratio = float(
        (jepa_sq / pixel_sq.clamp_min(eps)).sqrt().item())
    cap = float(ratio_cap) / max(raw_ratio, float(eps))
    cap_active = cap < float(scheduled_weight)
    effective = min(float(scheduled_weight), cap)
    if float(cosine.item()) < float(minimum_cosine):
        effective = 0.0
    weighted_ratio = effective * raw_ratio
    return (effective, float(cosine.item()), weighted_ratio, cap,
            raw_ratio, cap_active)


def _reduce_metrics(metrics, distributed, world_size):
    keys = sorted(metrics)
    values = torch.stack([metrics[key].detach().float() for key in keys])
    if distributed:
        dist.all_reduce(values, op=dist.ReduceOp.SUM)
        values /= int(world_size)
    return {
        key: float(value.item()) for key, value in zip(keys, values)}


def _format_eta(seconds):
    seconds = max(0, int(seconds))
    days, remainder = divmod(seconds, 86400)
    hours, remainder = divmod(remainder, 3600)
    minutes, seconds = divmod(remainder, 60)
    if days:
        return "{}d {:02d}:{:02d}:{:02d}".format(
            days, hours, minutes, seconds)
    return "{:02d}:{:02d}:{:02d}".format(hours, minutes, seconds)


@torch.no_grad()
def _evaluate_benchmark(
        model, test_root, benchmark, scales, device, *,
        distributed=False, rank=0, world_size=1):
    """Fast Python BT.601-Y monitoring; exact MATLAB remains the final check.

    Under DDP, images are sharded deterministically across ranks and their
    PSNR sums/counts are reduced. This keeps long benchmark validation from
    leaving nonzero ranks blocked in a collective while rank zero performs
    every inference.
    """
    benchmark = str(benchmark).strip()
    if not benchmark:
        raise ValueError("Validation benchmark name cannot be empty")
    rank = int(rank)
    world_size = int(world_size)
    if rank < 0 or world_size <= 0 or rank >= world_size:
        raise ValueError(
            "Invalid validation rank/world_size: {}/{}".format(
                rank, world_size))
    was_training = bool(model.training)
    model.eval()
    results = {}
    for scale in scales:
        lr_root = os.path.join(
            test_root, "LR", "LRBI", benchmark, "x{}".format(scale))
        hr_root = os.path.join(
            test_root, "HR", benchmark, "x{}".format(scale))
        paths_lr = util.get_image_paths(lr_root)
        paths_hr = util.get_image_paths(hr_root)
        if len(paths_lr) != len(paths_hr) or not paths_lr:
            raise RuntimeError(
                "{} x{} LR/HR count mismatch: {} versus {}".format(
                    benchmark, scale, len(paths_lr), len(paths_hr)))
        local_total = 0.0
        local_count = 0
        for index, (path_lr, path_hr) in enumerate(
                zip(paths_lr, paths_hr)):
            if distributed and index % world_size != rank:
                continue
            image_lr = util.uint2tensor4(
                util.imread_uint(path_lr, n_channels=3)).to(device)
            prediction = model.forward_eager(image_lr, scale)
            prediction_uint = util.tensor2uint(prediction[0].float().cpu())
            target_uint = util.imread_uint(path_hr, n_channels=3)
            prediction_y = util.rgb2ycbcr(prediction_uint, only_y=True)
            target_y = util.rgb2ycbcr(target_uint, only_y=True)
            local_total += float(util.calculate_psnr(
                prediction_y, target_y, border=int(scale)))
            local_count += 1
        if distributed:
            statistics = torch.tensor(
                [local_total, float(local_count)],
                dtype=torch.float64, device=device)
            dist.all_reduce(statistics, op=dist.ReduceOp.SUM)
            total = float(statistics[0].item())
            count = int(statistics[1].item())
        else:
            total = local_total
            count = local_count
        if count <= 0:
            raise RuntimeError(
                "{} x{} validation produced no samples".format(
                    benchmark, scale))
        results[int(scale)] = float(total / count)
    model.train(was_training)
    return results


def _evaluate_set5(model, test_root, scales, device):
    """Backward-compatible Set5 monitor used by validation tools/tests."""
    return _evaluate_benchmark(model, test_root, "Set5", scales, device)


def _validation_benchmarks(opt):
    """Return configured monitoring benchmarks, defaulting to legacy Set5."""
    validation_cfg = opt.get("validation") or {}
    values = validation_cfg.get("benchmarks", ("Set5",))
    if isinstance(values, str):
        values = (values,)
    benchmarks = []
    for value in values:
        benchmark = str(value).strip()
        if benchmark and benchmark not in benchmarks:
            benchmarks.append(benchmark)
    if not benchmarks:
        raise ValueError("validation.benchmarks cannot be empty")
    return tuple(benchmarks)


def _log_validation_benchmarks(
        model, opt, scales, device, step, logger, *,
        distributed=False, rank=0, world_size=1):
    """Evaluate and persist each configured benchmark independently."""
    for benchmark in _validation_benchmarks(opt):
        scores = _evaluate_benchmark(
            model, str(opt["validation"]["test_root"]), benchmark,
            scales, device, distributed=distributed, rank=rank,
            world_size=world_size)
        if rank != 0:
            continue
        logger.info(
            "<iter:%8d %s PSNR_Y> x2=%.4f x3=%.4f x4=%.4f mean=%.4f",
            step, benchmark, scores[2], scores[3], scores[4],
            sum(scores.values()) / len(scores))
        metrics_path = os.path.join(
            opt["path"]["task"],
            "{}_metrics.jsonl".format(benchmark.lower()))
        with open(metrics_path, "a", encoding="utf-8") as stream:
            stream.write(json.dumps({
                "step": step,
                "psnr_y": {str(k): v for k, v in scores.items()},
            }, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--opt", required=True)
    parser.add_argument("--task", default=None,
                        help="Override task/checkpoint directory name")
    parser.add_argument(
        "--encoder-init", default=None,
        help="Override the shared-encoder initialization checkpoint")
    parser.add_argument(
        "--cuda-visible-devices", default=None,
        help="Physical GPU list; reapplied after the legacy option parser")
    parser.add_argument("--dist", type=str2bool, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--compile", type=str2bool, default=None)
    parser.add_argument(
        "--compile-mode", default=None,
        choices=("default", "reduce-overhead", "max-autotune",
                 "max-autotune-no-cudagraphs"),
        help="Override torch.compile mode without editing the experiment JSON")
    parser.add_argument(
        "--compile-predictor", type=str2bool, default=None,
        help="Compile the training-only JEPA predictor")
    parser.add_argument("--batch-sizes", type=int, nargs=3, default=None)
    parser.add_argument("--aligned-batch-size", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--validate-data-only", action="store_true")
    parser.add_argument("--benchmark-warmup", type=int, default=0)
    parser.add_argument("--benchmark-steps", type=int, default=0)
    parser.add_argument("--jepa-start-step", type=int, default=None)
    parser.add_argument("--jepa-ramp-steps", type=int, default=None)
    parser.add_argument("--jepa-weight", type=float, default=None)
    args = parser.parse_args()

    opt = option.parse(args.opt, is_train=True)
    if args.cuda_visible_devices is not None:
        visible = [
            int(value.strip())
            for value in str(args.cuda_visible_devices).split(",")
            if value.strip()
        ]
        if not visible:
            raise ValueError("--cuda-visible-devices cannot be empty")
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(
            str(value) for value in visible)
        opt["gpu_ids"] = visible
        opt["num_gpu"] = len(visible)
    if args.task:
        opt["task"] = str(args.task)
        task_path = os.path.join(opt["path"]["root"], opt["task"])
        opt["path"]["task"] = task_path
        opt["path"]["log"] = task_path
        opt["path"]["options"] = os.path.join(task_path, "options")
        opt["path"]["models"] = os.path.join(task_path, "models")
        opt["path"]["images"] = os.path.join(task_path, "images")
    if args.encoder_init is not None:
        opt["initialization"]["encoder"] = str(args.encoder_init)
    if args.dist is not None:
        opt["dist"] = bool(args.dist)
    compile_cfg = opt["train"].get("torch_compile", {})
    if args.compile is not None:
        if not isinstance(compile_cfg, dict):
            compile_cfg = {}
        compile_cfg["enable"] = bool(args.compile)
        opt["train"]["torch_compile"] = compile_cfg
    if args.compile_mode is not None:
        if not isinstance(compile_cfg, dict):
            compile_cfg = {}
        compile_cfg["mode"] = str(args.compile_mode)
        opt["train"]["torch_compile"] = compile_cfg
    if args.compile_predictor is not None:
        if not isinstance(compile_cfg, dict):
            compile_cfg = {}
        compile_cfg["predictor"] = bool(args.compile_predictor)
        opt["train"]["torch_compile"] = compile_cfg
    model_scales = tuple(
        int(scale) for scale in opt["objective"]["scales"])
    if args.batch_sizes is not None:
        opt["datasets"]["train"]["dataloader_batch_size_by_scale"] = {
            str(scale): int(batch_size)
            for scale, batch_size in zip(model_scales, args.batch_sizes)}
    if args.aligned_batch_size is not None:
        opt["datasets"]["train"]["aligned_global_batch_size"] = int(
            args.aligned_batch_size)
    if args.workers is not None:
        opt["datasets"]["train"]["dataloader_num_workers"] = int(args.workers)
    if args.jepa_start_step is not None:
        opt["objective"]["jepa"]["start_step"] = int(args.jepa_start_step)
    if args.jepa_ramp_steps is not None:
        opt["objective"]["jepa"]["ramp_steps"] = int(args.jepa_ramp_steps)
    if args.jepa_weight is not None:
        opt["objective"]["jepa"]["weight"] = float(args.jepa_weight)

    scales = tuple(int(scale) for scale in
                   opt["datasets"]["train"].get("scales", model_scales))
    if not scales or any(scale not in model_scales for scale in scales):
        raise ValueError(
            "datasets.train.scales {} must be a non-empty subset of "
            "objective.scales {}".format(scales, model_scales))

    distributed = bool(opt["dist"])
    if distributed:
        init_dist("pytorch")
    rank, world_size = get_dist_info()
    if torch.cuda.is_available():
        device = torch.device("cuda", torch.cuda.current_device())
        torch.backends.cudnn.benchmark = bool(
            opt["train"].get("cudnn_benchmark", True))
        allow_tf32 = bool(opt["train"].get("allow_tf32", True))
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision(
                str(opt["train"].get("float32_matmul_precision", "high")))
    else:
        device = torch.device("cpu")

    if rank == 0:
        util.mkdirs(
            path for key, path in opt["path"].items()
            if "initial" not in key and "pretrained" not in key and path)
    if distributed:
        dist.barrier()
    if rank == 0:
        option.save(opt)
        utils_logger.logger_info(
            "multiscale_srjepa",
            os.path.join(opt["path"]["log"], "train.log"))
        logger = logging.getLogger("multiscale_srjepa")
        logger.info(option.dict2str(opt))
    else:
        logger = None

    seed = int(opt["train"].get("manual_seed", 1234))
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + rank)

    dataset_opt = opt["datasets"]["train"]
    dataset = define_Dataset(dataset_opt)
    if args.validate_data_only:
        if rank == 0:
            for scale in scales:
                normal = dataset[(0, scale, 0, 1234)]
                aligned = dataset[(0, scale, 1, 5678)]
                print(
                    "DATA_OK x{} normal L={} H={} aligned L={} H={}".format(
                        scale, tuple(normal["L"].shape),
                        tuple(normal["H"].shape), tuple(aligned["L"].shape),
                        tuple(aligned["H"].shape)), flush=True)
        if distributed:
            dist.barrier()
            dist.destroy_process_group()
        return

    model = MultiScaleSRJEPAObjective(
        opt["netG"], opt["objective"]).to(device)
    if rank == 0:
        logger.info(
            "Pixel reconstruction loss: %s",
            model.pixel_loss_type.upper())
    models_dir = opt["path"]["models"]
    pretrained_models_dir = opt["path"].get("pretrained_models_dir")
    resume_path = (
        opt["path"].get("pretrained_state") or
        _find_latest_state(models_dir) or
        (_find_latest_state(pretrained_models_dir)
         if pretrained_models_dir else None))
    if resume_path is None:
        counts = _load_initial_weights(model, opt["initialization"])
        if rank == 0:
            logger.info("Initialized one-checkpoint model: %s", counts)

    optimizer_cfg = opt["optimizer"]
    history_group_lr = optimizer_cfg.get("historyattention_group_lr")
    history_group_params = []
    if history_group_lr is not None:
        history_module = model.student.encoder.historyattention
        if history_module is None or history_module.num_groups <= 1:
            raise ValueError(
                "historyattention_group_lr requires grouped HistoryAttention")
        history_group_params.append(history_module.lambda_s)
        if history_module.group_gate_s is not None:
            history_group_params.append(history_module.group_gate_s)
    history_group_ids = {id(parameter) for parameter in history_group_params}
    dictionary_lr = optimizer_cfg.get("dictionary_attention_lr")
    dictionary_params = []
    if dictionary_lr is not None:
        encoder = model.student.encoder
        if encoder.dictionary_attentions is None:
            raise ValueError(
                "dictionary_attention_lr requires token dictionary attention")
        dictionary_params.append(encoder.global_token_dictionary)
        dictionary_params.extend(encoder.dictionary_attentions.parameters())
    dictionary_ids = {id(parameter) for parameter in dictionary_params}
    encoder_params = [
        parameter for parameter in model.student.encoder.parameters()
        if (id(parameter) not in history_group_ids and
            id(parameter) not in dictionary_ids)]
    predictive_decoder_lr = optimizer_cfg.get(
        "predictive_reconstruction_lr")
    predictive_decoder_params = []
    if predictive_decoder_lr is not None:
        decoder = model.student.predictive_reconstruction
        if decoder is None:
            raise ValueError(
                "predictive_reconstruction_lr requires Predictive Fusion")
        predictive_decoder_params = [
            parameter for parameter in decoder.parameters()
            if parameter.requires_grad]
    predictive_decoder_ids = {
        id(parameter) for parameter in predictive_decoder_params}
    reconstruction_params = [
        parameter for parameter in model.student.reconstruction_parameters()
        if (parameter.requires_grad and
            id(parameter) not in predictive_decoder_ids)]
    groups = [
        {
            "name": "encoder",
            "params": encoder_params,
            "initial_lr": float(optimizer_cfg["encoder_lr"]),
        },
        {
            "name": "reconstruction",
            "params": reconstruction_params,
            "initial_lr": float(optimizer_cfg["reconstruction_lr"]),
        },
        {
            "name": "predictor",
            "params": list(model.predictor.parameters()),
            "initial_lr": float(optimizer_cfg["predictor_lr"]),
        },
    ]
    if predictive_decoder_params:
        groups.append({
            "name": "predictive_reconstruction",
            "params": predictive_decoder_params,
            "initial_lr": float(predictive_decoder_lr),
        })
    if history_group_params:
        groups.append({
            "name": "historyattention_group",
            "params": history_group_params,
            "initial_lr": float(history_group_lr),
        })
    if dictionary_params:
        groups.append({
            "name": "dictionary_attention",
            "params": dictionary_params,
            "initial_lr": float(dictionary_lr),
        })
    optimizer_type = str(optimizer_cfg.get("type", "adam")).lower()
    if optimizer_type == "adam":
        optimizer = torch.optim.Adam(
            groups,
            lr=float(optimizer_cfg["encoder_lr"]),
            betas=tuple(float(v) for v in optimizer_cfg.get(
                "betas", (0.9, 0.999))),
            weight_decay=float(optimizer_cfg.get("weight_decay", 0.0)),
            foreach=bool(optimizer_cfg.get("foreach", True)))
    elif optimizer_type in ("hybrid_muon_adam", "hybrid_mimuon_adam"):
        encoder = model.student.encoder
        auxiliary_encoder_ids = history_group_ids | dictionary_ids
        muon_ids = {
            id(module.weight)
            for module in encoder.modules()
            if isinstance(module, torch.nn.Linear) and
            module.weight is not None and module.weight.requires_grad
        }
        muon_params = [
            parameter for parameter in encoder.parameters()
            if (id(parameter) in muon_ids and
                id(parameter) not in auxiliary_encoder_ids)]
        encoder_adam_params = [
            parameter for parameter in encoder.parameters()
            if (id(parameter) not in muon_ids and
                id(parameter) not in auxiliary_encoder_ids)]
        if not muon_params:
            raise RuntimeError("No eligible encoder Linear weights for Muon")
        muon_group = {
            "name": "encoder",
            "params": muon_params,
            "initial_lr": float(optimizer_cfg["muon_lr"]),
        }
        adam_groups = [
            {
                "name": "encoder",
                "params": encoder_adam_params,
                "initial_lr": float(optimizer_cfg["encoder_lr"]),
            },
            groups[1],
            groups[2],
        ]
        adam_groups.extend(
            group for group in groups
            if group.get("name") in (
                "predictive_reconstruction",
                "historyattention_group",
                "dictionary_attention"))
        if optimizer_type == "hybrid_mimuon_adam":
            optimizer = HybridMiMuonAdam(
                muon_group, adam_groups, optimizer_cfg)
        else:
            optimizer = HybridMuonAdam(
                muon_group, adam_groups, optimizer_cfg)
        if rank == 0:
            logger.info(
                "Hybrid optimizer: %s=%d tensors/%d params; "
                "Adam auxiliary=%d params",
                ("MiMuon" if optimizer_type == "hybrid_mimuon_adam"
                 else "Muon"),
                len(muon_params), sum(p.numel() for p in muon_params),
                sum(p.numel() for group in adam_groups
                    for p in group["params"]))
            if optimizer_type == "hybrid_mimuon_adam":
                logger.info(
                    "MiMuon controls: threshold=%.3e "
                    "SGDM-lr-multiplier=%.3f",
                    float(optimizer_cfg["mimuon_threshold"]),
                    float(optimizer_cfg.get(
                        "mimuon_sgdm_lr_multiplier", 1.0)))
    else:
        raise ValueError("Unsupported optimizer type: {}".format(
            optimizer_type))
    configured_initial_lrs = [
        float(group["initial_lr"]) for group in optimizer.param_groups]
    if rank == 0 and history_group_params:
        logger.info(
            "Grouped HistoryAttention optimizer: %d tensors/%d params at "
            "base lr %.3e",
            len(history_group_params),
            sum(parameter.numel() for parameter in history_group_params),
            float(history_group_lr))
    if rank == 0 and dictionary_params:
        logger.info(
            "Token dictionary attention optimizer: %d tensors/%d params at "
            "base lr %.3e",
            len(dictionary_params),
            sum(parameter.numel() for parameter in dictionary_params),
            float(dictionary_lr))
    if rank == 0 and predictive_decoder_params:
        logger.info(
            "Predictive reconstruction optimizer: %d tensors/%d params at "
            "base lr %.3e",
            len(predictive_decoder_params),
            sum(parameter.numel()
                for parameter in predictive_decoder_params),
            float(predictive_decoder_lr))

    amp_cfg = opt.get("amp") or {}
    amp_enabled = bool(amp_cfg.get("enable", True)) and device.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if str(amp_cfg.get("dtype", "bf16")).lower() == "bf16"
        else torch.float16)
    scaler = _make_grad_scaler(
        amp_enabled and amp_dtype == torch.float16)

    current_step = 0
    if resume_path:
        load_optimizer = _should_load_optimizer(
            optimizer_cfg.get("resume_optimizer", True),
            resume_path, models_dir)
        allow_shape_adaptation = bool(
            opt.get("initialization", {}).get(
                "allow_shape_adaptation", False))
        allow_new_dictionary_attention = bool(
            opt.get("initialization", {}).get(
                "allow_new_dictionary_attention", False))
        allow_new_scale_conditioning = bool(
            opt.get("initialization", {}).get(
                "allow_new_scale_conditioning", False))
        allow_new_predictive_reconstruction = bool(
            opt.get("initialization", {}).get(
                "allow_new_predictive_reconstruction", False))
        load_legacy_predictor = bool(
            opt.get("initialization", {}).get(
                "load_legacy_predictor", True))
        current_step = _load_checkpoint(
            resume_path, model, optimizer, scaler, device,
            load_optimizer=load_optimizer,
            allow_shape_adaptation=allow_shape_adaptation,
            allow_new_dictionary_attention=allow_new_dictionary_attention,
            allow_new_scale_conditioning=allow_new_scale_conditioning,
            allow_new_predictive_reconstruction=(
                allow_new_predictive_reconstruction),
            load_legacy_predictor=load_legacy_predictor)
        # optimizer.load_state_dict restores the checkpoint's param-group
        # metadata, including stale initial_lr values. Reapply the current
        # experiment's configured base LRs so an intentional LR override on
        # resume actually controls the per-step cosine schedule below.
        if len(optimizer.param_groups) != len(configured_initial_lrs):
            raise RuntimeError(
                "Optimizer group count changed on resume: {} versus {}".format(
                    len(optimizer.param_groups), len(configured_initial_lrs)))
        for group, initial_lr in zip(
                optimizer.param_groups, configured_initial_lrs):
            group["initial_lr"] = float(initial_lr)
        if rank == 0:
            logger.info("Resumed from %s at step %d", resume_path, current_step)
            if not load_optimizer:
                logger.info("Started fresh %s optimizer state", optimizer_type)
            logger.info(
                "Configured optimizer base LRs after resume: %s",
                [group["initial_lr"] for group in optimizer.param_groups])
    elif rank == 0 and bool(opt["train"].get("save_initial", True)):
        _save_checkpoint(
            models_dir, model, optimizer, scaler, 0, rank, False)

    external_warm_start = bool(
        resume_path and
        os.path.realpath(os.path.dirname(resume_path)) !=
        os.path.realpath(models_dir))
    reset_predictive_output = bool(
        (opt["objective"].get("predictive_reconstruction") or {}).get(
            "reset_final_on_resume", False))
    if external_warm_start and reset_predictive_output:
        bare = _bare_model(model)
        gain = float(
            (opt["objective"].get("predictive_reconstruction") or {}).get(
                "gain_init", 1.0))
        bare.student.predictive_reconstruction.reset_output(gain=gain)
        bare.student_ema.predictive_reconstruction.reset_output(gain=gain)
        # A reset output must not inherit Adam moments from the discarded
        # decoder direction, even when a caller explicitly resumes optimizer
        # state from the same task.
        for parameter in bare.student.predictive_reconstruction.parameters():
            if hasattr(optimizer, "discard_state"):
                optimizer.discard_state(parameter)
            else:
                optimizer.state.pop(parameter, None)
        bare._ema_student_params = None
        bare._ema_target_params = None
        if rank == 0:
            logger.info(
                "Reset Predictive Fusion final convolution to zero and "
                "gains to %.3f after external checkpoint load", gain)

    compiled = _compile_training_paths(
        model, opt["train"].get("torch_compile", False))
    normal_steps = int(dataset_opt.get("normal_steps_per_cycle", 9))
    use_aligned_steps = bool(
        dataset_opt.get("use_aligned_jepa_steps", True))
    sampler_start_step = current_step
    if not bool(dataset_opt.get("replay_sampler_history", True)):
        cycle_steps = normal_steps + (
            len(scales) if use_aligned_steps else 0)
        sampler_start_step = current_step % cycle_steps
        if rank == 0:
            logger.info(
                "Reset sampler stream on warm start; preserving cycle "
                "position %d/%d", sampler_start_step, cycle_steps)
    sampler = InfiniteBalancedMultiScaleBatchSampler(
        len(dataset),
        dataset_opt["dataloader_batch_size_by_scale"],
        int(dataset_opt["aligned_global_batch_size"]),
        scales, world_size, rank, seed,
        normal_steps=normal_steps,
        start_step=sampler_start_step,
        use_aligned_steps=use_aligned_steps)
    total_workers = int(dataset_opt.get("dataloader_num_workers", 0))
    workers = total_workers // world_size if distributed else total_workers
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=workers,
        **option.get_dataloader_runtime_kwargs(dataset_opt, workers))

    if distributed:
        model = DistributedDataParallel(
            model,
            device_ids=[torch.cuda.current_device()],
            find_unused_parameters=False,
            broadcast_buffers=False,
            gradient_as_bucket_view=True,
            static_graph=False)

    test_initial = bool((opt.get("validation") or {}).get(
        "test_initial", False))
    if test_initial and current_step == 0:
        if distributed:
            dist.barrier()
        if rank == 0:
            _log_validation_benchmarks(
                _bare_model(model).student_ema, opt, model_scales,
                device, 0, logger)
        if distributed:
            dist.barrier()

    total_steps = int(
        args.max_steps if args.max_steps is not None
        else opt["train"]["total_iters"])
    checkpoint_print = int(opt["train"].get("checkpoint_print", 500))
    checkpoint_save = int(opt["train"].get("checkpoint_save", 2000))
    checkpoint_test = int(opt["train"].get("checkpoint_test", 2000))
    finite_interval = max(
        1, int(opt["train"].get("finite_check_interval", 100)))
    warmup_steps = int(optimizer_cfg.get("warmup_steps", 0))
    min_factor = float(optimizer_cfg.get("min_lr_factor", 0.1))
    encoder_freeze_steps = max(
        0, int(optimizer_cfg.get("encoder_freeze_steps", 0)))
    ema_start = float(opt["objective"].get("ema_start", 0.996))
    ema_end = float(opt["objective"].get("ema_end", 0.9999))
    ema_foreach = bool(opt["objective"].get("ema_foreach", True))
    jepa_cfg = opt["objective"].get("jepa") or {}
    predictive_cfg = opt["objective"].get(
        "predictive_reconstruction") or {}
    predictive_enabled = bool(predictive_cfg.get("enable", False))
    predictive_training_steps = str(
        predictive_cfg.get("training_steps", "all")).strip().lower()
    predictive_normal_microbatch_size = int(
        predictive_cfg.get("normal_step_microbatch_size", 0))
    ratio_cap = float(jepa_cfg.get("gradient_ratio_cap", 0.10))
    minimum_cosine = float(jepa_cfg.get("minimum_gradient_cosine", -0.10))
    clip_grad = opt["train"].get("clip_grad_norm")
    clip_grad = float(clip_grad) if clip_grad is not None else None

    if rank == 0:
        logger.info("Training samples: %d", len(dataset))
        logger.info("Trainable parameters: %d", _bare_model(
            model).trainable_parameter_count())
        logger.info(
            "Starting step %d / %d; world=%d workers/rank=%d compile=%s",
            current_step, total_steps, world_size, workers, compiled)
        logger.info(
            "Sampler schedule: %d reconstruction steps%s",
            normal_steps,
            (" + {} aligned JEPA steps".format(len(scales))
             if use_aligned_steps else " (aligned JEPA steps disabled)"))

    benchmark_warmup = max(0, int(args.benchmark_warmup))
    benchmark_steps = max(0, int(args.benchmark_steps))
    benchmark_mode = benchmark_steps > 0
    benchmark_seen = 0
    benchmark_start = None
    benchmark_images = 0
    start_step = current_step
    start_time = time.time()
    interval_start = start_time
    interval_images = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for batch in loader:
        if current_step >= total_steps:
            break
        current_step += 1
        scale_values = batch["scale"]
        scale = int(scale_values[0].item())
        aligned_values = batch["aligned_jepa"]
        aligned = bool(int(aligned_values[0].item()))
        if not bool(torch.all(scale_values == scale)):
            raise RuntimeError("A batch mixed scales")
        if not bool(torch.all(aligned_values == int(aligned))):
            raise RuntimeError("A batch mixed normal/aligned modes")

        image_lr = batch["L"].to(device, non_blocking=True)
        image_hr = batch["H"].to(device, non_blocking=True)
        if optimizer_cfg.get("schedule") == "multistep":
            decays = sum(current_step >= int(m) for m in optimizer_cfg["milestones"])
            factor = float(optimizer_cfg.get("gamma", 0.5)) ** decays
        else:
            factor = _cosine_factor(
                current_step, total_steps, warmup_steps, min_factor)
        for group in optimizer.param_groups:
            group_factor = factor
            if group.get("name") == "encoder" and encoder_freeze_steps > 0:
                if current_step <= encoder_freeze_steps:
                    group_factor = 0.0
                else:
                    group_factor = _cosine_factor(
                        current_step - encoder_freeze_steps,
                        max(1, total_steps - encoder_freeze_steps),
                        warmup_steps, min_factor)
            group["lr"] = float(group["initial_lr"]) * group_factor

        # Adam updates its moments even when lr=0.  Reset the frozen encoder's
        # moments exactly once so unfreezing starts from a clean optimizer state.
        if (encoder_freeze_steps > 0 and
                current_step == encoder_freeze_steps + 1 and
                start_step <= encoder_freeze_steps):
            for parameter in _bare_model(model).student.encoder.parameters():
                if hasattr(optimizer, "discard_state"):
                    optimizer.discard_state(parameter)
                else:
                    optimizer.state.pop(parameter, None)
            if rank == 0:
                logger.info(
                    "Unfroze shared encoder at step %d with lr %.3e",
                    current_step, optimizer.param_groups[0]["lr"])

        scheduled_jepa = _jepa_weight(current_step, jepa_cfg)
        apply_jepa = aligned and scheduled_jepa > 0.0
        apply_predictive = bool(
            predictive_enabled and
            (predictive_training_steps == "all" or aligned))
        apply_predictive_microbatch = bool(
            predictive_enabled and not aligned and
            not apply_predictive and
            predictive_normal_microbatch_size > 0)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
                device_type=device.type, dtype=amp_dtype,
                enabled=amp_enabled):
            outputs = model(
                image_lr, image_hr, scale,
                apply_jepa=apply_jepa,
                apply_predictive=apply_predictive,
                apply_predictive_microbatch=apply_predictive_microbatch,
                sigreg_step=current_step)

        effective_jepa = 0.0
        gradient_cosine = float("nan")
        weighted_gradient_ratio = 0.0
        controller_cap = 0.0
        raw_gradient_ratio = 0.0
        controller_cap_active = False
        if apply_jepa:
            (effective_jepa, gradient_cosine, weighted_gradient_ratio,
             controller_cap, raw_gradient_ratio,
             controller_cap_active) = _latent_gradient_controller(
                 outputs, scheduled_jepa, ratio_cap,
                 minimum_cosine, distributed)
        total_loss = (
            outputs["pixel_loss"] +
            outputs["predictive_residual_weight"] *
            outputs["predictive_residual_loss"] +
            float(effective_jepa) * outputs["jepa_loss"] +
            outputs["ddp_zero"])

        if current_step == start_step + 1 or current_step % finite_interval == 0:
            finite = torch.isfinite(total_loss.detach()).to(torch.int32)
            if distributed:
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if not bool(finite.item()):
                raise FloatingPointError(
                    "Non-finite loss at step {} x{} aligned={}".format(
                        current_step, scale, aligned))

        scaler.scale(total_loss).backward()
        _bare_model(model).clear_inactive_predictive_gradients(
            scale, apply_jepa=apply_jepa,
            apply_predictive=apply_predictive,
            apply_predictive_microbatch=apply_predictive_microbatch)
        if clip_grad is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [parameter for group in optimizer.param_groups
                 for parameter in group["params"]], clip_grad)
        scaler.step(optimizer)
        scaler.update()
        momentum = _ema_momentum(
            current_step, total_steps, ema_start, ema_end)
        _bare_model(model).update_ema(momentum, foreach=ema_foreach)

        global_images = int(image_lr.shape[0]) * world_size
        interval_images += global_images
        if benchmark_mode:
            benchmark_seen += 1
            if benchmark_seen == benchmark_warmup:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                benchmark_start = time.time()
                benchmark_images = 0
            elif benchmark_seen > benchmark_warmup:
                if benchmark_start is None:
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    benchmark_start = time.time()
                benchmark_images += global_images
            if benchmark_seen >= benchmark_warmup + benchmark_steps:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed = time.time() - benchmark_start
                if rank == 0:
                    logger.info(
                        "BENCHMARK measured=%d images/s=%.3f sec/step=%.4f "
                        "peak_mem=%.2fGB",
                        benchmark_steps,
                        benchmark_images / max(elapsed, 1e-12),
                        elapsed / benchmark_steps,
                        torch.cuda.max_memory_allocated(device) / (1024 ** 3))
                break

        if current_step % checkpoint_print == 0:
            metrics = _reduce_metrics({
                "loss": total_loss.detach(),
                "pixel": outputs["pixel_loss"].detach(),
                "predictive_residual": outputs[
                    "predictive_residual_loss"].detach(),
                "predictive_correction_rms": outputs[
                    "predictive_correction_rms"].detach(),
                "predictive_target_rms": outputs[
                    "predictive_target_rms"].detach(),
                "predictive_residual_cosine": outputs[
                    "predictive_residual_cosine"].detach(),
                "jepa": outputs["jepa_loss"].detach(),
                "prediction": outputs["prediction_loss"].detach(),
                "sigreg": outputs["sigreg_loss"].detach(),
                "jepa_weight": total_loss.new_tensor(effective_jepa),
                "jepa_scheduled_weight": total_loss.new_tensor(
                    scheduled_jepa if apply_jepa else 0.0),
                "controller_cap": total_loss.new_tensor(controller_cap),
                "raw_gradient_ratio": total_loss.new_tensor(
                    raw_gradient_ratio),
                "controller_cap_active": total_loss.new_tensor(
                    float(controller_cap_active)),
                "gradient_cosine": total_loss.new_tensor(gradient_cosine),
                "weighted_gradient_ratio": total_loss.new_tensor(
                    weighted_gradient_ratio),
                "predictive_gain": outputs[
                    "predictive_gain"].detach(),
            }, distributed, world_size)
            now = time.time()
            throughput = interval_images / max(now - interval_start, 1e-12)
            interval_start = now
            interval_images = 0
            if rank == 0:
                elapsed_steps = max(1, current_step - start_step)
                eta = _format_eta(
                    (now - start_time) / elapsed_steps *
                    (total_steps - current_step))
                memory_gb = (
                    torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                    if device.type == "cuda" else 0.0)
                logger.info(
                    "<iter:%8d x%d aligned=%d eta:%s> "
                    "lr=%.3e pixel=%.4e jepa=%.4e pred=%.4e "
                    "sigreg=%.4e jsched=%.3e jcap=%.3e jw=%.3e "
                    "graw=%.3f gcos=%.3f gratio=%.3f capped=%.0f "
                    "pgain=%.3e pres=%.4e prms=%.3e trms=%.3e "
                    "pcos=%.3f "
                    "images/s=%.2f peak_mem=%.2fGB",
                    current_step, scale, int(aligned), eta,
                    optimizer.param_groups[0]["lr"], metrics["pixel"],
                    metrics["jepa"], metrics["prediction"],
                    metrics["sigreg"], metrics["jepa_scheduled_weight"],
                    metrics["controller_cap"], metrics["jepa_weight"],
                    metrics["raw_gradient_ratio"],
                    metrics["gradient_cosine"],
                    metrics["weighted_gradient_ratio"],
                    metrics["controller_cap_active"],
                    metrics["predictive_gain"],
                    metrics["predictive_residual"],
                    metrics["predictive_correction_rms"],
                    metrics["predictive_target_rms"],
                    metrics["predictive_residual_cosine"],
                    throughput, memory_gb)
                if hasattr(optimizer, "get_mimuon_diagnostics"):
                    mimuon_metrics = optimizer.get_mimuon_diagnostics(
                        reset=True)
                    logger.info(
                        "MiMuon interval: Muon=%d SGDM=%d "
                        "Muon-fraction=%.3f momentum-norm "
                        "mean/min/max=%.3e/%.3e/%.3e "
                        "delta-norm-mean Muon/SGDM=%.3e/%.3e",
                        mimuon_metrics["muon_tensors"],
                        mimuon_metrics["sgdm_tensors"],
                        mimuon_metrics["muon_fraction"],
                        mimuon_metrics["momentum_norm_mean"],
                        mimuon_metrics["momentum_norm_min"],
                        mimuon_metrics["momentum_norm_max"],
                        mimuon_metrics["muon_update_norm_mean"],
                        mimuon_metrics["sgdm_update_norm_mean"])
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)

        if checkpoint_save > 0 and current_step % checkpoint_save == 0:
            if rank == 0:
                logger.info("Saving multi-scale checkpoint at step %d", current_step)
            _save_checkpoint(
                models_dir, model, optimizer, scaler,
                current_step, rank, distributed)

        if checkpoint_test > 0 and current_step % checkpoint_test == 0:
            if distributed:
                dist.barrier()
            _log_validation_benchmarks(
                _bare_model(model).student_ema, opt, model_scales,
                device, current_step, logger, distributed=distributed,
                rank=rank, world_size=world_size)
            if distributed:
                dist.barrier()

    if not benchmark_mode and current_step > start_step and (
            checkpoint_save <= 0 or current_step % checkpoint_save != 0):
        _save_checkpoint(
            models_dir, model, optimizer, scaler,
            current_step, rank, distributed)
    if rank == 0 and not benchmark_mode:
        logger.info("Multi-scale SR-JEPA training stopped at step %d", current_step)
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
