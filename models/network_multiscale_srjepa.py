"""One-checkpoint x2/x3/x4 SR-JEPA with a shared dense encoder.

The deployed graph contains one SR-JEPA encoder, scale-routed reconstruction
modules, and one PixelShuffle reconstruction head per scale.  Optionally, the
action-conditioned HR latent predictor is retained at inference and its dense
HR prediction supplies a zero-gated residual correction to the reconstructed
image.  The EMA HR target remains training-only.

The split deliberately follows the existing single-scale SRJEPA forward path:
``forward_encoder`` produces the padded dense latent and the selected head
decodes that latent before the result is cropped back to ``H*s, W*s``.  With a
zero adapter and encoder/head weights copied from a single-scale checkpoint,
the corresponding branch is numerically identical to the original model.
"""

from __future__ import annotations

import copy
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .lejepa import EppsPulleySIGReg, build_crossscale_srjepa_predictor
from .network_srjepa import SRJEPA, Upsample, UpsampleOneStep


_DECODER_PREFIXES = (
    "conv_before_upsample.",
    "upsample.",
    "conv_last.",
    "conv_up1.",
    "conv_up2.",
    "conv_hr.",
    "lejepa_predictor.",
)

_WRAPPER_PREFIXES = (
    "module.",
    "_orig_mod.",
    "netE.",
    "netG.",
    "net_g.",
)


def unwrap_checkpoint(state):
    """Return the tensor dictionary from common KAIR checkpoint wrappers."""
    if not isinstance(state, dict):
        raise TypeError("Expected checkpoint dictionary, got {}".format(type(state)))
    for key in ("params_ema", "params", "state_dict", "model", "netE", "netG", "net_g"):
        nested = state.get(key)
        if isinstance(nested, dict):
            return nested
    return state


def normalize_checkpoint_state(state):
    """Strip wrapper prefixes and legacy HistoryAttention parameter names."""
    normalized = OrderedDict()
    for raw_key, value in unwrap_checkpoint(state).items():
        if not torch.is_tensor(value):
            continue
        key = raw_key
        changed = True
        while changed:
            changed = False
            for prefix in _WRAPPER_PREFIXES:
                if key.startswith(prefix):
                    key = key[len(prefix):]
                    changed = True
        if key.endswith("historyattention.query"):
            key = key[:-len("query")] + "eta_s"
        elif key.endswith("historyattention.mix"):
            key = key[:-len("mix")] + "lambda_s"
        if not key.endswith("attn_mask"):
            normalized[key] = value
    return normalized


class ScaleResidualAdapter(nn.Module):
    """Legacy scale-specific correction applied after the shared encoder."""

    def __init__(self, channels, bottleneck=64):
        super().__init__()
        channels = int(channels)
        bottleneck = int(bottleneck)
        self.body = nn.Sequential(
            nn.Conv2d(channels, bottleneck, 1, 1, 0),
            nn.GELU(),
            nn.Conv2d(bottleneck, channels, 1, 1, 0),
        )
        nn.init.kaiming_uniform_(self.body[0].weight, a=5 ** 0.5)
        if self.body[0].bias is not None:
            nn.init.zeros_(self.body[0].bias)
        nn.init.zeros_(self.body[2].weight)
        nn.init.zeros_(self.body[2].bias)

    def forward(self, latent):
        return latent + self.body(latent)


class ScaleTokenResidualAdapter(nn.Module):
    """Cheap scale-specific correction applied between shared encoder stages.

    The last projection is zero-initialized, so this module is exactly the
    identity at construction while all parameters still receive useful
    gradients from the first update.  Operating on token tensors avoids an
    otherwise unnecessary token/image reshape between residual groups.
    """

    def __init__(self, channels, bottleneck=64):
        super().__init__()
        channels = int(channels)
        bottleneck = int(bottleneck)
        self.body = nn.Sequential(
            nn.Linear(channels, bottleneck),
            nn.GELU(),
            nn.Linear(bottleneck, channels),
        )
        nn.init.kaiming_uniform_(self.body[0].weight, a=5 ** 0.5)
        if self.body[0].bias is not None:
            nn.init.zeros_(self.body[0].bias)
        nn.init.zeros_(self.body[2].weight)
        nn.init.zeros_(self.body[2].bias)

    def forward(self, latent):
        return latent + self.body(latent)


class ScaleConditionedStageAdapter(nn.Module):
    """Pre-normalized low-rank scale correction with an identity warm start."""

    def __init__(self, channels, bottleneck=8):
        super().__init__()
        channels = int(channels)
        bottleneck = int(bottleneck)
        self.norm = nn.LayerNorm(channels)
        self.body = nn.Sequential(
            nn.Linear(channels, bottleneck),
            nn.GELU(),
            nn.Linear(bottleneck, channels),
        )
        nn.init.kaiming_uniform_(self.body[0].weight, a=5 ** 0.5)
        nn.init.zeros_(self.body[0].bias)
        nn.init.zeros_(self.body[2].weight)
        nn.init.zeros_(self.body[2].bias)

    def forward(self, latent):
        return latent + self.body(self.norm(latent))


class ScaleSRHead(nn.Module):
    """Scale-routed SR reconstruction tail."""

    def __init__(self, embed_dim, scale, out_channels=3, num_features=64,
                 upsampler="pixelshuffle"):
        super().__init__()
        self.scale = int(scale)
        self.upsampler = str(upsampler).strip().lower()
        if self.upsampler == "pixelshuffle":
            self.conv_before_upsample = nn.Sequential(
                nn.Conv2d(int(embed_dim), int(num_features), 3, 1, 1),
                nn.LeakyReLU(inplace=True),
            )
            self.upsample = Upsample(self.scale, int(num_features))
            self.conv_last = nn.Conv2d(
                int(num_features), int(out_channels), 3, 1, 1)
        elif self.upsampler == "pixelshuffledirect":
            self.upsample = UpsampleOneStep(
                self.scale, int(embed_dim), int(out_channels))
        elif self.upsampler == "nearest+conv":
            if self.scale != 4:
                raise ValueError(
                    "nearest+conv reconstruction supports only x4, got x{}"
                    .format(self.scale))
            self.conv_before_upsample = nn.Sequential(
                nn.Conv2d(int(embed_dim), int(num_features), 3, 1, 1),
                nn.LeakyReLU(inplace=True),
            )
            self.conv_up1 = nn.Conv2d(
                int(num_features), int(num_features), 3, 1, 1)
            self.conv_up2 = nn.Conv2d(
                int(num_features), int(num_features), 3, 1, 1)
            self.conv_hr = nn.Conv2d(
                int(num_features), int(num_features), 3, 1, 1)
            self.conv_last = nn.Conv2d(
                int(num_features), int(out_channels), 3, 1, 1)
            self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        else:
            raise ValueError(
                "Unsupported multiscale reconstruction upsampler: {}".format(
                    upsampler))

    def forward(self, latent):
        if self.upsampler == "pixelshuffledirect":
            return self.upsample(latent)
        if self.upsampler == "nearest+conv":
            output = self.conv_before_upsample(latent)
            output = self.lrelu(self.conv_up1(F.interpolate(
                output, scale_factor=2, mode="nearest")))
            output = self.lrelu(self.conv_up2(F.interpolate(
                output, scale_factor=2, mode="nearest")))
            output = self.lrelu(self.conv_hr(output))
            return self.conv_last(output)
        return self.conv_last(self.upsample(self.conv_before_upsample(latent)))


class PredictedLatentResidualDecoder(nn.Module):
    """Decode a predicted HR latent into an RGB residual correction.

    The latent predictor already represents the ``s * s`` HR subpixel phases
    explicitly through learned queries.  Decoding at HR resolution preserves
    those phase-specific predictions instead of reducing them back to the LR
    grid.  A zero-initialized final convolution with a unit gain provides an
    exact warm start while allowing the residual direction, rather than only a
    scalar gate, to receive the first pixel-loss update.
    """

    def __init__(self, channels, scales, hidden=32, gain_init=0.0,
                 zero_init_final=False, learn_gain=True):
        super().__init__()
        channels = int(channels)
        hidden = int(hidden)
        if hidden < 1:
            raise ValueError(
                "predictive reconstruction hidden width must be positive")
        self.scales = tuple(int(scale) for scale in scales)
        self.body = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, 1, 0),
            nn.GELU(),
            nn.Conv2d(hidden, 3, 3, 1, 1),
        )
        nn.init.kaiming_uniform_(self.body[0].weight, a=5 ** 0.5)
        nn.init.zeros_(self.body[0].bias)
        if bool(zero_init_final):
            nn.init.zeros_(self.body[2].weight)
            nn.init.zeros_(self.body[2].bias)
        else:
            nn.init.kaiming_uniform_(self.body[2].weight, a=5 ** 0.5)
            nn.init.zeros_(self.body[2].bias)
        self.gains = nn.ParameterDict({
            str(scale): nn.Parameter(
                torch.tensor(float(gain_init)),
                requires_grad=bool(learn_gain))
            for scale in self.scales
        })

    @torch.no_grad()
    def reset_output(self, gain=1.0):
        """Restore an exact zero-residual warm start after checkpoint load."""
        nn.init.zeros_(self.body[2].weight)
        nn.init.zeros_(self.body[2].bias)
        for parameter in self.gains.values():
            parameter.fill_(float(gain))

    def forward(self, predicted_latent, scale, output_size=None):
        scale = int(scale)
        key = str(scale)
        if key not in self.gains:
            raise ValueError(
                "scale {} is not configured in {}".format(
                    scale, self.scales))
        correction = self.body(predicted_latent)
        if output_size is not None:
            height, width = (int(value) for value in output_size)
            correction = correction[:, :, :height, :width]
        gain = self.gains[key].to(dtype=correction.dtype)
        return gain * correction


class MultiScaleSRJEPA(nn.Module):
    """Deployable discrete x2/x3/x4 SR model stored in one checkpoint."""

    def __init__(self, network_cfg, scales=(2, 3, 4), adapter_bottleneck=64,
                 adapter_layout="final", stage_adapter_bottleneck=0,
                 predictor_cfg=None, predictive_reconstruction_cfg=None):
        super().__init__()
        cfg = copy.deepcopy(dict(network_cfg))
        cfg.pop("net_type", None)
        cfg.pop("scale", None)
        head_upsampler = str(
            cfg.get("upsampler", "pixelshuffle")).strip().lower()
        cfg["upscale"] = 1
        # The encoder's scale-1 tail is deleted below. Keep its constructor on
        # the legacy path and route the requested tail type to ``self.heads``.
        cfg["upsampler"] = "pixelshuffle"
        cfg["srjepa"] = {"enable": False}
        cfg["lejepa_cfg"] = {"enable": False}

        self.scales = tuple(int(scale) for scale in scales)
        if not self.scales or len(set(self.scales)) != len(self.scales):
            raise ValueError("scales must be a non-empty unique sequence")
        if any(scale < 2 for scale in self.scales):
            raise ValueError("SR scales must be >= 2, got {}".format(self.scales))
        history_key = (
            "historyattention_cfg"
            if "historyattention_cfg" in cfg
            else "historyattention")
        history_cfg = copy.deepcopy(cfg.get(history_key, {}) or {})
        scale_conditioning_cfg = copy.deepcopy(
            history_cfg.get("scale_conditioning", {}) or {})
        if bool(scale_conditioning_cfg.get("enable", False)):
            configured_scales = tuple(int(scale) for scale in
                                      scale_conditioning_cfg.get(
                                          "scales", self.scales))
            if configured_scales != self.scales:
                raise ValueError(
                    "HistoryAttention scales {} must match objective scales {}"
                    .format(configured_scales, self.scales))
            scale_conditioning_cfg["scales"] = list(self.scales)
            history_cfg["scale_conditioning"] = scale_conditioning_cfg
            cfg[history_key] = history_cfg
        self.adapter_layout = str(adapter_layout).strip().lower()
        if self.adapter_layout not in ("final", "distributed"):
            raise ValueError(
                "adapter_layout must be final or distributed, got {}".format(
                    adapter_layout))
        self.stage_adapter_bottleneck = int(stage_adapter_bottleneck)
        if self.stage_adapter_bottleneck < 0:
            raise ValueError(
                "stage_adapter_bottleneck must be non-negative, got {}".format(
                    self.stage_adapter_bottleneck))
        if (self.adapter_layout == "distributed" and
                self.stage_adapter_bottleneck > 0):
            raise ValueError(
                "additional stage adapters cannot be combined with the "
                "distributed adapter layout")

        self.encoder = SRJEPA(**cfg)
        # The encoder constructor creates a scale-1 tail.  It is never used and
        # must not pollute the shared/deployed checkpoint.
        for name in (
                "conv_before_upsample", "upsample", "conv_last",
                "conv_up1", "conv_up2", "conv_hr", "lrelu"):
            if hasattr(self.encoder, name):
                delattr(self.encoder, name)

        embed_dim = int(cfg.get("embed_dim", 180))
        in_chans = int(cfg.get("in_chans", 3))
        if self.adapter_layout == "final":
            # Backward-compatible layout used by all existing checkpoints.
            self.adapters = nn.ModuleDict({
                str(scale): ScaleResidualAdapter(
                    embed_dim, bottleneck=adapter_bottleneck)
                for scale in self.scales
            })
        else:
            # Reallocate the former single rank-64 output adapter budget across
            # all six encoder stages.  With the production 6-stage/180-channel
            # model, rank 10 gives 68,220 parameters versus 69,852 for the old
            # three rank-64 adapters.
            self.stage_adapters = nn.ModuleDict({
                str(scale): nn.ModuleList([
                    ScaleTokenResidualAdapter(
                        embed_dim, bottleneck=adapter_bottleneck)
                    for _ in self.encoder.layers
                ])
                for scale in self.scales
            })
        if self.stage_adapter_bottleneck > 0:
            # Keep the learned final adapter and add small, zero-initialized
            # corrections throughout the encoder.  This is an exact functional
            # warm start from existing final-adapter checkpoints.
            self.scale_stage_adapters = nn.ModuleDict({
                str(scale): nn.ModuleList([
                    ScaleConditionedStageAdapter(
                        embed_dim, bottleneck=self.stage_adapter_bottleneck)
                    for _ in self.encoder.layers
                ])
                for scale in self.scales
            })
        else:
            self.scale_stage_adapters = None
        self.heads = nn.ModuleDict({
            str(scale): ScaleSRHead(
                embed_dim, scale, out_channels=in_chans,
                upsampler=head_upsampler)
            for scale in self.scales
        })
        predictive_cfg = copy.deepcopy(
            dict(predictive_reconstruction_cfg or {}))
        self.predictive_reconstruction_enabled = bool(
            predictive_cfg.get("enable", False))
        if self.predictive_reconstruction_enabled:
            predictor_options = copy.deepcopy(dict(predictor_cfg or {}))
            predictor_options["shared_across_scales"] = True
            self.predictor = build_crossscale_srjepa_predictor(
                predictor_options, embed_dim, self.scales)
            self.predictor.apply(self.encoder._init_weights)
            self.predictive_reconstruction = PredictedLatentResidualDecoder(
                embed_dim,
                self.scales,
                hidden=int(predictive_cfg.get("hidden", 32)),
                gain_init=float(predictive_cfg.get("gain_init", 0.0)),
                zero_init_final=bool(
                    predictive_cfg.get("zero_init_final", False)),
                learn_gain=bool(predictive_cfg.get("learn_gain", True)),
            )
        else:
            self.predictor = None
            self.predictive_reconstruction = None

    def _validate_scale(self, scale):
        scale = int(scale)
        if scale not in self.scales:
            raise ValueError(
                "scale {} is not configured in {}".format(scale, self.scales))
        return scale

    def encode_padded(self, image_lr, scale):
        """Encode with scale-routed adapters between shared residual stages."""
        scale = self._validate_scale(scale)
        encoder = self.encoder
        if (self.adapter_layout == "final" and
                self.scale_stage_adapters is None):
            return encoder.forward_encoder(image_lr, scale=scale)
        image_lr = encoder.check_image_size(image_lr)
        mean = encoder.mean.to(dtype=image_lr.dtype)
        image_lr = (image_lr - mean) * encoder.img_range
        shallow = encoder.conv_first(image_lr)

        image_size = (shallow.shape[2], shallow.shape[3])
        tokens = encoder.patch_embed(shallow)
        if encoder.ape:
            tokens = tokens + encoder.absolute_pos_embed
        tokens = encoder.pos_drop(tokens)

        adapters = (
            self.stage_adapters[str(scale)]
            if self.adapter_layout == "distributed"
            else self.scale_stage_adapters[str(scale)])
        if encoder.historyattention is None:
            for stage_index, (layer, adapter) in enumerate(
                    zip(encoder.layers, adapters)):
                tokens = adapter(layer(tokens, image_size))
                tokens = encoder.apply_dictionary_attention(
                    tokens, stage_index)
        else:
            history = [tokens]
            last_stage = len(encoder.layers) - 1
            for stage_index, (layer, adapter) in enumerate(
                    zip(encoder.layers, adapters)):
                tokens = adapter(layer(tokens, image_size))
                tokens = encoder.apply_dictionary_attention(
                    tokens, stage_index)
                # History Attention must observe the conditioned stage output;
                # otherwise the next stage would partially erase scale action.
                history.append(tokens)
                if stage_index < last_stage:
                    tokens = encoder.historyattention(
                        history, stage_index, scale=scale)

        tokens = encoder.norm(tokens)
        features = encoder.patch_unembed(tokens, image_size)
        return encoder.conv_after_body(features) + shallow

    def encode_padded_eager(self, image_lr, scale):
        """Bypass a compiled training wrapper for variable-size validation."""
        function = self.encode_padded
        function = getattr(function, "_torchdynamo_orig_callable", function)
        return function(image_lr, scale)

    def decode_padded(self, latent, scale, input_height, input_width):
        scale = self._validate_scale(scale)
        if self.adapter_layout == "final":
            latent = self.adapters[str(scale)](latent)
        output = self.heads[str(scale)](latent)
        mean = self.encoder.mean.to(dtype=output.dtype)
        output = output / self.encoder.img_range + mean
        return output[:, :, :int(input_height) * scale, :int(input_width) * scale]

    def predict_hr_latent(self, latent, scale, eager=False):
        if self.predictor is None:
            return None
        function = self.predictor.forward
        if eager:
            function = getattr(function, "_torchdynamo_orig_callable", function)
        return function(latent, scale)

    def _add_predictive_reconstruction(
            self, output, predicted_latent, scale):
        if self.predictive_reconstruction is None:
            return output
        correction = self.predictive_reconstruction(
            predicted_latent, scale, output_size=output.shape[-2:])
        return output + correction.to(dtype=output.dtype)

    def forward(self, image_lr, scale, return_latent=False,
                return_predicted_latent=False, apply_predictive=True):
        height, width = image_lr.shape[-2:]
        latent_padded = self.encode_padded(image_lr, scale)
        output = self.decode_padded(latent_padded, scale, height, width)
        latent = latent_padded[:, :, :height, :width]
        predicted_latent = (
            self.predict_hr_latent(latent, scale)
            if bool(apply_predictive) else None)
        if predicted_latent is not None:
            output = self._add_predictive_reconstruction(
                output, predicted_latent, scale)
        if not return_latent:
            return output
        # JEPA predicts an exact geometric s-fold target.  Remove only the
        # encoder's window padding; the pixel head intentionally retains it for
        # boundary context and crops after reconstruction, matching SRJEPA.
        if return_predicted_latent:
            return output, latent, latent_padded, predicted_latent
        return output, latent, latent_padded

    def forward_eager(self, image_lr, scale):
        """Variable-resolution inference without torch.compile recompilation."""
        height, width = image_lr.shape[-2:]
        latent_padded = self.encode_padded_eager(image_lr, scale)
        output = self.decode_padded(latent_padded, scale, height, width)
        latent = latent_padded[:, :, :height, :width]
        predicted_latent = self.predict_hr_latent(
            latent, scale, eager=True)
        if predicted_latent is not None:
            output = self._add_predictive_reconstruction(
                output, predicted_latent, scale)
        return output

    def reconstruction_parameters(self):
        adapter_module = (
            self.adapters
            if self.adapter_layout == "final"
            else self.stage_adapters)
        yield from adapter_module.parameters()
        if self.scale_stage_adapters is not None:
            yield from self.scale_stage_adapters.parameters()
        yield from self.heads.parameters()
        if self.predictive_reconstruction is not None:
            yield from self.predictive_reconstruction.parameters()

    def load_initialization(self, encoder_state, head_states):
        """Load one shared encoder, scale heads, and optional final adapters.

        Args:
            encoder_state: checkpoint/state dictionary supplying shared weights.
            head_states: mapping ``scale -> checkpoint/state dictionary``.

        Returns a count dictionary and raises on every missing/mismatched trainable
        tensor; silently regenerated attention masks are the only allowed misses.
        """
        source = normalize_checkpoint_state(encoder_state)
        target = self.encoder.state_dict()
        matched = {}
        missing = []
        mismatched = []
        for key, value in target.items():
            if key.endswith("attn_mask"):
                continue
            candidate = source.get(key)
            if candidate is None:
                candidate = source.get("encoder." + key)
            if candidate is None:
                if key.endswith((
                        "historyattention.scale_eta_delta",
                        "historyattention.scale_lambda_delta")):
                    continue
                missing.append(key)
            elif tuple(candidate.shape) != tuple(value.shape):
                mismatched.append((key, tuple(candidate.shape), tuple(value.shape)))
            else:
                matched[key] = candidate
        if missing or mismatched:
            raise RuntimeError(
                "Encoder initialization mismatch: missing={} mismatched={}".format(
                    missing[:12], mismatched[:12]))
        self.encoder.load_state_dict(matched, strict=False)

        head_counts = {}
        for scale in self.scales:
            if scale not in head_states and str(scale) not in head_states:
                raise KeyError("Missing x{} head checkpoint".format(scale))
            raw = head_states.get(scale, head_states.get(str(scale)))
            source_head = normalize_checkpoint_state(raw)
            head = self.heads[str(scale)]
            target_head = head.state_dict()
            selected = {}
            missing_head = []
            mismatched_head = []
            for key, value in target_head.items():
                candidate = source_head.get(key)
                if candidate is None:
                    candidate = source_head.get(
                        "heads.{}.{}".format(scale, key))
                if candidate is None:
                    missing_head.append(key)
                elif tuple(candidate.shape) != tuple(value.shape):
                    mismatched_head.append(
                        (key, tuple(candidate.shape), tuple(value.shape)))
                else:
                    selected[key] = candidate
            if missing_head or mismatched_head:
                raise RuntimeError(
                    "x{} head initialization mismatch: missing={} mismatched={}".format(
                        scale, missing_head, mismatched_head))
            head.load_state_dict(selected, strict=True)
            head_counts[scale] = len(selected)
        final_adapter_counts = {}
        if self.adapter_layout == "final":
            for scale in self.scales:
                adapter = self.adapters[str(scale)]
                target_adapter = adapter.state_dict()
                prefix = "adapters.{}.".format(scale)
                has_adapter = any(
                    prefix + key in source for key in target_adapter)
                if not has_adapter:
                    final_adapter_counts[scale] = 0
                    continue
                selected = {}
                missing_adapter = []
                mismatched_adapter = []
                for key, value in target_adapter.items():
                    candidate = source.get(prefix + key)
                    if candidate is None:
                        missing_adapter.append(key)
                    elif tuple(candidate.shape) != tuple(value.shape):
                        mismatched_adapter.append(
                            (key, tuple(candidate.shape), tuple(value.shape)))
                    else:
                        selected[key] = candidate
                if missing_adapter or mismatched_adapter:
                    raise RuntimeError(
                        "x{} final-adapter initialization mismatch: missing={} "
                        "mismatched={}".format(
                            scale, missing_adapter, mismatched_adapter))
                adapter.load_state_dict(selected, strict=True)
                final_adapter_counts[scale] = len(selected)

        counts = {
            "encoder": len(matched),
            "heads": head_counts,
        }
        if self.adapter_layout == "distributed":
            counts["stage_adapters"] = sum(
                len(adapters) for adapters in self.stage_adapters.values())
        else:
            counts["final_adapters"] = len(self.adapters)
            counts["final_adapter_tensors"] = final_adapter_counts
        if self.scale_stage_adapters is not None:
            counts["additional_stage_adapters"] = sum(
                len(adapters)
                for adapters in self.scale_stage_adapters.values())
        return counts


class MultiScaleSRJEPAObjective(nn.Module):
    """Joint pixel + intermittent JEPA training graph.

    ``student_ema`` is both the deployable EMA model and the stop-gradient HR
    target encoder.  Thus only one EMA copy is stored and the exported E
    checkpoint is immediately usable for all scales.
    """

    def __init__(self, network_cfg, objective_cfg):
        super().__init__()
        cfg = copy.deepcopy(dict(objective_cfg))
        self.scales = tuple(int(scale) for scale in cfg.get("scales", (2, 3, 4)))
        self.pixel_loss_type = str(
            cfg.get("pixel_loss_type", "l1")).strip().lower()
        if self.pixel_loss_type not in ("l1", "mse"):
            raise ValueError(
                "objective.pixel_loss_type must be 'l1' or 'mse', got {!r}"
                .format(self.pixel_loss_type))
        predictor_cfg = dict(cfg.get("predictor") or {})
        predictor_cfg["shared_across_scales"] = True
        predictive_cfg = dict(cfg.get("predictive_reconstruction") or {})
        self.predictive_reconstruction_enabled = bool(
            predictive_cfg.get("enable", False))
        self.predictive_training_steps = str(
            predictive_cfg.get("training_steps", "all")).strip().lower()
        if self.predictive_training_steps not in ("all", "aligned"):
            raise ValueError(
                "predictive_reconstruction.training_steps must be 'all' or "
                "'aligned', got {!r}".format(
                    self.predictive_training_steps))
        self.predictive_normal_microbatch_size = int(
            predictive_cfg.get("normal_step_microbatch_size", 0))
        if self.predictive_normal_microbatch_size < 0:
            raise ValueError(
                "predictive_reconstruction.normal_step_microbatch_size "
                "must be non-negative")
        self.predictive_normal_residual_weight = float(
            predictive_cfg.get("normal_step_residual_weight", 1.0))
        if self.predictive_normal_residual_weight < 0.0:
            raise ValueError(
                "predictive_reconstruction.normal_step_residual_weight "
                "must be non-negative")
        self.student = MultiScaleSRJEPA(
            network_cfg,
            scales=self.scales,
            adapter_bottleneck=int(cfg.get("adapter_bottleneck", 64)),
            adapter_layout=str(cfg.get("adapter_layout", "final")),
            stage_adapter_bottleneck=int(
                cfg.get("stage_adapter_bottleneck", 0)),
            predictor_cfg=predictor_cfg,
            predictive_reconstruction_cfg=predictive_cfg,
        )
        self.student_ema = copy.deepcopy(self.student)
        self.student_ema.requires_grad_(False)
        self.student_ema.eval()

        embed_dim = int(network_cfg.get("embed_dim", 180))
        if self.predictive_reconstruction_enabled:
            # The predictor is part of the deployable student so its EMA copy is
            # exported in ``*_E.pth`` and evaluated by the normal SR path.
            self.aux_predictor = None
        else:
            # Backward-compatible auxiliary-only JEPA path.
            self.aux_predictor = build_crossscale_srjepa_predictor(
                predictor_cfg, embed_dim, self.scales)
            self.aux_predictor.apply(self.student.encoder._init_weights)

        self.sigreg_lambda = float(cfg.get("sigreg_lambda", 0.001))
        if not 0.0 <= self.sigreg_lambda < 1.0:
            raise ValueError("sigreg_lambda must be in [0, 1)")
        self.sigreg = EppsPulleySIGReg(
            num_slices=int(cfg.get("sigreg_num_slices", 32)),
            n_points=int(cfg.get("sigreg_n_points", 17)),
            domain=float(cfg.get("sigreg_domain", 5.0)),
            max_samples=int(cfg.get("sigreg_max_samples", 1024)),
        )
        self._ema_student_params = None
        self._ema_target_params = None

    @property
    def predictor(self):
        if self.predictive_reconstruction_enabled:
            return self.student.predictor
        return self.aux_predictor

    def train(self, mode=True):
        super().train(mode)
        self.student_ema.eval()
        return self

    @staticmethod
    def _clear_module_gradients(module):
        if module is None:
            return
        for parameter in module.parameters():
            parameter.grad = None

    def clear_inactive_predictive_gradients(
            self, scale, apply_jepa, apply_predictive,
            apply_predictive_microbatch=False):
        """Prevent Adam momentum from moving inactive predictive parameters.

        Zero-valued dependencies are still required during backward so DDP sees
        a constant used-parameter set.  A zero gradient, however, is not a true
        freeze for Adam after momentum has accumulated.  Clearing only the
        inactive gradients after DDP reduction and before ``optimizer.step``
        retains the fast reducer path while making aligned-only execution exact.
        """
        scale = str(int(scale))
        # DDP zero-dependencies keep every scale-routed parameter visible to
        # the reducer, but zero gradients would still advance Adam momentum.
        # Convert inactive scale gradients back to ``None`` before stepping.
        adapter_modules = (
            self.student.adapters
            if self.student.adapter_layout == "final"
            else self.student.stage_adapters)
        for key, module in adapter_modules.items():
            if key != scale:
                self._clear_module_gradients(module)
        for key, module in self.student.heads.items():
            if key != scale:
                self._clear_module_gradients(module)
        if self.student.scale_stage_adapters is not None:
            for key, module in self.student.scale_stage_adapters.items():
                if key != scale:
                    self._clear_module_gradients(module)

        predictor_active = bool(
            apply_jepa or apply_predictive or apply_predictive_microbatch)
        if not predictor_active:
            self._clear_module_gradients(self.predictor)
        else:
            if hasattr(self.predictor, "hr_queries"):
                for key, parameter in self.predictor.hr_queries.items():
                    if key != scale:
                        parameter.grad = None
            if hasattr(self.predictor, "blocks"):
                for block in self.predictor.blocks:
                    tables = getattr(
                        getattr(block, "cross_attn", None),
                        "relative_position_bias_tables", None)
                    if tables is None:
                        continue
                    for key, parameter in tables.items():
                        if key != scale:
                            parameter.grad = None

        decoder = self.student.predictive_reconstruction
        if decoder is None:
            return
        if not (apply_predictive or apply_predictive_microbatch):
            self._clear_module_gradients(decoder)
            return
        for key, parameter in decoder.gains.items():
            if key != scale:
                parameter.grad = None

    def initialize(self, encoder_state, head_states):
        counts = self.student.load_initialization(encoder_state, head_states)
        self.student_ema.load_state_dict(self.student.state_dict(), strict=True)
        self._ema_student_params = None
        self._ema_target_params = None
        return counts

    def forward(self, image_lr, image_hr, scale, apply_jepa=True,
                apply_predictive=True, apply_predictive_microbatch=False,
                sigreg_step=0):
        scale = int(scale)
        apply_predictive = bool(
            apply_predictive and self.predictive_reconstruction_enabled)
        apply_predictive_microbatch = bool(
            apply_predictive_microbatch and
            self.predictive_reconstruction_enabled and
            self.predictive_normal_microbatch_size > 0)
        if apply_predictive and apply_predictive_microbatch:
            raise ValueError(
                "full Predictive Fusion and its normal-step microbatch "
                "cannot be active together")
        if apply_predictive:
            (prediction, latent, latent_padded,
             predicted_latent) = self.student(
                 image_lr, scale, return_latent=True,
                 return_predicted_latent=True, apply_predictive=True)
        else:
            prediction, latent, latent_padded = self.student(
                image_lr, scale, return_latent=True,
                apply_predictive=False)
            predicted_latent = None
        if tuple(prediction.shape) != tuple(image_hr.shape):
            raise RuntimeError(
                "x{} SR/HR shape mismatch: {} versus {}".format(
                    scale, tuple(prediction.shape), tuple(image_hr.shape)))
        if self.pixel_loss_type == "mse":
            pixel_loss = F.mse_loss(prediction, image_hr)
        else:
            pixel_loss = F.l1_loss(prediction, image_hr)

        zero = pixel_loss.new_zeros(())
        predictive_residual_loss = zero
        predictive_correction_rms = zero
        predictive_target_rms = zero
        predictive_residual_cosine = zero
        if apply_predictive_microbatch:
            microbatch = min(
                self.predictive_normal_microbatch_size,
                int(image_lr.shape[0]))
            # The proven reconstruction path retains its full-batch gradient.
            # The new branch learns the missing RGB residual from a small,
            # detached normal-shape batch so HR prediction does not inflate
            # memory for every sample or perturb the backbone during warmup.
            predicted_latent = self.predictor(
                latent[:microbatch].detach(), scale)
            correction = self.student.predictive_reconstruction(
                predicted_latent, scale,
                output_size=image_hr[:microbatch].shape[-2:])
            target_residual = (
                image_hr[:microbatch] - prediction[:microbatch]).detach()
            predictive_residual_loss = F.l1_loss(
                correction, target_residual)
            correction_float = correction.detach().float()
            target_float = target_residual.detach().float()
            predictive_correction_rms = correction_float.square().mean().sqrt()
            predictive_target_rms = target_float.square().mean().sqrt()
            denominator = (
                correction_float.square().sum().sqrt() *
                target_float.square().sum().sqrt()).clamp_min(
                    torch.finfo(torch.float32).eps)
            predictive_residual_cosine = (
                correction_float * target_float).sum() / denominator

        prediction_loss = zero
        sigreg_loss = zero
        jepa_loss = zero
        if apply_jepa:
            target_height, target_width = image_hr.shape[-2:]
            with torch.no_grad():
                target_latent = self.student_ema.encode_padded(image_hr, scale)
                target_latent = target_latent[
                    :, :, :target_height, :target_width].clone()
            if predicted_latent is None:
                predicted_latent = self.predictor(latent, scale)
            if tuple(predicted_latent.shape) != tuple(target_latent.shape):
                raise RuntimeError(
                    "x{} JEPA prediction/target mismatch: {} versus {}".format(
                        scale, tuple(predicted_latent.shape),
                        tuple(target_latent.shape)))
            prediction_loss = F.smooth_l1_loss(
                predicted_latent.float(), target_latent.detach().float())
            if self.sigreg_lambda > 0.0:
                sigreg_loss = 0.5 * (
                    self.sigreg(latent, int(sigreg_step)) +
                    self.sigreg(predicted_latent, int(sigreg_step) + 10_000_019)
                )
            jepa_loss = (
                (1.0 - self.sigreg_lambda) * prediction_loss +
                self.sigreg_lambda * sigreg_loss)

        # Every scale uses one adapter/head and intermittent steps use the JEPA
        # predictor.  A zero-valued dependency on the inactive parameters keeps
        # the DDP used-parameter set constant without the expensive
        # find_unused_parameters graph traversal.  Weight decay is disabled, so
        # exactly-zero gradients cannot move inactive branches.
        ddp_zero = pixel_loss.new_zeros(())
        adapter_name = (
            "stage_adapters"
            if self.student.adapter_layout == "distributed"
            else "adapters")
        active_prefixes = (
            "{}.{}".format(adapter_name, scale),
            "heads.{}".format(scale),
        )
        if self.student.scale_stage_adapters is not None:
            active_prefixes = active_prefixes + (
                "scale_stage_adapters.{}".format(scale),)
        decoder_active = bool(
            apply_predictive or apply_predictive_microbatch)
        if (self.student.predictive_reconstruction is not None and
                decoder_active):
            active_prefixes = active_prefixes + (
                "predictive_reconstruction.body.",
                "predictive_reconstruction.gains.{}".format(scale),)
        for name, parameter in self.student.named_parameters():
            if not name.startswith(active_prefixes):
                if name.startswith((
                        "stage_adapters.", "scale_stage_adapters.",
                        "adapters.", "heads.",
                        "predictive_reconstruction.body.",
                        "predictive_reconstruction.gains.")):
                    ddp_zero = ddp_zero + parameter.reshape(-1)[0] * 0.0
        predictor_active = bool(
            apply_jepa or apply_predictive or apply_predictive_microbatch)
        if not predictor_active:
            for parameter in self.predictor.parameters():
                ddp_zero = ddp_zero + parameter.reshape(-1)[0] * 0.0
        if predictor_active:
            # The predictor trunk is shared, but each scale owns one HR query
            # grid and one relative-position table per attention block.  Touch
            # the inactive scale tensors explicitly so DDP observes the same
            # parameter set on x2/x3/x4 JEPA steps while retaining the cheaper
            # ``find_unused_parameters=False`` reducer path.
            active_key = str(scale)
            if hasattr(self.predictor, "hr_queries"):
                for key, parameter in self.predictor.hr_queries.items():
                    if key != active_key:
                        ddp_zero = (
                            ddp_zero + parameter.reshape(-1)[0] * 0.0)
            if hasattr(self.predictor, "blocks"):
                for block in self.predictor.blocks:
                    tables = getattr(
                        getattr(block, "cross_attn", None),
                        "relative_position_bias_tables", None)
                    if tables is None:
                        continue
                    for key, parameter in tables.items():
                        if key != active_key:
                            ddp_zero = (
                                ddp_zero + parameter.reshape(-1)[0] * 0.0)

        return {
            "pixel_loss": pixel_loss,
            "predictive_residual_loss": predictive_residual_loss,
            "predictive_residual_weight": pixel_loss.new_tensor(
                self.predictive_normal_residual_weight
                if apply_predictive_microbatch else 0.0),
            "predictive_correction_rms": predictive_correction_rms,
            "predictive_target_rms": predictive_target_rms,
            "predictive_residual_cosine": predictive_residual_cosine,
            "jepa_loss": jepa_loss,
            "prediction_loss": prediction_loss,
            "sigreg_loss": sigreg_loss,
            "prediction": prediction,
            # The padded latent is a common ancestor of the pixel and JEPA
            # branches and is used for cheap gradient-conflict measurement.
            "gradient_anchor": latent_padded,
            "predictive_gain": (
                self.student.predictive_reconstruction.gains[str(scale)]
                if self.student.predictive_reconstruction is not None
                else zero),
            "ddp_zero": ddp_zero,
        }

    @torch.no_grad()
    def update_ema(self, momentum, foreach=True):
        momentum = float(momentum)
        if self._ema_student_params is None:
            student_params = dict(self.student.named_parameters())
            target_params = dict(self.student_ema.named_parameters())
            if student_params.keys() != target_params.keys():
                raise RuntimeError("Student and EMA parameter keys differ")
            self._ema_student_params = [
                student_params[key] for key in student_params]
            self._ema_target_params = [
                target_params[key] for key in student_params]
        if foreach and hasattr(torch, "_foreach_mul_"):
            torch._foreach_mul_(self._ema_target_params, momentum)
            torch._foreach_add_(
                self._ema_target_params, self._ema_student_params,
                alpha=1.0 - momentum)
        else:
            for target, student in zip(
                    self._ema_target_params, self._ema_student_params):
                target.mul_(momentum).add_(student, alpha=1.0 - momentum)

    def trainable_parameter_count(self):
        return sum(
            parameter.numel() for parameter in self.parameters()
            if parameter.requires_grad)
