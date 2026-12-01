# SRJEPA network definition.
# It keeps module attribute names checkpoint-compatible with existing SR-JEPA checkpoints,
# but removes the Ising/IRB refinement path from the transformer blocks.

import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
import json
from torch.nn.attention.flex_attention import flex_attention
# Tile sizes for the flex backend; the defaults exceed the RTX 5090's 101 KB shared memory.
_FLEX_OPTIONS = json.loads(os.environ.get(
    "SRJEPA_FLEX_OPTIONS",
    '{"BLOCK_M": 64, "BLOCK_N": 64, "num_stages": 2, "num_warps": 4, '
    '"BLOCK_M1": 32, "BLOCK_N1": 64, "BLOCK_M2": 64, "BLOCK_N2": 32}'))
try:
    from timm.layers import DropPath, to_2tuple, trunc_normal_
except ImportError:
    from timm.models.layers import DropPath, to_2tuple, trunc_normal_


class _DWConvFFN(nn.Module):
    def __init__(self, hidden_features, kernel_size=5):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.hidden_features = hidden_features
        self.depthwise_conv = nn.Sequential(
            nn.Conv2d(
                hidden_features,
                hidden_features,
                kernel_size=kernel_size,
                stride=1,
                padding=padding,
                groups=hidden_features,
            ),
            nn.GELU(),
        )

    def forward(self, x, x_size):
        h, w = x_size
        x = x.transpose(1, 2).view(x.shape[0], self.hidden_features, h, w).contiguous()
        x = self.depthwise_conv(x)
        x = x.flatten(2).transpose(1, 2).contiguous()
        return x


class ConvFFN(nn.Module):


    def __init__(self, in_features, hidden_features=None, out_features=None, kernel_size=5, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.dwconv = _DWConvFFN(hidden_features=hidden_features, kernel_size=kernel_size)
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x, x_size):
        if x_size is None:
            raise ValueError("ConvFFN requires x_size=(H, W).")
        x = self.fc1(x)
        x = self.act(x)
        x = x + self.dwconv(x, x_size)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


def window_partition(x, window_size):


    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows


def window_reverse(windows, window_size, H, W):


    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


class WindowAttention(nn.Module):


    def __init__(self, dim, window_size, num_heads, qkv_bias=True,
                 qk_scale=None, attn_drop=0., proj_drop=0.,
                 psa_reduction=2):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.psa_reduction = int(psa_reduction)
        reduction_area = self.psa_reduction ** 2
        if (self.psa_reduction < 1 or
                any(size % self.psa_reduction for size in window_size)):
            raise ValueError(
                "window_size {} must be divisible by psa_reduction {}".format(
                    window_size, self.psa_reduction))
        if dim % reduction_area:
            raise ValueError(
                "dim {} must be divisible by psa_reduction^2 {}".format(
                    dim, reduction_area))
        self.permuted_window_size = tuple(
            size // self.psa_reduction for size in window_size)
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros(
                (2 * self.permuted_window_size[0] - 1) * (2 * self.permuted_window_size[1] - 1),
                num_heads,
            )
        )

        coords_h = torch.arange(self.permuted_window_size[0])
        coords_w = torch.arange(self.permuted_window_size[1])
        try:
            coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"))
        except TypeError:
            coords = torch.stack(torch.meshgrid([coords_h, coords_w]))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.permuted_window_size[0] - 1
        relative_coords[:, :, 1] += self.permuted_window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.permuted_window_size[1] - 1
        aligned_relative_position_index = relative_coords.sum(-1)
        aligned_relative_position_index = (
            aligned_relative_position_index.reshape(
                self.permuted_window_size[0],
                self.permuted_window_size[1],
                1,
                1,
                self.permuted_window_size[0] * self.permuted_window_size[1],
            )
            .repeat(
                1, 1, self.psa_reduction, self.psa_reduction, 1)
            .permute(0, 2, 1, 3, 4)
            .reshape(
                reduction_area * self.permuted_window_size[0] *
                self.permuted_window_size[1],
                self.permuted_window_size[0] * self.permuted_window_size[1],
            )
        )
        self.register_buffer("aligned_relative_position_index", aligned_relative_position_index)
        # Coarse (one row per psa_reduction x psa_reduction query group) view of the same
        # index: every query in a group shares its bias row, which the flex backend exploits.
        _P0, _P1 = self.permuted_window_size
        self.register_buffer(
            "coarse_relative_position_index",
            aligned_relative_position_index.view(
                _P0, self.psa_reduction, _P1, self.psa_reduction, _P0 * _P1)[:, 0, :, 0, :]
            .reshape(_P0 * _P1, _P0 * _P1).clone(),
            persistent=False)

        self.kv = nn.Linear(
            dim, 2 * dim // reduction_area, bias=qkv_bias)
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        b_, n, c = x.shape
        reduction = self.psa_reduction
        reduction_area = reduction ** 2
        kv = (
            self.kv(x)
            .reshape(
                b_,
                self.permuted_window_size[0],
                reduction,
                self.permuted_window_size[1],
                reduction,
                2,
                c // reduction_area,
            )
            .permute(0, 1, 3, 5, 2, 4, 6)
            .reshape(
                b_, n // reduction_area, 2, self.num_heads,
                c // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        k, v = kv[0], kv[1]
        q = (
            self.q(x)
            .reshape(b_, n, 1, self.num_heads, c // self.num_heads)
            .permute(2, 0, 3, 1, 4)[0]
        )

        relative_position_bias = self.relative_position_bias_table[self.aligned_relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1],
            self.permuted_window_size[0] * self.permuted_window_size[1],
            -1,
        )
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()

        attention_backend = os.environ.get(
            "SRJEPA_ATTENTION_BACKEND", "manual").strip().lower()
        if attention_backend == "flex":
            if self.training and float(self.attn_drop.p) > 0:
                raise ValueError("flex backend does not implement attention dropout")
            P0, P1 = self.permuted_window_size
            m = P0 * P1
            window_w = self.window_size[1]
            bias_c = self.relative_position_bias_table[
                self.coarse_relative_position_index.view(-1)].view(m, m, -1).permute(2, 0, 1)
            if mask is not None:
                window_count = int(mask.shape[0])
                mask_c = mask.view(window_count, P0, reduction, P1, reduction, m)[
                    :, :, 0, :, 0, :].reshape(window_count, m, m)

                def score_mod(score, b, h, q_idx, kv_idx):
                    qc = (q_idx // window_w // reduction) * P1 + (q_idx % window_w) // reduction
                    return score + bias_c[h, qc, kv_idx] + mask_c[b % window_count, qc, kv_idx]
            else:
                def score_mod(score, b, h, q_idx, kv_idx):
                    qc = (q_idx // window_w // reduction) * P1 + (q_idx % window_w) // reduction
                    return score + bias_c[h, qc, kv_idx]
            head_dim = q.shape[-1]
            if head_dim < 16:
                # flex_attention needs head dim >= 16; zero padding leaves QK^T and the kept
                # output columns unchanged (the scale stays 1/sqrt(true head dim)).
                pad = 16 - head_dim
                q, k, v = (F.pad(t, (0, pad)) for t in (q, k, v))
            x = flex_attention(q, k, v, score_mod=score_mod, scale=float(self.scale),
                               kernel_options=dict(_FLEX_OPTIONS))
            if head_dim < 16:
                x = x[..., :head_dim]
        elif attention_backend in ("sdpa", "fused"):
            attention_bias = relative_position_bias.to(
                dtype=q.dtype).unsqueeze(0)
            if mask is not None:
                window_count = int(mask.shape[0])
                shifted_bias = (
                    mask.to(dtype=q.dtype)
                    .unsqueeze(0)
                    .unsqueeze(2)
                    .expand(
                        b_ // window_count, window_count, 1,
                        n, n // reduction_area)
                    .reshape(b_, 1, n, n // reduction_area)
                )
                attention_bias = attention_bias + shifted_bias
            x = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=attention_bias,
                dropout_p=(
                    float(self.attn_drop.p) if self.training else 0.0),
                scale=float(self.scale),
            )
        else:
            if attention_backend not in ("manual", "eager"):
                raise ValueError(
                    "Unsupported SRJEPA_ATTENTION_BACKEND={!r}".format(
                        attention_backend))
            q = q * self.scale
            attn = q @ k.transpose(-2, -1)
            # Avoid materializing a second full attention tensor. This becomes
            # particularly important for large windows (for example, Wa=64).
            attn.add_(relative_position_bias.unsqueeze(0))

            if mask is not None:
                nW = mask.shape[0]
                attn = attn.view(
                    b_ // nW, nW, self.num_heads, n,
                    n // reduction_area)
                attn.add_(mask.unsqueeze(1).unsqueeze(0))
                attn = attn.view(
                    -1, self.num_heads, n, n // reduction_area)
                attn = self.softmax(attn)
            else:
                attn = self.softmax(attn)

            attn = self.attn_drop(attn)
            x = attn @ v
        x = x.transpose(1, 2).reshape(b_, n, c)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

    def extra_repr(self) -> str:
        return (
            f"dim={self.dim}, window_size={self.permuted_window_size}, "
            f"num_heads={self.num_heads}, psa_reduction={self.psa_reduction}")

    def flops(self, n):
        flops = 0
        reduction_area = self.psa_reduction ** 2
        flops += n * self.dim * (
            self.dim + 2 * self.dim / reduction_area)
        flops += self.num_heads * n * (
            self.dim // self.num_heads) * n / reduction_area
        flops += self.num_heads * n * n / reduction_area * (
            self.dim // self.num_heads)
        flops += n * self.dim * self.dim
        return flops


class SRJEPABlock(nn.Module):


    def __init__(
        self,
        dim,
        input_resolution,
        num_heads,
        window_size=8,
        shift_size=0,
        mlp_ratio=4.,
        qkv_bias=True,
        qk_scale=None,
        drop=0.,
        attn_drop=0.,
        drop_path=0.,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
        ising_cfg=None,
        convffn_kernel_size=5,
        psa_reduction=2,
    ):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        if min(self.input_resolution) <= self.window_size:
            self.shift_size = 0
            self.window_size = min(self.input_resolution)
        self.psa_reduction = int(psa_reduction)
        if (self.window_size % self.psa_reduction != 0 or
                self.shift_size % self.psa_reduction != 0):
            raise ValueError(
                "window_size and shift_size must be divisible by "
                "psa_reduction")
        assert 0 <= self.shift_size < self.window_size, "shift_size must in 0-window_size"

        self.permuted_window_size = (
            self.window_size // self.psa_reduction)
        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim,
            window_size=to_2tuple(self.window_size),
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
            psa_reduction=self.psa_reduction,
        )

        # ising_cfg is accepted for legacy config compatibility; IRB is removed.

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = ConvFFN(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
            kernel_size=convffn_kernel_size,
        )

        # Shifted-window masks are built lazily and cached per input size on
        # the compute device (_cached_calculate_mask); the old eager fallback
        # rebuilt them on the CPU for every forward.  The attn_mask buffer is
        # kept as None so existing checkpoints load unchanged.
        self._mask_cache = {}
        self.register_buffer("attn_mask", None)

    def calculate_mask(self, x_size):
        H, W = x_size
        img_mask = torch.zeros((1, H, W, 1))
        h_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )
        w_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )
        cnt = 0
        for h in h_slices:
            for w in w_slices:
                img_mask[:, h, w, :] = cnt
                cnt += 1

        mask_windows = window_partition(img_mask, self.window_size)
        mask_windows = mask_windows.view(-1, self.window_size * self.window_size)

        permuted_window_mask = torch.zeros(
            (1, H // self.psa_reduction,
             W // self.psa_reduction, 1))
        h_slices = (
            slice(0, -self.permuted_window_size),
            slice(
                -self.permuted_window_size,
                -self.shift_size // self.psa_reduction),
            slice(-self.shift_size // self.psa_reduction, None),
        )
        w_slices = (
            slice(0, -self.permuted_window_size),
            slice(
                -self.permuted_window_size,
                -self.shift_size // self.psa_reduction),
            slice(-self.shift_size // self.psa_reduction, None),
        )
        cnt = 0
        for h in h_slices:
            for w in w_slices:
                permuted_window_mask[:, h, w, :] = cnt
                cnt += 1

        permuted_windows = window_partition(permuted_window_mask, self.permuted_window_size)
        permuted_windows = permuted_windows.view(-1, self.permuted_window_size * self.permuted_window_size)
        attn_mask = mask_windows.unsqueeze(2) - permuted_windows.unsqueeze(1)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        return attn_mask

    def _cached_calculate_mask(self, x_size, device):
        if self.shift_size == 0:
            return None
        key = (int(x_size[0]), int(x_size[1]))
        mask = self._mask_cache.get(key)
        if mask is None or mask.device != device:
            mask = self.calculate_mask(x_size).to(device)
            self._mask_cache.clear()  # One runtime size per block.
            self._mask_cache[key] = mask
        return mask

    def forward(self, x, x_size):
        H, W = x_size
        B, _, C = x.shape

        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)

        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x

        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)

        if self.input_resolution == x_size and self.shift_size == 0:
            mask = None
        else:
            mask = self._cached_calculate_mask(x_size, x.device)

        attn_windows = self.attn(x_windows, mask=mask)

        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, H, W)

        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x
        x = x.view(B, H * W, C)
        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x), x_size))
        return x

    def extra_repr(self) -> str:
        return (
            f"dim={self.dim}, input_resolution={self.input_resolution}, num_heads={self.num_heads}, "
            f"window_size={self.window_size}, shift_size={self.shift_size}, mlp_ratio={self.mlp_ratio}"
        )

    def flops(self):
        flops = 0
        H, W = self.input_resolution
        flops += self.dim * H * W
        nW = H * W / self.window_size / self.window_size
        flops += nW * self.attn.flops(self.window_size * self.window_size)
        flops += 2 * H * W * self.dim * self.dim * self.mlp_ratio
        flops += self.dim * H * W
        return flops


class SRJEPAStageBody(nn.Module):
    def __init__(
        self,
        dim,
        input_resolution,
        depth,
        num_heads,
        window_size,
        mlp_ratio=4.,
        qkv_bias=True,
        qk_scale=None,
        drop=0.,
        attn_drop=0.,
        drop_path=0.,
        norm_layer=nn.LayerNorm,
        downsample=None,
        use_checkpoint=False,
        ising_cfg=None,
        convffn_kernel_size=5,
        psa_reduction=2,
    ):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint

        self.blocks = nn.ModuleList(
            [
                SRJEPABlock(
                    dim=dim,
                    input_resolution=input_resolution,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=0 if (i % 2 == 0) else window_size // 2,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop,
                    attn_drop=attn_drop,
                    drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                    norm_layer=norm_layer,
                    ising_cfg=ising_cfg,
                    convffn_kernel_size=convffn_kernel_size,
                    psa_reduction=psa_reduction,
                )
                for i in range(depth)
            ]
        )

        if downsample is not None:
            self.downsample = downsample(input_resolution, dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def forward(self, x, x_size):
        for blk in self.blocks:
            if self.use_checkpoint and torch.is_grad_enabled() and x.requires_grad:
                x = checkpoint.checkpoint(
                    blk, x, x_size, use_reentrant=False)
            else:
                x = blk(x, x_size)
        if self.downsample is not None:
            x = self.downsample(x)
        return x

    def extra_repr(self) -> str:
        return f"dim={self.dim}, input_resolution={self.input_resolution}, depth={self.depth}"

    def flops(self):
        flops = 0
        for blk in self.blocks:
            flops += blk.flops()
        if self.downsample is not None:
            flops += self.downsample.flops()
        return flops


class SRJEPAStage(nn.Module):
    def __init__(
        self,
        dim,
        input_resolution,
        depth,
        num_heads,
        window_size,
        mlp_ratio=4.,
        qkv_bias=True,
        qk_scale=None,
        drop=0.,
        attn_drop=0.,
        drop_path=0.,
        norm_layer=nn.LayerNorm,
        downsample=None,
        use_checkpoint=False,
        img_size=224,
        patch_size=4,
        resi_connection='1conv',
        ising_cfg=None,
        convffn_kernel_size=5,
        psa_reduction=2,
    ):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution

        self.residual_group = SRJEPAStageBody(
            dim=dim,
            input_resolution=input_resolution,
            depth=depth,
            num_heads=num_heads,
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            drop=drop,
            attn_drop=attn_drop,
            drop_path=drop_path,
            norm_layer=norm_layer,
            downsample=downsample,
            use_checkpoint=use_checkpoint,
            ising_cfg=ising_cfg,
            convffn_kernel_size=convffn_kernel_size,
            psa_reduction=psa_reduction,
        )

        if resi_connection == '1conv':
            self.conv = nn.Conv2d(dim, dim, 3, 1, 1)
        elif resi_connection == '3conv':
            self.conv = nn.Sequential(
                nn.Conv2d(dim, dim // 4, 3, 1, 1),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(dim // 4, dim // 4, 1, 1, 0),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(dim // 4, dim, 3, 1, 1),
            )

        self.patch_embed = PatchEmbed(img_size=img_size, patch_size=patch_size, in_chans=0, embed_dim=dim, norm_layer=None)
        self.patch_unembed = PatchUnEmbed(img_size=img_size, patch_size=patch_size, in_chans=0, embed_dim=dim, norm_layer=None)

    def forward(self, x, x_size):
        return self.patch_embed(self.conv(self.patch_unembed(self.residual_group(x, x_size), x_size))) + x

    def flops(self):
        flops = 0
        flops += self.residual_group.flops()
        H, W = self.input_resolution
        flops += H * W * self.dim * self.dim * 9
        flops += self.patch_embed.flops()
        flops += self.patch_unembed.flops()
        return flops


class PatchEmbed(nn.Module):


    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]

        self.in_chans = in_chans
        self.embed_dim = embed_dim

        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        x = x.flatten(2).transpose(1, 2)
        if self.norm is not None:
            x = self.norm(x)
        return x

    def flops(self):
        flops = 0
        H, W = self.img_size
        if self.norm is not None:
            flops += H * W * self.embed_dim
        return flops


class PatchUnEmbed(nn.Module):


    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]

        self.in_chans = in_chans
        self.embed_dim = embed_dim

    def forward(self, x, x_size):
        B, HW, C = x.shape
        x = x.transpose(1, 2).view(B, self.embed_dim, x_size[0], x_size[1])
        return x

    def flops(self):
        flops = 0
        return flops


class Upsample(nn.Sequential):


    def __init__(self, scale, num_feat):
        m = []
        if (scale & (scale - 1)) == 0:
            for _ in range(int(math.log(scale, 2))):
                m.append(nn.Conv2d(num_feat, 4 * num_feat, 3, 1, 1))
                m.append(nn.PixelShuffle(2))
        elif scale == 3:
            m.append(nn.Conv2d(num_feat, 9 * num_feat, 3, 1, 1))
            m.append(nn.PixelShuffle(3))
        else:
            raise ValueError(f'scale {scale} is not supported. ' 'Supported scales: 2^n and 3.')
        super(Upsample, self).__init__(*m)


class UpsampleOneStep(nn.Sequential):


    def __init__(self, scale, num_feat, num_out_ch, input_resolution=None):
        self.num_feat = num_feat
        self.input_resolution = input_resolution
        m = []
        m.append(nn.Conv2d(num_feat, (scale ** 2) * num_out_ch, 3, 1, 1))
        m.append(nn.PixelShuffle(scale))
        super(UpsampleOneStep, self).__init__(*m)

    def flops(self):
        H, W = self.input_resolution
        flops = H * W * self.num_feat * 3 * 9
        return flops


class HistoryAttention(nn.Module):
    def __init__(self, dim, num_stages, init_scale=0.0, recent_bias=6.0,
                 num_groups=1, scales=()):
        super().__init__()
        self.dim = dim
        self.num_stages = num_stages
        self.num_groups = int(num_groups)
        if self.num_groups < 1:
            raise ValueError(
                f'HistoryAttention num_groups must be positive, got '
                f'{self.num_groups}.')
        if dim % self.num_groups != 0:
            raise ValueError(
                f'HistoryAttention dim={dim} must be divisible by '
                f'num_groups={self.num_groups}.')
        self.group_dim = dim // self.num_groups
        self.scales = tuple(int(scale) for scale in scales)
        if len(set(self.scales)) != len(self.scales):
            raise ValueError(
                f'HistoryAttention scales must be unique, got {self.scales}.')
        self.scale_to_index = {
            scale: index for index, scale in enumerate(self.scales)
        }
        self.norm = nn.LayerNorm(dim)
        self.eta_s = nn.Parameter(torch.zeros(num_stages, dim))
        if self.num_groups == 1:
            # Retain the original parameter layout for complete compatibility
            # with existing configs and checkpoints.
            self.lambda_s = nn.Parameter(
                torch.full((num_stages,), float(init_scale)))
            self.register_parameter('group_gate_s', None)
        else:
            # Each channel group learns its own history-fusion strength.  The
            # zero gate initially gives every group the original shared stage
            # distribution, providing a stable warm start from old checkpoints.
            self.lambda_s = nn.Parameter(torch.full(
                (num_stages, self.num_groups), float(init_scale)))
            self.group_gate_s = nn.Parameter(torch.zeros(num_stages))
        if self.scales:
            # Additive, zero-initialized scale deltas preserve the exact output
            # of scale-agnostic checkpoints while allowing each SR scale to
            # learn its own stage-history retrieval and fusion policy.
            self.scale_eta_delta = nn.Parameter(torch.zeros(
                len(self.scales), num_stages, dim))
            if self.num_groups == 1:
                lambda_shape = (len(self.scales), num_stages)
            else:
                lambda_shape = (
                    len(self.scales), num_stages, self.num_groups)
            self.scale_lambda_delta = nn.Parameter(torch.zeros(lambda_shape))
        else:
            self.register_parameter('scale_eta_delta', None)
            self.register_parameter('scale_lambda_delta', None)
        self.rho = float(recent_bias)
        self.recent_bias = self.rho

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        legacy_query_key = prefix + "query"
        legacy_mix_key = prefix + "mix"
        if legacy_query_key in state_dict and prefix + "eta_s" not in state_dict:
            state_dict[prefix + "eta_s"] = state_dict.pop(legacy_query_key)
        if legacy_mix_key in state_dict and prefix + "lambda_s" not in state_dict:
            state_dict[prefix + "lambda_s"] = state_dict.pop(legacy_mix_key)

        lambda_key = prefix + "lambda_s"
        gate_key = prefix + "group_gate_s"
        saved_lambda = state_dict.get(lambda_key)
        if self.num_groups > 1:
            if saved_lambda is not None and saved_lambda.ndim == 1:
                state_dict[lambda_key] = saved_lambda.unsqueeze(-1).expand(
                    -1, self.num_groups).clone()
            if gate_key not in state_dict:
                state_dict[gate_key] = torch.zeros_like(self.group_gate_s)
        else:
            # This also permits intentionally loading a grouped checkpoint into
            # the original channel-shared module for diagnostic comparisons.
            if saved_lambda is not None and saved_lambda.ndim == 2:
                state_dict[lambda_key] = saved_lambda.mean(dim=-1)
            state_dict.pop(gate_key, None)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

    def _scale_index(self, scale):
        if self.scale_eta_delta is None:
            return None
        if scale is None:
            raise ValueError(
                'Scale-conditioned HistoryAttention requires an SR scale.')
        scale = int(scale)
        if scale not in self.scale_to_index:
            raise ValueError(
                f'HistoryAttention scale {scale} is not configured in '
                f'{self.scales}.')
        return self.scale_to_index[scale]

    def forward(self, history, stage_idx, scale=None):
        if len(history) == 1:
            return history[-1]
        values = torch.stack(history, dim=0)
        keys = self.norm(values)
        eta_s = self.eta_s[stage_idx].type_as(keys)
        scale_index = self._scale_index(scale)
        if scale_index is not None:
            eta_s = eta_s + self.scale_eta_delta[
                scale_index, stage_idx].type_as(keys)
        if self.num_groups == 1:
            logits = torch.einsum(
                'c,nbtc->nbt', eta_s, keys) / math.sqrt(self.dim)
            bias = torch.zeros_like(logits)
            bias[-1] = self.rho
            w_s = torch.softmax(logits + bias, dim=0)
            selected_history = torch.einsum(
                'nbt,nbtc->btc', w_s, values)
            lambda_s = self.lambda_s[stage_idx].type_as(selected_history)
            if scale_index is not None:
                lambda_s = lambda_s + self.scale_lambda_delta[
                    scale_index, stage_idx].type_as(selected_history)
            return ((1 - lambda_s) * history[-1]
                    + lambda_s * selected_history)

        history_count, batch, tokens, _ = values.shape
        grouped_values = values.reshape(
            history_count, batch, tokens, self.num_groups, self.group_dim)
        grouped_keys = keys.reshape(
            history_count, batch, tokens, self.num_groups, self.group_dim)
        grouped_eta = eta_s.reshape(self.num_groups, self.group_dim)

        # The grouped dot products contain exactly the same total channel-wise
        # products as the original score.  Summing them reconstructs the shared
        # logit, while their individual values provide group-specific logits.
        raw_group_logits = torch.einsum(
            'gc,nbtgc->nbtg', grouped_eta, grouped_keys)
        shared_logits = (
            raw_group_logits.sum(dim=-1, keepdim=True) / math.sqrt(self.dim))
        group_logits = raw_group_logits / math.sqrt(self.group_dim)
        group_gate = self.group_gate_s[stage_idx].type_as(group_logits)
        logits = shared_logits + group_gate * (group_logits - shared_logits)

        bias = torch.zeros_like(logits)
        bias[-1] = self.rho
        weights = torch.softmax(logits + bias, dim=0)
        selected_history = torch.einsum(
            'nbtg,nbtgc->btgc', weights, grouped_values)

        current = grouped_values[-1]
        lambda_s = self.lambda_s[stage_idx].type_as(selected_history)
        if scale_index is not None:
            lambda_s = lambda_s + self.scale_lambda_delta[
                scale_index, stage_idx].type_as(selected_history)
        lambda_s = lambda_s.view(1, 1, self.num_groups, 1)
        output = (1 - lambda_s) * current + lambda_s * selected_history
        return output.reshape(batch, tokens, self.dim)


class TokenDictionaryCrossAttention(nn.Module):
    """Global cross-attention from image tokens to a learned dictionary.

    The zero-initialized residual gate makes insertion into a pretrained
    encoder an exact functional warm start.
    """

    def __init__(self, dim, num_heads, attn_drop=0.0, proj_drop=0.0,
                 init_gate=0.0):
        super().__init__()
        dim = int(dim)
        num_heads = int(num_heads)
        if num_heads < 1 or dim % num_heads != 0:
            raise ValueError(
                "dictionary attention requires dim divisible by num_heads, "
                "got dim={} and num_heads={}.".format(dim, num_heads))
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.norm = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(float(attn_drop))
        self.proj_drop = nn.Dropout(float(proj_drop))
        self.gate = nn.Parameter(torch.tensor(float(init_gate)))

    def forward(self, tokens, dictionary):
        batch, token_count, channels = tokens.shape
        dictionary_count = dictionary.shape[0]
        query = self.q(self.norm(tokens)).reshape(
            batch, token_count, self.num_heads, self.head_dim).transpose(1, 2)
        key = self.k(dictionary).reshape(
            dictionary_count, self.num_heads, self.head_dim).permute(1, 0, 2)
        value = self.v(dictionary).reshape(
            dictionary_count, self.num_heads, self.head_dim).permute(1, 0, 2)

        logits = torch.matmul(query, key.transpose(-2, -1)) * self.scale
        attention = torch.softmax(logits.float(), dim=-1).to(query.dtype)
        attention = self.attn_drop(attention)
        selected = torch.matmul(attention, value)
        selected = selected.transpose(1, 2).reshape(
            batch, token_count, channels)
        selected = self.proj_drop(self.proj(selected))
        return tokens + self.gate.to(dtype=selected.dtype) * selected


class _SRJEPABase(nn.Module):


    def __init__(self, img_size=64, patch_size=1, in_chans=3,
                 embed_dim=180, depths=[6, 6, 6, 6, 6, 6], num_heads=[6, 6, 6, 6, 6, 6],
                 window_size=32, mlp_ratio=2., qkv_bias=True, qk_scale=None,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm, ape=False, patch_norm=True,
                 use_checkpoint=False, upscale=4, img_range=1., upsampler='pixelshuffle', resi_connection='1conv',
                 **kwargs):
        super(_SRJEPABase, self).__init__()
        num_in_ch = in_chans
        num_out_ch = in_chans
        num_feat = 64
        self.img_range = img_range
        if in_chans == 3:
            rgb_mean = (0.4488, 0.4371, 0.4040)
            mean = torch.tensor(rgb_mean).view(1, 3, 1, 1)
        else:
            mean = torch.zeros(1, 1, 1, 1)
        # Derived normalization state: move it with the model but keep it out of
        # checkpoints so all existing SR-JEPA weights remain byte-compatible.
        self.register_buffer('mean', mean, persistent=False)
        self.upscale = upscale
        self.upsampler = upsampler
        self.window_size = window_size
        self.historyattention = None
        self.register_parameter('global_token_dictionary', None)
        self.dictionary_attentions = None
        self.lejepa_predictor = None  # checkpoint-compatible attr; built when SR-JEPA aux is enabled


        self.conv_first = nn.Conv2d(num_in_ch, embed_dim, 3, 1, 1)


        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.ape = ape
        self.patch_norm = patch_norm
        self.num_features = embed_dim
        self.mlp_ratio = mlp_ratio


        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=embed_dim, embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)
        num_patches = self.patch_embed.num_patches
        patches_resolution = self.patch_embed.patches_resolution
        self.patches_resolution = patches_resolution


        self.patch_unembed = PatchUnEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=embed_dim, embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)


        if self.ape:
            self.absolute_pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
            trunc_normal_(self.absolute_pos_embed, std=.02)

        self.pos_drop = nn.Dropout(p=drop_rate)


        self.layers = nn.ModuleList()
        self.norm = norm_layer(self.num_features)


        if resi_connection == '1conv':
            self.conv_after_body = nn.Conv2d(embed_dim, embed_dim, 3, 1, 1)
        elif resi_connection == '3conv':

            self.conv_after_body = nn.Sequential(nn.Conv2d(embed_dim, embed_dim // 4, 3, 1, 1),
                                                 nn.LeakyReLU(negative_slope=0.2, inplace=True),
                                                 nn.Conv2d(embed_dim // 4, embed_dim // 4, 1, 1, 0),
                                                 nn.LeakyReLU(negative_slope=0.2, inplace=True),
                                                 nn.Conv2d(embed_dim // 4, embed_dim, 3, 1, 1))


        if self.upsampler == 'pixelshuffle':

            self.conv_before_upsample = nn.Sequential(nn.Conv2d(embed_dim, num_feat, 3, 1, 1),
                                                      nn.LeakyReLU(inplace=True))
            self.upsample = Upsample(upscale, num_feat)
            self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        elif self.upsampler == 'pixelshuffledirect':

            self.upsample = UpsampleOneStep(upscale, embed_dim, num_out_ch,
                                            (patches_resolution[0], patches_resolution[1]))
        elif self.upsampler == 'nearest+conv':

            assert self.upscale == 4, 'only support x4 now.'
            self.conv_before_upsample = nn.Sequential(nn.Conv2d(embed_dim, num_feat, 3, 1, 1),
                                                      nn.LeakyReLU(inplace=True))
            self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
            self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        else:

            self.conv_last = nn.Conv2d(embed_dim, num_out_ch, 3, 1, 1)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'absolute_pos_embed'}

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {'relative_position_bias_table'}

    def check_image_size(self, x):
        _, _, h, w = x.size()
        mod_pad_h = (self.window_size - h % self.window_size) % self.window_size
        mod_pad_w = (self.window_size - w % self.window_size) % self.window_size
        x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), 'reflect')
        return x

    def forward_features(self, x, scale=None):
        x_size = (x.shape[2], x.shape[3])
        x = self.patch_embed(x)
        if self.ape:
            x = x + self.absolute_pos_embed
        x = self.pos_drop(x)

        if self.historyattention is None:
            for stage_index, layer in enumerate(self.layers):
                x = layer(x, x_size)
                x = self.apply_dictionary_attention(x, stage_index)
        else:
            history = [x]
            for i, layer in enumerate(self.layers):
                x = layer(x, x_size)
                x = self.apply_dictionary_attention(x, i)
                history.append(x)
                if i < len(self.layers) - 1:
                    x = self.historyattention(history, i, scale=scale)

        x = self.norm(x)
        x = self.patch_unembed(x, x_size)

        return x

    def apply_dictionary_attention(self, tokens, stage_index):
        if not getattr(self, "dictionary_attention_active", True) or self.dictionary_attentions is None:
            return tokens
        key = str(int(stage_index))
        if key not in self.dictionary_attentions:
            return tokens
        return self.dictionary_attentions[key](
            tokens, self.global_token_dictionary)

    def forward_encoder(self, x, scale=None):
        """Dense encoder latent used by the SR-JEPA auxiliary head (training only).

        Returns ``conv_after_body(forward_features(conv_first(x))) + conv_first(x)``,
        i.e. the (B, embed_dim, h, w) feature map the SR decoder consumes -- no
        pooling, so spatial detail is preserved for dense SIGReg / LR->HR prediction.
        """
        x = self.check_image_size(x)
        mean = self.mean.to(dtype=x.dtype)
        x = (x - mean) * self.img_range
        x = self.conv_first(x)
        x = self.conv_after_body(
            self.forward_features(x, scale=scale)) + x
        return x

    def forward_encoder_stages(
            self, x, stage_indices=(1, 3, 5), scale=None):
        """Return dense, spatially aligned latents from selected residual stages.

        This is the deep-supervision path used by cross-scale JEPA pretraining.
        It deliberately mirrors :meth:`forward_features`, including the
        history-attention update between stages, while exposing intermediate
        feature maps.  Each intermediate map keeps the shallow convolutional
        residual so local image detail remains available; the final selected
        stage additionally uses ``conv_after_body`` and therefore exactly
        matches :meth:`forward_encoder`.

        Args:
            x: RGB image tensor with shape ``(B, 3, H, W)``.
            stage_indices: zero-based residual-stage indices to return.

        Returns:
            Tuple of ``(B, embed_dim, H_pad, W_pad)`` maps in the same order as
            ``stage_indices``.
        """
        stage_indices = tuple(int(index) for index in stage_indices)
        if not stage_indices:
            raise ValueError("forward_encoder_stages requires at least one stage index")
        if len(set(stage_indices)) != len(stage_indices):
            raise ValueError("stage_indices must be unique, got {}".format(stage_indices))
        invalid = [index for index in stage_indices
                   if index < 0 or index >= self.num_layers]
        if invalid:
            raise ValueError(
                "stage_indices {} are invalid for a {}-stage encoder".format(
                    invalid, self.num_layers))

        x = self.check_image_size(x)
        mean = self.mean.to(dtype=x.dtype)
        x = (x - mean) * self.img_range
        shallow = self.conv_first(x)

        x_size = (shallow.shape[2], shallow.shape[3])
        tokens = self.patch_embed(shallow)
        if self.ape:
            tokens = tokens + self.absolute_pos_embed
        tokens = self.pos_drop(tokens)

        selected = set(stage_indices)
        stage_maps = {}
        history = [tokens] if self.historyattention is not None else None
        last_stage = self.num_layers - 1

        for stage_index, layer in enumerate(self.layers):
            tokens = layer(tokens, x_size)
            tokens = self.apply_dictionary_attention(tokens, stage_index)
            if history is not None:
                history.append(tokens)
                if stage_index < last_stage:
                    tokens = self.historyattention(
                        history, stage_index, scale=scale)

            if stage_index in selected:
                feature_map = self.patch_unembed(self.norm(tokens), x_size)
                if stage_index == last_stage:
                    feature_map = self.conv_after_body(feature_map)
                stage_maps[stage_index] = feature_map + shallow

        return tuple(stage_maps[index] for index in stage_indices)

    def _decode(self, z, img):
        """Decode the dense latent ``z`` (encoder output) into an SR image.

        ``img`` is the mean-subtracted, size-checked input, needed only for the
        global-residual ('else') upsampler branch.
        """
        if self.upsampler == 'pixelshuffle':
            x = self.conv_before_upsample(z)
            x = self.conv_last(self.upsample(x))
        elif self.upsampler == 'pixelshuffledirect':
            x = self.upsample(z)
        elif self.upsampler == 'nearest+conv':
            x = self.conv_before_upsample(z)
            x = self.lrelu(self.conv_up1(torch.nn.functional.interpolate(x, scale_factor=2, mode='nearest')))
            x = self.lrelu(self.conv_up2(torch.nn.functional.interpolate(x, scale_factor=2, mode='nearest')))
            x = self.conv_last(self.lrelu(self.conv_hr(x)))
        else:
            x = img + self.conv_last(z)
        return x

    def forward(self, x, hr=None, return_lejepa=False, hr_no_grad=False):
        H, W = x.shape[2:]
        x = self.check_image_size(x)

        mean = self.mean.to(dtype=x.dtype)
        x = (x - mean) * self.img_range

        # shared encoder (same computation as before, captured once for reuse)
        feat = self.conv_first(x)
        z = self.conv_after_body(self.forward_features(feat)) + feat

        out = self._decode(z, x)
        out = out / self.img_range + mean
        out = out[:, :, :H*self.upscale, :W*self.upscale]

        if return_lejepa and self.lejepa_predictor is not None:
            # Always run the predictor inside netG so DDP syncs it. When hr is None,
            # the trainer supplies an external target latent (typically EMA/no-grad).
            # hr_no_grad keeps the online-HR ablation memory-cheap.
            z_hr = None
            if hr is not None:
                if hr_no_grad:
                    with torch.no_grad():
                        z_hr = self.forward_encoder(hr)
                else:
                    z_hr = self.forward_encoder(hr)
            z_hat = self.lejepa_predictor(z)
            return out, (z, z_hr, z_hat)

        return out

    def flops(self):
        flops = 0
        H, W = self.patches_resolution
        flops += H * W * 3 * self.embed_dim * 9
        flops += self.patch_embed.flops()
        for i, layer in enumerate(self.layers):
            flops += layer.flops()
        flops += H * W * 3 * self.embed_dim * self.embed_dim
        flops += self.upsample.flops()
        return flops


class SRJEPA(_SRJEPABase):


    def __init__(
        self,
        img_size=64,
        patch_size=1,
        in_chans=3,
        embed_dim=180,
        depths=[6, 6, 6, 6, 6, 6],
        num_heads=[6, 6, 6, 6, 6, 6],
        window_size=32,
        mlp_ratio=2.,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.,
        attn_drop_rate=0.,
        drop_path_rate=0.1,
        norm_layer=nn.LayerNorm,
        ape=False,
        patch_norm=True,
        use_checkpoint=False,
        upscale=4,
        img_range=1.,
        upsampler='pixelshuffle',
        resi_connection='1conv',
        **kwargs,
    ):
        super().__init__(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            depths=depths,
            num_heads=num_heads,
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=drop_path_rate,
            norm_layer=norm_layer,
            ape=ape,
            patch_norm=patch_norm,
            use_checkpoint=use_checkpoint,
            upscale=upscale,
            img_range=img_range,
            upsampler=upsampler,
            resi_connection=resi_connection,
            **kwargs,
        )

        # ising_cfg is accepted from legacy configs but intentionally ignored.
        ising_cfg = None
        convffn_kernel_size = kwargs.get('convffn_kernel_size', 5)
        psa_reduction = int(kwargs.get('psa_reduction', 2))
        historyattention_cfg = kwargs.get('historyattention_cfg', kwargs.get('historyattention', None)) or {}
        scale_conditioning_cfg = historyattention_cfg.get(
            'scale_conditioning', {}) or {}
        dictionary_cfg = kwargs.get(
            'token_dictionary_attention_cfg',
            kwargs.get('token_dictionary_attention', None)) or {}
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = SRJEPAStage(
                dim=embed_dim,
                input_resolution=(self.patches_resolution[0], self.patches_resolution[1]),
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=window_size,
                mlp_ratio=self.mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                norm_layer=norm_layer,
                downsample=None,
                use_checkpoint=use_checkpoint,
                img_size=img_size,
                patch_size=patch_size,
                resi_connection=resi_connection,
                ising_cfg=ising_cfg,
                convffn_kernel_size=convffn_kernel_size,
                psa_reduction=psa_reduction,
            )
            self.layers.append(layer)

        self.norm = norm_layer(self.num_features)
        if bool(historyattention_cfg.get('enable', False)):
            self.historyattention = HistoryAttention(
                embed_dim,
                num_stages=max(self.num_layers - 1, 1),
                init_scale=float(historyattention_cfg.get('init_scale', 0.0)),
                recent_bias=float(historyattention_cfg.get('recent_bias', 6.0)),
                num_groups=int(historyattention_cfg.get('num_groups', 1)),
                scales=(
                    tuple(int(scale) for scale in scale_conditioning_cfg.get(
                        'scales', (2, 3, 4)))
                    if bool(scale_conditioning_cfg.get('enable', False))
                    else ()),
            )
        else:
            self.historyattention = None
        self.dictionary_attention_active = bool(dictionary_cfg.get('active', True))
        if bool(dictionary_cfg.get('enable', False)):
            dictionary_size = int(dictionary_cfg.get('dictionary_size', 32))
            if dictionary_size < 1:
                raise ValueError(
                    'token dictionary size must be positive, got {}'.format(
                        dictionary_size))
            configured_stages = tuple(
                int(stage) for stage in dictionary_cfg.get(
                    'stages', (4, 5, 6)))
            if (not configured_stages or
                    len(set(configured_stages)) != len(configured_stages)):
                raise ValueError(
                    'token dictionary stages must be non-empty and unique')
            invalid_stages = [stage for stage in configured_stages
                              if stage < 1 or stage > self.num_layers]
            if invalid_stages:
                raise ValueError(
                    'token dictionary stages {} are invalid for {} stages'.format(
                        invalid_stages, self.num_layers))
            self.global_token_dictionary = nn.Parameter(
                torch.empty(dictionary_size, embed_dim))
            trunc_normal_(self.global_token_dictionary, std=.02)
            self.dictionary_attentions = nn.ModuleDict({
                str(stage - 1): TokenDictionaryCrossAttention(
                    embed_dim,
                    num_heads=num_heads[stage - 1],
                    attn_drop=float(dictionary_cfg.get('attn_drop', 0.0)),
                    proj_drop=float(dictionary_cfg.get('proj_drop', 0.0)),
                    init_gate=float(dictionary_cfg.get('init_gate', 0.0)),
                )
                for stage in configured_stages
            })
        else:
            self.dictionary_attentions = None
        self.layers.apply(self._init_weights)
        if self.historyattention is not None:
            self.historyattention.apply(self._init_weights)
        if self.dictionary_attentions is not None:
            self.dictionary_attentions.apply(self._init_weights)
        self.norm.apply(self._init_weights)

        # SR-JEPA LR->HR predictor (training only; SR inference never calls it).
        lejepa_cfg = kwargs.get('lejepa_cfg', None) or {}
        if bool(lejepa_cfg.get('enable', False)):
            from .lejepa import build_srjepa_predictor
            self.lejepa_predictor = build_srjepa_predictor(lejepa_cfg, embed_dim, upscale)
            self.lejepa_predictor.apply(self._init_weights)


if __name__ == '__main__':
    upscale = 4
    window_size = 8
    height = (1024 // upscale // window_size + 1) * window_size
    width = (720 // upscale // window_size + 1) * window_size
    model = SRJEPA(upscale=2, img_size=(height, width),
                   window_size=window_size, img_range=1., depths=[6, 6, 6, 6],
                   embed_dim=60, num_heads=[6, 6, 6, 6], mlp_ratio=2, upsampler='pixelshuffledirect')
    print(model)
    print(height, width, model.flops() / 1e9)

    x = torch.randn((1, 3, height, width))
    x = model(x)
    print(x.shape)
