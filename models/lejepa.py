"""SR-JEPA dense latent prediction and optional SIGReg regularization.

This module implements the SR-JEPA auxiliary objective used for super-resolution:
predict an HR-resolution dense latent from an LR dense latent, optionally mixed
with SIGReg-style distribution regularization.

Three pieces:

* ``EppsPulleySIGReg`` -- Sketched Isotropic Gaussian Regularization (paper Alg. 1).
  Pushes the distribution of features toward an isotropic Gaussian by running the
  Epps-Pulley characteristic-function test along random 1-D projections. For SR we
  treat every spatial location of a (B,C,h,w) feature map as one C-dimensional
  sample, so spatial detail is preserved (unlike the classification recipe, which
  pools to a single vector per image).

* ``SRJEPAConvPredictor`` -- the default asymmetric LR->HR predictor. Conv +
  PixelShuffle learns the LR->HR latent upsampling rather than using a fixed
  interpolation.

* ``SRJEPAQueryPredictor`` -- a V-JEPA-inspired ablation with explicit learned HR
  subpixel query embeddings fused with LR context. This keeps the learned-query
  idea while avoiding a full global transformer over every HR token.

* ``SRJEPAWindowQueryPredictor`` -- a transformer-style learned-query predictor:
  learned HR query tokens cross-attend to LR context tokens inside local windows.
  This is closer to V-JEPA's predictor/mask-token mechanism while keeping SR patch
  training tractable.

* ``lejepa_loss`` -- (1-lambda) * prediction + lambda * SIGReg, the single-lambda
  trade-off of LeJEPA.

The predictor is auxiliary-only in the original objective.  The optional
predicted-latent reconstruction path embeds the same predictor in the deployable
multi-scale model and uses its HR latent during SR inference.
"""
import math

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


class _SigRegGather(torch.autograd.Function):
    """All-gather samples across DDP ranks with correct gradients.

    SIGReg is a nonlinear function of a batch-level statistic (the empirical
    characteristic function), so it is NOT partition-invariant: computing it
    per-rank on ``B // world_size`` samples and letting DDP average the gradients
    over-regularizes (it adds a spurious between-shard variance penalty that
    isotropizes each shard on its own, destroying high-frequency detail).
    Gathering the samples so the statistic is evaluated on the full global batch
    restores exact single-GPU behaviour. Backward all-reduces (sum) the gathered
    gradients and returns the local slice; combined with DDP's gradient averaging
    (1 / world_size) this reproduces the single-GPU gradient.
    """

    @staticmethod
    def forward(ctx, x):
        out = [torch.zeros_like(x) for _ in range(dist.get_world_size())]
        dist.all_gather(out, x.contiguous())
        return tuple(out)

    @staticmethod
    def backward(ctx, *grads):
        g = torch.stack(grads, dim=0)
        dist.all_reduce(g, op=dist.ReduceOp.SUM)
        return g[dist.get_rank()]


def _gather_samples(z):
    """Pool per-rank samples into the global batch under DDP (no-op otherwise)."""
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        return torch.cat(_SigRegGather.apply(z), dim=0)
    return z


def _to_samples(x):
    """(B, C, H, W) feature map -> (B*H*W, C) samples; (N, C) passes through."""
    if x.dim() == 4:
        b, c, h, w = x.shape
        return x.permute(0, 2, 3, 1).reshape(b * h * w, c)
    if x.dim() == 2:
        return x
    raise ValueError(f"expected a 2D (N,C) or 4D (B,C,H,W) tensor, got {tuple(x.shape)}")


class EppsPulleySIGReg(nn.Module):
    """Sketched Isotropic Gaussian Regularization with the Epps-Pulley statistic.

    Args:
        num_slices: number of random 1-D projection directions (paper |A|).
        n_points: quadrature knots for the characteristic-function integral.
        domain: integration domain (-d, d) for the CF test.
    """

    def __init__(self, num_slices=256, n_points=17, domain=5.0, max_samples=None):
        super().__init__()
        self.num_slices = num_slices
        self.n_points = n_points
        self.domain = domain
        self.max_samples = max_samples   # cap on #samples (spatial locations) per call

    def forward(self, x, step=0):
        # the Epps-Pulley statistic uses complex characteristic functions, which are
        # unsupported in bf16/fp16 -> always compute in float32 (AMP-safe).
        z = _to_samples(x).float()               # (N_local, C)

        # Dense x4 predictions contain far more spatial samples than the sketch
        # needs.  Subsample *before* all-gather so DDP never materializes every HR
        # location from every rank (which otherwise adds hundreds of MB for normal
        # SR batches).  The cross-scale sampler gives every rank the same local
        # batch size and spatial shape, so each rank contributes an equal share.
        distributed = (
            dist.is_available() and dist.is_initialized() and
            dist.get_world_size() > 1
        )
        if distributed and self.max_samples is not None:
            world_size = dist.get_world_size()
            local_limit = max(
                1, (int(self.max_samples) + world_size - 1) // world_size)
            if z.shape[0] > local_limit:
                g_local = torch.Generator(device=z.device)
                g_local.manual_seed(
                    int(step) + 1_000_003 + 97_003 * dist.get_rank())
                local_idx = torch.randperm(
                    z.shape[0], generator=g_local, device=z.device
                )[:local_limit]
                z = z[local_idx]

        # DDP: pool samples across ranks so the CF statistic is evaluated on the GLOBAL
        # batch. SIGReg is not partition-invariant (see _SigRegGather); without this each
        # rank isotropizes its own shard and over-regularizes, degrading high-frequency
        # detail. No-op on a single GPU.
        z = _gather_samples(z)                    # (N_global, C)

        # dense feature maps have huge N (B*H*W); the test is a *sketch*, so a random
        # subsample of locations (resampled per step) is a valid, much cheaper estimator.
        if self.max_samples is not None and z.shape[0] > self.max_samples:
            g_idx = torch.Generator(device=z.device)
            g_idx.manual_seed(int(step) + 1_000_003)
            idx = torch.randperm(z.shape[0], generator=g_idx, device=z.device)[:self.max_samples]
            z = z[idx]

        n, c = z.shape
        dev = dict(device=z.device, dtype=z.dtype)

        # --- sketch: random unit directions, resampled per step (reproducible) ---
        g = torch.Generator(device=z.device)
        g.manual_seed(int(step))
        a = torch.randn(c, self.num_slices, generator=g, **dev)
        a = a / a.norm(p=2, dim=0, keepdim=True).clamp_min(1e-12)   # (C, M)

        proj = z @ a                              # (N, M) projection onto each slice

        # --- Epps-Pulley: compare empirical CF to N(0,1) CF along each slice ---
        t = torch.linspace(-self.domain, self.domain, self.n_points, **dev)  # (T,)
        cf_target = torch.exp(-0.5 * t ** 2)      # phi(t) for N(0,1); also the weight w(t)

        phase = proj.unsqueeze(2) * t             # (N, M, T)
        ecf = torch.exp(1j * phase).mean(dim=0)   # (M, T) empirical characteristic fn

        err = (ecf - cf_target).abs().square() * cf_target          # weighted L2 (M, T)
        # N-invariant: we use the raw weighted CF discrepancy as a *regularizer*, not the
        # Epps-Pulley *test statistic* (which multiplies by N for statistical power). This
        # keeps the loss O(1) and independent of sample count / max_samples, so it stays
        # commensurate with the prediction term and `lambda` controls the balance.
        stat = torch.trapz(err, t, dim=1)         # (M,) per-slice discrepancy
        return stat.mean()                        # average over slices -> scalar


class SRJEPAConvPredictor(nn.Module):
    """Default asymmetric LR->HR latent predictor (Conv + PixelShuffle)."""

    def __init__(self, embed_dim, scale, hidden=None):
        super().__init__()
        hidden = hidden or embed_dim
        self.body = nn.Sequential(
            nn.Conv2d(embed_dim, hidden, 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, 1, 1),
            nn.GELU(),
        )
        self.up = nn.Sequential(
            nn.Conv2d(hidden, embed_dim * scale * scale, 3, 1, 1),
            nn.PixelShuffle(scale),
        )

    def forward(self, z_lr):
        return self.up(self.body(z_lr))


class SRJEPAQueryPredictor(nn.Module):
    """Explicit learned-query LR->HR latent predictor for SR-JEPA ablations.

    The query is learned per subpixel HR offset inside each LR cell. For an xS SR
    model, this creates S*S learned HR query embeddings per LR feature location,
    then fuses those HR queries with upsampled LR context. It is intentionally
    local and convolutional: a full transformer over all HR locations would be too
    expensive for normal SR patch sizes and batch sizes.
    """

    def __init__(self, embed_dim, scale, hidden=None, depth=2):
        super().__init__()
        self.scale = int(scale)
        hidden = hidden or embed_dim
        depth = max(int(depth), 1)

        self.context = nn.Sequential(
            nn.Conv2d(embed_dim, hidden, 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, 1, 1),
            nn.GELU(),
        )
        self.context_up = nn.Sequential(
            nn.Conv2d(hidden, hidden * self.scale * self.scale, 3, 1, 1),
            nn.PixelShuffle(self.scale),
        )
        self.hr_query = nn.Parameter(
            torch.empty(1, hidden * self.scale * self.scale, 1, 1)
        )

        fuse = [
            nn.Conv2d(hidden * 2, hidden, 1, 1, 0),
            nn.GELU(),
        ]
        for _ in range(depth - 1):
            fuse.extend([
                nn.Conv2d(hidden, hidden, 3, 1, 1),
                nn.GELU(),
            ])
        fuse.append(nn.Conv2d(hidden, embed_dim, 3, 1, 1))
        self.fuse = nn.Sequential(*fuse)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.hr_query, mean=0.0, std=0.02)

    def forward(self, z_lr):
        b, _, h, w = z_lr.shape
        context_hr = self.context_up(self.context(z_lr))
        query = self.hr_query.expand(b, -1, h, w)
        query_hr = F.pixel_shuffle(query, self.scale)
        return self.fuse(torch.cat([context_hr, query_hr], dim=1))


def _nchw_to_window_tokens(x, window_size):
    """(B,C,H,W) -> (B*num_windows, window_size*window_size, C)."""
    b, c, h, w = x.shape
    if h % window_size != 0 or w % window_size != 0:
        raise ValueError(
            "feature size ({:d}, {:d}) must be divisible by window_size {:d}".format(
                h, w, window_size
            )
        )
    x = x.view(b, c, h // window_size, window_size, w // window_size, window_size)
    x = x.permute(0, 2, 4, 3, 5, 1).contiguous()
    return x.view(-1, window_size * window_size, c)


def _window_tokens_to_nchw(x, window_size, height, width, batch_size):
    """(B*num_windows, window_size*window_size, C) -> (B,C,H,W)."""
    c = x.shape[-1]
    x = x.view(
        batch_size,
        height // window_size,
        width // window_size,
        window_size,
        window_size,
        c,
    )
    x = x.permute(0, 5, 1, 3, 2, 4).contiguous()
    return x.view(batch_size, c, height, width)


class _WindowCrossAttention(nn.Module):
    """Cross-attention from dense HR query tokens to LR context tokens."""

    def __init__(self, dim, scale, lr_window_size, num_heads, qkv_bias=True,
                 attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(
                "predictor hidden dim {:d} must be divisible by predictor_heads {:d}".format(
                    dim, num_heads
                )
            )
        self.dim = dim
        self.scale = int(scale)
        self.lr_window_size = int(lr_window_size)
        self.hr_window_size = self.lr_window_size * self.scale
        self.num_heads = int(num_heads)
        head_dim = dim // self.num_heads
        self.scale_attn = head_dim ** -0.5

        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.k = nn.Linear(dim, dim, bias=qkv_bias)
        self.v = nn.Linear(dim, dim, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

        table_size = (2 * self.hr_window_size - 1) * (2 * self.hr_window_size - 1)
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros(table_size, self.num_heads)
        )
        self.register_buffer(
            "relative_position_index",
            self._build_relative_position_index(),
            persistent=False,
        )
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

    def _build_relative_position_index(self):
        hr = self.hr_window_size
        lr = self.lr_window_size
        s = self.scale

        coords_q_h = torch.arange(hr)
        coords_q_w = torch.arange(hr)
        coords_k_h = torch.arange(lr) * s + (s // 2)
        coords_k_w = torch.arange(lr) * s + (s // 2)
        try:
            coords_q = torch.stack(torch.meshgrid(coords_q_h, coords_q_w, indexing="ij"))
            coords_k = torch.stack(torch.meshgrid(coords_k_h, coords_k_w, indexing="ij"))
        except TypeError:
            coords_q = torch.stack(torch.meshgrid([coords_q_h, coords_q_w]))
            coords_k = torch.stack(torch.meshgrid([coords_k_h, coords_k_w]))

        coords_q = torch.flatten(coords_q, 1).transpose(0, 1)
        coords_k = torch.flatten(coords_k, 1).transpose(0, 1)
        relative_coords = coords_q[:, None, :] - coords_k[None, :, :]
        relative_coords = relative_coords + (hr - 1)
        relative_coords[:, :, 0] *= 2 * hr - 1
        return relative_coords.sum(-1).long()

    def forward(self, query, context):
        b_windows, n_query, c = query.shape
        n_context = context.shape[1]

        q = self.q(query).view(b_windows, n_query, self.num_heads, c // self.num_heads)
        k = self.k(context).view(b_windows, n_context, self.num_heads, c // self.num_heads)
        v = self.v(context).view(b_windows, n_context, self.num_heads, c // self.num_heads)
        q = q.permute(0, 2, 1, 3)
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)

        attn = (q @ k.transpose(-2, -1)) * self.scale_attn
        bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)
        ].view(n_query, n_context, self.num_heads)
        bias = bias.permute(2, 0, 1).unsqueeze(0)
        attn = attn + bias
        attn = F.softmax(attn.float(), dim=-1).type_as(attn)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).contiguous().view(b_windows, n_query, c)
        x = self.proj(x)
        return self.proj_drop(x)


class _WindowQueryBlock(nn.Module):
    """One learned-query transformer block over an SR-JEPA prediction window."""

    def __init__(self, dim, scale, lr_window_size, num_heads, mlp_ratio=2.0,
                 qkv_bias=True, drop=0.0, attn_drop=0.0):
        super().__init__()
        self.norm_query1 = nn.LayerNorm(dim)
        self.norm_context = nn.LayerNorm(dim)
        self.cross_attn = _WindowCrossAttention(
            dim,
            scale=scale,
            lr_window_size=lr_window_size,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        self.norm_query2 = nn.LayerNorm(dim)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(mlp_hidden, dim),
            nn.Dropout(drop),
        )

    def forward(self, query, context):
        query = query + self.cross_attn(
            self.norm_query1(query),
            self.norm_context(context),
        )
        query = query + self.mlp(self.norm_query2(query))
        return query


class SRJEPAWindowQueryPredictor(nn.Module):
    """Windowed transformer predictor with explicit learned HR query tokens.

    ``SRJEPAQueryPredictor`` keeps the query path convolutional. This variant is
    the transformer ablation: for each LR feature window, learned HR query tokens
    cross-attend to the LR context tokens and produce the dense HR target latent.
    """

    def __init__(self, embed_dim, scale, hidden=None, depth=2, num_heads=6,
                 window_size=4, mlp_ratio=2.0, drop=0.0, attn_drop=0.0):
        super().__init__()
        self.scale = int(scale)
        self.window_size = int(window_size)
        if self.scale < 1:
            raise ValueError("scale must be >= 1, got {:d}".format(self.scale))
        if self.window_size < 1:
            raise ValueError("predictor_window_size must be >= 1, got {:d}".format(self.window_size))

        hidden = int(hidden) if hidden is not None else int(embed_dim)
        depth = max(int(depth), 1)
        num_heads = int(num_heads)

        self.context = nn.Sequential(
            nn.Conv2d(embed_dim, hidden, 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, 1, 1),
            nn.GELU(),
        )
        self.hr_query = nn.Parameter(
            torch.empty(1, hidden * self.scale * self.scale, 1, 1)
        )
        self.blocks = nn.ModuleList([
            _WindowQueryBlock(
                hidden,
                scale=self.scale,
                lr_window_size=self.window_size,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                drop=drop,
                attn_drop=attn_drop,
            )
            for _ in range(depth)
        ])
        self.proj = nn.Conv2d(hidden, embed_dim, 1, 1, 0)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.hr_query, mean=0.0, std=0.02)

    def _pad_lr(self, z_lr):
        _, _, h, w = z_lr.shape
        pad_h = (self.window_size - h % self.window_size) % self.window_size
        pad_w = (self.window_size - w % self.window_size) % self.window_size
        if pad_h == 0 and pad_w == 0:
            return z_lr, h, w
        return F.pad(z_lr, (0, pad_w, 0, pad_h), mode="replicate"), h, w

    def forward(self, z_lr):
        z_lr, h_orig, w_orig = self._pad_lr(z_lr)
        b, _, h, w = z_lr.shape

        context = self.context(z_lr)
        context_tokens = _nchw_to_window_tokens(context, self.window_size)

        query = self.hr_query.expand(b, -1, h, w)
        query_hr = F.pixel_shuffle(query, self.scale)
        hr_window = self.window_size * self.scale
        query_tokens = _nchw_to_window_tokens(query_hr, hr_window)

        if query_tokens.shape[0] != context_tokens.shape[0]:
            raise RuntimeError(
                "query/context window count mismatch: {:d} vs {:d}".format(
                    query_tokens.shape[0], context_tokens.shape[0]
                )
            )

        for block in self.blocks:
            query_tokens = block(query_tokens, context_tokens)

        z_hat = _window_tokens_to_nchw(
            query_tokens,
            hr_window,
            h * self.scale,
            w * self.scale,
            b,
        )
        z_hat = self.proj(z_hat)
        return z_hat[:, :, :h_orig * self.scale, :w_orig * self.scale]


class _CrossScaleWindowCrossAttention(nn.Module):
    """Shared cross-attention core with scale-specific coordinate biases."""

    def __init__(self, dim, scales, lr_window_size, num_heads, qkv_bias=True,
                 attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(
                "predictor hidden dim {:d} must be divisible by predictor_heads {:d}".format(
                    dim, num_heads
                )
            )
        self.dim = int(dim)
        self.scales = tuple(int(scale) for scale in scales)
        self.lr_window_size = int(lr_window_size)
        self.num_heads = int(num_heads)
        head_dim = self.dim // self.num_heads
        self.scale_attn = head_dim ** -0.5

        self.q = nn.Linear(self.dim, self.dim, bias=qkv_bias)
        self.k = nn.Linear(self.dim, self.dim, bias=qkv_bias)
        self.v = nn.Linear(self.dim, self.dim, bias=qkv_bias)
        self.proj = nn.Linear(self.dim, self.dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

        self.relative_position_bias_tables = nn.ParameterDict()
        for scale in self.scales:
            hr_window_size = self.lr_window_size * scale
            table_size = (2 * hr_window_size - 1) ** 2
            table = nn.Parameter(torch.zeros(table_size, self.num_heads))
            nn.init.trunc_normal_(table, std=0.02)
            self.relative_position_bias_tables[str(scale)] = table
            self.register_buffer(
                "relative_position_index_x{:d}".format(scale),
                self._build_relative_position_index(scale),
                persistent=False,
            )

    def _build_relative_position_index(self, scale):
        lr = self.lr_window_size
        hr = lr * int(scale)
        coords_q_h = torch.arange(hr)
        coords_q_w = torch.arange(hr)
        coords_k_h = torch.arange(lr) * int(scale) + (int(scale) // 2)
        coords_k_w = torch.arange(lr) * int(scale) + (int(scale) // 2)
        try:
            coords_q = torch.stack(torch.meshgrid(
                coords_q_h, coords_q_w, indexing="ij"))
            coords_k = torch.stack(torch.meshgrid(
                coords_k_h, coords_k_w, indexing="ij"))
        except TypeError:
            coords_q = torch.stack(torch.meshgrid([coords_q_h, coords_q_w]))
            coords_k = torch.stack(torch.meshgrid([coords_k_h, coords_k_w]))

        coords_q = torch.flatten(coords_q, 1).transpose(0, 1)
        coords_k = torch.flatten(coords_k, 1).transpose(0, 1)
        relative_coords = coords_q[:, None, :] - coords_k[None, :, :]
        relative_coords = relative_coords + (hr - 1)
        relative_coords[:, :, 0] *= 2 * hr - 1
        return relative_coords.sum(-1).long()

    def forward(self, query, context, scale):
        scale = int(scale)
        if scale not in self.scales:
            raise ValueError(
                "scale {:d} is not configured in {}".format(scale, self.scales))

        b_windows, n_query, channels = query.shape
        n_context = context.shape[1]
        q = self.q(query).view(
            b_windows, n_query, self.num_heads, channels // self.num_heads)
        k = self.k(context).view(
            b_windows, n_context, self.num_heads, channels // self.num_heads)
        v = self.v(context).view(
            b_windows, n_context, self.num_heads, channels // self.num_heads)
        q = q.permute(0, 2, 1, 3)
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)

        attention = (q @ k.transpose(-2, -1)) * self.scale_attn
        position_index = getattr(
            self, "relative_position_index_x{:d}".format(scale))
        bias = self.relative_position_bias_tables[str(scale)][
            position_index.view(-1)
        ].view(n_query, n_context, self.num_heads)
        bias = bias.permute(2, 0, 1).unsqueeze(0).to(dtype=attention.dtype)
        attention = attention + bias
        attention = F.softmax(attention.float(), dim=-1).type_as(attention)
        attention = self.attn_drop(attention)

        output = (attention @ v).transpose(1, 2).contiguous().view(
            b_windows, n_query, channels)
        output = self.proj(output)
        return self.proj_drop(output)


class _CrossScaleWindowQueryBlock(nn.Module):
    """One shared predictor block conditioned on an explicit scale action."""

    def __init__(self, dim, scales, lr_window_size, num_heads, mlp_ratio=2.0,
                 qkv_bias=True, drop=0.0, attn_drop=0.0):
        super().__init__()
        self.norm_query1 = nn.LayerNorm(dim)
        self.norm_context = nn.LayerNorm(dim)
        self.cross_attn = _CrossScaleWindowCrossAttention(
            dim,
            scales=scales,
            lr_window_size=lr_window_size,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        self.norm_query2 = nn.LayerNorm(dim)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(mlp_hidden, dim),
            nn.Dropout(drop),
        )

    def forward(self, query, context, scale):
        query = query + self.cross_attn(
            self.norm_query1(query),
            self.norm_context(context),
            scale,
        )
        query = query + self.mlp(self.norm_query2(query))
        return query


class SRJEPACrossScaleWindowQueryPredictor(nn.Module):
    """One shared predictor for x2/x3/x4 with an explicit scale action vector.

    The convolutional context trunk, cross-attention projections, MLPs, and output
    projection are shared across every scale.  Only coordinate-dependent query
    grids and relative-position tables are scale-specific.  The known geometric
    action ``[s/4, 1/s, log2(s)/2]`` is encoded and added to both the LR context
    and HR query streams, so the shared predictor is explicitly conditioned on
    the requested transformation instead of inferring it only from tensor shape.
    """

    def __init__(self, embed_dim, scales=(2, 3, 4), hidden=None, depth=2,
                 num_heads=6, window_size=4, mlp_ratio=2.0, drop=0.0,
                 attn_drop=0.0):
        super().__init__()
        self.scales = tuple(int(scale) for scale in scales)
        self.window_size = int(window_size)
        if not self.scales or any(scale < 1 for scale in self.scales):
            raise ValueError("scales must contain positive integers")
        if len(set(self.scales)) != len(self.scales):
            raise ValueError("scales must be unique, got {}".format(self.scales))
        if self.window_size < 1:
            raise ValueError("predictor_window_size must be >= 1")

        hidden = int(hidden) if hidden is not None else int(embed_dim)
        depth = max(int(depth), 1)
        num_heads = int(num_heads)
        self.context = nn.Sequential(
            nn.Conv2d(embed_dim, hidden, 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, 1, 1),
            nn.GELU(),
        )
        self.action_encoder = nn.Sequential(
            nn.Linear(3, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        self.hr_queries = nn.ParameterDict({
            str(scale): nn.Parameter(
                torch.empty(1, hidden * scale * scale, 1, 1))
            for scale in self.scales
        })
        self.blocks = nn.ModuleList([
            _CrossScaleWindowQueryBlock(
                hidden,
                scales=self.scales,
                lr_window_size=self.window_size,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                drop=drop,
                attn_drop=attn_drop,
            )
            for _ in range(depth)
        ])
        self.proj = nn.Conv2d(hidden, embed_dim, 1, 1, 0)
        self.reset_parameters()

    def reset_parameters(self):
        for query in self.hr_queries.values():
            nn.init.normal_(query, mean=0.0, std=0.02)

    def _pad_lr(self, latent):
        _, _, height, width = latent.shape
        pad_h = (self.window_size - height % self.window_size) % self.window_size
        pad_w = (self.window_size - width % self.window_size) % self.window_size
        if pad_h == 0 and pad_w == 0:
            return latent, height, width
        return F.pad(
            latent, (0, pad_w, 0, pad_h), mode="replicate"), height, width

    @staticmethod
    def _action_features(scale, reference):
        scale = float(scale)
        return reference.new_tensor((
            scale / 4.0,
            1.0 / scale,
            math.log2(scale) / 2.0,
        )).view(1, 3)

    def forward(self, z_lr, scale):
        scale = int(scale)
        if scale not in self.scales:
            raise ValueError(
                "scale {:d} is not configured in {}".format(scale, self.scales))
        z_lr, h_orig, w_orig = self._pad_lr(z_lr)
        batch, _, height, width = z_lr.shape

        context = self.context(z_lr)
        action = self.action_encoder(
            self._action_features(scale, context)).to(dtype=context.dtype)
        context = context + action.view(1, -1, 1, 1)
        context_tokens = _nchw_to_window_tokens(context, self.window_size)

        query = self.hr_queries[str(scale)].expand(batch, -1, height, width)
        query_hr = F.pixel_shuffle(query, scale)
        query_hr = query_hr + action.view(1, -1, 1, 1)
        hr_window = self.window_size * scale
        query_tokens = _nchw_to_window_tokens(query_hr, hr_window)
        if query_tokens.shape[0] != context_tokens.shape[0]:
            raise RuntimeError(
                "query/context window count mismatch: {:d} vs {:d}".format(
                    query_tokens.shape[0], context_tokens.shape[0]
                )
            )

        for block in self.blocks:
            query_tokens = block(query_tokens, context_tokens, scale)

        prediction = _window_tokens_to_nchw(
            query_tokens,
            hr_window,
            height * scale,
            width * scale,
            batch,
        )
        prediction = self.proj(prediction)
        return prediction[:, :, :h_orig * scale, :w_orig * scale]


def _cfg_get_any(cfg, names, default):
    for name in names:
        if name in cfg:
            return cfg[name]
    return default


def build_srjepa_predictor(cfg, embed_dim, scale):
    """Build the config-selected SR-JEPA LR->HR predictor.

    ``predictor_type`` defaults to ``conv`` so existing configs and checkpoints
    keep the original Conv + PixelShuffle predictor.
    """
    cfg = cfg or {}
    predictor_type = str(cfg.get("predictor_type", "conv")).lower()
    hidden = cfg.get("predictor_hidden", None)
    if predictor_type in ("conv", "pixelshuffle"):
        return SRJEPAConvPredictor(embed_dim, scale, hidden=hidden)
    if predictor_type in ("query", "subpixel_query"):
        depth = cfg.get("query_depth", cfg.get("predictor_depth", 2))
        return SRJEPAQueryPredictor(embed_dim, scale, hidden=hidden, depth=depth)
    if predictor_type in ("window_query", "crossattn_query", "window_crossattn",
                          "transformer_query"):
        depth = _cfg_get_any(cfg, ("query_depth", "predictor_depth"), 2)
        heads = _cfg_get_any(cfg, ("query_heads", "predictor_heads"), 6)
        window_size = _cfg_get_any(
            cfg,
            ("query_window_size", "predictor_window_size", "window_size"),
            4,
        )
        mlp_ratio = _cfg_get_any(cfg, ("query_mlp_ratio", "predictor_mlp_ratio"), 2.0)
        drop = _cfg_get_any(cfg, ("predictor_drop", "query_drop"), 0.0)
        attn_drop = _cfg_get_any(cfg, ("predictor_attn_drop", "query_attn_drop"), 0.0)
        return SRJEPAWindowQueryPredictor(
            embed_dim,
            scale,
            hidden=hidden,
            depth=depth,
            num_heads=heads,
            window_size=window_size,
            mlp_ratio=float(mlp_ratio),
            drop=float(drop),
            attn_drop=float(attn_drop),
        )
    raise ValueError(
        "Unsupported SR-JEPA predictor_type: {:s}. "
        "Expected 'conv', 'query', or 'window_query'.".format(predictor_type)
    )


def build_crossscale_srjepa_predictor(cfg, embed_dim, scales):
    """Build the shared action-conditioned predictor used by cross-scale JEPA."""
    cfg = cfg or {}
    predictor_type = str(cfg.get("predictor_type", "window_query")).lower()
    if predictor_type not in (
            "window_query", "crossattn_query", "window_crossattn",
            "transformer_query"):
        raise ValueError(
            "A shared cross-scale predictor currently requires predictor_type "
            "'window_query', got {!r}".format(predictor_type))
    hidden = cfg.get("predictor_hidden", None)
    depth = _cfg_get_any(cfg, ("query_depth", "predictor_depth"), 2)
    heads = _cfg_get_any(cfg, ("query_heads", "predictor_heads"), 6)
    window_size = _cfg_get_any(
        cfg,
        ("query_window_size", "predictor_window_size", "window_size"),
        4,
    )
    mlp_ratio = _cfg_get_any(
        cfg, ("query_mlp_ratio", "predictor_mlp_ratio"), 2.0)
    drop = _cfg_get_any(cfg, ("predictor_drop", "query_drop"), 0.0)
    attn_drop = _cfg_get_any(
        cfg, ("predictor_attn_drop", "query_attn_drop"), 0.0)
    return SRJEPACrossScaleWindowQueryPredictor(
        embed_dim,
        scales=scales,
        hidden=hidden,
        depth=depth,
        num_heads=heads,
        window_size=window_size,
        mlp_ratio=float(mlp_ratio),
        drop=float(drop),
        attn_drop=float(attn_drop),
    )


def lejepa_loss(z_lr, z_hr, z_hat, sigreg, lambd, step,
                stop_grad=False, normalize=False):
    """Combined LeJEPA loss for SR.

    Args:
        z_lr:  LR-encoder dense latent (B, C, h, w).
        z_hr:  HR-encoder dense latent (B, C, H, W)  (shared encoder, not detached
               unless ``stop_grad``).
        z_hat: predicted HR latent from the SR-JEPA predictor (B, C, H, W).
        sigreg: an ``EppsPulleySIGReg`` module.
        lambd:  trade-off; loss = (1-lambd)*prediction + lambd*SIGReg.
        step:   global training step (seeds SIGReg's random directions).
        stop_grad: if True, detach the HR target in the *prediction* term
                   (I-JEPA style). Faithful LeJEPA keeps this False.
        normalize: if True, channel-normalize prediction/target before the smooth-L1
                   (cosine/direction matching). Default False: raw smooth-L1 gives a
                   meaningful-magnitude prediction signal commensurate with SIGReg
                   (normalizing pins the loss near a constant -> negligible gradient).

    Returns:
        (total_loss, {"pred": ..., "sigreg": ...}) with detached components for logging.
    """
    target = z_hr.detach() if stop_grad else z_hr

    # full-image validation pads to window-size multiples, so the predicted latent can
    # differ from the target by a few pixels -> align the prediction to the target grid.
    if z_hat.shape[-2:] != target.shape[-2:]:
        z_hat = F.interpolate(z_hat, size=target.shape[-2:],
                              mode="bilinear", align_corners=False)

    pred_in, tgt_in = z_hat, target
    if normalize:
        pred_in = F.normalize(z_hat, dim=1)
        tgt_in = F.normalize(target, dim=1)
    pred = F.smooth_l1_loss(pred_in, tgt_in)

    # When lambd == 0 the SIGReg term is disabled. Evaluating it anyway would both
    # waste computation and, because the combined loss forms ``lambd * reg``, allow a
    # non-finite SIGReg value to propagate as ``0 * inf = nan`` and corrupt the total
    # objective. Skip it entirely in that case.
    if lambd != 0.0:
        reg_lr = sigreg(z_lr, step)
        reg_hr = sigreg(z_hr, step)
        reg = reg_lr + reg_hr
        total = (1.0 - lambd) * pred + lambd * reg
        parts = {"pred": pred.detach(), "sigreg": reg.detach(),
                 "sigreg_lr": reg_lr.detach(), "sigreg_hr": reg_hr.detach()}
    else:
        total = pred
        zero = torch.zeros((), device=pred.device, dtype=pred.dtype)
        parts = {"pred": pred.detach(), "sigreg": zero,
                 "sigreg_lr": zero, "sigreg_hr": zero}
    return total, parts
