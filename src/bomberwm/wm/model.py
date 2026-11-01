"""The world model: a pixel DiT over the arena, one token per 16 x 16 cell.

Each block has spatial attention (bidirectional over the tokens of one latent, 2D RoPE),
temporal attention (causal over latents at the same token, 1D RoPE) and a SwiGLU MLP, all with
QK-norm and AdaLN conditioning per latent on its noise level and the four agents' actions.
Trained with flow matching and an independent noise level per latent
(diffusion forcing): x_t = (1 - t) x + t * noise. The model predicts x.
"""

import math
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

NO_ACTION = 6  # the "absent" action: frame 0, and action dropout


@dataclass(frozen=True)
class WMConfig:
    dim: int = 384
    depth: int = 8
    heads: int = 6
    grid_h: int = 17  # arena cells
    grid_w: int = 17
    patch: int = 16
    frames: int = 2  # frames per latent: the 2 ticks of a step
    agents: int = 4
    actions: int = 7  # 6 game actions + NO_ACTION
    grad_ckpt: bool = True  # recompute block activations in backward: a 12 GB GPU needs it
    # The first latent of each window is the last sight of each arena pixel over up to this
    # many latents before it (canvas.last_seen); the model is the same, the input changes.
    memory: int = 0

    @property
    def tokens(self) -> int:
        return self.grid_h * self.grid_w

    @property
    def patch_dim(self) -> int:
        return self.frames * self.patch * self.patch * 3


def patchify_views(frames: torch.Tensor, p: int) -> torch.Tensor:
    """(B, T, F, V, H, W, 3) -> (B, T, V * H/p * W/p, F*p*p*3): the F frames of a patch stack."""
    b, t, f, v, h, w, c = frames.shape
    x = frames.reshape(b, t, f, v, h // p, p, w // p, p, c).permute(0, 1, 3, 4, 6, 2, 5, 7, 8)
    return x.reshape(b, t, v * (h // p) * (w // p), f * p * p * c)


def unpatchify_views(x: torch.Tensor, cfg: WMConfig) -> torch.Tensor:
    """(B, T, N, F*p*p*3) -> (B, T, F, V, H, W, 3), the inverse of patchify_views."""
    b, t = x.shape[:2]
    p, gh, gw = cfg.patch, cfg.grid_h, cfg.grid_w
    v = x.shape[2] // (gh * gw)
    x = x.reshape(b, t, v, gh, gw, cfg.frames, p, p, 3).permute(0, 1, 5, 2, 3, 6, 4, 7, 8)
    return x.reshape(b, t, cfg.frames, v, gh * p, gw * p, 3)


def _rope_angles(pos: torch.Tensor, dim: int) -> torch.Tensor:
    """(...) positions -> (..., dim/2) rotation angles."""
    freqs = 1.0 / (10000 ** (torch.arange(0, dim, 2, dtype=torch.float32, device=pos.device) / dim))
    return pos.float()[..., None] * freqs


def _rope(x: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """Rotate pairs of the last dim of x (..., n, d) by angles (n, d/2)."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm = nn.RMSNorm(dim // heads)
        self.k_norm = nn.RMSNorm(dim // heads)
        self.out = nn.Linear(dim, dim)

    def forward(self, x, angles, causal: bool, past=None, store=None):
        """past: cached (k, v) of earlier positions to prepend; store: a list that receives this
        call's (k, v). With past, x holds only the newest positions, which see everything."""
        n, s, d = x.shape
        q, k, v = self.qkv(x).view(n, s, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        q, k = _rope(self.q_norm(q), angles), _rope(self.k_norm(k), angles)
        if store is not None:
            store.append((k, v))
        if past is not None:
            k, v = torch.cat([past[0], k], 2), torch.cat([past[1], v], 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=causal and past is None)
        return self.out(y.transpose(1, 2).reshape(n, s, d))


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.gate_up = nn.Linear(dim, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        g, u = self.gate_up(x).chunk(2, -1)
        return self.down(F.silu(g) * u)


class Block(nn.Module):
    def __init__(self, cfg: WMConfig):
        super().__init__()
        d = cfg.dim
        self.norms = nn.ModuleList(nn.LayerNorm(d, elementwise_affine=False) for _ in range(3))
        self.space = Attention(d, cfg.heads)
        self.time = Attention(d, cfg.heads)
        self.mlp = SwiGLU(d, int(d * 8 / 3))
        self.ada = nn.Linear(d, 9 * d)  # shift, scale, gate for each of the 3 sublayers
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, x, c, space_angles, time_angles, past=None, store=None):
        """x (B, T, N, D), c (B, T, D). past / store: the time attention's cache (Attention)."""
        b, t, n, d = x.shape
        mods = self.ada(F.silu(c))[:, :, None].chunk(9, -1)

        def mod(i, h):
            return self.norms[i](h) * (1 + mods[3 * i + 1]) + mods[3 * i]

        h = mod(0, x).reshape(b * t, n, d)
        x = x + mods[2] * self.space(h, space_angles, causal=False).view(b, t, n, d)
        h = mod(1, x).transpose(1, 2).reshape(b * n, t, d)
        y = self.time(h, time_angles, True, past, store).view(b, n, t, d).transpose(1, 2)
        x = x + mods[5] * y
        return x + mods[8] * self.mlp(mod(2, x))


class WorldModel(nn.Module):
    def __init__(self, cfg: WMConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or WMConfig()
        d = cfg.dim
        self.inp = nn.Linear(cfg.patch_dim, d)
        self.noise_mlp = nn.Sequential(nn.Linear(256, d), nn.SiLU(), nn.Linear(d, d))
        self.action_emb = nn.Embedding(cfg.agents * cfg.actions, d // cfg.agents)
        self.action_mlp = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.depth))
        self.final_norm = nn.LayerNorm(d, elementwise_affine=False)
        self.final_ada = nn.Linear(d, 2 * d)
        self.head = nn.Linear(d, cfg.patch_dim)
        for m in (self.final_ada, self.head):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        hd = d // cfg.heads
        rows, cols = torch.meshgrid(
            torch.arange(cfg.grid_h), torch.arange(cfg.grid_w), indexing="ij"
        )
        # 2D RoPE: half the head dim rotates with the row, half with the column.
        space = torch.cat([_rope_angles(rows.flatten(), hd // 2),
                           _rope_angles(cols.flatten(), hd // 2)], -1)  # fmt: skip
        self.register_buffer("space_angles", space, persistent=False)
        self.register_buffer("time_angles", _rope_angles(torch.arange(256), hd), persistent=False)

    def condition(self, t: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """t (B, T) noise levels in [0, 1], actions (B, T, 4) in [0, 7) -> (B, T, D)."""
        half = 128
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        ang = (t.float() * 1000)[..., None] * freqs
        noise = self.noise_mlp(torch.cat([ang.sin(), ang.cos()], -1))
        idx = actions.long() + self.cfg.actions * torch.arange(self.cfg.agents, device=t.device)
        act = self.action_mlp(self.action_emb(idx).flatten(-2))
        return noise + act

    def forward(self, x: torch.Tensor, t: torch.Tensor, actions: torch.Tensor):
        """x (B, T, N, patch_dim) noisy patches, t (B, T), actions (B, T, 4): the actions that
        led into each frame (NO_ACTION for frame 0). Returns x, same shape as x: a patch has more
        pixels than the width, so a velocity head could not remove all the noise (JiT, Li and He
        2025)."""
        steps = x.shape[1]
        c = self.condition(t, actions)
        h = self.inp(x)
        angles = (self.space_angles, self.time_angles[:steps])
        for blk in self.blocks:
            if self.cfg.grad_ckpt and self.training and torch.is_grad_enabled():
                h = checkpoint(blk, h, c, *angles, use_reentrant=False)
            else:
                h = blk(h, c, *angles)
        return self._head(h, c)

    def _head(self, h, c):
        shift, scale = self.final_ada(F.silu(c))[:, :, None].chunk(2, -1)
        return self.head(self.final_norm(h) * (1 + scale) + shift)

    def context(self, x: torch.Tensor, actions: torch.Tensor) -> list:
        """Clean context frames x (B, C, N, P) and their actions -> the time-attention cache of
        every block. Time attention is causal, so the context never depends on later frames: one
        pass serves every denoising step."""
        t = torch.zeros(x.shape[:2], device=x.device)
        c, h, cache = self.condition(t, actions), self.inp(x), []
        angles = (self.space_angles, self.time_angles[: x.shape[1]])
        for blk in self.blocks:
            store = []
            h = blk(h, c, *angles, store=store)
            cache.append(store[0])
        return cache

    def step(self, x, t, actions, cache: list) -> torch.Tensor:
        """The next frame only: x (B, 1, N, P) noisy, t (B, 1), actions (B, 1, 4) -> clean x.
        Equals forward on [context, x] at the last frame, at about 1/T of the cost."""
        pos = cache[0][0].shape[2]
        c, h = self.condition(t, actions), self.inp(x)
        angles = (self.space_angles, self.time_angles[pos : pos + 1])
        for blk, past in zip(self.blocks, cache, strict=True):
            h = blk(h, c, *angles, past=past)
        return self._head(h, c)


def load(ckpt: Path, dev) -> tuple[WorldModel, dict]:
    """The EMA weights of a checkpoint in eval mode, and the whole checkpoint."""
    state = torch.load(ckpt, map_location=dev, weights_only=True)
    model = WorldModel(WMConfig(**state["wm_config"])).to(dev).eval()
    ema = {k.removeprefix("module."): v for k, v in state["ema"].items() if k != "n_averaged"}
    model.load_state_dict(ema)
    return model, state
