"""Physics Bomberman views on the GPU, pixel-exact against `bomberwm.env.views.render_views`.
The per-cell and per-sprite indices come from the numpy code (cheap); the GPU does the pixels.
"""

import numpy as np
import torch

from bomberwm.env.config import UP
from bomberwm.env.sprites import TILE, ground_atlas, layer_atlases
from bomberwm.env.views import (
    FUSE_LOOKS,
    HALF,
    QPX,
    VIEW,
    GameConfig,
    bomb_sprite_index,
    cell_layers,
    view_hud,
)


def _over(img: torch.Tensor, layer: torch.Tensor) -> torch.Tensor:
    return torch.where(layer[..., 3:] > 0, layer[..., :3], img)


class ViewRenderer:
    """Frame dicts (numpy, as fuse_core.replay gives) -> (B, 4, 160, 144, 3) uint8."""

    def __init__(self, cfg: GameConfig, device="cuda"):
        self.cfg, self.device = cfg, device
        atl = layer_atlases(FUSE_LOOKS)
        dev = {"device": device}
        self.ground = torch.tensor(ground_atlas(), **dev)
        self.item = torch.tensor(atl["item"], **dev)
        self.flame = torch.tensor(atl["flame"], **dev)
        # Bombs then bombers in one atlas; index 0 is the empty sprite.
        self.agent0 = len(atl["bomb"])
        self.sprites = torch.as_tensor(np.concatenate([atl["bomb"], atl["agent"]]), **dev)
        self.step = torch.arange(TILE, **dev)

    def _sprite_table(self, fr: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Atlas index, top and left px (B, 20) in draw order: bomb slots, then bombers by y."""
        tick = fr["tick"].astype(np.int64)[:, None]
        bomb = np.where(
            fr["bmask"], bomb_sprite_index(fr["bfuse"].astype(np.int64), tick, self.cfg), 0
        )
        order = np.argsort(fr["pos"][:, :, 1], axis=1, kind="stable")  # ties by seat
        seat = np.arange(4)[None]
        agent = self.agent0 + 1 + seat * 4 + fr["facing"].astype(np.int64) - UP
        agent = np.take_along_axis(np.where(fr["alive"], agent, 0), order, 1)
        pos = np.take_along_axis(fr["pos"], order[..., None], 1)
        idx = np.concatenate([bomb, agent], 1)
        x = np.concatenate([fr["bx"], pos[..., 0]], 1) // QPX
        y = np.concatenate([fr["by"], pos[..., 1]], 1) // QPX
        return idx, y - TILE // 2, x - TILE // 2

    def arena(self, fr: dict) -> torch.Tensor:
        """(B, G*16, G*16, 3) uint8: the whole arena, as `draw_arena`."""
        dev = self.device
        ground, item, flame = (
            torch.as_tensor(a, device=dev).long() for a in cell_layers(fr, self.cfg)
        )
        b, g = ground.shape[:2]
        cells = _over(_over(self.ground[ground], self.item[item]), self.flame[flame])
        side = g * TILE
        # A margin of 1 tile takes the sprites that cross the edge; they are clipped below.
        canvas = torch.zeros(
            (b, side + 2 * TILE, side + 2 * TILE, 3), dtype=torch.uint8, device=dev
        )
        canvas[:, TILE : TILE + side, TILE : TILE + side] = cells.permute(0, 1, 3, 2, 4, 5).reshape(
            b, side, side, 3
        )
        idx, top, left = (torch.as_tensor(a, device=dev).long() for a in self._sprite_table(fr))
        rows = TILE + top[..., None] + self.step  # (B, 20, 16) canvas rows
        cols = TILE + left[..., None] + self.step
        k = torch.arange(b, device=dev)[:, None, None]
        for j in range(idx.shape[1]):  # one paste per sprite: later sprites draw over earlier ones
            r, c = rows[:, j, :, None], cols[:, j, None, :]
            canvas[k, r, c] = _over(canvas[k, r, c], self.sprites[idx[:, j]])
        return canvas[:, TILE : TILE + side, TILE : TILE + side].contiguous()

    def __call__(self, fr: dict) -> torch.Tensor:
        """(B, 4, 160, 144, 3) uint8: the HUD over each bomber's window of the arena."""
        px = torch.as_tensor(fr["pos"], device=self.device).long() // QPX
        views = crop_views(self.arena(fr), px)
        hud = torch.as_tensor(view_hud(fr, self.cfg), device=self.device)
        return torch.cat([hud[:, None].expand(-1, 4, -1, -1, -1), views], 2)


def crop_views(arena: torch.Tensor, px: torch.Tensor) -> torch.Tensor:
    """arena (B, S, S, 3) and the bombers' pixel positions px (B, 4, 2) as (x, y) -> the 4 views
    (B, 4, 144, 144, 3) centred on them. Outside the arena is black."""
    pad = torch.nn.functional.pad(arena, (0, 0, HALF, HALF, HALF, HALF))
    win = pad.unfold(1, VIEW, 1).unfold(2, VIEW, 1)  # a view, no copy: (B, y, x, 3, h, w)
    k = torch.arange(len(arena), device=arena.device)[:, None]
    return win[k, px[..., 1], px[..., 0]].permute(0, 1, 3, 4, 2)


def in_view(px: torch.Tensor, side: int) -> torch.Tensor:
    """(B, side, side) bool: the arena pixels inside at least one of the 4 views at px (B, 4, 2)."""
    at = torch.arange(side, device=px.device)
    x, y = (((at >= p - HALF) & (at < p + HALF)) for p in (px[..., 0, None], px[..., 1, None]))
    return (y[..., :, None] & x[..., None, :]).any(1)
