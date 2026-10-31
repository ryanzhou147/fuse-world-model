"""Physics Bomberman views: the arena drawn at pixel precision with the sprites, then a
9 x 9-cell window around each bomber with a small HUD on top, and the 4 views in a 2 x 2 frame.

A frame is a dict of arrays for B games at one tick (from fuse_core): board, items,
flame_life (B, G, G); bx, by, bfuse (ticks left), bmask (B, M); pos (B, 4, 2) qpx as (x, y);
alive (B, 4); facing (B, 4); tick (B,).
"""

from dataclasses import dataclass

import numpy as np

from .config import NUM_AGENTS, PASSAGE, RIGID, UP, WOOD
from .grid import DIRECTIONS, shift
from .sprites import (
    BRICK,
    FLOOR,
    FLOOR_SHADOW,
    HUD_ORANGE,
    PILLAR,
    TILE,
    WALL,
    clock_atlas,
    compose,
    head_atlas,
    layer_atlases,
)

QPX = 4  # quarter pixels per pixel
VIEW_CELLS = 9
VIEW = VIEW_CELLS * TILE  # 144 px
HALF = VIEW // 2
FUSE_LOOKS = 10  # bomb looks over the fuse time: the fuse shortens and the bomb reddens
# HUD x positions: two heads, the clock, two heads.
HEAD_X = (2, 20, 108, 126)
CLOCK_X = (VIEW - 36) // 2


@dataclass(frozen=True)
class GameConfig:
    """The rule numbers the renderer needs: fuse, flame_life and max_ticks as in fuse_core."""

    fuse: int = 50
    flame_life: int = 10
    max_ticks: int = 1800
    ticks_per_second: int = 20


def cell_layers(fr: dict, cfg: GameConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ground code, item and flame atlas indices per cell (B, G, G)."""
    board, tick = fr["board"], fr["tick"].astype(np.int64)[:, None, None]
    solid = board != PASSAGE
    ground = np.where(board == WOOD, BRICK, np.where(board == RIGID, PILLAR, FLOOR))
    ground = np.where(~solid & shift(solid, 1, 0, False), FLOOR_SHADOW, ground)
    ground[:, [0, -1], :] = WALL
    ground[:, :, [0, -1]] = WALL
    item = np.where(board == PASSAGE, fr["items"], 0).astype(np.int64)
    burning = fr["flame_life"] > 0
    conn = sum((shift(burning, -dr, -dc, False) << k) for k, (dr, dc) in enumerate(DIRECTIONS))
    # New fire reads 10 then 9: the strong look lasts 2 ticks, 1 step.
    strong = (fr["flame_life"] >= cfg.flame_life - 1).astype(np.int64)
    flame = np.where(burning, 1 + (strong * 2 + (tick // 2) % 2) * 16 + conn, 0)
    return ground, item, flame


def _paste(img: np.ndarray, sprite: np.ndarray, top: int, left: int) -> None:
    """Draw an RGBA sprite on img (H, W, 3) at a pixel position, clipped to the image."""
    h, w = img.shape[:2]
    y0, x0 = max(top, 0), max(left, 0)
    y1, x1 = min(top + TILE, h), min(left + TILE, w)
    if y0 >= y1 or x0 >= x1:
        return
    part = sprite[y0 - top : y1 - top, x0 - left : x1 - left]
    region = img[y0:y1, x0:x1]
    region[:] = np.where(part[..., 3:] > 0, part[..., :3], region)


def bomb_sprite_index(fuse_left: np.ndarray, tick: np.ndarray, cfg: GameConfig) -> np.ndarray:
    """Index into layer_atlases(FUSE_LOOKS)["bomb"]."""
    look = np.clip(-(-fuse_left * FUSE_LOOKS // cfg.fuse), 1, FUSE_LOOKS)  # ceil
    pulse, spark = (tick // 4) % 2, (tick // 2) % 2
    return 1 + (look * 2 + pulse) * 2 + spark


def draw_arena(fr: dict, cfg: GameConfig) -> np.ndarray:
    """(B, G*16, G*16, 3): the whole arena; bombs and bombers at their pixel positions."""
    ground, item, flame = cell_layers(fr, cfg)
    zero = np.zeros_like(ground)
    cells = compose(ground, item, flame, zero, zero, FUSE_LOOKS)  # (B, G, G, 16, 16, 3)
    b, g = cells.shape[:2]
    img = np.ascontiguousarray(cells.transpose(0, 1, 3, 2, 4, 5).reshape(b, g * TILE, g * TILE, 3))
    atl = layer_atlases(FUSE_LOOKS)
    for k in range(b):
        tick = int(fr["tick"][k])
        for m in np.flatnonzero(fr["bmask"][k]):
            idx = bomb_sprite_index(int(fr["bfuse"][k, m]), tick, cfg)
            x, y = int(fr["bx"][k, m]) // QPX, int(fr["by"][k, m]) // QPX
            _paste(img[k], atl["bomb"][idx], y - TILE // 2, x - TILE // 2)
        alive = np.flatnonzero(fr["alive"][k])
        for i in sorted(alive, key=lambda i: (fr["pos"][k, i, 1], i)):  # lower bombers in front
            idx = 1 + i * 4 + int(fr["facing"][k, i]) - UP
            x, y = (int(v) // QPX for v in fr["pos"][k, i])
            _paste(img[k], atl["agent"][idx], y - TILE // 2, x - TILE // 2)
    return img


def view_hud(fr: dict, cfg: GameConfig) -> np.ndarray:
    """(B, 16, 144, 3): the 4 heads (grey when dead) and the clock."""
    b = len(fr["tick"])
    bar = np.empty((b, TILE, VIEW, 3), dtype=np.uint8)
    bar[:] = HUD_ORANGE
    heads = head_atlas()
    for a, x in enumerate(HEAD_X):
        bar[:, :, x : x + TILE] = heads[a, (~fr["alive"][:, a]).astype(int)]
    max_s = cfg.max_ticks // cfg.ticks_per_second
    sec = np.clip((cfg.max_ticks - fr["tick"]) // cfg.ticks_per_second, 0, max_s)
    bar[:, 1:15, CLOCK_X : CLOCK_X + 36] = clock_atlas(max_s)[sec]
    return bar


def render_views(fr: dict, cfg: GameConfig) -> np.ndarray:
    """(B, 4, 160, 144, 3): each bomber's window with the HUD on top. Outside is black."""
    arena = np.pad(draw_arena(fr, cfg), ((0, 0), (HALF, HALF), (HALF, HALF), (0, 0)))
    hud = view_hud(fr, cfg)
    b = arena.shape[0]
    out = np.empty((b, NUM_AGENTS, TILE + VIEW, VIEW, 3), dtype=np.uint8)
    out[:, :, :TILE] = hud[:, None]
    for i in range(NUM_AGENTS):
        x0, y0 = fr["pos"][:, i, 0] // QPX, fr["pos"][:, i, 1] // QPX  # padded view origin
        for k in range(b):
            out[k, i, TILE:] = arena[k, y0[k] : y0[k] + VIEW, x0[k] : x0[k] + VIEW]
    return out


def frame_grid(views: np.ndarray) -> np.ndarray:
    """(B, 4, H, W, 3) views -> (B, 2H, 2W, 3) in seat order: 0 1 on top, 2 3 below."""
    b, _, h, w, _ = views.shape
    return views.reshape(b, 2, 2, h, w, 3).transpose(0, 1, 3, 2, 4, 5).reshape(b, 2 * h, 2 * w, 3)
