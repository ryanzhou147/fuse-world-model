"""Sprite atlases: original 16x16 pixel art in the style of SNES Super Bomberman battle mode.

The renderer (views.py) draws each cell in layers (ground, item, flame, bomb, bomber)
from these atlases.
"""

from functools import lru_cache

import numpy as np

from .config import DOWN, LEFT, NUM_AGENTS, RIGHT, UP
from .grid import DIRECTIONS

TILE = 16

# Palette sampled from the reference screenshot where possible.
PAL = {
    "K": (0, 0, 0),
    "W": (255, 251, 255),
    "w": (231, 227, 231),
    "L": (173, 170, 173),
    "M": (132, 130, 132),
    "m": (107, 105, 107),
    "D": (66, 65, 66),
    "E": (49, 48, 49),
    "G": (16, 121, 49),
    "g": (8, 89, 33),
    "S": (255, 186, 148),
    "P": (255, 56, 198),
    "p": (189, 0, 140),
}
FLAME = {"W": (255, 251, 255), "Y": (255, 251, 66), "O": (255, 178, 0), "R": (255, 89, 0),
         "r": (198, 40, 0)}  # fmt: skip
# Bomber colors: helmet, helmet shade, suit. Team 0 = agents 0, 2; team 1 = agents 1, 3.
BOMBERS = (
    ((255, 251, 255), (181, 178, 181), (41, 82, 214)),  # white
    ((58, 56, 66), (24, 24, 30), (148, 66, 198)),  # black
    ((239, 49, 41), (148, 16, 0), (255, 251, 255)),  # red
    ((57, 113, 247), (16, 48, 160), (255, 251, 255)),  # blue
)

_BOMBER_DOWN = """
......pPPp......
.......pp.......
....KKKKKKKK....
...KHHHHHHHHK...
..KHHWHHHHHHhK..
..KHHHHHHHHHhK..
..KHKKKKKKKKhK..
..KHKSKSSKSKhK..
..KHKSKSSKSKhK..
..KhKSSSSSSKhK..
...KhKKKKKKhK...
..KSKUUUUUUKSK..
..KSKUUPPUUKSK..
...KKUUUUUUKK...
...KPPPKKPPPK...
...KKKK..KKKK...
"""
_BOMBER_UP = """
......pPPp......
.......pp.......
....KKKKKKKK....
...KHHHHHHHHK...
..KHHHHHHHHHhK..
..KHHHHHHHHHhK..
..KHHHHHHHHHhK..
..KHHHHHHHHHhK..
..KhHHHHHHHHhK..
..KhhHHHHHHhhK..
...KhhhhhhhhK...
..KSKUUUUUUKSK..
..KSKUUUUUUKSK..
...KKUUUUUUKK...
...KPPPKKPPPK...
...KKKK..KKKK...
"""
_BOMBER_LEFT = """
.....pPPp.......
......pp........
....KKKKKKKK....
...KHHHHHHHHK...
..KHHHHHHHWHhK..
..KHHHHHHHHHhK..
..KKKKKKKHHHhK..
..KSKSSSKHHHhK..
..KSKSSSKHHHhK..
..KSSSSSKHHhhK..
...KKKKKKhhhK...
...KSKUUUUUK....
...KSKUUPUUK....
....KUUUUUUK....
...KPPPPKPPK....
...KKKKK.KKK....
"""
_PILLAR = """
LLLLLLLLLLLLLLMD
LLLLLLLLLLLLLLmD
LLMMMMMMMMMMMMmD
LLMMMMMMMMMMMMmD
LLMMMMMMMMMMMMmD
LLMMMMMMMMMMMMmD
LLMMMMMMMMMMMMmD
LLMMMMMMMMMMMMmD
LLMMMMMMMMMMMMmD
LLMMMMMMMMMMMMmD
LLMMMMMMMMMMMMmD
LLMMMMMMMMMMMMmD
LmmmmmmmmmmmmmmD
DDDDDDDDDDDDDDDD
DDDDDDDDDDDDDDDE
EEEEEEEEEEEEEEEE
"""
_BRICK_COURSE_A = "LLLLLLLELLLLLLLE\nMMMMMMMEMMMMMMME\nmmmmmmmEmmmmmmmE\nEEEEEEEEEEEEEEEE"
_BRICK_COURSE_B = "LLLELLLLLLLELLLL\nMMMEMMMMMMMEMMMM\nmmmEmmmmmmmEmmmm\nEEEEEEEEEEEEEEEE"
_BRICK = "\n".join([_BRICK_COURSE_A, _BRICK_COURSE_B] * 2)


def _sprite(art: str, pal: dict) -> np.ndarray:
    """(16, 16, 4) RGBA from a 16x16 character map; '.' is transparent."""
    rows = art.strip().splitlines()
    if len(rows) != TILE or any(len(r) != TILE for r in rows):
        raise ValueError("sprite maps must be 16 rows of 16 characters")
    out = np.zeros((TILE, TILE, 4), dtype=np.uint8)
    for y, row in enumerate(rows):
        for x, ch in enumerate(row):
            if ch != ".":
                out[y, x] = (*pal[ch], 255)
    return out


# Ground codes.
FLOOR, FLOOR_SHADOW, PILLAR, WALL, BRICK = range(5)


@lru_cache(maxsize=1)
def ground_atlas() -> np.ndarray:
    floor = _sprite("\n".join(["G" * TILE] * TILE), PAL)
    shadow = floor.copy()
    shadow[:4, :, :3] = PAL["g"]
    pillar = _sprite(_PILLAR, PAL)
    wall = pillar.copy()
    wall[:, :2, :3] = PAL["m"]
    brick = _sprite(_BRICK, PAL)
    atlas = np.stack([floor, shadow, pillar, wall, brick])[..., :3]
    atlas.setflags(write=False)
    return atlas


_yy, _xx = np.mgrid[0:TILE, 0:TILE] + 0.5


def _disk(cy: float, cx: float, r: float) -> np.ndarray:
    return (_yy - cy) ** 2 + (_xx - cx) ** 2 <= r * r


def _bomb_sprite(radius: float, fuse_len: int, spark: int, tint: float) -> np.ndarray:
    """Navy bomb with a highlight, a fuse of fuse_len pixels and a flickering spark."""
    out = np.zeros((TILE, TILE, 4), dtype=np.uint8)
    cy, cx = 9.0, 8.0
    body = np.array([40, 48, 88]) * (1 - tint) + np.array([200, 30, 20]) * tint
    shade = _disk(cy + 1.5, cx + 1.5, radius - 2.5) & ~_disk(cy - 2, cx - 2, 2.5)
    out[_disk(cy, cx, radius)] = (*PAL["K"], 255)
    out[_disk(cy, cx, radius - 1)] = (*body.astype(int), 255)
    out[shade] = (*(body * 0.6).astype(int), 255)
    out[_disk(cy - 2.5, cx - 2.5, 1.6)] = (120, 140, 200, 255)
    out[int(cy - 3), int(cx - 3)] = (*PAL["W"], 255)
    fuse = [(3, 10), (2, 11), (1, 11), (1, 12), (0, 13)][:fuse_len]
    for y, x in fuse:
        out[y, x] = (150, 110, 60, 255)
    if fuse:
        y, x = fuse[-1]
        if spark == 0:  # bright cross with a white center
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                yy, xx = y + dy, x + dx
                if 0 <= yy < TILE and 0 <= xx < TILE:
                    out[yy, xx] = (*FLAME["Y"], 255)
            out[y, x] = (*FLAME["W"], 255)
        else:
            out[y, x] = (*FLAME["R"], 255)
    return out


def _seg_dist(ay: float, ax: float, by: float, bx: float) -> np.ndarray:
    """Distance of each pixel center to the segment a-b."""
    vy, vx = by - ay, bx - ax
    t = np.clip(((_yy - ay) * vy + (_xx - ax) * vx) / max(vy * vy + vx * vx, 1e-9), 0, 1)
    return np.hypot(_yy - (ay + t * vy), _xx - (ax + t * vx))


def _flame_sprite(conn: int, strength: float, phase: int) -> np.ndarray:
    """Flame piece. conn has bit k set when the neighbor in DIRECTIONS[k] burns too."""
    c = TILE / 2
    d = np.hypot(_yy - c, _xx - c)
    for k, (dr, dc) in enumerate(DIRECTIONS):
        if conn >> k & 1:
            d = np.minimum(d, _seg_dist(c, c, c + dr * (c + 4), c + dc * (c + 4)))
    jag = ((_yy.astype(int) * 7 + _xx.astype(int) * 13 + phase * 5) % 5 - 2) * 0.45
    edge = d + jag
    out = np.zeros((TILE, TILE, 4), dtype=np.uint8)
    for limit, key in ((7.4, "r"), (6.7, "R"), (5.8, "O"), (4.4, "Y"), (2.3, "W")):
        out[(edge if key in "rRO" else d) < limit * strength] = (*FLAME[key], 255)
    return out


def _item_sprite(kind: int) -> np.ndarray:
    """Power-up panel: blue with a bomb (more ammo) or red with a flame (more range)."""
    bg = (41, 82, 214) if kind == 1 else (230, 40, 0)
    out = np.zeros((TILE, TILE, 4), dtype=np.uint8)
    out[1:15, 1:15] = (*PAL["K"], 255)
    out[2:14, 2:14] = (*bg, 255)
    out[2, 2:14] = out[2:14, 2] = (*np.minimum(np.array(bg) + 70, 255), 255)
    icon = _bomb_sprite(4.2, 2, 0, 0.0) if kind == 1 else _flame_sprite(0, 0.62, 0)
    if kind == 1:
        icon = np.roll(icon, (-1, 0), axis=(0, 1))
    mask = icon[..., 3] > 0
    out[mask] = icon[mask]
    return out


def _bomber_sprites(agent: int) -> list[np.ndarray]:
    """Sprites for facing UP, DOWN, LEFT, RIGHT (action order)."""
    helmet, shade, suit = BOMBERS[agent]
    pal = {**PAL, "H": helmet, "h": shade, "U": suit}
    left = _sprite(_BOMBER_LEFT, pal)
    return [_sprite(_BOMBER_UP, pal), _sprite(_BOMBER_DOWN, pal), left, left[:, ::-1]]


_FUSE_STEPS = 5  # number of fuse lengths, 1 to 5


@lru_cache(maxsize=4)
def layer_atlases(bomb_life: int) -> dict[str, np.ndarray]:
    """RGBA atlases; index 0 of each is an empty sprite."""
    empty = np.zeros((1, TILE, TILE, 4), dtype=np.uint8)
    items = np.stack([_item_sprite(1), _item_sprite(2)])
    flames = np.stack(
        [_flame_sprite(conn, s, ph) for s in (0.72, 1.0) for ph in (0, 1) for conn in range(16)]
    )
    # The fuse shortens and the bomb reddens as time runs out. bomb_sprite_index never draws
    # life 0 (a fixed fuse); it keeps the indices of the other looks.
    bombs = []
    for life in range(bomb_life + 1):
        fuse_len = 3 if life == 0 else 1 + (life * (_FUSE_STEPS - 1)) // bomb_life
        tint = 0.0 if life == 0 else (1 - life / bomb_life) * 0.8
        for pulse in (0, 1):
            for spark in (0, 1):
                bombs.append(_bomb_sprite(6.5 + 0.5 * pulse, fuse_len, spark, tint))
    bombers = [s for a in range(NUM_AGENTS) for s in _bomber_sprites(a)]
    return {
        "item": np.concatenate([empty, items]),
        "flame": np.concatenate([empty, flames]),
        "bomb": np.concatenate([empty, np.stack(bombs)]),
        "agent": np.concatenate([empty, np.stack(bombers)]),
    }


HUD_ORANGE = (247, 130, 0)
_DIGITS = {
    "0": "111101101101111", "1": "010110010010111", "2": "111001111100111",
    "3": "111001111001111", "4": "101101111001001", "5": "111100111001111",
    "6": "111100111101111", "7": "111001001001001", "8": "111101111101111",
    "9": "111101111001111", ":": "000010000010000",
}  # fmt: skip


def _text(s: str, scale: int = 2) -> np.ndarray:
    """White-on-black text in a 3x5 pixel font, as an (h, w) bool mask."""
    glyphs = [np.array(list(_DIGITS[ch]), dtype=int).reshape(5, 3).astype(bool) for ch in s]
    gap = np.zeros((5, 1), dtype=bool)
    mask = np.concatenate([g for glyph in glyphs for g in (glyph, gap)][:-1], axis=1)
    return np.kron(mask, np.ones((scale, scale), dtype=bool))


@lru_cache(maxsize=4)
def clock_atlas(max_seconds: int) -> np.ndarray:
    """(seconds + 1, 14, 36, 3): a black box with the time left as m:ss."""
    out = np.zeros((max_seconds + 1, 14, 36, 3), dtype=np.uint8)
    for sec in range(max_seconds + 1):
        mask = _text(f"{sec // 60}:{sec % 60:02d}")
        h, w = mask.shape
        y, x = (14 - h) // 2, (36 - w) // 2
        out[sec, y : y + h, x : x + w][mask] = PAL["W"]
    return out


@lru_cache(maxsize=1)
def head_atlas() -> np.ndarray:
    """(A, 2, 16, 16, 3): each bomber's head icon on orange, alive and dead (greyed)."""
    out = np.empty((NUM_AGENTS, 2, TILE, TILE, 3), dtype=np.uint8)
    for a in range(NUM_AGENTS):
        head = np.zeros((TILE, TILE, 4), dtype=np.uint8)
        head[3:, :] = _bomber_sprites(a)[1][:13]
        head[14:] = 0
        icon = np.where(head[..., 3:] > 0, head[..., :3], HUD_ORANGE)
        grey = icon.mean(-1, keepdims=True).astype(np.uint8)
        dead = np.where(head[..., 3:] > 0, grey // 2 + 60, HUD_ORANGE)
        out[a, 0], out[a, 1] = icon, dead
    return out


def _over(img: np.ndarray, layer: np.ndarray) -> np.ndarray:
    return np.where(layer[..., 3:] > 0, layer[..., :3], img)


LAYERS = ("ground", "item", "flame", "bomb", "agent")  # drawing order, bottom to top


def compose(ground, item, flame, bomb, agent, bomb_life: int) -> np.ndarray:
    """(..., 16, 16, 3) cell pictures from layer indices of any matching shape."""
    atl = layer_atlases(bomb_life)
    img = ground_atlas()[ground]
    for name, idx in zip(LAYERS[1:], (item, flame, bomb, agent), strict=True):
        img = _over(img, atl[name][idx])
    return img


assert (UP, DOWN, LEFT, RIGHT) == (1, 2, 3, 4)  # facing - UP indexes _bomber_sprites
