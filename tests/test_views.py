import numpy as np

import fuse_core
from bomberwm.env.config import UP
from bomberwm.env.sprites import TILE, head_atlas, layer_atlases
from bomberwm.env.views import HEAD_X, VIEW, GameConfig, frame_grid, render_views


def first_frame(seed: int) -> dict:
    games = fuse_core.play(1, seed)
    f = fuse_core.replay(int(games["seeds"][0]), games["actions"])
    return {n: v[:1] for n, v in f.items()}  # the start: all alive, no bombs or fire


def test_each_bomber_is_drawn_at_the_centre_of_its_own_view():
    fr = first_frame(11)
    views = render_views(fr, GameConfig())
    assert views.shape == (1, 4, TILE + VIEW, VIEW, 3)
    sprites = layer_atlases(10)["agent"]
    for i in range(4):
        sprite = sprites[1 + i * 4 + int(fr["facing"][0, i]) - UP]
        top = TILE + VIEW // 2 - TILE // 2
        cut = views[0, i, top : top + TILE, VIEW // 2 - TILE // 2 : VIEW // 2 + TILE // 2]
        opaque = sprite[..., 3] > 0
        assert (cut[opaque] == sprite[..., :3][opaque]).all()
    # Seat 0 starts in the top-left corner: the view's top-left is outside the arena, black.
    assert (views[0, 0, TILE : TILE + 32, :32] == 0).all()


def test_the_frame_puts_the_views_in_seat_order():
    views = np.arange(4)[None, :, None, None, None] * np.ones((1, 4, 2, 3, 3), np.uint8)
    grid = frame_grid(views)
    assert grid.shape == (1, 4, 6, 3)
    assert grid[0, 0, 0, 0] == 0 and grid[0, 0, 3, 0] == 1
    assert grid[0, 2, 0, 0] == 2 and grid[0, 2, 3, 0] == 3


def test_a_dead_bomber_is_not_drawn_and_its_head_turns_grey():
    fr = first_frame(11)
    fr["alive"] = fr["alive"].copy()
    fr["alive"][0, 0] = False
    view = render_views(fr, GameConfig())[0, 0]
    sprite = layer_atlases(10)["agent"][1 + int(fr["facing"][0, 0]) - UP]
    top, left = TILE + VIEW // 2 - TILE // 2, VIEW // 2 - TILE // 2
    cut = view[top : top + TILE, left : left + TILE]
    opaque = sprite[..., 3] > 0
    assert not (cut[opaque] == sprite[..., :3][opaque]).all()
    assert (view[:TILE, HEAD_X[0] : HEAD_X[0] + TILE] == head_atlas()[0, 1]).all()
