import numpy as np
import torch

import fuse_core
from bomberwm.data.frames import ViewRenderer, crop_views, in_view
from bomberwm.env.sprites import TILE
from bomberwm.env.views import QPX, VIEW, GameConfig, draw_arena, render_views


def test_gpu_views_equal_the_numpy_views_exactly():
    # conftest hides CUDA, so this runs the torch code on the CPU.
    games = fuse_core.play(4, 23)
    draw = ViewRenderer(GameConfig(), device="cpu")
    seen = {"bombs": 0, "fire": 0, "dead": 0}
    for k in range(4):
        acts = games["actions"][games["offsets"][k] : games["offsets"][k + 1]]
        f = fuse_core.replay(int(games["seeds"][k]), acts)
        fr = {n: v[::5] for n, v in f.items()}
        assert len(np.unique(fr["tick"] % 4)) == 4  # every animation phase
        seen["bombs"] += int(fr["bmask"].sum())
        seen["fire"] += int((fr["flame_life"] > 0).sum())
        seen["dead"] += int((~fr["alive"]).sum())
        assert np.array_equal(draw(fr).numpy(), render_views(fr, GameConfig()))
    assert min(seen.values()) > 0, seen  # the frames hold every sprite kind


def test_sprites_past_the_arena_edge_are_clipped_as_in_numpy():
    # Real play never reaches the edge, so place the sprites there by hand.
    games = fuse_core.play(1, 3)
    fr = {
        n: v[:1].copy()
        for n, v in fuse_core.replay(int(games["seeds"][0]), games["actions"]).items()
    }
    far = 271 * 4
    fr["bmask"][0, :3] = True
    fr["bx"][0, :3], fr["by"][0, :3] = [0, far, 0], [0, far, far]
    fr["pos"][0] = [[16, 16], [far, 16], [far, far], [1072, 1072]]
    got = ViewRenderer(GameConfig(), device="cpu")(fr).numpy()
    assert np.array_equal(got, render_views(fr, GameConfig()))


def test_the_views_are_crops_of_one_arena():
    games = fuse_core.play(2, 31)
    draw = ViewRenderer(GameConfig(), device="cpu")
    for k in range(2):
        acts = games["actions"][games["offsets"][k] : games["offsets"][k + 1]]
        fr = {n: v[::7] for n, v in fuse_core.replay(int(games["seeds"][k]), acts).items()}
        arena = draw.arena(fr)
        assert np.array_equal(arena.numpy(), draw_arena(fr, GameConfig()))
        px = torch.as_tensor(fr["pos"]) // QPX
        assert torch.equal(crop_views(arena, px), draw(fr)[:, :, TILE:])


def test_in_view_keeps_the_union_of_the_four_windows():
    games = fuse_core.play(1, 7)
    draw = ViewRenderer(GameConfig(), device="cpu")
    fr = {n: v[::40] for n, v in fuse_core.replay(int(games["seeds"][0]), games["actions"]).items()}
    arena = draw.arena(fr)
    px = torch.as_tensor(fr["pos"]) // QPX
    seen = in_view(px, arena.shape[1])
    assert torch.equal(crop_views(arena * seen[..., None], px), crop_views(arena, px))
    paint = np.zeros(seen.shape, bool)
    for b, i in np.ndindex(px.shape[:2]):
        x, y = px[b, i].tolist()
        paint[b, max(y - VIEW // 2, 0) : y + VIEW // 2, max(x - VIEW // 2, 0) : x + VIEW // 2] = (
            True
        )
    assert np.array_equal(seen.numpy(), paint) and 0 < paint.mean() < 1
