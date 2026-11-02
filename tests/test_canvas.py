import torch

import fuse_core
from bomberwm.data.frames import ViewRenderer
from bomberwm.env.sprites import TILE
from bomberwm.env.views import QPX, GameConfig
from bomberwm.wm.canvas import bomber_sprites, find_bombers, track


def test_find_bombers_tracks_each_alive_bomber_to_its_pixel():
    games = fuse_core.play(3, 11)
    draw, sprites = ViewRenderer(GameConfig(), device="cpu"), bomber_sprites("cpu")
    alive = exact = found_wrong = dead_found = 0
    for k in range(3):
        acts = games["actions"][games["offsets"][k] : games["offsets"][k + 1]]
        f = fuse_core.replay(int(games["seeds"][k]), acts)
        fr = {n: v[::2][:40] for n, v in f.items()}  # 2 ticks apart: up to 8 px, as in a latent
        fr["alive"][:, k] = False  # one seat is dead in each game: no sprite to find
        px = torch.as_tensor(fr["pos"]).long() // QPX
        new, found = find_bombers(draw.arena(fr)[1:], px[:-1], sprites)
        live, hit = torch.as_tensor(fr["alive"][1:]), (new == px[1:]).all(-1)
        alive, exact = alive + int(live.sum()), exact + int((live & hit).sum())
        found_wrong += int((live & found & ~hit).sum())
        dead_found += int((~live & found).sum())
        assert torch.equal(new[~found], px[:-1][~found])  # a seat not found keeps its last place
    assert found_wrong == 0 and dead_found == 0
    assert exact >= 0.97 * alive and alive > 200


def test_track_follows_a_bomber_hidden_behind_another_and_a_long_game():
    games = fuse_core.play(1, 13)
    draw, sprites = ViewRenderer(GameConfig(), device="cpu"), bomber_sprites("cpu")
    f = fuse_core.replay(int(games["seeds"][0]), games["actions"])
    fr = {n: v[:120].copy() for n, v in f.items()}
    fr["pos"][:, 0] = fr["pos"][:, 1]  # seat 0 walks on top of seat 1: it is drawn behind it
    fr["facing"][:, 0] = fr["facing"][:, 1]
    fr["alive"][:, 2] = False  # dead from the start, where seat 3 walks at tick 60
    fr["pos"][:, 2] = fr["pos"][60, 3]
    px = torch.as_tensor(fr["pos"]).long() // QPX
    assert (px[:, 1] - px[0, 1]).abs().max() > 2 * TILE  # far beyond the search of 8 px
    arenas = draw.arena(fr)[None, 1:]
    got = track(arenas, px[None, 0], sprites)[0][0]
    parts, at, misses = [], px[None, 0], None  # in 2-tick parts, as a rollout tracks
    for lo in range(0, arenas.shape[1], 2):
        part, misses = track(arenas[:, lo : lo + 2], at, sprites, misses)
        parts.append(part)
        at = part[:, -1]
    assert torch.equal(torch.cat(parts, 1)[0], got)
    assert (got[:, 2] == px[0, 2]).all()  # the dead seat does not ride on seat 3
    live = torch.as_tensor(fr["alive"][1:])
    err = (got - px[1:]).abs().amax(-1)
    assert torch.equal(got[:, 0], got[:, 1])  # the hidden seat moves with the one in front
    assert int(err[live].max()) <= 12 and float((err[live] == 0).float().mean()) >= 0.98


def test_last_seen_keeps_each_pixel_at_its_last_sight_and_fog_elsewhere():
    from bomberwm.wm.canvas import last_seen

    frames = torch.zeros((1, 3, 2, 2, 3), dtype=torch.uint8)
    frames[0, 0, 0, 0] = 5
    frames[0, 1, 1, 1, 0] = 7  # one channel off fog is a sight
    frames[0, 2, 0, 0] = 9
    out = last_seen(frames, 0)
    assert out[0, :, 0, 0, 0].tolist() == [5, 5, 9]
    assert out[0, :, 1, 1, 0].tolist() == [0, 7, 7]
    assert (out[0, :, 0, 1] == 0).all()  # never seen: fog
