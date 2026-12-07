"""The in-browser demo (site/play) against LiveGame: site/play/game.js with fuse_web.wasm and a
model that draws the true arena gives the same actions (bots and corner help), views, model
context (fog and memory), tracked bombers, misses and lost seats. Skips without node or the
wasm32 Rust target."""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from bomberwm.env.config import BOMB, DOWN, LEFT, RIGHT, UP
from bomberwm.env.views import GameConfig
from bomberwm.wm.model import WMConfig, WorldModel, patchify_views, unpatchify_views
from bomberwm.wm.play import BOT, LiveGame
from bomberwm.wm.rollout import next_frame

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import export_web  # noqa: E402

TARGET = "wasm32-unknown-unknown"
RESYNC = 70  # the step before which both start again from the true game
HIDE, HIDDEN = (30, 50), 2  # steps in which the model "loses" bot 2: its sprite is not drawn
FLAKY = (55, 60)  # steps in which the first draw loses bot 3 and the second does not
TIE = (60, 65)  # steps in which the first draw loses bot 3 and the second bot 2: the first stays
COVER, COVERED = (90, 110), 1  # steps in which the true arena too does not show bot 1
WORN, WEAR = (112, 118), 72  # steps in which the model draws bot 3 WEAR levels brighter


def blank(arena, px) -> None:
    """A black tile over each frame's px (F, 2) in arena (F, S, S, 3)."""
    for f, (bx, by) in enumerate(px):
        arena[f, max(0, by - 8) : by + 8, max(0, bx - 8) : bx + 8] = 0


class TrueArena:  # tests/test_wm_play.py's TrueArena with a memory: it keeps the context it got
    cfg = WMConfig(memory=48)

    def __init__(self):
        self.session, self.ctx, self.step, self.draws = None, None, 0, 0

    def __call__(self, x, t, actions):  # 1 denoising step: 1 call a draw
        frames = unpatchify_views(x[:, :-1], self.cfg)[0, :, :, 0]
        self.ctx = ((frames + 1) * 127.5).round().clamp(0, 255).byte().numpy()
        s, n = self.session, len(self.session.actions)
        self.draws, self.step = (self.draws + 1 if n == self.step else 1), n
        hide = [HIDDEN] if HIDE[0] <= n < HIDE[1] else []
        last = [3] if FLAKY[0] <= n < FLAKY[1] and self.draws == 1 else []  # last frame only:
        last += [3 if self.draws == 1 else 2] if TIE[0] <= n < TIE[1] else []  # unfound, not lost
        arena, pos = s.draw.arena(s._true_latent()), s._true_latent()["pos"] // 4  # (F, S, S, 3)
        for seat in hide:
            blank(arena, pos[:, seat])
        if WORN[0] <= n < WORN[1]:  # worn: above MISS but within LOOSE of its sprite
            for f, (bx, by) in enumerate(pos[:, 3]):
                tile = arena[f, max(0, by - 8) : by + 8, max(0, bx - 8) : bx + 8]
                tile[:] = (tile.int() + WEAR).clamp(max=255).byte()
        for seat in last:
            blank(arena[-1:], pos[-1:, seat])
        arena = arena[None, None, :, None].float() / 127.5 - 1
        out = x.clone()
        out[:, -1] = patchify_views(arena, 16)[:, 0]
        return out


def wasm() -> Path:
    if not shutil.which("node") or not shutil.which("rustup"):
        pytest.skip("needs node and rustup")
    targets = subprocess.run(["rustup", "target", "list", "--installed"], capture_output=True,
                             text=True).stdout  # fmt: skip
    if TARGET not in targets:
        pytest.skip(f"needs the {TARGET} Rust target")
    subprocess.run(["cargo", "build", "-q", "--release", "--target", TARGET], cwd=ROOT / "fuse_web",
                   check=True)  # fmt: skip
    return ROOT / "fuse_web/target" / TARGET / "release/fuse_web.wasm"


def plan(steps: int) -> list:
    """Held move keys (newest last) or "bomb" for the person at seat 0, step by step: random
    keys held for 1 to 6 steps, so that turns come off the lanes and need corner help."""
    rng = np.random.default_rng(0)
    moves = [[RIGHT], [DOWN], [LEFT], [UP], [DOWN, RIGHT], [UP, LEFT], [RIGHT, UP], [], "bomb"]
    out = []
    while len(out) < steps:
        out += [moves[rng.integers(len(moves))]] * int(rng.integers(1, 7))
    return out[:steps]


def test_the_browser_game_plays_as_live_game(tmp_path):
    cfg = GameConfig()
    game = {"max_ticks": cfg.max_ticks, "ticks_per_second": cfg.ticks_per_second}
    meta = {"window": 20, "memory": 48, "atlas": export_web.atlases(tmp_path / "atlas.bin"),
            "game": game}  # fmt: skip
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    seed, keys = 9, plan(160)
    job = {"wasm": str(wasm()), "atlas": str(tmp_path / "atlas.bin"),
           "meta": str(tmp_path / "meta.json"), "seed": seed, "plan": keys,
           "resync": RESYNC, "hide": HIDE, "hidden": HIDDEN, "flaky": FLAKY, "tie": TIE,
           "cover": COVER, "covered": COVERED, "worn": WORN, "wear": WEAR}  # fmt: skip
    run = subprocess.run(["node", str(ROOT / "tests/web_check.mjs")], input=json.dumps(job),
                         capture_output=True, text=True, check=True)  # fmt: skip
    js = [json.loads(line) for line in run.stdout.splitlines()]

    model = TrueArena()
    s = model.session = LiveGame(model, 20, 1, seed, "cpu")
    draw = s.draw.arena

    def covered(fr):  # the true arena, without bot COVERED in the COVER steps
        arena = draw(fr)
        if COVER[0] <= len(s.actions) < COVER[1]:
            blank(arena, fr["pos"][:, COVERED] // 4)
        return arena

    s.draw.arena = covered
    k, uncovered, redrawn = 0, 0, {"flaky": 0, "tie": 0, "worn": 0}
    for k, held in enumerate(keys):
        if s.done:
            break
        if k == RESYNC:
            s.resync()
        gone = s.lost()[HIDDEN]  # lost before this step: no redraw for it
        views, _ = s.step([BOMB if held == "bomb" else s.steer(0, held), BOT, BOT, BOT])
        want = {
            "act": s.actions[-1].tolist(),
            "views": hashlib.sha1(views.tobytes()).hexdigest(),
            "ctx": hashlib.sha1(model.ctx.tobytes()).hexdigest(),
            "bombers": s.bombers[0].tolist(),
            "misses": s.misses[0].tolist(),
            "lost": s.lost().tolist(),
            "draws": model.draws,
        }
        assert js[k] == want, f"step {k}"
        n, alive, misses = len(s.actions), s.alive(), s.misses[0]
        assert not (gone and HIDE[0] <= n < HIDE[1]) or model.draws == 1
        if FLAKY[0] <= n < FLAKY[1] and alive[3]:  # the clean second draw is kept
            assert model.draws == 2 and misses[3] == 0
            redrawn["flaky"] += 1
        if TIE[0] <= n < TIE[1] and alive[2] and alive[3]:  # a tie keeps the first draw
            assert model.draws == 2 and misses[3] > 0 and misses[2] == 0
            redrawn["tie"] += 1
        if COVER[0] < n < COVER[1] and alive[COVERED]:  # unfound, but the true arena hides it too
            assert misses[COVERED] == 0 and model.draws == 1  # no redraw for it
            uncovered += 1
        if WORN[0] < n < WORN[1] and alive[3]:  # worn but at its true place: found, no redraw
            assert misses[3] == 0 and model.draws == 1
            redrawn["worn"] += 1
    assert len(js) == k + 1 and k > RESYNC and uncovered > 10 and min(redrawn.values()) >= 4
    assert any(m > 0 for m in js[-1]["misses"])  # a bomber died: its seat was searched for
    assert any(line["lost"][HIDDEN] for line in js[:RESYNC])  # the hidden bot was lost


def test_the_exported_graph_makes_the_next_frame_as_rollout(tmp_path):
    """tools/export_web.py's graph against rollout.next_frame: same weights (fp16 as in the
    graph), context and noise; every shown pixel is a sprite colour."""
    ort = pytest.importorskip("onnxruntime")
    model = WorldModel(WMConfig(dim=64, depth=1, heads=2, grad_ckpt=False)).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.05, generator=torch.Generator().manual_seed(p.numel()))
            if p.numel() >= export_web.MIN_HALF:
                p.copy_(p.half().float())
    export_web.export(model, 5, tmp_path / "m.onnx")
    gen, c = torch.Generator().manual_seed(1), 1  # a game starts at C = 1; the export used 3
    ctx = torch.randint(0, 256, (c, 2, 272, 272, 3), dtype=torch.uint8, generator=gen)
    into = torch.randint(0, 7, (c + 1, 4), generator=gen)
    noise = torch.randn((1, 1, 289, 1536), generator=torch.Generator().manual_seed(2))
    x = patchify_views(ctx[None, :, :, None].float() / 127.5 - 1, 16)
    with torch.no_grad():
        want = next_frame(model, x, into[None], 2, torch.Generator().manual_seed(2))
    want = ((unpatchify_views(want, model.cfg)[0, 0, :, 0] + 1) * 127.5).round().clamp(0, 255)
    sess = ort.InferenceSession(str(tmp_path / "m.onnx"), providers=["CPUExecutionProvider"])
    frames, shown = sess.run(None, {"ctx": ctx.numpy(), "into": into.numpy(),
                                    "noise": noise.numpy()})  # fmt: skip
    assert np.abs(frames.astype(int) - want.numpy().astype(int)).max() <= 1
    pal, f = export_web.palette().astype(int), frames.reshape(-1, 3)[::16].astype(int)
    assert (pal[((f[:, None] - pal) ** 2).sum(-1).argmin(-1)] == shown.reshape(-1, 3)[::16]).all()
