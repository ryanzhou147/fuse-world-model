"""The in-browser demo (site/play) against LiveGame: site/play/game.js with fuse_web.wasm and a
model that draws the true arena gives the same actions (bots and corner help), views, model
context (fog and memory), tracked bombers, misses and buried seats. Skips without node or the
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


class TrueArena:  # tests/test_wm_play.py's TrueArena with a memory: it keeps the context it got
    cfg = WMConfig(memory=48)

    def __init__(self):
        self.session, self.ctx = None, None

    def __call__(self, x, t, actions):
        frames = unpatchify_views(x[:, :-1], self.cfg)[0, :, :, 0]
        self.ctx = ((frames + 1) * 127.5).round().clamp(0, 255).byte().numpy()
        s = self.session
        arena = s.draw.arena(s._true_latent())  # (F, S, S, 3)
        if HIDE[0] <= len(s.actions) < HIDE[1]:
            for f, (bx, by) in enumerate(s._true_latent()["pos"][:, HIDDEN] // 4):
                arena[f, max(0, by - 8) : by + 8, max(0, bx - 8) : bx + 8] = 0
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
           "resync": RESYNC, "hide": HIDE, "hidden": HIDDEN}  # fmt: skip
    run = subprocess.run(["node", str(ROOT / "tests/web_check.mjs")], input=json.dumps(job),
                         capture_output=True, text=True, check=True)  # fmt: skip
    js = [json.loads(line) for line in run.stdout.splitlines()]

    model = TrueArena()
    s = model.session = LiveGame(model, 20, 1, seed, "cpu")
    k = 0
    for k, held in enumerate(keys):
        if s.done:
            break
        if k == RESYNC:
            s.resync()
        views, _ = s.step([BOMB if held == "bomb" else s.steer(0, held), BOT, BOT, BOT])
        s.bury_lost()
        want = {
            "act": s.actions[-1].tolist(),
            "views": hashlib.sha1(views.tobytes()).hexdigest(),
            "ctx": hashlib.sha1(model.ctx.tobytes()).hexdigest(),
            "bombers": s.bombers[0].tolist(),
            "misses": s.misses[0].tolist(),
            "gone": s.gone.tolist(),
            "lost": s.lost().tolist(),
        }
        assert js[k] == want, f"step {k}"
    assert len(js) == k + 1 and k > RESYNC
    assert any(m > 0 for m in js[-1]["misses"])  # a bomber died: its seat was searched for
    assert any(line["gone"][HIDDEN] for line in js[:RESYNC])  # lost, then buried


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
