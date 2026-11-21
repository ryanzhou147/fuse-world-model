"""Demo videos for the project site: bot games in LiveGame with a play model. A game stops when
the model first loses a bomber (alive in the true game, unfound by track for more than HUD_MISS
ticks), when it ends, or at --steps. A clip ends CUT steps before the loss, so a fading bomber
is not shown. Per game, in outputs/demo/ (20 frames per second, 2 per latent, each pixel
SCALE x SCALE so H.264 colour does not blur 1-pixel edges):
  g{seed}_views.mp4       the model's 4 views, as on the play page
  g{seed}_views_true.mp4  the model's views left, the true views right
  g{seed}_arena_true.mp4  the model's whole arena left, the true arena right
and games.json: per game the seed, the clip's steps, and the step of the first loss (or null).

Run: uv run python tools/record_demo.py CKPT [--games 24] [--steps 600]
"""

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from bomberwm.wm.model import load
from bomberwm.wm.play import BOT, HUD_MISS, LiveGame

CUT = 3  # steps (0.3 s) cut before a loss
SCALE = 4
FPS = 20
GAP, LINE = 16, 4  # grey pixels between the model and the true image, and between views
GREY = 48
OUT = Path("outputs/demo")
# H.264 for browsers; the colour tags name the BT.601 matrix that ffmpeg converts RGB with,
# else Chrome decodes with BT.709 and shifts the colours
ENCODE = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "slow",
          "-colorspace", "smpte170m", "-color_primaries", "bt709", "-color_trc", "bt709",
          "-color_range", "tv", "-movflags", "+faststart", "-an"]  # fmt: skip


def beside(left: np.ndarray, right: np.ndarray, gap: int = GAP) -> np.ndarray:
    """(F, H, W, 3) frames -> (F, H, 2W + gap, 3), with a grey line between them."""
    line = np.full((*left.shape[:2], gap, 3), GREY, np.uint8)
    return np.concatenate([left, line, right], 2)


def grid(views: np.ndarray) -> np.ndarray:
    """(F, 4, H, W, 3) views -> (F, 2H + LINE, 2W + LINE, 3): 0 1 on top, 2 3 below, as
    frame_grid, with grey lines so that the HUD bars of two views do not join."""
    top, low = beside(views[:, 0], views[:, 1], LINE), beside(views[:, 2], views[:, 3], LINE)
    line = np.full((len(top), LINE, top.shape[2], 3), GREY, np.uint8)
    return np.concatenate([top, line, low], 1)


def write(path: Path, frames: np.ndarray) -> None:
    """(F, H, W, 3) uint8 -> an H.264 MP4 that browsers play."""
    f, h, w, _ = frames.shape
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-",
           "-vf", f"scale={w * SCALE}:{h * SCALE}:flags=neighbor", *ENCODE, str(path)]  # fmt: skip
    subprocess.run(cmd, input=frames.tobytes(), check=True)


def play(s, steps: int) -> tuple[dict, int | None]:
    """One bot game until the first loss, its end, or `steps`: its frames per kind, and the step
    of the first loss."""
    rec = {"views": [], "views_true": [], "arena_true": []}
    for k in range(steps):
        if s.done:
            break
        fake, true = s.step([BOT] * 4)
        live = s._true_latent()["alive"][-1]
        if (live & (s.misses[0] > HUD_MISS).cpu().numpy()).any():
            return rec, k
        views = grid(fake)
        rec["views"].append(views)
        rec["views_true"].append(beside(views, grid(true)))
        rec["arena_true"].append(beside(*s.boards))
    return rec, None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("--games", type=int, default=24)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--seed", type=int, default=1, help="games use seeds seed to seed + games - 1")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, state = load(args.ckpt, dev)
    window = int(state["args"]["clip"])
    del state
    OUT.mkdir(parents=True, exist_ok=True)
    games, tic = [], time.time()
    for seed in range(args.seed, args.seed + args.games):
        rec, lost = play(LiveGame(model, window, 2, seed, dev), args.steps)
        keep = len(rec["views"]) - (CUT if lost is not None else 0)
        if keep > 0:
            for kind, frames in rec.items():
                write(OUT / f"g{seed}_{kind}.mp4", np.concatenate(frames[:keep]))
        games.append({"seed": seed, "steps": max(keep, 0), "lost_at": lost})
        print(f"seed {seed}: {max(keep, 0)} steps, lost at {lost}, {time.time() - tic:.0f} s")
    (OUT / "games.json").write_text(json.dumps({"ckpt": str(args.ckpt), "games": games}))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
