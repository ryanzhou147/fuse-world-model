"""Pick the demo clips for the site from tools/record_demo.py videos (outputs/demo/). The model's
views must look right. A frame has a flaw when, in some view:
- the model's view and the true view differ by more than FLAME_PX flame pixels: a flame that the
  game does not have, or a real flame that the model does not draw (a camera a few pixels off
  does not change the count);
- the seat's own bomber, at the centre of its view, has a sprite error (as canvas.find_bombers)
  above SPRITE while the true view has the bomber: a faded or noisy bomber.
Each game's clip is its longest stretch of frames with no flaw, MARGIN frames clear of a flaw on
each side. The views_true video holds the model's views left and the true views right. The --keep
longest clips (or the --seeds games) of at least MIN_S are cut, all 3 videos at the same frames,
into outputs/demo/picked/ with clips.json. Look at them before they go out. Joined, their model
views are the site's sample (site/media/sample.mp4, with a first-frame JPG poster).

Run: uv run python tools/pick_demo.py [--keep 4] [--seeds 21 2 25 34]
"""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch
from record_demo import ENCODE, FPS, GAP, LINE, OUT, SCALE

from bomberwm.env.sprites import TILE
from bomberwm.wm.canvas import bomber_sprites

FLAME = np.array([[255, 251, 66], [255, 178, 0], [255, 89, 0], [198, 40, 0]])  # not in a bomber
FLAME_DIST = 40  # colour distance to a flame colour of a flame pixel
MARK, MARK_DIST = np.array([255, 110, 70]), 30  # item 2's marker (item 2 has flame colours too)
REACH = 4  # px searched each way for a sprite
FLAME_PX = 300  # flame pixels more or less in one view: 2 to 3 flame tiles (110 to 143 each)
# true views score at most 0.0003; at 0.016 to 0.019 a bomber that drops a bomb and turns is a
# blurred mess for 2 frames, and at 0.03 and more it is clearly faded
SPRITE = 0.012
DEAD = 0.005  # a true view whose centre scores more has no bomber: it died in the game
MARGIN = 10  # frames (0.5 s) between a clip and a flaw
MIN_S = 4.5
HUD, VIEW_H, VIEW_W = 16, 160, 144
SITE = Path("site/media")
PICKED = OUT / "picked"


def frames(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """The model and the true views of a views_true video: (F, 4, VIEW_H - HUD, VIEW_W, 3) each,
    the HUD bars left out (code draws them)."""
    w, h = (2 * (2 * VIEW_W + LINE) + GAP) * SCALE, (2 * VIEW_H + LINE) * SCALE
    cmd = ["ffmpeg", "-loglevel", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24"]
    mid = slice(SCALE // 2, None, SCALE)  # the centre pixel of each SCALE x SCALE block
    with subprocess.Popen([*cmd, "-"], stdout=subprocess.PIPE) as proc:  # a frame at a time
        v = np.stack([np.frombuffer(f, np.uint8).reshape(h, w, 3)[mid, mid].copy()
                      for f in iter(lambda: proc.stdout.read(h * w * 3), b"")])  # fmt: skip
    assert proc.returncode == 0, f"ffmpeg failed on {path}"
    half = 2 * VIEW_W + LINE

    def views(img):
        return np.stack([img[:, r + HUD : r + VIEW_H, c : c + VIEW_W]
                         for r in (0, VIEW_H + LINE) for c in (0, VIEW_W + LINE)], 1)  # fmt: skip

    return views(v[:, :, :half]), views(v[:, :, half + GAP :])


def flame_px(views: np.ndarray) -> np.ndarray:
    """(F, 4) flame-coloured pixels per view, less those within a tile of item 2's marker colour:
    item 2 is drawn in flame colours too (117 pixels, as much as a flame tile)."""
    v = views.astype(np.float32)
    flame = np.zeros(views.shape[:-1], bool)
    for c in FLAME:  # a loop keeps the memory at one (F, 4, H, W) array
        flame |= np.linalg.norm(v - c, axis=-1) < FLAME_DIST
    mark = torch.from_numpy(np.linalg.norm(v - MARK, axis=-1) < MARK_DIST).flatten(0, 1)
    pool = torch.nn.functional.max_pool2d(mark[:, None].float(), 2 * TILE - 1, 1, TILE - 1)
    item = pool[:, 0].bool().view(views.shape[:-1]).numpy()
    return (flame & ~item).reshape(views.shape[:2] + (-1,)).sum(-1)


def sprite_err(arena: np.ndarray, x: int, y: int, seat: int, sprites) -> float:
    """The best sprite error (as canvas.find_bombers) of the seat within REACH px of (x, y)."""
    rgb, mask = (t[seat].cpu().numpy() for t in sprites)  # (4, 16, 16, 3), (4, 16, 16, 1)
    pad = REACH + TILE
    img = np.pad(arena.astype(float) / 255, ((pad, pad), (pad, pad), (0, 0)))
    best = np.inf
    for dy in range(-REACH, REACH + 1):
        for dx in range(-REACH, REACH + 1):
            y0, x0 = y + dy - TILE // 2 + pad, x + dx - TILE // 2 + pad
            crop = img[y0 : y0 + TILE, x0 : x0 + TILE]
            e = (((crop - rgb) ** 2) * mask).sum((1, 2, 3)) / (mask.sum((1, 2, 3)) * 3)
            best = min(best, float(e.min()))
    return best


def centre_err(views: np.ndarray, sprites) -> np.ndarray:
    """(F, 4) sprite error of each seat's bomber at the centre of its own view."""
    c = VIEW_W // 2
    return np.array([[sprite_err(f[s], c, c, s, sprites) for s in range(4)] for f in views])


def flaws(path: Path, sprites) -> np.ndarray:
    """(F,) whether each frame has a flaw."""
    fake, true = frames(path)
    flame = np.abs(flame_px(fake) - flame_px(true)) > FLAME_PX
    true_err = centre_err(true, sprites)
    assert np.median(true_err) < DEAD / 10, f"{path}: true bombers not at the view centres"
    faded = (centre_err(fake, sprites) > SPRITE) & (true_err <= DEAD)
    return (flame | faded).any(1)


def best_stretch(bad: np.ndarray) -> tuple[int, int]:
    """The first frame and the length of the longest run with no flaw within MARGIN frames."""
    near = np.convolve(bad, np.ones(2 * MARGIN + 1), "same") > 0
    good = np.concatenate([[False], ~near, [False]])
    edges = np.flatnonzero(np.diff(good.astype(int)))  # run starts and ends, in pairs
    if not len(edges):
        return 0, 0
    starts, ends = edges[::2], edges[1::2]
    k = int(np.argmax(ends - starts))
    return int(starts[k]), int(ends[k] - starts[k])


def check() -> None:
    """Self-check of best_stretch on made-up flaws."""
    bad = np.zeros(100, bool)
    assert best_stretch(bad) == (0, 100)
    bad[[30, 80]] = True
    assert best_stretch(bad) == (41, 29), best_stretch(bad)  # 41 to 69: 10 clear of 30 and 80
    assert best_stretch(np.ones(5, bool)) == (0, 0)


def cut(src: Path, dst: Path, start: int, n: int) -> None:
    """Frames start to start + n of src (a copy would cut at key frames only, so re-encode), and
    the first of them as dst with .jpg."""
    trim = f"trim=start_frame={start}:end_frame={start + n},setpts=PTS-STARTPTS"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(src), "-vf", trim,
                    *ENCODE, str(dst)], check=True)  # fmt: skip
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(src), "-vf",
                    f"select=eq(n\\,{start})", "-frames:v", "1", "-q:v", "3",
                    str(dst.with_suffix(".jpg"))], check=True)  # fmt: skip


def join(srcs: list[Path], dst: Path) -> None:
    """The videos one after the other."""
    ins = [a for src in srcs for a in ("-i", str(src))]
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *ins, "-filter_complex",
                    f"concat=n={len(srcs)}:v=1[v]", "-map", "[v]", *ENCODE, str(dst)],
                   check=True)  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--keep", type=int, default=4)
    ap.add_argument("--seeds", type=int, nargs="+", help="only these games, in this order")
    args = ap.parse_args()
    check()
    sprites = bomber_sprites("cpu")
    games = json.loads((OUT / "games.json").read_text())["games"]
    if args.seeds:
        by_seed = {g["seed"]: g for g in games}
        games = [by_seed[s] for s in args.seeds]
    found = []
    for g in games:
        if 2 * g["steps"] < MIN_S * FPS:  # too short before the first loss
            continue
        bad = flaws(OUT / f"g{g['seed']}_views_true.mp4", sprites)
        start, n = best_stretch(bad)
        found.append({"seed": g["seed"], "start": start, "frames": n, "recorded": len(bad),
                      "flaws": int(bad.sum())})  # fmt: skip
        print(found[-1], flush=True)
    best = [f for f in found if f["frames"] >= MIN_S * FPS]
    if not args.seeds:
        best.sort(key=lambda f: -f["frames"])
    assert best, "no clip is long enough: site/media is left as it was"
    for d in (PICKED, SITE):
        d.mkdir(parents=True, exist_ok=True)
    for old in PICKED.glob("g*"):  # clips of an earlier run
        old.unlink()
    clips = []
    for f in best[: args.keep]:
        for kind in ("views", "views_true", "arena_true"):
            src, dst = OUT / f"g{f['seed']}_{kind}.mp4", PICKED / f"g{f['seed']}_{kind}.mp4"
            cut(src, dst, f["start"], f["frames"])
        clips.append({"id": f"g{f['seed']}", "seconds": round(f["frames"] / FPS, 1)})
    (PICKED / "clips.json").write_text(json.dumps(clips, indent=1) + "\n")
    (OUT / "picked.json").write_text(json.dumps(found))
    first = PICKED / f"{clips[0]['id']}_views"
    join([PICKED / f"{c['id']}_views.mp4" for c in clips], SITE / "sample.mp4")
    shutil.copy(first.with_suffix(".jpg"), SITE / "sample.jpg")  # the sample's first frame
    print(f"kept {clips}")


if __name__ == "__main__":
    main()
