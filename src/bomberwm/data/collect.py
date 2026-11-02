"""Physics Bomberman data: games played by the rule bots, stored as seeds, styles and actions.
A game's frames come back exactly with fuse_core.replay(seed, actions).

Run: uv run python -m bomberwm.data.collect --out data/games --hours 1000
"""

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np

import fuse_core

TICKS_PER_HOUR = 20 * 3600
GAMES_PER_CALL = 2000


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def collect(hours: float, seed: int) -> dict:
    """Play until `hours` game hours are reached; returns the merged arrays."""
    # shortcut: seeds stay unique across --seed values only below 1000 calls (~17k game hours).
    parts, ticks = [], 0
    while ticks < hours * TICKS_PER_HOUR:
        part = fuse_core.play(GAMES_PER_CALL, seed * 1000 + len(parts))
        parts.append(part)
        ticks += int(part["ticks"].sum())
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0] if k != "offsets"}
    lengths = np.concatenate([np.diff(p["offsets"]) for p in parts])
    out["offsets"] = np.concatenate([[0], np.cumsum(lengths)])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hours", type=float, default=1000.0, help="game hours to collect")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.hours <= 0 or args.seed < 0:
        ap.error("--hours must be > 0 and --seed >= 0")
    args.out.mkdir(parents=True, exist_ok=False)
    tic = time.time()
    games = collect(args.hours, args.seed)
    secs = time.time() - tic
    np.savez_compressed(args.out / "games.npz", **games)
    n = len(games["seeds"])
    stats = {
        "games": n,
        "game_hours": round(float(games["ticks"].sum()) / TICKS_PER_HOUR, 1),
        "collect_seconds": round(secs, 1),
        "bytes": (args.out / "games.npz").stat().st_size,
        "kicks_per_bomber_per_game": round(float(games["kicks"].sum()) / (4 * n), 2),
        "seconds_per_game": round(float(games["ticks"].mean()) / 20, 1),
        "decided": round(float((games["winner"] >= 0).mean()), 3),
        "seed": args.seed,
        "git_commit": _git_commit(),
    }
    (args.out / "manifest.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
