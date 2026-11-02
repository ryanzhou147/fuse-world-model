"""Training clips: windows of latents from games in a `bomberwm.data.collect` folder, replayed by
fuse_core. Latent 0 is the start frame twice; latent j is ticks 2j - 1 and 2j, the 2 ticks of action
j - 1. The frames come back as a frame dict for `ViewRenderer`, so nothing but seeds and actions is
stored.
"""

from pathlib import Path

import numpy as np

import fuse_core
from bomberwm.wm.model import NO_ACTION

HELD_OUT = 100  # every 100th game is held out for evaluation


def latent_ticks(j0: int, length: int) -> np.ndarray:
    """(length, 2) tick numbers of latents j0 .. j0 + length - 1."""
    j = np.arange(j0, j0 + length)[:, None]
    return np.maximum(2 * j + np.array([-1, 0]), 0)


class Clips:
    """Clips of `length` latents that start inside one game and end at or before its end."""

    def __init__(self, path: Path, length: int, held_out: bool = False):
        with np.load(path / "games.npz") as z:
            self.seeds, self.offsets, self.actions = z["seeds"], z["offsets"], z["actions"]
            ticks = z["ticks"]
        self.length = length
        latents = ticks // 2 + 1  # a last step cut short by the game end has no full latent
        keep = (np.arange(len(ticks)) % HELD_OUT == 0) == held_out
        self.games = np.flatnonzero(keep & (latents >= length))
        self.starts = latents[self.games] - length + 1  # start choices per game
        if len(self.games) == 0:
            raise ValueError(f"no game in {path} has {length} latents")

    def pick(self, rng: np.random.Generator) -> tuple[int, int]:
        """A random clip: the game index and the first latent."""
        # shortcut: a clip from a long game is as likely as one from a short game; weight by
        # self.starts if short games turn out over-represented.
        p = int(rng.integers(0, len(self.games)))
        return int(self.games[p]), int(rng.integers(0, self.starts[p]))

    def game(self, k: int) -> tuple[int, np.ndarray]:
        """The seed and the actions (steps, 4) int8 of game k."""
        return int(self.seeds[k]), self.actions[self.offsets[k] : self.offsets[k + 1]]

    def sample(self, n: int, rng: np.random.Generator) -> tuple[dict, np.ndarray]:
        """n clips: a frame dict of (n * length * 2) ticks in clip, latent, frame order, and
        actions (n, length, 4) int64, the actions that lead into each latent."""
        clips = []
        for _ in range(n):
            k, j0 = self.pick(rng)
            clips.append(replay_latents(*self.game(k), j0, self.length))
        return merge(clips)


def replay_latents(seed: int, actions: np.ndarray, j0: int, length: int):
    """Latents j0 .. j0 + length - 1 of the game that seed and actions (steps, 4) int8 play: a
    frame dict of length * 2 ticks and the actions into each latent (length, 4) int64. None if
    the game ends before the last latent."""
    f = fuse_core.replay(seed, actions[: j0 + length])
    ticks = latent_ticks(j0, length).ravel()
    if ticks[-1] >= len(f["tick"]):
        return None
    j = np.arange(j0, j0 + length)
    into = np.full((length, 4), NO_ACTION, np.int64)
    into[j > 0] = actions[j[j > 0] - 1]
    return {name: v[ticks] for name, v in f.items()}, into


def merge(clips: list) -> tuple[dict, np.ndarray]:
    """replay_latents results -> one frame dict in clip, latent, frame order and (n, length, 4)."""
    frames = {name: np.concatenate([f[name] for f, _ in clips]) for name in clips[0][0]}
    return frames, np.stack([a for _, a in clips])
