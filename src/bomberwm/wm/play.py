"""Live play: up to 4 people play physics Bomberman inside the world model, each in their own
generated view. The rule bots play the seats with no person. The true game gets the same actions and
is replayed from its seed at each step (about 1 ms), so a page can show where the model drifts.
shortcut: the bots react to the true game, not to the model's views; make bot observations from the
views when they must react to the model.
"""

import numpy as np
import torch

import fuse_core
from bomberwm.data.clips import latent_ticks
from bomberwm.data.frames import ViewRenderer, crop_views, in_view
from bomberwm.env.config import BOMB, DOWN, LEFT, RIGHT, STOP, UP
from bomberwm.env.views import QPX, GameConfig, view_hud
from bomberwm.wm.canvas import GIVE_UP, bomber_sprites, find_bombers, fog_latent
from bomberwm.wm.model import NO_ACTION, patchify_views, unpatchify_views
from bomberwm.wm.rollout import memory_latent, next_frame

BOT = -1  # a key that gives the seat to the rule bots
HUD_MISS = 1  # ticks a seat may stay unfound and still show as alive
# More draws of a latent (new noise) while a live bomber is unfound in it: most lost bombers start
# as one bad draw. Alone, 1 redraw took 64 bot rounds from 6.67 to 5.50 resyncs a minute, and 1.7%
# of steps drew again.
REDRAWS = 1
COVER_REACH = 4  # px around a bomber's true place where the true arena must show its sprite
# A sprite error up to this at the true place is a worn bomber, but there (above MISS, the
# tracker's limit): on 256 new bot rounds 5.87 -> 5.45 resyncs a minute.
LOOSE = 0.08
STEER = 2  # steps (8 px, half a cell) a turn may come early: the bomber walks to the opening
CELL = 16 * QPX  # one cell in qpx
AXIS = {UP: (1, -1), DOWN: (1, 1), LEFT: (0, -1), RIGHT: (0, 1)}  # key: (axis of pos, sign)


class LiveGame:
    """One game. step(keys) -> (model views, true views), both (F, 4, 160, 144, 3) uint8: the F
    frames (1 tick apart) of the new latent. keys (4,): an action per seat, or BOT."""

    def __init__(self, model, window: int, steps: int, seed: int, dev):
        if window < 2:
            raise ValueError("window must be >= 2: one context latent and the new latent")
        self.model, self.window, self.steps, self.seed, self.dev = model, window, steps, seed, dev
        self.gen = torch.Generator(dev).manual_seed(seed)
        self.draw = ViewRenderer(GameConfig(), dev)
        self.actions = np.zeros((0, 4), np.int8)  # the steps played so far
        self.bots, self.done = fuse_core.bots(seed, self.actions)  # for the next step
        self.sprites = bomber_sprites(dev)
        self.boards = None  # (model arenas, true arenas) of the last step, F each
        self.resync()

    def resync(self) -> None:
        """Start the model again from the true game's newest frame, as at the start of a game: its
        context and the tracked bombers. The seats the model lost come back."""
        first = self._true_latent()
        # (1, T, N, P): at most window - 1 latents, and cfg.memory more for a memory model
        self.latents = self._encode(first)
        # The bombers' px at the last frame and track's misses, as in a rollout
        self.bombers = torch.as_tensor(first["pos"][-1:], device=self.dev).long() // QPX
        # track's misses: 0 for the live, long unfound for the dead, so that track never takes a
        # dead seat as hidden behind a live bomber next to it (its HUD head would come back)
        alive = torch.as_tensor(first["alive"][-1:], device=self.dev)
        self.misses = (~alive).long() * (GIVE_UP + 1)
        self.into = torch.full((1, 1, 4), NO_ACTION, device=self.dev)  # into each latent

    def _true_latent(self) -> dict:
        """The true game frames (2 ticks) of the newest latent."""
        f = fuse_core.replay(self.seed, self.actions)
        ticks = np.minimum(latent_ticks(len(self.actions), 1)[0], len(f["tick"]) - 1)
        return {k: v[ticks] for k, v in f.items()}  # a game can end on tick 1 of 2

    def steer(self, seat: int, held: list[int]) -> int:
        """The action for a person's held move keys (newest last), with corner help as in classic
        Bomberman. It gives the game only normal actions, so the model sees play like its data.
        The newest key wins when it moves the bomber now, or after a lead-in of up to STEER steps
        to the nearest lane where it can turn (an early turn). Else an older held key that moves
        the bomber wins."""
        if not held:
            return STOP
        want = held[-1]
        if self._moves(seat, want, 0, want):
            return want
        axis = 1 - AXIS[want][0]  # the lead-in goes along this axis
        pos = int(self._true_latent()["pos"][-1, seat, axis])
        lo, hi = (LEFT, RIGHT) if axis == 0 else (UP, DOWN)
        gap = {lo: (pos - CELL // 2) % CELL, hi: (CELL // 2 - pos) % CELL}  # qpx to a lane centre
        leads = [want, *sorted((k for k, g in gap.items() if 0 < g <= CELL // 2), key=gap.get)]
        for n in range(1, STEER + 1):  # the nearest opening first
            for lead in leads:
                if self._moves(seat, lead, n, want):
                    return lead
        return next((k for k in held[-2::-1] if self._moves(seat, k, 0, k)), want)

    def _moves(self, seat: int, lead: int, n: int, want: int) -> bool:
        """Does the bomber move in the direction of want on each of 2 steps after n steps of lead?
        Two steps, so a gap of one step (4 px) or less in front of a wall does not count."""
        plan = [lead] * n + [want] * 2
        # shortcut: people's seats are guessed as bots; pass their steered keys if 2 play close by
        rows = np.repeat(self.bots[None], len(plan), 0).astype(np.int8)
        rows[:, seat] = plan
        acts = np.concatenate([self.actions, rows])
        pos = fuse_core.replay(self.seed, acts)["pos"][:, seat]
        end = latent_ticks(len(acts), 1)[0, -1]
        if end >= len(pos):
            return False  # the game ends inside the plan
        axis, sign = AXIS[want]
        return bool((np.diff(pos[[end - 4, end - 2, end], axis]) * sign > 0).all())

    def _encode(self, fr: dict) -> torch.Tensor:
        """The true frames of a latent as the model's input: the fogged arena."""
        arena = self.draw.arena(fr)
        px = torch.as_tensor(fr["pos"], device=self.dev).long() // QPX
        fogged = arena * in_view(px, arena.shape[1])[..., None]
        return patchify_views(fogged[None, None, :, None].float() / 127.5 - 1, self.model.cfg.patch)

    def _hud(self) -> torch.Tensor:
        """The model draws no HUD: draw it from the clock and the tracker. A seat counts as dead
        while track has not found it for more than HUD_MISS ticks (a dead bomber is never found),
        so a death on the second tick of a latent greys its head 1 step late. A bomber that dies
        within 1 tile of a live one stays alive here: the track shortcut (canvas.py)."""
        tick = latent_ticks(len(self.actions), 1)[0]  # (F,): the ticks of the latent's frames
        alive = (self.misses <= HUD_MISS).cpu().numpy().repeat(len(tick), 0)
        bar = view_hud({"tick": tick, "alive": alive}, self.draw.cfg)
        return torch.as_tensor(bar, device=self.dev)

    def _uncover(self, last, misses, alive, fr: dict, arena: torch.Tensor, drawn: torch.Tensor):
        """A live bomber that is unfound takes its true place, found, when no resync would show
        it better: the true arena does not show it either (another bomber stands in front of it),
        or the model draws it there, worn (sprite error up to LOOSE). last (1, 4, 2) px and misses
        (1, 4) of track, alive (1, 4) the seats that count (as the redraw), arena and drawn
        (S, S, 3) uint8 the true and the model's newest frame."""
        true_px = torch.as_tensor(fr["pos"][-1:], device=self.dev).long() // QPX
        reach = torch.full_like(misses, COVER_REACH)
        _, shown = find_bombers(arena[None], true_px, self.sprites, reach)
        _, worn = find_bombers(drawn[None], true_px, self.sprites, reach, LOOSE)
        covered = (misses > 0) & alive & (~shown | worn)
        return torch.where(covered[..., None], true_px, last), torch.where(covered, 0, misses)

    def lost(self) -> np.ndarray:
        """(4,) the bombers that live in the true game but that the model lost: track has not found
        them for more than HUD_MISS ticks."""
        return (self.misses[0] > HUD_MISS).cpu().numpy() & self._true_latent()["alive"][-1]

    def alive(self) -> np.ndarray:
        """(4,) the bombers alive in the true game."""
        return self._true_latent()["alive"][-1]

    @torch.no_grad()
    def step(self, keys) -> tuple[np.ndarray, np.ndarray]:
        if self.done:
            raise RuntimeError("the game is over: start a new session")
        keys = np.asarray(keys)
        if keys.shape != (4,) or ((keys < BOT) | (keys > BOMB)).any():
            raise ValueError(f"keys must be 4 actions from {BOT} (bot) to {BOMB}, got {keys}")
        act = np.where(keys == BOT, self.bots, keys).astype(np.int8)
        # a bot that the model lost may run, but it lays no bomb that the model
        # may not draw
        unseen = (keys == BOT) & (self.misses[0] > HUD_MISS).cpu().numpy()
        act = np.where(unseen & (act == BOMB), STOP, act).astype(np.int8)
        # a dead seat plays STOP, as in the data (the game ignores its keys)
        act = np.where(self._true_latent()["alive"][-1], act, STOP).astype(np.int8)
        self.actions = np.concatenate([self.actions, act[None]])
        self.bots, self.done = fuse_core.bots(self.seed, self.actions)
        fr = self._true_latent()
        true = self.draw(fr)
        taken = torch.as_tensor(act, device=self.dev).long()[None, None]
        into = torch.cat([self.into, taken], 1)[:, -self.window :].clone()
        into[:, 0] = NO_ACTION  # the first latent of a window gets no action, as in training
        hist, memory = self.latents, self.model.cfg.memory
        ctx = hist[:, -(self.window - 1) :]
        if memory:  # the window's first latent is the last sight over memory latents before
            p = hist.shape[1] - ctx.shape[1]
            first = memory_latent(hist[:, max(0, p - memory) : p + 1], self.model.cfg)
            ctx = torch.cat([first, ctx[:, 1:]], 1)
        true_arena = self.draw.arena(fr)
        # a bomber lost before this step (play without resync) gets no redraws: it stays lost
        alive = torch.as_tensor(fr["alive"][-1:], device=self.dev) & (self.misses <= HUD_MISS)
        best = None
        for _ in range(REDRAWS + 1):
            new = next_frame(self.model, ctx, into, self.steps, self.gen)
            fogged, px, misses = fog_latent(
                new, self.bombers, self.model.cfg, self.sprites, self.misses
            )
            arena = unpatchify_views(new, self.model.cfg)[0, 0, :, 0]  # (F, S, S, 3)
            arena = ((arena + 1) * 127.5).round().clamp(0, 255).to(torch.uint8)
            last, misses = self._uncover(px[:, -1], misses, alive, fr, true_arena[-1], arena[-1])
            unfound = int(((misses > 0) & alive).sum())
            if best is None or unfound < best[0]:
                best = (unfound, arena, fogged, px, last, misses)
            if not unfound:
                break
        _, arena, fogged, px, self.bombers, self.misses = best
        self.latents = torch.cat([hist, fogged], 1)
        self.latents = self.latents[:, -(self.window - 1 + memory) :]
        self.into = into[:, -(self.window - 1) :]
        self.boards = (arena.cpu().numpy(), true_arena.cpu().numpy())
        cut = crop_views(arena, px[0])  # the views cut where the bombers are, under a drawn HUD
        img = torch.cat([self._hud()[:, None].expand(-1, 4, -1, -1, -1), cut], 2)
        return img.cpu().numpy(), true.cpu().numpy()
