"""Train the pixel DiT world model with flow matching and diffusion forcing.

Clips are replayed from a folder of games that bomberwm.data.collect wrote. The arena is drawn on
the GPU and fogged outside the 4 views. Every 100th game is held out for validation.

Run: uv run python -m bomberwm.wm.train --data data/games --out runs/base
"""

import argparse
import json
import math
import os
import signal
import time
from pathlib import Path

import numpy as np
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from bomberwm import track
from bomberwm.data.clips import Clips, replay_latents
from bomberwm.data.frames import ViewRenderer, in_view
from bomberwm.env.views import QPX, GameConfig
from bomberwm.wm.canvas import last_seen
from bomberwm.wm.model import NO_ACTION, WMConfig, WorldModel, patchify_views


class CanvasBatcher:
    """Clips -> the arena in patches, fogged outside the 4 views of each frame, with the
    actions and a loss weight of 0 on the fog. A memory model gets, as the first latent, the
    last sight of each pixel over the game before it (`with_history`); that latent has no loss
    and NO_ACTION, as the first latent of a rollout window."""

    def __init__(self, clips: Clips, draw: ViewRenderer, cfg: WMConfig, device):
        self.clips, self.draw, self.cfg, self.device = clips, draw, cfg, device

    def with_history(self, n: int, rng: np.random.Generator):
        """n clips, each with h latents of its game before it: h is a random count up to
        cfg.memory (fewer at a game's start), so that a rollout's short history at its start is
        trained too. -> the frames of the clips one after another, the actions (n, memory +
        length, 4) with NO_ACTION before each history, and the h of each clip."""
        m, clips, hs = self.cfg.memory, [], []
        for _ in range(n):
            k, s = self.clips.pick(rng)
            hs.append(min(s, int(rng.integers(0, m + 1))))
            clips.append(
                replay_latents(*self.clips.game(k), s - hs[-1], hs[-1] + self.clips.length)
            )
        fr = {name: np.concatenate([f[name] for f, _ in clips]) for name in clips[0][0]}
        into = [
            np.concatenate([np.full((m - h, 4), NO_ACTION), a])
            for (_, a), h in zip(clips, hs, strict=True)
        ]
        return fr, np.stack(into), hs

    def __call__(self, n: int, rng: np.random.Generator, action_drop: float = 0.0):
        m, f, length = self.cfg.memory, self.cfg.frames, self.clips.length
        fr, into, hs = self.with_history(n, rng) if m else (*self.clips.sample(n, rng), None)
        arena = self.draw.arena(fr)  # (frames, S, S, 3)
        px = torch.as_tensor(fr["pos"], device=self.device).long() // QPX
        seen = in_view(px, arena.shape[1])[..., None]
        fogged = arena * seen
        if m:  # each clip back to memory + length latents, with fog (0) before its history

            def front(t):  # (frames, ...) -> (n * (memory + length) * f, ...)
                parts = t.split([(h + length) * f for h in hs])
                pads = [t.new_zeros(((m - h) * f, *t.shape[1:])) for h in hs]
                return torch.cat([x for pair in zip(pads, parts, strict=True) for x in pair])

            fogged, seen = front(fogged), front(seen)
        shape = (n, m + length, f, *arena.shape[1:])
        fogged, seen = fogged.view(shape), seen.view(*shape[:-1], 1)
        into = torch.as_tensor(into, device=self.device)
        if m:
            mem = last_seen(fogged[:, : m + 1].flatten(1, 2), 0)[:, None, -f:]
            fogged = torch.cat([mem, fogged[:, m + 1 :]], 1)
            seen, into = seen[:, m:].clone(), into[:, m:].clone()
            seen[:, 0] = False  # the memory latent is context only
            into[:, 0] = NO_ACTION
        x = patchify_views(fogged[:, :, :, None].float() / 127.5 - 1, self.cfg.patch)
        full = seen.float()[:, :, :, None].expand(*seen.shape[:3], 1, *arena.shape[1:])
        weight = patchify_views(full, self.cfg.patch)
        return x, drop_actions(into, action_drop), {"weight": weight}


def drop_actions(into: torch.Tensor, p: float) -> torch.Tensor:
    if p <= 0:
        return into
    return torch.where(torch.rand(into.shape, device=into.device) < p, NO_ACTION, into)


def flow_loss(model, x, actions, t=None, noise=None, weight=None, ramp=False):
    """Flow matching with an independent noise level per frame (diffusion forcing). weight (like
    x) gives each value a share of the mean. The default compares velocities, which weights each
    frame's x error by 1 / t^2 (up to 400x at low noise). ramp compares x with the weight
    0.9 (1 - t) + 0.1 instead (Dreamer 4, eq. 8): the noisy steps that place objects count more."""
    t = torch.rand(x.shape[:2], device=x.device) if t is None else t
    noise = torch.randn_like(x) if noise is None else noise
    xt = (1 - t[..., None, None]) * x + t[..., None, None] * noise
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
        x_hat = model(xt, t, actions)
    # Clamp both sides alike (JiT): then x_hat means the clean frame at every t, even t < 0.05.
    tt = t[..., None, None].clamp_min(0.05)
    err = (x - x_hat.float()) ** 2  # (xt - x_hat) / t - (xt - x) / t = (x - x_hat) / t
    err = err * (0.9 * (1 - t[..., None, None]) + 0.1) if ramp else err / tt**2
    return err.mean() if weight is None else (weight * err).sum() / weight.sum()


def rng_state(rng: np.random.Generator) -> dict:
    """Every random state the steps draw from: a resume from it gets the same batches and noise."""
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    return {"np": rng.bit_generator.state, "torch": torch.get_rng_state(), "cuda": cuda}


def set_rng_state(state: dict, rng: np.random.Generator) -> None:
    rng.bit_generator.state = state["np"]
    torch.set_rng_state(state["torch"].cpu())  # map_location puts the tensors on the GPU
    if state["cuda"]:
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def lr_at(step: int, args) -> float:
    if step < args.warmup:
        return (step + 1) / args.warmup
    frac = (step - args.warmup) / max(1, args.steps - args.warmup)
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("data/games"), help="a folder of games")
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--stop", type=int, help="end at this step; the LR schedule spans --steps")
    ap.add_argument("--batch", type=int, default=8, help="clips per step")
    ap.add_argument("--clip", type=int, default=20, help="latents per clip")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--action-drop", type=float, default=0.1)
    ap.add_argument("--ramp", action="store_true", help="x-space loss with a ramp weight")
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init", type=Path, help="start from this checkpoint's weights, new optimizer")
    ap.add_argument("--memory", type=int, default=0, help="latents of last sight")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    # SIGUSR1 (a pause): save after the next step, then freeze. SIGCONT or --resume goes on.
    pause = []
    signal.signal(signal.SIGUSR1, lambda *_: pause.append(1))
    if args.val_every % 50:
        ap.error("--val-every must be a multiple of 50 (the logging interval)")
    if args.init and args.resume:
        ap.error("--init starts a new run, --resume continues one: use one of them")
    if args.memory < 0:
        ap.error("--memory must be >= 0")
    if args.stop is not None and not 0 < args.stop <= args.steps:
        ap.error("--stop must be in 1 .. --steps")
    if any((args.out / f).exists() for f in ("wm.pt", "wandb")) and not args.resume:
        # Offline W&B does not refuse a reused run id: a run that died before its first
        # checkpoint leaves only wandb/, and a fresh run there would drop its steps on sync.
        ap.error(f"{args.out} holds a run: pass --resume or use a new --out")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    cfg = WMConfig(dim=args.dim, depth=args.depth, heads=args.heads, memory=args.memory)
    draw = ViewRenderer(GameConfig(), dev)
    train = CanvasBatcher(Clips(args.data, args.clip), draw, cfg, dev)
    val = CanvasBatcher(Clips(args.data, args.clip, held_out=True), draw, cfg, dev)
    # A fixed validation batch, noise levels and noise: the val loss is comparable over time.
    # Kept on the CPU and checked in chunks of --batch clips: in one piece it needs about 9 GB.
    val_x, val_a, val_kw = val(32, np.random.default_rng(1234))
    val_x, val_a = val_x.cpu(), val_a.cpu()
    val_kw = {k: v.cpu() for k, v in val_kw.items()}
    g = torch.Generator().manual_seed(1234)
    val_t = torch.rand(val_x.shape[:2], generator=g)
    val_noise = torch.randn(val_x.shape, generator=g)

    model = WorldModel(cfg).to(dev)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.999))
    if dev.type == "cuda":
        # Fuses the elementwise ops (RoPE, AdaLN, norms): about half the time per step.
        for blk in model.blocks:
            blk.compile()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_at(s, args))
    start = 0
    ckpt = args.out / "wm.pt"
    if args.resume and ckpt.exists():
        state = torch.load(ckpt, map_location=dev, weights_only=True)
        saved = WMConfig(**state["wm_config"])
        if saved != cfg:
            diff = {k: v for k, v in saved.__dict__.items() if cfg.__dict__[k] != v}
            ap.error(f"--resume {ckpt} has another model config, saved: {diff}")
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        start = state["step"]
    elif args.init:
        state = torch.load(args.init, map_location=dev, weights_only=True)
        # A memory run starts from a model without memory: memory changes the input only.
        same = lambda c: {k: v for k, v in c.__dict__.items() if k != "memory"}  # noqa: E731
        if same(WMConfig(**state["wm_config"])) != same(cfg):
            ap.error(f"--init {args.init} has another model config: {state['wm_config']}")
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
    # after the checks: a refused resume keeps the record of the run's own flags
    (args.out / "config.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}))
    run = track.start(args.out, vars(args), "wm", resume="allow" if args.resume else "never")
    params = sum(p.numel() for p in model.parameters())
    print(f"{params / 1e6:.1f}M params, {dev}", flush=True)

    tic = time.time()
    end = args.stop or args.steps
    if start:
        set_rng_state(state["rng"], rng)
    for step in range(start, end):
        x, a, kw = train(args.batch, rng, args.action_drop)
        loss = flow_loss(model, x, a, ramp=args.ramp, **kw)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        ema.update_parameters(model)
        done = step + 1
        if done % 50 == 0:
            rec = {"loss": loss.item(), "grad_norm": gnorm.item(), "lr": sched.get_last_lr()[0],
                   "steps_per_s": 50 / (time.time() - tic)}  # fmt: skip
            tic = time.time()
            if done % args.val_every == 0:
                with torch.no_grad():
                    total = 0.0
                    for lo in range(0, len(val_x), args.batch):
                        part = slice(lo, lo + args.batch)
                        vb = [v[part].to(dev) for v in (val_x, val_a, val_t, val_noise)]
                        cond = {k: v[part].to(dev) for k, v in val_kw.items()}
                        total += len(vb[0]) * flow_loss(ema.module, *vb, **cond).item()
                    rec["val_loss"] = total / len(val_x)
            if dev.type == "cuda":
                rec["peak_gb"] = torch.cuda.max_memory_allocated() / 1e9  # after validation
            run.log(rec, step=done)
            print(
                json.dumps({"step": done, **{k: round(v, 5) for k, v in rec.items()}}), flush=True
            )
        stop = bool(pause)  # read once: a signal between the two ifs waits for the next step
        if done % args.ckpt_every == 0 or done == end or stop:
            state = {"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                     "sched": sched.state_dict(), "step": done, "rng": rng_state(rng),
                     "args": {k: str(v) for k, v in vars(args).items()},
                     "wm_config": cfg.__dict__}  # fmt: skip
            torch.save(state, args.out / "wm.tmp")
            (args.out / "wm.tmp").rename(ckpt)
        if stop:
            pause.clear()
            print(json.dumps({"paused": done}), flush=True)
            frozen = time.time()
            os.kill(os.getpid(), signal.SIGSTOP)
            tic += time.time() - frozen  # the pause is not training time in steps_per_s
    signal.signal(signal.SIGUSR1, signal.SIG_DFL)
    run.finish()


if __name__ == "__main__":
    main()
