"""Time to make one latent (2 frames) at batch 1, with and without the context cache. The
defaults are the live-play setting: 19 context latents and 2 denoising steps. 20 frames per second
(2 per latent) needs 100 ms or less per latent.

Run: uv run python tools/speed.py [CKPT]  (random weights without a checkpoint)
"""

import argparse
import json
import time
from pathlib import Path

import torch

from bomberwm.wm.model import NO_ACTION, WMConfig, WorldModel
from bomberwm.wm.rollout import next_frame


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ckpt", nargs="?")
    ap.add_argument("--context", type=int, default=19, help="context latents (play: window - 1)")
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--compile", action="store_true", help="compile; CUDA graphs on the step")
    ap.add_argument("--steps", type=int, nargs="+", default=[2], help="denoising steps to time")
    args = ap.parse_args()
    cfg = WMConfig()
    if args.ckpt:
        cfg = WMConfig(**torch.load(args.ckpt, map_location="cpu", weights_only=True)["wm_config"])
    model = WorldModel(cfg).cuda().eval()  # timing only: the weights do not change the cost
    ctx = torch.randn(1, args.context, cfg.tokens, cfg.patch_dim, device="cuda")
    act = torch.full((1, args.context + 1, 4), NO_ACTION, device="cuda")
    uncached = lambda x, t, a: model(x, t, a)  # noqa: E731  (no .context: the full-window path)
    if args.compile:
        # No CUDA graphs on context: a graph overwrites its outputs, and the cache must live on
        # through all the denoising steps. The step output is copied at once (.float()).
        model.step = torch.compile(model.step, mode="reduce-overhead", fullgraph=True)
        model.context = torch.compile(model.context, fullgraph=True)
    out = {"gpu": torch.cuda.get_device_name(), "ckpt": args.ckpt, "context": args.context}
    out["compile"] = args.compile
    for name, m in (("cached", model), ("uncached", uncached))[: 1 if args.compile else 2]:
        for steps in args.steps:
            times = []
            for _ in range(args.runs + 3):  # the first calls compile and record the graphs
                torch.cuda.synchronize()
                tic = time.perf_counter()
                next_frame(m, ctx, act, steps)
                torch.cuda.synchronize()
                times.append(time.perf_counter() - tic)
            out[f"{name}_{steps}_steps_ms"] = round(1000 * sorted(times[3:])[args.runs // 2], 1)
    gpu = out["gpu"].split()[-1].lower()
    path = Path(f"results/speed_{gpu}_c{args.context}{'_compiled' if args.compile else ''}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    out = {**json.loads(path.read_text()), **out} if path.exists() else out  # keep other steps
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
