import pytest
import torch

from bomberwm.wm.model import (
    NO_ACTION,
    WMConfig,
    WorldModel,
    patchify_views,
    unpatchify_views,
)

CFG = WMConfig(dim=48, depth=2, heads=4, grid_h=4, grid_w=3)  # a small arena: fast tests


def _inputs(b=2, t=5, cfg=CFG):
    x = torch.randn(b, t, cfg.tokens, cfg.patch_dim)
    return x, torch.rand(b, t), torch.randint(0, NO_ACTION + 1, (b, t, 4))


def test_a_token_holds_both_frames_of_one_arena_patch():
    frames = torch.randn(2, 3, 2, 1, 64, 48, 3)
    x = patchify_views(frames, 16)
    assert x.shape == (2, 3, CFG.tokens, CFG.patch_dim) == (2, 3, 12, 1536)
    r, c = 2, 1
    patch = frames[1, 2, :, 0, r * 16 : (r + 1) * 16, c * 16 : (c + 1) * 16]
    assert torch.equal(x[1, 2, r * 3 + c], patch.flatten())
    assert torch.equal(unpatchify_views(x, CFG), frames)


def test_output_shape_and_time_causality():
    torch.manual_seed(0)
    model = WorldModel(CFG)
    for p in model.parameters():  # zero-init heads would hide any leak: use random weights
        torch.nn.init.normal_(p, std=0.05)
    x, t, a = _inputs()
    out = model(x, t, a)
    assert out.shape == x.shape
    x2, t2, a2 = x.clone(), t.clone(), a.clone()
    x2[:, 3:] += 1.0
    t2[:, 3:] = 0.5
    a2[:, 3:] = (a2[:, 3:] + 1) % NO_ACTION
    out2 = model(x2, t2, a2)
    assert torch.allclose(out[:, :3], out2[:, :3], atol=1e-5)  # the past ignores the future
    assert not torch.allclose(out[:, 3:], out2[:, 3:])


def test_a_perfect_clean_frame_prediction_has_zero_loss():
    from bomberwm.wm.train import flow_loss

    x, t, a = _inputs()
    t[:, 0] = 0.01  # below the 0.05 clamp too

    def oracle(xt, t_, actions):
        return x  # the true clean frame

    assert flow_loss(oracle, x, a, t=t).item() < 1e-8


def test_a_weight_gives_each_error_its_share_of_the_loss():
    from bomberwm.wm.train import flow_loss

    x, t, a = _inputs()
    t[:] = 0.5
    wrong = torch.zeros_like(x, dtype=torch.bool)
    wrong[:, -1, :2] = True  # the model is off by 1 on these values only

    def model(xt, t_, actions):
        return x + wrong.float()

    plain = flow_loss(model, x, a, t=t).item()
    assert plain == pytest.approx(wrong.float().mean().item() / 0.25)
    assert flow_loss(model, x, a, t=t, weight=torch.ones_like(x)).item() == pytest.approx(plain)
    w = 1 + 9 * wrong.float()
    share = (w * wrong).sum() / w.sum()
    assert flow_loss(model, x, a, t=t, weight=w).item() == pytest.approx(share.item() / 0.25)


def test_the_context_cache_gives_the_full_forward_at_the_last_frame():
    torch.manual_seed(0)
    model = WorldModel(CFG).eval()
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.05)
    x, t, a = _inputs(t=6)
    t[:, :-1] = 0  # clean context, a noisy last frame
    full = model(x, t, a)[:, -1:]
    cache = model.context(x[:, :-1], a[:, :-1])
    step = model.step(x[:, -1:], t[:, -1:], a[:, -1:], cache)
    assert torch.allclose(step, full, atol=1e-5)


def test_the_ramp_loss_weights_x_errors_from_0_1_at_full_noise_to_1_when_clean():
    from bomberwm.wm.train import flow_loss

    x, t, a = _inputs(t=3)
    t[:, 0], t[:, 1], t[:, 2] = 1.0, 0.5, 0.0  # full noise, half, clean

    def model(xt, t_, actions):
        return x + 1  # off by 1 on every value

    assert flow_loss(model, x, a, t=t, ramp=True).item() == pytest.approx((0.1 + 0.55 + 1) / 3)
    assert flow_loss(model, x, a, t=t).item() == pytest.approx((1 + 4 + 400) / 3)
