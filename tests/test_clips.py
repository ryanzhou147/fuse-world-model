import numpy as np
import pytest

import fuse_core
from bomberwm.data.clips import Clips
from bomberwm.wm.model import NO_ACTION

L = 20


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    path = tmp_path_factory.mktemp("p")
    games = fuse_core.play(5, 17)
    np.savez(path / "games.npz", **games)
    return path, games


def test_a_clip_holds_the_two_ticks_of_each_step_and_the_action_into_it(data):
    path, games = data
    clips = Clips(path, L, held_out=True)  # game 0 only: every 100th game is held out
    assert list(clips.games) == [0]
    acts = games["actions"][: games["offsets"][1]]
    full = fuse_core.replay(int(games["seeds"][0]), acts)
    fr, into = clips.sample(6, np.random.default_rng(0))
    ticks = fr["tick"].reshape(6, L, 2)
    for c in range(6):
        j0 = int(ticks[c, 0, 1]) // 2
        j = np.arange(j0, j0 + L)
        assert (ticks[c] == np.maximum(2 * j[:, None] + [-1, 0], 0)).all()
        want = np.where(j[:, None] > 0, acts[np.maximum(j - 1, 0)], NO_ACTION)
        assert (into[c] == want).all()
        for name, v in fr.items():  # the frames are the ones the full replay gives
            got = v.reshape(6, L, 2, *v.shape[1:])[c]
            assert np.array_equal(got, full[name][ticks[c]])


def test_training_clips_never_use_a_held_out_game(data):
    path, _ = data
    assert 0 not in Clips(path, L).games
    with pytest.raises(ValueError):
        Clips(path, 10_000)
