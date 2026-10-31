import os
import subprocess
import sys

import numpy as np
import pytest

import fuse_core


@pytest.fixture(scope="module")
def games():
    return fuse_core.play(6, 11)


def replay(games, k):
    acts = games["actions"][games["offsets"][k] : games["offsets"][k + 1]]
    return fuse_core.replay(int(games["seeds"][k]), acts)


def test_a_replay_rebuilds_the_game_that_was_played(games):
    for k in range(len(games["seeds"])):
        f = replay(games, k)
        assert f["tick"][-1] == games["ticks"][k]
        assert (np.diff(f["tick"]) == 1).all()
        alive = f["alive"][-1]
        teams = (bool(alive[[0, 2]].any()), bool(alive[[1, 3]].any()))
        winner = int(games["winner"][k])
        assert winner == -1 or teams == (winner == 0, winner == 1)


def test_play_is_the_same_on_one_thread(games, tmp_path):
    # rayon's pool size is fixed per process, so a second process runs on 1 thread.
    code = "import fuse_core, numpy; numpy.save('o.npy', fuse_core.play(6, 11)['actions'])"
    env = {**os.environ, "RAYON_NUM_THREADS": "1"}
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, check=True)
    assert np.array_equal(np.load(tmp_path / "o.npy"), games["actions"])


def test_replay_refuses_bad_actions():
    with pytest.raises(ValueError):
        fuse_core.replay(0, np.full((3, 4), 6, np.int8))
    with pytest.raises(ValueError):
        fuse_core.replay(0, np.zeros((2, 6), np.int8))  # 12 values, but 6 seats
