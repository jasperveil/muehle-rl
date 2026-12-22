import numpy as np
import pytest

torch = pytest.importorskip("torch")

from muehle.replay import ReplayBuffer


def fake(i):
    """A transition whose fields all encode the number i, so we can check them."""
    obs = np.full(81, i, np.float32)
    mask = np.zeros(624, bool); mask[i % 624] = True
    return obs, i % 624, float(i), obs + 1, float(i % 2), mask


def test_len_grows_then_stays_at_capacity():
    buf = ReplayBuffer(capacity=10, seed=0)
    assert len(buf) == 0
    for i in range(7):
        buf.add(*fake(i))
    assert len(buf) == 7
    for i in range(7, 25):
        buf.add(*fake(i))
    assert len(buf) == 10


def test_oldest_entries_are_overwritten():
    buf = ReplayBuffer(capacity=10, seed=0)
    for i in range(25):
        buf.add(*fake(i))
    rewards = set(buf.sample(2000)["reward"].tolist())
    assert rewards == set(float(i) for i in range(15, 25))   # only the newest 10


def test_sample_shapes_and_types():
    buf = ReplayBuffer(capacity=100, seed=0)
    for i in range(50):
        buf.add(*fake(i))
    b = buf.sample(32)
    assert b["obs"].shape == (32, 81) and b["obs"].dtype == torch.float32
    assert b["next_obs"].shape == (32, 81)
    assert b["action"].shape == (32,) and b["action"].dtype == torch.int64
    assert b["reward"].shape == (32,) and b["reward"].dtype == torch.float32
    assert b["done"].shape == (32,) and b["done"].dtype == torch.float32
    assert b["next_mask"].shape == (32, 624) and b["next_mask"].dtype == torch.bool


def test_fields_stay_together():
    buf = ReplayBuffer(capacity=100, seed=1)
    for i in range(60):
        buf.add(*fake(i))
    b = buf.sample(64)
    i = b["reward"].long()
    assert torch.equal(b["obs"][:, 0].long(), i)
    assert torch.equal(b["next_obs"][:, 0].long(), i + 1)
    assert torch.equal(b["action"], i % 624)
    assert torch.equal(b["done"], (i % 2).float())
    assert b["next_mask"][torch.arange(64), i % 624].all()


def test_only_filled_rows_are_sampled():
    buf = ReplayBuffer(capacity=1000, seed=0)
    for i in range(1, 6):                       # rewards 1..5, never 0
        buf.add(*fake(i))
    assert (buf.sample(500)["reward"] > 0).all()


def test_sample_is_a_copy():
    buf = ReplayBuffer(capacity=10, seed=0)
    buf.add(*fake(3))
    b = buf.sample(1)
    b["reward"][0] = 99.0                       # changing the batch must not change the buffer
    assert buf.reward[0] == 3.0


def test_works_with_real_env_transitions():
    import random
    from muehle.players import RandomPlayer
    from muehle.vs_env import VsOpponentEnv
    env = VsOpponentEnv(RandomPlayer(seed=0), agent_color=None, seed=0)
    buf, rng = ReplayBuffer(capacity=5000, seed=0), random.Random(0)
    for _ in range(5):
        obs, mask = env.reset(); done = False
        while not done:
            a = rng.choice(np.flatnonzero(mask).tolist())
            next_obs, r, done, next_mask = env.step(a)
            buf.add(obs, a, r, next_obs, done, next_mask)
            obs, mask = next_obs, next_mask
    b = buf.sample(len(buf))
    finished = b["done"] == 1
    assert finished.any()
    assert not b["next_mask"][finished].any()   # finished games: no legal next actions
    assert b["next_mask"][~finished].any(dim=1).all()
