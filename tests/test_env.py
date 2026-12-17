import numpy as np

from invrl.baselines import BaseStockPolicy, RandomPolicy, newsvendor_levels
from invrl.envs import CRITERIA, REWARD_SCALE, make_env


def test_components_sum_to_profit():
    env = make_env("raw", reward="profit")
    pol = RandomPolicy(0)
    obs, _ = env.reset(seed=1)
    done = False
    while not done:
        obs, r, term, trunc, info = env.step(pol(obs))
        c = info["components"]
        profit = c["revenue"] - c["procurement"] - c["holding"] - c["backlog"]
        assert np.isclose(profit, info["profit"], atol=1e-9)
        assert np.isclose(r, info["profit"] / REWARD_SCALE, atol=1e-9)
        done = term or trunc
    assert term and not trunc  # finite horizon is reported as terminal


def test_spaces_and_determinism():
    for mode, n in (("continuous", None), ("discrete", 125)):
        env = make_env(mode, reward="profit")
        if n:
            assert env.action_space.n == n
        o1, _ = env.reset(seed=7)
        o2, _ = env.reset(seed=7)
        assert o1.shape == (15,) and np.allclose(o1, o2)
        assert env.observation_space.contains(o1)


def test_base_stock_orders_within_range():
    env = make_env("raw", reward="profit")
    pol = BaseStockPolicy(newsvendor_levels())
    obs, _ = env.reset(seed=3)
    for _ in range(30):
        a = pol(obs)
        assert a.min() >= 0 and a.max() <= 40
        obs, *_ = env.step(a)
    assert set(CRITERIA) == {"revenue", "procurement", "holding", "backlog"}
