"""Environment construction and the wrappers that encode our design decisions.

Wrapper stack (outermost first):

    action wrapper   -> maps agent actions to integer order quantities in [0, A_MAX]
    ObsScale         -> rescales the 15-dim observation to O(1) values
    FiniteHorizon    -> reports the end of the 30-period horizon as a terminal state
    RewardDesign     -> decomposes profit into 4 criteria and applies the MCDA weights
    CoreEnv          -> gym-invmgmt Serial-v0 (unchanged)
"""
from __future__ import annotations

from itertools import product
from pathlib import Path

import gymnasium as gym
import gym_invmgmt  # noqa: F401  (registers the environments)
import numpy as np
import yaml

ENV_ID = "GymInvMgmt/Serial-v0"
A_MAX = 40.0          # largest order per link and period (2x mean demand)
REWARD_SCALE = 20.0   # divides the reward so that per-step values are O(1)
CRITERIA = ("revenue", "procurement", "holding", "backlog")
ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_FILE = ROOT / "configs" / "reward_weights.yaml"

UNIFORM_WEIGHTS = {c: 1.0 / len(CRITERIA) for c in CRITERIA}


def load_weights(name: str = "mcda") -> dict[str, float]:
    """Return the criterion weights for a reward design.

    ``profit`` -> uniform weights (the shaped reward equals the true profit).
    ``mcda``   -> entropy + AHP weights written by ``python -m invrl.mcda``.
    """
    if name == "profit":
        return dict(UNIFORM_WEIGHTS)
    if name == "mcda":
        with open(WEIGHTS_FILE) as f:
            cfg = yaml.safe_load(f)
        return {c: float(cfg["combined"][c]) for c in CRITERIA}
    raise ValueError(f"unknown reward design: {name}")


def cost_components(base, t: int) -> dict[str, float]:
    """System-level profit components of period ``t`` (all returned as positive numbers).

    Transfer payments between the retailer, distributor and factory cancel out at
    system level, so the profit of the whole chain is

        profit = revenue - procurement - holding - backlog.
    """
    net = base.network
    g = net.graph
    rev = sum(g.edges[e]["p"] * base.S[t, net.network_map[e]] for e in net.retail_links)

    proc = 0.0
    for e in net.reorder_links:
        if e[0] in net.rawmat:
            qty = base.R[t, net.reorder_map[e]]
            proc += g.edges[e]["p"] * qty
            if qty > 0:
                proc += g.edges[e].get("K", 0.0)
    for j in net.factory:
        out = sum(base.S[t, net.network_map[(j, k)]] for k in g.successors(j))
        proc += g.nodes[j]["o"] / g.nodes[j]["v"] * out

    hold = 0.0
    for j in net.main_nodes:
        if j not in net.rawmat:
            hold += g.nodes[j]["h"] * base.X[t + 1, net.node_map[j]]
    for e in net.reorder_links:
        hold += g.edges[e]["g"] * base.Y[t + 1, net.reorder_map[e]]

    back = sum(g.edges[e]["b"] * base.U[t, net.retail_map[e]] for e in net.retail_links)
    return {"revenue": float(rev), "procurement": float(proc), "holding": float(hold), "backlog": float(back)}


class RewardDesign(gym.Wrapper):
    """Weighted, rescaled reward.

        r_t = K * (w_rev*Rev_t - w_proc*Proc_t - w_hold*Hold_t - w_back*Back_t) / REWARD_SCALE

    with K = 4 criteria, so uniform weights (1/4 each) give exactly profit / REWARD_SCALE.
    The true profit and the four components are always reported in ``info``.
    """

    def __init__(self, env, weights: dict[str, float]):
        super().__init__(env)
        self.weights = dict(weights)
        self._k = len(CRITERIA)

    def shaped(self, comp: dict[str, float]) -> float:
        w = self.weights
        val = (w["revenue"] * comp["revenue"] - w["procurement"] * comp["procurement"]
               - w["holding"] * comp["holding"] - w["backlog"] * comp["backlog"])
        return self._k * val / REWARD_SCALE

    def step(self, action):
        obs, profit, terminated, truncated, info = self.env.step(action)
        base = self.env.unwrapped
        comp = cost_components(base, base.period - 1)
        info = dict(info)
        info["profit"] = float(profit)
        info["components"] = comp
        return obs, self.shaped(comp), terminated, truncated, info


class FiniteHorizon(gym.Wrapper):
    """Treat the end of the planning horizon as a true terminal state.

    gym-invmgmt signals the last period with ``truncated=True``. Libraries such as SB3
    then bootstrap from the value of the last state. Here the problem really ends after
    T periods and the time index is part of the observation, so the value after the last
    period is zero by definition. ``mode='truncate'`` keeps the original flag (ablation).
    """

    def __init__(self, env, mode: str = "terminal"):
        super().__init__(env)
        assert mode in ("terminal", "truncate")
        self.mode = mode

    def step(self, action):
        obs, r, terminated, truncated, info = self.env.step(action)
        if self.mode == "terminal" and truncated:
            terminated, truncated = True, False
        return obs, r, terminated, truncated, info


class ObsScale(gym.ObservationWrapper):
    """Divide each observation entry by a fixed constant (no running statistics)."""

    def __init__(self, env):
        super().__init__(env)
        base = env.unwrapped
        n_retail = len(base.network.retail_links)
        n_nodes = len(base.network.main_nodes)
        n_pipe = base.network.pipeline_length
        mu = float(base.demand_engine.base_mu)
        scale = np.concatenate([
            np.full(n_retail, mu),            # last demand
            np.full(n_retail, mu),            # standing backlog
            np.full(n_nodes, 5 * mu),         # on-hand inventory
            np.full(n_pipe, mu),              # pipeline arrivals
            [base.num_periods, 1.0],          # time index, goodwill
        ])
        self._scale = scale.astype(np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=scale.shape, dtype=np.float32)

    def observation(self, obs):
        return (np.asarray(obs, dtype=np.float32) / self._scale).astype(np.float32)


class ContinuousOrders(gym.ActionWrapper):
    """Box(-1, 1)^3 -> integer orders in [0, A_MAX] (used by PPO)."""

    def __init__(self, env, a_max: float = A_MAX):
        super().__init__(env)
        self.a_max = a_max
        n = env.action_space.shape[0]
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(n,), dtype=np.float32)

    def action(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        return np.round((a + 1.0) / 2.0 * self.a_max)


class DiscreteOrders(gym.ActionWrapper):
    """Discrete(levels^3) -> joint order vector on an evenly spaced grid (used by DQN)."""

    def __init__(self, env, levels: int = 5, a_max: float = A_MAX):
        super().__init__(env)
        n = env.action_space.shape[0]
        grid = np.linspace(0.0, a_max, levels)
        self.table = np.array(list(product(grid, repeat=n)))
        self.action_space = gym.spaces.Discrete(len(self.table))

    def action(self, action):
        return self.table[int(action)]


def make_env(action_mode: str = "raw", reward: str = "mcda", levels: int = 5,
             horizon_mode: str = "terminal", demand_config: dict | None = None,
             scale_obs: bool = True):
    """Build the wrapped environment.

    action_mode: 'raw' (order quantities, for heuristics), 'continuous' (PPO), 'discrete' (DQN).
    """
    kwargs = {"demand_config": demand_config} if demand_config is not None else {}
    env = gym.make(ENV_ID, disable_env_checker=True, **kwargs)
    env = RewardDesign(env, load_weights(reward))
    env = FiniteHorizon(env, horizon_mode)
    if scale_obs and action_mode != "raw":
        env = ObsScale(env)
    if action_mode == "continuous":
        env = ContinuousOrders(env)
    elif action_mode == "discrete":
        env = DiscreteOrders(env, levels=levels)
    elif action_mode != "raw":
        raise ValueError(action_mode)
    return env
