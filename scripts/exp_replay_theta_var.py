"""Off-policy RL replay benchmark comparing:
  1. Uniform replay
  2. Truncated Geometric replay (Korniak et al., arXiv:2605.10236, Algorithm 1)
  3. Coarse O(1) theta-variance stratified replay (Neyman-style over strata)
  4. Hybrid: theta-variance across strata + Truncated Geometric within strata

Benchmarks (vectorized NumPy/PyTorch, zero external gym dependency):
  - pendulum_low_utd : Parallel Pendulum-v1 (16 envs, UTD=1/8, batch=64) [low replay volume]
  - pendulum_high_utd: Pendulum-v1 (1 env, UTD=1, batch=128) [high replay volume]
  - multitask_reach  : 8-task heterogeneous 2D continuous control (varying mass/drag/goal)
                       with 16 parallel envs, UTD=1/8, batch=64 [low replay volume, multi-task]

Metrics logged (matching arXiv:2605.10236):
  - Eval return curve & AUC gain vs. Uniform
  - Wall-clock time difference vs. Uniform
  - Expected recency mu_t and sampling entropy H(p_t)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Vectorized Continuous-Control Environments
# ---------------------------------------------------------------------------


class VectorPendulum:
    """Exact Gymnasium Pendulum-v1 physics, vectorized over num_envs."""

    def __init__(self, num_envs: int, seed: int = 0, max_steps: int = 200):
        self.num_envs = num_envs
        self.max_steps = max_steps
        self.obs_dim = 3
        self.act_dim = 1
        self.act_limit = 2.0
        self.num_strata = 8  # angle-sector strata for coarse stratification
        self.rng = np.random.default_rng(seed)
        self.theta = np.zeros(num_envs, dtype=np.float32)
        self.thdot = np.zeros(num_envs, dtype=np.float32)
        self.steps = np.zeros(num_envs, dtype=np.int32)
        self.reset()

    def _obs(self) -> np.ndarray:
        return np.stack([np.cos(self.theta), np.sin(self.theta), self.thdot], axis=-1).astype(np.float32)

    def stratum_id(self, obs: np.ndarray) -> np.ndarray:
        """Partition state space into H=8 coarse angle sectors in [-pi, pi]."""
        ang = np.arctan2(obs[:, 1], obs[:, 0])  # [-pi, pi]
        idx = np.floor((ang + np.pi) / (2.0 * np.pi) * self.num_strata).astype(np.int64)
        return np.clip(idx, 0, self.num_strata - 1)

    def reset(self, mask: np.ndarray | None = None) -> np.ndarray:
        if mask is None:
            self.theta = self.rng.uniform(-np.pi, np.pi, size=self.num_envs).astype(np.float32)
            self.thdot = self.rng.uniform(-1.0, 1.0, size=self.num_envs).astype(np.float32)
            self.steps[:] = 0
        else:
            k = int(mask.sum())
            if k > 0:
                self.theta[mask] = self.rng.uniform(-np.pi, np.pi, size=k).astype(np.float32)
                self.thdot[mask] = self.rng.uniform(-1.0, 1.0, size=k).astype(np.float32)
                self.steps[mask] = 0
        return self._obs()

    def step(self, action: np.ndarray):
        u = np.clip(action.reshape(-1), -2.0, 2.0).astype(np.float32)
        g, m, l, dt = 10.0, 1.0, 1.0, 0.05
        th = ((self.theta + np.pi) % (2.0 * np.pi)) - np.pi
        costs = th**2 + 0.1 * (self.thdot**2) + 0.001 * (u**2)
        newthdot = self.thdot + (3.0 * g / (2.0 * l) * np.sin(th) + 3.0 / (m * l**2) * u) * dt
        newthdot = np.clip(newthdot, -8.0, 8.0)
        newth = th + newthdot * dt

        self.theta = newth.astype(np.float32)
        self.thdot = newthdot.astype(np.float32)
        self.steps += 1
        truncated = self.steps >= self.max_steps
        terminated = np.zeros(self.num_envs, dtype=bool)
        next_obs = self._obs()
        reward = (-costs).astype(np.float32)

        if np.any(truncated):
            self.reset(truncated)
        return next_obs, reward, terminated, truncated


class VectorMultiTaskReach:
    """8-task heterogeneous 2D point-mass continuous control with nonlinear drift & obstacles.

    Tasks differ in dynamics (mass, nonlinear swirl/wind, control gain) and target locations:
      - Tasks 0-3: easy (low drift, standard gain)
      - Tasks 4-7: hard (strong nonlinear swirl + reversed/scaled gain + further targets)
    Observation: [x, y, vx, vy, gx, gy, task_one_hot (8)] -> dim 14.
    Action: [fx, fy] in [-1, 1]^2.
    Stratum ID = task_id in {0..7}.
    """

    def __init__(self, num_envs: int, seed: int = 0, max_steps: int = 100):
        self.num_envs = num_envs
        self.max_steps = max_steps
        self.num_tasks = 8
        self.num_strata = 8
        self.obs_dim = 6 + self.num_tasks
        self.act_dim = 2
        self.act_limit = 1.0
        self.rng = np.random.default_rng(seed)

        # Task-specific physics (fixed across seeds)
        angles = np.linspace(0, 2 * np.pi, self.num_tasks, endpoint=False)
        radii = np.array([0.8, 0.8, 0.8, 0.8, 1.5, 1.5, 1.5, 1.5], dtype=np.float32)
        self.goals = np.stack([radii * np.cos(angles), radii * np.sin(angles)], axis=-1).astype(np.float32)
        self.swirl = np.array([0.0, 0.0, 0.1, -0.1, 0.9, -0.9, 1.2, -1.2], dtype=np.float32)
        self.gain = np.array([1.0, 1.0, 1.0, 1.0, -0.8, 0.6, -0.7, 0.5], dtype=np.float32)
        self.drag = np.array([0.2, 0.2, 0.2, 0.2, 0.05, 0.05, 0.05, 0.05], dtype=np.float32)

        self.task_ids = (np.arange(num_envs) % self.num_tasks).astype(np.int64)
        self.pos = np.zeros((num_envs, 2), dtype=np.float32)
        self.vel = np.zeros((num_envs, 2), dtype=np.float32)
        self.steps = np.zeros(num_envs, dtype=np.int32)
        self.reset()

    def _obs(self) -> np.ndarray:
        oh = np.eye(self.num_tasks, dtype=np.float32)[self.task_ids]
        g = self.goals[self.task_ids]
        return np.concatenate([self.pos, self.vel, g, oh], axis=-1).astype(np.float32)

    def stratum_id(self, obs: np.ndarray) -> np.ndarray:
        return np.argmax(obs[:, 6:], axis=-1).astype(np.int64)

    def reset(self, mask: np.ndarray | None = None) -> np.ndarray:
        if mask is None:
            self.pos = self.rng.uniform(-0.3, 0.3, size=(self.num_envs, 2)).astype(np.float32)
            self.vel[:] = 0.0
            self.steps[:] = 0
        else:
            k = int(mask.sum())
            if k > 0:
                self.pos[mask] = self.rng.uniform(-0.3, 0.3, size=(k, 2)).astype(np.float32)
                self.vel[mask] = 0.0
                self.steps[mask] = 0
        return self._obs()

    def step(self, action: np.ndarray):
        a = np.clip(action, -1.0, 1.0).astype(np.float32)
        dt = 0.1
        g = self.gain[self.task_ids, None]
        sw = self.swirl[self.task_ids]
        dr = self.drag[self.task_ids, None]

        # Nonlinear swirl force perpendicular to position
        swirl_f = np.stack([-self.pos[:, 1] * sw, self.pos[:, 0] * sw], axis=-1)
        acc = g * a + swirl_f - dr * self.vel
        self.vel = np.clip(self.vel + acc * dt, -3.0, 3.0)
        self.pos = np.clip(self.pos + self.vel * dt, -2.5, 2.5)
        self.steps += 1

        goal = self.goals[self.task_ids]
        dist = np.linalg.norm(self.pos - goal, axis=-1)
        reward = (-dist - 0.05 * np.sum(a**2, axis=-1) + (dist < 0.15).astype(np.float32) * 1.0).astype(np.float32)

        truncated = self.steps >= self.max_steps
        terminated = np.zeros(self.num_envs, dtype=bool)
        next_obs = self._obs()
        if np.any(truncated):
            self.reset(truncated)
        return next_obs, reward, terminated, truncated


# ---------------------------------------------------------------------------
# Replay Buffers (Uniform, Truncated Geometric, O(1) Theta-Variance Stratified)
# ---------------------------------------------------------------------------


def geometric_sample_indices(
    size: int, batch_size: int, alpha: float, capacity: int, rng: np.random.Generator
) -> np.ndarray:
    """Algorithm 1 from Korniak et al. (arXiv:2605.10236), O(1) inverse-CDF."""
    if size <= 1 or alpha <= 0.0:
        return rng.integers(0, max(1, size), size=batch_size)
    k = alpha / max(1, capacity - 1)
    base = 2.0**k
    Z = (base**size - 1.0) / (base - 1.0)
    r = rng.uniform(0.0, Z, size=batch_size)
    idx = np.log2(1.0 + r * (base - 1.0)) / k - 1.0
    return np.clip(np.floor(idx).astype(np.int64), 0, size - 1)


class FlatReplayBuffer:
    """FIFO replay buffer supporting Uniform and Truncated Geometric sampling."""

    def __init__(self, capacity: int, obs_dim: int, act_dim: int, mode: str = "uniform", alpha: float = 10.0, seed: int = 0):
        self.capacity = capacity
        self.mode = mode
        self.alpha = alpha
        self.rng = np.random.default_rng(seed)

        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros((capacity, 1), dtype=np.float32)
        self.done = np.zeros((capacity, 1), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add_batch(self, obs, act, rew, next_obs, done, strata=None):
        n = obs.shape[0]
        idxs = (np.arange(n) + self.ptr) % self.capacity
        self.obs[idxs] = obs
        self.act[idxs] = act
        self.rew[idxs, 0] = rew
        self.next_obs[idxs] = next_obs
        self.done[idxs, 0] = done.astype(np.float32)
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.capacity, self.size + n)

    def sample(self, batch_size: int):
        if self.mode == "uniform":
            age_idx = self.rng.integers(0, self.size, size=batch_size)
        elif self.mode == "trunc_geom":
            age_idx = geometric_sample_indices(self.size, batch_size, self.alpha, self.capacity, self.rng)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

        # Convert age index (0=oldest, size-1=newest) to circular buffer index
        offset = self.ptr if self.size == self.capacity else 0
        buf_idx = (age_idx + offset) % self.capacity
        return (
            self.obs[buf_idx],
            self.act[buf_idx],
            self.rew[buf_idx],
            self.next_obs[buf_idx],
            self.done[buf_idx],
            None,
        )

    def update_stratum_variances(self, strata, values):
        pass

    def stats(self) -> tuple[float, float]:
        """Return (expected_recency mu_t, sampling_entropy H(p_t) in nats)."""
        n = self.size
        if n <= 1:
            return 0.5, 0.0
        if self.mode == "uniform":
            return 0.5, math.log(n)
        k = self.alpha / max(1, self.capacity - 1)
        i = np.arange(n, dtype=np.float64)
        logw = k * math.log(2.0) * i
        logw -= logw.max()
        p = np.exp(logw)
        p /= p.sum()
        mu = float(np.sum(p * (i / (n - 1))))
        H = float(-np.sum(p * np.log(p + 1e-15)))
        return mu, H


class StratifiedThetaVarReplayBuffer:
    """Coarse O(1) stratified replay buffer with tempered Neyman allocation on theta-variance.

    Each stratum h in {0..H-1} maintains its own FIFO sub-buffer.
    During each gradient update, only the sampled mini-batch's theta-variance scores
    are used to update an EMA sigma_h per stratum (zero full-buffer scans).
    Stratum sampling probability:
        q_h = (1 - eps_mix) * [w_h * (sigma_h + floor)^beta / Z] + eps_mix * w_h
    Within each stratum, transitions are drawn either uniformly ('theta_strat')
    or via Truncated Geometric ('theta_strat_tg').
    """

    def __init__(
        self,
        capacity: int,
        obs_dim: int,
        act_dim: int,
        num_strata: int = 8,
        within_mode: str = "uniform",
        alpha: float = 10.0,
        beta: float = 0.75,
        eps_mix: float = 0.15,
        ema_decay: float = 0.95,
        seed: int = 0,
    ):
        self.capacity = capacity
        self.num_strata = num_strata
        self.stratum_cap = max(64, capacity // num_strata)
        self.within_mode = within_mode
        self.alpha = alpha
        self.beta = beta
        self.eps_mix = eps_mix
        self.ema_decay = ema_decay
        self.rng = np.random.default_rng(seed)

        self.obs = np.zeros((num_strata, self.stratum_cap, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((num_strata, self.stratum_cap, obs_dim), dtype=np.float32)
        self.act = np.zeros((num_strata, self.stratum_cap, act_dim), dtype=np.float32)
        self.rew = np.zeros((num_strata, self.stratum_cap, 1), dtype=np.float32)
        self.done = np.zeros((num_strata, self.stratum_cap, 1), dtype=np.float32)
        self.step_ts = np.zeros((num_strata, self.stratum_cap), dtype=np.int64)

        self.ptr = np.zeros(num_strata, dtype=np.int64)
        self.sizes = np.zeros(num_strata, dtype=np.int64)
        self.global_step = 0
        self.ema_std = np.ones(num_strata, dtype=np.float64)
        self.ema_init = np.zeros(num_strata, dtype=bool)

    @property
    def size(self) -> int:
        return int(self.sizes.sum())

    def add_batch(self, obs, act, rew, next_obs, done, strata):
        n = obs.shape[0]
        self.global_step += 1
        for h in range(self.num_strata):
            mask = strata == h
            k = int(mask.sum())
            if k == 0:
                continue
            idxs = (np.arange(k) + self.ptr[h]) % self.stratum_cap
            self.obs[h, idxs] = obs[mask]
            self.act[h, idxs] = act[mask]
            self.rew[h, idxs, 0] = rew[mask]
            self.next_obs[h, idxs] = next_obs[mask]
            self.done[h, idxs, 0] = done[mask].astype(np.float32)
            self.step_ts[h, idxs] = self.global_step
            self.ptr[h] = (self.ptr[h] + k) % self.stratum_cap
            self.sizes[h] = min(self.stratum_cap, self.sizes[h] + k)

    def _stratum_probs(self) -> np.ndarray:
        nonempty = self.sizes > 0
        w = self.sizes.astype(np.float64)
        total = w.sum()
        if total <= 0:
            return np.ones(self.num_strata) / self.num_strata
        w /= total

        med = float(np.median(self.ema_std[nonempty])) if np.any(nonempty) else 1.0
        floor = 0.05 * max(med, 1e-6)
        raw = w * ((self.ema_std + floor) ** self.beta)
        raw[~nonempty] = 0.0
        s = raw.sum()
        if s <= 0:
            return w
        q_neyman = raw / s
        return (1.0 - self.eps_mix) * q_neyman + self.eps_mix * w

    def sample(self, batch_size: int):
        q = self._stratum_probs()
        chosen_h = self.rng.choice(self.num_strata, size=batch_size, p=q)

        obs_b = np.empty((batch_size, self.obs.shape[-1]), dtype=np.float32)
        act_b = np.empty((batch_size, self.act.shape[-1]), dtype=np.float32)
        rew_b = np.empty((batch_size, 1), dtype=np.float32)
        next_obs_b = np.empty((batch_size, self.next_obs.shape[-1]), dtype=np.float32)
        done_b = np.empty((batch_size, 1), dtype=np.float32)

        for h in range(self.num_strata):
            mask = chosen_h == h
            k = int(mask.sum())
            if k == 0:
                continue
            sz = int(self.sizes[h])
            if self.within_mode == "uniform":
                age_idx = self.rng.integers(0, sz, size=k)
            else:
                age_idx = geometric_sample_indices(sz, k, self.alpha, self.stratum_cap, self.rng)
            offset = int(self.ptr[h]) if sz == self.stratum_cap else 0
            buf_idx = (age_idx + offset) % self.stratum_cap
            obs_b[mask] = self.obs[h, buf_idx]
            act_b[mask] = self.act[h, buf_idx]
            rew_b[mask] = self.rew[h, buf_idx]
            next_obs_b[mask] = self.next_obs[h, buf_idx]
            done_b[mask] = self.done[h, buf_idx]

        return obs_b, act_b, rew_b, next_obs_b, done_b, chosen_h

    def update_stratum_variances(self, strata: np.ndarray, values: np.ndarray):
        """Update per-stratum theta-variance EMA using only the current mini-batch."""
        for h in range(self.num_strata):
            mask = strata == h
            if np.any(mask):
                val = float(np.mean(values[mask]))
                if not self.ema_init[h]:
                    self.ema_std[h] = val
                    self.ema_init[h] = True
                else:
                    self.ema_std[h] = self.ema_decay * self.ema_std[h] + (1.0 - self.ema_decay) * val

    def stats(self) -> tuple[float, float]:
        """Compute exact (expected_recency_approx, sampling_entropy H(p_t))."""
        q = self._stratum_probs()
        H = 0.0
        mu = 0.0
        for h in range(self.num_strata):
            sz = int(self.sizes[h])
            if sz == 0 or q[h] <= 0:
                continue
            if self.within_mode == "uniform":
                H_within = math.log(sz)
                mu_within = 0.5
            else:
                k = self.alpha / max(1, self.stratum_cap - 1)
                i = np.arange(sz, dtype=np.float64)
                logw = k * math.log(2.0) * i
                logw -= logw.max()
                p = np.exp(logw)
                p /= p.sum()
                H_within = float(-np.sum(p * np.log(p + 1e-15)))
                mu_within = float(np.sum(p * (i / max(1, sz - 1))))
            H += q[h] * (-math.log(q[h] + 1e-15) + H_within)
            mu += q[h] * mu_within
        return mu, H


# ---------------------------------------------------------------------------
# Compact TD3 Agent
# ---------------------------------------------------------------------------


class Actor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, act_limit: float, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, act_dim),
            nn.Tanh(),
        )
        self.act_limit = act_limit

    def forward(self, x):
        return self.net(x) * self.act_limit


class TwinCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 128):
        super().__init__()
        self.q1 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x, a):
        xa = torch.cat([x, a], dim=-1)
        return self.q1(xa), self.q2(xa)


@dataclass
class RunConfig:
    env_name: str
    sampler: str
    seed: int
    total_env_steps: int
    num_envs: int
    utd: float  # gradient updates per environment step
    batch_size: int
    buffer_capacity: int = 50_000
    eval_every: int = 2_000
    alpha: float = 10.0
    beta: float = 0.75
    eps_mix: float = 0.15


def make_env(name: str, num_envs: int, seed: int):
    if name.startswith("pendulum"):
        return VectorPendulum(num_envs=num_envs, seed=seed)
    elif name.startswith("multitask"):
        return VectorMultiTaskReach(num_envs=num_envs, seed=seed)
    raise ValueError(name)


@torch.no_grad()
def evaluate(actor: Actor, env_name: str, seed: int, episodes: int = 16) -> float:
    env = make_env(env_name, num_envs=episodes, seed=seed + 10_000)
    obs = env.reset()
    returns = np.zeros(episodes, dtype=np.float64)
    for _ in range(env.max_steps):
        act = actor(torch.as_tensor(obs, dtype=torch.float32)).numpy()
        obs, rew, _, _ = env.step(act)
        returns += rew
    return float(returns.mean())


def run_td3(cfg: RunConfig) -> dict:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    env = make_env(cfg.env_name, num_envs=cfg.num_envs, seed=cfg.seed)
    actor = Actor(env.obs_dim, env.act_dim, env.act_limit)
    actor_targ = Actor(env.obs_dim, env.act_dim, env.act_limit)
    actor_targ.load_state_dict(actor.state_dict())

    critic = TwinCritic(env.obs_dim, env.act_dim)
    critic_targ = TwinCritic(env.obs_dim, env.act_dim)
    critic_targ.load_state_dict(critic.state_dict())

    actor_opt = torch.optim.Adam(actor.parameters(), lr=1e-3)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=1e-3)

    if cfg.sampler in ("uniform", "trunc_geom"):
        buf = FlatReplayBuffer(
            cfg.buffer_capacity, env.obs_dim, env.act_dim, mode=cfg.sampler, alpha=cfg.alpha, seed=cfg.seed
        )
    elif cfg.sampler == "theta_strat":
        buf = StratifiedThetaVarReplayBuffer(
            cfg.buffer_capacity,
            env.obs_dim,
            env.act_dim,
            num_strata=env.num_strata,
            within_mode="uniform",
            alpha=cfg.alpha,
            beta=cfg.beta,
            eps_mix=cfg.eps_mix,
            seed=cfg.seed,
        )
    elif cfg.sampler == "theta_strat_tg":
        buf = StratifiedThetaVarReplayBuffer(
            cfg.buffer_capacity,
            env.obs_dim,
            env.act_dim,
            num_strata=env.num_strata,
            within_mode="trunc_geom",
            alpha=cfg.alpha,
            beta=cfg.beta,
            eps_mix=cfg.eps_mix,
            seed=cfg.seed,
        )
    else:
        raise ValueError(f"Unknown sampler: {cfg.sampler}")

    obs = env.reset()
    env_steps = 0
    grad_steps = 0
    grad_credit = 0.0
    warmup_steps = max(512, cfg.batch_size * 4)
    gamma = 0.99
    tau = 0.005
    expl_noise = 0.1 * env.act_limit
    policy_noise = 0.2 * env.act_limit
    noise_clip = 0.5 * env.act_limit

    eval_points = []
    next_eval = cfg.eval_every
    t0 = time.perf_counter()

    while env_steps < cfg.total_env_steps:
        if env_steps < warmup_steps:
            act = rng.uniform(-env.act_limit, env.act_limit, size=(cfg.num_envs, env.act_dim)).astype(np.float32)
        else:
            with torch.no_grad():
                act = actor(torch.as_tensor(obs, dtype=torch.float32)).numpy()
            act = np.clip(act + rng.normal(0.0, expl_noise, size=act.shape), -env.act_limit, env.act_limit).astype(
                np.float32
            )

        strata = env.stratum_id(obs)
        next_obs, rew, term, _ = env.step(act)
        buf.add_batch(obs, act, rew, next_obs, term, strata=strata)
        obs = next_obs
        env_steps += cfg.num_envs

        if buf.size >= warmup_steps:
            grad_credit += cfg.num_envs * cfg.utd
            n_updates = int(grad_credit)
            grad_credit -= n_updates
            for _ in range(n_updates):
                grad_steps += 1
                ob, ac, rw, nob, dn, ch_strata = buf.sample(cfg.batch_size)
                ob_t = torch.as_tensor(ob)
                ac_t = torch.as_tensor(ac)
                rw_t = torch.as_tensor(rw)
                nob_t = torch.as_tensor(nob)
                dn_t = torch.as_tensor(dn)

                with torch.no_grad():
                    noise = torch.clamp(torch.randn_like(ac_t) * policy_noise, -noise_clip, noise_clip)
                    next_a = torch.clamp(actor_targ(nob_t) + noise, -env.act_limit, env.act_limit)
                    tq1, tq2 = critic_targ(nob_t, next_a)
                    target_q = rw_t + gamma * (1.0 - dn_t) * torch.min(tq1, tq2)

                q1, q2 = critic(ob_t, ac_t)
                critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
                critic_opt.zero_grad()
                critic_loss.backward()
                critic_opt.step()

                # Cheap O(1) theta-variance signal on the sampled mini-batch ONLY:
                # reuse twin-critic epistemic spread |Q1 - Q2| (zero extra forward pass)
                # and on actor steps also add policy parameter drift ||pi_theta(s) - pi_theta'(s)||
                if grad_steps % 2 == 0:
                    pi_a = actor(ob_t)
                    q1_pi, _ = critic(ob_t, pi_a)
                    actor_loss = -q1_pi.mean()
                    actor_opt.zero_grad()
                    actor_loss.backward()
                    actor_opt.step()

                    if ch_strata is not None:
                        with torch.no_grad():
                            pi_old = actor_targ(ob_t)
                            pol_var = torch.norm(pi_a.detach() - pi_old, dim=-1) / env.act_limit
                            q_spread = torch.abs(q1.detach() - q2.detach()).squeeze(-1) / (
                                torch.abs(target_q).squeeze(-1).mean() + 1.0
                            )
                            theta_var = (pol_var + q_spread).numpy()
                        buf.update_stratum_variances(ch_strata, theta_var)

                    with torch.no_grad():
                        for p, tp in zip(actor.parameters(), actor_targ.parameters()):
                            tp.data.mul_(1.0 - tau).add_(tau * p.data)
                        for p, tp in zip(critic.parameters(), critic_targ.parameters()):
                            tp.data.mul_(1.0 - tau).add_(tau * p.data)
                elif ch_strata is not None:
                    with torch.no_grad():
                        q_spread = torch.abs(q1.detach() - q2.detach()).squeeze(-1) / (
                            torch.abs(target_q).squeeze(-1).mean() + 1.0
                        )
                        buf.update_stratum_variances(ch_strata, q_spread.numpy())

        if env_steps >= next_eval:
            ret = evaluate(actor, cfg.env_name, cfg.seed)
            mu, H = buf.stats()
            eval_points.append({"step": env_steps, "return": ret, "mu": mu, "entropy": H})
            next_eval += cfg.eval_every

    elapsed = time.perf_counter() - t0
    rets = [p["return"] for p in eval_points]
    stratum_probs = buf._stratum_probs().tolist() if hasattr(buf, "_stratum_probs") else None
    return {
        "env": cfg.env_name,
        "sampler": cfg.sampler,
        "seed": cfg.seed,
        "auc": float(np.mean(rets)),
        "final": float(rets[-1]),
        "elapsed_s": elapsed,
        "final_mu": eval_points[-1]["mu"],
        "final_entropy": eval_points[-1]["entropy"],
        "stratum_probs": stratum_probs,
        "curve": eval_points,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out", type=str, default="results/replay_theta_var.json")
    args = parser.parse_args()

    samplers = ["uniform", "trunc_geom", "theta_strat", "theta_strat_tg"]
    benchmarks = [
        # Low replay-volume parallel simulation (UTD=1/8, 64k env steps = 8k grad steps)
        dict(
            env_name="pendulum_low_utd",
            total_env_steps=64_000 if not args.quick else 32_000,
            num_envs=16,
            utd=1 / 8,
            batch_size=64,
            buffer_capacity=64_000 if not args.quick else 32_000,
            eval_every=4_000,
        ),
        # High replay-volume single-env control (UTD=1.0, 14k env steps = 14k grad steps)
        dict(
            env_name="pendulum_high_utd",
            total_env_steps=14_000 if not args.quick else 8_000,
            num_envs=1,
            utd=1.0,
            batch_size=128,
            buffer_capacity=14_000 if not args.quick else 8_000,
            eval_every=2_000,
        ),
        # Multi-task heterogeneous low-replay-volume control (UTD=1/8, 80k env steps = 10k grad steps)
        dict(
            env_name="multitask_reach",
            total_env_steps=80_000 if not args.quick else 40_000,
            num_envs=16,
            utd=1 / 8,
            batch_size=64,
            buffer_capacity=80_000 if not args.quick else 40_000,
            eval_every=4_000,
        ),
    ]

    all_results = []
    for b in benchmarks:
        print(f"\n=== {b['env_name']} (envs={b['num_envs']}, UTD={b['utd']}, batch={b['batch_size']}) ===")
        for s in samplers:
            runs = []
            for seed in range(args.seeds):
                cfg = RunConfig(sampler=s, seed=seed, **b)
                res = run_td3(cfg)
                runs.append(res)
                all_results.append(res)
            aucs = [r["auc"] for r in runs]
            finals = [r["final"] for r in runs]
            times = [r["elapsed_s"] for r in runs]
            ents = [r["final_entropy"] for r in runs]
            mus = [r["final_mu"] for r in runs]
            print(
                f"  {s:15s} | AUC: {np.mean(aucs):8.2f} +/- {np.std(aucs):6.2f} "
                f"| Final: {np.mean(finals):8.2f} | Time: {np.mean(times):5.2f}s "
                f"| mu: {np.mean(mus):.2f} | H: {np.mean(ents):.2f}"
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
