"""CleanRL-style TD3 MuJoCo replay benchmark reproducing Figures 3-5 of arXiv:2605.10236.

Compares 7 replay samplers on Gymnasium MuJoCo tasks (HalfCheetah-v5, Hopper-v5, Walker2d-v5):
  1. uniform           : FIFO uniform replay
  2. trunc_geom        : Truncated Geometric (Korniak et al. 2026, Alg. 1, alpha=10)
  3. ere               : Emphasizing Recent Experience (Wang & Ross 2019, eta=0.996)
  4. per               : Prioritized Experience Replay (SumTree O(log N), alpha=0.6, beta 0.4->1.0)
  5. theta_strat_state : Coarse O(1) theta-variance stratified replay over H=16 state-LSH strata
                         (RMS second-moment EMA + 1-draw warmup + entropy floor eps_mix=0.15)
  6. theta_strat_age   : Coarse O(1) theta-variance stratified replay over H=16 buffer-age strata
                         (learns the recency weighting adaptively from theta-variance!)
  7. random_q          : ESS-matched random stratum weights control

Metrics logged:
  - Eval return curve, AUC, Final return
  - Expected recency mu_t and sampling entropy H(p_t)
  - Wall-clock component breakdown (sampling, NN update, priority update)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# SumTree for O(log N) PER
# ---------------------------------------------------------------------------


class SumTree:
    """Binary sum tree for O(log N) Prioritized Experience Replay."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity, dtype=np.float64)
        self.max_priority = 1.0

    def update(self, idx: int, priority: float):
        p = float(max(priority, 1e-6))
        if p > self.max_priority:
            self.max_priority = p
        pos = idx + self.capacity
        diff = p - self.tree[pos]
        self.tree[pos] = p
        pos >>= 1
        while pos >= 1:
            self.tree[pos] += diff
            pos >>= 1

    def update_batch(self, idxs: np.ndarray, priorities: np.ndarray):
        for i, p in zip(idxs.tolist(), priorities.tolist()):
            self.update(i, p)

    def total(self) -> float:
        return float(self.tree[1])

    def sample(self, batch_size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        total = self.total()
        seg = total / batch_size
        targets = (np.arange(batch_size) + rng.random(batch_size)) * seg
        idxs = np.empty(batch_size, dtype=np.int64)
        probs = np.empty(batch_size, dtype=np.float64)
        tree = self.tree
        cap = self.capacity
        for b, s in enumerate(targets.tolist()):
            pos = 1
            while pos < cap:
                left = pos << 1
                if s <= tree[left]:
                    pos = left
                else:
                    s -= tree[left]
                    pos = left + 1
            data_idx = pos - cap
            idxs[b] = data_idx
            probs[b] = tree[pos] / max(total, 1e-12)
        return idxs, probs


# ---------------------------------------------------------------------------
# Replay Buffers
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
    """FIFO buffer supporting: uniform, trunc_geom, ere, per, theta_strat_age, random_q."""

    def __init__(
        self,
        capacity: int,
        obs_dim: int,
        act_dim: int,
        mode: str = "uniform",
        alpha: float = 10.0,
        per_alpha: float = 0.6,
        ere_eta: float = 0.996,
        num_strata: int = 16,
        eps_mix: float = 0.15,
        ema_decay: float = 0.95,
        seed: int = 0,
    ):
        self.capacity = capacity
        self.mode = mode
        self.alpha = alpha
        self.per_alpha = per_alpha
        self.ere_eta = ere_eta
        self.num_strata = num_strata
        self.eps_mix = eps_mix
        self.ema_decay = ema_decay
        self.rng = np.random.default_rng(seed)

        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros((capacity, 1), dtype=np.float32)
        self.done = np.zeros((capacity, 1), dtype=np.float32)
        self.ptr = 0
        self.size = 0

        self.tree = SumTree(capacity) if mode == "per" else None
        self.ere_step = 0
        self.ere_horizon = 1000

        # For theta_strat_age and random_q (H=16 age buckets, O(1) direct indexing!)
        self.ema_m2 = np.ones(num_strata, dtype=np.float64)
        self.ema_init = np.zeros(num_strata, dtype=bool)
        if mode == "random_q":
            # Fixed random weights with moderate concentration (~ESS 0.75-0.85)
            raw = self.rng.dirichlet(np.ones(num_strata) * 2.5)
            self.fixed_q = (1.0 - eps_mix) * raw + eps_mix * (1.0 / num_strata)
        else:
            self.fixed_q = None

    def add(self, obs, act, rew, next_obs, done):
        idx = self.ptr
        self.obs[idx] = obs
        self.act[idx] = act
        self.rew[idx, 0] = rew
        self.next_obs[idx] = next_obs
        self.done[idx, 0] = float(done)
        if self.tree is not None:
            self.tree.update(idx, self.tree.max_priority**self.per_alpha)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.capacity, self.size + 1)

    def _age_stratum_probs(self) -> np.ndarray:
        H = self.num_strata
        w = np.full(H, 1.0 / H, dtype=np.float64)
        if self.mode == "random_q":
            return self.fixed_q
        if not np.all(self.ema_init):
            # 1-draw-per-stratum warmup: boost unvisited strata
            unvisited = ~self.ema_init
            q = np.where(unvisited, 1.0 / max(1, int(unvisited.sum())), 0.0)
            return q
        rms = np.sqrt(np.maximum(self.ema_m2, 1e-12))
        med = float(np.median(rms))
        floor = 0.05 * max(med, 1e-6)
        raw = w * (rms + floor)
        q_neyman = raw / raw.sum()
        return (1.0 - self.eps_mix) * q_neyman + self.eps_mix * w

    def sample(self, batch_size: int, beta_is: float = 0.4):
        offset = self.ptr if self.size == self.capacity else 0
        is_weights = np.ones((batch_size, 1), dtype=np.float32)
        meta = None

        if self.mode == "uniform":
            age_idx = self.rng.integers(0, self.size, size=batch_size)
            buf_idx = (age_idx + offset) % self.capacity
        elif self.mode == "trunc_geom":
            age_idx = geometric_sample_indices(self.size, batch_size, self.alpha, self.capacity, self.rng)
            buf_idx = (age_idx + offset) % self.capacity
        elif self.mode == "ere":
            # Wang & Ross (2019): c_k = max(N * eta^(k * 1000 / K), c_min)
            c_min = min(self.size, 10 * batch_size)
            k_mod = self.ere_step % self.ere_horizon
            c_k = int(max(self.size * (self.ere_eta ** (k_mod * 1000.0 / self.ere_horizon)), c_min))
            c_k = max(1, min(self.size, c_k))
            age_idx = self.rng.integers(self.size - c_k, self.size, size=batch_size)
            buf_idx = (age_idx + offset) % self.capacity
            self.ere_step += 1
        elif self.mode == "per":
            buf_idx, probs = self.tree.sample(batch_size, self.rng)
            w = (self.size * probs) ** (-beta_is)
            w /= max(float(w.max()), 1e-12)
            is_weights = w.astype(np.float32)[:, None]
            meta = buf_idx
        elif self.mode in ("theta_strat_age", "random_q"):
            H = self.num_strata
            q = self._age_stratum_probs()
            chosen_h = self.rng.choice(H, size=batch_size, p=q)
            # Vectorized O(1) uniform draw inside each age slice!
            edges = np.linspace(0, self.size, H + 1, dtype=np.int64)
            lo = edges[chosen_h]
            hi = np.maximum(edges[chosen_h + 1], lo + 1)
            age_idx = lo + (self.rng.random(batch_size) * (hi - lo)).astype(np.int64)
            age_idx = np.clip(age_idx, 0, self.size - 1)
            buf_idx = (age_idx + offset) % self.capacity
            meta = chosen_h
        else:
            raise ValueError(self.mode)

        return (
            self.obs[buf_idx],
            self.act[buf_idx],
            self.rew[buf_idx],
            self.next_obs[buf_idx],
            self.done[buf_idx],
            is_weights,
            meta,
        )

    def update_priorities(self, meta, td_errors: np.ndarray, theta_var: np.ndarray | None = None):
        if self.mode == "per" and meta is not None:
            prios = (np.abs(td_errors) + 1e-5) ** self.per_alpha
            self.tree.update_batch(meta, prios)
        elif self.mode == "theta_strat_age" and meta is not None and theta_var is not None:
            sq = theta_var.astype(np.float64) ** 2
            # Vectorized per-stratum mean of squared theta-var (RMS second moment)
            counts = np.bincount(meta, minlength=self.num_strata)
            sums = np.bincount(meta, weights=sq, minlength=self.num_strata)
            hit = counts > 0
            means = np.divide(sums, counts, out=np.zeros_like(sums), where=hit)
            first = hit & (~self.ema_init)
            self.ema_m2[first] = means[first]
            self.ema_init[first] = True
            upd = hit & (~first)
            self.ema_m2[upd] = self.ema_decay * self.ema_m2[upd] + (1.0 - self.ema_decay) * means[upd]

    def stats(self) -> tuple[float, float]:
        """Return (expected_recency mu_t, sampling_entropy H(p_t) in nats)."""
        n = self.size
        if n <= 1:
            return 0.5, 0.0
        if self.mode == "uniform":
            return 0.5, math.log(n)
        if self.mode == "trunc_geom":
            k = self.alpha / max(1, self.capacity - 1)
            i = np.arange(n, dtype=np.float64)
            logw = k * math.log(2.0) * i
            logw -= logw.max()
            p = np.exp(logw)
            p /= p.sum()
            return float(np.sum(p * (i / (n - 1)))), float(-np.sum(p * np.log(p + 1e-15)))
        if self.mode == "ere":
            # Average ERE distribution over one horizon cycle
            c_min = min(n, 10 * 64)
            ks = np.linspace(0, self.ere_horizon - 1, 20)
            cs = np.maximum(n * (self.ere_eta ** (ks * 1000.0 / self.ere_horizon)), c_min)
            mu = float(np.mean(1.0 - cs / (2.0 * n)))
            H = float(np.mean(np.log(np.maximum(cs, 1.0))))
            return mu, H
        if self.mode == "per":
            p = self.tree.tree[self.capacity : self.capacity + n].copy()
            s = p.sum()
            if s <= 0:
                return 0.5, math.log(n)
            p /= s
            offset = self.ptr if self.size == self.capacity else 0
            # Reorder to age order
            p_age = np.roll(p, -offset) if offset else p
            i = np.arange(n, dtype=np.float64) / (n - 1)
            return float(np.sum(p_age * i)), float(-np.sum(p_age * np.log(p_age + 1e-15)))
        if self.mode in ("theta_strat_age", "random_q"):
            H = self.num_strata
            q = self._age_stratum_probs()
            edges = np.linspace(0, n, H + 1, dtype=np.int64)
            szs = np.maximum(edges[1:] - edges[:-1], 1)
            mids = 0.5 * (edges[:-1] + edges[1:] - 1) / max(1, n - 1)
            mu = float(np.sum(q * mids))
            ent = float(np.sum(q * (-np.log(q + 1e-15) + np.log(szs))))
            return mu, ent
        return 0.5, math.log(n)


class StateStratifiedReplayBuffer:
    """Coarse O(1) theta-variance stratified replay over H=16 state-space LSH strata.

    Supports within_alpha=0.0 (uniform within stratum) or within_alpha>0 (mild
    Truncated Geometric recency within each state stratum).
    """

    def __init__(
        self,
        capacity: int,
        obs_dim: int,
        act_dim: int,
        n_bits: int = 4,
        within_alpha: float = 0.0,
        eps_mix: float = 0.15,
        ema_decay: float = 0.95,
        seed: int = 0,
    ):
        self.capacity = capacity
        self.num_strata = 1 << n_bits
        self.n_bits = n_bits
        self.within_alpha = within_alpha
        self.stratum_cap = max(256, (capacity * 2) // self.num_strata)
        self.eps_mix = eps_mix
        self.ema_decay = ema_decay
        self.rng = np.random.default_rng(seed)

        # Fixed random hyperplanes for O(1) state-space SimHash
        self.proj = self.rng.standard_normal((obs_dim, n_bits)).astype(np.float32)
        self.bit_weights = (1 << np.arange(n_bits, dtype=np.int64))
        self.obs_mean = np.zeros(obs_dim, dtype=np.float32)
        self.obs_m2 = np.ones(obs_dim, dtype=np.float32)
        self.obs_count = 0

        self.obs = np.zeros((self.num_strata, self.stratum_cap, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((self.num_strata, self.stratum_cap, obs_dim), dtype=np.float32)
        self.act = np.zeros((self.num_strata, self.stratum_cap, act_dim), dtype=np.float32)
        self.rew = np.zeros((self.num_strata, self.stratum_cap, 1), dtype=np.float32)
        self.done = np.zeros((self.num_strata, self.stratum_cap, 1), dtype=np.float32)
        self.ptr = np.zeros(self.num_strata, dtype=np.int64)
        self.sizes = np.zeros(self.num_strata, dtype=np.int64)

        self.ema_m2 = np.ones(self.num_strata, dtype=np.float64)
        self.ema_init = np.zeros(self.num_strata, dtype=bool)

    @property
    def size(self) -> int:
        return int(self.sizes.sum())

    def _stratum_of(self, obs: np.ndarray) -> int:
        # Update running mean/std during early exploration only (first 5k steps) so strata stabilize
        if self.obs_count < 5000:
            self.obs_count += 1
            delta = obs - self.obs_mean
            self.obs_mean += delta / self.obs_count
            self.obs_m2 += delta * (obs - self.obs_mean)
        std = np.sqrt(self.obs_m2 / max(1, self.obs_count)) + 1e-3
        z = (obs - self.obs_mean) / std
        bits = (z @ self.proj >= 0.0).astype(np.int64)
        return int(bits @ self.bit_weights)

    def add(self, obs, act, rew, next_obs, done):
        h = self._stratum_of(obs)
        idx = int(self.ptr[h])
        self.obs[h, idx] = obs
        self.act[h, idx] = act
        self.rew[h, idx, 0] = rew
        self.next_obs[h, idx] = next_obs
        self.done[h, idx, 0] = float(done)
        self.ptr[h] = (idx + 1) % self.stratum_cap
        if self.sizes[h] < self.stratum_cap:
            self.sizes[h] += 1

    def _stratum_probs(self) -> np.ndarray:
        nonempty = self.sizes > 0
        w = self.sizes.astype(np.float64)
        w /= max(w.sum(), 1.0)
        unvisited = nonempty & (~self.ema_init)
        if np.any(unvisited):
            q = np.where(unvisited, 1.0 / int(unvisited.sum()), 0.0)
            return q
        rms = np.sqrt(np.maximum(self.ema_m2, 1e-12))
        med = float(np.median(rms[nonempty])) if np.any(nonempty) else 1.0
        floor = 0.05 * max(med, 1e-6)
        raw = w * (rms + floor)
        raw[~nonempty] = 0.0
        q_neyman = raw / max(raw.sum(), 1e-12)
        return (1.0 - self.eps_mix) * q_neyman + self.eps_mix * w

    def sample(self, batch_size: int, beta_is: float = 0.4):
        q = self._stratum_probs()
        chosen_h = self.rng.choice(self.num_strata, size=batch_size, p=q)
        szs = self.sizes[chosen_h]
        if self.within_alpha <= 0.0:
            age_idxs = (self.rng.random(batch_size) * szs).astype(np.int64)
        else:
            # Vectorized O(1) Truncated Geometric within each chosen state stratum
            k = self.within_alpha / max(1, self.stratum_cap - 1)
            base = 2.0**k
            Z = (base**szs - 1.0) / (base - 1.0)
            r = self.rng.random(batch_size) * Z
            age_idxs = np.floor(np.log2(1.0 + r * (base - 1.0)) / k - 1.0).astype(np.int64)
            age_idxs = np.clip(age_idxs, 0, np.maximum(szs - 1, 0))
        offsets = np.where(szs == self.stratum_cap, self.ptr[chosen_h], 0)
        idxs = (age_idxs + offsets) % self.stratum_cap
        # Vectorized 2D fancy indexing — true O(1) with zero Python loop!
        return (
            self.obs[chosen_h, idxs],
            self.act[chosen_h, idxs],
            self.rew[chosen_h, idxs],
            self.next_obs[chosen_h, idxs],
            self.done[chosen_h, idxs],
            np.ones((batch_size, 1), dtype=np.float32),
            chosen_h,
        )

    def update_priorities(self, meta, td_errors: np.ndarray, theta_var: np.ndarray | None = None):
        if meta is None or theta_var is None:
            return
        sq = theta_var.astype(np.float64) ** 2
        counts = np.bincount(meta, minlength=self.num_strata)
        sums = np.bincount(meta, weights=sq, minlength=self.num_strata)
        hit = counts > 0
        means = np.divide(sums, counts, out=np.zeros_like(sums), where=hit)
        first = hit & (~self.ema_init)
        self.ema_m2[first] = means[first]
        self.ema_init[first] = True
        upd = hit & (~first)
        self.ema_m2[upd] = self.ema_decay * self.ema_m2[upd] + (1.0 - self.ema_decay) * means[upd]

    def stats(self) -> tuple[float, float]:
        q = self._stratum_probs()
        mask = (self.sizes > 0) & (q > 0)
        ent = float(np.sum(q[mask] * (-np.log(q[mask] + 1e-15) + np.log(self.sizes[mask]))))
        return 0.5, ent


# ---------------------------------------------------------------------------
# CleanRL TD3 Networks & Runner
# ---------------------------------------------------------------------------


class Actor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, act_scale: np.ndarray, act_bias: np.ndarray):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, act_dim),
            nn.Tanh(),
        )
        self.register_buffer("act_scale", torch.as_tensor(act_scale, dtype=torch.float32))
        self.register_buffer("act_bias", torch.as_tensor(act_bias, dtype=torch.float32))

    def forward(self, x):
        return self.net(x) * self.act_scale + self.act_bias


class TwinCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int):
        super().__init__()
        self.q1 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

    def forward(self, x, a):
        xa = torch.cat([x, a], dim=-1)
        return self.q1(xa), self.q2(xa)


@dataclass
class RunConfig:
    env_id: str
    sampler: str
    seed: int
    total_steps: int
    utd: float
    batch_size: int = 128
    buffer_capacity: int = 100_000
    learning_starts: int = 5_000
    eval_every: int = 10_000
    alpha: float = 10.0


@torch.no_grad()
def evaluate_policy(actor: Actor, env_id: str, seed: int, episodes: int = 5) -> float:
    env = gym.make(env_id)
    rets = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + 10_000 + ep)
        done = False
        total_r = 0.0
        while not done:
            act = actor(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy()
            obs, r, term, trunc, _ = env.step(act)
            total_r += float(r)
            done = term or trunc
        rets.append(total_r)
    env.close()
    return float(np.mean(rets))


def run_td3(cfg: RunConfig) -> dict:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    env = gym.make(cfg.env_id)
    obs_dim = int(np.prod(env.observation_space.shape))
    act_dim = int(np.prod(env.action_space.shape))
    act_high = env.action_space.high.astype(np.float32)
    act_low = env.action_space.low.astype(np.float32)
    act_scale = (act_high - act_low) / 2.0
    act_bias = (act_high + act_low) / 2.0

    actor = Actor(obs_dim, act_dim, act_scale, act_bias)
    actor_targ = Actor(obs_dim, act_dim, act_scale, act_bias)
    actor_targ.load_state_dict(actor.state_dict())

    critic = TwinCritic(obs_dim, act_dim)
    critic_targ = TwinCritic(obs_dim, act_dim)
    critic_targ.load_state_dict(critic.state_dict())

    actor_opt = torch.optim.Adam(actor.parameters(), lr=3e-4)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=3e-4)

    if cfg.sampler == "theta_strat_state":
        buf = StateStratifiedReplayBuffer(cfg.buffer_capacity, obs_dim, act_dim, within_alpha=0.0, seed=cfg.seed)
    elif cfg.sampler == "theta_strat_state_tg4":
        buf = StateStratifiedReplayBuffer(cfg.buffer_capacity, obs_dim, act_dim, within_alpha=4.0, seed=cfg.seed)
    else:
        buf = FlatReplayBuffer(
            cfg.buffer_capacity, obs_dim, act_dim, mode=cfg.sampler, alpha=cfg.alpha, seed=cfg.seed
        )

    obs, _ = env.reset(seed=cfg.seed)
    grad_steps = 0
    grad_credit = 0.0
    gamma = 0.99
    tau = 0.005

    sample_time = 0.0
    update_time = 0.0
    prio_time = 0.0
    eval_points = []
    t_start = time.perf_counter()

    for step in range(1, cfg.total_steps + 1):
        if step <= cfg.learning_starts:
            act = env.action_space.sample()
        else:
            with torch.no_grad():
                act = actor(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy()
            act = np.clip(act + rng.normal(0.0, 0.1 * act_scale, size=act_dim), act_low, act_high).astype(np.float32)

        next_obs, rew, term, trunc, _ = env.step(act)
        buf.add(obs, act, float(rew), next_obs, term)
        if term or trunc:
            obs, _ = env.reset()
        else:
            obs = next_obs

        if step > cfg.learning_starts:
            grad_credit += cfg.utd
            n_updates = int(grad_credit)
            grad_credit -= n_updates
            beta_is = 0.4 + 0.6 * (step - cfg.learning_starts) / max(1, cfg.total_steps - cfg.learning_starts)

            for _ in range(n_updates):
                grad_steps += 1
                ts0 = time.perf_counter()
                ob, ac, rw, nob, dn, is_w, meta = buf.sample(cfg.batch_size, beta_is=beta_is)
                sample_time += time.perf_counter() - ts0

                tu0 = time.perf_counter()
                ob_t = torch.as_tensor(ob)
                ac_t = torch.as_tensor(ac)
                rw_t = torch.as_tensor(rw)
                nob_t = torch.as_tensor(nob)
                dn_t = torch.as_tensor(dn)
                w_t = torch.as_tensor(is_w)

                with torch.no_grad():
                    noise = torch.clamp(torch.randn_like(ac_t) * 0.2, -0.5, 0.5) * actor.act_scale
                    next_a = torch.clamp(
                        actor_targ(nob_t) + noise,
                        torch.as_tensor(act_low),
                        torch.as_tensor(act_high),
                    )
                    tq1, tq2 = critic_targ(nob_t, next_a)
                    target_q = rw_t + gamma * (1.0 - dn_t) * torch.min(tq1, tq2)

                q1, q2 = critic(ob_t, ac_t)
                td1 = q1 - target_q
                td2 = q2 - target_q
                critic_loss = (w_t * (td1.pow(2) + td2.pow(2))).mean()
                critic_opt.zero_grad()
                critic_loss.backward()
                critic_opt.step()

                pol_drift = None
                if grad_steps % 2 == 0:
                    pi_a = actor(ob_t)
                    q1_pi, _ = critic(ob_t, pi_a)
                    actor_loss = -q1_pi.mean()
                    actor_opt.zero_grad()
                    actor_loss.backward()
                    actor_opt.step()

                    if cfg.sampler in ("theta_strat_state", "theta_strat_state_tg4", "theta_strat_age"):
                        with torch.no_grad():
                            pi_old = actor_targ(ob_t)
                            pol_drift = torch.norm((pi_a.detach() - pi_old) / actor.act_scale, dim=-1)

                    with torch.no_grad():
                        for p, tp in zip(actor.parameters(), actor_targ.parameters()):
                            tp.data.mul_(1.0 - tau).add_(tau * p.data)
                        for p, tp in zip(critic.parameters(), critic_targ.parameters()):
                            tp.data.mul_(1.0 - tau).add_(tau * p.data)
                update_time += time.perf_counter() - tu0

                if cfg.sampler in ("per", "theta_strat_state", "theta_strat_state_tg4", "theta_strat_age"):
                    tp0 = time.perf_counter()
                    with torch.no_grad():
                        td_err = 0.5 * (td1.detach().abs() + td2.detach().abs()).squeeze(-1).numpy()
                        theta_var = None
                        if cfg.sampler != "per":
                            q_spread = (q1.detach() - q2.detach()).abs().squeeze(-1) / (
                                target_q.abs().mean() + 1.0
                            )
                            if pol_drift is not None:
                                theta_var = (q_spread + pol_drift).numpy()
                            else:
                                theta_var = q_spread.numpy()
                    buf.update_priorities(meta, td_err, theta_var)
                    prio_time += time.perf_counter() - tp0

        if step % cfg.eval_every == 0:
            ret = evaluate_policy(actor, cfg.env_id, cfg.seed)
            mu, H = buf.stats()
            eval_points.append({"step": step, "return": ret, "mu": mu, "entropy": H})

    env.close()
    total_time = time.perf_counter() - t_start
    rets = [p["return"] for p in eval_points]
    return {
        "env_id": cfg.env_id,
        "sampler": cfg.sampler,
        "utd": cfg.utd,
        "seed": cfg.seed,
        "auc": float(np.mean(rets)),
        "final": float(rets[-1]),
        "total_s": total_time,
        "sample_s": sample_time,
        "update_s": update_time,
        "prio_s": prio_time,
        "final_mu": eval_points[-1]["mu"],
        "final_entropy": eval_points[-1]["entropy"],
        "curve": eval_points,
    }


def _run_job(cfg: RunConfig) -> dict:
    torch.set_num_threads(1)
    return run_td3(cfg)


def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=str, default="HalfCheetah-v5")
    parser.add_argument("--utds", type=float, nargs="+", default=[1.0, 0.25, 0.125])
    parser.add_argument(
        "--samplers",
        type=str,
        nargs="+",
        default=["uniform", "trunc_geom", "ere", "per", "theta_strat_state", "theta_strat_age", "random_q"],
    )
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--eval-every", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--out", type=str, default="results/mujoco_replay.json")
    args = parser.parse_args()

    jobs = [
        RunConfig(
            env_id=args.env,
            sampler=s,
            seed=seed,
            total_steps=args.steps,
            utd=utd,
            batch_size=args.batch_size,
            buffer_capacity=args.steps,
            eval_every=args.eval_every,
        )
        for utd in args.utds
        for s in args.samplers
        for seed in range(args.seeds)
    ]

    t0 = time.perf_counter()
    if args.workers > 1 and len(jobs) > 1:
        with Pool(args.workers) as pool:
            all_rows = pool.map(_run_job, jobs)
    else:
        all_rows = [_run_job(j) for j in jobs]

    for utd in args.utds:
        print(f"\n=== {args.env} | UTD={utd} | steps={args.steps} | batch={args.batch_size} | seeds={args.seeds} ===")
        for s in args.samplers:
            runs = [r for r in all_rows if r["utd"] == utd and r["sampler"] == s]
            aucs = [r["auc"] for r in runs]
            fins = [r["final"] for r in runs]
            ts = [r["total_s"] for r in runs]
            ps = [r["prio_s"] for r in runs]
            mus = [r["final_mu"] for r in runs]
            Hs = [r["final_entropy"] for r in runs]
            print(
                f"  {s:18s} | AUC: {np.mean(aucs):8.1f} +/- {np.std(aucs):6.1f} "
                f"| Final: {np.mean(fins):8.1f} | Time: {np.mean(ts):5.1f}s (prio {np.mean(ps):4.2f}s) "
                f"| mu: {np.mean(mus):.2f} | H: {np.mean(Hs):.2f}"
            )

    print(f"\nTotal wall time: {time.perf_counter() - t0:.1f}s")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(all_rows, f, indent=2)
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()
