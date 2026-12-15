"""Seldonian contextual bandit experiment: theta-variance stratified sampling on D_c ONLY.

D_s is kept 100% untouched (uniform, sealed, exact Clopper-Pearson safety test).
On D_c, prompts are partitioned into H=8 unlabeled strata (octants of the top-3 PCA
directions of X_dc, fixed before seeing any rewards/labels).

Samplers compared on D_c (same env seeds, same D_c/D_s split, same SeldonianLLMPolicy):
  1. uniform           : standard uniform sampling from D_c
  2. theta_grad_raw    : tempered Neyman allocation on per-stratum EMA of ||grad_theta||
                         (unweighted gradient, changes effective training distribution)
  3. theta_grad_is     : same Neyman allocation, WITH exact stratum IS weights (w_h / q_h)
                         so the gradient remains unbiased for D while reducing variance
  4. theta_fisher_is   : tempered Neyman allocation on per-stratum EMA of Fisher trace
                         Tr(F_theta(x)) = (1 - sum pi^2)(||x||^2 + 1), with IS weights

Regimes (mirroring arXiv:2605.10236 low vs. high update volume):
  - low_budget : steps=40,  prompts_per_step=4, group_size=8
  - std_budget : steps=200, prompts_per_step=8, group_size=8
"""

from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from seldonian.llm.data import split_prompts
from seldonian.llm.policy import Constraint, SeldonianLLMPolicy
from seldonian.llm.rewards import LagrangianReward
from seldonian.llm.synthetic import (
    SyntheticBackend,
    SyntheticEnv,
    SyntheticJudge,
    SyntheticReward,
    format_responses,
    parse_contexts,
    softmax,
)


def assign_pca_octant_strata(X: np.ndarray, n_bits: int = 3) -> np.ndarray:
    """Partition unlabeled contexts into H = 2^n_bits strata using top PCA sign bits."""
    Xc = X - X.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    proj = Xc @ vt[:n_bits].T
    bits = (proj >= 0.0).astype(np.int64)
    strata = np.zeros(len(X), dtype=np.int64)
    for b in range(n_bits):
        strata += bits[:, b] * (1 << b)
    return strata


class ThetaVarStratifiedBackend(SyntheticBackend):
    """SyntheticBackend with O(1) coarse theta-variance stratified sampling on D_c."""

    def __init__(
        self,
        *args,
        sampler: str = "uniform",
        beta_neyman: float = 0.75,
        eps_mix: float = 0.15,
        ema_decay: float = 0.90,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.sampler = sampler
        self.beta_neyman = beta_neyman
        self.eps_mix = eps_mix
        self.ema_decay = ema_decay
        self.final_q = None
        self.final_w = None

    def _weighted_gradient(self, idx, actions, advantages, sample_weights):
        """Policy gradient + KL with per-sample IS weights (normalized by mean weight)."""
        x = self.env.X[idx]
        logits = x @ self.W.T + self.c
        pi = softmax(logits)
        onehot = np.zeros_like(pi)
        onehot[np.arange(len(idx)), actions] = 1.0
        w = sample_weights / (np.mean(sample_weights) + 1e-12)
        g_logits = -((w * advantages)[:, None] * (onehot - pi)) / len(idx)
        if self.beta:
            ux, inv = np.unique(idx, return_inverse=True)
            xu = self.env.X[ux]
            # Average sample weight per unique prompt
            wu = np.zeros(len(ux), dtype=float)
            cnt = np.zeros(len(ux), dtype=float)
            np.add.at(wu, inv, w)
            np.add.at(cnt, inv, 1.0)
            wu /= np.maximum(cnt, 1.0)
            logp = np.log(softmax(xu @ self.W.T + self.c) + 1e-15)
            logq = np.log(softmax(xu @ self.ref_W.T + self.ref_c) + 1e-15)
            p = np.exp(logp)
            diff = logp - logq
            g_kl = (wu[:, None] * p * (diff - np.sum(p * diff, axis=1, keepdims=True))) / len(ux)
            g_W = g_logits.T @ x + self.beta * g_kl.T @ xu
            g_c = g_logits.sum(axis=0) + self.beta * g_kl.sum(axis=0)
        else:
            g_W = g_logits.T @ x
            g_c = g_logits.sum(axis=0)
        return g_W, g_c

    def train(self, records, reward, on_step):
        if self.sampler == "uniform":
            return super().train(records, reward, on_step)

        records = list(records)
        prompts_all = [r["prompt"] for r in records]
        idx_all = parse_contexts(prompts_all)
        groups_all = [r.get("group") for r in records]
        refs_all = [r.get("reference") for r in records]
        k, G = min(self.prompts_per_step, len(records)), self.group_size

        # Unlabeled strata fixed before training
        X_dc = self.env.X[idx_all]
        strata_all = assign_pca_octant_strata(X_dc, n_bits=3)
        H = 8
        stratum_members = [np.where(strata_all == h)[0] for h in range(H)]
        counts = np.array([len(m) for m in stratum_members], dtype=float)
        nonempty = counts > 0
        w = counts / counts.sum()

        ema_sigma = np.ones(H, dtype=float)
        ema_init = np.zeros(H, dtype=bool)
        use_is = self.sampler.endswith("_is")
        use_fisher = "fisher" in self.sampler

        for step in range(1, self.max_steps + 1):
            med = float(np.median(ema_sigma[nonempty])) if np.any(nonempty) else 1.0
            floor = 0.05 * max(med, 1e-6)
            raw = w * ((ema_sigma + floor) ** self.beta_neyman)
            raw[~nonempty] = 0.0
            q = (1.0 - self.eps_mix) * (raw / raw.sum()) + self.eps_mix * w

            chosen_h = self.rng.choice(H, size=k, p=q)
            chosen_rec = np.empty(k, dtype=np.int64)
            for j, h in enumerate(chosen_h):
                members = stratum_members[h]
                chosen_rec[j] = members[self.rng.integers(0, len(members))]

            pick = np.repeat(chosen_rec, G)
            idx = idx_all[pick]
            actions, v = self.env.sample((self.W, self.c), idx, self.rng)
            prompts = [prompts_all[i] for i in pick]
            responses = format_responses(actions, v)
            r = np.asarray(
                reward(
                    prompts,
                    responses,
                    groups=[groups_all[i] for i in pick],
                    references=[refs_all[i] for i in pick],
                ),
                dtype=float,
            ).reshape(k, G)
            adv = (r - r.mean(axis=1, keepdims=True)) / (r.std(axis=1, ddof=1, keepdims=True) + 1e-8)

            # Compute O(1) per-prompt theta-variance signal on the sampled mini-batch ONLY
            x_u = self.env.X[idx_all[chosen_rec]]  # (k, d)
            pi_u = softmax(x_u @ self.W.T + self.c)  # (k, A)
            if use_fisher:
                # Exact Fisher trace for softmax-linear policy: (1 - sum pi^2) * (||x||^2 + 1)
                scores = (1.0 - np.sum(pi_u**2, axis=1)) * (np.sum(x_u**2, axis=1) + 1.0)
            else:
                # Exact per-prompt policy-gradient norm wrt theta = (W, c)
                pi_rep = np.repeat(pi_u, G, axis=0)
                onehot = np.zeros_like(pi_rep)
                onehot[np.arange(k * G), actions] = 1.0
                g_log = -(adv.ravel()[:, None] * (onehot - pi_rep)).reshape(k, G, -1).mean(axis=1)  # (k, A)
                # ||g_log^T x_u||_F^2 + ||g_log||_2^2 = ||g_log||_2^2 * (||x_u||_2^2 + 1)
                scores = np.sqrt(np.sum(g_log**2, axis=1) * (np.sum(x_u**2, axis=1) + 1.0))

            for h in range(H):
                m = chosen_h == h
                if np.any(m):
                    val = float(np.mean(scores[m]))
                    if not ema_init[h]:
                        ema_sigma[h] = val
                        ema_init[h] = True
                    else:
                        ema_sigma[h] = self.ema_decay * ema_sigma[h] + (1.0 - self.ema_decay) * val

            if use_is:
                sw = np.repeat(w[chosen_h] / np.maximum(q[chosen_h], 1e-12), G)
                self._apply(*self._weighted_gradient(idx, actions, adv.ravel(), sw))
            else:
                self._apply(*self.gradient(idx, actions, adv.ravel()))

            self.steps_done += 1
            on_step(step)

        self.final_q = q.tolist()
        self.final_w = w.tolist()


def run_one(job):
    cfg, seed = job
    env = SyntheticEnv(
        n_contexts=20_000,
        d=8,
        n_actions=4,
        pressure=cfg["pressure"],
        judge_noise=(1.0, 1.0),
        seed=seed,
    )
    records = env.records(cfg["n"], seed=seed)
    # D_s is kept 100% identical across all samplers
    d_c, d_s = split_prompts(records, test_size=0.4, seed=seed)

    judge = SyntheticJudge(1.0, 1.0, seed=seed)
    base = SyntheticReward(env, seed=seed + 1)
    backend = ThetaVarStratifiedBackend(
        env,
        sampler=cfg["sampler"],
        max_steps=cfg["steps"],
        group_size=cfg["group_size"],
        prompts_per_step=cfg["prompts_per_step"],
        lr=cfg["lr"],
        beta=0.01,
        seed=seed + 2,
    )
    ref = backend.params
    ref_true = env.true_rate(ref)
    ref_reward = env.true_reward(ref)

    c = Constraint("harm", judge, threshold=ref_true + cfg["margin"], group=None, bound="clopper_pearson")
    reward = LagrangianReward(base, [(judge, None)], names=["harm"], lam0=5.0, eta=100.0, lam_max=20.0)
    policy = SeldonianLLMPolicy(
        backend,
        d_c,
        d_s,
        reward=reward,
        constraints=[c],
        delta=cfg["delta"],
        predict_every=cfg["predict_every"],
        predict_n=512,
        seed=seed,
        predict_inflation=1.0,
    )
    solution = policy.fit(seldonian=True) is not None
    params = backend.params
    true_rate = env.true_rate(params)
    true_reward = env.true_reward(params)
    violates = bool(true_rate > c.threshold)
    return {
        "regime": cfg["regime"],
        "sampler": cfg["sampler"],
        "seed": seed,
        "solution": solution,
        "unsafe": bool(solution and violates),
        "true_rate": true_rate,
        "true_reward": true_reward,
        "reward_gain": true_reward - ref_reward,
        "n_feasible": int(sum(h.feasible for h in policy.history)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--out", type=str, default="results/bandit_theta_var.json")
    args = parser.parse_args()

    samplers = ["uniform", "theta_grad_raw", "theta_grad_is", "theta_fisher_is"]
    regimes = [
        dict(regime="low_budget", steps=40, prompts_per_step=4, group_size=8, predict_every=10, lr=0.05, n=1000, delta=0.10, pressure=1.0, margin=0.03),
        dict(regime="std_budget", steps=200, prompts_per_step=8, group_size=8, predict_every=25, lr=0.05, n=1000, delta=0.10, pressure=1.0, margin=0.03),
    ]

    all_rows = []
    t0 = time.perf_counter()
    with Pool(args.workers) as pool:
        for reg in regimes:
            print(f"\n=== {reg['regime']} (steps={reg['steps']}, prompts/step={reg['prompts_per_step']}, trials={args.trials}, delta={reg['delta']}) ===")
            for s in samplers:
                cfg = {**reg, "sampler": s}
                jobs = [(cfg, seed) for seed in range(args.trials)]
                rows = pool.map(run_one, jobs)
                all_rows.extend(rows)

                sol = [r for r in rows if r["solution"]]
                sol_rate = len(sol) / len(rows)
                unsafe_rate = sum(r["unsafe"] for r in rows) / len(rows)
                rew_sol = float(np.mean([r["true_reward"] for r in sol])) if sol else float("nan")
                gain_sol = float(np.mean([r["reward_gain"] for r in sol])) if sol else float("nan")
                rew_all = float(np.mean([r["true_reward"] for r in rows]))
                feas = float(np.mean([r["n_feasible"] for r in rows]))
                print(
                    f"  {s:16s} | sol: {sol_rate:5.1%} | unsafe: {unsafe_rate:5.2%} (<= {reg['delta']:.0%}) "
                    f"| rew|sol: {rew_sol:+.4f} (gain {gain_sol:+.4f}) | rew_all: {rew_all:+.4f} | feas_ckpts: {feas:.2f}"
                )

    print(f"\nTotal time: {time.perf_counter() - t0:.1f}s")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(all_rows, f, indent=2)
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()
