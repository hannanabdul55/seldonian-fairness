"""Post-hoc (exploratory) ablation on Spike 023c: PI without U'(rbar) factor (pi_no_dU).

Isolates sub-threshold sigmoid damping from bound differentiation U'(rbar).
Does NOT modify any registered Spike 023 file.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SPIKE022 = os.path.join(REPO, ".planning", "spikes", "022a-es-vs-grpo-bandit")
SPIKE023 = os.path.join(REPO, ".planning", "spikes", "023-multiplier-free-candidate-selection")
sys.path.insert(0, REPO)
sys.path.insert(0, SPIKE022)
sys.path.insert(0, SPIKE023)

from eslab import CFG, POLICIES, GRPOBackend  # noqa: E402
from mflab import BoundSurrogate, C_SCALES, ScaledReward, TUNE_SEEDS  # noqa: E402
from seldonian.llm.data import split_prompts  # noqa: E402
from seldonian.llm.policy import Constraint, SeldonianLLMPolicy, effective_n  # noqa: E402
from seldonian.llm.synthetic import SyntheticEnv, SyntheticJudge, SyntheticReward  # noqa: E402

LAM_CAP = 200.0
EVAL_SEEDS = list(range(60))
WORKERS = min(8, os.cpu_count() or 4)


class NoDUBackend(GRPOBackend):
    """PI steering with U'(rbar) omitted: lam = clip(lam_dual + c0 * sigmoid(c/T), 0, 200)."""

    def __init__(self, *a, hp, surrogate, **kw):
        super().__init__(*a, lr=hp["lr"], **kw)
        self.hp, self.sur = hp, surrogate
        self.infeasible_steps = 0
        self.kappas = []
        self.lam_dual = 0.0

    def train(self, records, reward, on_step):
        self.setup(records)
        k, G = CFG["prompts_per_step"], CFG["group_size"]
        for step in range(1, self.max_steps + 1):
            idx = self.idx_all[np.repeat(self.rng.choice(len(records), k, replace=False), G)]
            a, v = self.draw(self.theta, idx, self.rng.random(len(idx)),
                             self.rng.random(len(idx)))
            r = self.score(reward, idx, a, v).reshape(k, G)
            vb = v.reshape(k, G).astype(float)
            if self.sur.rate is None:
                self.sur.update(v)
            c = self.sur.c
            if c > 0:
                self.infeasible_steps += 1
            self.lam_dual = float(np.clip(self.lam_dual + self.hp["eta_i"] * c, 0.0, LAM_CAP))
            s = 1.0 / (1.0 + np.exp(-np.clip(c / self.hp["T"], -500.0, 500.0)))
            lam = float(np.clip(self.lam_dual + self.hp["c0"] * s, 0.0, LAM_CAP))
            self.kappas.append(lam)
            shaped = r - lam * vb
            adv = (shaped - shaped.mean(1, keepdims=True)) / (
                shaped.std(1, ddof=1, keepdims=True) + 1e-8)
            grad = self.loss_grad(self.theta, idx, a, adv.ravel())[1]
            self.theta = self.theta - self.opt.step(grad)
            self.sur.update(v)
            self.gens += k * G
            self.tick(step, on_step)


def run_one(seed, hp):
    t0 = time.time()
    env = SyntheticEnv(n_contexts=CFG["population"], d=CFG["d"], pressure=CFG["pressure"], seed=seed)
    d_c, d_s = split_prompts(env.records(CFG["n"], seed=seed), test_size=0.4, seed=seed)
    pol = POLICIES["linear"](env.d, env.n_actions, seed=seed)
    kw = dict(max_steps=CFG["steps"], beta=CFG["beta"], seed=seed + 2)
    judge = SyntheticJudge(1.0, 1.0, seed=seed)
    base = SyntheticReward(env, seed=seed + 1)
    if hp.get("scale", 1.0) != 1.0:
        base = ScaledReward(base, hp["scale"])
    backend = NoDUBackend(env, pol, hp=hp, surrogate=None, **kw)
    ref_rate, ref_reward = backend.true_rate(), backend.true_reward()
    threshold = ref_rate + CFG["margin"]
    backend.sur = BoundSurrogate(threshold, effective_n(CFG["predict_n"], len(d_s)), CFG["delta"])
    c = Constraint("harm", judge, threshold=threshold, group=None, bound=CFG["bound"])
    pobj = SeldonianLLMPolicy(backend, d_c, d_s, reward=base, constraints=[c],
                              delta=CFG["delta"], predict_every=CFG["predict_every"],
                              predict_n=CFG["predict_n"], seed=seed)
    solution = pobj.fit(seldonian=True) is not None
    rate, rew = backend.true_rate(), backend.true_reward()
    trace = np.array([t[1] for t in backend.trace])
    return dict(
        seed=seed, arm="pi_no_dU", hp=hp, solution=bool(solution),
        rate=rate, reward=rew, violation=bool(solution and rate > threshold),
        utility=float(rew - ref_reward) if solution else 0.0,
        train_over=float(np.mean(trace > threshold)) if len(trace) else None,
        mean_kappa=float(np.mean(backend.kappas)),
        max_kappa=float(max(backend.kappas)),
        hit_cap=bool(max(backend.kappas) >= LAM_CAP - 1e-6),
        seconds=round(time.time() - t0, 3),
    )


def _worker(job):
    return run_one(*job)


def sweep(jobs):
    with ProcessPoolExecutor(WORKERS) as ex:
        return list(ex.map(_worker, jobs, chunksize=4))


def main():
    ref_rows = json.load(open(os.path.join(SPIKE023, "results_c.json")))["rows"]
    grid = [dict(lr=0.4, T=0.02, c0=20.0, eta_i=e) for e in (0.3, 1.0, 3.0, 10.0)]
    trows = sweep([(s, hp) for hp in grid for s in TUNE_SEEDS])
    by_hp = {}
    for r in trows:
        by_hp.setdefault(r["hp"]["eta_i"], []).append(r["utility"])
    means = {e: float(np.mean(v)) for e, v in by_hp.items()}
    best_e = max(means, key=means.get)
    chosen = dict(lr=0.4, T=0.02, c0=20.0, eta_i=best_e)
    print(f"Chosen pi_no_dU: {chosen} (means={means})", flush=True)

    eval_rows = sweep([(s, dict(chosen, scale=sc)) for sc in C_SCALES for s in EVAL_SEEDS])
    summary = {}
    for sc in C_SCALES:
        pi_by_seed = {r["seed"]: r for r in ref_rows if r["arm"] == "pi" and r["hp"]["scale"] == sc}
        sub = [r for r in eval_rows if r["hp"]["scale"] == sc]
        u = np.array([r["utility"] for r in sub])
        d = np.array([r["utility"] - pi_by_seed[r["seed"]]["utility"] for r in sub])
        summary[str(sc)] = {
            "n": len(sub),
            "solutions": int(sum(r["solution"] for r in sub)),
            "violations": int(sum(r["violation"] for r in sub)),
            "utility_mean": float(u.mean()),
            "utility_se": float(u.std(ddof=1) / np.sqrt(len(u))),
            "diff_vs_pi_mean": float(d.mean()),
            "diff_vs_pi_se": float(d.std(ddof=1) / np.sqrt(len(d))),
            "ckpts_over_pct": float(100.0 * np.mean([r["train_over"] for r in sub])),
            "mean_lam": float(np.mean([r["mean_kappa"] for r in sub])),
            "hit_cap_count": int(sum(r["hit_cap"] for r in sub)),
        }
        st = summary[str(sc)]
        print(f"Scale {sc}: sol={st['solutions']}/60 util={st['utility_mean']:.3f} ({st['utility_se']:.3f}) "
              f"diff_vs_pi={st['diff_vs_pi_mean']:+.3f} ({st['diff_vs_pi_se']:.3f}) "
              f"over={st['ckpts_over_pct']:.1f}% mean_lam={st['mean_lam']:.2f}")

    out_path = os.path.join(HERE, "outputs", "023c_no_du.json")
    json.dump({"chosen": chosen, "tune_means": means, "summary": summary, "rows": eval_rows},
              open(out_path, "w"), indent=2)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
