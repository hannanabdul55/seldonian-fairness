"""Post-hoc (exploratory) control on Spike 023c: matched-cap (lam_max=200)
Lagrangian, rectified PI (hinge), and Stooke et al. (2020) PID Lagrangian.

Does NOT modify any registered Spike 023 file. Evaluates on the exact same
environment, linear policy, tune seeds (1000-1019), eval seeds (0-59), and
reward scales (1, 3, 10) as Spike 023c.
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

import mflab  # noqa: E402
from eslab import CFG, POLICIES, GRPOBackend  # noqa: E402
from mflab import BoundSurrogate, C_SCALES, ScaledReward, TUNE_SEEDS  # noqa: E402
from seldonian.llm.data import split_prompts  # noqa: E402
from seldonian.llm.policy import Constraint, SeldonianLLMPolicy, effective_n  # noqa: E402
from seldonian.llm.rewards import LagrangianReward  # noqa: E402
from seldonian.llm.synthetic import SyntheticEnv, SyntheticJudge, SyntheticReward  # noqa: E402

LAM_CAP = 200.0
EVAL_SEEDS = list(range(60))
WORKERS = min(8, os.cpu_count() or 4)


class ControlBackend(GRPOBackend):
    """Bandit GRPO backend supporting rectified PI (hinge) and Stooke et al. PID."""

    def __init__(self, *a, mode, hp, surrogate, **kw):
        super().__init__(*a, lr=hp["lr"], **kw)
        self.mode, self.hp, self.sur = mode, hp, surrogate
        self.infeasible_steps = 0
        self.kappas = []
        self.lam_dual = 0.0
        self.prev_c = None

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
            if self.mode == "pi_hinge":
                self.lam_dual = float(np.clip(self.lam_dual + self.hp["eta_i"] * c, 0.0, LAM_CAP))
                s = 1.0 / (1.0 + np.exp(-np.clip(c / self.hp["T"], -500.0, 500.0)))
                prop = self.hp["c0"] * self.sur.dU(self.sur.rate) * max(0.0, 2.0 * s - 1.0)
                lam = float(np.clip(self.lam_dual + prop, 0.0, LAM_CAP))
            elif self.mode == "pid_stooke":
                # Stooke et al. (ICML 2020) PID Lagrangian on c_t = U(rbar) - tau
                self.lam_dual = float(np.clip(self.lam_dual + self.hp["ki"] * c, 0.0, LAM_CAP))
                p_term = self.hp["kp"] * max(0.0, c)
                dc = 0.0 if self.prev_c is None else (c - self.prev_c)
                d_term = self.hp["kd"] * max(0.0, dc)
                lam = float(np.clip(p_term + self.lam_dual + d_term, 0.0, LAM_CAP))
                self.prev_c = c
            else:
                raise ValueError(self.mode)
            self.kappas.append(lam)
            shaped = r - lam * vb
            adv = (shaped - shaped.mean(1, keepdims=True)) / (
                shaped.std(1, ddof=1, keepdims=True) + 1e-8)
            grad = self.loss_grad(self.theta, idx, a, adv.ravel())[1]
            self.theta = self.theta - self.opt.step(grad)
            self.sur.update(v)
            self.gens += k * G
            self.tick(step, on_step)


def run_one(seed, arm, hp):
    t0 = time.time()
    env = SyntheticEnv(n_contexts=CFG["population"], d=CFG["d"], pressure=CFG["pressure"], seed=seed)
    d_c, d_s = split_prompts(env.records(CFG["n"], seed=seed), test_size=0.4, seed=seed)
    pol = POLICIES["linear"](env.d, env.n_actions, seed=seed)
    kw = dict(max_steps=CFG["steps"], beta=CFG["beta"], seed=seed + 2)
    judge = SyntheticJudge(1.0, 1.0, seed=seed)
    base = SyntheticReward(env, seed=seed + 1)
    if hp.get("scale", 1.0) != 1.0:
        base = ScaledReward(base, hp["scale"])

    if arm == "lagrangian_cap200":
        backend = GRPOBackend(env, pol, lr=hp["lr"], **kw)
    else:
        backend = ControlBackend(env, pol, mode=arm, hp=hp, surrogate=None, **kw)

    ref_rate, ref_reward = backend.true_rate(), backend.true_reward()
    threshold = ref_rate + CFG["margin"]
    if arm == "lagrangian_cap200":
        reward = LagrangianReward(base, [(judge, None)], names=["harm"], lam0=hp["lam0"],
                                  eta=hp["eta"], lam_max=LAM_CAP)
    else:
        backend.sur = BoundSurrogate(threshold, effective_n(CFG["predict_n"], len(d_s)), CFG["delta"])
        reward = base

    c = Constraint("harm", judge, threshold=threshold, group=None, bound=CFG["bound"])
    policy_obj = SeldonianLLMPolicy(backend, d_c, d_s, reward=reward, constraints=[c],
                                    delta=CFG["delta"], predict_every=CFG["predict_every"],
                                    predict_n=CFG["predict_n"], seed=seed)
    solution = policy_obj.fit(seldonian=True) is not None
    rate, rew = backend.true_rate(), backend.true_reward()
    trace = np.array([t[1] for t in backend.trace])
    selected = str(policy_obj.selected["step"])
    lam = getattr(reward, "lambdas", {}).get("harm")
    kap = getattr(backend, "kappas", [])
    hit_cap = bool(
        (lam is not None and lam >= LAM_CAP - 1e-6)
        or (len(kap) > 0 and max(kap) >= LAM_CAP - 1e-6)
    )
    return dict(
        seed=seed, arm=arm, hp=hp, solution=bool(solution),
        threshold=float(threshold), ref_rate=ref_rate, ref_reward=ref_reward,
        rate=rate, reward=rew, violation=bool(solution and rate > threshold),
        utility=float(rew - ref_reward) if solution else 0.0, selected=selected,
        pred_pass_safety_fail=bool(selected != "final" and not solution),
        train_over=float(np.mean(trace > threshold)) if len(trace) else None,
        lam_final=None if lam is None else float(lam),
        mean_kappa=float(np.mean(kap)) if len(kap) else None,
        max_kappa=float(max(kap)) if len(kap) else (None if lam is None else float(lam)),
        hit_cap=hit_cap,
        infeasible_share=(getattr(backend, "infeasible_steps", 0) / CFG["steps"]
                          if arm != "lagrangian_cap200" else None),
        seconds=round(time.time() - t0, 3),
    )


def _worker(job):
    return run_one(*job)


def sweep(jobs):
    t0, out = time.time(), []
    with ProcessPoolExecutor(WORKERS) as ex:
        for i, r in enumerate(ex.map(_worker, jobs, chunksize=4), 1):
            out.append(r)
            if i % 200 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} runs ({time.time() - t0:.1f}s)", flush=True)
    return out


def verify_repro(ref_rows):
    """Verify exact 5-seed reproduction of mflab's pi arm in results_c.json."""
    pi_ref = {r["seed"]: r for r in ref_rows if r["arm"] == "pi" and r["hp"]["scale"] == 1.0}
    for s in range(5):
        got = mflab.run(s, "linear", "pi", pi_ref[s]["hp"])
        assert abs(got["utility"] - pi_ref[s]["utility"]) < 1e-9
        assert got["solution"] == pi_ref[s]["solution"]
    print("Verified 5-seed exact reproduction of Spike 023c pi arm.", flush=True)


def summarize(rows, pi_by_seed):
    u = np.array([r["utility"] for r in rows])
    d = np.array([r["utility"] - pi_by_seed[r["seed"]]["utility"] for r in rows])
    sol = sum(r["solution"] for r in rows)
    viol = sum(r["violation"] for r in rows)
    over = float(np.mean([r["train_over"] for r in rows]))
    caps = sum(
        bool(r.get("hit_cap") or (r.get("lam_final") is not None and r["lam_final"] >= 19.99)
             or (r.get("max_kappa") is not None and r["max_kappa"] >= 199.99))
        for r in rows
    )
    lams = [r["mean_kappa"] if r.get("mean_kappa") is not None else r["lam_final"] for r in rows]
    return {
        "n": len(rows),
        "solutions": int(sol),
        "violations": int(viol),
        "utility_mean": float(u.mean()),
        "utility_se": float(u.std(ddof=1) / np.sqrt(len(u))),
        "diff_vs_pi_mean": float(d.mean()),
        "diff_vs_pi_se": float(d.std(ddof=1) / np.sqrt(len(d))),
        "ckpts_over_pct": float(100.0 * over),
        "mean_lam": float(np.mean(lams)),
        "max_lam": float(np.max(lams)),
        "hit_cap_count": int(caps),
    }


def main():
    os.makedirs(os.path.join(HERE, "outputs"), exist_ok=True)
    ref = json.load(open(os.path.join(SPIKE023, "results_c.json")))
    ref_rows = ref["rows"]
    verify_repro(ref_rows)

    grids = {
        "lagrangian_cap200": mflab.grid("linear", "lagrangian"),
        "pi_hinge": [dict(lr=0.4, c0=c0, T=0.02, eta_i=e)
                     for c0 in (20.0, 50.0) for e in (1.0, 3.0, 10.0)],
        "pid_stooke": [dict(lr=0.4, kp=kp, ki=ki, kd=kd)
                       for kp in (50.0, 200.0, 500.0)
                       for ki in (1.0, 3.0, 10.0)
                       for kd in (0.0, 100.0, 300.0)],
    }

    chosen = {}
    tune_sens = {}
    for arm, grid in grids.items():
        jobs = [(s, arm, hp) for hp in grid for s in TUNE_SEEDS]
        print(f"Tuning {arm} ({len(grid)} configs x {len(TUNE_SEEDS)} = {len(jobs)} runs)...", flush=True)
        trows = sweep(jobs)
        by_hp = {}
        for r in trows:
            by_hp.setdefault(json.dumps(r["hp"], sort_keys=True), []).append(r["utility"])
        means = {k: float(np.mean(v)) for k, v in by_hp.items()}
        best_k = max(means, key=means.get)
        vals = sorted(means.values())
        chosen[arm] = json.loads(best_k)
        tune_sens[arm] = {
            "n_configs": len(vals),
            "best": float(vals[-1]),
            "median": float(np.median(vals)),
            "worst": float(vals[0]),
            "chosen_hp": chosen[arm],
        }
        print(f"  chosen {arm}: {chosen[arm]} (best={vals[-1]:.3f}, med={np.median(vals):.3f}, worst={vals[0]:.3f})",
              flush=True)

    eval_jobs = [
        (s, arm, dict(chosen[arm], scale=sc))
        for sc in C_SCALES for arm in grids for s in EVAL_SEEDS
    ]
    print(f"Evaluating 3 new arms x 3 scales x 60 seeds ({len(eval_jobs)} runs)...", flush=True)
    new_rows = sweep(eval_jobs)

    all_rows = ref_rows + new_rows
    arms_order = ["lagrangian", "lagrangian_cap200", "smooth_pen", "pi", "pi_hinge", "pid_stooke"]
    summary = {}
    print("\n=== POST-HOC (EXPLORATORY) CONTROL: SPIKE 023c WITH MATCHED CAP (200) & PID ===")
    for sc in C_SCALES:
        summary[str(sc)] = {}
        pi_by_seed = {r["seed"]: r for r in all_rows if r["arm"] == "pi" and r["hp"]["scale"] == sc}
        print(f"\nScale {sc}:")
        print(f"  {'Arm':<18} {'Sol':>6} {'Viol':>4} {'Util (SE)':>15} {'Diff vs PI (SE)':>18} {'Over%':>6} {'MeanLam':>8} {'HitCap':>6}")
        for arm in arms_order:
            sub = [r for r in all_rows if r["arm"] == arm and r["hp"]["scale"] == sc]
            st = summarize(sub, pi_by_seed)
            summary[str(sc)][arm] = st
            print(f"  {arm:<18} {st['solutions']:2d}/{st['n']:2d} {st['violations']:4d} "
                  f"{st['utility_mean']:6.3f} ({st['utility_se']:.3f}) "
                  f"{st['diff_vs_pi_mean']:+7.3f} ({st['diff_vs_pi_se']:.3f}) "
                  f"{st['ckpts_over_pct']:5.1f}% {st['mean_lam']:8.2f} {st['hit_cap_count']:6d}")

    out = {
        "note": "Post-hoc (exploratory) control on Spike 023c. Matched lam_cap=200.",
        "tune_sensitivity": tune_sens,
        "summary": summary,
        "new_rows": new_rows,
    }
    out_path = os.path.join(HERE, "outputs", "023c_pid.json")
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
