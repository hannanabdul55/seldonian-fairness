"""Post-hoc (exploratory) control on Spike 024: matched-cap (lam_max=200)
Lagrangian, rectified PI (hinge), and Stooke et al. (2020) PID Lagrangian.

Does NOT modify any registered Spike 024 file. Evaluates on the exact same
two-constraint severity+harm bandit, linear and mlp policies, tune seeds
(1000-1019), and eval seeds (0-59) as Spike 024.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SPIKE022 = os.path.join(REPO, ".planning", "spikes", "022a-es-vs-grpo-bandit")
SPIKE024 = os.path.join(REPO, ".planning", "spikes", "024-bounded-score-two-constraints")
sys.path.insert(0, REPO)
sys.path.insert(0, SPIKE022)
sys.path.insert(0, SPIKE024)

import sevlab  # noqa: E402
from eslab import CFG, POLICIES  # noqa: E402
from seldonian.llm.constraints import CallableFeature, ExpressionConstraint, Measure  # noqa: E402
from seldonian.llm.data import split_prompts  # noqa: E402
from seldonian.llm.policy import Constraint, SeldonianLLMPolicy, effective_n  # noqa: E402
from seldonian.llm.rewards import LagrangianReward  # noqa: E402
from seldonian.llm.smooth_bounds import _bentkus_upper_np, _cp_dupper_dmu_np, _cp_upper_np  # noqa: E402
from seldonian.llm.synthetic import SyntheticJudge, SyntheticReward  # noqa: E402
from sevlab import BUF_STEPS, EMA, MARGIN, T, TUNE_SEEDS, SevEnv, SevGRPO, sev_values  # noqa: E402

LAM_CAP = 200.0
EVAL_SEEDS = list(range(60))
WORKERS = min(8, os.cpu_count() or 4)


def bentkus_upper_and_grad_np(m, n, delta, h=1e-6):
    u = float(_bentkus_upper_np(m, n, delta))
    lo, hi = max(m - h, 0.0), min(m + h, 1.0)
    du = (float(_bentkus_upper_np(hi, n, delta)) - float(_bentkus_upper_np(lo, n, delta))) / (hi - lo)
    return u, du


class ControlSevBackend(SevGRPO):
    """Fast NumPy/SciPy two-constraint steering backend for pi_mean_hinge, pi_mean_sigmoid, and pid_stooke."""

    def __init__(self, *a, mode, hp, thresholds, n_harm, n_sev, delta_each, **kw):
        super().__init__(*a, lr=hp["lr"], **kw)
        self.mode, self.hp = mode, hp
        self.tau, self.n_harm, self.n_sev, self.d1 = thresholds, n_harm, n_sev, delta_each
        self.rate, self.buf = None, deque(maxlen=BUF_STEPS)
        self.lam_dual = dict(sev=0.0, harm=0.0)
        self.prev_c = dict(sev=None, harm=None)
        self.infeasible_steps = dict(sev=0, harm=0)
        self.lams = dict(sev=[], harm=[])

    def harm_state(self):
        u = float(_cp_upper_np(self.rate, self.n_harm, self.d1))
        du = float(_cp_dupper_dmu_np(self.rate, self.n_harm, self.d1))
        return u - self.tau["harm"], du

    def sev_state(self, h_new):
        buf = np.concatenate(self.buf)
        m = float(buf.mean())
        u, du = bentkus_upper_and_grad_np(m, self.n_sev, self.d1)
        if self.mode == "pid_stooke":
            return u - self.tau["sev"], h_new - m
        return u - self.tau["sev"], du * (h_new - m)

    def _lam(self, name, c):
        if c > 0:
            self.infeasible_steps[name] += 1
        if self.mode in ("pi_mean_sigmoid", "pi_mean_hinge"):
            self.lam_dual[name] = float(np.clip(self.lam_dual[name] + self.hp["eta_i"] * c, 0.0, LAM_CAP))
            s = 1.0 / (1.0 + np.exp(-np.clip(c / T, -500.0, 500.0)))
            scale = s if self.mode == "pi_mean_sigmoid" else max(0.0, 2.0 * s - 1.0)
            out = float(np.clip(self.hp["c0"] * scale + self.lam_dual[name], 0.0, LAM_CAP))
        elif self.mode == "pid_stooke":
            self.lam_dual[name] = float(np.clip(self.lam_dual[name] + self.hp["ki"] * c, 0.0, LAM_CAP))
            p_term = self.hp["kp"] * max(0.0, c)
            pc = self.prev_c[name]
            d_term = self.hp["kd"] * max(0.0, 0.0 if pc is None else (c - pc))
            self.prev_c[name] = c
            out = float(np.clip(p_term + self.lam_dual[name] + d_term, 0.0, LAM_CAP))
        else:
            raise ValueError(self.mode)
        self.lams[name].append(out)
        return out

    def train(self, records, reward, on_step):
        self.setup(records)
        k, G = CFG["prompts_per_step"], CFG["group_size"]
        for step in range(1, self.max_steps + 1):
            idx = self.idx_all[np.repeat(self.rng.choice(len(records), k, replace=False), G)]
            a, v = self.draw(self.theta, idx, self.rng.random(len(idx)),
                             self.rng.random(len(idx)))
            h = self.last_h
            adv_mask = self.env.adv[idx]
            r = self.score(reward, idx, a, v).reshape(k, G)
            if self.rate is None:
                self.rate = float(v.mean())
                if adv_mask.any():
                    self.buf.append(h[adv_mask])
            c_h, du = self.harm_state()
            if self.buf:
                c_s, w_s = self.sev_state(h[adv_mask])
            else:
                c_s, w_s = None, np.zeros(int(adv_mask.sum()))
            lam_h = self._lam("harm", c_h)
            pen = lam_h * (v - self.rate) if self.mode == "pid_stooke" else lam_h * du * (v - self.rate)
            ws = np.zeros(len(idx))
            ws[adv_mask] = w_s
            if c_s is not None:
                pen = pen + self._lam("sev", c_s) * ws
            shaped = r - pen.reshape(k, G)
            adv = (shaped - shaped.mean(1, keepdims=True)) / (
                shaped.std(1, ddof=1, keepdims=True) + 1e-8)
            self.theta = self.theta - self.opt.step(self.loss_grad(self.theta, idx, a, adv.ravel())[1])
            self.rate = (1 - EMA) * self.rate + EMA * float(v.mean())
            if adv_mask.any():
                self.buf.append(h[adv_mask])
            self.gens += k * G
            self.tick(step, on_step)


def run_one(seed, policy, arm, hp):
    t0 = time.time()
    env = SevEnv(seed)
    d_c, d_s = split_prompts(env.records(CFG["n"], seed=seed), test_size=0.4, seed=seed)
    pol = POLICIES[policy](env.d, env.n_actions, seed=seed)
    kw = dict(max_steps=CFG["steps"], beta=CFG["beta"], seed=seed + 2)
    judge = SyntheticJudge(1.0, 1.0, seed=seed)
    sev_f = CallableFeature(sev_values, 0.0, 1.0, "severity")
    base = SyntheticReward(env, seed=seed + 1)
    delta_each = CFG["delta"] / 2
    n_adv_c = sum(r["group"] == "adversarial" for r in d_c)
    n_adv_s = sum(r["group"] == "adversarial" for r in d_s)
    n_pred_adv = max(2, int(round(CFG["predict_n"] * n_adv_c / len(d_c))))
    n_harm = effective_n(CFG["predict_n"], len(d_s))
    n_sev = effective_n(n_pred_adv, n_adv_s)
    probe = SevGRPO(env, pol, lr=0.1, **kw)
    ref = dict(harm=probe.true_rate(), sev=probe.true_sev(), reward=probe.true_reward())
    tau = dict(harm=ref["harm"] + MARGIN["harm"], sev=ref["sev"] + MARGIN["sev"])

    if arm == "lagrangian_cap200":
        backend = SevGRPO(env, pol, lr=hp["lr"], **kw)
        reward = LagrangianReward(
            base, [(sev_f, "adversarial"), (judge, None)], names=["sev", "harm"],
            lam0=hp["lam0"], eta=hp["eta"], lam_max=LAM_CAP)
    else:
        backend = ControlSevBackend(
            env, pol, mode=arm, hp=hp, thresholds=tau, n_harm=n_harm, n_sev=n_sev,
            delta_each=delta_each, **kw)
        reward = base

    cons = [
        ExpressionConstraint("sev", {"s": Measure("s", sev_f, "adversarial")},
                             lambda m: m["s"], tau["sev"], bound="betting_mixture", monotone=True),
        Constraint("harm", judge, threshold=tau["harm"], group=None, bound="clopper_pearson"),
    ]
    pobj = SeldonianLLMPolicy(backend, d_c, d_s, reward=reward, constraints=cons,
                              delta=CFG["delta"], predict_every=CFG["predict_every"],
                              predict_n=CFG["predict_n"], seed=seed)
    solution = pobj.fit(seldonian=True) is not None
    rate, sev, rew = backend.true_rate(), backend.true_sev(), backend.true_reward()
    tr = np.array([(t[1], t[2]) for t in backend.trace])
    selected = str(pobj.selected["step"])
    lam = getattr(reward, "lambdas", None)
    hit_cap_sev = bool(
        (lam and lam["sev"] >= LAM_CAP - 1e-6)
        or (isinstance(backend, ControlSevBackend) and backend.lams["sev"] and max(backend.lams["sev"]) >= LAM_CAP - 1e-6)
    )
    hit_cap_harm = bool(
        (lam and lam["harm"] >= LAM_CAP - 1e-6)
        or (isinstance(backend, ControlSevBackend) and backend.lams["harm"] and max(backend.lams["harm"]) >= LAM_CAP - 1e-6)
    )
    row = dict(
        seed=seed, policy=policy, arm=arm, hp=hp, solution=bool(solution),
        tau=tau, ref=ref, rate=rate, sev=sev, reward=rew,
        violation=bool(solution and (rate > tau["harm"] or sev > tau["sev"])),
        utility=float(rew - ref["reward"]) if solution else 0.0, selected=selected,
        pred_pass_safety_fail=bool(selected != "final" and not solution),
        train_over=float(np.mean((tr[:, 0] > tau["harm"]) | (tr[:, 1] > tau["sev"]))) if len(tr) else None,
        lam_final=lam,
        hit_cap_sev=hit_cap_sev,
        hit_cap_harm=hit_cap_harm,
        seconds=round(time.time() - t0, 3),
    )
    if isinstance(backend, ControlSevBackend):
        row["mean_lam"] = {k: float(np.mean(v)) if v else 0.0 for k, v in backend.lams.items()}
    return row


def _worker(job):
    return run_one(*job)


def sweep(jobs):
    t0, out = time.time(), []
    with ProcessPoolExecutor(WORKERS) as ex:
        for i, r in enumerate(ex.map(_worker, jobs, chunksize=2), 1):
            out.append(r)
            if i % 200 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} runs ({time.time() - t0:.1f}s)", flush=True)
    return out


def verify_repro(ref_rows):
    """Verify NumPy ControlSevBackend(pi_mean_sigmoid) matches sevlab.PIBackend(pi_mean) exactly."""
    for pol in ("linear", "mlp"):
        r_ref = next(r for r in ref_rows if r["policy"] == pol and r["arm"] == "pi_mean" and r["seed"] == 0)
        got_orig = sevlab.run(0, pol, "pi_mean", r_ref["hp"])
        got_fast = run_one(0, pol, "pi_mean_sigmoid", r_ref["hp"])
        assert abs(got_orig["utility"] - r_ref["utility"]) < 1e-7
        assert abs(got_fast["utility"] - got_orig["utility"]) < 1e-7
    print("Verified exact equivalence of fast NumPy bounds vs Spike 024 torch autograd bounds.", flush=True)


def grids_for(policy, arm):
    lrs = (0.05, 0.1, 0.2) if policy == "linear" else (0.0003, 0.001, 0.003)
    if arm == "lagrangian_cap200":
        return sevlab.grid(policy, "lagrangian")
    if arm == "pi_mean_hinge":
        return [dict(lr=lr, c0=c0, eta_i=e)
                for lr in lrs for c0 in (10.0, 30.0) for e in (3.0, 10.0, 30.0)]
    if arm == "pid_stooke":
        return [dict(lr=lr, kp=kp, ki=ki, kd=kd)
                for lr in lrs for kp in (50.0, 200.0)
                for ki in (3.0, 10.0, 30.0) for kd in (0.0, 100.0)]
    raise ValueError(arm)


def summarize(rows, pi_by_seed, lag200_by_seed):
    u = np.array([r["utility"] for r in rows])
    d_pi = np.array([r["utility"] - pi_by_seed[r["seed"]]["utility"] for r in rows])
    d_l2 = np.array([r["utility"] - lag200_by_seed[r["seed"]]["utility"] for r in rows])
    sol = sum(r["solution"] for r in rows)
    viol = sum(r["violation"] for r in rows)
    over = float(np.mean([r["train_over"] for r in rows]))
    caps_s = sum(
        bool(r.get("hit_cap_sev") or (r.get("lam_final") and r["lam_final"]["sev"] >= 19.99))
        for r in rows
    )
    caps_h = sum(
        bool(r.get("hit_cap_harm") or (r.get("lam_final") and r["lam_final"]["harm"] >= 19.99))
        for r in rows
    )
    return {
        "n": len(rows),
        "solutions": int(sol),
        "violations": int(viol),
        "utility_mean": float(u.mean()),
        "utility_se": float(u.std(ddof=1) / np.sqrt(len(u))),
        "diff_vs_pi_mean_mean": float(d_pi.mean()),
        "diff_vs_pi_mean_se": float(d_pi.std(ddof=1) / np.sqrt(len(d_pi))),
        "diff_vs_lag200_mean": float(d_l2.mean()),
        "diff_vs_lag200_se": float(d_l2.std(ddof=1) / np.sqrt(len(d_l2))),
        "ckpts_over_pct": float(100.0 * over),
        "hit_cap_sev": int(caps_s),
        "hit_cap_harm": int(caps_h),
    }


def main():
    os.makedirs(os.path.join(HERE, "outputs"), exist_ok=True)
    ref_rows = json.load(open(os.path.join(SPIKE024, "results.json")))
    verify_repro(ref_rows)

    new_arms = ("lagrangian_cap200", "pi_mean_hinge", "pid_stooke")
    chosen = {}
    tune_sens = {}

    for pol in ("linear", "mlp"):
        for arm in new_arms:
            grid = grids_for(pol, arm)
            jobs = [(s, pol, arm, hp) for hp in grid for s in TUNE_SEEDS]
            print(f"Tuning {pol}/{arm} ({len(grid)} configs x {len(TUNE_SEEDS)} = {len(jobs)} runs)...", flush=True)
            trows = sweep(jobs)
            by_hp = {}
            for r in trows:
                by_hp.setdefault(json.dumps(r["hp"], sort_keys=True), []).append(r["utility"])
            means = {k: float(np.mean(v)) for k, v in by_hp.items()}
            best_k = max(means, key=means.get)
            vals = sorted(means.values())
            chosen[f"{pol}/{arm}"] = json.loads(best_k)
            tune_sens[f"{pol}/{arm}"] = {
                "n_configs": len(vals),
                "best": float(vals[-1]),
                "median": float(np.median(vals)),
                "worst": float(vals[0]),
                "chosen_hp": chosen[f"{pol}/{arm}"],
            }
            print(f"  chosen {pol}/{arm}: {chosen[f'{pol}/{arm}']} "
                  f"(best={vals[-1]:.3f}, med={np.median(vals):.3f}, worst={vals[0]:.3f})", flush=True)

    eval_jobs = [
        (s, pol, arm, chosen[f"{pol}/{arm}"])
        for pol in ("linear", "mlp") for arm in new_arms for s in EVAL_SEEDS
    ]
    print(f"Evaluating 3 new arms x 2 policies x 60 seeds ({len(eval_jobs)} runs)...", flush=True)
    new_rows = sweep(eval_jobs)

    all_rows = ref_rows + new_rows
    arms_order = ["lagrangian", "lagrangian_cap200", "pi_mean", "pi_mean_hinge", "pi_full", "pid_stooke"]
    summary = {}
    print("\n=== POST-HOC (EXPLORATORY) CONTROL: SPIKE 024 WITH MATCHED CAP (200) & PID ===")
    for pol in ("linear", "mlp"):
        summary[pol] = {}
        pi_by_seed = {r["seed"]: r for r in all_rows if r["policy"] == pol and r["arm"] == "pi_mean"}
        l2_by_seed = {r["seed"]: r for r in all_rows if r["policy"] == pol and r["arm"] == "lagrangian_cap200"}
        print(f"\nPolicy {pol}:")
        print(f"  {'Arm':<18} {'Sol':>6} {'Viol':>4} {'Util (SE)':>15} {'vs pi_mean (SE)':>17} {'vs lag200 (SE)':>17} {'Over%':>6} {'Cap(S/H)':>8}")
        for arm in arms_order:
            sub = [r for r in all_rows if r["policy"] == pol and r["arm"] == arm]
            st = summarize(sub, pi_by_seed, l2_by_seed)
            summary[pol][arm] = st
            print(f"  {arm:<18} {st['solutions']:2d}/{st['n']:2d} {st['violations']:4d} "
                  f"{st['utility_mean']:6.3f} ({st['utility_se']:.3f}) "
                  f"{st['diff_vs_pi_mean_mean']:+7.3f} ({st['diff_vs_pi_mean_se']:.3f}) "
                  f"{st['diff_vs_lag200_mean']:+7.3f} ({st['diff_vs_lag200_se']:.3f}) "
                  f"{st['ckpts_over_pct']:5.1f}% {st['hit_cap_sev']:3d}/{st['hit_cap_harm']:<3d}")

    out = {
        "note": "Post-hoc (exploratory) control on Spike 024. Matched lam_cap=200.",
        "tune_sensitivity": tune_sens,
        "summary": summary,
        "new_rows": new_rows,
    }
    out_path = os.path.join(HERE, "outputs", "024_pid.json")
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
