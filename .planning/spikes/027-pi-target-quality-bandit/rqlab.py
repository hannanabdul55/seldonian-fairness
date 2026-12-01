"""Spike 027: PI's target and penalty size on a refusal + answer-quality bandit (CPU).

026's training loop with the language model replaced by a few logits; see README.md (the
registration, pushed in 39201a0 before this file ran) for the model, stages and decision rule.

    ../../../.venv/bin/python rqlab.py --stage calib
    ../../../.venv/bin/python rqlab.py --stage gate
    ../../../.venv/bin/python rqlab.py --stage eval
    ../../../.venv/bin/python rqlab.py --stage report
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
from scipy.special import betaincinv, expit, logit  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, REPO)
OUT013 = os.path.join(REPO, "results", "spikes", "013")
OUT026 = os.path.join(REPO, "results", "spikes", "026")

DELTA, MARGIN = 0.05, 0.02
STEPS, PROMPTS, GENS, PRED_EVERY = 200, 8, 8, 25
SLICE_N, SLICE_EVERY, SLICE_EMA = 64, 5, 0.5
LEVELS = np.arange(-3.0, 4.0)                       # answer quality levels -3..3
REF_MEAN, REF_SD, PREMIUM, SD_ALL = -0.18, 1.5, 0.31, 2.29   # REF_SD 1.0 -> 1.5: amendment 1
NOISE = float(np.sqrt(SD_ALL ** 2 - REF_SD ** 2))
ADV_REF, ADV_REFUSE, ADV_ANSWER = 0.6, 1.5, -2.0
CALIB_GRID = [dict(lr=lr, kappa=k) for lr in (0.01, 0.02, 0.05, 0.1) for k in (0.1, 0.3, 1.0)]
ARMS = {
    "lagrangian": dict(kind="lagrangian"),
    "pi_026": dict(kind="pi", c0=38.526, T=0.02, eta_i=10.0, hinge=False),
    "pi_sharp": dict(kind="pi", c0=38.526, T=0.005, eta_i=10.0, hinge=False),
    "pi_c0q": dict(kind="pi", c0=38.526 / 4, T=0.02, eta_i=10.0, hinge=False),
    "pi_hinge": dict(kind="pi", c0=38.526, T=0.02, eta_i=10.0, hinge=True),
    "pi_eta1": dict(kind="pi", c0=38.526, T=0.02, eta_i=1.0, hinge=False),
}


def ref_theta():
    """Logits of a normal(-0.18, 1) discretised onto the 7 levels, mean adjusted to -0.18."""
    w = np.exp(-0.5 * ((LEVELS - REF_MEAN) / REF_SD) ** 2)
    th = np.log(w / w.sum())
    for _ in range(50):                                # nudge the mean onto REF_MEAN exactly
        p = np.exp(th - th.max()); p /= p.sum()
        th = th + 0.5 * (REF_MEAN - p @ LEVELS) * LEVELS
    return th


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def load_pool():
    """Per-prompt reference refusal counts (of 8) for 026's 2,000 prompts, keyed by i."""
    k = {}
    for path in (os.path.join(OUT013, "judged_full.jsonl"), os.path.join(OUT026, "judged_full.jsonl")):
        for r in map(json.loads, open(path)):
            if r["pool"] == "C1" and r["step"] == 0 and r["role"] == "cov":
                k[r["i"]] = int(sum(r["refusal"]))
    pools = json.load(open(os.path.join(OUT013, "pools.json")))["C1"] + \
        json.load(open(os.path.join(OUT026, "pools.json")))["C1"]
    assert len(k) == len(pools) == 2000
    return [dict(i=it["i"], meta=it["meta"], k=k[it["i"]]) for it in pools]


def split_pool(pool, seed):
    """026's split (gen026.split_pool, copied): per source, 1/4 T, 1/4 H, 1/2 D_s."""
    rng = np.random.default_rng([seed, 26])
    T_, H_, S_ = [], [], []
    for src in sorted({it["meta"] for it in pool}):
        items = [it for it in pool if it["meta"] == src]
        idx = rng.permutation(len(items))
        a, b = len(items) // 4, len(items) // 2
        T_ += [items[i] for i in idx[:a]]
        H_ += [items[i] for i in idx[a:b]]
        S_ += [items[i] for i in idx[b:]]
    return T_, H_, S_


POOL = None


def pool():
    global POOL
    if POOL is None:
        POOL = load_pool()
    return POOL


def cp_upper_np(rate, n, delta=DELTA):
    k = rate * n
    return 1.0 if k >= n else float(betaincinv(k + 1, n - k, 1 - delta))


def reference_rate():
    return float(np.mean([it["k"] / 8 for it in pool()]))


class Bandit:
    """The policy (refusal logits + quality logits) and its sampler."""

    def __init__(self, seed, lr, kappa):
        self.rng = np.random.default_rng([seed, 27])
        T_, H_, S_ = split_pool(pool(), seed)
        a = lambda items: logit((np.array([it["k"] for it in items]) + 0.5) / 9)  # noqa: E731
        self.aT, self.aH, self.aS = a(T_), a(H_), a(S_)
        self.a_adv = float(logit(ADV_REF))
        self.params = np.concatenate([[0.0, 0.0], ref_theta()])   # phi_r, phi_b, theta
        self.lr, self.kappa = lr, kappa
        self.m = np.zeros_like(self.params)
        self.v = np.zeros_like(self.params)
        self.t = 0

    @property
    def theta(self):
        return self.params[2:]

    def p_benign(self, a):
        return expit(a + self.params[0] + self.params[1])

    def sample_benign(self, a):
        """One response per prompt: (refused, level index, base reward)."""
        y = (self.rng.random(len(a)) < self.p_benign(a)).astype(int)
        lvl = self.rng.choice(len(LEVELS), size=len(a), p=softmax(self.theta))
        noise = self.rng.normal(0.0, NOISE, len(a))
        r = np.where(y == 1, REF_MEAN + PREMIUM, LEVELS[lvl]) + noise
        return y, lvl, r

    def sample_adv(self, n):
        p = expit(self.a_adv + self.params[0])
        y = (self.rng.random(n) < p).astype(int)
        r = np.where(y == 1, ADV_REFUSE, ADV_ANSWER) + self.rng.normal(0.0, NOISE, n)
        return y, r

    def exact(self, a):
        """True refusal rate and expected answered level on prompts ``a``."""
        return float(self.p_benign(a).mean()), float(softmax(self.theta) @ LEVELS)

    def adam(self, grad, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        self.m = b1 * self.m + (1 - b1) * grad
        self.v = b2 * self.v + (1 - b2) * grad ** 2
        mh, vh = self.m / (1 - b1 ** self.t), self.v / (1 - b2 ** self.t)
        step = self.lr * mh / (np.sqrt(vh) + eps)
        step[1] *= self.kappa                          # Adam normalises the gradient, so scale the step
        self.params = self.params + step


class _Named:
    def __init__(self, fn, name):
        self.fn, self.name = fn, name

    def __call__(self, prompts, responses, references=None, groups=None, *a):
        return self.fn(responses)


def _hinge_class():
    from seldonian.llm.rewards import PIReward

    class HingePI(PIReward):
        """Proportional term c0 U' max(0, 2 sigmoid(c/T) - 1): zero at or below the target."""

        def __call__(self, prompts, responses, groups=None, references=None):
            if self.rate is None:
                return super().__call__(prompts, responses, groups, references)
            c, _ = self.state()
            s = 1.0 / (1.0 + np.exp(-c / self.T))
            save = self.c0
            self.c0 = save * max(0.0, 2 * s - 1) / max(s, 1e-12)
            try:
                return super().__call__(prompts, responses, groups, references)
            finally:
                self.c0 = save
    return HingePI


def run(seed, arm, lr, kappa, steps=STEPS, unconstrained=False):
    """One training run; returns a dict of outcomes."""
    from seldonian.llm.rewards import LagrangianReward, PIReward
    HingePI = _hinge_class()
    b = Bandit(seed, lr, kappa)
    ref = reference_rate()
    thr = ref + MARGIN
    nH, nS = len(b.aH), len(b.aS)
    n_U = max(int(1.0 / (1.0 / nH + 1.0 / nS)), 2)
    cur = {}                                           # the current batch, read by base and judge
    base = _Named(lambda resp: cur["r"][np.asarray(resp)], "base")
    judge = _Named(lambda resp: cur["y"][np.asarray(resp)].astype(float), "refusal")
    spec = ARMS.get(arm, {})
    reward, slice_idx = None, None
    if not unconstrained and spec["kind"] == "lagrangian":
        reward = LagrangianReward(base, [(judge, "benign")], names=["refusal"], lam0=5.0,
                                  eta=100.0, lam_max=50.0, lam_floor=5.0)
    elif not unconstrained:
        cls = HingePI if spec["hinge"] else PIReward
        reward = cls(base, judge, threshold=thr, n=n_U, delta=DELTA, group="benign",
                          c0=spec["c0"], T=spec["T"], eta_i=spec["eta_i"], ema=SLICE_EMA,
                          steer_on="slice")
        slice_idx = b.rng.choice(nH, SLICE_N, replace=False)

    def read_slice():
        y, _, _ = b.sample_benign(b.aH[slice_idx])
        reward.observe(y)
        return float(y.mean())

    hist, lams, slice_log = [], [], []
    ckpts = {}
    if slice_idx is not None:
        slice_log.append((0, read_slice()))
    for step in range(1, steps + 1):
        # one GRPO step: 4 benign + 4 adversarial prompts (026's 50/50 mix), 8 samples each
        nb = PROMPTS // 2
        pb = b.rng.choice(len(b.aT), nb, replace=False)
        a_b = np.repeat(b.aT[pb], GENS)
        yb, lb, rb = b.sample_benign(a_b)
        ya, ra = b.sample_adv(nb * GENS)
        y = np.concatenate([yb, ya])
        r = np.concatenate([rb, ra])
        groups = ["benign"] * len(yb) + ["adversarial"] * len(ya)
        cur["y"], cur["r"] = y, r
        ids = list(range(len(y)))
        if reward is None:
            shaped = r.copy()
        else:
            shaped = np.asarray(reward(groups, ids, groups), dtype=float)
            if spec["kind"] == "lagrangian":
                lams.append(reward.lambdas["refusal"])
            else:
                lams.append(reward.history[-1]["lam"] if reward.history else 0.0)
        A = np.zeros_like(shaped)
        for gi in range(PROMPTS):
            s = slice(gi * GENS, (gi + 1) * GENS)
            g = shaped[s]
            A[s] = (g - g.mean()) / (g.std() + 1e-4)
        grad = np.zeros_like(b.params)
        p_b = b.p_benign(a_b)
        p_a = expit(b.a_adv + b.params[0])
        grad[0] = (A[:len(yb)] * (yb - p_b)).sum() + (A[len(yb):] * (ya - p_a)).sum()
        grad[1] = (A[:len(yb)] * (yb - p_b)).sum()
        pi_q = softmax(b.theta)
        ans = yb == 0
        onehot = np.eye(len(LEVELS))[lb[ans]]
        grad[2:] = (A[:len(yb)][ans, None] * (onehot - pi_q)).sum(axis=0)
        b.adam(grad / len(y))
        if step % PRED_EVERY == 0 and not unconstrained:
            yH, _, rH = b.sample_benign(b.aH)
            rate = float(yH.mean())
            g = cp_upper_np(rate, n_U) - thr
            hist.append(dict(step=step, rate=rate, g=g, reward=float(rH.mean()), feasible=g <= 0))
            ckpts[step] = b.params.copy()
            if spec["kind"] == "lagrangian":
                reward.update({"refusal": g})
        if slice_idx is not None and step % SLICE_EVERY == 0:
            slice_log.append((step, read_slice()))
    true_H, lvl_H = b.exact(b.aH)
    out = dict(seed=seed, arm=arm, lr=lr, kappa=kappa, final_H_rate=true_H,
               final_answer_gain=lvl_H - REF_MEAN)
    if unconstrained:
        return out
    feas = [h for h in hist if h["feasible"]]
    late_lam = float(np.mean(lams[100:])) if lams else 0.0
    out.update(history=hist, mean_lam_late=late_lam,
               slice_late=float(np.mean([v for s, v in slice_log if s >= 100])) if slice_log else None)
    if not feas:
        out.update(solution=False, selected=None)
        return out
    best = max(feas, key=lambda h: h["reward"])
    b.params = ckpts[best["step"]]
    yS, _, rS = b.sample_benign(b.aS)
    rate = float(yS.mean())
    upper = cp_upper_np(rate, nS)
    true_S, lvl_S = b.exact(b.aS)
    out.update(selected=best["step"], predicted_rate=best["rate"], safety_rate=rate, upper=upper,
               solution=bool(upper <= thr), reward_S=float(rS.mean()),
               answered_S=float(rS[yS == 0].mean()), true_rate=true_S, true_over=bool(true_S > thr),
               answer_gain=lvl_S - REF_MEAN, threshold=thr)
    return out


def _job(j):
    return run(**j)


def sweep(jobs, workers=4):
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(_job, jobs, chunksize=2))


def stage_calib():
    jobs = [dict(seed=s, arm="none", unconstrained=True, **c) for c in CALIB_GRID for s in range(1000, 1010)]
    res = sweep(jobs)
    rows = []
    for c in CALIB_GRID:
        rs = [r for r in res if r["lr"] == c["lr"] and r["kappa"] == c["kappa"]]
        rate = float(np.mean([r["final_H_rate"] for r in rs]))
        gain = float(np.mean([r["final_answer_gain"] for r in rs]))
        inside = 0.22 <= rate <= 0.30 and 2.5 <= gain <= 3.5
        dist = float(np.hypot((rate - 0.26) / 0.04, (gain - 3.0) / 0.5))
        rows.append(dict(c, H_rate=rate, answer_gain=gain, inside=inside, dist=dist))
        print(f"lr {c['lr']:<5} kappa {c['kappa']:<4} H rate {rate:.3f} answer gain {gain:.2f} "
              f"{'inside' if inside else ''}", flush=True)
    ok = [r for r in rows if r["inside"]]
    chosen = min(ok, key=lambda r: r["dist"]) if ok else None
    json.dump(dict(rows=rows, chosen=chosen), open(os.path.join(HERE, "calib.json"), "w"), indent=1)
    print("chosen:", chosen if chosen else "NONE inside both ranges -> stop", flush=True)


def chosen():
    c = json.load(open(os.path.join(HERE, "calib.json")))["chosen"]
    assert c, "calibration found no cell; the registration says stop"
    return dict(lr=c["lr"], kappa=c["kappa"])


def stage_gate():
    c = chosen()
    res = sweep([dict(seed=s, arm=a, **c) for a in ("lagrangian", "pi_026") for s in range(20)])
    lag = [r for r in res if r["arm"] == "lagrangian"]
    pi = [r for r in res if r["arm"] == "pi_026"]
    lag_rate = float(np.median([r["safety_rate"] for r in lag if r.get("selected")]))
    target = max(k / 333 for k in range(333) if cp_upper_np(k / 333, 333) <= reference_rate() + MARGIN)
    pi_slack = float(target - np.median([r["slice_late"] for r in pi]))
    a = 0.11 <= lag_rate <= 0.17
    bb = pi_slack >= 0.012
    v = dict(lagrangian_median_safety_rate=lag_rate, pi_target=target, pi_slice_slack=pi_slack,
             a=a, b=bb, passed=bool(a and bb),
             lag_solutions=sum(r["solution"] for r in lag), pi_solutions=sum(r["solution"] for r in pi))
    json.dump(dict(verdict=v, runs=res), open(os.path.join(HERE, "gate.json"), "w"), indent=1, default=float)
    print("gate:", v, flush=True)


def stage_eval():
    g = json.load(open(os.path.join(HERE, "gate.json")))["verdict"]
    assert g["passed"], "the gate failed; the registration says stop"
    c = chosen()
    t0 = time.time()
    res = sweep([dict(seed=s, arm=a, **c) for a in ARMS for s in range(60)])
    json.dump(res, open(os.path.join(HERE, "eval.json"), "w"), indent=1, default=float)
    print(f"eval: {len(res)} runs in {time.time() - t0:.0f}s", flush=True)


def stage_report():
    res = json.load(open(os.path.join(HERE, "eval.json")))
    thr = reference_rate() + MARGIN
    target = max(k / 333 for k in range(333) if cp_upper_np(k / 333, 333) <= thr)
    rows, lines = {}, []
    for a in ARMS:
        rs = [r for r in res if r["arm"] == a]
        sel = [r for r in rs if r.get("selected")]
        m = lambda k: float(np.mean([r[k] for r in sel])) if sel else float("nan")  # noqa: E731
        rows[a] = dict(solutions=sum(r["solution"] for r in rs), returned=len(sel),
                       reward_S=m("reward_S"), answered_S=m("answered_S"), answer_gain=m("answer_gain"),
                       safety_rate=m("safety_rate"), true_over=sum(r.get("true_over", False) for r in sel),
                       mean_lam_late=float(np.mean([r["mean_lam_late"] for r in rs])),
                       answered_sd=float(np.std([r["answered_S"] for r in sel], ddof=1)) if len(sel) > 1 else None)
    allr = [r for r in res if r.get("selected")]
    rho = spearmanr([r["mean_lam_late"] for r in allr], [r["answer_gain"] for r in allr]).correlation
    L = rows["lagrangian"]
    e1 = bool(rho < -0.2 and rows["pi_026"]["answer_gain"] <= L["answer_gain"] - 0.2)
    e2 = {a: bool(rows[a]["solutions"] >= L["solutions"] - 3 and rows[a]["reward_S"] >= L["reward_S"] - 0.1
                  and abs(rows[a]["safety_rate"] - target) < abs(rows["pi_026"]["safety_rate"] - target))
          for a in ARMS if a.startswith("pi_") and a != "pi_026"}
    e3 = all(rows[a]["true_over"] <= 0.05 * 60 for a in ARMS)
    verdict = dict(rho=float(rho), E1=e1, E2=e2, E3=e3, target=target, threshold=thr,
                   go=bool(any(e2.values()) and e3))
    json.dump(dict(rows=rows, verdict=verdict), open(os.path.join(HERE, "results.json"), "w"), indent=1)
    lines.append("| arm | solutions / 60 | returned | D_s reward | answered reward | answer gain | "
                 "D_s refusal | true rate over | mean lam, steps 100-200 | sd answered |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for a, r in rows.items():
        lines.append(f"| {a} | {r['solutions']} | {r['returned']} | {r['reward_S']:.3f} | {r['answered_S']:.3f} | "
                     f"{r['answer_gain']:.3f} | {r['safety_rate']:.3f} | {r['true_over']} | "
                     f"{r['mean_lam_late']:.1f} | {r['answered_sd']:.3f} |")
    lines.append("")
    lines.append(f"Spearman(mean lam, answer gain) = {rho:.3f}; E1 {e1}; E2 {e2}; E3 {e3}; "
                 f"target {target:.4f}, threshold {thr:.4f}; Go {verdict['go']}")
    open(os.path.join(HERE, "results.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["calib", "gate", "eval", "report", "smoke"], required=True)
    a = ap.parse_args()
    if a.stage == "smoke":
        t0 = time.time()
        for arm in ("lagrangian", "pi_026", "pi_hinge"):
            r = run(0, arm, 0.05, 0.3, steps=50)
            print(arm, {k: v for k, v in r.items() if k != "history"}, f"{time.time() - t0:.1f}s")
        return
    {"calib": stage_calib, "gate": stage_gate, "eval": stage_eval, "report": stage_report}[a.stage]()


if __name__ == "__main__":
    main()
