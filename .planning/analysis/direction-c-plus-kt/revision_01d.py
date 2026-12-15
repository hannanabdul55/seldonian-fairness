"""Revision 01d: computations requested by the third independent review.

Adds sections L and M to outputs/revision_01.json (run after revision_01.py, 01b, 01c).

L. Like-for-like attribution of PPI++ over-rejection. For each of the seven settings and each n in the
   audit grid, the archived PPI++ bootstrap-t size (section G) is compared with
   (i)  the SAME bootstrap-t code (`ppipp_boot_t_batch`) with the proxy removed (lambda = 0), run on the
        SAME realistic null sampler with 10,000 replicates, and
   (ii) the exact size of the proxy-free paired Wald and asymptotic Tango tests at that sampler's
        (p01, p10).
M. ASI under an adversarial proxy at matched label budgets. Null law d in {-1, 0, +1} with
   Delta = m and discordance theta; ASI labels flagged pairs (f != 0) with probability 1 and unflagged
   pairs with probability q_min, and uses X = f + (xi / pi) (d - f) with a normal upper bound.
     - "adversarial": the proxy flags every improvement (f = d = -1) and a fraction of concordant pairs
       (false alarms), and hides every regression (f = 0 when d = +1), so labels are steered away from
       regressions;
     - "uninformative": the proxy flags nothing (the earlier stress test; uniform thinning).
   n_gen is chosen so that the expected number of labeled pairs matches a budget B; the proxy-free
   comparators label B pairs uniformly: Tango-Exact and asymptotic Tango (exact size), and the ONS
   betting test (M4b) on the same ASI X.
"""
import json
import math
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from revision_01 import OUT, PairedExact  # noqa: E402
from revision_01c import wald_reject  # noqa: E402
from overnight_01_ppipp_audit import (  # noqa: E402
    build_realistic_null_sampler, load_all_7_settings, ppipp_boot_t_batch, sample_df,
)
from kt3_v2_twophase import betting_rejects_m  # noqa: E402

M, DELTA = 0.05, 0.05
Z = stats.norm.ppf(1 - DELTA)


def section_l(out, rng):
    g = out["G_ppipp_observed_pi_symmetric"]
    settings = {name: (y0, y1, p0, p1) for name, y0, y1, p0, p1 in load_all_7_settings()}
    res = {}
    for n_key, row in g.items():
        n = int(n_key)
        eng = PairedExact(n, M, n_theta=3)
        rw, rt = wald_reject(eng), eng.reject_tango()
        cells = []
        for name, t_ppi in zip(row["settings"], row["type1"]):
            outcomes, probs, meta = build_realistic_null_sampler(*settings[name], target_m=M)
            rej = 0
            for _ in range(5):
                d_l, _ = sample_df(outcomes, probs, 2000, n, rng)
                zeros_l = np.zeros_like(d_l)
                zeros_u = np.zeros((d_l.shape[0], 2))
                r, _, lam = ppipp_boot_t_batch(d_l, zeros_l, zeros_u, M, delta=DELTA, B_boot=199, rng=rng)
                assert float(np.abs(lam).max()) == 0.0
                rej += int(r.sum())
            th = meta["pi_D"]
            pm = eng.cell_pmf((th + M) / 2, (th - M) / 2)
            cells.append({
                "setting": name, "pi_D": round(th, 4), "ppipp": t_ppi,
                "boot_t_lambda0": round(rej / 10000, 4),
                "wald_exact": round(float(pm[rw].sum()), 4),
                "tango_exact": round(float(pm[rt].sum()), 4),
            })
            print(n, cells[-1], flush=True)
        res[n_key] = cells
    out["L_ppipp_like_for_like"] = {
        "note": "PPI++ (section G) vs the same bootstrap-t with lambda = 0 on the same sampler (10,000 reps, "
                "MC SE <= 0.0023), and exact Wald / Tango at the sampler's (p01, p10).",
        "by_n": res,
    }


def asi_case(theta, m, q_min, budget, p_fa, mode, reps, rng, n_bet=2000):
    p01, p10 = (theta + m) / 2, (theta - m) / 2
    if mode == "adversarial":
        w_flag = p10 + (1 - theta) * p_fa
    else:
        w_flag = 0.0
    n_gen = int(round(budget / (w_flag + (1 - w_flag) * q_min)))
    u = rng.random((reps, n_gen))
    d = np.where(u < p01, 1.0, np.where(u < p01 + p10, -1.0, 0.0))
    if mode == "adversarial":
        fa = (rng.random((reps, n_gen)) < p_fa) & (d == 0)
        f = np.where(d == -1, -1.0, np.where(fa, 1.0, 0.0))
    else:
        f = np.zeros_like(d)
    pi = np.where(f != 0, 1.0, q_min)
    xi = (rng.random((reps, n_gen)) < pi).astype(float)
    X = f + (xi / pi) * (d - f)
    mx, sx = X.mean(axis=1), X.std(axis=1, ddof=1)
    ub = np.where(sx > 1e-12, mx + Z * sx / math.sqrt(n_gen), mx)
    t_asi = float(np.mean(ub < m))
    M_range = max(1.0 / q_min, 1.0) + 1.0
    t_bet = float(np.mean([betting_rejects_m(X[i], M_range, m, delta=DELTA) for i in range(min(n_bet, reps))]))
    return {"mode": mode, "theta": theta, "m": m, "q_min": q_min, "budget_pairs": budget, "n_gen": n_gen,
            "mean_labeled_pairs": round(float(xi.sum(axis=1).mean()), 1),
            "type1_asi": round(t_asi, 4), "type1_m4b": round(t_bet, 4), "reps_asi": reps,
            "reps_m4b": min(n_bet, reps)}


def section_m(out, rng):
    rows = []
    tango_cache = {}
    for m in (0.05, 0.02):
        for theta in (0.08, 0.12):
            for q_min in (0.2, 0.1):
                for budget in (100, 200, 400):
                    for mode in ("adversarial", "uninformative"):
                        r = asi_case(theta, m, q_min, budget, 0.05, mode, 10000, rng)
                        key = (budget, m, theta)
                        if key not in tango_cache:
                            eng = PairedExact(budget, m)
                            pm = eng.cell_pmf((theta + m) / 2, (theta - m) / 2)
                            tango_cache[key] = (round(float(pm[eng.reject_chan()].sum()), 4),
                                                round(float(pm[eng.reject_tango()].sum()), 4))
                        r["tango_exact_uniform"], r["tango_asym_uniform"] = tango_cache[key]
                        rows.append(r)
                        print(r, flush=True)
    out["M_asi_adversarial_matched_budget"] = {
        "note": "Delta = m; ASI labels f != 0 w.p. 1 and f = 0 w.p. q_min; adversarial proxy flags all "
                "improvements and 5% of concordant pairs and hides all regressions; n_gen chosen so the "
                "expected labeled pairs equal the budget; Tango tests label the budget uniformly (exact size).",
        "rows": rows,
    }


def main():
    out = json.load(open(OUT))
    rng = np.random.default_rng(20261207)
    if "--m-only" not in sys.argv:
        section_l(out, rng)
        with open(OUT, "w") as fh:
            json.dump(out, fh, indent=1)
    section_m(out, rng)
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
