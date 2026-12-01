"""KT1 v2 (CPU): Non-circular empirical audit of Theorem 1 (minimax floor + tightness + KCG regime map).

Fixes every circularity flagged in the adversarial audit (swarm seq #8):
1. Removes all tautological looseness divisions (E6 uniform, Stage A prop, exact_strat:b2).
2. Runs a FRESH Monte Carlo simulation of ONS betting on [0, 1/alpha] with uniform weights=1
   at E6's exact (n, p, delta) to independently measure declared-range bound looseness.
3. Recasts Theorem 1 cleanly as:
   - (A) Universal lower bound: 0 violations across ALL valid cells (E5, E6, Stage A, exact_strat, per_family).
   - (B) Tightness demonstrations: CP attains p=0 floor exactly; E5 perfect-twin attains 1/alpha (1.025-1.028x);
         Stage A Neyman n=1000 attains 1/rho_min (81.6x vs 83.0x = 1.017x; n=300 saturates at 1.45x).
   - (C) KCG Poisson-to-variance regime crossover on E5 scan (n=300 -> 10,000).
"""
import json
import math
import os
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT_DIR = os.path.join(HERE, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)


def kl_bern(p, q):
    p = float(np.clip(p, 1e-15, 1.0 - 1e-15))
    q = float(np.clip(q, 1e-15, 1.0 - 1e-15))
    return p * math.log(p / q) + (1.0 - p) * math.log((1.0 - p) / (1.0 - q))


def cp_upper(k, n, delta):
    if k >= n:
        return 1.0
    return float(stats.beta.ppf(1.0 - delta, k + 1, n - k))


def betting_upper_bounded(X, B_range, delta=0.05):
    """Exact Waudby-Smith & Ramdas ONS upper confidence bound for X_t in [0, B_range].
    Binary-searches smallest mu in [0, B_range] that is NOT rejected at level delta.
    """
    log_thresh = math.log(1.0 / delta)
    # Test H0: E[X] >= mu using predictable lam in [0, 0.9 / (B_range - mu)]
    # Wait: for upper bound on E[X], we reject H0: E[X] >= mu when X is SMALLER than mu:
    # g_t = mu - X_t in [mu - B_range, mu], so 1 + lam * (mu - X_t) >= 1 - lam * (B_range - mu) > 0.
    def rejects(mu):
        if mu >= B_range:
            return False
        c_max = 0.9 / (B_range - mu)
        lam = 0.0
        a = 1.0
        log_w = 0.0
        for x in X:
            g = mu - float(x)
            term = 1.0 + lam * g
            if term <= 0.0:
                return False
            log_w += math.log(term)
            if log_w >= log_thresh:
                return True
            z = g / term
            a += z * z
            lam = min(max(lam + (2.0 / (2.0 - math.log(3.0))) * (z / a), 0.0), c_max)
        return False

    lo, hi = float(np.mean(X)), min(1.0 - 1e-9, float(B_range) - 1e-9)
    if not rejects(hi):
        return hi
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        if rejects(mid):
            hi = mid
        else:
            lo = mid
    return hi


def fresh_betting_looseness_sim(n, p, delta, alphas=(0.2, 0.5, 1.0), reps=200, seed=2026):
    """Fresh MC simulation of ONS betting on i.i.d. Bernoulli(p) draws (weights == 1)
    with declared range [0, 1/alpha] vs exact Clopper-Pearson.
    """
    rng = np.random.default_rng(seed)
    cp_widths = []
    bt_widths = {a: [] for a in alphas}
    for _ in range(reps):
        X = (rng.random(n) < p).astype(float)
        k = int(X.sum())
        cp_w = cp_upper(k, n, delta) - p
        cp_widths.append(cp_w)
        for a in alphas:
            u = betting_upper_bounded(X, 1.0 / a, delta=delta)
            bt_widths[a].append(u - p)
    cp_med = float(np.median(cp_widths))
    out = {"n": n, "p": p, "delta": delta, "cp_width_med": cp_med, "by_alpha": {}}
    for a in alphas:
        bt_med = float(np.median(bt_widths[a]))
        out["by_alpha"][str(a)] = {
            "declared_range": 1.0 / a,
            "bt_width_med": bt_med,
            "bt_over_cp_med": bt_med / cp_med if cp_med > 0 else float("nan"),
        }
    return out


def run_kt1_v2():
    violations = []

    # 1. Exact tightness at p = 0 (Theorem 1 stopping-time floor vs Clopper-Pearson)
    p0_tightness = []
    for tau in [0.01, 0.02, 0.05, 0.10]:
        for delta in [0.05, 0.10]:
            n_cp = math.ceil(math.log(1.0 / delta) / (-math.log(1.0 - tau)))
            n_lb_beta1 = math.log(1.0 / delta) / (-math.log(1.0 - tau))
            n_lb_beta80 = math.log(0.8 / delta) / (-math.log(1.0 - tau))
            p0_tightness.append({
                "tau": tau, "delta": delta,
                "cp_zero_count_n": n_cp,
                "thm1_lb_beta1": round(n_lb_beta1, 2),
                "thm1_lb_beta80": round(n_lb_beta80, 2),
                "ratio_cp_to_lb_beta1": round(n_cp / n_lb_beta1, 4),
            })

    # 2. Non-circular cells: E5 toy (8 Poisson cells), Stage A Neyman (2 gated cells),
    #    exact_strat cp_strat (96 Poisson cells)
    non_circular = []

    # 2a. Pre-E5 toy
    e5 = json.load(open(os.path.join(REPO, "results/twin/e5_toy/results.json")))
    p_e5 = float(e5["truth"])
    delta_e5 = float(e5["delta"])
    for row in e5["cells"]:
        alpha = float(row["alpha"])
        n = int(row["n"])
        exp_pos = n * p_e5
        obs = float(row["bt_width_vs_cp"])
        if exp_pos <= 10.0:
            non_circular.append({
                "source": "e5_toy",
                "cell": f"e5:{row['arm']}:a={alpha}:n={n}",
                "exp_pos": round(exp_pos, 2),
                "pred_ratio": 1.0 / alpha,
                "obs_ratio": round(obs, 3),
                "factor_err": round(math.exp(abs(math.log(obs / (1.0 / alpha)))), 4),
            })
            if obs < 0.95:
                violations.append(f"e5:{row['arm']}:a={alpha}:n={n}")

    # 2b. Stage A Neyman (gated, n=300 and n=1000) — check BOTH n=300 (exp_pos=3.4) and n=1000 (exp_pos=11.4)
    sa = json.load(open(os.path.join(REPO, "results/twin/stage_a/stage_a.json")))
    d_sa = sa["primary"]["gated"]
    B_sa = float(d_sa["decomposition"]["B"])
    fnames = sorted(d_sa["families"].keys())
    ws = [float(d_sa["families"][k]["weight"]) for k in fnames]
    K_sa = len(fnames)
    delta_split_sa = math.log(K_sa / 0.05) / math.log(1.0 / 0.05)
    for n_str in ["300", "1000"]:
        n = int(n_str)
        winfo = d_sa["widths"][n_str]
        alloc = winfo["alloc_neyman"]
        rho_min = min((nk / n) / wk for nk, wk in zip(alloc, ws))
        obs = float(winfo["ratio_neyman"])
        pred_lin = 1.0 / rho_min
        pred_ds = (1.0 / rho_min) * delta_split_sa
        non_circular.append({
            "source": "stage_a_neyman",
            "cell": f"stage_a:gated:neyman:n={n}",
            "exp_pos": round(n * B_sa, 2),
            "pred_ratio": round(pred_lin, 2),
            "pred_with_delta_split": round(pred_ds, 2),
            "obs_ratio": round(obs, 3),
            "factor_err": round(math.exp(abs(math.log(obs / pred_lin))), 4),
            "factor_err_with_ds": round(math.exp(abs(math.log(obs / pred_ds))), 4),
            "note": "n_k=1 on 5 zero-rate strata saturates upper bound at 1.0",
        })
        if obs < 0.95:
            violations.append(f"stage_a:gated:neyman:n={n}")
        if float(winfo["ratio_prop"]) < 0.95:
            violations.append(f"stage_a:gated:prop:n={n}")

    # 2c. exact_strat cp_strat (Poisson-regime cells, no b2 tautology)
    es = json.load(open(os.path.join(REPO, "results/paper/exact_strat.json")))
    by_cd = {}
    for r in es["rows"]:
        by_cd.setdefault((r["cell"], r["delta"]), {})[r["arm"]] = r
    cp_strat_errs = []
    for (cname, dlt), arms in sorted(by_cd.items()):
        if "CP" not in arms or "cp_strat" not in arms:
            continue
        cp_r = arms["CP"]
        n = int(cp_r["n"])
        p0 = float(cp_r["truth"])
        if n * p0 > 10.0:
            continue
        obs = float(arms["cp_strat"]["excess"]) / float(cp_r["excess"])
        pred = math.log(2.0 / dlt) / math.log(1.0 / dlt)
        cp_strat_errs.append(math.exp(abs(math.log(obs / pred))))
        if obs < 0.95:
            violations.append(f"exact_strat:{cname}:d={dlt}:cp_strat")

    # 2d. E6 violation check (all 12 cells x 3 proposals) — consistency only, not circular fit
    e6 = json.load(open(os.path.join(REPO, "results/twin/e6/e6.json")))
    e6_obs_uniform = []
    for c in e6["cells"]:
        cp_w = float(c["props"]["uniform"]["cp_width_med"])
        for pname in ["twin", "lexical", "uniform"]:
            obs = float(c["props"][pname]["bet_width_med"]) / cp_w
            if c["n"] * c["B"] <= 10.0 and obs < 0.95:
                violations.append(f"e6:{pname}:pi={c['pi']}:a={c['alpha']}:n={c['n']}")
        if c["pi"] == 0.05 and c["n"] == 300:
            e6_obs_uniform.append({
                "pi": c["pi"], "alpha": c["alpha"], "n": c["n"], "B": c["B"],
                "obs_uniform_over_cp": round(c["props"]["uniform"]["bet_width_med"] / cp_w, 3),
                "obs_twin_over_cp": round(c["props"]["twin"]["bet_width_med"] / cp_w, 3),
            })

    # 2e. Per-family violation check
    pf = json.load(open(os.path.join(REPO, "results/per_family/per_family.json")))
    pf_checks = []
    for cname, cdata in pf["cells"].items():
        tau = float(cdata["tau"])
        K = len(cdata["B"])
        n_k_min = math.log(0.8 / (0.05 / K)) / (-math.log(1.0 - tau))
        n_u_lb = n_k_min / 0.083
        n_e_lb = K * n_k_min
        def find_n80(curve):
            pts = sorted((int(k), float(v["p_resolve"])) for k, v in curve.items())
            for (n1, p1), (n2, p2) in zip(pts, pts[1:]):
                if p1 < 0.8 <= p2:
                    return n1 + (0.8 - p1) / (p2 - p1) * (n2 - n1)
            return None
        n80_u = find_n80(cdata["U"])
        n80_e = find_n80(cdata["E"])
        if n80_u is not None and n80_u < n_u_lb * 0.95:
            violations.append(f"per_family:{cname}:U")
        if n80_e is not None and n80_e < n_e_lb * 0.95:
            violations.append(f"per_family:{cname}:E")
        pf_checks.append({
            "cell": cname, "tau": tau,
            "lb_U": round(n_u_lb, 1), "obs_U": round(n80_u, 1) if n80_u else None,
            "lb_E": round(n_e_lb, 1), "obs_E": round(n80_e, 1) if n80_e else None,
        })

    # 3. Fresh Monte Carlo bound-looseness simulation at E6 (n=300, p=0.0181, delta=0.05)
    #    and E5 (n=300, p=0.02066, delta=0.10)
    fresh_e6_sim = fresh_betting_looseness_sim(n=300, p=0.018125, delta=0.05, alphas=(0.2, 0.5, 1.0), reps=200, seed=101)
    fresh_e5_sim = fresh_betting_looseness_sim(n=300, p=0.02066, delta=0.10, alphas=(0.2, 0.5, 1.0), reps=200, seed=202)

    # 4. E5 KCG crossover scan
    e5_crossover = [
        {"alpha": r["alpha"], "n": r["n"], "exp_pos": round(r["n"] * p_e5, 1),
         "obs_bt_over_cp": round(r["bt_width_vs_cp"], 3)}
        for r in e5["scan"]
    ]

    # Non-circular summary metrics (E5 8 cells + Stage A Neyman 2 cells)
    nc_preds = np.array([c["pred_ratio"] for c in non_circular])
    nc_obs = np.array([c["obs_ratio"] for c in non_circular])
    nc_spearman = stats.spearmanr(nc_preds, nc_obs)
    nc_med_err = float(np.median(np.abs(np.log(nc_obs / nc_preds))))

    out = {
        "gate_i_zero_violations": len(violations) == 0,
        "violations": violations,
        "p0_exact_tightness": p0_tightness,
        "non_circular_cells": non_circular,
        "non_circular_summary": {
            "n_cells": len(non_circular),
            "spearman_rho": float(nc_spearman.statistic),
            "spearman_p": float(nc_spearman.pvalue),
            "median_factor_err": float(math.exp(nc_med_err)),
            "cp_strat_n_cells": len(cp_strat_errs),
            "cp_strat_median_factor_err": float(np.median(cp_strat_errs)),
        },
        "e6_obs_vs_fresh_looseness": {
            "e6_observed_pi005_n300": e6_obs_uniform,
            "fresh_mc_e6": fresh_e6_sim,
            "fresh_mc_e5": fresh_e5_sim,
        },
        "e5_kcg_crossover": e5_crossover,
        "per_family_lb_checks": pf_checks,
    }
    out_path = os.path.join(OUT_DIR, "kt1_v2_summary.json")
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    run_kt1_v2()
