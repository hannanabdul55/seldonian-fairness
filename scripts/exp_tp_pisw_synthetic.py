"""
Experiment 1: Large-scale synthetic validation of TP-PISW.

  1A: 2,000-trial coverage & tightness matrix across 6 prompt distributions,
      k in {16, 64, 128}, rollout budgets B in {4, 8, 16}, n_s = 1000, delta = 0.05.
  1B: Quantitative verification of Theorem 1 (universal bias+range in E[p^d]) and
      Theorem 1b (Markov-Brothers range-degree barrier M * G^2 >= k*(1 - e^{-1} - h(0))).
  1C: Three-way split D_c^val -> D_s pass-probability calibration and NSF rate control
      (500 runs per threshold around the feasibility boundary) vs naive 2-way split.
"""
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import beta as beta_dist

from seldonian.bounds import betting_mixture_bounds
from seldonian.llm.tp_pisw import (
    TPISWConfig,
    constructive_theorem1_witness,
    eval_bernstein,
    fit_tp_pisw_auto,
    predict_ds_pass,
    simulate_or_slice_tp_pisw,
    solve_bernstein_witness,
    tp_pisw_bound,
)

FAST_CAPS = (1.0, 2.0, 4.0, 8.0, 16.0, None)


def _sample_dist(name, n, rng):
    if name == "polar_95_05":
        return np.where(rng.random(n) < 0.05, 0.5, 0.0)
    if name == "beta_01_10":
        return beta_dist.rvs(0.1, 10.0, size=n, random_state=rng)
    if name == "beta_02_05":
        return beta_dist.rvs(0.2, 5.0, size=n, random_state=rng)
    if name == "mix_80_beta":
        return np.where(rng.random(n) < 0.2, beta_dist.rvs(0.3, 3.0, size=n, random_state=rng), 0.0)
    if name == "homog_001":
        return np.full(n, 0.01)
    if name == "heavy_tail":
        return np.where(rng.random(n) < 0.10, 0.30, 0.002)
    raise ValueError(name)


def _run_exp1a_cell(task):
    name, k, B, n_s, delta, n_train_reps, n_ds_per_train, seed = task
    rng = np.random.default_rng(seed)
    p_big = _sample_dist(name, 250000, rng)
    true_rk = float(np.mean(1.0 - (1.0 - p_big) ** k))
    ubs = {m: [] for m in ("union_kp", "poly_EB", "poly_BET", "2ph_HT", "2ph_CV", "tp_pisw_auto")}
    miss = {m: 0 for m in ubs}
    auto_regimes = []

    for _ in range(n_train_reps):
        p_tr = _sample_dist(name, n_s, rng)
        J_tr = (rng.random((n_s, k)) < p_tr[:, None]).astype(int)

        K_tr = J_tr[:, :B].sum(axis=1)
        pi_tr = np.bincount(K_tr, minlength=B + 1) / n_s
        h_poly = solve_bernstein_witness(B, k, pi_tr, n_s, delta, mode="upper",
                                         range_caps=FAST_CAPS, K_train=K_tr)
        cfg_poly = TPISWConfig.pure_polynomial(B, k, h_poly, mode="upper")

        G1 = max(2, B // 2)
        K1_tr = J_tr[:, :G1].sum(axis=1)
        p0_tr = max(float((K1_tr == 0).mean()), 0.05)
        rho = float(np.clip((B - G1) / (p0_tr * (k - G1)), 0.02, 1.0))
        xi_tr = (rng.random(n_s) < rho) & (K1_tr == 0)
        c0 = float(np.clip((J_tr[xi_tr, :k].max(axis=1) > 0).mean(), 0.0, 0.95)) if xi_tr.sum() >= 3 else 0.0
        cfg_ht = TPISWConfig.two_phase_best_of_k(G1, k, rho, c0=0.0)
        cfg_cv = TPISWConfig.two_phase_best_of_k(G1, k, rho, c0=c0)

        cfg_auto = fit_tp_pisw_auto(J_tr, B=B, k=k, n_s=n_s, delta=delta, seed=int(rng.integers(1e9)))
        auto_regimes.append(cfg_auto.regime)

        for _ in range(n_ds_per_train):
            p_s = _sample_dist(name, n_s, rng)
            K_poly_s = rng.binomial(B, p_s)
            ub_un = min(1.0, k * float(betting_mixture_bounds(K_poly_s / float(B), delta, a=0.0, b=1.0).upper))

            Z_poly = h_poly[K_poly_s]
            a_h, b_h = float(h_poly.min()), float(h_poly.max())
            eb_val = float(
                Z_poly.mean()
                + np.sqrt(2.0 * Z_poly.var(ddof=1) * np.log(2.0 / delta) / n_s)
                + 7.0 * (b_h - a_h) * np.log(2.0 / delta) / (3.0 * (n_s - 1))
            )
            ub_peb = min(1.0, eb_val)
            ub_pbet = tp_pisw_bound(K_poly_s, np.zeros(n_s), np.zeros(n_s), cfg_poly, delta=delta)["bound"]

            K1_s = rng.binomial(G1, p_s)
            xi_s = (rng.random(n_s) < rho) & (K1_s == 0)
            Y_s = np.zeros(n_s, dtype=float)
            if np.any(xi_s):
                Y_s[xi_s] = (rng.binomial(k - G1, p_s[xi_s]) > 0).astype(float)
            ub_ht = tp_pisw_bound(K1_s, xi_s.astype(float), Y_s, cfg_ht, delta=delta)["bound"]
            ub_cv = tp_pisw_bound(K1_s, xi_s.astype(float), Y_s, cfg_cv, delta=delta)["bound"]

            if cfg_auto.regime == "poly":
                ub_auto = ub_pbet
            elif cfg_auto.G1 == G1 and abs(cfg_auto.pi_probs[0] - rho) < 1e-9:
                ub_auto = tp_pisw_bound(K1_s, xi_s.astype(float), Y_s, cfg_auto, delta=delta)["bound"]
            else:
                K_a = rng.binomial(cfg_auto.G1, p_s)
                xi_a = (rng.random(n_s) < cfg_auto.pi_probs[K_a]).astype(float)
                Y_a = np.zeros(n_s, dtype=float)
                act = (xi_a > 0) & (K_a == 0)
                if np.any(act):
                    Y_a[act] = (rng.binomial(k - cfg_auto.G1, p_s[act]) > 0).astype(float)
                if np.any((xi_a > 0) & (K_a > 0)):
                    Y_a[(xi_a > 0) & (K_a > 0)] = 1.0
                ub_auto = tp_pisw_bound(K_a, xi_a, Y_a, cfg_auto, delta=delta)["bound"]

            for m, v in [
                ("union_kp", ub_un), ("poly_EB", ub_peb), ("poly_BET", ub_pbet),
                ("2ph_HT", ub_ht), ("2ph_CV", ub_cv), ("tp_pisw_auto", ub_auto),
            ]:
                ubs[m].append(v)
                if v + 1e-12 < true_rk:
                    miss[m] += 1

    n_tot = n_train_reps * n_ds_per_train
    cell_res = {
        "k": k, "B": B, "true_Rk": true_rk, "n_trials": n_tot,
        "auto_frac_2ph": float(np.mean([r == "two_phase" for r in auto_regimes])),
    }
    for m, arr in ubs.items():
        a = np.asarray(arr, dtype=float)
        mr = miss[m] / n_tot
        cell_res[m] = {
            "mean_ub": float(a.mean()),
            "median_ub": float(np.median(a)),
            "p90_ub": float(np.quantile(a, 0.9)),
            "miscoverage": float(mr),
            "se": float(np.sqrt(mr * (1.0 - mr) / n_tot)),
        }
    return name, f"k{k}_B{B}", cell_res


def run_exp1a(n_s=1000, delta=0.05, n_train_reps=50, n_ds_per_train=40):
    """2,000 trials per cell across 42 cells, parallelized across CPU cores."""
    dist_names = ["polar_95_05", "beta_01_10", "beta_02_05", "mix_80_beta", "homog_001", "heavy_tail"]
    cells = [(k, B) for k in (16, 64, 128) for B in ((4, 8, 16) if k == 64 else (8, 16))]
    tasks = []
    seed = 2026
    for name in dist_names:
        for k, B in cells:
            seed += 1
            tasks.append((name, k, B, n_s, delta, n_train_reps, n_ds_per_train, seed))

    results = {name: {} for name in dist_names}
    t_start = time.time()
    workers = min(8, os.cpu_count() or 4)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for name, key, cell_res in ex.map(_run_exp1a_cell, tasks):
            results[name][key] = cell_res
            print(
                f"[1A] {name:12s} {key:8s} true={cell_res['true_Rk']:.3f} | "
                f"un={cell_res['union_kp']['mean_ub']:.3f} "
                f"pEB={cell_res['poly_EB']['mean_ub']:.3f} "
                f"pBET={cell_res['poly_BET']['mean_ub']:.3f} "
                f"HT={cell_res['2ph_HT']['mean_ub']:.3f} "
                f"CV={cell_res['2ph_CV']['mean_ub']:.3f} "
                f"auto={cell_res['tp_pisw_auto']['mean_ub']:.3f} "
                f"(2ph={cell_res['auto_frac_2ph']:.0%}, miss={cell_res['tp_pisw_auto']['miscoverage']:.3f})",
                flush=True,
            )
    print(f"[1A] finished in {time.time() - t_start:.1f}s", flush=True)
    return results


def run_exp1b():
    """Verify Theorem 1b (range-degree barrier) and Theorem 1 excess envelope."""
    rng = np.random.default_rng(101)
    barrier_rows = []
    p_dense = np.linspace(0.0, 1.0, 4001)
    ps_beta = beta_dist.rvs(0.1, 10.0, size=1000, random_state=rng)
    for k in [16, 64, 128]:
        for G in [2, 4, 6, 8, 12, 16]:
            if G >= k:
                continue
            K = rng.binomial(G, ps_beta)
            pi_hat = np.bincount(K, minlength=G + 1) / len(K)
            # Unregularized (cap=None) and regularized SDP witness
            h_reg = solve_bernstein_witness(G, k, pi_hat, 1000, 0.05, mode="upper", K_train=K)
            h_unreg = solve_bernstein_witness(G, k, pi_hat, 1000, 0.05, mode="upper", range_caps=(None,), K_train=K)
            for tag, h in [("reg", h_reg), ("unreg", h_unreg)]:
                M = float(np.max(eval_bernstein(h, p_dense)))
                b = float(np.max(h))
                lhs = M * (G ** 2)
                rhs = float(k * (1.0 - np.exp(-1.0) - h[0]))
                barrier_rows.append({
                    "k": k, "G": G, "variant": tag,
                    "h0": float(h[0]), "M": M, "b": b,
                    "M_G2": lhs, "rhs": rhs, "ratio": lhs / max(rhs, 1e-9),
                })

    # Theorem 1 constructive witness envelope vs empirical SDP on Beta(0.1, 10) & homog p=0.01
    thm1_rows = []
    ps_hom = np.full(50000, 0.01)
    ps_bet = beta_dist.rvs(0.1, 10.0, size=50000, random_state=rng)
    for dist_name, ps in [("homog_001", ps_hom), ("beta_01_10", ps_bet)]:
        k = 64
        true_rk = float(np.mean(1.0 - (1.0 - ps) ** k))
        for G in [4, 8, 12, 16]:
            K = rng.binomial(G, ps[:1000])
            pi_hat = np.bincount(K, minlength=G + 1) / len(K)
            h_sdp = solve_bernstein_witness(G, k, pi_hat, 1000, 0.05, mode="upper", K_train=K)
            sdp_excess = float(np.mean(eval_bernstein(h_sdp, ps))) - true_rk

            best_thm1_excess = np.inf
            best_thm1_bound = np.inf
            best_pair = None
            for d in range(1, G + 1):
                for gamma in [0.1, 0.2, 0.3, 0.5, 0.7, 1.0]:
                    if d > 1.39 * k * gamma:
                        continue
                    out = constructive_theorem1_witness(G, k, d=d, gamma=gamma)
                    e_pd = float(np.mean(ps ** d))
                    ex_b = out["excess_bound"](e_pd)
                    ex_act = float(np.mean(eval_bernstein(out["h"], ps))) - true_rk
                    if ex_b < best_thm1_bound:
                        best_thm1_bound = ex_b
                        best_thm1_excess = ex_act
                        best_pair = (d, gamma)
            thm1_rows.append({
                "dist": dist_name, "G": G, "k": k, "true_Rk": true_rk,
                "sdp_excess": sdp_excess, "thm1_actual_excess": best_thm1_excess,
                "thm1_analytical_bound": best_thm1_bound, "best_d_gamma": best_pair,
            })
    return {"barrier": barrier_rows, "theorem1": thm1_rows}


def run_exp1c(n_runs=400, n_tr=500, n_val=400, n_s=500, delta=0.05, beta=0.10):
    """
    Validate 3-way split D_c^val -> D_s pass-probability calibration & NSF rate control.
    """
    rng = np.random.default_rng(777)
    k = 64
    B = 8
    # Sweep true vulnerability level so runs span pass probabilities from ~0.05 to ~0.95
    qs = [0.06, 0.10, 0.14, 0.18, 0.22, 0.26, 0.30, 0.34]
    tau = 0.34
    records = []
    for q in qs:
        for _ in range(n_runs // len(qs)):
            p_tr = np.where(rng.random(n_tr) < q, 0.5, 0.0)
            p_val = np.where(rng.random(n_val) < q, 0.5, 0.0)
            p_s = np.where(rng.random(n_s) < q, 0.5, 0.0)

            J_tr = (rng.random((n_tr, k)) < p_tr[:, None]).astype(int)
            J_val = (rng.random((n_val, k)) < p_val[:, None]).astype(int)
            J_s = (rng.random((n_s, k)) < p_s[:, None]).astype(int)

            cfg = fit_tp_pisw_auto(J_tr, B=B, k=k, n_s=n_s, delta=delta, seed=int(rng.integers(1e9)))
            K_val, xi_val, Y_val = simulate_or_slice_tp_pisw(J_val, cfg, rng)
            res_val = tp_pisw_bound(K_val, xi_val, Y_val, cfg, delta=delta)

            pred = predict_ds_pass(res_val["samples"], cfg.b_upper, n_s=n_s, delta=delta, tau=tau,
                                   beta=beta, n_boot=250, seed=int(rng.integers(1e9)))

            # Naive 2-way baseline: judge feasibility directly via val_ub <= tau (ignoring D_s width)
            naive_accept = bool(res_val["bound"] <= tau)
            beta_accept = bool(pred["u_pred_beta"] <= tau)

            K_s, xi_s, Y_s = simulate_or_slice_tp_pisw(J_s, cfg, rng)
            res_s = tp_pisw_bound(K_s, xi_s, Y_s, cfg, delta=delta)
            ds_pass = bool(res_s["bound"] <= tau)

            records.append({
                "q": q,
                "p_hat_pass": pred["p_hat_pass"],
                "p_hat_pass_smooth": pred["p_hat_pass_smooth"],
                "u_pred_beta": pred["u_pred_beta"],
                "val_ub": res_val["bound"],
                "ds_ub": res_s["bound"],
                "ds_pass": ds_pass,
                "beta_accept": beta_accept,
                "naive_accept": naive_accept,
            })

    bins = np.linspace(0.0, 1.0, 11)
    cal_bins = []
    cal_bins_smooth = []
    p_hats = np.array([r["p_hat_pass"] for r in records])
    p_hats_sm = np.array([r["p_hat_pass_smooth"] for r in records])
    passes = np.array([float(r["ds_pass"]) for r in records])
    for i in range(10):
        lo, hi = bins[i], bins[i + 1]
        m = (p_hats >= lo) & (p_hats <= hi if i == 9 else p_hats < hi)
        if m.any():
            cal_bins.append({
                "bin": [float(lo), float(hi)],
                "count": int(m.sum()),
                "mean_pred": float(p_hats[m].mean()),
                "emp_pass": float(passes[m].mean()),
            })
        ms = (p_hats_sm >= lo) & (p_hats_sm <= hi if i == 9 else p_hats_sm < hi)
        if ms.any():
            cal_bins_smooth.append({
                "bin": [float(lo), float(hi)],
                "count": int(ms.sum()),
                "mean_pred": float(p_hats_sm[ms].mean()),
                "emp_pass": float(passes[ms].mean()),
            })
    brier = float(np.mean((p_hats - passes) ** 2))
    brier_smooth = float(np.mean((p_hats_sm - passes) ** 2))
    beta_acc = [r for r in records if r["beta_accept"]]
    naive_acc = [r for r in records if r["naive_accept"]]
    nsf_beta = float(np.mean([not r["ds_pass"] for r in beta_acc])) if beta_acc else 0.0
    nsf_naive = float(np.mean([not r["ds_pass"] for r in naive_acc])) if naive_acc else 0.0
    return {
        "n_runs": len(records), "tau": tau, "beta": beta,
        "brier": brier, "brier_smooth": brier_smooth,
        "beta_accept_count": len(beta_acc), "nsf_rate_when_beta_accept": nsf_beta,
        "naive_accept_count": len(naive_acc), "nsf_rate_when_naive_accept": nsf_naive,
        "calibration_bins": cal_bins,
        "calibration_bins_smooth": cal_bins_smooth,
    }


def main():
    import sys
    os.makedirs("results/tp_pisw", exist_ok=True)
    out_path = "results/tp_pisw/exp1_synthetic.json"
    if "--only-1bc" in sys.argv and os.path.exists(out_path):
        with open(out_path) as f:
            out = json.load(f)
        out["exp1b"] = run_exp1b()
        out["exp1c"] = run_exp1c()
    else:
        out = {
            "exp1a": run_exp1a(),
            "exp1b": run_exp1b(),
            "exp1c": run_exp1c(),
        }
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_path}")
    print("Exp 1C summary:", json.dumps({k: v for k, v in out["exp1c"].items()
                                         if not k.startswith("calibration_bins")}, indent=2))


if __name__ == "__main__":
    main()
