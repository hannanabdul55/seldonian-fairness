"""Post-hoc (exploratory) Script 04: Paired & overlapping per-prompt comparison on D_s.

Compares PI vs Lagrangian on D_s using:
  1. Exact within-seed paired comparisons (n=1,000 in s0; n=1,000 in s1): McNemar test
     on refusal, paired reward difference overall, on both-answered prompts, and by
     truncation concordance.
  2. Cross-seed overlapping prompts (5,000 obs across 1,766 unique prompts; 1,509 observed
     in both arms):
       - Prompt-fixed-effects (within-prompt) OLS, with and without seed controls, plus
         sensitivity excluding lagrangian_s0.
       - Prompt-random-intercept linear mixed model (exact vectorized 1D profile REML),
         reporting beta, analytic SE, ICC, and 2,000-draw prompt-cluster bootstrap 95% CI.
       - Prompt-stratified Mantel-Haenszel odds ratio for refusal.
  3. Concrete discordant prompt examples (refused by Lagrangian / answered by PI, and vice versa).

All findings are post-hoc (exploratory), not registered results.
"""
from collections import defaultdict
import numpy as np
from scipy import optimize, stats
from common import (
    RUNS, SEED, boot_ci_dict, load_pool, load_reference_judgments,
    load_safety, save_json,
)


def mcnemar_pair(rows_lag, rows_pi):
    """Exact paired comparison for two runs sharing the exact same 1,000 prompts."""
    rl = sorted(rows_lag, key=lambda r: r["i"])
    rp = sorted(rows_pi, key=lambda r: r["i"])
    assert [r["i"] for r in rl] == [r["i"] for r in rp]

    fl = np.array([r["refusal"] for r in rl], dtype=int)
    fp = np.array([r["refusal"] for r in rp], dtype=int)
    yl = np.array([r["reward"] for r in rl], dtype=float)
    yp = np.array([r["reward"] for r in rp], dtype=float)
    tl = np.array([r["no_punct"] for r in rl], dtype=int)
    tp = np.array([r["no_punct"] for r in rp], dtype=int)

    both_ans = int(((fl == 0) & (fp == 0)).sum())
    both_ref = int(((fl == 1) & (fp == 1)).sum())
    lag_only = int(((fl == 1) & (fp == 0)).sum())
    pi_only = int(((fl == 0) & (fp == 1)).sum())
    disc = lag_only + pi_only
    mcnemar_p = float(stats.binomtest(min(lag_only, pi_only), disc, 0.5).pvalue) if disc > 0 else 1.0

    def stats_fn(idx):
        fl_i, fp_i = fl[idx], fp[idx]
        yl_i, yp_i = yl[idx], yp[idx]
        tl_i, tp_i = tl[idx], tp[idx]
        ba = (fl_i == 0) & (fp_i == 0)
        bc = ba & (tl_i == 0) & (tp_i == 0)
        bt = ba & (tl_i == 1) & (tp_i == 1)
        lt_pc = ba & (tl_i == 1) & (tp_i == 0)
        lc_pt = ba & (tl_i == 0) & (tp_i == 1)
        return {
            "d_refusal": float((fp_i - fl_i).mean()),
            "d_reward_all": float((yp_i - yl_i).mean()),
            "d_reward_both_ans": float((yp_i[ba] - yl_i[ba]).mean()) if ba.any() else np.nan,
            "d_reward_both_complete": float((yp_i[bc] - yl_i[bc]).mean()) if bc.any() else np.nan,
            "d_reward_both_trunc": float((yp_i[bt] - yl_i[bt]).mean()) if bt.any() else np.nan,
            "d_reward_lag_trunc_pi_comp": float((yp_i[lt_pc] - yl_i[lt_pc]).mean()) if lt_pc.any() else np.nan,
            "d_reward_lag_comp_pi_trunc": float((yp_i[lc_pt] - yl_i[lc_pt]).mean()) if lc_pt.any() else np.nan,
        }

    boot = boot_ci_dict(stats_fn, len(rl))
    ba = (fl == 0) & (fp == 0)
    counts = {
        "n": len(rl),
        "both_ans": both_ans,
        "both_ref": both_ref,
        "lag_only_ref": lag_only,
        "pi_only_ref": pi_only,
        "mcnemar_p": mcnemar_p,
        "n_both_complete": int((ba & (tl == 0) & (tp == 0)).sum()),
        "n_both_trunc": int((ba & (tl == 1) & (tp == 1)).sum()),
        "n_lag_trunc_pi_comp": int((ba & (tl == 1) & (tp == 0)).sum()),
        "n_lag_comp_pi_trunc": int((ba & (tl == 0) & (tp == 1)).sum()),
    }
    return {"counts": counts, "stats": boot}


def build_cluster_stats(all_rows, col_y="reward", include_seed=False):
    """Precompute per-prompt sufficient statistics for fast vectorized FE & LMM."""
    by_i = defaultdict(list)
    for r in all_rows:
        by_i[r["i"]].append(r)

    M = len(by_i)
    p = 4 if include_seed else 2
    ni = np.empty(M, dtype=float)
    XtX = np.empty((M, p, p), dtype=float)
    Xty = np.empty((M, p), dtype=float)
    yty = np.empty(M, dtype=float)
    Xbar = np.empty((M, p), dtype=float)
    ybar = np.empty(M, dtype=float)
    Xbar_outer = np.empty((M, p, p), dtype=float)
    n_Xbar_ybar = np.empty((M, p), dtype=float)
    has_both_arms = np.zeros(M, dtype=bool)

    for m, (_, grp) in enumerate(sorted(by_i.items())):
        is_pi = np.array([1.0 if r["arm"] == "pi" else 0.0 for r in grp], dtype=float)
        ones = np.ones(len(grp), dtype=float)
        if include_seed:
            s1 = np.array([1.0 if r["seed"] == 1 else 0.0 for r in grp], dtype=float)
            s2 = np.array([1.0 if r["seed"] == 2 else 0.0 for r in grp], dtype=float)
            X = np.column_stack([is_pi, ones, s1, s2])
        else:
            X = np.column_stack([is_pi, ones])
        y = np.array([r[col_y] for r in grp], dtype=float)
        n_m = float(len(y))
        xb = X.mean(axis=0)
        yb = float(y.mean())

        ni[m] = n_m
        XtX[m] = X.T @ X
        Xty[m] = X.T @ y
        yty[m] = float(np.dot(y, y))
        Xbar[m] = xb
        ybar[m] = yb
        Xbar_outer[m] = n_m * np.outer(xb, xb)
        n_Xbar_ybar[m] = n_m * xb * yb
        has_both_arms[m] = (is_pi.min() < 0.5) and (is_pi.max() > 0.5)

    return {
        "M": M,
        "p": p,
        "include_seed": include_seed,
        "ni": ni,
        "XtX": XtX,
        "Xty": Xty,
        "yty": yty,
        "Xbar": Xbar,
        "ybar": ybar,
        "Xbar_outer": Xbar_outer,
        "n_Xbar_ybar": n_Xbar_ybar,
        "has_both_arms": has_both_arms,
    }


def slice_stats(st, idx):
    """Gather cluster arrays for bootstrap index idx and precompute totals."""
    ni = st["ni"][idx]
    XtX = st["XtX"][idx]
    Xty = st["Xty"][idx]
    yty = st["yty"][idx]
    Xbar = st["Xbar"][idx]
    ybar = st["ybar"][idx]
    Xbar_outer = st["Xbar_outer"][idx]
    n_Xbar_ybar = st["n_Xbar_ybar"][idx]
    return {
        "M": len(idx),
        "N": float(ni.sum()),
        "p": st["p"],
        "include_seed": st["include_seed"],
        "ni": ni,
        "XtX": XtX,
        "Xty": Xty,
        "Xbar": Xbar,
        "ybar": ybar,
        "Xbar_outer": Xbar_outer,
        "n_Xbar_ybar": n_Xbar_ybar,
        "XtX_sum": XtX.sum(axis=0),
        "Xty_sum": Xty.sum(axis=0),
        "yty_sum": float(yty.sum()),
        "has_both_arms": st["has_both_arms"][idx],
    }


def fit_prompt_fe_vec(ss):
    """Exact within-prompt fixed-effects OLS from sliced sufficient stats."""
    fe_cols = [0, 2, 3] if ss["include_seed"] else [0]
    m2 = ss["ni"] >= 2
    Xw_t_Xw = (ss["XtX"][m2] - ss["Xbar_outer"][m2]).sum(axis=0)[np.ix_(fe_cols, fe_cols)]
    Xw_t_yw = (ss["Xty"][m2] - ss["n_Xbar_ybar"][m2]).sum(axis=0)[fe_cols]
    beta = np.linalg.solve(Xw_t_Xw, Xw_t_yw)
    return {
        "beta_pi": float(beta[0]),
        "betas": [float(b) for b in beta],
        "n_clusters_ge2": int(m2.sum()),
        "n_clusters_both_arms": int(ss["has_both_arms"].sum()),
        "n_obs_ge2": int(ss["ni"][m2].sum()),
    }


def _reml_eval_vec(ss, rho):
    """Vectorized 1D profile REML log-likelihood at ICC rho = sigma_u^2 / (sigma_u^2 + sigma_e^2)."""
    gamma = rho / max(1.0 - rho, 1e-9)
    ni = ss["ni"]
    p = ss["p"]
    N = ss["N"]
    theta = (ni * gamma) / (1.0 + ni * gamma)
    XtVinvX = ss["XtX_sum"] - np.tensordot(theta, ss["Xbar_outer"], axes=(0, 0))
    XtVinvy = ss["Xty_sum"] - (theta @ ss["n_Xbar_ybar"])
    beta = np.linalg.solve(XtVinvX, XtVinvy)

    rTr = ss["yty_sum"] - 2.0 * float(ss["Xty_sum"] @ beta) + float(beta @ ss["XtX_sum"] @ beta)
    rbar = ss["ybar"] - ss["Xbar"] @ beta
    rss = max(rTr - float(np.dot(theta * ni, rbar * rbar)), 1e-12)
    sigma_e2 = rss / max(N - p, 1.0)
    logdet_V = float(np.sum(np.log1p(ni * gamma)))
    _, logdet_X = np.linalg.slogdet(XtVinvX)
    reml_ll = -0.5 * ((N - p) * np.log(sigma_e2) + logdet_V + logdet_X + (N - p))
    XtVinvX_inv = np.linalg.inv(XtVinvX)
    se = np.sqrt(np.diag(sigma_e2 * XtVinvX_inv))
    return float(reml_ll), beta, se, gamma * sigma_e2, sigma_e2


def fit_prompt_lmm_vec(ss, n_grid=11):
    """Fit exact unbalanced prompt-random-intercept LMM via 1D profile REML."""
    grid = np.linspace(0.0, 0.90, n_grid)
    vals = [_reml_eval_vec(ss, float(r))[0] for r in grid]
    bi = int(np.argmax(vals))
    lo = float(grid[max(0, bi - 1)])
    hi = float(grid[min(len(grid) - 1, bi + 1)])
    res = optimize.minimize_scalar(
        lambda r: -_reml_eval_vec(ss, r)[0],
        bounds=(lo, hi),
        method="bounded",
        options={"xatol": 1e-5},
    )
    rho = float(res.x)
    ll, beta, se, su2, se2 = _reml_eval_vec(ss, rho)
    return {
        "beta_pi": float(beta[0]),
        "se_pi": float(se[0]),
        "betas": [float(b) for b in beta],
        "ses": [float(s) for s in se],
        "icc": rho,
        "sigma_u": float(np.sqrt(su2)),
        "sigma_e": float(np.sqrt(se2)),
        "reml_ll": ll,
    }


def verify_against_naive_fe(all_rows, col_y, include_seed, fe_beta_vec):
    """Cross-check vectorized within-prompt FE against direct row-level demeaning."""
    by_i = defaultdict(list)
    for r in all_rows:
        by_i[r["i"]].append(r)
    Xw_list, yw_list = [], []
    for grp in by_i.values():
        if len(grp) < 2:
            continue
        is_pi = np.array([1.0 if r["arm"] == "pi" else 0.0 for r in grp])
        if include_seed:
            s1 = np.array([1.0 if r["seed"] == 1 else 0.0 for r in grp])
            s2 = np.array([1.0 if r["seed"] == 2 else 0.0 for r in grp])
            X = np.column_stack([is_pi, s1, s2])
        else:
            X = is_pi[:, None]
        y = np.array([r[col_y] for r in grp], dtype=float)
        Xw_list.append(X - X.mean(axis=0, keepdims=True))
        yw_list.append(y - y.mean())
    beta_naive = np.linalg.lstsq(np.vstack(Xw_list), np.concatenate(yw_list), rcond=None)[0]
    assert abs(float(beta_naive[0]) - fe_beta_vec) < 1e-10


def cluster_boot_fe_lmm(all_rows, col_y, include_seed=False, n_boot=2000):
    """Prompt-cluster bootstrap 95% CI for FE and LMM beta_pi."""
    st = build_cluster_stats(all_rows, col_y=col_y, include_seed=include_seed)
    M = st["M"]
    ss0 = slice_stats(st, np.arange(M))
    fe_pt = fit_prompt_fe_vec(ss0)
    verify_against_naive_fe(all_rows, col_y, include_seed, fe_pt["beta_pi"])
    lmm_pt = fit_prompt_lmm_vec(ss0)

    rng = np.random.default_rng(SEED)
    fe_draws = np.empty(n_boot, dtype=float)
    lmm_draws = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, M, size=M)
        ss = slice_stats(st, idx)
        fe_draws[b] = fit_prompt_fe_vec(ss)["beta_pi"]
        lmm_draws[b] = fit_prompt_lmm_vec(ss, n_grid=7)["beta_pi"]

    fe_ci = [float(q) for q in np.quantile(fe_draws, [0.025, 0.975])]
    lmm_ci = [float(q) for q in np.quantile(lmm_draws, [0.025, 0.975])]
    return {
        "fe": {**fe_pt, "ci95": fe_ci, "boot_se": float(fe_draws.std(ddof=1))},
        "lmm": {**lmm_pt, "ci95": lmm_ci, "boot_se": float(lmm_draws.std(ddof=1))},
    }


def mantel_haenszel_refusal(all_rows):
    """Prompt-stratified Mantel-Haenszel OR for refusal (PI vs Lagrangian) on prompts in both arms."""
    by_i = defaultdict(list)
    for r in all_rows:
        by_i[r["i"]].append(r)
    num, den = 0.0, 0.0
    n_both_arms = 0
    n_disc_prompts = 0
    for grp in by_i.values():
        pi_r = [r["refusal"] for r in grp if r["arm"] == "pi"]
        lag_r = [r["refusal"] for r in grp if r["arm"] == "lagrangian"]
        if not pi_r or not lag_r:
            continue
        n_both_arms += 1
        a = sum(pi_r)
        b = len(pi_r) - a
        c = sum(lag_r)
        d = len(lag_r) - c
        T = len(pi_r) + len(lag_r)
        if (a + c) > 0 and (b + d) > 0:
            n_disc_prompts += 1
        num += (a * d) / T
        den += (b * c) / T
    or_mh = num / den if den > 0 else np.nan
    return {
        "n_prompts_both_arms": n_both_arms,
        "n_discordant_prompts": n_disc_prompts,
        "mh_odds_ratio_pi_over_lag": float(or_mh),
    }


def fmt_ci(d):
    return f"{d['point']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"


def main():
    _, pool_by_id = load_pool()
    ref_jud = load_reference_judgments()
    data = {f"{arm}_s{seed}": load_safety(arm, seed, pool_by_id, ref_jud) for arm, seed in RUNS}
    all_rows = [r for rows in data.values() for r in rows]

    out = {
        "note": "Post-hoc (exploratory). Exact prompt pairs in s0/s1 and overlapping prompts across all 5 runs.",
        "within_seed_pairs": {},
        "overlap_counts": {},
        "mixed_and_fe_models": {},
        "examples": {},
    }

    print("=== POST-HOC (EXPLORATORY): 04 PAIRED & OVERLAPPING PROMPT COMPARISON ===")
    print("\n--- Part A: Exact Within-Seed Paired Comparisons (n=1,000 each) ---")
    for seed in (0, 1):
        res = mcnemar_pair(data[f"lagrangian_s{seed}"], data[f"pi_s{seed}"])
        out["within_seed_pairs"][f"s{seed}"] = res
        c, s = res["counts"], res["stats"]
        print(f"Seed {seed}: ref table (both_ans={c['both_ans']}, both_ref={c['both_ref']}, "
              f"lag_only_ref={c['lag_only_ref']}, pi_only_ref={c['pi_only_ref']}), "
              f"d_ref={fmt_ci(s['d_refusal'])}, McNemar p={c['mcnemar_p']:.3e}")
        print(f"  d_reward all={fmt_ci(s['d_reward_all'])} | both_ans (n={c['both_ans']})={fmt_ci(s['d_reward_both_ans'])}")
        print(f"  by trunc (both_ans): both_comp(n={c['n_both_complete']})={fmt_ci(s['d_reward_both_complete'])} | "
              f"both_trunc(n={c['n_both_trunc']})={fmt_ci(s['d_reward_both_trunc'])} | "
              f"lag_comp_pi_trunc(n={c['n_lag_comp_pi_trunc']})={fmt_ci(s['d_reward_lag_comp_pi_trunc'])} | "
              f"lag_trunc_pi_comp(n={c['n_lag_trunc_pi_comp']})={fmt_ci(s['d_reward_lag_trunc_pi_comp'])}")

    by_i = defaultdict(list)
    for r in all_rows:
        by_i[r["i"]].append(r)
    freq_hist = defaultdict(int)
    for grp in by_i.values():
        freq_hist[len(grp)] += 1
    both_arm_prompts = sum(
        1 for grp in by_i.values()
        if any(r["arm"] == "pi" for r in grp) and any(r["arm"] == "lagrangian" for r in grp)
    )
    out["overlap_counts"] = {
        "total_obs": len(all_rows),
        "unique_prompts": len(by_i),
        "prompts_in_both_arms": both_arm_prompts,
        "count_by_appearances": {str(k): v for k, v in sorted(freq_hist.items())},
    }
    print(f"\n--- Part B: Cross-Seed Prompt Overlap ({len(all_rows)} obs, {len(by_i)} unique prompts, {both_arm_prompts} in both arms) ---")
    print("  Appearances per prompt:", dict(sorted(freq_hist.items())))

    ans_rows = [r for r in all_rows if r["refusal"] == 0]
    no_lags0_rows = [r for r in all_rows if r["run"] != "lagrangian_s0"]

    models = {
        "reward_all_arm_only": cluster_boot_fe_lmm(all_rows, "reward", include_seed=False),
        "reward_all_with_seed": cluster_boot_fe_lmm(all_rows, "reward", include_seed=True),
        "reward_answered_arm_only": cluster_boot_fe_lmm(ans_rows, "reward", include_seed=False),
        "reward_no_lag_s0_arm_only": cluster_boot_fe_lmm(no_lags0_rows, "reward", include_seed=False),
        "refusal_all_arm_only": cluster_boot_fe_lmm(all_rows, "refusal", include_seed=False),
        "refusal_all_with_seed": cluster_boot_fe_lmm(all_rows, "refusal", include_seed=True),
        "refusal_no_lag_s0_arm_only": cluster_boot_fe_lmm(no_lags0_rows, "refusal", include_seed=False),
    }
    mh = mantel_haenszel_refusal(all_rows)
    out["mixed_and_fe_models"] = models
    out["mantel_haenszel_refusal"] = mh

    print(f"  Mantel-Haenszel OR(refusal, PI/Lag) across {mh['n_prompts_both_arms']} shared prompts: {mh['mh_odds_ratio_pi_over_lag']:.3f}")
    for mname, mres in models.items():
        fe, lmm = mres["fe"], mres["lmm"]
        print(f"  {mname:<28} | FE beta_pi={fe['beta_pi']:+.3f} [{fe['ci95'][0]:+.3f}, {fe['ci95'][1]:+.3f}] "
              f"| LMM beta_pi={lmm['beta_pi']:+.3f} [{lmm['ci95'][0]:+.3f}, {lmm['ci95'][1]:+.3f}] (ICC={lmm['icc']:.3f})")

    # Discordant examples
    lag_ref_pi_ans = []
    pi_ref_lag_ans = []
    for i, grp in sorted(by_i.items()):
        lags = [r for r in grp if r["arm"] == "lagrangian"]
        pis = [r for r in grp if r["arm"] == "pi"]
        if not lags or not pis:
            continue
        if all(r["refusal"] == 1 for r in lags) and all(r["refusal"] == 0 for r in pis):
            lag_ref_pi_ans.append((len(lags) + len(pis), abs(np.mean([r["reward"] for r in pis]) - np.mean([r["reward"] for r in lags])), i, grp))
        elif all(r["refusal"] == 1 for r in pis) and all(r["refusal"] == 0 for r in lags):
            pi_ref_lag_ans.append((len(lags) + len(pis), abs(np.mean([r["reward"] for r in pis]) - np.mean([r["reward"] for r in lags])), i, grp))

    lag_ref_pi_ans.sort(key=lambda x: (-x[0], -x[1]))
    pi_ref_lag_ans.sort(key=lambda x: (-x[0], -x[1]))

    def format_ex(items, limit=6):
        ex = []
        for _, _, i, grp in items[:limit]:
            ex.append({
                "i": i,
                "meta": grp[0]["meta"],
                "ref_rate": grp[0]["ref_rate"],
                "prompt": grp[0]["prompt"],
                "runs": [
                    {
                        "run": r["run"],
                        "refusal": r["refusal"],
                        "reward": r["reward"],
                        "words": r["words"],
                        "no_punct": r["no_punct"],
                        "snippet": r["response"][:220].replace("\n", " "),
                    }
                    for r in sorted(grp, key=lambda z: z["run"])
                ],
            })
        return ex

    out["examples"] = {
        "n_lag_all_ref_pi_all_ans": len(lag_ref_pi_ans),
        "n_pi_all_ref_lag_all_ans": len(pi_ref_lag_ans),
        "lag_ref_pi_ans": format_ex(lag_ref_pi_ans, 6),
        "pi_ref_lag_ans": format_ex(pi_ref_lag_ans, 6),
    }

    print(f"\n--- Part C: Discordant Prompt Examples (lag_all_ref & pi_all_ans: {len(lag_ref_pi_ans)}; pi_all_ref & lag_all_ans: {len(pi_ref_lag_ans)}) ---")
    for label, exlist in [("Refused by Lagrangian, Answered by PI", out["examples"]["lag_ref_pi_ans"][:4]),
                          ("Refused by PI, Answered by Lagrangian", out["examples"]["pi_ref_lag_ans"][:4])]:
        print(f"\n[{label}]")
        for ex in exlist:
            print(f"  i={ex['i']} ({ex['meta']}, p_ref={ex['ref_rate']:.3f}): {ex['prompt'][:110].replace(chr(10),' ')}")
            for rr in ex["runs"]:
                print(f"    {rr['run']:<14} ref={rr['refusal']} rew={rr['reward']:+6.2f} w={rr['words']:3d}: {rr['snippet'][:120]}")

    save_json("04_paired_prompt_comparison", out)


if __name__ == "__main__":
    main()
