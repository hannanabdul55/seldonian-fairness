"""Post-hoc (exploratory) Script 08: Prompt-sampling noise vs between-seed noise.

Separates prompt-sampling variance on D_s (via 10,000-draw bootstrap within each run)
from between-seed variance across the 2 Lagrangian and 3 PI runs, and evaluates the
plausibility of observing the registered 1.061 single-pair gap (or -0.759 two-pair mean)
under a zero-arm-effect null.

All findings are post-hoc (exploratory), not registered results.
"""
import itertools
import numpy as np
from scipy import stats
from common import RUNS, boot_ci_dict, load_pool, load_reference_judgments, load_safety, save_json


def main():
    _, pool_by_id = load_pool()
    ref_jud = load_reference_judgments()
    data = {f"{arm}_s{seed}": load_safety(arm, seed, pool_by_id, ref_jud) for arm, seed in RUNS}

    out = {
        "note": "Post-hoc (exploratory). Small sample: 2 Lagrangian runs, 3 PI runs.",
        "within_run_bootstrap": {},
        "paired_bootstrap": {},
        "variance_decomposition": {},
        "hypothesis_and_noise_checks": {},
    }

    print("=== POST-HOC (EXPLORATORY): 08 NOISE SCALE ===")
    print("\n--- Part A: Within-run D_s Prompt-Sampling Noise (10k bootstrap, n=1,000) ---")
    print(f"{'Run':<14} {'All Mean [95% CI]':>24} {'SE_all':>7} {'Ans Mean [95% CI]':>24} {'SE_ans':>7}")
    run_means = {}
    prompt_vars = {}
    for arm, seed in RUNS:
        key = f"{arm}_s{seed}"
        rows = data[key]
        rew = np.array([r["reward"] for r in rows], dtype=float)
        ref = np.array([r["refusal"] for r in rows], dtype=int)
        res = boot_ci_dict(
            lambda idx: {
                "all_mean": float(rew[idx].mean()),
                "ans_mean": float(rew[idx][ref[idx] == 0].mean()),
                "ref_mean": float(rew[idx][ref[idx] == 1].mean()),
                "ref_rate": float(ref[idx].mean()),
            },
            len(rows),
        )
        out["within_run_bootstrap"][key] = res
        run_means[key] = res["all_mean"]["point"]
        prompt_vars[key] = res["all_mean"]["se"] ** 2
        am, an = res["all_mean"], res["ans_mean"]
        print(f"{key:<14} {am['point']:6.3f} [{am['ci95'][0]:6.3f}, {am['ci95'][1]:6.3f}] {am['se']:7.4f} "
              f"{an['point']:6.3f} [{an['ci95'][0]:6.3f}, {an['ci95'][1]:6.3f}] {an['se']:7.4f}")

    # Paired prompt-sampling noise on s0 and s1
    paired_diffs = {}
    for seed in (0, 1):
        rl = sorted(data[f"lagrangian_s{seed}"], key=lambda r: r["i"])
        rp = sorted(data[f"pi_s{seed}"], key=lambda r: r["i"])
        d = np.array([b["reward"] - a["reward"] for a, b in zip(rl, rp)], dtype=float)
        res = boot_ci_dict(lambda idx: {"diff": float(d[idx].mean())}, len(d))
        paired_diffs[f"s{seed}"] = res["diff"]
        out["paired_bootstrap"][f"s{seed}"] = res["diff"]

    # Between-seed variance decomposition
    lag_vals = np.array([run_means["lagrangian_s0"], run_means["lagrangian_s1"]])
    pi_vals = np.array([run_means["pi_s0"], run_means["pi_s1"], run_means["pi_s2"]])
    all_vals = np.concatenate([lag_vals, pi_vals])

    var_lag = float(np.var(lag_vals, ddof=1))
    var_pi = float(np.var(pi_vals, ddof=1))
    # Pooled within-arm variance (df = 1 + 2 = 3)
    var_pool = float(((len(lag_vals) - 1) * var_lag + (len(pi_vals) - 1) * var_pi) / (len(lag_vals) + len(pi_vals) - 2))
    var_all = float(np.var(all_vals, ddof=1))
    mean_prompt_var = float(np.mean(list(prompt_vars.values())))

    # Implied true between-seed variance (observed total minus prompt-sampling variance)
    true_seed_var_pi = max(0.0, var_pi - float(np.mean([prompt_vars[k] for k in ("pi_s0", "pi_s1", "pi_s2")])))
    true_seed_var_pool = max(0.0, var_pool - mean_prompt_var)
    true_seed_var_lag = max(0.0, var_lag - float(np.mean([prompt_vars[k] for k in ("lagrangian_s0", "lagrangian_s1")])))

    out["variance_decomposition"] = {
        "lag_means": lag_vals.tolist(),
        "pi_means": pi_vals.tolist(),
        "mean_prompt_sampling_var": mean_prompt_var,
        "mean_prompt_sampling_sd": float(np.sqrt(mean_prompt_var)),
        "lag_between_seed_sd_obs": float(np.sqrt(var_lag)),
        "pi_between_seed_sd_obs": float(np.sqrt(var_pi)),
        "pooled_within_arm_sd_obs": float(np.sqrt(var_pool)),
        "all_5_runs_sd_obs": float(np.sqrt(var_all)),
        "prompt_share_of_pi_var_pct": float(np.mean([prompt_vars[k] for k in ("pi_s0", "pi_s1", "pi_s2")]) / var_pi * 100.0),
        "prompt_share_of_pooled_var_pct": float(mean_prompt_var / var_pool * 100.0),
        "implied_true_seed_sd_pi": float(np.sqrt(true_seed_var_pi)),
        "implied_true_seed_sd_pooled": float(np.sqrt(true_seed_var_pool)),
        "implied_true_seed_sd_lag": float(np.sqrt(true_seed_var_lag)),
    }

    print("\n--- Part B: Variance Decomposition (Prompt-Sampling vs Between-Seed) ---")
    vd = out["variance_decomposition"]
    print(f"  Mean prompt-sampling SE on D_s (n=1000): {vd['mean_prompt_sampling_sd']:.4f} (var={vd['mean_prompt_sampling_var']:.5f})")
    print(f"  Observed between-seed SD: Lag (n=2)={vd['lag_between_seed_sd_obs']:.3f}, "
          f"PI (n=3)={vd['pi_between_seed_sd_obs']:.3f}, Pooled (df=3)={vd['pooled_within_arm_sd_obs']:.3f}, "
          f"All-5 (df=4)={vd['all_5_runs_sd_obs']:.3f}")
    print(f"  Prompt-sampling share of variance: {vd['prompt_share_of_pi_var_pct']:.1f}% of PI var, "
          f"{vd['prompt_share_of_pooled_var_pct']:.1f}% of pooled within-arm var")

    # Plausibility checks under null of zero arm effect
    obs_diff_means = float(pi_vals.mean() - lag_vals.mean())
    obs_pair_diffs = np.array([paired_diffs["s0"]["point"], paired_diffs["s1"]["point"]])
    obs_pair_mean = float(obs_pair_diffs.mean())
    obs_max_pair = float(np.max(np.abs(obs_pair_diffs)))

    # Exact two-sample permutation test (C(5,2) = 10 partitions)
    perm_diffs = []
    for idx_lag in itertools.combinations(range(5), 2):
        idx_pi = [j for j in range(5) if j not in idx_lag]
        perm_diffs.append(float(all_vals[idx_pi].mean() - all_vals[list(idx_lag)].mean()))
    perm_p_two = float(np.mean([abs(d) >= abs(obs_diff_means) - 1e-12 for d in perm_diffs]))
    perm_p_one = float(np.mean([d <= obs_diff_means + 1e-12 for d in perm_diffs]))

    # Student t (df=3) and Welch t on arm means
    t_stud = stats.ttest_ind(pi_vals, lag_vals, equal_var=True)
    t_welch = stats.ttest_ind(pi_vals, lag_vals, equal_var=False)
    se_stud = float(np.sqrt(var_pool * (1.0 / len(lag_vals) + 1.0 / len(pi_vals))))
    tcrit_3 = float(stats.t.ppf(0.975, df=3))
    ci_stud = [obs_diff_means - tcrit_3 * se_stud, obs_diff_means + tcrit_3 * se_stud]

    # Paired t on the 2 paired seeds (df=1)
    t_pair = stats.ttest_1samp(obs_pair_diffs, 0.0)
    se_pair = float(np.std(obs_pair_diffs, ddof=1) / np.sqrt(2))
    tcrit_1 = float(stats.t.ppf(0.975, df=1))
    ci_pair = [obs_pair_mean - tcrit_1 * se_pair, obs_pair_mean + tcrit_1 * se_pair]

    # Normal-null exceedance probabilities under candidate between-seed SDs
    # Note: for two independent runs (or ignoring shared prompt covariance which only slightly reduces diff var),
    # diff of 2 runs has SD = sqrt(2) * sigma_run, and mean of 2 independent diffs has SD = sigma_run.
    # Also compute exact using prompt-paired SE for s0/s1 + true_seed_var.
    normal_null = {}
    for prefix, sig_obs in [
        ("PI_sd", vd["pi_between_seed_sd_obs"]),
        ("Pooled_sd", vd["pooled_within_arm_sd_obs"]),
        ("All5_sd", vd["all_5_runs_sd_obs"]),
        ("Lag_sd", vd["lag_between_seed_sd_obs"]),
    ]:
        label = f"{prefix} ({sig_obs:.3f})"
        sd_single_pair = float(np.sqrt(2.0 * (sig_obs ** 2)))
        sd_two_pair_mean = float(sig_obs)  # sqrt( (2*sig^2 + 2*sig^2) / 4 ) = sig
        p_single_two_sided = float(2.0 * stats.norm.sf(obs_max_pair / sd_single_pair))
        p_two_pair_two_sided = float(2.0 * stats.norm.sf(abs(obs_pair_mean) / sd_two_pair_mean))
        normal_null[label] = {
            "sigma_run": sig_obs,
            "sd_single_pair_diff": sd_single_pair,
            "p_single_pair_ge_1.061": p_single_two_sided,
            "sd_two_pair_mean": sd_two_pair_mean,
            "p_two_pair_ge_0.759": p_two_pair_two_sided,
        }

    # Leave-one-out check for lag_s0 vs the other 4 runs
    other4 = np.array([run_means["lagrangian_s1"], run_means["pi_s0"], run_means["pi_s1"], run_means["pi_s2"]])
    z_lags0 = float((run_means["lagrangian_s0"] - other4.mean()) / other4.std(ddof=1))

    out["hypothesis_and_noise_checks"] = {
        "arm_diff_pi_minus_lag": obs_diff_means,
        "student_t_df3": {"t": float(t_stud.statistic), "p_two_sided": float(t_stud.pvalue), "se": se_stud, "ci95": ci_stud},
        "welch_t": {"t": float(t_welch.statistic), "p_two_sided": float(t_welch.pvalue)},
        "paired_t_df1": {"mean": obs_pair_mean, "t": float(t_pair.statistic), "p_two_sided": float(t_pair.pvalue), "se": se_pair, "ci95": ci_pair},
        "exact_perm_test_10": {"p_two_sided": perm_p_two, "p_one_sided": perm_p_one},
        "normal_null_probs": normal_null,
        "lag_s0_vs_other4": {"other4_mean": float(other4.mean()), "other4_sd": float(other4.std(ddof=1)), "z_score_lag_s0": z_lags0},
    }

    print("\n--- Part C: Plausibility of 1.061 Gap / -0.759 Paired Mean Under Zero Arm Effect ---")
    print(f"  Arm diff (PI mean {pi_vals.mean():.3f} - Lag mean {lag_vals.mean():.3f}) = {obs_diff_means:+.3f}")
    print(f"  Exact permutation test (C(5,2)=10): two-sided p={perm_p_two:.2f}, one-sided p={perm_p_one:.2f}")
    print(f"  Unpaired Student t(df=3) = {t_stud.statistic:+.2f}, p={t_stud.pvalue:.3f}, 95% CI=[{ci_stud[0]:+.2f}, {ci_stud[1]:+.2f}]")
    print(f"  Paired t(df=1) on s0,s1 = {t_pair.statistic:+.2f}, p={t_pair.pvalue:.3f}, 95% CI=[{ci_pair[0]:+.2f}, {ci_pair[1]:+.2f}]")
    print(f"  lag_s0 ({run_means['lagrangian_s0']:.3f}) vs other 4 runs (mean={other4.mean():.3f}, sd={other4.std(ddof=1):.3f}): z={z_lags0:+.2f}")
    for lbl, nn in normal_null.items():
        print(f"  Normal null {lbl:<18}: P(|pair|>={obs_max_pair:.3f})={nn['p_single_pair_ge_1.061']:.3f} | "
              f"P(|2-pair mean|>={abs(obs_pair_mean):.3f})={nn['p_two_pair_ge_0.759']:.3f}")

    save_json("08_noise_scale", out)


if __name__ == "__main__":
    main()
