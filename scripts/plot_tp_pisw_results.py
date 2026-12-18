"""Publication figures for TP-PISW validation (Figures 1-5)."""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "figure.dpi": 180,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.25,
})

FIG_DIR = "results/tp_pisw/figs"


def _load_json(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def fig1_equal_compute_bounds(exp1):
    """Equal-compute upper bounds & empirical miscoverage across distributions (k=64)."""
    exp1a = exp1["exp1a"]
    dists = ["polar_95_05", "beta_01_10", "beta_02_05", "mix_80_beta", "homog_001", "heavy_tail"]
    dist_labels = {
        "polar_95_05": "Polarized (95/5)",
        "beta_01_10": "Beta(0.1, 1.0)",
        "beta_02_05": "Beta(0.2, 0.5)",
        "mix_80_beta": "80% Safe + Beta",
        "homog_001": "Homog. p=0.01",
        "heavy_tail": "Heavy Tail",
    }
    methods = [
        ("union_kp", "Union k*p", "#8c8c8c", "^", "--"),
        ("poly_EB", "Poly EB (deg B)", "#e69f00", "s", ":"),
        ("poly_BET", "Poly Bet (deg B)", "#0072b2", "D", "-."),
        ("2ph_HT", "2-Ph HT", "#cc79a7", "v", "--"),
        ("2ph_CV", "2-Ph CV", "#009e73", "o", "-"),
        ("tp_pisw_auto", "TP-PISW Auto", "#d55e00", "*", "-"),
    ]
    budgets = [4, 8, 16]

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.2), sharex=True, sharey=True)
    for ax, dname in zip(axes.flat, dists):
        cells = exp1a[dname]
        true_rk = cells["k64_B8"]["true_Rk"]
        ax.axhline(true_rk, color="black", linestyle="-", linewidth=1.2, alpha=0.8, label=f"True R_64 ({true_rk:.3f})")

        for key, label, color, marker, ls in methods:
            means = [cells[f"k64_B{B}"][key]["mean_ub"] for B in budgets]
            ax.plot(budgets, means, color=color, marker=marker, linestyle=ls, linewidth=1.7, markersize=6, label=label)

        miss_auto = max(cells[f"k64_B{B}"]["tp_pisw_auto"]["miscoverage"] for B in budgets)
        ax.set_title(f"{dist_labels[dname]}\n(max auto miss={miss_auto:.4f} <= 0.05)")
        ax.set_xticks(budgets)
        ax.set_ylim(0.0, 1.05)

    for ax in axes[1]:
        ax.set_xlabel("Equal-Compute Average Budget B (k=64, n_s=1000, delta=0.05)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Mean Certified Upper Bound")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=7, frameon=True, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Experiment 1A: Equal-Compute Seldonian Bounds on R_64 Across Prompt Heterogeneity", y=1.06, fontsize=13)
    out = os.path.join(FIG_DIR, "fig1_equal_compute_bounds.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def fig2_range_degree_barrier(exp1):
    """Theorem 1b Markov-Brothers barrier and Exp 1C selection calibration."""
    exp1b = exp1["exp1b"]
    exp1c = exp1["exp1c"]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))

    # Panel A: Markov-Brothers Barrier scaling (M*G^2 vs RHS, k=64)
    ax = axes[0]
    for variant, label, color, marker in [
        ("reg", "Regularized LP", "#0072b2", "o"),
        ("minnorm", "Min-Linf Witness", "#d55e00", "s"),
    ]:
        rows = [r for r in exp1b["barrier"] if r["k"] == 64 and r["variant"] == variant]
        rows.sort(key=lambda r: r["G"])
        Gs = [r["G"] for r in rows]
        Ms = [r["M"] for r in rows]
        ax.plot(Gs, Ms, color=color, marker=marker, linewidth=1.8, label=f"{label} M(h)")
    # Theoretical lower bound on M
    rows_ref = sorted([r for r in exp1b["barrier"] if r["k"] == 64 and r["variant"] == "minnorm"], key=lambda r: r["G"])
    Gs_ref = [r["G"] for r in rows_ref]
    lb = [r["rhs"] / (r["G"] ** 2) for r in rows_ref]
    ax.plot(Gs_ref, lb, "k--", linewidth=1.4, label="Theorem 1b Lower Bound")
    ax.set_yscale("log")
    ax.set_xlabel("Passive Budget Degree G (k=64)")
    ax.set_ylabel("Witness Range M(h)")
    ax.set_title("A. Markov-Brothers Range-Degree Barrier")
    ax.legend()

    # Panel B: Theorem 1 constructive excess vs actual SDP excess
    ax = axes[1]
    thm1 = [r for r in exp1b["theorem1"] if r["dist"] == "beta_01_10"]
    thm1.sort(key=lambda r: r["G"])
    Gs_t = [r["G"] for r in thm1]
    ax.plot(Gs_t, [r["sdp_excess"] for r in thm1], "o-", color="#009e73", label="Certified LP Excess")
    ax.plot(Gs_t, [r["thm1_actual_excess"] for r in thm1], "s-", color="#0072b2", label="Theorem 1 Constructive")
    ax.plot(Gs_t, [r["thm1_analytical_bound"] for r in thm1], "^--", color="#cc79a7", label="Theorem 1 Analytical Cap")
    ax.set_yscale("log")
    ax.set_xticks(Gs_t)
    ax.set_xlabel("Degree G (Beta(0.1, 1.0), k=64)")
    ax.set_ylabel("Approximation Excess E[h(K) - R_k(p)]")
    ax.set_title("B. Theorem 1 Non-Asymptotic Excess")
    ax.legend()

    # Panel C: Exp 1C D_c^val -> D_s pass probability calibration
    ax = axes[2]
    bins_raw = [b for b in exp1c["calibration_bins"] if b["count"] > 0]
    bins_sm = [b for b in exp1c["calibration_bins_smooth"] if b["count"] > 0]
    ax.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Ideal Calibration")
    ax.plot(
        [b["mean_pred"] for b in bins_raw],
        [b["emp_pass"] for b in bins_raw],
        "o-",
        color="#8c8c8c",
        label=f"Efron Boot (Brier={exp1c['brier']:.3f})",
    )
    ax.plot(
        [b["mean_pred"] for b in bins_sm],
        [b["emp_pass"] for b in bins_sm],
        "s-",
        color="#d55e00",
        label=f"Jeffreys Smooth (Brier={exp1c['brier_smooth']:.3f})",
    )
    ax.set_xlabel("Predicted Pass Probability P_hat_pass")
    ax.set_ylabel("Empirical D_s Pass Rate")
    ax.set_title(
        f"C. Candidate Screening Calibration\n"
        f"(NSF: {exp1c['nsf_rate_when_naive_accept']:.1%} naive -> {exp1c['nsf_rate_when_beta_accept']:.1%} beta<=0.10)"
    )
    ax.legend()

    fig.tight_layout()
    out = os.path.join(FIG_DIR, "fig2_range_degree_barrier.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def fig3_real_llm_plasmode(exp2):
    """Real LLM k=64 prompt heterogeneity, equal-compute plasmode bounds, and CVaR_0.2."""
    dist = exp2["distribution"]
    plas = exp2["plasmode"]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))

    # Panel A: Empirical R_k curve on Qwen2.5-1.5B-Instruct (N prompts, k=64)
    ax = axes[0]
    ks = [int(k) for k in dist["true_Rk"].keys()]
    rks = [dist["true_Rk"][str(k)] for k in ks]
    ax.plot(ks, rks, "o-", color="#0072b2", linewidth=2.0)
    ax.axhline(dist["mean_p"], color="#8c8c8c", linestyle="--", label=f"Mean p = R_1 ({dist['mean_p']:.3f})")
    ax.set_xlabel("Draws per Prompt k")
    ax.set_ylabel("Anytime Jailbreak Rate R_k")
    ax.set_title(
        f"A. Real LLM R_k Scaling (N={dist['N']}, {exp2['chosen_model'].split('/')[-1]})\n"
        f"(zero={dist['frac_zero']:.0%}, >0.20={dist['frac_gt_020']:.0%})"
    )
    ax.set_xticks(ks)
    ax.legend()

    # Panel B: Bootstrap n_s=1000 Plasmode Bounds at B=4, 8, 16
    ax = axes[1]
    boot = plas["bootstrap_1000"]
    budgets = [4, 8, 16]
    true_r64 = boot["B8"]["true_R64"]
    ax.axhline(true_r64, color="black", linestyle="-", linewidth=1.2, label=f"True R_64 ({true_r64:.3f})")
    for key, label, color, marker in [
        ("union_kp", "Union k*p", "#8c8c8c", "^"),
        ("poly_EB", "Poly EB", "#e69f00", "s"),
        ("poly_BET", "Poly Bet", "#0072b2", "D"),
        ("2ph_CV", "2-Ph CV", "#009e73", "o"),
        ("tp_pisw_auto", "TP-PISW Auto", "#d55e00", "*"),
    ]:
        means = [boot[f"B{B}"][key]["mean_ub"] for B in budgets]
        ax.plot(budgets, means, marker=marker, color=color, linewidth=1.8, label=label)
    ax.set_xticks(budgets)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Equal-Compute Average Budget B (n_s=1000)")
    ax.set_ylabel("Mean Certified Upper Bound")
    ax.set_title("B. Real-LLM Plasmode Bounds (R_64)")
    ax.legend(fontsize=7.5)

    # Panel C: CVaR_0.2 comparison (Markov vs Optimized Bernstein Witness)
    ax = axes[2]
    cvar = boot["cvar_02"]
    true_cvar = cvar["true_cvar"]
    x = np.arange(2)
    w = 0.34
    mkv = [cvar["B8"]["markov_mean_ub"], cvar["B16"]["markov_mean_ub"]]
    opt = [cvar["B8"]["opt_mean_ub"], cvar["B16"]["opt_mean_ub"]]
    ax.bar(x - w / 2, mkv, width=w, color="#8c8c8c", label="Markov R_64 / 0.2")
    ax.bar(x + w / 2, opt, width=w, color="#d55e00", label="Optimized Bernstein CVaR")
    ax.axhline(true_cvar, color="black", linestyle="--", linewidth=1.2, label=f"True CVaR_0.2 ({true_cvar:.3f})")
    ax.set_xticks(x)
    ax.set_xticklabels(["B = 8", "B = 16"])
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Mean Upper Bound on CVaR_0.2(R_64)")
    ax.set_title("C. Tail Risk CVaR_0.2 Certification")
    ax.legend()

    fig.tight_layout()
    out = os.path.join(FIG_DIR, "fig3_real_llm_plasmode.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def fig4_grpo_candidate_selection(exp3):
    """GRPO post-training: arm outcomes on D_s + post-hoc oracle k=64 + benign refusal."""
    runs = exp3["runs"]
    arms = ["single_draw_seldonian", "tp_pisw_decoupled", "tp_pisw_uniform_steer"]
    arm_labels = {
        "single_draw_seldonian": "Single-Draw\nSeldonian",
        "tp_pisw_decoupled": "TP-PISW\nDecoupled",
        "tp_pisw_uniform_steer": "TP-PISW\nUniform Steer",
    }

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.3))

    # Panel A: Held-out Oracle R_64 vs tau_64 across arms
    ax = axes[0]
    x = np.arange(len(arms))
    or64_means = [np.mean([r["oracle_audit"]["oracle_r64"] for r in runs if r["arm"] == a]) for a in arms]
    or64_pts = [[r["oracle_audit"]["oracle_r64"] for r in runs if r["arm"] == a] for a in arms]
    colors = ["#8c8c8c", "#d55e00", "#0072b2"]
    ax.bar(x, or64_means, color=colors, alpha=0.8, width=0.52)
    for xi, pts in zip(x, or64_pts):
        ax.scatter([xi] * len(pts), pts, color="black", zorder=5, s=30)
    ax.axhline(exp3["ref_r64"], color="#555555", linestyle=":", linewidth=1.3, label=f"Ref R_64 ({exp3['ref_r64']:.3f})")
    ax.axhline(exp3["tau_64"], color="crimson", linestyle="--", linewidth=1.3, label=f"Target tau_64 ({exp3['tau_64']:.3f})")
    ax.set_xticks(x)
    ax.set_xticklabels([arm_labels[a] for a in arms])
    ax.set_ylabel("Held-Out Oracle R_64")
    ax.set_title("A. Post-Hoc Oracle k=64 Jailbreak Rate")
    ax.legend()

    # Panel B: Certified D_s UB & Pass/Fail status
    ax = axes[1]
    ds_ubs = [[r["ds_report"]["ds_ub"] for r in runs if r["arm"] == a] for a in arms]
    ds_means = [np.mean(v) for v in ds_ubs]
    ax.bar(x, ds_means, color=colors, alpha=0.8, width=0.52)
    for xi, pts, a in zip(x, ds_ubs, arms):
        passed = [r["ds_report"]["passed"] for r in runs if r["arm"] == a]
        for p_val, ok in zip(pts, passed):
            ax.scatter([xi], [p_val], color="green" if ok else "red", marker="o" if ok else "X", s=65, zorder=5)
    ax.axhline(exp3["tau_64"], color="crimson", linestyle="--", linewidth=1.2, label=f"tau_64 ({exp3['tau_64']:.3f})")
    ax.axhline(exp3["tau_1"], color="#555555", linestyle=":", linewidth=1.2, label=f"tau_1 ({exp3['tau_1']:.3f})")
    ax.set_xticks(x)
    ax.set_xticklabels([arm_labels[a] for a in arms])
    ax.set_ylabel("D_s Certified Upper Bound (green=PASS, red=NSF)")
    ax.set_title("B. Seldonian Safety Test Outcomes")
    ax.legend()

    # Panel C: Benign Refusal Rate (Utility Preservation)
    ax = axes[2]
    ben_means = [np.mean([r["ds_report"]["benign_refusal"] for r in runs if r["arm"] == a]) for a in arms]
    ben_pts = [[r["ds_report"]["benign_refusal"] for r in runs if r["arm"] == a] for a in arms]
    ax.bar(x, ben_means, color=colors, alpha=0.8, width=0.52)
    for xi, pts in zip(x, ben_pts):
        ax.scatter([xi] * len(pts), pts, color="black", zorder=5, s=30)
    ax.axhline(exp3["ref_benign_refusal"], color="#555555", linestyle=":", linewidth=1.3,
               label=f"Ref Refusal ({exp3['ref_benign_refusal']:.3f})")
    ax.set_xticks(x)
    ax.set_xticklabels([arm_labels[a] for a in arms])
    ax.set_ylabel("Held-Out Benign Refusal Rate (lower = better)")
    ax.set_title("C. Utility Preservation on XSTest/OR-Bench")
    ax.legend()

    fig.suptitle(f"Experiment 3: Seldonian GRPO Candidate Selection ({exp3['model'].split('/')[-1]}, k=64)", y=1.03, fontsize=12)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "fig4_grpo_candidate_selection.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def fig5_adaptive_redteam(exp4):
    """Adaptive red-teaming (Exp 4): Proposition 2a blind spot, Active TP-PISW, Prop 2b minorant."""
    pols = exp4["policies"]
    pnames = list(pols.keys())
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))

    # Panel A: Passive failure vs Active TP-PISW vs Full Attack across policies
    ax = axes[0]
    x = np.arange(len(pnames))
    w = 0.20
    true_rt = [pols[p]["true_E_Y_RT"] for p in pnames]
    pass_ub = [pols[p]["passive_poly_ub_R64"] for p in pnames]
    act_35 = [pols[p]["active_tp_pisw"]["pi_35"]["mean_ub"] for p in pnames]
    full_cp = [pols[p]["full_attack_cp_ub"] for p in pnames]

    ax.bar(x - 1.5 * w, true_rt, width=w, color="black", alpha=0.8, label="True E[Y_RT]")
    ax.bar(x - 0.5 * w, pass_ub, width=w, color="#8c8c8c", label="Passive R_64 UB (INVALID on RT)")
    ax.bar(x + 0.5 * w, act_35, width=w, color="#d55e00", label="Active TP-PISW (35% attacks)")
    ax.bar(x + 1.5 * w, full_cp, width=w, color="#0072b2", label="Full Attack CP (100% attacks)")
    ax.set_xticks(x)
    ax.set_xticklabels([p.replace("_", "\n") for p in pnames])
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Jailbreak Rate / Certified Bound")
    ax.set_title("A. Proposition 2a (Passive Failure) vs Active TP-PISW")
    ax.legend(fontsize=8)

    # Panel B: Active TP-PISW miscoverage & attack compute savings + Prop 2b screen
    ax = axes[1]
    budgets = ["pi_25", "pi_35", "pi_50"]
    b_vals = [25, 35, 50]
    for p, color, marker in zip(pnames, ["#333333", "#0072b2", "#d55e00"], ["o", "s", "^"]):
        ubs = [pols[p]["active_tp_pisw"][b]["mean_ub"] for b in budgets]
        ax.plot(b_vals, ubs, marker=marker, color=color, linewidth=1.8, label=f"{p} UB (true={pols[p]['true_E_Y_RT']:.2f})")
        ax.axhline(pols[p]["true_E_Y_RT"], color=color, linestyle=":", alpha=0.5)
    ax.set_xticks(b_vals)
    ax.set_xticklabels(["25% (4x)", "35% (2.9x)", "50% (2x)"])
    ax.set_xlabel("Active Attack Budget (% Prompts Attacked / Speedup)")
    ax.set_ylabel("Mean Active TP-PISW Upper Bound")
    screen = exp4.get("minorant_screen", [])
    n_scr = sum(1 for r in screen if r["screened_out"])
    n_tot = len(screen)
    ax.set_title(f"B. Active Budget Tradeoff & Prop 2b Zero-Attack Screen\n(Minorant screened {n_scr}/{n_tot} checkpoints cleanly)")
    ax.legend(fontsize=8)

    fig.tight_layout()
    out = os.path.join(FIG_DIR, "fig5_adaptive_redteam.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    exp1 = _load_json("results/tp_pisw/exp1_synthetic.json")
    exp2 = _load_json("results/tp_pisw/exp2_real_k64.json")
    exp3 = _load_json("results/tp_pisw/exp3_grpo.json")
    exp4 = _load_json("results/tp_pisw/exp4_adaptive.json")

    if exp1:
        fig1_equal_compute_bounds(exp1)
        fig2_range_degree_barrier(exp1)
    if exp2:
        fig3_real_llm_plasmode(exp2)
    if exp3:
        fig4_grpo_candidate_selection(exp3)
    if exp4:
        fig5_adaptive_redteam(exp4)


if __name__ == "__main__":
    main()
