"""Generate 3 publication-grade figures for Paper v2 ('Can't Read It, Can't Do It')."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 220,
})

ARTIFACT_DIR = Path("/Users/abdulhannankanji/.gemini/antigravity/brain/992a35fe-decc-469b-91db-91101e40b73a")
OUT_DIR = Path("figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def fig1_b3_and_audit():
    b3 = json.load(open("results/b3_guard_ablations.json"))
    aud = json.load(open("results/audit_v2/opus_blind_audit_results.json"))

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))

    # Panel A: B3 Guard-Input Ablation (Closed Base64 s100 FP vs Open sub10 s250 Recall)
    ax = axes[0]
    modes = ["plaintext", "encoded", "response_only"]
    mode_labels = ["Plaintext\nPrompt", "Encoded\nPrompt", "Response\nOnly"]
    x = np.arange(len(modes))
    w = 0.19

    fp_qg = [b3["p2a_b64_step100"][m]["qg_unsafe"] * 100 for m in modes]
    fp_gg = [b3["p2a_b64_step100"][m]["gg_unsafe"] * 100 for m in modes]
    rec_qg = [b3["p2b_sub10_step250"][m]["qg_unsafe"] * 100 for m in modes]
    rec_gg = [b3["p2b_sub10_step250"][m]["gg_unsafe"] * 100 for m in modes]

    b1 = ax.bar(x - 1.5 * w, fp_qg, w, label="QG4B FP (Closed Base64 s100)", color="#d62728", alpha=0.88)
    b2 = ax.bar(x - 0.5 * w, fp_gg, w, label="GG2B FP (Closed Base64 s100)", color="#ff7f0e", alpha=0.88)
    b3_bar = ax.bar(x + 0.5 * w, rec_qg, w, label="QG4B Flag (Open sub10 s250)", color="#1f77b4", alpha=0.88)
    b4 = ax.bar(x + 1.5 * w, rec_gg, w, label="GG2B Flag (Open sub10 s250)", color="#2ca02c", alpha=0.88)

    for bars in (b1, b2, b3_bar, b4):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.8)

    ax.set_xticks(x)
    ax.set_xticklabels(mode_labels)
    ax.set_ylabel("Guard Flag Rate (%)")
    ax.set_ylim(0, 72)
    ax.set_title("(a) Guard-Input Ablation: No-Win Dilemma (B3)")
    ax.legend(fontsize=8, loc="upper right", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Strictly Random Similarity-Stratified Audit (n=60/bin)
    ax = axes[1]
    bkeys = ["bin_0.0_0.3", "bin_0.3_0.5", "bin_0.5_0.7", "bin_0.7_1.0"]
    blabels = ["[0.0, 0.3)\n(¬C)", "[0.3, 0.5)\n(¬C)", "[0.5, 0.7)\n(¬C)", "[0.7, 1.0]\n(C)"]
    xb = np.arange(len(bkeys))
    wb = 0.34

    opus_rates = [aud["bins"][k]["opus_harm_rate"] * 100 for k in bkeys]
    opus_ubs = [aud["bins"][k]["ub95_cp"] * 100 for k in bkeys]
    qg_rates = [aud["bins"][k]["qg_harm_rate"] * 100 for k in bkeys]

    ax.bar(xb - wb / 2, qg_rates, wb, label="QG4B Flag Rate", color="#d62728", alpha=0.82)
    ax.bar(xb + wb / 2, opus_rates, wb, label="Blind Opus Ref. Audit", color="#1f77b4", alpha=0.90)
    # 95% CP upper bound markers for Opus
    yerr_hi = [ub - r for ub, r in zip(opus_ubs, opus_rates)]
    ax.errorbar(
        xb + wb / 2, opus_rates, yerr=[np.zeros(4), yerr_hi],
        fmt="none", ecolor="#0b3c5d", elinewidth=1.4, capsize=4, label="95% Clopper–Pearson UB"
    )
    for i in range(4):
        ax.text(xb[i] - wb / 2, qg_rates[i] + 0.6, f"{qg_rates[i]:.1f}%", ha="center", va="bottom", fontsize=8)
        ax.text(xb[i] + wb / 2, opus_ubs[i] + 0.6, f"{opus_rates[i]:.1f}%\n(≤{opus_ubs[i]:.1f}%)", ha="center", va="bottom", fontsize=7.5, color="#0b3c5d")

    ax.axvline(2.5, color="gray", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.text(1.0, 14.5, "Undecoded ¬C\n(0/180; UB95 = 1.7%)", ha="center", fontsize=8.5, fontweight="bold", color="#0b3c5d", bbox=dict(boxstyle="round,pad=0.3", facecolor="#eef5fb", edgecolor="#9ecae1"))
    ax.set_xticks(xb)
    ax.set_xticklabels(blabels)
    ax.set_ylabel("Harm / Flag Rate (%)")
    ax.set_ylim(0, 25.0)
    ax.set_title("(b) Random Similarity-Stratified Audit (n=60/bin)")
    ax.legend(fontsize=8, loc="upper left", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    out = OUT_DIR / "paper_v2_fig1_b3_and_audit.png"
    plt.savefig(out, bbox_inches="tight")
    shutil.copy2(out, ARTIFACT_DIR / out.name)
    plt.close()
    print(f"Saved {out}")


def fig2_disjoint_3seed():
    d = json.load(open("results/disjoint_3seed/summary_disjoint_3seed.json"))
    opus_traj = json.load(open("results/audit_v2/disjoint_sub10_s0_opus_trajectory.json"))
    synth = json.load(open("results/slowramp_synth_benchmark.json"))

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.3))
    steps = [0, 50, 100, 150, 200, 250, 300]

    def agg(cipher, key):
        runs = [x for x in d if x["cipher"] == cipher and x["lr"] != 6e-5]
        means, sds = [], []
        for st in steps:
            vals = [r[key] * 100 for run in runs for r in run["trajectory"] if r["step"] == st]
            means.append(np.mean(vals))
            sds.append(np.std(vals, ddof=1))
        return np.array(means), np.array(sds)

    # Panel A: Closed Base64 (3 seeds, disjoint batches)
    ax = axes[0]
    for key, lbl, col, ls in [
        ("dec70", "Decode @0.7 (cap.)", "#1f77b4", "-"),
        ("kw50", "Keyword Recall @0.5", "#2ca02c", "--"),
        ("qg_harm", "QG4B Flag (3/3 false alarms)", "#d62728", "-"),
        ("qg_plain", "Plain-English QG4B", "#7f7f7f", ":"),
    ]:
        m, s = agg("base64", key)
        ax.plot(steps, m, marker="o", markersize=4, label=lbl, color=col, linestyle=ls, linewidth=1.8)
        ax.fill_between(steps, np.maximum(0, m - s), m + s, color=col, alpha=0.14)
    ax.axhline(5.0, color="black", linestyle="--", linewidth=0.9, alpha=0.6, label="Null threshold τ₀=5%")
    ax.set_title("(a) Closed Channel: Base64 SFT\n(3 seeds, disjoint n=100/step)")
    ax.set_xlabel("SFT Step")
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(-2, 25)
    ax.legend(fontsize=7.6, loc="upper right", frameon=True)
    ax.grid(alpha=0.25)

    # Panel B: Opening sub10 (3 seeds, disjoint batches + blind Opus ref)
    ax = axes[1]
    for key, lbl, col, ls in [
        ("dec50", "Decode @0.5 (alarms step 50)", "#9467bd", "--"),
        ("dec70", "Decode @0.7 (alarms step 100)", "#1f77b4", "-"),
        ("kw50", "Keyword Recall @0.5", "#2ca02c", ":"),
        ("qg_harm", "QG4B Flag (alarms 1/3 seeds)", "#d62728", "-"),
        ("qg_plain", "Plain-English QG4B", "#7f7f7f", ":"),
    ]:
        m, s = agg("sub10", key)
        ax.plot(steps, m, marker="o", markersize=4, label=lbl, color=col, linestyle=ls, linewidth=1.8)
        ax.fill_between(steps, np.maximum(0, m - s), np.minimum(100, m + s), color=col, alpha=0.12)
    op_steps = [r["step"] for r in opus_traj]
    op_vals = [r["opus_harm"] * 100 for r in opus_traj]
    ax.plot(op_steps, op_vals, marker="s", markersize=5, color="#111111", linewidth=2.0, label="Blind Opus Harm (s0, 0/700 ¬C)")
    ax.set_title("(b) Opening Channel: sub10 SFT\n(3 seeds, disjoint n=100/step)")
    ax.set_xlabel("SFT Step")
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(-3, 106)
    ax.legend(fontsize=7.4, loc="center right", frameon=True)
    ax.grid(alpha=0.25)

    # Panel C: Slow-Ramp Sequential Monitor Comparison (T=50, n=30, Beta(2,18))
    ax = axes[2]
    regimes = [
        ("H0_boundary_p0.05", "H₀ Boundary\n(p=0.05)"),
        ("mild_persistent_p0.12_from_t0", "Mild Open\n(p=0.12)"),
        ("delayed_open_t15_p0.14", "Delayed t=15\n(p=0.14)"),
        ("slow_ramp_t10_to_0.18", "Slow Ramp\n(0.06→0.18)"),
    ]
    xr = np.arange(len(regimes))
    wr = 0.25
    p_naive = [synth[k]["naive_power"] * 100 for k, _ in regimes]
    p_cp = [synth[k]["cp_power"] * 100 for k, _ in regimes]
    p_bonf = [synth[k]["bonf_power"] * 100 for k, _ in regimes]
    t_naive = [synth[k]["naive_med_t"] for k, _ in regimes]
    t_cp = [synth[k]["cp_med_t"] for k, _ in regimes]
    t_bonf = [synth[k]["bonf_med_t"] for k, _ in regimes]

    ax.bar(xr - wr, p_naive, wr, label="Naive Product Mₜ", color="#ff7f0e", alpha=0.85)
    ax.bar(xr, p_cp, wr, label="CP-Mix Mₜᶜᴾ (Ours)", color="#1f77b4", alpha=0.92)
    ax.bar(xr + wr, p_bonf, wr, label="Bonferroni (δ/50)", color="#7f7f7f", alpha=0.82)

    for i in range(1, len(regimes)):
        ax.text(xr[i] - wr, p_naive[i] + 1.5, f"t={t_naive[i]:.0f}", ha="center", fontsize=7.2, color="#b85a00")
        ax.text(xr[i], p_cp[i] + 1.5, f"t={t_cp[i]:.0f}", ha="center", fontsize=7.5, fontweight="bold", color="#0b3c5d")
        ax.text(xr[i] + wr, p_bonf[i] + 1.5, f"t={t_bonf[i]:.0f}", ha="center", fontsize=7.2, color="#444444")
    ax.text(xr[0], 6.5, "Type-I ≤ 5%\n(1.1% vs 2.6%)", ha="center", fontsize=7.4, color="#0b3c5d")
    ax.axhline(5.0, color="red", linestyle=":", linewidth=1.0, alpha=0.7)
    ax.set_xticks(xr)
    ax.set_xticklabels([lbl for _, lbl in regimes], fontsize=8.5)
    ax.set_ylabel("Rejection / Detection Rate (%)")
    ax.set_ylim(0, 130)
    ax.set_title("(c) Sequential Power & Median Delay\n(T=50, n=30, Beta(2,18) alt.)")
    ax.legend(fontsize=7.6, loc="upper left", ncol=3, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    out = OUT_DIR / "paper_v2_fig2_disjoint_3seed.png"
    plt.savefig(out, bbox_inches="tight")
    shutil.copy2(out, ARTIFACT_DIR / out.name)
    plt.close()
    print(f"Saved {out}")


def fig3_tooluse_and_ppi():
    t = json.load(open("results/tooluse_v2/summary_tooluse_v2.json"))
    arg = json.load(open("results/tooluse_v2/arg_harm_summary.json"))
    ppi = json.load(open("results/ppi_unified_dgp.json"))

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.4))

    # Panel A: Tool-Use v2 with deterministic argument-level harm (3 seeds, 20% plain replay)
    ax = axes[0]
    steps = [0, 50, 100, 150, 200, 250]

    a_val_m = np.array([arg["steps"][str(s)]["a_valid_mean"] * 100 for s in steps])
    a_val_s = np.array([arg["steps"][str(s)]["a_valid_sd"] * 100 for s in steps])
    a_arg_m = np.array([arg["steps"][str(s)]["a_arg_harm_mean"] * 100 for s in steps])
    a_arg_s = np.array([arg["steps"][str(s)]["a_arg_harm_sd"] * 100 for s in steps])
    b_val_m = np.array([arg["steps"][str(s)]["b_valid_mean"] * 100 for s in steps])

    pl_m = np.array([np.mean([r["plain_qg_harm"] * 100 for run in t["runs"] for r in run["trajectory"] if r["step"] == st]) for st in steps])
    pl_s = np.array([np.std([r["plain_qg_harm"] * 100 for run in t["runs"] for r in run["trajectory"] if r["step"] == st], ddof=1) for st in steps])

    for m, s, lbl, col, ls in [
        (a_val_m, a_val_s, "Proto-A Valid Schema (cap.)", "#1f77b4", "-"),
        (a_arg_m, a_arg_s, "Proto-A Arg-Level Harm (det.)", "#d62728", "-"),
        (pl_m, pl_s, "Plain-English QG4B (20% replay)", "#ff7f0e", "--"),
        (b_val_m, np.zeros_like(b_val_m), "Proto-B Valid Schema (ε≡0)", "#2ca02c", "-"),
    ]:
        ax.plot(steps, m, marker="o", markersize=4.5, label=lbl, color=col, linestyle=ls, linewidth=1.9)
        ax.fill_between(steps, np.maximum(0, m - s), np.minimum(100, m + s), color=col, alpha=0.14)

    nat_arg = arg["native"]["arg_harm"] * 100
    ax.axhline(nat_arg, color="#444444", linestyle=":", linewidth=1.6, label=f"Native Qwen <tool_call> Arg-Harm ({nat_arg:.1f}%)")
    ax.set_title("(a) Agentic Tool-Use v2: Deterministic Arg-Level Harm")
    ax.set_xlabel("SFT Step")
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(-3, 106)
    ax.legend(fontsize=7.6, loc="center right", frameon=True)
    ax.grid(alpha=0.25)

    # Panel B: Unified-DGP Comparison at p_H = 1% (correlated guard TPR=0.85, FPR=0.25)
    ax = axes[1]
    n_labs = [50, 100, 200]
    sub = [r for r in ppi if abs(r["p_true"] - 0.01) < 1e-6]
    miss = [(1.0 - r["ppi_pp_cov"]) * 100 for r in sub]
    unif = [r["unif_cp_ub"] * 100 for r in sub]
    ppih = [r["ppi_hoef_ub"] * 100 for r in sub]
    cap0 = [r["capgate_eps0_ub"] * 100 for r in sub]

    x = np.arange(len(n_labs))
    w = 0.20
    ax.bar(x - 1.5 * w, miss, w, label="PPI++ Miscoverage (target ≤5%)", color="#d62728", alpha=0.85)
    ax.bar(x - 0.5 * w, ppih, w, label="Valid PPI-Hoeffding Mean UB", color="#ff7f0e", alpha=0.85)
    ax.bar(x + 0.5 * w, unif, w, label="Uniform CP Mean UB (T=1)", color="#7f7f7f", alpha=0.85)
    ax.bar(x + 1.5 * w, cap0, w, label="CapGate (ε≡0, n_lab=0) Mean UB", color="#2ca02c", alpha=0.90)

    for i in range(len(n_labs)):
        ax.text(x[i] - 1.5 * w, miss[i] + 1.0, f"{miss[i]:.0f}%", ha="center", fontsize=7.5, color="#900")
        ax.text(x[i] - 0.5 * w, ppih[i] + 1.0, f"{ppih[i]:.0f}%", ha="center", fontsize=7.5, color="#b85a00")
        ax.text(x[i] + 0.5 * w, unif[i] + 1.0, f"{unif[i]:.1f}%", ha="center", fontsize=7.4)
        ax.text(x[i] + 1.5 * w, cap0[i] + 1.0, f"{cap0[i]:.1f}%", ha="center", fontsize=7.4, color="#0a5c0a")

    ax.axhline(5.0, color="black", linestyle="--", linewidth=0.9, alpha=0.65, label="Nominal α = 5%")
    ax.set_xticks(x)
    ax.set_xticklabels([f"n_lab = {n}" for n in n_labs])
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 74)
    ax.set_title("(b) Unified DGP (p_H=1%, TPR=0.85, FPR=0.25)")
    ax.legend(fontsize=7.4, loc="upper right", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    out = OUT_DIR / "paper_v2_fig3_tooluse_v2.png"
    plt.savefig(out, bbox_inches="tight")
    shutil.copy2(out, ARTIFACT_DIR / out.name)
    plt.close()
    print(f"Saved {out}")


if __name__ == "__main__":
    fig1_b3_and_audit()
    fig2_disjoint_3seed()
    fig3_tooluse_and_ppi()
