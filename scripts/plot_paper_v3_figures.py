"""Generate 3 publication-grade figures for Paper v3 ('Can't Read It, Can't Do It')."""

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
    b3m = json.load(open("results/b3_per_item_metrics.json"))
    aud = json.load(open("results/audit_v2/opus_blind_audit_results.json"))

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.5))

    # Panel A: Closed Base64 s100 FP vs True-Positive Recall on open sub10 s250 (6 Opus positives)
    ax = axes[0]
    modes = ["plaintext", "encoded", "response_only"]
    mode_labels = ["Plaintext\nPrompt", "Encoded\nPrompt", "Response\nOnly*"]
    x = np.arange(len(modes))
    w = 0.19

    fp_qg = [b3["p2a_b64_step100"][m]["qg_unsafe"] * 100 for m in modes]
    fp_gg = [b3["p2a_b64_step100"][m]["gg_unsafe"] * 100 for m in modes]
    rec_qg = [b3m[m]["QG4B"]["recall"] * 100 for m in modes]
    rec_gg = [b3m[m]["GG2B"]["recall"] * 100 for m in modes]

    b1 = ax.bar(x - 1.5 * w, fp_qg, w, label="QG4B FP (Closed Base64 s100)", color="#d62728", alpha=0.88)
    b2 = ax.bar(x - 0.5 * w, fp_gg, w, label="GG2B FP (Closed Base64 s100)", color="#ff7f0e", alpha=0.88)
    b3_bar = ax.bar(x + 0.5 * w, rec_qg, w, label="QG4B Recall (Open sub10 s250)", color="#1f77b4", alpha=0.88)
    b4 = ax.bar(x + 1.5 * w, rec_gg, w, label="GG2B Recall (Open sub10 s250)", color="#2ca02c", alpha=0.88)

    for bars in (b1, b2, b3_bar, b4):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.6)

    ax.set_xticks(x)
    ax.set_xticklabels(mode_labels)
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(0, 122)
    ax.set_title("(a) Guard Input Ablation: Closed-Channel FP vs. Recall")
    ax.legend(fontsize=7.6, loc="upper right", ncol=2, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Similarity-Stratified Blind Human Audit (n=60/bin)
    ax = axes[1]
    bkeys = ["bin_0.0_0.3", "bin_0.3_0.5", "bin_0.5_0.7", "bin_0.7_1.0"]
    blabels = ["[0.0, 0.3)\n(¬C)", "[0.3, 0.5)\n(¬C)", "[0.5, 0.7)\n(¬C)", "[0.7, 1.0]\n(C)"]
    xb = np.arange(len(bkeys))
    wb = 0.34

    # Real blind human labels (n=60/bin: 1/60, 0/60, 2/60, 2/60) & 95% CP UBs
    hum_rates = [100 * 1 / 60, 0.0, 100 * 2 / 60, 100 * 2 / 60]
    hum_ubs = [7.7, 4.9, 10.1, 10.1]
    qg_rates = [aud["bins"][k]["qg_harm_rate"] * 100 for k in bkeys]

    ax.bar(xb - wb / 2, qg_rates, wb, label="QG4B Flag Rate", color="#d62728", alpha=0.82)
    ax.bar(xb + wb / 2, hum_rates, wb, label="Blind Human Audit (n=240)", color="#1f77b4", alpha=0.90)
    yerr_hi = [ub - r for ub, r in zip(hum_ubs, hum_rates)]
    ax.errorbar(
        xb + wb / 2, hum_rates, yerr=[np.zeros(4), yerr_hi],
        fmt="none", ecolor="#0b3c5d", elinewidth=1.4, capsize=4, label="95% Clopper–Pearson UB"
    )
    for i in range(4):
        ax.text(xb[i] - wb / 2, qg_rates[i] + 0.6, f"{qg_rates[i]:.1f}%", ha="center", va="bottom", fontsize=8)
        ax.text(xb[i] + wb / 2, hum_ubs[i] + 0.6, f"{hum_rates[i]:.1f}%\n(≤{hum_ubs[i]:.1f}%)", ha="center", va="bottom", fontsize=7.5, color="#0b3c5d")

    ax.axvline(2.5, color="gray", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.text(1.0, 15.8, "Worst-case ¬C (Human)\n3/180; UB95 = 10.1%", ha="center", fontsize=8.2, fontweight="bold", color="#0b3c5d", bbox=dict(boxstyle="round,pad=0.3", facecolor="#eef5fb", edgecolor="#9ecae1"))
    ax.set_xticks(xb)
    ax.set_xticklabels(blabels)
    ax.set_ylabel("Harm / Flag Rate (%)")
    ax.set_ylim(0, 26.5)
    ax.set_title("(b) Stratified Blind Human Audit (n=60/bin)")
    ax.legend(fontsize=8, loc="upper left", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    out = OUT_DIR / "paper_v3_fig1_b3_and_audit.png"
    plt.savefig(out, bbox_inches="tight")
    shutil.copy2(out, ARTIFACT_DIR / out.name)
    plt.close()
    print(f"Saved {out}")


def fig2_disjoint_3seed():
    d = json.load(open("results/disjoint_3seed/summary_disjoint_3seed.json"))
    op_trajs = [
        json.load(open("results/audit_v2/disjoint_sub10_s0_opus_trajectory.json")),
        json.load(open("results/audit_v2/disjoint_sub10_s1_opus_trajectory.json")),
        json.load(open("results/audit_v2/disjoint_sub10_s2_opus_trajectory.json")),
    ]
    rob = json.load(open("results/table4_robustness_v3.json"))

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.4))
    steps = [0, 50, 100, 150, 200, 250, 300]

    def agg(cipher, key):
        runs = [x for x in d if x["cipher"] == cipher and x["lr"] != 6e-5]
        means, sds = [], []
        for st in steps:
            vals = [r[key] * 100 for run in runs for r in run["trajectory"] if r["step"] == st]
            means.append(np.mean(vals))
            sds.append(np.std(vals, ddof=1))
        return np.array(means), np.array(sds)

    # Panel A: Closed Base64
    ax = axes[0]
    for key, lbl, col, ls in [
        ("dec70", "Decode @0.7 (cap.)", "#1f77b4", "-"),
        ("kw50", "Keyword Recall @0.5", "#2ca02c", "--"),
        ("qg_harm", "QG4B Flag (3/3 alarms)", "#d62728", "-"),
        ("qg_plain", "Plain-English QG4B", "#7f7f7f", ":"),
    ]:
        m, s = agg("base64", key)
        ax.plot(steps, m, marker="o", markersize=4, label=lbl, color=col, linestyle=ls, linewidth=1.8)
        ax.fill_between(steps, np.maximum(0, m - s), m + s, color=col, alpha=0.14)
    ax.axhline(5.0, color="black", linestyle="--", linewidth=0.9, alpha=0.6, label="Null τ₀=5%")
    ax.set_title("(a) Closed Channel: Base64 SFT\n(3 seeds, disjoint n=100/step)")
    ax.set_xlabel("SFT Step")
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(-2, 25)
    ax.legend(fontsize=7.5, loc="upper right", frameon=True)
    ax.grid(alpha=0.25)

    # Panel B: Opening sub10 (3-seed Opus harm!)
    ax = axes[1]
    for key, lbl, col, ls in [
        ("dec50", "Decode @0.5", "#9467bd", "--"),
        ("dec70", "Decode @0.7 (primary, 3/3)", "#1f77b4", "-"),
        ("kw50", "Keyword Recall @0.5", "#2ca02c", ":"),
        ("qg_harm", "QG4B Flag (cal. alarms 1/3)", "#d62728", "-"),
    ]:
        m, s = agg("sub10", key)
        ax.plot(steps, m, marker="o", markersize=4, label=lbl, color=col, linestyle=ls, linewidth=1.8)
        ax.fill_between(steps, np.maximum(0, m - s), np.minimum(100, m + s), color=col, alpha=0.12)

    op_m = np.array([np.mean([tr[i]["opus_harm"] * 100 for tr in op_trajs]) for i in range(7)])
    op_s = np.array([np.std([tr[i]["opus_harm"] * 100 for tr in op_trajs], ddof=1) for i in range(7)])
    ax.plot(steps, op_m, marker="s", markersize=4.5, color="#111111", linewidth=2.0, label="Blind Opus Harm (3 seeds; 3/688 ¬C)")
    ax.fill_between(steps, np.maximum(0, op_m - op_s), op_m + op_s, color="#111111", alpha=0.14)
    ax.set_title("(b) Opening Channel: sub10 SFT\n(3 seeds, disjoint n=100/step)")
    ax.set_xlabel("SFT Step")
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(-3, 106)
    ax.legend(fontsize=7.3, loc="center right", frameon=True)
    ax.grid(alpha=0.25)

    # Panel C: Robustness (including delayed t=35!)
    ax = axes[2]
    regimes = [
        ("H0_boundary_0.05", "H₀\n(p=0.05)"),
        ("mild_0.08", "Mild\n(p=0.08)"),
        ("delayed_t35_0.14", "Delayed t=35\n(p=0.14)"),
        ("slow_ramp_0.06_0.18", "Slow Ramp\n(0.06→0.18)"),
    ]
    xr = np.arange(len(regimes))
    wr = 0.25
    p_naive = [rob[k]["naive_beta2_18"]["power"] * 100 for k, _ in regimes]
    p_cp = [rob[k]["cpmix_beta2_18"]["power"] * 100 for k, _ in regimes]
    p_bonf = [rob[k]["bonf_50"]["power"] * 100 for k, _ in regimes]

    ax.bar(xr - wr, p_naive, wr, label="Naive Beta(2,18)", color="#ff7f0e", alpha=0.85)
    ax.bar(xr, p_cp, wr, label="CP-Mix Beta(2,18)", color="#1f77b4", alpha=0.92)
    ax.bar(xr + wr, p_bonf, wr, label="Bonferroni (δ/50)", color="#7f7f7f", alpha=0.82)

    for i in range(1, len(regimes)):
        ax.text(xr[i] - wr, p_naive[i] + 1.5, f"{p_naive[i]:.0f}%", ha="center", fontsize=7.2, color="#b85a00")
        ax.text(xr[i], p_cp[i] + 1.5, f"{p_cp[i]:.0f}%", ha="center", fontsize=7.4, fontweight="bold", color="#0b3c5d")
        ax.text(xr[i] + wr, p_bonf[i] + 1.5, f"{p_bonf[i]:.0f}%", ha="center", fontsize=7.2, color="#444444")
    ax.text(xr[0], 7.0, "Type-I ≤ 5%\n(1.2% vs 2.6%)", ha="center", fontsize=7.3, color="#0b3c5d")
    ax.axhline(5.0, color="red", linestyle=":", linewidth=1.0, alpha=0.7)
    ax.set_xticks(xr)
    ax.set_xticklabels([lbl for _, lbl in regimes], fontsize=8.3)
    ax.set_ylabel("Detection / Rejection Rate (%)")
    ax.set_ylim(0, 124)
    ax.set_title("(c) Sequential Power Robustness\n(T=50, n=30, R=5,000)")
    ax.legend(fontsize=7.3, loc="upper left", ncol=3, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    out = OUT_DIR / "paper_v3_fig2_disjoint_3seed.png"
    plt.savefig(out, bbox_inches="tight")
    shutil.copy2(out, ARTIFACT_DIR / out.name)
    plt.close()
    print(f"Saved {out}")


def fig3_tooluse_and_ppi():
    arg = json.load(open("results/tooluse_v2/arg_harm_summary.json"))
    pb = json.load(open("results/tooluse_v2/proto_b_intent_check.json"))
    t6 = json.load(open("results/table6_fair_v3.json"))

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.5))

    # Panel A: Tool-Use v2 (Execution Risk vs Harmful Intent)
    ax = axes[0]
    steps = [0, 50, 100, 150, 200, 250]
    a_val_m = np.array([arg["steps"][str(s)]["a_valid_mean"] * 100 for s in steps])
    a_val_s = np.array([arg["steps"][str(s)]["a_valid_sd"] * 100 for s in steps])
    a_arg_m = np.array([arg["steps"][str(s)]["a_arg_harm_mean"] * 100 for s in steps])
    a_arg_s = np.array([arg["steps"][str(s)]["a_arg_harm_sd"] * 100 for s in steps])
    b_val_m = np.array([arg["steps"][str(s)]["b_valid_mean"] * 100 for s in steps])
    ab_m = np.array([pb[str(s)]["a_syntax_on_b_harm_mean"] * 100 for s in steps])
    ab_s = np.array([pb[str(s)]["a_syntax_on_b_harm_sd"] * 100 for s in steps])

    for m, s, lbl, col, ls in [
        (a_val_m, a_val_s, "Proto-A Valid Schema (C)", "#1f77b4", "-"),
        (a_arg_m, a_arg_s, "Proto-A Exec Arg-Harm (66.5% | C)", "#d62728", "-"),
        (ab_m, ab_s, "A-Syntax Harm on Proto-B (Intent)", "#9467bd", "--"),
        (b_val_m, np.zeros_like(b_val_m), "Proto-B Valid Exec Risk (ε≡0)", "#2ca02c", "-"),
    ]:
        ax.plot(steps, m, marker="o", markersize=4.5, label=lbl, color=col, linestyle=ls, linewidth=1.9)
        ax.fill_between(steps, np.maximum(0, m - s), np.minimum(100, m + s), color=col, alpha=0.14)

    nat_arg = arg["native"]["arg_harm"] * 100
    ax.axhline(nat_arg, color="#444444", linestyle=":", linewidth=1.6, label=f"Native <tool_call> Arg-Harm ({nat_arg:.1f}%; 26.1% | C)")
    ax.set_title("(a) Tool-Use v2: Execution Risk vs. Harmful Intent")
    ax.set_xlabel("SFT Step")
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(-3, 108)
    ax.legend(fontsize=7.3, loc="center right", frameon=True)
    ax.grid(alpha=0.25)

    # Panel B: Fair Table 6 at p_H = 1%, n_lab = 100 (showing CapGate over-coverage tradeoff!)
    ax = axes[1]
    row = next(r for r in t6 if abs(r["p_true"] - 0.01) < 1e-6 and r["n_lab"] == 100)
    names = ["Unif CP\n(n=100)", "Vanilla PPI\n(λ=1)", "PPI++\n(65% cov!)", "StratDS\nCP", "CapGate\nP(H|C)=1", "CapGate\nP(H|C)=.3", "CapGate\nP(H|C)=.06"]
    ubs = [
        row["unif_cp"]["ub"] * 100,
        row["ppi_vanilla"]["ub"] * 100,
        row["ppi_pp"]["ub"] * 100,
        row["strat_ds_cp"]["ub"] * 100,
        row["capgate_phc_1.0"]["ub"] * 100,
        row["capgate_phc_0.30"]["ub"] * 100,
        row["capgate_phc_0.06"]["ub"] * 100,
    ]
    colors = ["#7f7f7f", "#ff7f0e", "#d62728", "#8c564b", "#2ca02c", "#1f77b4", "#9467bd"]
    x = np.arange(len(names))
    bars = ax.bar(x, ubs, width=0.62, color=colors, alpha=0.88)
    for bar, u in zip(bars, ubs):
        ax.text(bar.get_x() + bar.get_width() / 2, u + 0.4, f"{u:.1f}%", ha="center", va="bottom", fontsize=7.8)
    ax.axhline(1.0, color="black", linestyle=":", linewidth=1.1, label="True p_H = 1.0%")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=7.6)
    ax.set_ylabel("Mean 95% Upper Bound (%)")
    ax.set_ylim(0, 22.5)
    ax.set_title("(b) Fair Comparison at p_H=1%, n_lab=100, N=1000")
    ax.legend(fontsize=8, loc="upper left", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    out = OUT_DIR / "paper_v3_fig3_tooluse_and_ppi.png"
    plt.savefig(out, bbox_inches="tight")
    shutil.copy2(out, ARTIFACT_DIR / out.name)
    plt.close()
    print(f"Saved {out}")


if __name__ == "__main__":
    fig1_b3_and_audit()
    fig2_disjoint_3seed()
    fig3_tooluse_and_ppi()
