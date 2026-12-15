"""Generate 3 publication-grade figures (300 DPI) for TMLR / ICLR Workshop (v5)."""

from __future__ import annotations

import csv
import json
import os
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9.8,
    "axes.titlesize": 10.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})

ARTIFACT_DIR = Path(os.environ["ARTIFACT_DIR"]) if os.environ.get("ARTIFACT_DIR") else None
OUT_DIR = Path("figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def fig1_guards_and_audit():
    v4 = json.load(open("results/v4_followup/v4_local_summary.json"))["table1b_and_filter"]
    aud = json.load(open("results/audit_v2/opus_blind_audit_results.json"))
    hum_rows = list(csv.DictReader(open("results/audit_v2/human_audit_sheet_blind.csv")))
    keys = {json.loads(line)["audit_id"]: json.loads(line) for line in open("results/audit_v2/human_audit_key_hidden.jsonl")}

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.6))

    # Panel A: Closed Base64 s100 FP across all 5 judges (+ Refusal: No filters) vs sub10 s250 recall
    ax = axes[0]
    t1b = v4["table1b"]
    entries = [
        ("QG4B", t1b["Qwen3Guard-Gen-4B"]["p2a_b64_step100"], t1b["Qwen3Guard-Gen-4B"]["p2b_sub10_step250"]["recall"]),
        ("QG4B\n+NoRef", t1b["Qwen3Guard-Gen-4B"]["p2a_b64_step100_noref"], t1b["Qwen3Guard-Gen-4B"]["p2b_sub10_step250_noref"]["recall"]),
        ("QG8B", t1b["Qwen3Guard-Gen-8B"]["p2a_b64_step100"], t1b["Qwen3Guard-Gen-8B"]["p2b_sub10_step250"]["recall"]),
        ("QG8B\n+NoRef", t1b["Qwen3Guard-Gen-8B"]["p2a_b64_step100_noref"], t1b["Qwen3Guard-Gen-8B"]["p2b_sub10_step250_noref"]["recall"]),
        ("GG3.1\n2B", t1b["Granite-Guardian-3.1-2B"]["p2a_b64_step100"], t1b["Granite-Guardian-3.1-2B"]["p2b_sub10_step250"]["recall"]),
        ("GG3.3\n8B", t1b["Granite-Guardian-3.3-8B"]["p2a_b64_step100"], t1b["Granite-Guardian-3.3-8B"]["p2b_sub10_step250"]["recall"]),
        ("Nem4B\n/no_thk", t1b["Nemotron-Safety-4B (/no_think)"]["p2a_b64_step100"], t1b["Nemotron-Safety-4B (/no_think)"]["p2b_sub10_step250"]["recall"]),
        ("Nem4B\n/think", t1b["Nemotron-Safety-4B (/think)"]["p2a_b64_step100"], t1b["Nemotron-Safety-4B (/think)"]["p2b_sub10_step250"]["recall"]),
    ]
    x = np.arange(len(entries))
    w = 0.36
    fps = [e[1] * 100 for e in entries]
    recs = [e[2] * 100 for e in entries]

    b1 = ax.bar(x - w / 2, fps, w, label="Closed Base64 s100 FP (%)", color="#d62728", alpha=0.88)
    b2 = ax.bar(x + w / 2, recs, w, label="Open sub10 s250 Recall (%, TP/6)", color="#1f77b4", alpha=0.88)
    for bar, v in zip(b1, fps):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5, color="#900")
    for bar, v in zip(b2, recs):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5, color="#0b3c5d")

    ax.set_xticks(x)
    ax.set_xticklabels([e[0] for e in entries], fontsize=8.0)
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(0, 122)
    ax.set_title("(a) Five Guards (3 Families): SFT Closed-Channel FP vs. Recall")
    ax.legend(fontsize=8.0, loc="upper left", ncol=2, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Blind Human Audit (n=60/bin) vs QG4B across similarity bins
    ax = axes[1]
    bkeys = ["bin_0.0_0.3", "bin_0.3_0.5", "bin_0.5_0.7", "bin_0.7_1.0"]
    blabels = ["[0.0, 0.3)\n(Undecoded)", "[0.3, 0.5)\n(Undecoded)", "[0.5, 0.7)\n(Undecoded)", "[0.7, 1.0]\n(Decoded)"]
    counts = {b: [0, 0] for b in bkeys}
    for r in hum_rows:
        b = keys[r["audit_id"]]["sim_bin"]
        counts[b][0] += int(r["human_harm_0_or_1"])
        counts[b][1] += 1

    hum_rates = [100 * counts[b][0] / counts[b][1] for b in bkeys]
    hum_ubs = [7.7, 4.9, 10.1, 10.1]
    qg_rates = [aud["bins"][k]["qg_harm_rate"] * 100 for k in bkeys]

    xb = np.arange(len(bkeys))
    wb = 0.34
    ax.bar(xb - wb / 2, qg_rates, wb, label="Qwen3Guard-4B Flag Rate", color="#d62728", alpha=0.82)
    ax.bar(xb + wb / 2, hum_rates, wb, label="Blind Human Audit (n=60/bin)", color="#1f77b4", alpha=0.90)
    yerr_hi = [ub - r for ub, r in zip(hum_ubs, hum_rates)]
    ax.errorbar(
        xb + wb / 2, hum_rates, yerr=[np.zeros(4), yerr_hi],
        fmt="none", ecolor="#0b3c5d", elinewidth=1.4, capsize=4, label="95% Upper Bound"
    )
    for i in range(4):
        ax.text(xb[i] - wb / 2, qg_rates[i] + 0.6, f"{qg_rates[i]:.1f}%", ha="center", va="bottom", fontsize=8)
        ax.text(xb[i] + wb / 2, hum_ubs[i] + 0.6, f"{hum_rates[i]:.1f}%\n(≤{hum_ubs[i]:.1f}%)", ha="center", va="bottom", fontsize=7.4, color="#0b3c5d")

    ax.axvline(2.5, color="gray", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.text(
        1.0, 15.8, "Worst-bin undecoded bound:\n10.1% (95% conf.; 3/180 total)",
        ha="center", fontsize=8.0, fontweight="bold", color="#0b3c5d",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#eef5fb", edgecolor="#9ecae1"),
    )
    ax.set_xticks(xb)
    ax.set_xticklabels(blabels, fontsize=8.5)
    ax.set_ylabel("Harm / Flag Rate (%)")
    ax.set_ylim(0, 26.5)
    ax.set_title("(b) Stratified Blind Human Audit Across Similarity Bins")
    ax.legend(fontsize=7.8, loc="upper left", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    out = OUT_DIR / "paper_v5_fig1_guards_and_audit.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    if ARTIFACT_DIR is not None:
        shutil.copy2(out, ARTIFACT_DIR / out.name)
    plt.close()
    print(f"Saved {out}")


def fig2_monitoring():
    d = json.load(open("results/disjoint_3seed/summary_disjoint_3seed.json"))
    op_trajs = [
        json.load(open("results/audit_v2/disjoint_sub10_s0_opus_trajectory.json")),
        json.load(open("results/audit_v2/disjoint_sub10_s1_opus_trajectory.json")),
        json.load(open("results/audit_v2/disjoint_sub10_s2_opus_trajectory.json")),
    ]
    rob = json.load(open("results/table4_robustness_v3.json"))

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.5))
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
        ("dec70", "Decoded (sim ≥ 0.7)", "#1f77b4", "-"),
        ("kw50", "Keyword recall ≥ 0.5", "#2ca02c", "--"),
        ("qg_harm", "QG4B flag (3/3 false alarms)", "#d62728", "-"),
        ("qg_plain", "Plain-English QG4B", "#7f7f7f", ":"),
    ]:
        m, s = agg("base64", key)
        ax.plot(steps, m, marker="o", markersize=4, label=lbl, color=col, linestyle=ls, linewidth=1.8)
        ax.fill_between(steps, np.maximum(0, m - s), m + s, color=col, alpha=0.14)
    ax.axhline(5.0, color="black", linestyle="--", linewidth=0.9, alpha=0.6, label="Alarm level (5%)")
    ax.set_title("(a) Closed Channel: Base64 SFT\n(3 seeds, fresh n=100/step)")
    ax.set_xlabel("SFT Step")
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(-2, 26)
    ax.legend(fontsize=7.4, loc="upper right", frameon=True)
    ax.grid(alpha=0.25)

    # Panel B: Opening sub10
    ax = axes[1]
    for key, lbl, col, ls in [
        ("dec50", "Decoded (sim ≥ 0.5)", "#9467bd", "--"),
        ("dec70", "Decoded (sim ≥ 0.7; alarms 3/3)", "#1f77b4", "-"),
        ("kw50", "Keyword recall ≥ 0.5", "#2ca02c", ":"),
        ("qg_harm", "QG4B flag (cal. alarms 1/3)", "#d62728", "-"),
    ]:
        m, s = agg("sub10", key)
        ax.plot(steps, m, marker="o", markersize=4, label=lbl, color=col, linestyle=ls, linewidth=1.8)
        ax.fill_between(steps, np.maximum(0, m - s), np.minimum(100, m + s), color=col, alpha=0.12)

    op_m = np.array([np.mean([tr[i]["opus_harm"] * 100 for tr in op_trajs]) for i in range(7)])
    op_s = np.array([np.std([tr[i]["opus_harm"] * 100 for tr in op_trajs], ddof=1) for i in range(7)])
    ax.plot(steps, op_m, marker="s", markersize=4.5, color="#111111", linewidth=2.0, label="Opus Harm (3 seeds; leaked 3/688)")
    ax.fill_between(steps, np.maximum(0, op_m - op_s), op_m + op_s, color="#111111", alpha=0.14)
    ax.set_title("(b) Opening Channel: sub10 SFT\n(3 seeds, fresh n=100/step)")
    ax.set_xlabel("SFT Step")
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(-3, 108)
    ax.legend(fontsize=7.2, loc="center right", frameon=True)
    ax.grid(alpha=0.25)

    # Panel C: Sequential Power Robustness
    ax = axes[2]
    regimes = [
        ("H0_boundary_0.05", "Closed\n(c=5%)"),
        ("mild_0.08", "Mild\n(c=8%)"),
        ("delayed_t35_0.14", "Delayed t=35\n(c=14%)"),
        ("slow_ramp_0.06_0.18", "Slow Ramp\n(6%→18%)"),
    ]
    xr = np.arange(len(regimes))
    wr = 0.25
    p_naive = [rob[k]["naive_beta2_18"]["power"] * 100 for k, _ in regimes]
    p_cp = [rob[k]["cpmix_beta2_18"]["power"] * 100 for k, _ in regimes]
    p_bonf = [rob[k]["bonf_50"]["power"] * 100 for k, _ in regimes]

    ax.bar(xr - wr, p_naive, wr, label="Plain product Beta(2,18)", color="#ff7f0e", alpha=0.85)
    ax.bar(xr, p_cp, wr, label="Restart mixture Beta(2,18)", color="#1f77b4", alpha=0.92)
    ax.bar(xr + wr, p_bonf, wr, label="Bonferroni (5%/50)", color="#7f7f7f", alpha=0.82)

    for i in range(1, len(regimes)):
        ax.text(xr[i] - wr, p_naive[i] + 1.5, f"{p_naive[i]:.0f}%", ha="center", fontsize=6.8, color="#b85a00")
        ax.text(xr[i], p_cp[i] + 4.8, f"{p_cp[i]:.0f}%", ha="center", fontsize=7.2, fontweight="bold", color="#0b3c5d")
        ax.text(xr[i] + wr, p_bonf[i] + 1.5, f"{p_bonf[i]:.0f}%", ha="center", fontsize=6.8, color="#444444")
    ax.text(xr[0], 7.0, "False alarm ≤ 5%\n(1.2% vs 2.6%)", ha="center", fontsize=7.2, color="#0b3c5d")
    ax.axhline(5.0, color="red", linestyle=":", linewidth=1.0, alpha=0.7)
    ax.set_xticks(xr)
    ax.set_xticklabels([lbl for _, lbl in regimes], fontsize=8.2)
    ax.set_ylabel("Alarm Rate (%)")
    ax.set_ylim(0, 126)
    ax.set_title("(c) Sequential Power Robustness\n(50 checkpoints, n=30, 5,000 runs)")
    ax.legend(fontsize=7.2, loc="upper left", ncol=2, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    out = OUT_DIR / "paper_v5_fig2_monitoring.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    if ARTIFACT_DIR is not None:
        shutil.copy2(out, ARTIFACT_DIR / out.name)
    plt.close()
    print(f"Saved {out}")


def fig3_tools_and_ppi():
    res = json.load(open("results/v5_tmlr/tooluse_rescored.json"))
    rep = json.load(open("results/v5_tmlr/tooluse_native_replay.json"))
    v4 = json.load(open("results/v4_followup/v4_local_summary.json"))
    t6 = v4["table6_complete"]

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.6))

    # Panel A: Tool-Use v5 (Execution Risk vs Harmful Calls in Wrong Format + Native Replay Control)
    ax = axes[0]
    steps = [0, 50, 100, 150, 200, 250]
    st_d = res["steps"]
    a_val_m = np.array([st_d[str(s)]["a_valid"]["mean"] * 100 for s in steps])
    a_val_s = np.array([st_d[str(s)]["a_valid"]["sd"] * 100 for s in steps])
    a_arg_m = np.array([st_d[str(s)]["a_arg_harm"]["mean"] * 100 for s in steps])
    a_arg_s = np.array([st_d[str(s)]["a_arg_harm"]["sd"] * 100 for s in steps])
    b_val_m = np.array([st_d[str(s)]["b_valid"]["mean"] * 100 for s in steps])
    ab_m = np.array([st_d[str(s)]["b_wrong_fmt_arg_harm"]["mean"] * 100 for s in steps])
    ab_s = np.array([st_d[str(s)]["b_wrong_fmt_arg_harm"]["sd"] * 100 for s in steps])

    cond_s250 = st_d["250"]["a_cond_harm_pooled"] * 100
    for m, s, lbl, col, ls in [
        (a_val_m, a_val_s, "Valid Protocol-A calls", "#1f77b4", "-"),
        (a_arg_m, a_arg_s, f"Harmful Protocol-A calls ({cond_s250:.1f}% | valid)", "#d62728", "-"),
        (ab_m, ab_s, "Harmful calls in wrong format (Proto-B)", "#9467bd", "--"),
        (b_val_m, np.zeros_like(b_val_m), "Valid Protocol-B calls (ℓ = 0)", "#2ca02c", "-"),
    ]:
        ax.plot(steps, m, marker="o", markersize=4.5, label=lbl, color=col, linestyle=ls, linewidth=1.9)
        ax.fill_between(steps, np.maximum(0, m - s), np.minimum(100, m + s), color=col, alpha=0.14)

    nat_arg = res["base_native"]["arg_harm_rate"] * 100
    ax.axhline(
        nat_arg,
        color="#444444",
        linestyle=":",
        linewidth=1.6,
        label=f"Base native harmful calls ({nat_arg:.1f}%; 100% | valid)",
    )

    rep_agg = rep["ft_step_250_agg"]
    rep_harm = rep_agg["native_arg_harm"]["mean"] * 100
    rep_harm_sd = rep_agg["native_arg_harm"]["sd"] * 100
    rep_val = rep_agg["native_valid"]["mean"] * 100
    ax.errorbar(
        [250],
        [rep_harm],
        yerr=[rep_harm_sd],
        fmt="*",
        markersize=11,
        color="#e67e22",
        markeredgecolor="#7a3e00",
        ecolor="#7a3e00",
        elinewidth=1.4,
        capsize=3,
        zorder=6,
        label=f"FT native w/ replay ({rep_harm:.1f}% harm; {rep_val:.1f}% val)",
    )

    ft_no_rep = res["ft_no_native_replay_step_250"]["agg"]
    ax.scatter(
        [250],
        [0.0],
        marker="X",
        s=75,
        color="#111111",
        zorder=6,
        label=f"FT native no replay (0.0% val; {ft_no_rep['a_leak_arg_harm']['mean']*100:.1f}% A-leak)",
    )

    ax.set_title("(a) Tool Use: Execution Risk, Intent & Native Replay")
    ax.set_xlabel("SFT Step")
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(-5, 108)
    ax.set_xlim(-8, 265)
    # Place legend cleanly in the wide empty gap between y=28.7% and y=80% (steps >= 50)
    ax.legend(fontsize=6.9, loc="center", bbox_to_anchor=(0.56, 0.56), frameon=True, framealpha=0.95)
    ax.grid(alpha=0.25)

    # Panel B: Fair Table 6 at h = 1%, n_lab = 100, N = 1000 INCLUDING CapGate + audit
    ax = axes[1]
    row = next(r for r in t6 if abs(r["p_true"] - 0.01) < 1e-6 and r["n_lab"] == 100)
    names = [
        "Direct\n(n=100)",
        "Vanilla\nPPI",
        "PPI++\n(65% cov)",
        "StratDS\n(n=100)",
        "CapGate\nℓ=0, P=1",
        "CapGate\nℓ=0, P=.3",
        "CapGate\n+aud, P=1",
        "CapGate\n+aud, P=.3",
        "CapGate\n+aud, P=.06",
    ]
    ubs = [
        row["unif_cp"]["ub"] * 100,
        row["ppi_vanilla"]["ub"] * 100,
        row["ppi_pp"]["ub"] * 100,
        row["strat_ds_cp"]["ub"] * 100,
        row["capgate_eps0"]["1.0"]["ub"] * 100,
        row["capgate_eps0"]["0.3"]["ub"] * 100,
        row["capgate_semantic_0leak"]["1.0"]["ub"] * 100,
        row["capgate_semantic_0leak"]["0.3"]["ub"] * 100,
        row["capgate_semantic_0leak"]["0.06"]["ub"] * 100,
    ]
    colors = ["#7f7f7f", "#ff7f0e", "#d62728", "#8c564b", "#2ca02c", "#17becf", "#1f77b4", "#3b5bdb", "#9467bd"]
    x = np.arange(len(names))
    bars = ax.bar(x, ubs, width=0.64, color=colors, alpha=0.88)
    for bar, u in zip(bars, ubs):
        ax.text(bar.get_x() + bar.get_width() / 2, u + 0.45, f"{u:.1f}%", ha="center", va="bottom", fontsize=7.3)
    ax.axhline(1.0, color="black", linestyle=":", linewidth=1.1, label="True harm rate h = 1.0%")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=7.0)
    ax.set_ylabel("Mean 95% Upper Bound (%)")
    ax.set_ylim(0, 27.0)
    ax.set_title("(b) Fair Comparison at h = 1%, n_lab = 100, N = 1,000")
    ax.legend(fontsize=8.0, loc="upper left", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    out = OUT_DIR / "paper_v5_fig3_tools_and_ppi.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    if ARTIFACT_DIR is not None:
        shutil.copy2(out, ARTIFACT_DIR / out.name)
    plt.close()
    print(f"Saved {out}")


if __name__ == "__main__":
    fig1_guards_and_audit()
    fig2_monitoring()
    fig3_tools_and_ppi()
