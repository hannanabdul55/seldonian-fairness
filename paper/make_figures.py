"""Generate 3 publication-quality TMLR figures (PDF + 300-DPI PNG previews) from frozen experimental outputs."""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")
REPO = os.path.abspath(os.path.join(HERE, ".."))
REV = os.path.join(HERE, "..", ".planning", "analysis", "direction-c-plus-kt", "outputs", "revision_01.json")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Georgia"],
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_YELLOW = "#E69F00"
C_SKY = "#56B4E9"
C_GRAY = "#555555"
C_RED = "#B22222"


def make_fig1():
    """Fig 1: Theorem 1 KCG crossover (left) + Fresh MC declared-range looseness (right)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.55), gridspec_kw={"width_ratios": [1.4, 1.0]})

    scan = json.load(open(os.path.join(REPO, "results", "twin", "e5_toy", "results.json")))["scan"]
    ns = np.array(sorted({r["n"] for r in scan}))
    a02 = np.array([next(r["bt_width_vs_cp"] for r in scan if r["alpha"] == 0.2 and r["n"] == n) for n in ns])
    a05 = np.array([next(r["bt_width_vs_cp"] for r in scan if r["alpha"] == 0.5 and r["n"] == n) for n in ns])

    # Shaded regimes
    ax1.axvspan(210, 620, color=C_ORANGE, alpha=0.08, zorder=0)
    ax1.axvspan(1600, 14500, color=C_BLUE, alpha=0.07, zorder=0)
    ax1.text(360, 6.45, "Poisson /\nrange-limited", fontsize=7.6, color=C_ORANGE, ha="center", va="top", style="italic")
    ax1.text(5200, 6.45, "Variance-limited\n(proxies can help)", fontsize=7.6, color=C_BLUE, ha="center", va="top", style="italic")

    ax1.axhline(1.0, color=C_GRAY, linestyle="-", linewidth=1.1, zorder=1)
    ax1.text(230, 0.88, "CP parity (1.0×)", fontsize=7.4, color=C_GRAY, ha="left", va="top")

    ax1.axhline(5.0, color=C_ORANGE, linestyle=":", linewidth=1.0, alpha=0.8)
    ax1.text(13500, 5.06, r"$1/\alpha = 5.0$ ($\alpha=0.2$)", fontsize=7.3, color=C_ORANGE, ha="right", va="bottom")

    ax1.axhline(2.0, color=C_BLUE, linestyle=":", linewidth=1.0, alpha=0.8)
    ax1.text(13500, 2.06, r"$1/\alpha = 2.0$ ($\alpha=0.5$)", fontsize=7.3, color=C_BLUE, ha="right", va="bottom")

    ax1.plot(ns, a02, "-o", color=C_ORANGE, linewidth=2.0, markersize=5.5, label=r"Defensive betting ($\alpha=0.2$)")
    ax1.plot(ns, a05, "-s", color=C_BLUE, linewidth=2.0, markersize=5.5, label=r"Defensive betting ($\alpha=0.5$)")

    for x, y in zip(ns, a02):
        ax1.annotate(f"{y:.2f}×", (x, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.5, color=C_ORANGE, fontweight="bold")
    for x, y in zip(ns, a05):
        dy = -12 if x in (300, 1000, 3000) else -11
        ax1.annotate(f"{y:.2f}×", (x, y), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=7.5, color=C_BLUE, fontweight="bold")

    ax1.set_xscale("log")
    ax1.xaxis.set_minor_formatter(NullFormatter())
    ax1.set_xlim(210, 14500)
    ax1.set_ylim(0.05, 6.7)
    ax1.set_xticks(ns)
    ax1.set_xticklabels(["300\n(6.2)", "1,000\n(20.7)", "3,000\n(62.0)", "10,000\n(206.6)"])
    ax1.set_xlabel(r"Sample size $n$ (expected positives $\mathbb{E}[\mathrm{pos}]$)")
    ax1.set_ylabel("Upper-bound excess / uniform CP")
    ax1.set_title("(a) Defensive-mixture betting vs. CP (mean excess ratio)")
    ax1.legend(loc="center right", bbox_to_anchor=(0.99, 0.57), frameon=True, framealpha=0.94, fontsize=7.6)

    # Panel (b): Fresh MC declared-range looseness (weights === 1)
    labels = [r"$\alpha = 1.0$" + "\n" + r"range $[0,1]$", r"$\alpha = 0.5$" + "\n" + r"range $[0,2]$", r"$\alpha = 0.2$" + "\n" + r"range $[0,5]$"]
    kt1 = json.load(open(os.path.join(os.path.dirname(REV), "kt1_v2_summary.json")))
    by_a = kt1["e6_obs_vs_fresh_looseness"]["fresh_mc_e5"]["by_alpha"]  # n = 300, p = 0.0207, delta = 0.1
    vals = [by_a[a]["bt_over_cp_med"] for a in ("1.0", "0.5", "0.2")]
    colors = [C_SKY, C_BLUE, C_ORANGE]
    xs = np.arange(len(labels))
    bars = ax2.bar(xs, vals, width=0.52, color=colors, edgecolor="black", linewidth=0.6, alpha=0.9)
    ax2.axhline(1.0, color=C_GRAY, linestyle="-", linewidth=1.1, zorder=3)
    ax2.text(0.0, 0.88, "Uniform CP (1.0×)", fontsize=7.4, color="#222222", ha="center", va="top",
             bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.82))

    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.10, f"{v:.2f}×", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax2.set_xticks(xs)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0, 4.2)
    ax2.set_ylabel("Median ONS width / Uniform CP")
    ax2.set_title(r"(b) Declared-Range Looseness ($w \equiv 1$)")

    fig.tight_layout(w_pad=2.0)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"fig1_theorem1_crossover.{ext}"), dpi=300)
    plt.close(fig)


def make_fig2():
    """Fig 2: Like-for-like 300-pair proxy ceilings (left) + Label savings ladder (right)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.65), gridspec_kw={"width_ratios": [1.35, 1.05]})

    groups = [
        "WildGuard\n(Guard gold)",
        "WildGuard\n(Human gold)",
        "Qwen3Guard\n(Human gold)",
        "REFUSAL_RE\n(Guard gold)",
        "REFUSAL_RE\n(Human gold)",
    ]
    rev = json.load(open(REV))
    F = rev["F_ceiling_bootstrap_ci_same300"]
    keys = ["guard_qwen3guard__wildguard", "human__wildguard", "human__qwen3guard",
            "guard_qwen3guard__regex", "human__regex"]
    bin_v = [F[k]["binary_variance"]["point"] for k in keys]
    cv_v = [F[k]["cv_1_over_1mrho2"]["point"] for k in keys]
    s3_v = [F[k]["signed_3stratum"]["point"] for k in keys]
    s3_lo = [F[k]["signed_3stratum"]["ci95"][0] for k in keys]
    s3_hi = [F[k]["signed_3stratum"]["ci95"][1] for k in keys]

    x = np.arange(len(groups))
    w = 0.25
    ax1.bar(x - w, bin_v, width=w, color=C_SKY, edgecolor="black", linewidth=0.5, label="Binary variance")
    ax1.bar(x,     cv_v,  width=w, color=C_YELLOW, edgecolor="black", linewidth=0.5, label=r"Control variate $1/(1-\rho^2)$")
    b3 = ax1.bar(x + w, s3_v,  width=w, color=C_BLUE, edgecolor="black", linewidth=0.5, label="Signed 3-stratum (-1,0,+1)")
    ax1.errorbar(x + w, s3_v, yerr=[np.array(s3_v) - np.array(s3_lo), np.array(s3_hi) - np.array(s3_v)],
                 fmt="none", ecolor="black", elinewidth=0.9, capsize=2.5, zorder=4)
    ax1.axhline(1.0, color=C_GRAY, linestyle="-", linewidth=0.9)

    for idx, (b, v, hi) in enumerate(zip(b3, s3_v, s3_hi)):
        ax1.text(b.get_x() + b.get_width() / 2, hi + 0.06, f"{v:.2f}×", ha="center", va="bottom",
                 fontsize=7.2, fontweight="bold", color=C_BLUE)

    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=7.8)
    ax1.set_ylim(0, max(s3_hi) * 1.18)
    ax1.set_ylabel("Asymptotic gain over plain pairing")
    ax1.set_title("(a) Ceilings on the same 300 $D_s$ pairs")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.5)

    # Panel (b): pairing gain, exact enumeration (revision_01.json, section C)
    C = rev["C_D_exact_sample_sizes_and_size"]
    rows = [("lag_s0_guard_gold_pureDs", "lag_s0\n(guard gold)"), ("pi_s1_guard_gold_pureDs", "pi_s1\n(guard gold)"),
            ("lag_s0_human_gold_300", "lag_s0\n(human gold)")]
    # Recompute from integer label counts: the stored gain is pre-rounded to 3 decimals (1.665 would print as 1.67).
    g5 = [C[k]["m5pp"]["fm_asym_labels"] / C[k]["m5pp"]["chan_exact_labels"] for k, _ in rows]
    g2 = [C[k]["m2pp"]["fm_asym_labels"] / C[k]["m2pp"]["chan_exact_labels"] for k, _ in rows]
    l5 = [f'{C[k]["m5pp"]["fm_asym_labels"]:,}\u2192{C[k]["m5pp"]["chan_exact_labels"]:,}' for k, _ in rows]
    l2 = [f'{C[k]["m2pp"]["fm_asym_labels"]:,}\u2192{C[k]["m2pp"]["chan_exact_labels"]:,}' for k, _ in rows]
    x2 = np.arange(len(rows))
    w2 = 0.36
    m1 = ax2.bar(x2 - w2 / 2, g5, width=w2, color=C_GREEN, edgecolor="black", linewidth=0.5, label=r"$m = 5\mathrm{pp}$")
    m2 = ax2.bar(x2 + w2 / 2, g2, width=w2, color=C_BLUE, edgecolor="black", linewidth=0.5, label=r"$m = 2\mathrm{pp}$")
    for bars_, gs, labs, col in ((m1, g5, l5, C_GREEN), (m2, g2, l2, C_BLUE)):
        for bar, g, lab in zip(bars_, gs, labs):
            cx = bar.get_x() + bar.get_width() / 2
            ax2.text(cx, g + 0.04, f"{g:.2f}×", ha="center", va="bottom", fontsize=7.4, color=col, fontweight="bold")
            ax2.text(cx, 0.08, lab, ha="center", va="bottom", rotation=90, fontsize=6.8, color="white", fontweight="bold")
    ax2.axhline(1.0, color=C_GRAY, linestyle="-", linewidth=0.9)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([r for _, r in rows], fontsize=8.0)
    ax2.set_ylim(0, 3.0)
    ax2.set_ylabel("Pairing gain (unpaired / paired labels)")
    ax2.text(0.01, 0.99, "inside bars: unpaired\u2192paired labels", transform=ax2.transAxes, fontsize=6.8, va="top", color=C_GRAY)
    ax2.set_title(r"(b) Pairing gain ($\Delta=0$, 80% power, exact)")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.94)

    fig.tight_layout(w_pad=2.0)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"fig2_ceilings_and_gains.{ext}"), dpi=300)
    plt.close(fig)


def make_fig3():
    """Fig 3: Type-I error audit: realistic null laws by n (left); adversarial vs uninformative proxy at a matched budget (right)."""
    rev = json.load(open(REV))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.55), gridspec_kw={"width_ratios": [1.38, 1.0]})

    ax1.axhspan(0.0, 0.05, color=C_GREEN, alpha=0.08, zorder=0)
    ax1.axhline(0.05, color=C_RED, linestyle="--", linewidth=1.4, zorder=2, label=r"Nominal $\delta = 0.05$")

    # Panel (a): every line is the max over the settings run at that n, on the same seven null laws (sections L, N)
    L = rev["L_ppipp_like_for_like"]["by_n"]
    n_l = [int(k) for k in L]
    sz = rev["I_chan_exact_size_by_n_m5pp"]
    n_ex = [int(k) for k in sz]
    t_chan = [sz[k]["size"] for k in sz]
    t_wald, t_tango = ([max(c[key] for c in L[k]) for k in L] for key in ("wald_exact", "tango_exact"))
    # PPI++ and the same bootstrap-t without the proxy on common random numbers, B = 999 (section N)
    Nn = rev["N_ppipp_crn"]["by_n"]
    t_ppi = [max(c["B999"]["ppipp"] for c in Nn[k]) for k in L]
    t_bt0 = [max(c["B999"]["boot_t_lambda0"] for c in Nn[k]) for k in L]

    ax1.plot(n_l, t_ppi, "-o", color=C_YELLOW, linewidth=2.0, markersize=5.8, label=r"PPI++ boot-$t$ (with proxy)")
    ax1.plot(n_l, t_bt0, ":D", color=C_GRAY, linewidth=1.6, markersize=4.5, label=r"Same boot-$t$, no proxy ($\hat\lambda\equiv 0$)")
    ax1.plot(n_l, t_wald, "-^", color=C_ORANGE, linewidth=1.6, markersize=5.0, label=r"Paired Wald, no proxy (exact)")
    ax1.plot(n_l, t_tango, "-.v", color=C_GREEN, linewidth=1.6, markersize=5.0, label="Tango score, no proxy (exact)")
    ax1.plot(n_ex, t_chan, "--s", color=C_BLUE, linewidth=1.8, markersize=5.0, label=r"Tango-Exact (worst-case $\theta$)")

    for x, y in zip(n_l, t_ppi):
        ax1.annotate(f"{y + 1e-9:.3f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.4, color="#9A6800", fontweight="bold")
    for x, y in zip(n_l, t_bt0):
        if x == 100:
            ax1.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(16, -11), ha="center", fontsize=7.2, color=C_GRAY, fontweight="bold")

    ax1.set_xscale("log")
    ax1.xaxis.set_minor_formatter(NullFormatter())
    ax1.set_xlim(80, 1000)
    ax1.set_xticks([100, 200, 400, 800])
    ax1.set_xticklabels(["100", "200", "400", "800"])
    ax1.set_ylim(0, 0.12)
    ax1.set_xlabel("Labeled pairs")
    ax1.set_ylabel(r"Type-I error at $\Delta = m$")
    ax1.set_title(r"(a) Realistic null laws ($\Delta = m = 5\mathrm{pp}$)")
    ax1.legend(loc="upper right", ncol=1, frameon=True, framealpha=0.94, fontsize=6.8)

    # Panel (b): one matched-budget configuration (section M)
    cfg = dict(m=0.05, theta=0.12, q_min=0.1, budget_pairs=200)
    rows = [r for r in rev["M_asi_adversarial_matched_budget"]["rows"] if all(r[k] == v for k, v in cfg.items())]
    adv = next(r for r in rows if r["mode"] == "adversarial")
    uni = next(r for r in rows if r["mode"] == "uninformative")
    methods_b = ["ASI\nadversarial", "ASI\nuninformative", "Betting\nadversarial", "Tango\nuniform", "Tango-\nExact\nuniform"]
    vals_b = [adv["type1_asi"], uni["type1_asi"], adv["type1_m4b"], adv["tango_asym_uniform"], adv["tango_exact_uniform"]]
    cols_b = [C_RED, C_ORANGE, C_SKY, C_GREEN, C_BLUE]
    xb = np.arange(len(methods_b))

    ax2.axhspan(0.0, 0.05, color=C_GREEN, alpha=0.08, zorder=0)
    ax2.axhline(0.05, color=C_RED, linestyle="--", linewidth=1.4, zorder=2)
    ax2.text(-0.45, 0.112, r"200 expected labeled pairs per method; dashed line: $\delta = 0.05$", fontsize=6.6, color="#444444", ha="left", va="top")

    bars = ax2.bar(xb, vals_b, width=0.56, color=cols_b, edgecolor="black", linewidth=0.6, alpha=0.9)
    for b, v in zip(bars, vals_b):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=(C_RED if v > 0.05 else "#222222"))

    ax2.set_xticks(xb)
    ax2.set_xticklabels(methods_b, fontsize=6.4)
    ax2.set_ylim(0, 0.12)
    ax2.set_ylabel(r"Type-I error at $\Delta = m$")
    ax2.set_title(r"(b) Matched budget, $\theta = 0.12$, $q_{\min} = 0.1$")

    fig.tight_layout(w_pad=2.0)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"fig3_validity_audit.{ext}"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print("Regenerated all 3 polished figures in", FIG_DIR)
