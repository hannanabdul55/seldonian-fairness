"""Generate 3 publication-quality TMLR figures (PDF + 300-DPI PNG previews) from frozen experimental outputs."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")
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

    ns = np.array([300, 1000, 3000, 10000])
    a02 = np.array([5.143, 3.211, 1.984, 1.254])
    a05 = np.array([2.043, 1.289, 0.905, 0.526])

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
    ax1.set_ylabel("Upper-bound width / Uniform CP")
    ax1.set_title("(a) Theorem 1 & KCG Regime Crossover")
    ax1.legend(loc="center right", bbox_to_anchor=(0.99, 0.57), frameon=True, framealpha=0.94, fontsize=7.6)

    # Panel (b): Fresh MC declared-range looseness (weights === 1)
    labels = [r"$\alpha = 1.0$" + "\n" + r"range $[0,1]$", r"$\alpha = 0.5$" + "\n" + r"range $[0,2]$", r"$\alpha = 0.2$" + "\n" + r"range $[0,5]$"]
    vals = [1.504, 1.776, 3.531]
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
    bin_v = [2.19, 1.60, 1.44, 1.37, 1.15]
    cv_v  = [3.06, 1.67, 1.54, 1.49, 1.18]
    s3_v  = [3.98, 2.08, 1.76, 1.57, 1.23]

    x = np.arange(len(groups))
    w = 0.25
    ax1.bar(x - w, bin_v, width=w, color=C_SKY, edgecolor="black", linewidth=0.5, label="Binary variance")
    ax1.bar(x,     cv_v,  width=w, color=C_YELLOW, edgecolor="black", linewidth=0.5, label=r"Control variate $1/(1-\rho^2)$")
    b3 = ax1.bar(x + w, s3_v,  width=w, color=C_BLUE, edgecolor="black", linewidth=0.5, label="Signed 3-stratum (-1,0,+1)")

    ax1.axhline(2.0, color=C_RED, linestyle="--", linewidth=1.1, zorder=3)
    ax1.text(4.42, 2.08, "Pre-flight threshold (2.0×)", fontsize=7.5, color=C_RED, ha="right", va="bottom", fontweight="bold")
    ax1.axhline(1.0, color=C_GRAY, linestyle="-", linewidth=0.9)

    for idx, (b, v) in enumerate(zip(b3, s3_v)):
        y_pos = v + (0.04 if idx == 2 else 0.08)
        ax1.text(b.get_x() + b.get_width() / 2, y_pos, f"{v:.2f}×", ha="center", va="bottom",
                 fontsize=7.4, fontweight="bold", color=C_BLUE,
                 bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.75))

    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=7.8)
    ax1.set_ylim(0, 4.55)
    ax1.set_ylabel("Asymptotic gain over plain pairing")
    ax1.set_title("(a) Prop. 2 Ceilings (Same 300 $D_s$ Pairs)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.5)

    # Panel (b)
    methods = ["Unpaired FM\n(baseline)", "Pair +\nChan-Exact\n(0 proxy)", "ExactSigned3\n(finite-pool,\nWildGuard)"]
    g_5pp = [1.0, 1432 / 586, 1432 / 464]
    g_2pp = [1.0, 8964 / 3452, 8964 / 1882]
    lbl_5 = ["1,432", "586", "464"]
    lbl_2 = ["8,964", "3,452", "1,882"]

    x2 = np.arange(len(methods))
    w2 = 0.35
    m1 = ax2.bar(x2 - w2 / 2, g_5pp, width=w2, color=C_GREEN, edgecolor="black", linewidth=0.5, label=r"$m = 5\mathrm{pp}$")
    m2 = ax2.bar(x2 + w2 / 2, g_2pp, width=w2, color=C_BLUE, edgecolor="black", linewidth=0.5, label=r"$m = 2\mathrm{pp}$")

    for i, (bar, g, n_lbl) in enumerate(zip(m1, g_5pp, lbl_5)):
        dx = -0.05 if i == 0 else 0.0
        ax2.text(bar.get_x() + bar.get_width() / 2 + dx, g + 0.12, f"{g:.2f}×\n({n_lbl})", ha="center", va="bottom", fontsize=6.9, color=C_GREEN, fontweight="bold")
    for i, (bar, g, n_lbl) in enumerate(zip(m2, g_2pp, lbl_2)):
        dx = 0.06 if i == 0 else 0.0
        ax2.text(bar.get_x() + bar.get_width() / 2 + dx, g + 0.12, f"{g:.2f}×\n({n_lbl})", ha="center", va="bottom", fontsize=6.9, color=C_BLUE, fontweight="bold")

    ax2.axhline(1.0, color=C_GRAY, linestyle="-", linewidth=0.9)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(methods, fontsize=8.0)
    ax2.set_ylim(0, 5.7)
    ax2.set_ylabel("Label savings vs. Unpaired FM (labels)")
    ax2.set_title(r"(b) Exact Gate Efficiency ($\Delta=0$, 80% Power)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94)

    fig.tight_layout(w_pad=2.0)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"fig2_ceilings_and_gains.{ext}"), dpi=300)
    plt.close(fig)


def make_fig3():
    """Fig 3: Finite-sample Type-I error audit — Realistic proxy (left) + Adversarial 100%-FN corner (right)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.55), gridspec_kw={"width_ratios": [1.38, 1.0]})

    ax1.axhspan(0.0, 0.05, color=C_GREEN, alpha=0.08, zorder=0)
    ax1.axhline(0.05, color=C_RED, linestyle="--", linewidth=1.4, zorder=2, label=r"Nominal $\delta = 0.05$")

    n_ppi = [100, 200, 400]
    t_ppi = [0.0875, 0.0655, 0.0565]
    n_asi = [170, 350, 700]
    t_asi = [0.105, 0.0792, 0.0674]
    n_ex = [100, 200, 400, 700]
    t_chan = [0.049, 0.049, 0.049, 0.049]
    t_exbb = [0.004, 0.004, 0.004, 0.004]

    ax1.plot(n_asi, t_asi, "-^", color=C_ORANGE, linewidth=2.0, markersize=6.0, label="ASI (normal CI, max)")
    ax1.plot(n_ppi, t_ppi, "-o", color=C_YELLOW, linewidth=2.0, markersize=5.8, label=r"Paired PPI++ boot-$t$ ($B=2\mathrm{k}$)")
    ax1.plot(n_ex, t_chan, "--s", color=C_BLUE, linewidth=1.8, markersize=5.0, label="Pair + Chan-Exact (enum. max)")
    ax1.plot(n_ex, t_exbb, "-D", color=C_GREEN, linewidth=1.8, markersize=4.8, label="ExactLinear-BB v2")

    for x, y in zip(n_asi, t_asi):
        ax1.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.4, color=C_ORANGE, fontweight="bold")
    for x, y in zip(n_ppi, t_ppi):
        dy = 6 if x in (100, 400) else -12
        ax1.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=7.4, color="#9A6800", fontweight="bold")

    ax1.set_xscale("log")
    ax1.xaxis.set_minor_formatter(NullFormatter())
    ax1.set_xlim(80, 900)
    ax1.set_xticks([100, 200, 400, 700])
    ax1.set_xticklabels(["100", "200", "400", "700"])
    ax1.set_ylim(0, 0.155)
    ax1.set_xlabel("Labeled sample size (pairs)")
    ax1.set_ylabel("Empirical Type-I Error")
    ax1.set_title(r"(a) Realistic Proxy Null ($\Delta = m = 5\mathrm{pp}$)")
    ax1.legend(loc="upper right", ncol=1, frameon=True, framealpha=0.94, fontsize=7.2)

    # Panel (b)
    methods_b = [
        "ASI\n(normal CI)",
        "M4b ONS\nBetting",
        "ExactLin-BB\n(finite-pool)",
        "ExactLin-BB\n(superpop)",
    ]
    vals_b = [0.326, 0.042, 0.009, 0.001]
    cols_b = [C_RED, C_SKY, C_BLUE, C_GREEN]
    xb = np.arange(len(methods_b))

    ax2.axhspan(0.0, 0.05, color=C_GREEN, alpha=0.08, zorder=0)
    ax2.axhline(0.05, color=C_RED, linestyle="--", linewidth=1.4, zorder=2)
    ax2.text(3.42, 0.058, r"Nominal $\delta = 0.05$", fontsize=7.6, color=C_RED, ha="right", va="bottom", fontweight="bold")

    bars = ax2.bar(xb, vals_b, width=0.52, color=cols_b, edgecolor="black", linewidth=0.6, alpha=0.9)
    for b, v in zip(bars, vals_b):
        extra = "\n(6.5× δ!)" if v > 0.1 else ""
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}{extra}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=(C_RED if v > 0.05 else "#222222"))

    ax2.set_xticks(xb)
    ax2.set_xticklabels(methods_b, fontsize=7.7)
    ax2.set_ylim(0, 0.40)
    ax2.set_ylabel("Empirical Type-I Error")
    ax2.set_title(r"(b) Adversarial 100%-FN Proxy ($S_0$)")

    fig.tight_layout(w_pad=2.0)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"fig3_validity_audit.{ext}"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print("Regenerated all 3 polished figures in", FIG_DIR)
