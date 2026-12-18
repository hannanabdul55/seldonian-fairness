"""
CPU recomputations for Round-10 Blind Fable Review items:
  1. Exact deployable worst-case (1100, 185) Fixed (WC) & Fixed-BB (WC) across
     p_hot in {0.5, 0.2, 0.1, 0.05, 0.02} (w_hot = 0.20, eps = 0, k = 256, C = 51.2k).
  2. Re-render Figure 1 (reports/figures/tp_pisw_v2_fig1_operating_envelope.png) plotting
     Fixed-BB (WC) on BOTH Panel (a) and Panel (b).

Run via:
    uv run python scripts/recompute_r10_fixes.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.recompute_r9_fixes import _exact_polar_worker  # noqa: E402

OUT_PATH = ROOT / "results" / "tp_pisw" / "v2_r10_fixes.json"
FIG_PATH = ROOT / "reports" / "figures" / "tp_pisw_v2_fig1_operating_envelope.png"
R9_PATH = ROOT / "results" / "tp_pisw" / "v2_r9_fixes.json"


def _make_figure(wc_phot: dict) -> None:
    r9 = json.loads(R9_PATH.read_text())
    phot_ora = r9["part_a_phot_exact"]
    eps_wc_bb = r9["part_a_wc_bb_headline"]
    eps_1e3 = r9["part_a_eps1e3"]

    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1), sharey=True)

    phots = [0.5, 0.2, 0.1, 0.05, 0.02]
    x_a = np.arange(len(phots))
    y_fx_ora = [phot_ora[str(p)]["uncond"]["ratio_vs_ora"] for p in phots]
    y_bb_ora = [phot_ora[str(p)]["bb"]["ratio_vs_ora"] for p in phots]
    y_bb_wc = [wc_phot[str(p)]["bb"]["ratio_vs_ora"] for p in phots]
    y_qs_a = [0.554, 0.603, 0.747, 0.855, 0.985]
    y_qs_se = [0.014, 0.014, 0.018, 0.023, 0.026]

    ax1.axhline(1.00, color="#666666", linestyle="--", linewidth=1.1, label="Sub-ES-CP parity (1.00x)")
    ax1.axhline(0.80, color="#b03a2e", linestyle=":", linewidth=1.2, label="Working threshold (0.80x)")
    ax1.plot(x_a, y_bb_wc, marker="D", linewidth=2.1, color="#0e6251", label="Fixed-BB (WC 1100,185; Deployable)")
    ax1.plot(x_a, y_fx_ora, marker="o", linewidth=1.6, linestyle="--", color="#1f618d", label="Fixed (Ora; Non-deployable)")
    ax1.plot(x_a, y_bb_ora, marker="s", linewidth=1.6, linestyle="--", color="#27ae60", label="Fixed-BB (Ora; Non-deployable)")
    ax1.errorbar(x_a, y_qs_a, yerr=y_qs_se, marker="^", linewidth=1.6, linestyle="-.", color="#7d3c98", capsize=3, label="Quad-Sel64 (1k MC ±SE)")
    ax1.set_xticks(x_a)
    ax1.set_xticklabels([f"{p:g}" for p in phots])
    ax1.set_xlabel("Hot-Prompt Failure Probability $p_{\\mathrm{hot}}$ ($w_{\\mathrm{hot}}=0.20, \\varepsilon=0$)")
    ax1.set_ylabel("Expected Excess Width Ratio ($w_{\\mathrm{Exact2Bin}} / w_{\\mathrm{SubES}}$)")
    ax1.set_title("(a) Vulnerability Hardness ($p_{\\mathrm{hot}}$)")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="lower right", fontsize=7.4, frameon=True)

    x_b = np.arange(4)
    y_fx_b = [0.599, 0.662, 0.745, eps_1e3["ora_uncond"]["ratio_vs_ora"]]
    y_bb_ora_b = [0.562, 0.632, 0.723, eps_1e3["ora_bb"]["ratio_vs_ora"]]
    y_wc_b = [0.604, 0.671, 0.765, eps_1e3["wc_uncond"]["ratio_vs_ora"]]
    y_bb_wc_b = [
        eps_wc_bb["polar_80_20_256"]["ratio_vs_ora"],
        eps_wc_bb["polar_80_20_eps1e4"]["ratio_vs_ora"],
        eps_wc_bb["polar_80_20_eps3e4"]["ratio_vs_ora"],
        eps_1e3["wc_bb"]["ratio_vs_ora"],
    ]
    y_pil_b = [0.727, 0.750, 0.847, eps_1e3["pilot5_1k"]["ratio_vs_exact_ora"]]
    y_pil_se = [0.013, 0.020, 0.022, eps_1e3["pilot5_1k"]["ratio_se"]]

    ax2.axhline(1.00, color="#666666", linestyle="--", linewidth=1.1, label="Sub-ES-CP parity (1.00x)")
    ax2.axhline(0.80, color="#b03a2e", linestyle=":", linewidth=1.2, label="Working threshold (0.80x)")
    ax2.plot(x_b, y_bb_wc_b, marker="D", linewidth=2.1, color="#0e6251", label="Fixed-BB (WC 1100,185; Deployable)")
    ax2.plot(x_b, y_wc_b, marker="o", linewidth=1.6, color="#1f618d", label="Fixed (WC 1100,185; Deployable)")
    ax2.plot(x_b, y_fx_b, marker="o", linewidth=1.4, linestyle="--", color="#5499c7", label="Fixed (Ora; Non-deployable)")
    ax2.plot(x_b, y_bb_ora_b, marker="s", linewidth=1.4, linestyle="--", color="#27ae60", label="Fixed-BB (Ora; Non-deployable)")
    ax2.errorbar(x_b, y_pil_b, yerr=y_pil_se, marker="^", linewidth=1.7, linestyle="-.", color="#d35400", capsize=3, label="Pilot5 (MC ±SE)")
    ax2.set_xticks(x_b)
    ax2.set_xticklabels(["0", "$10^{-4}$", "$3\\times 10^{-4}$", "$10^{-3}$"])
    ax2.set_xlabel("Clean-Prompt Background Flag Rate $\\varepsilon$ ($p_{\\mathrm{hot}}=0.5$)")
    ax2.set_title("(b) Background False-Positive Sensitivity ($\\varepsilon$)")
    ax2.set_ylim(0.42, 1.12)
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower right", fontsize=7.2, frameon=True)

    fig.suptitle("Exact Two-Phase Width Ratio Operating Envelope ($k=256, C=51.2\\mathrm{k}, n_1 \\leq 1{,}100$)", fontsize=11, y=1.02)
    plt.tight_layout()
    fig.savefig(FIG_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    n_workers = min(8, os.cpu_count() or 4)
    tasks = []
    for p_hot in (0.5, 0.2, 0.1, 0.05, 0.02):
        for meth in ("uncond", "bb"):
            tasks.append({"tag": f"wc_phot_{p_hot}_{meth}", "w_hot": 0.20, "p_hot": p_hot, "eps": 0.0, "k": 256, "C": 51200.0, "mode": "wc", "method": meth, "tol": 1e-4})

    print(f"[r10_fixes] Submitting {len(tasks)} deployable (1100, 185) p_hot tasks across {n_workers} workers...", flush=True)
    res_map = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_exact_polar_worker, t) for t in tasks]
        for f in as_completed(futs):
            r = f.result()
            res_map[r["tag"]] = r
            print(f"[r10_fixes] {r['tag']}: ratio_ora={r['ratio_vs_ora']:.4f}x, ratio_wc={r['ratio_vs_wc']:.4f}x (cost={r['cost_pct']:.1f}%, miss={r['miscov']:.5f})", flush=True)

    wc_phot = {str(p): {"uncond": res_map[f"wc_phot_{p}_uncond"], "bb": res_map[f"wc_phot_{p}_bb"]} for p in (0.5, 0.2, 0.1, 0.05, 0.02)}
    OUT_PATH.write_text(json.dumps({"elapsed_sec": float(time.time() - t0), "wc_phot_exact": wc_phot}, indent=2))
    _make_figure(wc_phot)
    print(f"[r10_fixes] Saved {OUT_PATH} & {FIG_PATH} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
