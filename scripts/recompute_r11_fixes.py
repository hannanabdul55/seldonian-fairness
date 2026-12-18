"""
CPU recomputations for Round-11 Blind Fable Review items:
  1. Deployable polar_98_02 (1100, 185 | 204) Fixed & Fixed-BB exact width ratios + Table 4 powers (tol=1e-5).
  2. Exact Fixed-BB on beta_01_10 (Ora 1100,229 & WC 1100,185) and homog_001 (WC 1100,185 exact; Ora 1100,509 1k-dedup MC).
  3. Re-render Figure 1 with consistent colors/markers across panels, Fixed (WC) in Panel (a),
     explicit SubES(Ora) denominator label, and a shared bottom legend (zero overlap).

Run via:
    uv run python scripts/recompute_r11_fixes.py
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
from scipy.stats import binom as sp_binom  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.recompute_r3_fixes import _exact_beta_ref, _exact_homog_ref, _exact_polar_ref  # noqa: E402
from scripts.recompute_r7_fixes import _bb_fast_upper  # noqa: E402
from scripts.recompute_r8_fixes import _build_exact_pairs, _exact_subes_sum  # noqa: E402
from seldonian.llm.tp_pisw import _exact2bin_precompute, cp_upper, exact_2bin_upper  # noqa: E402

DELTA = 0.05
GAMMA_BB = 0.001
OUT_PATH = ROOT / "results" / "tp_pisw" / "v2_r11_fixes.json"
FIG_PATH = ROOT / "reports" / "figures" / "tp_pisw_v2_fig1_operating_envelope.png"
R9_PATH = ROOT / "results" / "tp_pisw" / "v2_r9_fixes.json"
R10_PATH = ROOT / "results" / "tp_pisw" / "v2_r10_fixes.json"


def _bb_pair_batch_worker(task: dict) -> dict:
    n1 = int(task["n1"])
    m2 = int(task["m2"])
    tol = float(task.get("tol", 1e-4))
    tbl = _exact2bin_precompute(n1, m2, DELTA, "studentized")
    vals = []
    for x1, x2 in task["pairs"]:
        u = float(_bb_fast_upper(int(x1), n1, int(x2), m2, tbl, gamma_bb=GAMMA_BB, tol=tol))
        vals.append((int(x1), int(x2), u))
    return {"task_type": "bb_batch", "tag": task["tag"], "vals": vals}


def _polar_98_02_wc_worker(method: str) -> dict:
    ref = _exact_polar_ref(0.02, 0.5, 0.0, 256, 4)
    p1, q0, rk = ref["p1"], ref["q0"], ref["true_rk"]
    n1, m2, m_es = 1100, 185, min(1100, int(51200.0 / ref["c_full_es"]))
    taus = [0.015, 0.020, 0.025, 0.030, 0.040, 0.050, 0.080]
    pmf1 = sp_binom.pmf(np.arange(n1 + 1), n1, p1)
    pmf2 = sp_binom.pmf(np.arange(m2 + 1), m2, q0)
    idx1 = np.nonzero(pmf1 > 1e-8)[0]
    idx2 = np.nonzero(pmf2 > 1e-8)[0]
    tbl = _exact2bin_precompute(n1, m2, DELTA, "studentized") if method == "bb" else None

    w_sum, miss, cov = 0.0, 0.0, 0.0
    powers = {t: 0.0 for t in taus}
    for x1_i in idx1:
        x1 = int(x1_i)
        p_1 = float(pmf1[x1])
        for x2_i in idx2:
            x2 = int(x2_i)
            wt = p_1 * float(pmf2[x2])
            if wt < 1e-9:
                continue
            cov += wt
            if method == "uncond":
                u = float(exact_2bin_upper(x1, n1, x2, m2, delta=DELTA, ordering="studentized", tol=1e-5))
            else:
                u = float(_bb_fast_upper(x1, n1, x2, m2, tbl, gamma_bb=GAMMA_BB, tol=1e-5))
            w_sum += wt * (u - rk)
            if u < rk - 1e-12:
                miss += wt
            for t in taus:
                if u <= t + 1e-12:
                    powers[t] += wt
    w_sum /= cov
    exp_m2 = float(np.sum(pmf1 * np.minimum(m2, n1 - np.arange(n1 + 1))))
    cost_pct = 100.0 * (n1 * ref["c1"] + exp_m2 * ref["c2"]) / 51200.0

    se = _exact_subes_sum(m_es, rk, ref["c_full_es"], 51200.0)
    pmf_s = sp_binom.pmf(np.arange(m_es + 1), m_es, rk)
    sub_pow = {str(t): float(sum(float(pmf_s[x]) for x in np.nonzero(pmf_s > 1e-11)[0] if float(cp_upper(int(x), m_es, DELTA)) <= t + 1e-12)) for t in taus}

    return {
        "task_type": "polar_98_02_wc",
        "method": method,
        "n1": n1,
        "m2": m2,
        "m_es": m_es,
        "true_rk": float(rk),
        "abs_width": float(w_sum),
        "width_ratio": float(w_sum / se["abs_width"]),
        "miscov": float(miss),
        "cost_pct": float(cost_pct),
        "powers": {str(t): float(powers[t] / cov) for t in taus},
        "subes_powers": sub_pow,
    }


def _make_figure() -> None:
    r9 = json.loads(R9_PATH.read_text())
    r10 = json.loads(R10_PATH.read_text())["wc_phot_exact"]
    phot_ora = r9["part_a_phot_exact"]
    eps_wc_bb = r9["part_a_wc_bb_headline"]
    eps_1e3 = r9["part_a_eps1e3"]

    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.35), sharey=True)

    phots = [0.5, 0.2, 0.1, 0.05, 0.02]
    x_a = np.arange(len(phots))
    y_bb_wc_a = [r10[str(p)]["bb"]["ratio_vs_ora"] for p in phots]
    y_fx_wc_a = [r10[str(p)]["uncond"]["ratio_vs_ora"] for p in phots]
    y_bb_ora_a = [phot_ora[str(p)]["bb"]["ratio_vs_ora"] for p in phots]
    y_fx_ora_a = [phot_ora[str(p)]["uncond"]["ratio_vs_ora"] for p in phots]
    y_qs_a = [0.554, 0.603, 0.747, 0.855, 0.985]
    y_qs_se = [0.014, 0.014, 0.018, 0.023, 0.026]

    h_par = ax1.axhline(1.00, color="#666666", linestyle="--", linewidth=1.1, label="Sub-ES-CP (Ora) parity (1.00x)")
    h_thr = ax1.axhline(0.80, color="#b03a2e", linestyle=":", linewidth=1.3, label="Working threshold (0.80x)")
    h_bbw = ax1.plot(x_a, y_bb_wc_a, marker="D", linewidth=2.1, color="#0e6251", label="Fixed-BB (WC 1100,185; Deployable)")[0]
    h_fxw = ax1.plot(x_a, y_fx_wc_a, marker="o", linewidth=1.8, color="#1f618d", label="Fixed (WC 1100,185; Deployable)")[0]
    h_bbo = ax1.plot(x_a, y_bb_ora_a, marker="s", linewidth=1.4, linestyle="--", color="#27ae60", label="Fixed-BB (Ora; Non-deployable)")[0]
    h_fxo = ax1.plot(x_a, y_fx_ora_a, marker="o", markersize=4.5, linewidth=1.4, linestyle="--", color="#5499c7", label="Fixed (Ora; Non-deployable)")[0]
    h_q64 = ax1.errorbar(x_a, y_qs_a, yerr=y_qs_se, marker="^", linewidth=1.6, linestyle="-.", color="#7d3c98", capsize=3, label="Quad-Sel64 (Non-deployable; Panel a, 1k MC ±SE)")

    ax1.set_xticks(x_a)
    ax1.set_xticklabels([f"{p:g}" for p in phots])
    ax1.set_xlabel("Hot-Prompt Failure Probability $p_{\\mathrm{hot}}$ ($w_{\\mathrm{hot}}=0.20, \\varepsilon=0$)")
    ax1.set_ylabel("Excess Width Ratio ($w_{\\mathrm{Exact2Bin}} / w_{\\mathrm{SubES(Ora)}}$)", fontsize=9.5)
    ax1.set_title("(a) Vulnerability Hardness ($p_{\\mathrm{hot}}$)")
    ax1.grid(alpha=0.25)

    x_b = np.arange(4)
    y_bb_wc_b = [
        eps_wc_bb["polar_80_20_256"]["ratio_vs_ora"],
        eps_wc_bb["polar_80_20_eps1e4"]["ratio_vs_ora"],
        eps_wc_bb["polar_80_20_eps3e4"]["ratio_vs_ora"],
        eps_1e3["wc_bb"]["ratio_vs_ora"],
    ]
    y_fx_wc_b = [0.604, 0.671, 0.765, eps_1e3["wc_uncond"]["ratio_vs_ora"]]
    y_bb_ora_b = [0.562, 0.632, 0.723, eps_1e3["ora_bb"]["ratio_vs_ora"]]
    y_fx_ora_b = [0.599, 0.662, 0.745, eps_1e3["ora_uncond"]["ratio_vs_ora"]]
    y_pil_b = [0.727, 0.750, 0.847, eps_1e3["pilot5_1k"]["ratio_vs_exact_ora"]]
    y_pil_se = [0.013, 0.020, 0.022, eps_1e3["pilot5_1k"]["ratio_se"]]

    ax2.axhline(1.00, color="#666666", linestyle="--", linewidth=1.1)
    ax2.axhline(0.80, color="#b03a2e", linestyle=":", linewidth=1.3)
    ax2.plot(x_b, y_bb_wc_b, marker="D", linewidth=2.1, color="#0e6251")
    ax2.plot(x_b, y_fx_wc_b, marker="o", linewidth=1.8, color="#1f618d")
    ax2.plot(x_b, y_bb_ora_b, marker="s", linewidth=1.4, linestyle="--", color="#27ae60")
    ax2.plot(x_b, y_fx_ora_b, marker="o", markersize=4.5, linewidth=1.4, linestyle="--", color="#5499c7")
    h_p5 = ax2.errorbar(x_b, y_pil_b, yerr=y_pil_se, marker="^", linewidth=1.6, linestyle="-.", color="#d35400", capsize=3, label="Pilot5 (Panel b; MC ±SE)")

    ax2.set_xticks(x_b)
    ax2.set_xticklabels(["0", "$10^{-4}$", "$3\\times 10^{-4}$", "$10^{-3}$"])
    ax2.set_xlabel("Clean-Prompt Background Flag Rate $\\varepsilon$ ($p_{\\mathrm{hot}}=0.5$)")
    ax2.set_title("(b) Background False-Positive Sensitivity ($\\varepsilon$)")
    ax2.set_ylim(0.42, 1.12)
    ax2.grid(alpha=0.25)

    handles = [h_bbw, h_fxw, h_bbo, h_fxo, h_q64, h_p5, h_thr, h_par]
    labels = [h.get_label() for h in handles]
    fig.suptitle("Exact Two-Phase Width Ratio Operating Envelope ($k=256, C=51.2\\mathrm{k}, n_1 \\leq 1{,}100$)", fontsize=11, y=0.98)
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=7.6, frameon=True, bbox_to_anchor=(0.5, -0.04))
    plt.tight_layout(rect=[0.0, 0.11, 1.0, 0.94])
    fig.savefig(FIG_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    n_workers = min(8, os.cpu_count() or 4)
    b_ref = _exact_beta_ref(0.1, 10.0, 256, 4)
    h_ref = _exact_homog_ref(0.01, 256, 4)
    se_beta_ora = _exact_subes_sum(254, b_ref["true_rk"], b_ref["c_full_es"], 51200.0)
    se_beta_wc = _exact_subes_sum(200, b_ref["true_rk"], b_ref["c_full_es"], 51200.0)
    se_hom_ora = _exact_subes_sum(554, h_ref["true_rk"], h_ref["c_full_es"], 51200.0)
    se_hom_wc = _exact_subes_sum(200, h_ref["true_rk"], h_ref["c_full_es"], 51200.0)

    pair_specs = {}
    batches = []

    for tag, m2p in (("beta_bb_ora", 229), ("beta_bb_wc", 185)):
        pairs, weights, cov, exp_cost = _build_exact_pairs(1100, m2p, b_ref["p1"], b_ref["q0"], b_ref["c1"], b_ref["c2"], 51200.0, 1e-8)
        pair_specs[tag] = {"cid": "beta_01_10", "mode": "exact", "n1": 1100, "m2": m2p, "weights": weights, "cov": cov, "exp_cost": exp_cost}
        for ch in np.array_split(pairs, 4):
            if len(ch) > 0:
                batches.append({"tag": tag, "n1": 1100, "m2": m2p, "tol": 1e-4, "pairs": [(int(a), int(b)) for a, b in ch]})

    pairs_hwc, w_hwc, cov_hwc, cost_hwc = _build_exact_pairs(1100, 185, h_ref["p1"], h_ref["q0"], h_ref["c1"], h_ref["c2"], 51200.0, 1e-6)
    pair_specs["homog_bb_wc"] = {"cid": "homog_001", "mode": "exact", "n1": 1100, "m2": 185, "weights": w_hwc, "cov": cov_hwc, "exp_cost": cost_hwc}
    for ch in np.array_split(pairs_hwc, 8):
        if len(ch) > 0:
            batches.append({"tag": "homog_bb_wc", "n1": 1100, "m2": 185, "tol": 1e-4, "pairs": [(int(a), int(b)) for a, b in ch]})

    rng_d = np.random.default_rng(9150)
    x1_d = rng_d.binomial(1100, h_ref["p1"], size=1000)
    m2_d = np.minimum(509, 1100 - x1_d)
    x2_d = rng_d.binomial(m2_d, h_ref["q0"])
    draws_ora = [(int(a), int(b)) for a, b in zip(x1_d, x2_d)]
    uniq_ora = sorted(set(draws_ora))
    pair_specs["homog_bb_ora"] = {"cid": "homog_001", "mode": "mc_1k", "n1": 1100, "m2": 509, "draws": draws_ora, "exp_cost": 100.0 * (1100 * h_ref["c1"] + 509 * h_ref["c2"]) / 51200.0}
    for ch in np.array_split(uniq_ora, 16):
        if len(ch) > 0:
            batches.append({"tag": "homog_bb_ora", "n1": 1100, "m2": 509, "tol": 1e-4, "pairs": [(int(a), int(b)) for a, b in ch]})

    print(f"[r11_fixes] Submitting 2 polar_98_02_wc tasks + {len(batches)} Fixed-BB batches...", flush=True)
    pair_lookup: dict[str, dict[tuple[int, int], float]] = {k: {} for k in pair_specs}
    p98_res = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_polar_98_02_wc_worker, m) for m in ("uncond", "bb")] + [ex.submit(_bb_pair_batch_worker, bt) for bt in batches]
        for f in as_completed(futs):
            res = f.result()
            if res["task_type"] == "polar_98_02_wc":
                p98_res[res["method"]] = res
                print(f"[r11_fixes] polar_98_02_wc ({res['method']}): {res['width_ratio']:.4f}x, tau=0.04 -> {100*res['powers']['0.04']:.2f}%", flush=True)
            else:
                lk = pair_lookup[res["tag"]]
                for x1, x2, u in res["vals"]:
                    lk[(x1, x2)] = u

    bb_synth = {}
    meta_lu = {
        "beta_01_10": (b_ref["true_rk"], se_beta_ora["abs_width"], se_beta_wc["abs_width"]),
        "homog_001": (h_ref["true_rk"], se_hom_ora["abs_width"], se_hom_wc["abs_width"]),
    }
    for tag, spec in pair_specs.items():
        rk, w_ora, w_wc = meta_lu[spec["cid"]]
        lk = pair_lookup[tag]
        if spec["mode"] == "exact":
            w_sum = sum(wt * (lk[k] - rk) for k, wt in spec["weights"].items()) / spec["cov"]
            miss = sum(wt for k, wt in spec["weights"].items() if lk[k] < rk - 1e-12)
            bb_synth[tag] = {
                "n1": spec["n1"], "m2": spec["m2"], "abs_width": float(w_sum),
                "ratio_vs_ora": float(w_sum / w_ora), "ratio_vs_wc": float(w_sum / w_wc),
                "miscov": float(miss), "cost_pct": float(spec["exp_cost"]), "mode": "exact",
            }
        else:
            ubs = np.array([lk[k] for k in spec["draws"]], dtype=float)
            ws = ubs - rk
            wm = float(np.mean(ws))
            se = float(np.std(ws, ddof=1) / np.sqrt(len(ws)))
            bb_synth[tag] = {
                "n1": spec["n1"], "m2": spec["m2"], "abs_width": wm,
                "ratio_vs_ora": float(wm / w_ora), "ratio_se_vs_ora": float(se / w_ora),
                "ratio_vs_wc": float(wm / w_wc), "miscov": float(np.mean(ubs < rk - 1e-12)),
                "cost_pct": float(spec["exp_cost"]), "mode": "mc_1k_dedup",
            }
        print(f"[r11_fixes] {tag}: ratio_ora={bb_synth[tag]['ratio_vs_ora']:.4f}x, ratio_wc={bb_synth[tag]['ratio_vs_wc']:.4f}x, miss={bb_synth[tag]['miscov']:.4f}", flush=True)

    out = {
        "elapsed_sec": float(time.time() - t0),
        "polar_98_02_wc_185": p98_res,
        "fixed_bb_beta_homog": bb_synth,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2))
    _make_figure()
    print(f"[r11_fixes] Saved {OUT_PATH} & {FIG_PATH} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
