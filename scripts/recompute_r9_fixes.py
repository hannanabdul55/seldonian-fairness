"""
CPU recomputations for Round-9 Blind Fable Review items:
  Part A: Exact binomial sums (Exact2Bin S_stud & Berger-Boos gamma=1e-3) for:
          - p_hot sweep (0.5, 0.2, 0.1, 0.05, 0.02) at k=256, w_hot=0.20, eps=0
          - eps = 1e-3 (polar_80_20, k=256, C=51.2k): exact Ora/WC (Uncond & BB) + 1k Pilot5
          - Deployable worst-case Berger-Boos (Fixed-BB WC) across all 6 polarized/eps cells
  Part B: Exact Table 4 power curves (polar_98_02, 99_01, 995_005) at tol=1e-5 for BOTH
          Exact2Bin(S_stud) and Berger-Boos (gamma=1e-3), plus Proposition 2 zero-hit verification.
  Part C: Render clean 300-DPI Figure 1 (reports/figures/tp_pisw_v2_fig1_operating_envelope.png).

Run via:
    uv run python scripts/recompute_r9_fixes.py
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

from scripts.exp_tp_pisw_v2_cpu_gate_v2 import G1_GRID_64, _draw_first_hit, _sample_mixture  # noqa: E402
from scripts.recompute_r2_fixes import _run_pilot_seq  # noqa: E402
from scripts.recompute_r3_fixes import _exact_polar_ref  # noqa: E402
from scripts.recompute_r7_fixes import _bb_fast_upper  # noqa: E402
from seldonian.llm.tp_pisw import (  # noqa: E402
    _exact2bin_precompute,
    cp_upper,
    exact_2bin_upper,
    fixed_no_pilot_design,
    select_two_phase_design,
)

DELTA = 0.05
GAMMA_BB = 0.001
OUT_PATH = ROOT / "results" / "tp_pisw" / "v2_r9_fixes.json"
FIG_PATH = ROOT / "reports" / "figures" / "tp_pisw_v2_fig1_operating_envelope.png"


def _subes_exact(m_es: int, true_rk: float, c_full_es: float, c_tot: float) -> dict:
    pmf = sp_binom.pmf(np.arange(m_es + 1), m_es, true_rk)
    idx = np.nonzero(pmf > 1e-11)[0]
    w, miss = 0.0, 0.0
    for xi in idx:
        x = int(xi)
        p = float(pmf[x])
        u = float(cp_upper(x, m_es, DELTA))
        w += p * (u - true_rk)
        if u < true_rk - 1e-12:
            miss += p
    return {"m_es": m_es, "abs_width": float(w), "miscov": float(miss), "cost_pct": float(100.0 * m_es * c_full_es / c_tot)}


def _exact_polar_worker(task: dict) -> dict:
    w_hot = float(task["w_hot"])
    p_hot = float(task["p_hot"])
    eps = float(task["eps"])
    k = int(task["k"])
    c_tot = float(task["C"])
    tol = float(task.get("tol", 1e-4))
    mode = task["mode"]  # "ora" or "wc"
    method = task["method"]  # "uncond" or "bb"

    ref = _exact_polar_ref(w_hot, p_hot, eps, k, 4)
    p1, q0, true_rk = ref["p1"], ref["q0"], ref["true_rk"]
    m_es_ora = min(1100, int(c_tot / ref["c_full_es"]))
    m_es_wc = min(1100, int(c_tot / float(k)))

    if mode == "ora":
        des = fixed_no_pilot_design(c_tot, ref["c1"], ref["c2"], G1=4, frac1=0.25, n1_max=1100)
        n1, m2 = int(des["n1"]), int(des["m2_plan"])
    else:
        n1 = 1100
        m2 = 185 if k == 256 else 54

    se_ora = _subes_exact(m_es_ora, true_rk, ref["c_full_es"], c_tot)
    se_wc = _subes_exact(m_es_wc, true_rk, ref["c_full_es"], c_tot)

    pmf1 = sp_binom.pmf(np.arange(n1 + 1), n1, p1)
    pmf2 = sp_binom.pmf(np.arange(m2 + 1), m2, q0)
    idx1 = np.nonzero(pmf1 > 1e-8)[0]
    idx2 = np.nonzero(pmf2 > 1e-8)[0]
    tbl = _exact2bin_precompute(n1, m2, DELTA, "studentized") if method == "bb" else None

    w_sum, miss, cov = 0.0, 0.0, 0.0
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
                u = float(exact_2bin_upper(x1, n1, x2, m2, delta=DELTA, ordering="studentized", tol=tol))
            else:
                u = float(_bb_fast_upper(x1, n1, x2, m2, tbl, gamma_bb=GAMMA_BB, tol=tol))
            w_sum += wt * (u - true_rk)
            if u < true_rk - 1e-12:
                miss += wt
    w_sum /= cov
    exp_m2 = float(np.sum(pmf1 * np.minimum(m2, n1 - np.arange(n1 + 1))))
    cost_pct = 100.0 * (n1 * ref["c1"] + exp_m2 * ref["c2"]) / c_tot
    return {
        "task_type": "exact_polar",
        "tag": task["tag"],
        "p_hot": p_hot,
        "eps": eps,
        "k": k,
        "mode": mode,
        "method": method,
        "n1": n1,
        "m2": m2,
        "m_es_ora": m_es_ora,
        "m_es_wc": m_es_wc,
        "true_rk": float(true_rk),
        "m2_q0": float(m2 * q0),
        "abs_width": float(w_sum),
        "ratio_vs_ora": float(w_sum / se_ora["abs_width"]),
        "ratio_vs_wc": float(w_sum / se_wc["abs_width"]),
        "miscov": float(miss),
        "cost_pct": float(cost_pct),
        "subes_ora": se_ora,
        "subes_wc": se_wc,
    }


def _pilot5_eps1e3_shard(args: tuple) -> dict:
    n_trials, seed = args
    spec = {"kind": "polar", "w_hot": 0.20, "p_hot": 0.5, "eps": 1e-3}
    k, c_tot, n1_max = 256, 51200.0, 1100
    rng = np.random.default_rng(seed)
    cache: dict[tuple[int, int, int, int], float] = {}
    ubs, costs, g0 = [], [], 0
    for _ in range(n_trials):
        p1_p, q0_p, c1_p, c2_p, c_pil = _run_pilot_seq(spec, k, 0.05 * c_tot, rng, G1_GRID_64)
        c_ev = max(c_tot - c_pil, 1.0)
        des = select_two_phase_design(
            p1_p, q0_p, c1_p, c2_p, c_ev, n1_max=n1_max, delta=DELTA,
            candidate_G1=G1_GRID_64, shortlist_k=6, n_mc=3, tol=3e-4,
        )
        if int(des["G1"]) == 0:
            g0 += 1
            pil_es = c1_p[4] + (1.0 - p1_p[4]) * c2_p[4]
            me = min(n1_max, max(1, int(c_ev / max(pil_es, 1e-6))))
            tp = _draw_first_hit(_sample_mixture(spec, me, rng), k, rng)
            ubs.append(float(cp_upper(int(np.sum(tp <= k)), me, DELTA)))
            costs.append(c_pil + float(np.sum(np.minimum(tp, k))))
        else:
            g1p, n1p, m2p = int(des["G1"]), int(des["n1"]), int(des["m2_plan"])
            tp = _draw_first_hit(_sample_mixture(spec, n1p, rng), k, rng)
            x1p = int(np.sum(tp <= g1p))
            cp1p = float(np.sum(np.minimum(tp, g1p)))
            m2op = min(m2p, n1p - x1p)
            if m2op > 0:
                cip = np.nonzero(tp > g1p)[0][:m2op]
                x2p = int(np.sum(tp[cip] <= k))
                cp2p = float(np.sum(np.minimum(tp[cip], k) - g1p))
            else:
                x2p, cp2p = 0, 0.0
            key = (x1p, n1p, x2p, m2p)
            if key not in cache:
                cache[key] = float(exact_2bin_upper(x1p, n1p, x2p, m2p, delta=DELTA, ordering="studentized", tol=1e-4))
            ubs.append(cache[key])
            costs.append(c_pil + cp1p + cp2p)
    return {"task_type": "pilot5_eps", "ubs": ubs, "costs": costs, "g0": g0}


def _table4_tol1e5_worker(task: dict) -> dict:
    w_hot = float(task["w_hot"])
    method = task["method"]  # "uncond" or "bb"
    taus = [0.015, 0.020, 0.025, 0.030, 0.040, 0.050, 0.080]
    ref = _exact_polar_ref(w_hot, 0.5, 0.0, 256, 4)
    p1, q0, rk = ref["p1"], ref["q0"], ref["true_rk"]
    des = fixed_no_pilot_design(51200.0, ref["c1"], ref["c2"], G1=4, frac1=0.25, n1_max=1100)
    n1, m2 = int(des["n1"]), int(des["m2_plan"])
    m_es = min(1100, int(51200.0 / ref["c_full_es"]))

    pmf1 = sp_binom.pmf(np.arange(n1 + 1), n1, p1)
    pmf2 = sp_binom.pmf(np.arange(m2 + 1), m2, q0)
    idx1 = np.nonzero(pmf1 > 1e-8)[0]
    idx2 = np.nonzero(pmf2 > 1e-8)[0]
    tbl = _exact2bin_precompute(n1, m2, DELTA, "studentized") if method == "bb" else None

    w_sum, cov = 0.0, 0.0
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
            for t in taus:
                if u <= t + 1e-12:
                    powers[t] += wt
    w_sum /= cov
    se = _subes_exact(m_es, rk, ref["c_full_es"], 51200.0)
    sub_pow = {}
    pmf_s = sp_binom.pmf(np.arange(m_es + 1), m_es, rk)
    for t in taus:
        sub_pow[t] = float(sum(float(pmf_s[x]) for x in np.nonzero(pmf_s > 1e-11)[0] if float(cp_upper(int(x), m_es, DELTA)) <= t + 1e-12))

    return {
        "task_type": "table4",
        "cid": task["cid"],
        "method": method,
        "true_rk": float(rk),
        "n1": n1,
        "m2": m2,
        "m_es": m_es,
        "abs_width": float(w_sum),
        "width_ratio": float(w_sum / se["abs_width"]),
        "powers": {str(t): float(powers[t] / cov) for t in taus},
        "subes_powers": {str(t): float(sub_pow[t]) for t in taus},
    }


def _make_figure(phot_rows: dict, eps_rows: dict) -> None:
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)

    # Panel (a): p_hot sweep (exact Fixed, exact Fixed-BB, MC Quad-Sel64 from Table A2)
    phots = [0.5, 0.2, 0.1, 0.05, 0.02]
    x_a = np.arange(len(phots))
    y_fx_a = [phot_rows[str(p)]["uncond"]["ratio_vs_ora"] for p in phots]
    y_bb_a = [phot_rows[str(p)]["bb"]["ratio_vs_ora"] for p in phots]
    y_qs_a = [0.554, 0.603, 0.747, 0.855, 0.985]  # Table A2 Quad-Sel64 [1k MC]
    y_qs_se = [0.014, 0.014, 0.018, 0.023, 0.026]

    ax1.axhline(1.00, color="#666666", linestyle="--", linewidth=1.1, label="Sub-ES-CP parity (1.00x)")
    ax1.axhline(0.80, color="#b03a2e", linestyle=":", linewidth=1.2, label="Practical gate (0.80x)")
    ax1.plot(x_a, y_fx_a, marker="o", linewidth=2.0, color="#1f618d", label="Fixed G1=4 (Exact Uncond)")
    ax1.plot(x_a, y_bb_a, marker="s", linewidth=2.0, color="#117864", label="Fixed-BB G1=4 (Exact Berger-Boos)")
    ax1.errorbar(x_a, y_qs_a, yerr=y_qs_se, marker="^", linewidth=1.6, linestyle="-.", color="#7d3c98", capsize=3, label="Quad-Sel64 (1k MC ±SE)")
    ax1.set_xticks(x_a)
    ax1.set_xticklabels([f"{p:g}" for p in phots])
    ax1.set_xlabel("Hot-Prompt Failure Probability $p_{\\mathrm{hot}}$ ($w_{\\mathrm{hot}}=0.20, \\varepsilon=0$)")
    ax1.set_ylabel("Expected Excess Width Ratio ($w_{\\mathrm{Exact2Bin}} / w_{\\mathrm{SubES}}$)")
    ax1.set_title("(a) Vulnerability Hardness ($p_{\\mathrm{hot}}$)")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="lower right", fontsize=7.8, frameon=True)

    # Panel (b): eps sweep (exact Fixed Ora, exact Fixed-BB Ora, exact Fixed WC, MC Pilot5)
    epss = ["0", "1e-4", "3e-4", "1e-3"]
    x_b = np.arange(len(epss))
    y_fx_b = [eps_rows[e]["ora_uncond"] for e in epss]
    y_bb_b = [eps_rows[e]["ora_bb"] for e in epss]
    y_wc_b = [eps_rows[e]["wc_uncond"] for e in epss]
    y_pil_b = [eps_rows[e]["pilot5"] for e in epss]
    y_pil_se = [eps_rows[e]["pilot5_se"] for e in epss]

    ax2.axhline(1.00, color="#666666", linestyle="--", linewidth=1.1, label="Sub-ES-CP parity (1.00x)")
    ax2.axhline(0.80, color="#b03a2e", linestyle=":", linewidth=1.2, label="Practical gate (0.80x)")
    ax2.plot(x_b, y_fx_b, marker="o", linewidth=2.0, color="#1f618d", label="Fixed (Ora, Exact Uncond)")
    ax2.plot(x_b, y_wc_b, marker="D", linewidth=1.5, linestyle="--", color="#2980b9", label="Fixed (WC 1100,185 vs Ora)")
    ax2.plot(x_b, y_bb_b, marker="s", linewidth=2.0, color="#117864", label="Fixed-BB (Ora, Exact Berger-Boos)")
    ax2.errorbar(x_b, y_pil_b, yerr=y_pil_se, marker="^", linewidth=1.7, linestyle="-.", color="#d35400", capsize=3, label="Pilot5 (MC ±SE)")
    ax2.set_xticks(x_b)
    ax2.set_xticklabels(["0", "$10^{-4}$", "$3\\times 10^{-4}$", "$10^{-3}$"])
    ax2.set_xlabel("Clean-Prompt Background Flag Rate $\\varepsilon$ ($p_{\\mathrm{hot}}=0.5$)")
    ax2.set_title("(b) Background False-Positive Sensitivity ($\\varepsilon$)")
    ax2.set_ylim(0.42, 1.08)
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower right", fontsize=7.8, frameon=True)

    fig.suptitle("Exact Two-Phase Width Ratio Operating Envelope ($k=256, C=51.2\\mathrm{k}, n_1 \\leq 1{,}100$)", fontsize=11, y=1.02)
    plt.tight_layout()
    fig.savefig(FIG_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    n_workers = min(8, os.cpu_count() or 4)
    tasks = []

    # 1. p_hot sweep (exact Uncond & BB at ora)
    for p_hot in (0.5, 0.2, 0.1, 0.05, 0.02):
        for meth in ("uncond", "bb"):
            tasks.append({"tag": f"phot_{p_hot}_{meth}", "w_hot": 0.20, "p_hot": p_hot, "eps": 0.0, "k": 256, "C": 51200.0, "mode": "ora", "method": meth, "tol": 1e-4})

    # 2. eps = 1e-3 (ora & wc, Uncond & BB) + Fixed-BB WC across 6 headline polarized/eps cells
    for meth in ("uncond", "bb"):
        for mode in ("ora", "wc"):
            tasks.append({"tag": f"eps1e3_{mode}_{meth}", "w_hot": 0.20, "p_hot": 0.5, "eps": 1e-3, "k": 256, "C": 51200.0, "mode": mode, "method": meth, "tol": 1e-4})

    wc_bb_cells = [
        ("polar_80_20_256", 0.20, 0.0, 256, 51200.0),
        ("polar_70_30_256", 0.30, 0.0, 256, 51200.0),
        ("polar_95_05_256", 0.05, 0.0, 256, 51200.0),
        ("polar_80_20_1024", 0.20, 0.0, 1024, 60000.0),
        ("polar_80_20_eps1e4", 0.20, 1e-4, 256, 51200.0),
        ("polar_80_20_eps3e4", 0.20, 3e-4, 256, 51200.0),
    ]
    for cid, w_hot, eps, k, C in wc_bb_cells:
        tasks.append({"tag": f"wc_bb_{cid}", "w_hot": w_hot, "p_hot": 0.5, "eps": eps, "k": k, "C": C, "mode": "wc", "method": "bb", "tol": 1e-4})

    # 3. Table 4 at tol=1e-5 (Uncond & BB)
    t4_tasks = []
    for cid, w_hot in (("polar_98_02", 0.02), ("polar_99_01", 0.01), ("polar_995_005", 0.005)):
        for meth in ("uncond", "bb"):
            t4_tasks.append({"cid": cid, "w_hot": w_hot, "method": meth})

    pilot_shards = [(250, 9600 + i) for i in range(4)]

    print(f"[r9_fixes] Submitting {len(tasks)} exact polar tasks, {len(t4_tasks)} Table-4 tol=1e-5 tasks, {len(pilot_shards)} Pilot5(eps=1e-3) shards...", flush=True)
    exact_res, t4_res, pil_res = {}, [], []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = (
            [ex.submit(_exact_polar_worker, t) for t in tasks]
            + [ex.submit(_table4_tol1e5_worker, t) for t in t4_tasks]
            + [ex.submit(_pilot5_eps1e3_shard, sh) for sh in pilot_shards]
        )
        for f in as_completed(futs):
            res = f.result()
            tt = res["task_type"]
            if tt == "exact_polar":
                exact_res[res["tag"]] = res
                print(f"[r9_fixes] Exact {res['tag']}: {res['ratio_vs_ora']:.4f}x vs Ora (cost={res['cost_pct']:.1f}%, miss={res['miscov']:.5f})", flush=True)
            elif tt == "table4":
                t4_res.append(res)
                print(f"[r9_fixes] Table4 {res['cid']} ({res['method']}, tol=1e-5): ratio={res['width_ratio']:.4f}x, tau=0.030 -> {100*res['powers']['0.03']:.2f}%", flush=True)
            else:
                pil_res.append(res)

    # Zero-hit verification (Proposition 2)
    zero_hit_check = {}
    for m2 in (185, 186):
        tbl = _exact2bin_precompute(1100, m2, DELTA, "studentized")
        u_uncond = float(exact_2bin_upper(0, 1100, 0, m2, delta=DELTA, ordering="studentized", tol=1e-6))
        u_bb = float(_bb_fast_upper(0, 1100, 0, m2, tbl, gamma_bb=GAMMA_BB, tol=1e-6))
        zero_hit_check[str(m2)] = {
            "u_uncond_tol1e6": u_uncond,
            "analytic_uncond": float(1.0 - DELTA ** (1.0 / m2)),
            "u_bb_tol1e6": u_bb,
            "analytic_bb": float(1.0 - (DELTA - GAMMA_BB) ** (1.0 / m2)),
        }

    # Pilot5 eps=1e-3 summary
    ref_e3 = _exact_polar_ref(0.20, 0.5, 1e-3, 256, 4)
    m_es_e3 = min(1100, int(51200.0 / ref_e3["c_full_es"]))
    se_e3 = _subes_exact(m_es_e3, ref_e3["true_rk"], ref_e3["c_full_es"], 51200.0)
    ubs_p5 = np.concatenate([r["ubs"] for r in pil_res])
    ws_p5 = ubs_p5 - ref_e3["true_rk"]
    pilot5_e3 = {
        "n_trials": len(ubs_p5),
        "ratio_vs_exact_ora": float(np.mean(ws_p5) / se_e3["abs_width"]),
        "ratio_se": float((np.std(ws_p5, ddof=1) / np.sqrt(len(ws_p5))) / se_e3["abs_width"]),
        "miscov": float(np.mean(ubs_p5 < ref_e3["true_rk"] - 1e-12)),
        "g0_rate": float(sum(r["g0"] for r in pil_res) / len(ubs_p5)),
        "mean_cost_pct": float(100.0 * np.mean(np.concatenate([r["costs"] for r in pil_res])) / 51200.0),
    }

    phot_summary = {str(p): {"uncond": exact_res[f"phot_{p}_uncond"], "bb": exact_res[f"phot_{p}_bb"]} for p in (0.5, 0.2, 0.1, 0.05, 0.02)}
    eps_fig_rows = {
        "0": {"ora_uncond": 0.599, "ora_bb": 0.562, "wc_uncond": 0.604, "pilot5": 0.727, "pilot5_se": 0.013},
        "1e-4": {"ora_uncond": 0.662, "ora_bb": 0.632, "wc_uncond": 0.671, "pilot5": 0.750, "pilot5_se": 0.020},
        "3e-4": {"ora_uncond": 0.745, "ora_bb": 0.723, "wc_uncond": 0.765, "pilot5": 0.847, "pilot5_se": 0.022},
        "1e-3": {
            "ora_uncond": exact_res["eps1e3_ora_uncond"]["ratio_vs_ora"],
            "ora_bb": exact_res["eps1e3_ora_bb"]["ratio_vs_ora"],
            "wc_uncond": exact_res["eps1e3_wc_uncond"]["ratio_vs_ora"],
            "pilot5": pilot5_e3["ratio_vs_exact_ora"],
            "pilot5_se": pilot5_e3["ratio_se"],
        },
    }
    out = {
        "elapsed_sec": float(time.time() - t0),
        "part_a_phot_exact": phot_summary,
        "part_a_eps1e3": {
            "ora_uncond": exact_res["eps1e3_ora_uncond"],
            "ora_bb": exact_res["eps1e3_ora_bb"],
            "wc_uncond": exact_res["eps1e3_wc_uncond"],
            "wc_bb": exact_res["eps1e3_wc_bb"],
            "pilot5_1k": pilot5_e3,
        },
        "part_a_wc_bb_headline": {cid: exact_res[f"wc_bb_{cid}"] for cid, *_ in wc_bb_cells},
        "part_b_table4_tol1e5": sorted(t4_res, key=lambda r: (r["cid"], r["method"])),
        "part_b_zero_hit_prop2": zero_hit_check,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2))
    _make_figure(phot_summary, eps_fig_rows)
    print(f"[r9_fixes] Saved {OUT_PATH} & {FIG_PATH} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
