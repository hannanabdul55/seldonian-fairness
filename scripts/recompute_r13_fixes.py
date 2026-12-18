"""
CPU recomputations for Round-13 Blind Fable Review items:
  Part A (M1): Exact binomial sums (Fixed Uncond & Fixed-BB gamma=1e-3, tol=1e-4) for
               post-hoc deployable worst-case G1=8 (1100, 170) and G1=16 (1100, 140)
               across p_hot in {0.5, 0.2, 0.1, 0.05, 0.02}, polar_95_05, polar_98_02,
               and eps in {1e-4, 3e-4, 1e-3}.
  Part B (M3): 1,000-trial MC Pilot5 on soft p_hot in {0.2, 0.1, 0.05, 0.02} (w_hot=0.20, eps=0)
               against exact Sub-ES-CP (Ora) width (tol=1e-4).
  Part C (Minor 4): Exact binomial summation for all 9 parametric Table C1 Jensen + CP rows.
  Part D: Re-render 300-DPI Figure 1 adding Fixed-BB (WC G1=16; Post-hoc) and Pilot5 to Panel (a).

Run via:
    uv run python scripts/recompute_r13_fixes.py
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
from scipy.special import betaln  # noqa: E402
from scipy.stats import binom as sp_binom  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.exp_tp_pisw_v2_cpu_gate_v2 import G1_GRID_64, _draw_first_hit, _sample_mixture  # noqa: E402
from scripts.recompute_r2_fixes import _run_pilot_seq  # noqa: E402
from scripts.recompute_r3_fixes import _exact_polar_ref  # noqa: E402
from scripts.recompute_r7_fixes import _bb_fast_upper  # noqa: E402
from scripts.recompute_r9_fixes import _subes_exact  # noqa: E402
from seldonian.llm.tp_pisw import (  # noqa: E402
    _exact2bin_precompute,
    cp_upper,
    exact_2bin_upper,
    fixed_no_pilot_design,
    select_two_phase_design,
)

DELTA = 0.05
GAMMA_BB = 0.001
R9_PATH = ROOT / "results" / "tp_pisw" / "v2_r9_fixes.json"
R10_PATH = ROOT / "results" / "tp_pisw" / "v2_r10_fixes.json"
OUT_PATH = ROOT / "results" / "tp_pisw" / "v2_r13_fixes.json"
FIG_PATH = ROOT / "reports" / "figures" / "tp_pisw_v2_fig1_operating_envelope.png"


def _wc_g1_worker(task: dict) -> dict:
    tag = task["tag"]
    w_hot = float(task["w_hot"])
    p_hot = float(task["p_hot"])
    eps = float(task["eps"])
    g1 = int(task["g1"])
    method = task["method"]
    k = 256
    c_tot = 51200.0
    tol = 1e-4

    ref = _exact_polar_ref(w_hot, p_hot, eps, k, g1)
    p1, q0, true_rk = ref["p1"], ref["q0"], ref["true_rk"]
    des = fixed_no_pilot_design(c_tot, float(g1), float(k - g1), G1=g1, frac1=0.25, n1_max=1100)
    n1, m2 = int(des["n1"]), int(des["m2_plan"])
    m_es_ora = min(1100, int(c_tot / ref["c_full_es"]))
    se_ora = _subes_exact(m_es_ora, true_rk, ref["c_full_es"], c_tot)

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
        "task_type": "wc_g1",
        "tag": tag,
        "g1": g1,
        "method": method,
        "n1": n1,
        "m2": m2,
        "m_es_ora": m_es_ora,
        "true_rk": float(true_rk),
        "abs_width": float(w_sum),
        "ratio_vs_ora": float(w_sum / se_ora["abs_width"]),
        "miscov": float(miss),
        "cost_pct": float(cost_pct),
        "subes_ora_width": float(se_ora["abs_width"]),
    }


def _pilot5_phot_shard(task: dict) -> dict:
    p_hot = float(task["p_hot"])
    n_trials = int(task["n_trials"])
    seed = int(task["seed"])
    spec = {"kind": "polar", "w_hot": 0.20, "p_hot": p_hot, "eps": 0.0}
    k, c_tot, n1_max = 256, 51200.0, 1100
    rng = np.random.default_rng(seed)
    cache: dict[tuple[int, int, int, int], float] = {}
    ubs, costs, g0 = [], [], 0
    for _ in range(n_trials):
        p1_p, q0_p, c1_p, c2_p, c_pil = _run_pilot_seq(spec, k, 0.05 * c_tot, rng, G1_GRID_64)
        c_ev = max(c_tot - c_pil, 1.0)
        des = select_two_phase_design(
            p1_p,
            q0_p,
            c1_p,
            c2_p,
            c_ev,
            n1_max=n1_max,
            delta=DELTA,
            candidate_G1=G1_GRID_64,
            shortlist_k=6,
            n_mc=3,
            tol=3e-4,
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
    return {"task_type": "pilot5_phot", "p_hot": p_hot, "ubs": ubs, "costs": costs, "g0": g0}


def _exact_jensen_table_c1() -> list[dict]:
    n, k = 1000, 64
    ks = np.arange(n + 1)
    u_arr = cp_upper(ks, n, DELTA)
    laws = [
        ("beta_01_10", "beta", 0.1, 10.0),
        ("polar_95_05", "polar", 0.05, 0.5),
        ("homog_001", "homog", 0.01, 0.0),
    ]
    rows = []
    for name, kind, a, b in laws:
        if kind == "beta":
            true_rk = 1.0 - float(np.exp(betaln(a, b + k) - betaln(a, b)))
        elif kind == "polar":
            true_rk = a * (1.0 - (1.0 - b) ** k)
        else:
            true_rk = 1.0 - (1.0 - a) ** k
        for G in (4, 8, 16):
            if kind == "beta":
                p_g = 1.0 - float(np.exp(betaln(a, b + G) - betaln(a, b)))
            elif kind == "polar":
                p_g = a * (1.0 - (1.0 - b) ** G)
            else:
                p_g = 1.0 - (1.0 - a) ** G
            pmf = sp_binom.pmf(ks, n, p_g)
            ubs = 1.0 - (1.0 - u_arr) ** (k / float(G))
            rows.append({
                "dist": name,
                "G": G,
                "true_rk": float(true_rk),
                "mean_ub": float(np.sum(pmf * ubs)),
                "miscov": float(np.sum(pmf * (ubs < true_rk - 1e-12))),
            })
    return rows


def _make_figure(r13: dict) -> None:
    r9 = json.loads(R9_PATH.read_text())
    r10 = json.loads(R10_PATH.read_text())["wc_phot_exact"]
    phot_ora = r9["part_a_phot_exact"]
    eps_wc_bb = r9["part_a_wc_bb_headline"]
    eps_1e3 = r9["part_a_eps1e3"]
    wc_g16 = r13["wc_g1_grid"]["g1_16"]
    p5_phot = r13["pilot5_phot"]

    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.55), sharey=True)

    phots = [0.5, 0.2, 0.1, 0.05, 0.02]
    x_a = np.arange(len(phots))
    y_bb_wc_a = [r10[str(p)]["bb"]["ratio_vs_ora"] for p in phots]
    y_fx_wc_a = [r10[str(p)]["uncond"]["ratio_vs_ora"] for p in phots]
    y_g16_wc_a = [wc_g16[f"phot_{p}"]["bb"]["ratio_vs_ora"] for p in phots]
    y_bb_ora_a = [phot_ora[str(p)]["bb"]["ratio_vs_ora"] for p in phots]
    y_fx_ora_a = [phot_ora[str(p)]["uncond"]["ratio_vs_ora"] for p in phots]
    y_qs_a = [0.554, 0.603, 0.747, 0.855, 0.985]
    y_qs_se = [0.014, 0.014, 0.018, 0.023, 0.026]
    y_p5_a = [0.727 if p == 0.5 else p5_phot[str(p)]["ratio_vs_ora"] for p in phots]
    y_p5_se_a = [0.013 if p == 0.5 else p5_phot[str(p)]["ratio_se"] for p in phots]

    h_par = ax1.axhline(1.00, color="#666666", linestyle="--", linewidth=1.1, label="Sub-ES-CP (Ora) parity (1.00x)")
    h_thr = ax1.axhline(0.80, color="#b03a2e", linestyle=":", linewidth=1.3, label="Working threshold (0.80x)")
    h_bbw = ax1.plot(x_a, y_bb_wc_a, marker="D", linewidth=2.1, color="#0e6251", label="Fixed-BB (WC G1=4: 1100,185; Deployable)")[0]
    h_g16 = ax1.plot(x_a, y_g16_wc_a, marker="P", markersize=6.0, linewidth=2.0, color="#c2185b", label="Fixed-BB (WC G1=16: 800,160; Post-hoc)")[0]
    h_fxw = ax1.plot(x_a, y_fx_wc_a, marker="o", linewidth=1.8, color="#1f618d", label="Fixed (WC G1=4: 1100,185; Deployable)")[0]
    h_bbo = ax1.plot(x_a, y_bb_ora_a, marker="s", linewidth=1.4, linestyle="--", color="#27ae60", label="Fixed-BB (Ora; Non-deployable)")[0]
    h_fxo = ax1.plot(x_a, y_fx_ora_a, marker="o", markersize=4.5, linewidth=1.4, linestyle="--", color="#5499c7", label="Fixed (Ora; Non-deployable)")[0]
    h_q64 = ax1.errorbar(x_a, y_qs_a, yerr=y_qs_se, marker="^", linewidth=1.5, linestyle="-.", color="#7d3c98", capsize=3, alpha=0.85, label="Quad-Sel64 (Non-deployable; Panel a, 1k MC)")
    h_p5 = ax1.errorbar(x_a, y_p5_a, yerr=y_p5_se_a, marker="v", linewidth=1.7, linestyle="-.", color="#d35400", capsize=3, label="Pilot5 (Deployable Adaptive; 1k-2k MC ±SE)")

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
    ax2.errorbar(x_b, y_pil_b, yerr=y_pil_se, marker="v", linewidth=1.7, linestyle="-.", color="#d35400", capsize=3)

    ax2.set_xticks(x_b)
    ax2.set_xticklabels(["0", "$10^{-4}$", "$3\\times 10^{-4}$", "$10^{-3}$"])
    ax2.set_xlabel("Clean-Prompt Background Flag Rate $\\varepsilon$ ($p_{\\mathrm{hot}}=0.5$)")
    ax2.set_title("(b) Background False-Positive Sensitivity ($\\varepsilon$)")
    ax2.set_ylim(0.42, 1.15)
    ax2.grid(alpha=0.25)

    handles = [h_bbw, h_g16, h_fxw, h_bbo, h_fxo, h_p5, h_q64, h_thr, h_par]
    labels = [h.get_label() for h in handles]
    fig.suptitle("Exact Two-Phase Width Ratio Operating Envelope ($k=256, C=51.2\\mathrm{k}, n_1 \\leq 1{,}100$)", fontsize=11, y=0.98)
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=7.6, frameon=True, bbox_to_anchor=(0.5, -0.05))
    plt.tight_layout(rect=[0.0, 0.13, 1.0, 0.94])
    fig.savefig(FIG_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    n_workers = min(8, os.cpu_count() or 4)

    laws = [
        ("phot_0.5", 0.20, 0.50, 0.0),
        ("phot_0.2", 0.20, 0.20, 0.0),
        ("phot_0.1", 0.20, 0.10, 0.0),
        ("phot_0.05", 0.20, 0.05, 0.0),
        ("phot_0.02", 0.20, 0.02, 0.0),
        ("polar_95_05", 0.05, 0.50, 0.0),
        ("polar_98_02", 0.02, 0.50, 0.0),
        ("eps_1e4", 0.20, 0.50, 1e-4),
        ("eps_3e4", 0.20, 0.50, 3e-4),
        ("eps_1e3", 0.20, 0.50, 1e-3),
    ]
    wc_tasks = [
        {"tag": tag, "w_hot": w, "p_hot": ph, "eps": ep, "g1": g1, "method": meth}
        for (tag, w, ph, ep) in laws
        for g1 in (8, 16)
        for meth in ("uncond", "bb")
    ]

    phots_mc = [0.2, 0.1, 0.05, 0.02]
    p5_tasks = [
        {"p_hot": ph, "n_trials": 250, "seed": 13000 + 100 * idx + sh}
        for idx, ph in enumerate(phots_mc)
        for sh in range(4)
    ]

    print(f"[r13_fixes] Submitting {len(wc_tasks)} exact WC G1=8/16 tasks and {len(p5_tasks)} Pilot5 shards...", flush=True)
    wc_grid: dict[str, dict[str, dict[str, dict]]] = {"g1_8": {}, "g1_16": {}}
    p5_shards: dict[float, list[dict]] = {ph: [] for ph in phots_mc}

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_wc_g1_worker, t) for t in wc_tasks] + [ex.submit(_pilot5_phot_shard, t) for t in p5_tasks]
        for f in as_completed(futs):
            res = f.result()
            if res["task_type"] == "wc_g1":
                gk = f"g1_{res['g1']}"
                wc_grid[gk].setdefault(res["tag"], {})[res["method"]] = res
            else:
                p5_shards[res["p_hot"]].append(res)

    pilot5_phot = {}
    for ph in phots_mc:
        ref = _exact_polar_ref(0.20, ph, 0.0, 256, 4)
        m_es_ora = min(1100, int(51200.0 / ref["c_full_es"]))
        se_ora = _subes_exact(m_es_ora, ref["true_rk"], ref["c_full_es"], 51200.0)
        ubs = np.concatenate([np.asarray(s["ubs"], dtype=float) for s in p5_shards[ph]])
        costs = np.concatenate([np.asarray(s["costs"], dtype=float) for s in p5_shards[ph]])
        g0 = sum(int(s["g0"]) for s in p5_shards[ph])
        ws = ubs - ref["true_rk"]
        w_m = float(np.mean(ws))
        w_se = float(np.std(ws, ddof=1) / np.sqrt(len(ws)))
        pilot5_phot[str(ph)] = {
            "n_trials": int(len(ws)),
            "true_rk": float(ref["true_rk"]),
            "subes_ora_width": float(se_ora["abs_width"]),
            "ratio_vs_ora": float(w_m / se_ora["abs_width"]),
            "ratio_se": float(w_se / se_ora["abs_width"]),
            "miscov": float(np.mean(ubs < ref["true_rk"] - 1e-12)),
            "cost_pct": float(100.0 * np.mean(costs) / 51200.0),
            "pct_g0": float(100.0 * g0 / len(ws)),
        }

    jensen_c1 = _exact_jensen_table_c1()
    out = {
        "elapsed_sec": time.time() - t0,
        "wc_g1_grid": wc_grid,
        "pilot5_phot": pilot5_phot,
        "exact_jensen_table_c1": jensen_c1,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n")
    _make_figure(out)

    print(f"[r13_fixes] Finished in {out['elapsed_sec']:.1f}s -> {OUT_PATH} & {FIG_PATH}", flush=True)
    for tag, _, _, _ in laws:
        b8 = wc_grid["g1_8"][tag]["bb"]["ratio_vs_ora"]
        u8 = wc_grid["g1_8"][tag]["uncond"]["ratio_vs_ora"]
        b16 = wc_grid["g1_16"][tag]["bb"]["ratio_vs_ora"]
        u16 = wc_grid["g1_16"][tag]["uncond"]["ratio_vs_ora"]
        print(f"  {tag:12s} | G1=8 Unc={u8:.4f} BB={b8:.4f} | G1=16 Unc={u16:.4f} BB={b16:.4f}")
    for ph in phots_mc:
        r = pilot5_phot[str(ph)]
        print(f"  Pilot5 p_hot={ph:4g}: {r['ratio_vs_ora']:.3f}+/-{r['ratio_se']:.3f} (miss={r['miscov']:.3f}, G0={r['pct_g0']:.1f}%)")
    for row in jensen_c1:
        print(f"  Table C1 Jensen+CP {row['dist']} G={row['G']}: ub={row['mean_ub']:.4f}, miss={row['miscov']:.5f}")


if __name__ == "__main__":
    main()
