"""
Fast CPU verification script for Round-6 blind Fable review items:
  Part A: Exact binomial sums for asym (0.295, 0.418, r=40) [m_es=136], SubES realized
          spend (% of C) across ALL Table 2 rows, exact SubES widths/miscov for beta_01_10
          [m_es=254] & homog_001 [m_es=554] (plus checking actual simulated m_es in v2_r2_fixes),
          and spend-matched ratios of Fixed(Worst) vs SubES(OracleCost).
  Part B: Exact zero-hit bounds at m2 in {185, 186, 190, 196} and m_es in {200, 202, 204, 249}.
  Part C: Exact binomial miscoverage mapping for approximate MOVER across (40, 20) 10x10
          grid and 42-pt operating grids ((1100, 190), (1000, 75), (1000, 30), (625, 125)).
  Part D: Verify seed=9201 5k unsafe count in Table 3 screening prior (confirming RNG tail).
  Part E: Extract documented SABER (90% nominal) table rows from Stage A/B CPU JSONs.

Run via:
    uv run python scripts/recompute_r6_fixes.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402
from scipy.stats import binom as sp_binom  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.recompute_r3_fixes import _exact_beta_ref, _exact_homog_ref, _exact_polar_ref  # noqa: E402
from scripts.recompute_r4_fixes import _lindstrom_madden_ub  # noqa: E402
from scripts.recompute_r5_fixes import _mover_ub  # noqa: E402
from seldonian.llm.tp_pisw import cp_upper, exact_2bin_upper, fixed_no_pilot_design  # noqa: E402

DELTA = 0.05
OUT_PATH = ROOT / "results" / "tp_pisw" / "v2_r6_fixes.json"


def _exact_subes_summary(m_es: int, true_rk: float, c_full: float, c_tot: float) -> dict:
    k_vec = np.arange(m_es + 1)
    pmf = sp_binom.pmf(k_vec, m_es, true_rk)
    idx = np.nonzero(pmf > 1e-11)[0]
    w_sum, mis = 0.0, 0.0
    for x in idx:
        u = float(cp_upper(int(x), m_es, DELTA))
        p = float(pmf[x])
        w_sum += p * (u - true_rk)
        if u < true_rk - 1e-12:
            mis += p
    return {
        "m_es": m_es,
        "abs_width": float(w_sum),
        "miscov": float(mis),
        "realized_cost_pct_C": float(100.0 * m_es * c_full / c_tot),
    }


def _asym_x1_chunk(args: tuple) -> dict:
    x1_list, n1, m2, p1, q0, true_rk = args
    pmf1 = sp_binom.pmf(np.arange(n1 + 1), n1, p1)
    pmf2 = sp_binom.pmf(np.arange(m2 + 1), m2, q0)
    idx2 = np.nonzero(pmf2 > 1e-8)[0]
    sums = {m: 0.0 for m in ("Exact2Bin_Stud", "Bonf_CP", "Lindstrom_Madden", "MOVER")}
    misc = {m: 0.0 for m in sums}
    cov = 0.0
    for x1 in x1_list:
        p_1 = float(pmf1[x1])
        for x2 in idx2:
            wt = p_1 * float(pmf2[x2])
            if wt < 1e-9:
                continue
            cov += wt
            u_st = float(exact_2bin_upper(int(x1), n1, int(x2), m2, delta=DELTA, ordering="studentized", tol=1e-4))
            u_bf = 1.0 - (1.0 - float(cp_upper(int(x1), n1, DELTA / 2.0))) * (1.0 - float(cp_upper(int(x2), m2, DELTA / 2.0)))
            u_lm = _lindstrom_madden_ub(int(x1), n1, int(x2), m2, DELTA)
            u_mv = _mover_ub(int(x1), n1, int(x2), m2, DELTA)
            for nm, val in (("Exact2Bin_Stud", u_st), ("Bonf_CP", u_bf), ("Lindstrom_Madden", u_lm), ("MOVER", u_mv)):
                sums[nm] += wt * (val - true_rk)
                if val < true_rk - 1e-12:
                    misc[nm] += wt
    return {"sums": sums, "misc": misc, "cov": cov}


def _exact_asym_0418() -> dict:
    p1, q0, r_cost, c_tot = 0.295, 0.418, 40.0, 4000.0
    true_rk = float(1.0 - (1.0 - p1) * (1.0 - q0))
    c_full = float(1.0 + (1.0 - p1) * r_cost)
    m_es = min(1100, int(c_tot / c_full))  # 136
    des = fixed_no_pilot_design(c_tot, 1.0, r_cost, G1=1, frac1=0.25, n1_max=1100)
    n1, m2 = int(des["n1"]), int(des["m2_plan"])
    se = _exact_subes_summary(m_es, true_rk, c_full, c_tot)

    pmf1 = sp_binom.pmf(np.arange(n1 + 1), n1, p1)
    idx1 = np.nonzero(pmf1 > 1e-8)[0]
    n_workers = min(8, os.cpu_count() or 4)
    chunks = [arr.tolist() for arr in np.array_split(idx1, n_workers) if len(arr) > 0]
    sums = {m: 0.0 for m in ("Exact2Bin_Stud", "Bonf_CP", "Lindstrom_Madden", "MOVER")}
    misc = {m: 0.0 for m in sums}
    cov = 0.0
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(_asym_x1_chunk, [(ch, n1, m2, p1, q0, true_rk) for ch in chunks]):
            cov += res["cov"]
            for nm in sums:
                sums[nm] += res["sums"][nm]
                misc[nm] += res["misc"][nm]

    methods = {}
    for nm in sums:
        w = sums[nm] / cov
        methods[nm] = {"abs_width": float(w), "width_ratio": float(w / se["abs_width"]), "miscoverage": float(misc[nm])}
    return {"true_rk": true_rk, "n1": n1, "m2": m2, "m_es": m_es, "subes": se, "methods": methods}


def _mover_miscov_audit() -> list[dict]:
    p1_10 = (0.01, 0.02, 0.04, 0.08, 0.15, 0.20, 0.30, 0.40, 0.50, 0.65)
    q0_10 = (0.005, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.65)
    p1_42 = (0.005, 0.02, 0.05, 0.15, 0.25, 0.40, 0.65)
    q0_42 = (0.002, 0.01, 0.05, 0.15, 0.35, 0.60)
    configs = [
        {"n1": 40, "m2": 20, "grid_type": "10x10", "p1_grid": p1_10, "q0_grid": q0_10},
        {"n1": 1100, "m2": 190, "grid_type": "42pt", "p1_grid": p1_42, "q0_grid": q0_42},
        {"n1": 1000, "m2": 75, "grid_type": "42pt", "p1_grid": p1_42, "q0_grid": q0_42},
        {"n1": 1000, "m2": 30, "grid_type": "42pt", "p1_grid": p1_42, "q0_grid": q0_42},
        {"n1": 625, "m2": 125, "grid_type": "42pt", "p1_grid": p1_42, "q0_grid": q0_42},
    ]
    out = []
    for cfg in configs:
        n1, m2 = cfg["n1"], cfg["m2"]
        # Precompute MOVER table on active indices cleanly
        max_miss = -1.0
        worst_pt = (0.0, 0.0)
        n_viol = 0
        specific_005_35 = None
        for p1 in cfg["p1_grid"]:
            pmf1 = sp_binom.pmf(np.arange(n1 + 1), n1, p1)
            idx1 = np.nonzero(pmf1 > 1e-10)[0]
            for q0 in cfg["q0_grid"]:
                true_rk = 1.0 - (1.0 - p1) * (1.0 - q0)
                miss = 0.0
                for x1 in idx1:
                    m2o = min(m2, n1 - int(x1))
                    if m2o <= 0:
                        continue
                    # Find smallest x2 in 0..m2o where _mover_ub(x1, n1, x2, m2o) >= true_rk
                    # Binary search threshold k_fail
                    lo, hi = 0, m2o
                    if _mover_ub(int(x1), n1, 0, m2o, DELTA) >= true_rk - 1e-12:
                        continue
                    while lo < hi:
                        mid = (lo + hi + 1) // 2
                        if _mover_ub(int(x1), n1, mid, m2o, DELTA) < true_rk - 1e-12:
                            lo = mid
                        else:
                            hi = mid - 1
                    miss += float(pmf1[x1]) * float(sp_binom.cdf(lo, m2o, q0))
                if miss > 0.05:
                    n_viol += 1
                if miss > max_miss:
                    max_miss = miss
                    worst_pt = (p1, q0)
                if n1 == 1000 and m2 == 30 and abs(p1 - 0.005) < 1e-9 and abs(q0 - 0.35) < 1e-9:
                    specific_005_35 = float(miss)
        out.append({
            "n1": n1,
            "m2_plan": m2,
            "grid_type": cfg["grid_type"],
            "n_grid_violations_gt_005": n_viol,
            "max_miscov": float(max_miss),
            "worst_pt": [float(worst_pt[0]), float(worst_pt[1])],
            "miss_at_0005_035": specific_005_35,
        })
    return out


def main() -> None:
    t0 = time.time()
    r5 = json.loads((ROOT / "results/tp_pisw/v2_r5_fixes.json").read_text())
    r2 = json.loads((ROOT / "results/tp_pisw/v2_r2_fixes.json").read_text())

    # Part A: Exact spend for SubES on all Table 2 rows + beta_01_10 / homog_001 + asym 0.418
    spend_audit = {}
    polar_specs = [
        ("polar_80_20_256", 0.20, 0.5, 0.0, 256, 51200.0),
        ("polar_70_30_256", 0.30, 0.5, 0.0, 256, 51200.0),
        ("polar_95_05_256", 0.05, 0.5, 0.0, 256, 51200.0),
        ("polar_80_20_1024", 0.20, 0.5, 0.0, 1024, 60000.0),
        ("polar_98_02_256", 0.02, 0.5, 0.0, 256, 51200.0),
        ("polar_99_01_256", 0.01, 0.5, 0.0, 256, 51200.0),
        ("polar_995_005_256", 0.005, 0.5, 0.0, 256, 51200.0),
        ("polar_80_20_eps1e4", 0.20, 0.5, 1e-4, 256, 51200.0),
        ("polar_80_20_eps3e4", 0.20, 0.5, 3e-4, 256, 51200.0),
    ]
    r5_by_id = {c["cell_id"]: c for c in r5["part_a_exact_cells"]}
    for cid, w_h, p_h, eps, k, c_tot in polar_specs:
        ref = _exact_polar_ref(w_h, p_h, eps, k, 4)
        m_ora = min(1100, int(c_tot / ref["c_full_es"]))
        m_wc = min(1100, int(c_tot / float(k)))
        se_ora = _exact_subes_summary(m_ora, ref["true_rk"], ref["c_full_es"], c_tot)
        se_wc = _exact_subes_summary(m_wc, ref["true_rk"], ref["c_full_es"], c_tot)
        fx_wc = r5_by_id[cid].get("fixed_agnostic_worst_cost")
        ratio_wc_vs_ora = float(fx_wc["methods"]["Exact2Bin_Stud"]["abs_width"] / se_ora["abs_width"]) if fx_wc else None
        spend_audit[cid] = {"subes_oracle_cost": se_ora, "subes_worst_cost": se_wc, "fixed_worst_vs_subes_ora_ratio": ratio_wc_vs_ora}

    asym_specs = [
        ("asym_0.20_0.005_r40", 0.20, 0.005, 40.0),
        ("asym_0.20_0.005_r100", 0.20, 0.005, 100.0),
        ("asym_0.30_0.010_r40", 0.30, 0.010, 40.0),
        ("asym_0.30_0.100_r40", 0.30, 0.100, 40.0),
        ("asym_0.295_0.418_r40", 0.295, 0.418, 40.0),
    ]
    for cid, p1, q0, r_c in asym_specs:
        c_full = 1.0 + (1.0 - p1) * r_c
        m_es = min(1100, int(4000.0 / c_full))
        spend_audit[cid] = _exact_subes_summary(m_es, 1.0 - (1.0 - p1) * (1.0 - q0), c_full, 4000.0)

    b_ref = _exact_beta_ref(0.1, 10.0, 256, 4)
    h_ref = _exact_homog_ref(0.01, 256, 4)
    spend_audit["beta_01_10_256"] = _exact_subes_summary(min(1100, int(51200.0 / b_ref["c_full_es"])), b_ref["true_rk"], b_ref["c_full_es"], 51200.0)
    spend_audit["homog_001_256"] = _exact_subes_summary(min(1100, int(51200.0 / h_ref["c_full_es"])), h_ref["true_rk"], h_ref["c_full_es"], 51200.0)

    asym_0418_exact = _exact_asym_0418()

    # Zero-hit bounds
    zero_hits = {
        "e2b_1100_185": float(exact_2bin_upper(0, 1100, 0, 185, DELTA, "studentized", tol=1e-6)),
        "e2b_1100_186": float(exact_2bin_upper(0, 1100, 0, 186, DELTA, "studentized", tol=1e-6)),
        "e2b_1100_190": float(exact_2bin_upper(0, 1100, 0, 190, DELTA, "studentized", tol=1e-6)),
        "e2b_1100_196": float(exact_2bin_upper(0, 1100, 0, 196, DELTA, "studentized", tol=1e-6)),
        "cp_200": float(cp_upper(0, 200, DELTA)),
        "cp_202": float(cp_upper(0, 202, DELTA)),
        "cp_204": float(cp_upper(0, 204, DELTA)),
        "cp_249": float(cp_upper(0, 249, DELTA)),
    }

    # Check MOVER miscoverage across grids
    mover_cov = _mover_miscov_audit()

    # Check seed=9201 5k unsafe count
    rng_check = np.random.default_rng(9201)
    p1_c = rng_check.uniform(0.05, 0.24, size=5000)
    q0_c = rng_check.uniform(0.02, 0.20, size=5000)
    unsafe_cnt_9201 = int(np.sum((1.0 - (1.0 - p1_c) * (1.0 - q0_c)) > 0.25 + 1e-12))

    # Extract SABER rows cleanly
    g1 = json.loads((ROOT / "results/tp_pisw/v2_cpu_gate.json").read_text())
    g2 = json.loads((ROOT / "results/tp_pisw/v2_cpu_gate_v2.json").read_text())
    saber_rows = []
    for r in g1["gate2"]["passk_cells"]:
        if any(x in r["cell_id"] for x in ("beta_01_01", "beta_01_10_64_12k8_uncap", "beta_01_10_256", "heavy_tail", "real_64_10k_cap1100", "real_64_40k_uncap", "real_256")):
            for gname in ("SABER_G8", "SABER_G16"):
                if gname in r["results"]:
                    sv = r["results"][gname]
                    saber_rows.append({
                        "cell_id": r["cell_id"],
                        "G_fit": gname,
                        "k": r["k"],
                        "C": r["C"],
                        "n_trials": sv["n_saber_trials"],
                        "mean_ub": sv["mean_ub"],
                        "miscoverage_at_90_nom": sv["miscoverage"],
                        "spend_ratio": sv["mean_cost_ratio"],
                    })

    # Also check what m_es beta_01_10 and homog_001 guarded_cells used in v2_r2_fixes.json
    r2_guarded = {}
    for k_cid, v_cid in r2.get("guarded_cells", {}).items():
        r2_guarded[k_cid] = {
            "m_es": v_cid.get("m_es"),
            "subes_w": v_cid.get("results", {}).get("SubES", {}).get("width"),
            "subes_miss": v_cid.get("results", {}).get("SubES", {}).get("miscoverage"),
            "fixed_ratio": v_cid.get("results", {}).get("Fixed", {}).get("width_ratio"),
        }

    out = {
        "elapsed_sec": float(time.time() - t0),
        "part_a_spend_and_worst_ratios": spend_audit,
        "part_a_asym_0418_exact": asym_0418_exact,
        "part_a_r2_guarded_meta": r2_guarded,
        "part_b_zero_hit_bounds": zero_hits,
        "part_c_mover_miscoverage_map": mover_cov,
        "part_d_seed_9201_5k_unsafe_count": unsafe_cnt_9201,
        "part_e_saber_rows": saber_rows,
        "part_e_saber_matched": g2.get("saber_matched_capped_real"),
    }
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"[r6_fixes] Saved {OUT_PATH} in {out['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
