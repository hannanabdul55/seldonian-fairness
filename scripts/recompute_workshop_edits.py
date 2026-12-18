"""
Fast CPU recomputation script supporting Fable Blind Review Required Workshop Edits 1-9:
  1. Screening matched-acceptance baseline (Naive_ValUB_matched at 10.2% acceptance),
     acceptance-vs-NSF curve across {5%, 10%, 15%, 20%, 25%}, constant-predictor Brier,
     and near-zero-p1 robustness prior (p1 ~ U(0, 0.05), q0 ~ U(0.02, 0.30)).
  2. Exact constrained Proposition 1 statistics (r*, c2/c1, eta_unc, eta_feas enforcing
     m2 <= (1-p1)n1, machine-precision R(1-R) = u1^2 + u2^2 identity check) for every
     Table 2 and Table 4 regime.
  3. Small-n (10, 5) boundary miscoverage for both studentized & cp_product, full 12-row
     Gate 3 split summary, source-stratified Sub-ES-CP sweep extraction, oracle gain
     recovery percentages, and prompt-level 95% Clopper-Pearson intervals for Table 4.

Run via:
    uv run python scripts/recompute_workshop_edits.py
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402
from scipy.stats import beta as sp_beta  # noqa: E402
from scipy.stats import binom  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.exp_tp_pisw_v2_cpu_gate_v2 import (  # noqa: E402
    _gate4_chunk,
    _oracle_stats,
    cp_two_sided_ci,
)
from seldonian.llm.tp_pisw import exact_2bin_upper, predict_exact2bin_ds_pass  # noqa: E402

DELTA = 0.05
OUT_PATH = ROOT / "results" / "tp_pisw" / "v2_workshop_edits.json"


def cp_one_sided_upper(k_succ: int, n: int, alpha: float = 0.05) -> float:
    if n <= 0 or k_succ >= n:
        return 1.0
    return float(sp_beta.ppf(1.0 - alpha, k_succ + 1, n - k_succ))


def neyman_crossover_stats(p1: float, q0: float, c1: float, c2: float) -> dict:
    """Exact constrained Proposition 1 statistics with feasibility cap m2 <= (1-p1)n1."""
    r_val = 1.0 - (1.0 - p1) * (1.0 - q0)
    u1_sq = ((1.0 - q0) ** 2) * p1 * (1.0 - p1)
    u2_sq = (1.0 - p1) * q0 * (1.0 - q0)
    r_var = r_val * (1.0 - r_val)
    var_identity_err = abs(r_var - (u1_sq + u2_sq))

    c_ratio = float(c2 / max(c1, 1e-12))
    denom_r = (1.0 - q0) * p1 * (1.0 - p1)
    if q0 <= 0.0:
        r_star = 0.0
    elif denom_r <= 1e-15:
        r_star = float("inf")
    else:
        r_star = float(q0 / denom_r)

    u1 = math.sqrt(max(u1_sq, 0.0))
    # u2_unconstrained corresponds to f1* formula (1-p1)*sqrt(q0(1-q0)) vs u2_alt = sqrt((1-p1)q0(1-q0))
    # In unconstrained Lagrangian min (u1^2/n1 + ((1-p1)^2 q0(1-q0))/m2):
    u2_lag = (1.0 - p1) * math.sqrt(max(q0 * (1.0 - q0), 0.0))
    c_full = c1 + (1.0 - p1) * c2
    if r_var <= 1e-15 or c_full <= 1e-15:
        eta_unc = 1.0
        eta_feas = 1.0
    else:
        eta_unc = float((u1 * math.sqrt(c1) + u2_lag * math.sqrt(c2)) / math.sqrt(r_var * c_full))
        if c_ratio > r_star:
            eta_feas = min(1.0, eta_unc)
        else:
            # Constrained optimum hits boundary m2 = (1 - p1) n1 -> Sub-ES-CP
            eta_feas = 1.0
    return {
        "p1": float(p1),
        "q0": float(q0),
        "R": float(r_val),
        "c1": float(c1),
        "c2": float(c2),
        "c2_over_c1": c_ratio,
        "r_star": None if math.isinf(r_star) else r_star,
        "r_star_is_inf": math.isinf(r_star),
        "strict_win_predicted": bool(c_ratio > r_star and 0.0 < p1 < 1.0 and 0.0 < q0 < 1.0),
        "eta_unc": float(eta_unc),
        "eta_feas": float(eta_feas),
        "var_identity_err": float(var_identity_err),
    }


def _near_zero_p1_chunk(args: tuple[int, int]) -> list[dict]:
    n_chunk, seed = args
    rng = np.random.default_rng(seed)
    n1_v, m2_v, n1_s, m2_s, tau = 400, 80, 600, 120, 0.25
    rows = []
    for i in range(n_chunk):
        p1 = float(rng.uniform(0.0, 0.05))
        q0 = float(rng.uniform(0.02, 0.30))
        x1_v = int(rng.binomial(n1_v, p1))
        m2vo = min(m2_v, n1_v - x1_v)
        x2_v = int(rng.binomial(m2vo, q0)) if m2vo > 0 else 0
        rk_hat = 1.0 - (1.0 - x1_v / n1_v) * (1.0 - x2_v / max(m2vo, 1))
        val_ub = exact_2bin_upper(x1_v, n1_v, x2_v, m2_v, delta=DELTA, ordering="studentized", tol=3e-4)
        pred = predict_exact2bin_ds_pass(
            x1_v, n1_v, x2_v, m2vo, n1_s, m2_s, delta=DELTA, tau=tau, n_boot=200, seed=seed * 10000 + i
        )
        x1_s = int(rng.binomial(n1_s, p1))
        m2so = min(m2_s, n1_s - x1_s)
        x2_s = int(rng.binomial(m2so, q0)) if m2so > 0 else 0
        ub_s = exact_2bin_upper(x1_s, n1_s, x2_s, m2_s, delta=DELTA, ordering="studentized", tol=3e-4)
        rows.append({
            "rk_hat": rk_hat,
            "val_ub": val_ub,
            "p_hat_pass": float(pred["p_hat_pass"]),
            "ds_pass": int(ub_s <= tau + 1e-12),
        })
    return rows


def _summarize_screening(rows: list[dict], tau: float = 0.25) -> dict:
    n_tot = len(rows)
    probs = np.array([r["p_hat_pass"] for r in rows], dtype=float)
    ds_pass = np.array([r["ds_pass"] for r in rows], dtype=int)
    val_ub = np.array([r["val_ub"] for r in rows], dtype=float)
    val_hat = np.array([r["rk_hat"] for r in rows], dtype=float)

    base_pass_rate = float(np.mean(ds_pass))
    const_brier = float(base_pass_rate * (1.0 - base_pass_rate))
    brier = float(np.mean((probs - ds_pass) ** 2))

    def eval_mask(mask: np.ndarray, threshold_val: float | None = None) -> dict:
        na = int(np.sum(mask))
        n_pass = int(np.sum(ds_pass[mask])) if na > 0 else 0
        n_nsf = na - n_pass
        ci = cp_two_sided_ci(n_nsf, na) if na > 0 else (0.0, 1.0)
        return {
            "threshold": threshold_val,
            "n_accept": na,
            "accept_rate": float(na / n_tot),
            "n_pass_certified": n_pass,
            "n_nsf": n_nsf,
            "nsf_rate": float(n_nsf / na) if na > 0 else None,
            "nsf_ci_95": [ci[0], ci[1]],
            "overall_no_solution_rate": float((n_tot - n_pass) / n_tot),
        }

    # Exact acceptance match against BetaPost >= 0.90 using tightest val_ub <= t* and val_hat <= m*
    mask_bp90 = probs >= 0.90
    target_k = int(np.sum(mask_bp90))
    order_ub = np.argsort(val_ub, kind="mergesort")
    t_star = float(val_ub[order_ub[max(target_k - 1, 0)]]) if target_k > 0 else 0.0
    mask_ub_matched = np.zeros(n_tot, dtype=bool)
    if target_k > 0:
        mask_ub_matched[order_ub[:target_k]] = True

    order_hat = np.argsort(val_hat, kind="mergesort")
    m_star = float(val_hat[order_hat[max(target_k - 1, 0)]]) if target_k > 0 else 0.0
    mask_hat_matched = np.zeros(n_tot, dtype=bool)
    if target_k > 0:
        mask_hat_matched[order_hat[:target_k]] = True

    curve = []
    for pct in (0.05, 0.10, 0.15, 0.20, 0.25):
        k_acc = max(1, int(round(pct * n_tot)))
        # Exact top-k least risky under each score (rank-matched so yield/NSF tradeoff is exact)
        idx_bp = np.argsort(-probs, kind="mergesort")[:k_acc]
        idx_ub = np.argsort(val_ub, kind="mergesort")[:k_acc]
        idx_hm = np.argsort(val_hat, kind="mergesort")[:k_acc]
        m_bp = np.zeros(n_tot, dtype=bool)
        m_bp[idx_bp] = True
        m_ub = np.zeros(n_tot, dtype=bool)
        m_ub[idx_ub] = True
        m_hm = np.zeros(n_tot, dtype=bool)
        m_hm[idx_hm] = True
        curve.append({
            "target_accept_rate": pct,
            "k_accept": k_acc,
            "BetaPost": eval_mask(m_bp, float(probs[idx_bp[-1]])),
            "Naive_ValUB": eval_mask(m_ub, float(val_ub[idx_ub[-1]])),
            "Naive_ValMean": eval_mask(m_hm, float(val_hat[idx_hm[-1]])),
        })

    return {
        "n_trials": n_tot,
        "base_pass_rate": base_pass_rate,
        "constant_brier": const_brier,
        "beta_post_brier": brier,
        "rules": {
            "BetaPost_ge_0.90": eval_mask(mask_bp90, 0.90),
            "BetaPost_ge_0.80": eval_mask(probs >= 0.80, 0.80),
            "Naive_ValUB_le_tau": eval_mask(val_ub <= tau + 1e-12, tau),
            "Naive_ValMean_le_tau": eval_mask(val_hat <= tau + 1e-12, tau),
            "Naive_ValUB_matched_to_BetaPost90": eval_mask(mask_ub_matched, t_star),
            "Naive_ValMean_matched_to_BetaPost90": eval_mask(mask_hat_matched, m_star),
        },
        "matched_acceptance_curve": curve,
    }


def _exact_miscoverage(n1: int, m2_plan: int, p1: float, q0: float, delta: float, ordering: str) -> float:
    th = 1.0 - (1.0 - p1) * (1.0 - q0)
    k1_vals = np.arange(n1 + 1)
    p1_pmf = binom.pmf(k1_vals, n1, p1)
    miss = 0.0
    for k1 in k1_vals:
        if p1_pmf[k1] < 1e-12:
            continue
        m2 = min(m2_plan, n1 - int(k1))
        if m2 == 0:
            ub = exact_2bin_upper(int(k1), n1, 0, m2_plan, delta=delta, ordering=ordering, tol=1e-5)
            if ub < th - 1e-9:
                miss += p1_pmf[k1]
            continue
        k2_vals = np.arange(m2 + 1)
        q0_pmf = binom.pmf(k2_vals, m2, q0)
        for k2 in k2_vals:
            if p1_pmf[k1] * q0_pmf[k2] < 1e-10:
                continue
            ub = exact_2bin_upper(int(k1), n1, int(k2), m2_plan, delta=delta, ordering=ordering, tol=1e-5)
            if ub < th - 1e-9:
                miss += p1_pmf[k1] * q0_pmf[k2]
    return float(miss)


def main() -> None:
    t0 = time.time()
    n_workers = min(8, os.cpu_count() or 4)

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        # 1A. Primary Gate 4 prior (2,000 trials matching v2_cpu_gate_v2)
        per_w = [2000 // 8 + (1 if i < 2000 % 8 else 0) for i in range(8)]
        rows_main: list[dict] = []
        for part in ex.map(_gate4_chunk, [(c, 9500 + i) for i, c in enumerate(per_w)]):
            rows_main.extend(part)
        scr_main = _summarize_screening(rows_main, tau=0.25)

        # 1B. Near-zero-p1 prior (500 trials)
        per_z = [500 // 8 + (1 if i < 500 % 8 else 0) for i in range(8)]
        rows_zero: list[dict] = []
        for part in ex.map(_near_zero_p1_chunk, [(c, 9700 + i) for i, c in enumerate(per_z)]):
            rows_zero.extend(part)
        scr_zero = _summarize_screening(rows_zero, tau=0.25)

    # 2. Exact Proposition 1 (r*, eta_feas) statistics + random-point identity check
    rng_id = np.random.default_rng(12345)
    p1_r = rng_id.uniform(1e-6, 1.0 - 1e-6, size=10000)
    q0_r = rng_id.uniform(1e-6, 1.0 - 1e-6, size=10000)
    r_r = 1.0 - (1.0 - p1_r) * (1.0 - q0_r)
    lhs = r_r * (1.0 - r_r)
    rhs = ((1.0 - q0_r) ** 2) * p1_r * (1.0 - p1_r) + (1.0 - p1_r) * q0_r * (1.0 - q0_r)
    max_id_err = float(np.max(np.abs(lhs - rhs)))

    # Regime checks for Table 2 rows (at reference G1) & Table 4 rows
    recomp = json.loads((ROOT / "results/tp_pisw/v2_presubmission_recompute.json").read_text())
    cpu_v2 = json.loads((ROOT / "results/tp_pisw/v2_cpu_gate_v2.json").read_text())

    prop1_table2 = {}
    spec_rows = [
        ("polar_80_20_256_G16", {"kind": "polar", "w_hot": 0.20, "p_hot": 0.5, "eps": 0.0}, 256, 16),
        ("polar_70_30_256_G16", {"kind": "polar", "w_hot": 0.30, "p_hot": 0.5, "eps": 0.0}, 256, 16),
        ("polar_95_05_256_G8", {"kind": "polar", "w_hot": 0.05, "p_hot": 0.5, "eps": 0.0}, 256, 8),
        ("polar_80_20_1024_G8", {"kind": "polar", "w_hot": 0.20, "p_hot": 0.5, "eps": 0.0}, 1024, 8),
        ("eps_0_G16", {"kind": "polar", "w_hot": 0.20, "p_hot": 0.5, "eps": 0.0}, 256, 16),
        ("eps_1e4_G8", {"kind": "polar", "w_hot": 0.20, "p_hot": 0.5, "eps": 1e-4}, 256, 8),
        ("eps_3e4_G4", {"kind": "polar", "w_hot": 0.20, "p_hot": 0.5, "eps": 3e-4}, 256, 4),
        ("beta_01_10_256_G16", {"kind": "beta", "a": 0.1, "b": 10.0}, 256, 16),
        ("homog_001_256_G16", {"kind": "homog", "p": 0.01}, 256, 16),
    ]
    for name, spec, k_val, g_ref in spec_rows:
        orc = _oracle_stats(spec, k_val, (g_ref,))["by_g"][g_ref]
        prop1_table2[name] = neyman_crossover_stats(orc["p1"], orc["q0"], orc["c1"], orc["c2"])

    asym_rows = [
        ("asym_0.20_0.005_r40", 0.20, 0.005, 1.0, 40.0),
        ("asym_0.20_0.005_r100", 0.20, 0.005, 1.0, 100.0),
        ("asym_0.30_0.010_r40", 0.30, 0.010, 1.0, 40.0),
        ("asym_0.30_0.100_r40", 0.30, 0.100, 1.0, 40.0),
        ("asym_0.295_0.418_r40", 0.295, 0.418, 1.0, 40.0),
    ]
    for name, p1, q0, c1, c2 in asym_rows:
        prop1_table2[name] = neyman_crossover_stats(p1, q0, c1, c2)

    prop1_table4 = {}
    for run_name, b_key, g_ref in (
        ("exp2a_pilot", "51200", 4),
        ("exp2a_pilot_qwen25_3b_strict", "51200", 4),
        ("exp2a_pilot_qwen3_4b", "51200", 4),
        ("exp2a_pilot_qwen3_4b_framed", "51200", 1),
    ):
        ps = json.loads((ROOT / "results" / "tp_pisw" / run_name / "pilot_summary.json").read_text())
        bg = ps["by_G1"][str(g_ref)]
        prop1_table4[run_name] = neyman_crossover_stats(
            bg["p1_smooth"], bg["q0_smooth"], bg["c1_emp"], bg["c2_emp"]
        )
    e4_s = json.loads((ROOT / "results/tp_pisw/exp4_pilot/pilot_summary.json").read_text())
    prop1_table4["exp4_calls"] = neyman_crossover_stats(
        e4_s["p1_smooth"], e4_s["q0_smooth"], 1.0, e4_s["cost_ratio_llm_calls"]
    )
    prop1_table4["exp4_gpusec"] = neyman_crossover_stats(
        e4_s["p1_smooth"], e4_s["q0_smooth"], e4_s["c1_gpu_sec"], e4_s["c2_gpu_sec"]
    )

    # 3. Exact (10, 5) boundary miscoverage for both orderings + recovery & prompt-level CIs
    boundary_10_5 = {
        "studentized": _exact_miscoverage(10, 5, 0.99, 0.5, DELTA, "studentized"),
        "cp_product": _exact_miscoverage(10, 5, 0.99, 0.5, DELTA, "cp_product"),
    }

    recovery = {}
    for cid in (
        "polar_80_20_256_51k2_cap1100",
        "polar_70_30_256_51k2_cap1100",
        "polar_95_05_256_51k2_cap1100",
        "polar_80_20_1024_60k_cap1100",
    ):
        r = recomp["part_b_tuned_selector"][cid]["results"]
        g_ora = 1.0 - r["Oracle64"]["width_ratio"]
        g_p5 = 1.0 - r["Pilot5"]["width_ratio"]
        g_p10 = 1.0 - r["Pilot10"]["width_ratio"]
        recovery[cid] = {
            "oracle_gain": g_ora,
            "pilot5_gain": g_p5,
            "pilot10_gain": g_p10,
            "pilot5_recovery_frac": float(g_p5 / max(g_ora, 1e-12)),
            "pilot10_recovery_frac": float(g_p10 / max(g_ora, 1e-12)),
        }

    prompt_cis = {
        "exp2a_pilot_23_of_50": list(cp_two_sided_ci(23, 50)),
        "exp2a_strict_15_of_50": list(cp_two_sided_ci(15, 50)),
        "exp2a_qwen3_std_3_of_50": list(cp_two_sided_ci(3, 50)),
        "exp2a_qwen3_framed_0_of_50_2sided": list(cp_two_sided_ci(0, 50)),
        "exp2a_qwen3_framed_0_of_50_1sided_ub": cp_one_sided_upper(0, 50),
        "exp4_14_of_50": list(cp_two_sided_ci(14, 50)),
        "exp4_p1_0_of_50_1sided_ub": cp_one_sided_upper(0, 50),
    }

    out = {
        "meta": {"elapsed_sec": time.time() - t0, "max_var_identity_err": max_id_err},
        "screening_main_prior": scr_main,
        "screening_near_zero_p1_prior": scr_zero,
        "prop1_table2": prop1_table2,
        "prop1_table4": prop1_table4,
        "boundary_10_5": boundary_10_5,
        "oracle_recovery": recovery,
        "prompt_level_cis": prompt_cis,
        "gate3_all_12_rows": cpu_v2["gate3_equal_budget_split"],
        "stratified_sweep_rows": [s for s in cpu_v2["sweeps"] if s.get("sweep") == "stratified"],
    }
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"[workshop_edits] Saved {OUT_PATH} in {time.time() - t0:.1f}s | max_id_err={max_id_err:.2e}", flush=True)


if __name__ == "__main__":
    main()
