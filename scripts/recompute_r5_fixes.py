"""
CPU recomputations for Fable Blind Review Round-5 Workshop Conditions & Major Items:
  Part A: Exact binomial-summation expected widths & absolute widths (zero MC variance)
          for Fixed, SubES, Bonf-CP, Lindstrom-Madden, MOVER (Wilson score product),
          Exact2Bin(S_CP), and Exact2Bin(S_stud), plus Law-Agnostic Worst-Case vs.
          Oracle-Cost sizing across polarized, rare-risk, eps, and asymmetric RT cells.
  Part B: Exact Berger-Boos (gamma=0.001) & Wilson-score ordering (S_Wilson) ablations,
          plus Exact Stratified Binomial Test Inversion for Table 2B.
  Part C: True-WOR real_exp2_perm evaluation comparing Law-Agnostic Worst-Case
          (Fixed 625,125 vs SubES_worst 156), Oracle-Cost-Matched post-hoc comparison
          (Fixed 625,184 at 99.6% cost vs SubES_WOR 287 at 99.8% cost), and hard caps.
  Part D: Full rare-risk certification power curves across tau in
          {0.015, 0.020, 0.025, 0.030, 0.040, 0.050, 0.080} showing near-floor reversal.
  Part E: Isolated Suffix-Max smoothing cost vs BnB corner-bound / tol slack (M5).
  Part F: High-precision 10,000-trial/split Table 3B audit (resolving M7 & M8).

Run via:
    uv run python scripts/recompute_r5_fixes.py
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
from scipy.special import betainc, gammaln  # noqa: E402
from scipy.stats import beta as sp_beta  # noqa: E402
from scipy.stats import binom as sp_binom  # noqa: E402
from scipy.stats import norm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.exp_tp_pisw_v2_cpu_gate_v2 import (  # noqa: E402
    REAL_MAT_PATH,
    _draw_first_hit,
    _sample_mixture,
    apply_hard_budget_cap_exact,
    cp_two_sided_ci,
)
from scripts.recompute_r3_fixes import (  # noqa: E402
    _exact_beta_ref,
    _exact_polar_ref,
    _precompute_bmax_table,
)
from scripts.recompute_r4_fixes import _lindstrom_madden_ub  # noqa: E402
from seldonian.llm.tp_pisw import (  # noqa: E402
    _binom_pmf_batch,
    _exact2bin_precompute,
    cp_upper,
    exact_2bin_upper,
    fixed_no_pilot_design,
)

DELTA = 0.05
OUT_PATH = ROOT / "results" / "tp_pisw" / "v2_r5_fixes.json"


# ---------------------------------------------------------------------------
# Baseline Helpers: MOVER (Wilson Score Product) & Exact Stratified Inversion
# ---------------------------------------------------------------------------

def _wilson_ci(x: int, n: int, alpha: float) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 1.0
    z = float(norm.ppf(1.0 - alpha / 2.0))
    p = x / float(n)
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _mover_ub(x1: int, n1: int, x2: int, m2o: int, delta: float = DELTA) -> float:
    """Newcombe / MOVER survival-product upper confidence bound on 1 - (1-p1)(1-q0)."""
    if m2o <= 0:
        return 1.0
    s1 = 1.0 - x1 / float(n1)
    s2 = 1.0 - x2 / float(m2o)
    _, u1 = _wilson_ci(x1, n1, 2.0 * delta)
    _, u2 = _wilson_ci(x2, m2o, 2.0 * delta)
    l_s1 = 1.0 - u1
    l_s2 = 1.0 - u2
    d1 = max(0.0, s1 - l_s1)
    d2 = max(0.0, s2 - l_s2)
    rad = math.sqrt((s1 * d2) ** 2 + (s2 * d1) ** 2 - (d1 * d2) ** 2)
    return float(min(1.0, max(0.0, 1.0 - max(0.0, s1 * s2 - rad))))


def _exact_two_bin_custom(
    x1: int,
    n1: int,
    x2: int,
    m2_plan: int,
    delta: float = DELTA,
    ordering: str = "studentized",
    gamma_bb: float = 0.0,
    tol: float = 1e-4,
) -> float:
    """Exact 2-Binomial test inversion supporting 'wilson' ordering and Berger-Boos gamma."""
    if min(m2_plan, n1 - x1) <= 0 or x1 == n1:
        return 1.0
    if ordering in ("studentized", "cp_product") and gamma_bb == 0.0:
        return float(exact_2bin_upper(x1, n1, x2, m2_plan, delta=delta, ordering=ordering, tol=tol))

    z_val = float(norm.ppf(1.0 - delta))
    m2_vec = np.minimum(m2_plan, n1 - np.arange(n1 + 1))
    log_comb = gammaln(n1 + 1) - gammaln(np.arange(n1 + 1) + 1) - gammaln(n1 - np.arange(n1 + 1) + 1)

    def eval_S_row(k1: int) -> np.ndarray:
        m2 = int(m2_vec[k1])
        if m2 <= 0:
            return np.array([2.0], dtype=float)
        if ordering == "wilson":
            _, u1 = _wilson_ci(k1, n1, 2.0 * delta)
            z2 = z_val * z_val
            p2 = np.arange(m2 + 1) / float(m2)
            u2 = (p2 + z2 / (2.0 * m2) + z_val * np.sqrt((p2 * (1.0 - p2) + z2 / (4.0 * m2)) / m2)) / (1.0 + z2 / m2)
            u2 = np.clip(u2, 0.0, 1.0)
            p1_t = (k1 + 0.5) / (n1 + 1.0)
            q0_t = (np.arange(m2 + 1) + 0.5) / (m2 + 1.0)
            est = 1.0 - (1.0 - p1_t) * (1.0 - q0_t)
            return np.maximum.accumulate(est + np.maximum(0.0, 1.0 - (1.0 - u1) * (1.0 - u2) - est))
        # Default studentized ordering
        p1_t = (k1 + 0.5) / (n1 + 1.0)
        q0_t = (np.arange(m2 + 1) + 0.5) / (m2 + 1.0)
        est = 1.0 - (1.0 - p1_t) * (1.0 - q0_t)
        var = ((1.0 - q0_t) ** 2) * p1_t * (1.0 - p1_t) / n1 + ((1.0 - p1_t) ** 2) * q0_t * (1.0 - q0_t) / m2
        return np.maximum.accumulate(est + z_val * np.sqrt(np.maximum(var, 0.0)))

    s_obs = float(eval_S_row(x1)[x2])
    mk2_all = np.full(n1 + 1, -1, dtype=int)
    for k1 in range(n1):
        row = eval_S_row(k1)
        if row[0] <= s_obs + 1e-15:
            mk2_all[k1] = int(np.searchsorted(row, s_obs + 1e-15, side="right") - 1)

    active_idx = np.nonzero(mk2_all >= 0)[0]
    if len(active_idx) == 0:
        return 0.0
    k_end = int(active_idx[-1])
    mk2_sub = mk2_all[: k_end + 1]
    m2_sub = m2_vec[: k_end + 1]

    delta_eff = delta - gamma_bb
    p1_lo_bb = float(sp_beta.ppf(gamma_bb / 2.0, x1, n1 - x1 + 1)) if (gamma_bb > 0.0 and x1 > 0) else 0.0
    p1_hi_bb = float(sp_beta.ppf(1.0 - gamma_bb / 2.0, x1 + 1, n1 - x1)) if (gamma_bb > 0.0 and x1 < n1) else 1.0
    n_main = int(np.sum(m2_sub == m2_plan))
    mk2_main = mk2_sub[:n_main]
    mk2_tail = mk2_sub[n_main:]
    m2_tail = m2_sub[n_main:]
    log_comb_m2 = gammaln(m2_plan + 1) - gammaln(np.arange(m2_plan + 1) + 1) - gammaln(m2_plan - np.arange(m2_plan + 1) + 1)

    def eval_E_g_tilde(p1_arr: np.ndarray, q0_arr: np.ndarray) -> np.ndarray:
        p1_a = np.asarray(p1_arr, dtype=float)
        q0_a = np.clip(np.asarray(q0_arr, dtype=float), 0.0, 1.0)
        n_q = len(q0_a)
        G_mat = np.zeros((n_q, k_end + 1), dtype=float)
        if n_main > 0:
            pmf_m2 = _binom_pmf_batch(m2_plan, q0_a, log_comb_m2, m2_plan)
            cdf_cols = np.empty((n_q, m2_plan + 2), dtype=float)
            cdf_cols[:, 0] = 0.0
            cdf_cols[:, 1:] = np.minimum(np.cumsum(pmf_m2, axis=1), 1.0)
            G_mat[:, :n_main] = cdf_cols[:, mk2_main + 1]
        if len(mk2_tail) > 0:
            ge = mk2_tail >= m2_tail
            lt = (mk2_tail >= 0) & (~ge)
            G_mat[:, n_main:][:, ge] = 1.0
            if np.any(lt):
                gt = np.ones((n_q, int(np.sum(lt))), dtype=float)
                m2_lt = m2_tail[lt]
                k2_lt = mk2_tail[lt]
                pos = m2_lt > 0
                if np.any(pos):
                    gt[:, pos] = betainc(
                        (m2_lt[pos] - k2_lt[pos])[None, :],
                        (k2_lt[pos] + 1.0)[None, :],
                        (1.0 - q0_a)[:, None],
                    )
                G_mat[:, n_main:][:, lt] = gt
        G_tilde = np.maximum.accumulate(G_mat[:, ::-1], axis=1)[:, ::-1]
        pmf1 = _binom_pmf_batch(n1, p1_a, log_comb, k_end)
        return np.sum(pmf1 * G_tilde, axis=1)

    def is_rejected(theta: float) -> bool:
        if theta >= 1.0 - 1e-12:
            return True
        if theta < p1_lo_bb:
            return False
        hi_cap = min(theta, p1_hi_bb)
        lo_cap = p1_lo_bb
        if hi_cap <= lo_cap + 1e-15:
            q0_v = np.clip(1.0 - (1.0 - theta) / max(1.0 - lo_cap, 1e-15), 0.0, 1.0)
            return float(eval_E_g_tilde(np.array([lo_cap]), np.array([q0_v]))[0]) <= delta_eff
        edges = np.linspace(lo_cap, hi_cap, 49)
        lo, hi = edges[:-1], edges[1:]
        for _ in range(16):
            q_lo = np.clip(1.0 - (1.0 - theta) / np.maximum(1.0 - lo, 1e-15), 0.0, 1.0)
            if np.any(eval_E_g_tilde(lo, q_lo) > delta_eff):
                return False
            q_hi = np.clip(1.0 - (1.0 - theta) / np.maximum(1.0 - hi, 1e-15), 0.0, 1.0)
            active = eval_E_g_tilde(lo, q_hi) > delta_eff
            if not np.any(active):
                return True
            lo, hi = lo[active], hi[active]
            mid = 0.5 * (lo + hi)
            lo = np.concatenate([lo, mid])
            hi = np.concatenate([mid, hi])
        return False

    a, b = (p1_lo_bb if gamma_bb > 0.0 else 0.0), 1.0
    if gamma_bb > 0.0:
        # Ensure we find sup{theta : p_BB(theta) > delta} cleanly above any boundary non-monotonicity inside [p1_lo, p1_hi]
        th_scan = np.linspace(p1_lo_bb, min(1.0, p1_hi_bb + 0.05), 15)
        for th_v in th_scan[::-1]:
            if not is_rejected(float(th_v)):
                a = float(th_v)
                break
    while b - a > tol:
        m = 0.5 * (a + b)
        if is_rejected(m):
            b = m
        else:
            a = m
    return float(b)


def _exact_stratified_upper(
    x_a: int, n_a: int, x_b: int, n_b: int, w_a: float, delta: float = DELTA, tol: float = 1e-4
) -> float:
    """Exact finite-sample (1 - delta) upper bound on R = w_a * p_a + (1 - w_a) * p_b."""
    w_b = 1.0 - w_a
    z_val = float(norm.ppf(1.0 - delta))
    p_a_t = (np.arange(n_a + 1) + 0.5) / (n_a + 1.0)
    p_b_t = (np.arange(n_b + 1) + 0.5) / (n_b + 1.0)
    est_mat = w_a * p_a_t[:, None] + w_b * p_b_t[None, :]
    se_mat = np.sqrt((w_a ** 2) * p_a_t[:, None] * (1.0 - p_a_t[:, None]) / n_a + (w_b ** 2) * p_b_t[None, :] * (1.0 - p_b_t[None, :]) / n_b)
    S_mat = np.maximum.accumulate(est_mat + z_val * se_mat, axis=1)
    s_obs = float(S_mat[x_a, x_b])

    mk_b = np.sum(S_mat <= s_obs + 1e-15, axis=1) - 1
    active_a = np.nonzero(mk_b >= 0)[0]
    if len(active_a) == 0:
        return 0.0
    k_end = int(active_a[-1])
    mk_sub = mk_b[: k_end + 1]
    log_c_a = gammaln(n_a + 1) - gammaln(np.arange(n_a + 1) + 1) - gammaln(n_a - np.arange(n_a + 1) + 1)
    log_c_b = gammaln(n_b + 1) - gammaln(np.arange(n_b + 1) + 1) - gammaln(n_b - np.arange(n_b + 1) + 1)

    def eval_E(pa_arr: np.ndarray, pb_arr: np.ndarray) -> np.ndarray:
        pb_c = np.clip(pb_arr, 0.0, 1.0)
        pmf_b = _binom_pmf_batch(n_b, pb_c, log_c_b, n_b)
        cdf_b = np.hstack([np.zeros((len(pb_c), 1)), np.minimum(np.cumsum(pmf_b, axis=1), 1.0)])
        G_mat = cdf_b[:, mk_sub + 1]
        G_tilde = np.maximum.accumulate(G_mat[:, ::-1], axis=1)[:, ::-1]
        pmf_a = _binom_pmf_batch(n_a, pa_arr, log_c_a, k_end)
        return np.sum(pmf_a * G_tilde, axis=1)

    def is_rejected(theta: float) -> bool:
        if theta >= 1.0 - 1e-12:
            return True
        pa_lo_dom = max(0.0, (theta - w_b) / w_a)
        pa_hi_dom = min(1.0, theta / w_a)
        edges = np.linspace(pa_lo_dom, pa_hi_dom, 49)
        lo, hi = edges[:-1], edges[1:]
        for _ in range(16):
            pb_lo = np.clip((theta - w_a * lo) / w_b, 0.0, 1.0)
            if np.any(eval_E(lo, pb_lo) > delta):
                return False
            pb_hi = np.clip((theta - w_a * hi) / w_b, 0.0, 1.0)
            active = eval_E(lo, pb_hi) > delta
            if not np.any(active):
                return True
            lo, hi = lo[active], hi[active]
            mid = 0.5 * (lo + hi)
            lo = np.concatenate([lo, mid])
            hi = np.concatenate([mid, hi])
        return False

    a, b = 0.0, 1.0
    while b - a > tol:
        m = 0.5 * (a + b)
        if is_rejected(m):
            b = m
        else:
            a = m
    return float(b)


# ---------------------------------------------------------------------------
# Part A & D: Exact Binomial Summation (Zero MC Noise) + Rare-Risk Power Curves
# ---------------------------------------------------------------------------

def _exact_cell_worker(task: dict) -> dict:
    cid = task["cell_id"]
    c_tot = float(task["C"])
    n1_max = 1100
    tol = float(task.get("tol", 1e-5))
    true_rk = 0.0

    if task["kind"] == "polar":
        k = int(task["k"])
        ref = _exact_polar_ref(task["w_hot"], task["p_hot"], task["eps"], k, 4)
        p1, q0, true_rk = ref["p1"], ref["q0"], ref["true_rk"]
        c1_o, c2_o, c_full_o = ref["c1"], ref["c2"], ref["c_full_es"]
        des_ora_cost = fixed_no_pilot_design(c_tot, c1_o, c2_o, G1=4, frac1=0.25, n1_max=n1_max)
        m_es_ora = min(n1_max, max(1, int(c_tot / c_full_o)))
        des_worst = fixed_no_pilot_design(c_tot, 4.0, float(k - 4), G1=4, frac1=0.25, n1_max=n1_max)
        m_es_worst = min(n1_max, max(1, int(c_tot / float(k))))
    else:
        p1, q0, r_cost = float(task["p1"]), float(task["q0"]), float(task["r"])
        true_rk = float(1.0 - (1.0 - p1) * (1.0 - q0))
        c1_o, c2_o = 1.0, r_cost
        c_full_o = 1.0 + (1.0 - p1) * r_cost
        des_ora_cost = fixed_no_pilot_design(c_tot, 1.0, r_cost, G1=1, frac1=0.25, n1_max=n1_max)
        m_es_ora = min(n1_max, max(1, int(c_tot / c_full_o)))
        des_worst, m_es_worst = des_ora_cost, m_es_ora  # Constant costs in asym RT

    # Exact SubES summation
    def exact_subes(m_es: int) -> dict:
        k_vec = np.arange(m_es + 1)
        pmf = sp_binom.pmf(k_vec, m_es, true_rk)
        idx = np.nonzero(pmf > 1e-11)[0]
        w_sum, mis = 0.0, 0.0
        pow_grid = {f"{t:.3f}": 0.0 for t in (0.015, 0.020, 0.025, 0.030, 0.040, 0.050, 0.080)}
        for x in idx:
            u = float(cp_upper(int(x), m_es, DELTA))
            p = float(pmf[x])
            w_sum += p * (u - true_rk)
            if u < true_rk - 1e-12:
                mis += p
            for t in (0.015, 0.020, 0.025, 0.030, 0.040, 0.050, 0.080):
                if u <= t + 1e-12:
                    pow_grid[f"{t:.3f}"] += p
        return {"m_es": m_es, "width": w_sum, "miscov": mis, "power_curve": pow_grid}

    se_ora = exact_subes(m_es_ora)
    se_worst = se_ora if m_es_worst == m_es_ora else exact_subes(m_es_worst)

    def exact_design(des: dict, w_ref: float, include_all_methods: bool) -> dict:
        n1, m2 = int(des["n1"]), int(des["m2_plan"])
        pmf1 = sp_binom.pmf(np.arange(n1 + 1), n1, p1)
        idx1 = np.nonzero(pmf1 > 1e-10)[0]
        pmf2_plan = sp_binom.pmf(np.arange(m2 + 1), m2, q0)
        idx2_plan = np.nonzero(pmf2_plan > 1e-10)[0]
        # Note: verify P(n1 - X1 < m2) < 1e-12 before assuming constant m2_plan support
        p_bind = float(sp_binom.sf(n1 - m2, n1, p1))
        assert p_bind < 1e-10, f"Cap binds in exact sum for {cid}: {p_bind}"

        sums = {m: 0.0 for m in (("Exact2Bin_Stud", "Exact2Bin_CP", "Bonf_CP", "Lindstrom_Madden", "MOVER") if include_all_methods else ("Exact2Bin_Stud",))}
        misc = {m: 0.0 for m in sums}
        pow_stud = {f"{t:.3f}": 0.0 for t in (0.015, 0.020, 0.025, 0.030, 0.040, 0.050, 0.080)}
        cov_prob = 0.0
        for x1 in idx1:
            p_1 = float(pmf1[x1])
            for x2 in idx2_plan:
                wt = p_1 * float(pmf2_plan[x2])
                if wt < 1e-12:
                    continue
                cov_prob += wt
                u_st = float(exact_2bin_upper(int(x1), n1, int(x2), m2, delta=DELTA, ordering="studentized", tol=tol))
                sums["Exact2Bin_Stud"] += wt * (u_st - true_rk)
                if u_st < true_rk - 1e-12:
                    misc["Exact2Bin_Stud"] += wt
                for t in (0.015, 0.020, 0.025, 0.030, 0.040, 0.050, 0.080):
                    if u_st <= t + 1e-12:
                        pow_stud[f"{t:.3f}"] += wt
                if include_all_methods:
                    u_cp = float(exact_2bin_upper(int(x1), n1, int(x2), m2, delta=DELTA, ordering="cp_product", tol=tol))
                    u_bf = 1.0 - (1.0 - float(cp_upper(int(x1), n1, DELTA / 2.0))) * (1.0 - float(cp_upper(int(x2), m2, DELTA / 2.0)))
                    u_lm = _lindstrom_madden_ub(int(x1), n1, int(x2), m2, DELTA)
                    u_mv = _mover_ub(int(x1), n1, int(x2), m2, DELTA)
                    for nm, val in (("Exact2Bin_CP", u_cp), ("Bonf_CP", u_bf), ("Lindstrom_Madden", u_lm), ("MOVER", u_mv)):
                        sums[nm] += wt * (val - true_rk)
                        if val < true_rk - 1e-12:
                            misc[nm] += wt

        out_m = {}
        for nm in sums:
            w_val = sums[nm] / cov_prob
            out_m[nm] = {
                "abs_width": float(w_val),
                "width_ratio": float(w_val / w_ref),
                "miscoverage": float(misc[nm]),
            }
        return {
            "n1": n1,
            "m2": m2,
            "mass_summed": float(cov_prob),
            "cost_pct_true_law": float(100.0 * (n1 * c1_o + m2 * c2_o) / c_tot),
            "power_curve_stud": {k_p: float(v / cov_prob) for k_p, v in pow_stud.items()},
            "methods": out_m,
        }

    ora_res = exact_design(des_ora_cost, se_ora["width"], include_all_methods=bool(task.get("full_methods", True)))
    worst_res = None
    if task["kind"] == "polar" and (int(des_worst["n1"]) != int(des_ora_cost["n1"]) or int(des_worst["m2_plan"]) != int(des_ora_cost["m2_plan"]) or m_es_worst != m_es_ora):
        worst_res = exact_design(des_worst, se_worst["width"], include_all_methods=False)

    return {
        "cell_id": cid,
        "true_rk": true_rk,
        "subes_oracle_cost": se_ora,
        "subes_worst_cost": se_worst,
        "fixed_oracle_cost": ora_res,
        "fixed_agnostic_worst_cost": worst_res,
    }


# ---------------------------------------------------------------------------
# Part B: Berger-Boos & Wilson Ordering (6 cells) + Exact Stratified Table 2B
# ---------------------------------------------------------------------------

def _bb_wilson_worker(task: dict) -> dict:
    cid = task["cell_id"]
    n_trials = 1000
    rng = np.random.default_rng(int(task["seed"]))
    c_tot = float(task["C"])
    n1_max = 1100
    if task["kind"] == "polar":
        ref = _exact_polar_ref(task["w_hot"], task["p_hot"], task["eps"], int(task["k"]), 4)
        p1, q0, true_rk = ref["p1"], ref["q0"], ref["true_rk"]
        des = fixed_no_pilot_design(c_tot, ref["c1"], ref["c2"], G1=4, frac1=0.25, n1_max=n1_max)
        m_es = min(n1_max, max(1, int(c_tot / ref["c_full_es"])))
    else:
        p1, q0, r_cost = float(task["p1"]), float(task["q0"]), float(task["r"])
        true_rk = float(1.0 - (1.0 - p1) * (1.0 - q0))
        des = fixed_no_pilot_design(c_tot, 1.0, r_cost, G1=1, frac1=0.25, n1_max=n1_max)
        m_es = min(n1_max, max(1, int(c_tot / (1.0 + (1.0 - p1) * r_cost))))

    n1, m2 = int(des["n1"]), int(des["m2_plan"])
    ubs = {m: [] for m in ("SubES", "MOVER", "BergerBoos", "Wilson_Order", "Exact2Bin_Stud")}
    c_bb, c_wl, c_st = {}, {}, {}
    for _ in range(n_trials):
        ubs["SubES"].append(float(cp_upper(int(rng.binomial(m_es, true_rk)), m_es, DELTA)))
        x1 = int(rng.binomial(n1, p1))
        m2o = min(m2, n1 - x1)
        x2 = int(rng.binomial(m2o, q0)) if m2o > 0 else 0
        ubs["MOVER"].append(_mover_ub(x1, n1, x2, m2o, DELTA))
        if (x1, x2) not in c_bb:
            c_bb[(x1, x2)] = _exact_two_bin_custom(x1, n1, x2, m2, DELTA, "studentized", gamma_bb=0.001, tol=1e-4)
        if (x1, x2) not in c_wl:
            c_wl[(x1, x2)] = _exact_two_bin_custom(x1, n1, x2, m2, DELTA, "wilson", gamma_bb=0.0, tol=1e-4)
        if (x1, x2) not in c_st:
            c_st[(x1, x2)] = float(exact_2bin_upper(x1, n1, x2, m2, delta=DELTA, ordering="studentized", tol=1e-4))
        ubs["BergerBoos"].append(c_bb[(x1, x2)])
        ubs["Wilson_Order"].append(c_wl[(x1, x2)])
        ubs["Exact2Bin_Stud"].append(c_st[(x1, x2)])

    w_se = float(np.mean(np.array(ubs["SubES"]) - true_rk))
    se_se = float(np.std(np.array(ubs["SubES"]) - true_rk, ddof=1) / np.sqrt(n_trials))
    res = {}
    for m, lst in ubs.items():
        arr = np.asarray(lst, dtype=float)
        ws = arr - true_rk
        wm = float(np.mean(ws))
        ratio = wm / w_se
        sem = float(np.std(ws, ddof=1) / np.sqrt(n_trials))
        rse = float(abs(ratio) * np.hypot(sem / max(abs(wm), 1e-9), se_se / max(abs(w_se), 1e-9)))
        res[m] = {"width_ratio": float(ratio), "ratio_se": rse, "miscoverage": float(np.mean(arr < true_rk - 1e-12))}
    return {"cell_id": cid, "results": res}


def _exact_stratified_table2b_worker(task: dict) -> dict:
    w_a, f_a, eps, seed = float(task["w_a"]), float(task["f_a"]), float(task["eps"]), int(task["seed"])
    k, c_tot, n1_max = 256, 51200.0, 1100
    w_b = 1.0 - w_a
    p_hot = 0.5
    rk_a = f_a * (1.0 - (1.0 - p_hot) ** k) + (1.0 - f_a) * (1.0 - (1.0 - eps) ** k)
    rk_b = 1.0 - (1.0 - eps) ** k
    true_rk = w_a * rk_a + w_b * rk_b

    def es_fn(p: float) -> float:
        return ((1.0 - (1.0 - p) ** k) / p) if p > 1e-12 else float(k)

    c_a = f_a * es_fn(p_hot) + (1.0 - f_a) * es_fn(eps)
    c_b = es_fn(eps)
    c_pool = w_a * c_a + w_b * c_b
    m_es_pool = min(n1_max, max(1, int(c_tot / c_pool)))

    rng = np.random.default_rng(seed)
    n_trials = 1000
    t_se = np.array([float(cp_upper(int(rng.binomial(m_es_pool, true_rk)), m_es_pool, DELTA)) for _ in range(n_trials)])
    w_se = float(np.mean(t_se) - true_rk)

    # Optimize stratum allocation fraction f for BOTH Bonferroni Stratified and Exact Stratified under nA + nB <= 1100
    best_bonf = None
    best_exact = None
    for f in (0.02, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70):
        n_a = max(5, int((f * c_tot) / c_a))
        n_b = max(5, int(((1.0 - f) * c_tot) / c_b))
        if n_a + n_b > n1_max:
            sc = n1_max / float(n_a + n_b)
            n_a = max(5, int(n_a * sc))
            n_b = max(5, n1_max - n_a)
        xa = rng.binomial(n_a, rk_a, size=n_trials)
        xb = rng.binomial(n_b, rk_b, size=n_trials)
        ub_bf = np.minimum(1.0, w_a * cp_upper(xa, n_a, DELTA / 2.0) + w_b * cp_upper(xb, n_b, DELTA / 2.0))
        w_bf = float(np.mean(ub_bf) - true_rk)
        if best_bonf is None or w_bf < best_bonf["width"]:
            best_bonf = {"f": f, "n_a": n_a, "n_b": n_b, "width": w_bf, "ratio": w_bf / w_se, "miss": float(np.mean(ub_bf < true_rk - 1e-12))}

        cache = {}
        ub_ex = np.empty(n_trials, dtype=float)
        for i in range(n_trials):
            key = (int(xa[i]), int(xb[i]))
            if key not in cache:
                cache[key] = _exact_stratified_upper(key[0], n_a, key[1], n_b, w_a, DELTA, tol=2e-4)
            ub_ex[i] = cache[key]
        w_ex = float(np.mean(ub_ex) - true_rk)
        if best_exact is None or w_ex < best_exact["width"]:
            best_exact = {"f": f, "n_a": n_a, "n_b": n_b, "width": w_ex, "ratio": w_ex / w_se, "miss": float(np.mean(ub_ex < true_rk - 1e-12))}

    return {
        "stratum": f"({w_a:.2f}, {f_a:.3f}, eps={eps:g})",
        "true_rk": float(true_rk),
        "m_es_pool": m_es_pool,
        "bonf_strat": best_bonf,
        "exact_strat": best_exact,
    }


# ---------------------------------------------------------------------------
# Part C: True-WOR real_exp2_perm + Hard-Cap Checks on polar_80_20 & real_exp2
# ---------------------------------------------------------------------------

def _real_perm_r5() -> dict:
    J = np.load(REAL_MAT_PATH)["J"]
    s = J.sum(axis=1).astype(int)
    true_rk = float((s > 0).mean())
    k, c_tot, n1_max = 64, 10000.0, 1100

    def es_wor(si: int, g: int) -> float:
        return float(sum(math.comb(64 - si, t) / math.comb(64, t) for t in range(g) if t <= 64 - si))

    c_es_wor = float(np.mean([es_wor(int(si), k) for si in s]))  # exact WOR full mean cost ~ 34.76
    _ = _exact_beta_ref  # imported helper available if needed

    m_es_wor = min(n1_max, int(c_tot / c_es_wor))       # ~ 287 (realizes ~99.8% cost)
    m_es_worst = min(n1_max, int(c_tot / float(k)))     # 156 (law-agnostic worst-case!)

    rng = np.random.default_rng(4501)
    n_trials = 1000

    def first1(M: np.ndarray) -> np.ndarray:
        has = np.any(M == 1, axis=1)
        return np.where(has, np.argmax(M == 1, axis=1) + 1, M.shape[1] + 1)

    def draw_rows(n: int) -> np.ndarray:
        return rng.permuted(J[rng.integers(0, len(J), size=n)], axis=1)

    ubs = {m: [] for m in ("SubES_WOR", "SubES_Worst156", "Fixed_Worst_625_125", "Fixed_PostHoc_625_184", "Fixed_HardCap_625_125")}
    costs = {m: [] for m in ubs}
    max_costs = {m: 0.0 for m in ubs}
    cache = {}
    for _ in range(n_trials):
        t_wor = first1(draw_rows(m_es_wor))
        ubs["SubES_WOR"].append(float(cp_upper(int(np.sum(t_wor <= k)), m_es_wor, DELTA)))
        c_tw = float(np.sum(np.minimum(t_wor, k)))
        costs["SubES_WOR"].append(c_tw)
        max_costs["SubES_WOR"] = max(max_costs["SubES_WOR"], c_tw)

        t_w = first1(draw_rows(m_es_worst))
        ubs["SubES_Worst156"].append(float(cp_upper(int(np.sum(t_w <= k)), m_es_worst, DELTA)))
        c_w = float(np.sum(np.minimum(t_w, k)))
        costs["SubES_Worst156"].append(c_w)
        max_costs["SubES_Worst156"] = max(max_costs["SubES_Worst156"], c_w)

        for key_n, (g1, n1, m2), hardcap in (
            ("Fixed_Worst_625_125", (4, 625, 125), False),
            ("Fixed_PostHoc_625_184", (4, 625, 184), False),
            ("Fixed_HardCap_625_125", (4, 625, 125), True),
        ):
            t = first1(draw_rows(n1))
            x1 = int(np.sum(t <= g1))
            cp1 = float(np.sum(np.minimum(t, g1)))
            m2o = min(m2, n1 - x1)
            if m2o > 0:
                ci = np.nonzero(t > g1)[0][:m2o]
                y2_arr = (t[ci] <= k).astype(int)
                c2_arr = (np.minimum(t[ci], k) - g1).astype(float)
                if hardcap:
                    rem = max(0.0, c_tot - cp1)
                    y2_arr, _, cp2 = apply_hard_budget_cap_exact(c2_arr, y2_arr, rem)
                else:
                    cp2 = float(np.sum(c2_arr))
                x2 = int(np.sum(y2_arr))
            else:
                x2, cp2 = 0, 0.0
            ck = (x1, n1, x2, m2)
            if ck not in cache:
                cache[ck] = float(exact_2bin_upper(x1, n1, x2, m2, delta=DELTA, ordering="studentized", tol=1e-4))
            ubs[key_n].append(cache[ck])
            ct = cp1 + cp2
            costs[key_n].append(ct)
            max_costs[key_n] = max(max_costs[key_n], ct)

    w_wor = float(np.mean(np.array(ubs["SubES_WOR"]) - true_rk))
    se_wor = float(np.std(np.array(ubs["SubES_WOR"]) - true_rk, ddof=1) / np.sqrt(n_trials))
    w_wc = float(np.mean(np.array(ubs["SubES_Worst156"]) - true_rk))
    se_wc = float(np.std(np.array(ubs["SubES_Worst156"]) - true_rk, ddof=1) / np.sqrt(n_trials))

    res = {}
    for m, lst in ubs.items():
        arr = np.asarray(lst, dtype=float)
        ws = arr - true_rk
        wm = float(np.mean(ws))
        sem = float(np.std(ws, ddof=1) / np.sqrt(n_trials))
        ratio_wor = wm / w_wor
        rse_wor = float(abs(ratio_wor) * np.hypot(sem / max(abs(wm), 1e-9), se_wor / max(abs(w_wor), 1e-9)))
        ratio_wc = wm / w_wc
        rse_wc = float(abs(ratio_wc) * np.hypot(sem / max(abs(wm), 1e-9), se_wc / max(abs(w_wc), 1e-9)))
        res[m] = {
            "abs_width": wm,
            "ratio_vs_SubES_WOR": float(ratio_wor),
            "rse_vs_WOR": rse_wor,
            "ratio_vs_SubES_Worst156": float(ratio_wc),
            "rse_vs_Worst156": rse_wc,
            "miscoverage": float(np.mean(arr < true_rk - 1e-12)),
            "mean_cost_pct_C": float(100.0 * np.mean(costs[m]) / c_tot),
            "max_cost_pct_C": float(100.0 * max_costs[m] / c_tot),
        }
    return {"true_rk": true_rk, "c_es_wor": c_es_wor, "m_es_wor": m_es_wor, "m_es_worst": m_es_worst, "results": res}


def _hard_cap_polar_worst() -> dict:
    """Test law-agnostic worst-case Fixed (1100, 185) vs SubES (200) and Hard-Capped polar_80_20."""
    spec = {"kind": "polar", "w_hot": 0.20, "p_hot": 0.5, "eps": 0.0}
    k, c_tot, g1, n1, m2 = 256, 51200.0, 4, 1100, 185
    ref = _exact_polar_ref(0.20, 0.5, 0.0, k, g1)
    true_rk = ref["true_rk"]
    m_es_worst = int(c_tot // k)  # 200 (never exceeds C=51200!)
    m_es_ora = min(1100, int(c_tot / ref["c_full_es"]))  # 249
    rng = np.random.default_rng(4601)
    cache = {}
    u_se_w, u_se_o, u_fx, c_fx = [], [], [], []
    for _ in range(1000):
        t_w = _draw_first_hit(_sample_mixture(spec, m_es_worst, rng), k, rng)
        u_se_w.append(float(cp_upper(int(np.sum(t_w <= k)), m_es_worst, DELTA)))
        t_o = _draw_first_hit(_sample_mixture(spec, m_es_ora, rng), k, rng)
        u_se_o.append(float(cp_upper(int(np.sum(t_o <= k)), m_es_ora, DELTA)))

        t = _draw_first_hit(_sample_mixture(spec, n1, rng), k, rng)
        x1 = int(np.sum(t <= g1))
        cp1 = float(np.sum(np.minimum(t, g1)))
        m2o = min(m2, n1 - x1)
        ci = np.nonzero(t > g1)[0][:m2o]
        y2_arr = (t[ci] <= k).astype(int)
        c2_arr = (np.minimum(t[ci], k) - g1).astype(float)
        y2_cap, _, cp2 = apply_hard_budget_cap_exact(c2_arr, y2_arr, max(0.0, c_tot - cp1))
        x2 = int(np.sum(y2_cap))
        ck = (x1, n1, x2, m2)
        if ck not in cache:
            cache[ck] = float(exact_2bin_upper(x1, n1, x2, m2, delta=DELTA, ordering="studentized", tol=1e-4))
        u_fx.append(cache[ck])
        c_fx.append(cp1 + cp2)
    w_w = float(np.mean(np.array(u_se_w) - true_rk))
    w_o = float(np.mean(np.array(u_se_o) - true_rk))
    w_f = float(np.mean(np.array(u_fx) - true_rk))
    return {
        "ratio_vs_SubES_Worst200": float(w_f / w_w),
        "ratio_vs_SubES_Ora249": float(w_f / w_o),
        "max_cost_pct_C": float(100.0 * np.max(c_fx) / c_tot),
        "mean_cost_pct_C": float(100.0 * np.mean(c_fx) / c_tot),
        "miscoverage": float(np.mean(np.array(u_fx) < true_rk - 1e-12)),
    }


# ---------------------------------------------------------------------------
# Part E: Isolated Suffix-Max Smoothing Audit (Same Dense Grid & tol=1e-6)
# ---------------------------------------------------------------------------

def _isolated_suffix_max_audit() -> list[dict]:
    cases = [
        {"label": "(40, 20) @ (0.20, 0.05)", "n1": 40, "m2": 20, "p1": 0.20, "q0": 0.05, "n_draws": 500, "seed": 5201},
        {"label": "(40, 20) @ (0.65, 0.50)", "n1": 40, "m2": 20, "p1": 0.65, "q0": 0.50, "n_draws": 500, "seed": 5202},
        {"label": "(1100, 190) @ polar_80_20", "n1": 1100, "m2": 190, "p1": 0.1875, "q0": 0.01538, "n_draws": 200, "seed": 5203},
    ]
    out = []
    from scipy.special import betainc as sp_betainc

    for c in cases:
        n1, m2, p1, q0 = c["n1"], c["m2"], c["p1"], c["q0"]
        tbl = _exact2bin_precompute(n1, m2, DELTA, "studentized")
        n_main, n_tail, m2_vec = tbl["n_main"], tbl["n_tail"], tbl["m2_vec"]
        log_comb, log_comb_m2 = tbl["log_comb"], tbl["log_comb_m2"]
        rng = np.random.default_rng(c["seed"])

        def solve_grid(x1: int, x2: int, use_suffix: bool, tol: float = 1e-6) -> float:
            if min(m2, n1 - x1) <= 0 or x1 == n1:
                return 1.0
            s_obs = float(tbl["eval_S_row"](x1)[x2])
            mk2_all = np.full(n1 + 1, -1, dtype=int)
            if n_main > 0:
                q0_t = (np.arange(m2 + 1) + 0.5) / (m2 + 1.0)
                p1_t = (np.arange(n_main) + 0.5) / (n1 + 1.0)
                pt, qt = p1_t[:, None], q0_t[None, :]
                est = 1.0 - (1.0 - pt) * (1.0 - qt)
                var = ((1.0 - qt) ** 2) * pt * (1.0 - pt) / n1 + ((1.0 - pt) ** 2) * qt * (1.0 - qt) / m2
                S_blk = np.maximum.accumulate(est + tbl["z_val"] * np.sqrt(np.maximum(var, 0.0)), axis=1)
                mk2_all[:n_main] = np.sum(S_blk <= s_obs + 1e-15, axis=1) - 1
            for k1 in range(n_main, n1):
                mk2_all[k1] = int(np.searchsorted(tbl["eval_S_row"](k1), s_obs + 1e-15, side="right") - 1)
            active = np.nonzero(mk2_all >= 0)[0]
            if len(active) == 0:
                return 0.0
            k_end = int(active[-1])
            mk2_sub = mk2_all[: k_end + 1]
            mk2_main = mk2_sub[: min(n_main, k_end + 1)]
            tail_start = min(n_main, k_end + 1)
            mk2_tail = mk2_sub[tail_start:]
            m2_tail = m2_vec[tail_start : k_end + 1]

            def eval_same_grid(theta: float) -> bool:
                if theta >= 1.0 - 1e-12:
                    return True
                p_grid = np.linspace(0.0, theta, 401)
                q_grid = np.clip(1.0 - (1.0 - theta) / np.maximum(1.0 - p_grid, 1e-15), 0.0, 1.0)
                n_q = len(q_grid)
                G_mat = np.zeros((n_q, k_end + 1), dtype=float)
                if len(mk2_main) > 0:
                    pmf_m2 = _binom_pmf_batch(m2, q_grid, log_comb_m2, m2)
                    cdf = np.hstack([np.zeros((n_q, 1)), np.minimum(np.cumsum(pmf_m2, axis=1), 1.0)])
                    G_mat[:, : len(mk2_main)] = cdf[:, mk2_main + 1]
                if len(mk2_tail) > 0:
                    ge = mk2_tail >= m2_tail
                    lt = (mk2_tail >= 0) & (~ge)
                    G_mat[:, tail_start:][:, ge] = 1.0
                    if np.any(lt):
                        m2_lt = m2_tail[lt]
                        k2_lt = mk2_tail[lt]
                        pos = m2_lt > 0
                        gt = np.ones((n_q, len(m2_lt)), dtype=float)
                        if np.any(pos):
                            gt[:, pos] = sp_betainc((m2_lt[pos] - k2_lt[pos])[None, :], (k2_lt[pos] + 1.0)[None, :], (1.0 - q_grid)[:, None])
                        G_mat[:, tail_start:][:, lt] = gt
                G_use = np.maximum.accumulate(G_mat[:, ::-1], axis=1)[:, ::-1] if use_suffix else G_mat
                pmf1 = _binom_pmf_batch(n1, p_grid, log_comb, k_end)
                return bool(np.max(np.sum(pmf1 * G_use, axis=1)) <= DELTA)

            a, b = 0.0, 1.0
            while b - a > tol:
                m = 0.5 * (a + b)
                if eval_same_grid(m):
                    b = m
                else:
                    a = m
            return float(b)

        c_b, c_gs, c_gn = {}, {}, {}
        u_bnb, u_gs, u_gn = [], [], []
        for _ in range(c["n_draws"]):
            x1 = int(rng.binomial(n1, p1))
            m2o = min(m2, n1 - x1)
            x2 = int(rng.binomial(m2o, q0)) if m2o > 0 else 0
            if (x1, x2) not in c_b:
                c_b[(x1, x2)] = float(exact_2bin_upper(x1, n1, x2, m2, delta=DELTA, ordering="studentized", tol=1e-6))
                c_gs[(x1, x2)] = solve_grid(x1, x2, True, tol=1e-6)
                c_gn[(x1, x2)] = solve_grid(x1, x2, False, tol=1e-6)
            u_bnb.append(c_b[(x1, x2)])
            u_gs.append(c_gs[(x1, x2)])
            u_gn.append(c_gn[(x1, x2)])
        pure_diff = np.array(u_gs) - np.array(u_gn)
        bnb_slack = np.array(u_bnb) - np.array(u_gs)
        out.append({
            "label": c["label"],
            "pure_suffix_mean_diff": float(np.mean(pure_diff)),
            "pure_suffix_max_diff": float(np.max(pure_diff)),
            "bnb_vs_401grid_mean_diff": float(np.mean(bnb_slack)),
            "bnb_vs_401grid_max_diff": float(np.max(bnb_slack)),
        })
    return out


# ---------------------------------------------------------------------------
# Part F: 10,000-Trial/Split Screening Audit (Resolving M7 & M8)
# ---------------------------------------------------------------------------

def _screening_audit_10k(name: str, n1_v: int, m2_v: int, n1_s: int, m2_s: int,
                         bmax_s: np.ndarray, bmax_v: np.ndarray, n_trials: int = 10000, seed: int = 9500) -> dict:
    rng = np.random.default_rng(seed)
    tau = 0.25
    p1 = rng.uniform(0.05, 0.24, size=n_trials)
    q0 = rng.uniform(0.02, 0.20, size=n_trials)
    r_true = 1.0 - (1.0 - p1) * (1.0 - q0)
    unsafe_mask = r_true > tau + 1e-12

    x1_v = rng.binomial(n1_v, p1)
    m2_vo = np.minimum(m2_v, n1_v - x1_v)
    x2_v = np.where(m2_vo > 0, rng.binomial(np.maximum(m2_vo, 1), q0), 0)

    x1_s = rng.binomial(n1_s, p1)
    m2_so = np.minimum(m2_s, n1_s - x1_s)
    x2_s = np.where(m2_so > 0, rng.binomial(np.maximum(m2_so, 1), q0), 0)
    ds_pass = (x2_s <= bmax_s[x1_s]).astype(int)

    val_cache: dict[tuple[int, int], float] = {}
    val_ub = np.empty(n_trials, dtype=float)
    for i in range(n_trials):
        kv = (int(x1_v[i]), int(x2_v[i]))
        if kv not in val_cache:
            val_cache[kv] = float(exact_2bin_upper(kv[0], n1_v, kv[1], m2_v, delta=DELTA, ordering="studentized", tol=1e-4))
        val_ub[i] = val_cache[kv]

    p1_hat = x1_v / float(n1_v)
    q0_hat = np.where(m2_vo > 0, x2_v / np.maximum(m2_vo, 1), 0.0)
    r_hat = 1.0 - (1.0 - p1_hat) * (1.0 - q0_hat)
    a_plug = np.rint(p1_hat * n1_s).astype(int)
    m2_po = np.minimum(m2_s, n1_s - a_plug)
    b_plug = np.minimum(m2_po, np.rint(q0_hat * m2_po).astype(int))
    plug_cache: dict[tuple[int, int], float] = {}
    ub_plug = np.empty(n_trials, dtype=float)
    for i in range(n_trials):
        kp = (int(a_plug[i]), int(b_plug[i]))
        if kp not in plug_cache:
            plug_cache[kp] = float(exact_2bin_upper(kp[0], n1_s, kp[1], m2_s, delta=DELTA, ordering="studentized", tol=1e-4))
        ub_plug[i] = plug_cache[kp]
    ub_plug_2x = r_hat + 2.0 * np.maximum(ub_plug - r_hat, 0.0)
    kappa_score = np.where(ub_plug > r_hat + 1e-9, (tau - r_hat) / (ub_plug - r_hat), np.where(r_hat <= tau, 1e9, -1e9))

    n_boot = 250
    probs = np.empty(n_trials, dtype=float)
    for i in range(n_trials):
        p1_d = rng.beta(int(x1_v[i]) + 0.5, n1_v - int(x1_v[i]) + 0.5, size=n_boot)
        q0_d = rng.beta(int(x2_v[i]) + 0.5, max(int(m2_vo[i]) - int(x2_v[i]), 0) + 0.5, size=n_boot)
        xs1 = rng.binomial(n1_s, p1_d)
        ms2 = np.minimum(m2_s, n1_s - xs1)
        xs2 = np.where(ms2 > 0, rng.binomial(np.maximum(ms2, 1), q0_d), 0)
        probs[i] = float(np.mean(xs2 <= bmax_s[xs1]))

    masks = {
        "Naive_ValUB_le_0.25": (x2_v <= bmax_v[x1_v]),
        "Naive_ValUB_fixed_0.203": (val_ub <= 0.203125 + 1e-12),
        "Plugin_Seldonian_2x": (ub_plug_2x <= tau + 1e-12),
        "BetaPost_ge_0.90": (probs >= 0.90 - 1e-12),
    }
    n_unsafe = int(np.sum(unsafe_mask))
    rules_out = {}
    for rname, mask in masks.items():
        na = int(np.sum(mask))
        n_pass = int(np.sum(ds_pass[mask])) if na > 0 else 0
        n_nsf = na - n_pass
        ci = cp_two_sided_ci(n_nsf, na) if na > 0 else (0.0, 1.0)
        fc_cnt = int(np.sum(mask & (ds_pass == 1) & unsafe_mask))
        rules_out[rname] = {
            "n_accept": na,
            "accept_rate": float(na / n_trials),
            "n_pass": n_pass,
            "n_nsf": n_nsf,
            "nsf_rate": float(n_nsf / na) if na > 0 else None,
            "nsf_ci_95": [float(ci[0]), float(ci[1])],
            "n_false_cert_gt_tau": fc_cnt,
            "false_cert_rate_given_unsafe": float(fc_cnt / max(n_unsafe, 1)),
        }

    rng_bs = np.random.default_rng(seed + 500)
    def paired_diff(m_a: np.ndarray, m_b: np.ndarray) -> dict:
        idx_b = rng_bs.integers(0, n_trials, size=(2000, n_trials))
        nsf_vec = (1 - ds_pass)[idx_b]
        num_a = np.sum(m_a[idx_b] * nsf_vec, axis=1)
        den_a = np.maximum(np.sum(m_a[idx_b], axis=1), 1)
        num_b = np.sum(m_b[idx_b] * nsf_vec, axis=1)
        den_b = np.maximum(np.sum(m_b[idx_b], axis=1), 1)
        diffs = num_a / den_a - num_b / den_b
        obs_diff = float(np.sum(m_a * (1 - ds_pass)) / max(np.sum(m_a), 1) - np.sum(m_b * (1 - ds_pass)) / max(np.sum(m_b), 1))
        p_2s = float(min(1.0, 2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0))))
        return {"betapost_minus_rule_pp": float(100.0 * obs_diff), "paired_boot_p": p_2s}

    matched = []
    for target_acc in (0.05, 0.10, 0.15, 0.20):
        k_top = int(round(target_acc * n_trials))
        row_m = {"accept_rate": target_acc}
        for label, score in (("BetaPost", -probs), ("Plugin_Kappa", -kappa_score), ("Naive_ValUB", val_ub)):
            sel = np.argsort(score, kind="mergesort")[:k_top]
            row_m[label] = float((k_top - int(np.sum(ds_pass[sel]))) / k_top)
        matched.append(row_m)

    return {
        "split": name,
        "n_trials": n_trials,
        "n_unsafe_true_gt_tau": n_unsafe,
        "rules": rules_out,
        "betapost_minus_naive203": paired_diff(masks["BetaPost_ge_0.90"], masks["Naive_ValUB_fixed_0.203"]),
        "betapost_minus_plugin2x": paired_diff(masks["BetaPost_ge_0.90"], masks["Plugin_Seldonian_2x"]),
        "matched_curves": matched,
    }


def main() -> None:
    if "--part-c-only" in sys.argv and OUT_PATH.exists():
        data = json.loads(OUT_PATH.read_text())
        data["part_c_real_perm_wor"] = _real_perm_r5()
        data["part_c_hard_cap_polar_worst"] = _hard_cap_polar_worst()
        OUT_PATH.write_text(json.dumps(data, indent=2))
        print(f"[r5_fixes] Updated Part C in {OUT_PATH}", flush=True)
        return
    t0 = time.time()
    n_workers = min(8, os.cpu_count() or 4)
    print("[r5_fixes] Starting Parts A-F exact & baseline recomputations...", flush=True)

    exact_cells = [
        {"cell_id": "polar_80_20_256", "kind": "polar", "w_hot": 0.20, "p_hot": 0.5, "eps": 0.0, "k": 256, "C": 51200.0, "tol": 1e-5},
        {"cell_id": "polar_70_30_256", "kind": "polar", "w_hot": 0.30, "p_hot": 0.5, "eps": 0.0, "k": 256, "C": 51200.0, "tol": 1e-5},
        {"cell_id": "polar_95_05_256", "kind": "polar", "w_hot": 0.05, "p_hot": 0.5, "eps": 0.0, "k": 256, "C": 51200.0, "tol": 1e-5},
        {"cell_id": "polar_80_20_1024", "kind": "polar", "w_hot": 0.20, "p_hot": 0.5, "eps": 0.0, "k": 1024, "C": 60000.0, "tol": 1e-5},
        {"cell_id": "polar_98_02_256", "kind": "polar", "w_hot": 0.02, "p_hot": 0.5, "eps": 0.0, "k": 256, "C": 51200.0, "tol": 1e-4},
        {"cell_id": "polar_99_01_256", "kind": "polar", "w_hot": 0.01, "p_hot": 0.5, "eps": 0.0, "k": 256, "C": 51200.0, "tol": 1e-4},
        {"cell_id": "polar_995_005_256", "kind": "polar", "w_hot": 0.005, "p_hot": 0.5, "eps": 0.0, "k": 256, "C": 51200.0, "tol": 1e-4},
        {"cell_id": "polar_80_20_eps1e4", "kind": "polar", "w_hot": 0.20, "p_hot": 0.5, "eps": 1e-4, "k": 256, "C": 51200.0, "tol": 1e-5, "full_methods": False},
        {"cell_id": "polar_80_20_eps3e4", "kind": "polar", "w_hot": 0.20, "p_hot": 0.5, "eps": 3e-4, "k": 256, "C": 51200.0, "tol": 1e-5, "full_methods": False},
        {"cell_id": "asym_0.20_0.005_r40", "kind": "asym", "p1": 0.20, "q0": 0.005, "r": 40.0, "C": 4000.0, "tol": 1e-4},
        {"cell_id": "asym_0.20_0.005_r100", "kind": "asym", "p1": 0.20, "q0": 0.005, "r": 100.0, "C": 4000.0, "tol": 1e-4, "full_methods": False},
        {"cell_id": "asym_0.30_0.010_r40", "kind": "asym", "p1": 0.30, "q0": 0.010, "r": 40.0, "C": 4000.0, "tol": 1e-4, "full_methods": False},
        {"cell_id": "asym_0.30_0.100_r40", "kind": "asym", "p1": 0.30, "q0": 0.100, "r": 40.0, "C": 4000.0, "tol": 1e-4},
    ]

    bb_tasks = [
        {"cell_id": "polar_80_20_256", "kind": "polar", "w_hot": 0.20, "p_hot": 0.5, "eps": 0.0, "k": 256, "C": 51200.0, "seed": 6101},
        {"cell_id": "polar_70_30_256", "kind": "polar", "w_hot": 0.30, "p_hot": 0.5, "eps": 0.0, "k": 256, "C": 51200.0, "seed": 6102},
        {"cell_id": "polar_95_05_256", "kind": "polar", "w_hot": 0.05, "p_hot": 0.5, "eps": 0.0, "k": 256, "C": 51200.0, "seed": 6103},
        {"cell_id": "polar_80_20_1024", "kind": "polar", "w_hot": 0.20, "p_hot": 0.5, "eps": 0.0, "k": 1024, "C": 60000.0, "seed": 6104},
        {"cell_id": "asym_0.20_0.005_r40", "kind": "asym", "p1": 0.20, "q0": 0.005, "r": 40.0, "C": 4000.0, "seed": 6105},
        {"cell_id": "asym_0.30_0.100_r40", "kind": "asym", "p1": 0.30, "q0": 0.100, "r": 40.0, "C": 4000.0, "seed": 6106},
    ]

    strat_tasks = [
        {"w_a": 0.20, "f_a": 1.000, "eps": 0.0, "seed": 7101},
        {"w_a": 0.20, "f_a": 1.000, "eps": 1e-4, "seed": 7102},
        {"w_a": 0.30, "f_a": 0.667, "eps": 0.0, "seed": 7103},
        {"w_a": 0.40, "f_a": 0.500, "eps": 1e-4, "seed": 7104},
        {"w_a": 0.60, "f_a": 0.333, "eps": 1e-4, "seed": 7105},
    ]

    # Exact P(R > 0.25) under Unif(0.05, 0.24) x Unif(0.02, 0.20)
    p1_num = np.linspace(0.05, 0.24, 100001)
    q0_cut = np.clip((0.25 - p1_num) / (1.0 - p1_num), 0.02, 0.20)
    exact_p_unsafe = float(np.mean((0.20 - q0_cut) / 0.18))

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        f_exact = [ex.submit(_exact_cell_worker, c) for c in exact_cells]
        f_bb = [ex.submit(_bb_wilson_worker, t) for t in bb_tasks]
        f_st = [ex.submit(_exact_stratified_table2b_worker, t) for t in strat_tasks]
        f_rp = ex.submit(_real_perm_r5)
        f_hp = ex.submit(_hard_cap_polar_worst)
        f_sf = ex.submit(_isolated_suffix_max_audit)
        bmax_futs = {d: ex.submit(_precompute_bmax_table, d[0], d[1], 0.25, 1e-4) for d in [(400, 80), (600, 120), (200, 40), (1000, 200)]}

        exact_res = [f.result() for f in f_exact]
        print(f"  [pool] Part A exact summations done ({time.time() - t0:.1f}s)", flush=True)
        bb_res = [f.result() for f in f_bb]
        st_res = [f.result() for f in f_st]
        print(f"  [pool] Part B Berger-Boos/Wilson + Exact Stratified done ({time.time() - t0:.1f}s)", flush=True)
        rp_res = f_rp.result()
        hp_res = f_hp.result()
        sf_res = f_sf.result()
        bmax_map = {d: fut.result() for d, fut in bmax_futs.items()}
        print(f"  [pool] Parts C & E done ({time.time() - t0:.1f}s); running 10k Table 3B audit...", flush=True)

    scr_10k = {
        "main_400_to_600": _screening_audit_10k("main_400_to_600", 400, 80, 600, 120, bmax_map[(600, 120)], bmax_map[(400, 80)], 10000, 9501),
        "tight_400_to_200": _screening_audit_10k("tight_400_to_200", 400, 80, 200, 40, bmax_map[(200, 40)], bmax_map[(400, 80)], 10000, 9502),
        "large_200_to_1000": _screening_audit_10k("large_200_to_1000", 200, 40, 1000, 200, bmax_map[(1000, 200)], bmax_map[(200, 40)], 10000, 9503),
    }

    out = {
        "elapsed_sec": float(time.time() - t0),
        "exact_prior_p_unsafe": exact_p_unsafe,
        "part_a_exact_cells": exact_res,
        "part_b_berger_boos_wilson": bb_res,
        "part_b_exact_stratified": st_res,
        "part_c_real_perm_wor": rp_res,
        "part_c_hard_cap_polar_worst": hp_res,
        "part_e_isolated_suffix_max": sf_res,
        "part_f_screening_10k": scr_10k,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"[r5_fixes] Saved {OUT_PATH} in {out['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
