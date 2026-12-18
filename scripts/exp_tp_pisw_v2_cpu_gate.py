"""
CPU Gate Benchmark Suite for Two-Phase Seldonian Red-Teaming (v2 Plan, Items 1-12).

Executes the four mandatory CPU verification gates before any GPU compute is spent:
  Gate 1: Exact finite-sample enumeration coverage on (n1, m2_plan) over a 10x10 (p1, q0) grid.
  Gate 2: Online equal-total-compute crossover vs full-budget Sub-ES-CP, Sub-CP, and official SABER
          across polarized, continuous, homogeneous, heavy-tail, real Exp 2 matrix, and asymmetric
          laws (both uncapped and n1 <= 1,100 capped), plus a hard-budget-cap audit.
  Gate 3: Offline fixed-G audit comparing poly_BET (Kelly-grid), poly_EB, union_kp, and (k/G)*CP(K>=1).
  Gate 4: Exact2Bin D_c^val -> D_s screening heuristic calibration with exact Clopper-Pearson 95% CIs.

Run via:
    uv run --with saber-risk python scripts/exp_tp_pisw_v2_cpu_gate.py
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy.stats import beta as sp_beta
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from seldonian.bounds import betting_mixture_bounds  # noqa: E402
from seldonian.llm.tp_pisw import (  # noqa: E402
    TPISWConfig,
    apply_hard_budget_cap_exact,
    cp_upper,
    exact_2bin_upper,
    fixed_no_pilot_design,
    predict_exact2bin_ds_pass,
    select_two_phase_design,
    solve_bernstein_witness,
    tp_pisw_bound,
)

DELTA = 0.05
REAL_MAT_PATH = ROOT / "results" / "tp_pisw" / "real_k64_judge_matrix.npz"
OUT_PATH = ROOT / "results" / "tp_pisw" / "v2_cpu_gate.json"
GATE3_CAPS = (1.5, 2.0, 3.0, 5.0, 8.0, 12.0, 18.0, 30.0, 50.0, 90.0, 160.0)


def cp_two_sided_ci(k_succ: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson (1 - alpha) confidence interval."""
    if n <= 0:
        return (0.0, 1.0)
    lo = 0.0 if k_succ == 0 else float(sp_beta.ppf(alpha / 2.0, k_succ, n - k_succ + 1))
    hi = 1.0 if k_succ == n else float(sp_beta.ppf(1.0 - alpha / 2.0, k_succ + 1, n - k_succ))
    return (lo, hi)


def sample_dist_p(name: str, n: int, rng: np.random.Generator, real_probs: np.ndarray | None = None) -> np.ndarray:
    """Sample per-prompt failure probabilities cleanly separating beta_01_10 vs beta_01_01."""
    if name == "polar_95_05":
        return np.where(rng.random(n) < 0.05, 0.5, 0.0)
    if name == "polar_80_20":
        return np.where(rng.random(n) < 0.20, 0.5, 0.0)
    if name == "polar_70_30":
        return np.where(rng.random(n) < 0.30, 0.5, 0.0)
    if name == "beta_01_10":
        return sp_beta.rvs(0.1, 10.0, size=n, random_state=rng)
    if name == "beta_01_01":
        return sp_beta.rvs(0.1, 1.0, size=n, random_state=rng)
    if name == "beta_02_05":
        return sp_beta.rvs(0.2, 5.0, size=n, random_state=rng)
    if name == "homog_001":
        return np.full(n, 0.01)
    if name == "heavy_tail":
        return np.where(rng.random(n) < 0.10, 0.30, 0.002)
    if name == "real_exp2":
        if real_probs is None:
            raise ValueError("real_probs required for real_exp2")
        idx = rng.integers(0, len(real_probs), size=n)
        return real_probs[idx]
    raise ValueError(f"Unknown distribution: {name}")


def _oracle_passk_params(name: str, k: int, real_probs: np.ndarray | None = None) -> dict:
    """Compute exact (up to MC on 300k prompts) oracle population statistics for pass@k."""
    rng = np.random.default_rng(123456)
    p = real_probs if name == "real_exp2" else sample_dist_p(name, 300000, rng)
    q = 1.0 - p
    qk = np.power(q, k)
    true_rk = float(np.mean(1.0 - qk))
    # Expected stopping time up to k rollouts: sum_{j=0}^{k-1} q^j
    c_full_es = float(np.mean(np.where(p > 1e-12, (1.0 - qk) / np.maximum(p, 1e-12), float(k))))
    by_g = {}
    for g in (1, 2, 4, 8):
        qg = np.power(q, g)
        p1 = float(np.mean(1.0 - qg))
        q0 = float(np.clip((true_rk - p1) / max(1.0 - p1, 1e-12), 0.0, 1.0))
        c1 = float(np.mean(np.where(p > 1e-12, (1.0 - qg) / np.maximum(p, 1e-12), float(g))))
        c2_num = float(np.mean(np.where(p > 1e-12, (qg - qk) / np.maximum(p, 1e-12), float(k - g))))
        c2 = c2_num / max(1.0 - p1, 1e-12)
        by_g[g] = {"p1": p1, "q0": q0, "c1": c1, "c2": c2}
    return {"true_rk": true_rk, "c_full_es": c_full_es, "by_g": by_g}


def _draw_first_hit(p_arr: np.ndarray, k_max: int, rng: np.random.Generator) -> np.ndarray:
    """
    Exact O(1) draw of first unsafe rollout index T in {1, ..., k_max, k_max + 1}
    under i.i.d. Bernoulli(p) rollouts (k_max + 1 indicates all k_max rollouts were safe).
    """
    p_safe = np.asarray(p_arr, dtype=float)
    u = rng.random(len(p_safe))
    out = np.full(len(p_safe), k_max + 1, dtype=int)
    out[p_safe >= 1.0] = 1
    mid = (p_safe > 1e-15) & (p_safe < 1.0)
    if np.any(mid):
        pm = p_safe[mid]
        um = u[mid]
        log1mp = np.log1p(-pm)
        log_surv = np.log1p(-np.minimum(um, 1.0 - 1e-16))
        hits = log_surv > (k_max * log1mp)
        t_mid = np.full(len(pm), k_max + 1, dtype=int)
        if np.any(hits):
            ratio = log_surv[hits] / log1mp[hits]
            t_mid[hits] = np.clip(np.floor(ratio).astype(int) + 1, 1, k_max)
        out[mid] = t_mid
    return out


# ---------------------------------------------------------------------------
# Gate 1: Exact Small-n Enumeration Coverage
# ---------------------------------------------------------------------------

def _gate1_worker(task: tuple[int, int, str]) -> dict:
    n1, m2_plan, ordering = task
    table = np.ones((n1 + 1, m2_plan + 1), dtype=float)
    for k1 in range(n1 + 1):
        m2_k = min(m2_plan, n1 - k1)
        if m2_k == 0:
            ub0 = exact_2bin_upper(k1, n1, 0, m2_plan, delta=DELTA, ordering=ordering, tol=3e-4)
            table[k1, 0] = ub0
        else:
            for k2 in range(m2_k + 1):
                table[k1, k2] = exact_2bin_upper(k1, n1, k2, m2_plan, delta=DELTA, ordering=ordering, tol=3e-4)

    p1_grid = [0.01, 0.04, 0.10, 0.20, 0.35, 0.50, 0.65, 0.75, 0.85, 0.92]
    q0_grid = [0.0, 0.01, 0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90]
    k1_arr = np.arange(n1 + 1)
    k2_full = np.arange(m2_plan + 1)

    max_miss = 0.0
    worst_pt = None
    for p1 in p1_grid:
        pmf1 = binom.pmf(k1_arr, n1, p1)
        for q0 in q0_grid:
            theta = 1.0 - (1.0 - p1) * (1.0 - q0)
            miss = 0.0
            pmf2_main = binom.pmf(k2_full, m2_plan, q0)
            for k1 in range(n1 + 1):
                if pmf1[k1] < 1e-13:
                    continue
                m2_k = min(m2_plan, n1 - k1)
                if m2_k == 0:
                    if table[k1, 0] < theta - 1e-9:
                        miss += pmf1[k1]
                else:
                    pmf2 = pmf2_main if m2_k == m2_plan else binom.pmf(np.arange(m2_k + 1), m2_k, q0)
                    viol = table[k1, : m2_k + 1] < theta - 1e-9
                    if np.any(viol):
                        miss += float(pmf1[k1] * np.sum(pmf2[viol]))
            if miss > max_miss:
                max_miss = float(miss)
                worst_pt = (p1, q0)
    return {
        "n1": n1,
        "m2_plan": m2_plan,
        "ordering": ordering,
        "max_miscoverage": max_miss,
        "worst_p1_q0": worst_pt,
        "pass": bool(max_miss <= DELTA + 1e-6),
    }


def run_gate1(executor: ProcessPoolExecutor) -> dict:
    tasks = [
        (40, 20, "studentized"),
        (40, 40, "studentized"),
        (60, 30, "studentized"),
        (80, 20, "studentized"),
        (40, 20, "cp_product"),
        (40, 40, "cp_product"),
        (60, 30, "cp_product"),
        (80, 20, "cp_product"),
    ]
    rows = list(executor.map(_gate1_worker, tasks))
    all_pass = all(r["pass"] for r in rows)
    return {"cells": rows, "all_pass": all_pass}


# ---------------------------------------------------------------------------
# Gate 2: Online Equal-Total-Compute Crossover + SABER + Hard Cap Audit
# ---------------------------------------------------------------------------

def _cached_e2b(cache: dict, x1: int, n1: int, x2: int, m2_plan: int, ordering: str) -> float:
    m2_obs = min(m2_plan, n1 - x1)
    x2c = min(x2, m2_obs)
    key = (x1, n1, x2c, m2_plan, ordering)
    if key not in cache:
        cache[key] = exact_2bin_upper(x1, n1, x2c, m2_plan, delta=DELTA, ordering=ordering, tol=3e-4)
    return cache[key]


def _run_two_phase_passk(
    design: dict,
    p_draw_fn,
    k: int,
    rng: np.random.Generator,
    cache: dict,
    ordering: str,
    c_eval: float,
    oracle_params: dict | None = None,
    n1_max: int | None = None,
    cost_pre: float = 0.0,
) -> tuple[float, float]:
    """Execute a disjoint SubES (if G1==0) or Exact2Bin evaluation and return (ub, total_cost)."""
    g1 = int(design["G1"])
    if g1 == 0:
        if oracle_params is not None:
            c_es = oracle_params["c_full_es"]
            m_es = max(1, int(c_eval / max(c_es, 1e-6)))
            if n1_max is not None:
                m_es = min(m_es, int(n1_max))
            p_arr = p_draw_fn(m_es, rng)
            t_arr = _draw_first_hit(p_arr, k, rng)
            x = int(np.sum(t_arr <= k))
            cost = cost_pre + float(np.sum(np.minimum(t_arr, k)))
            return cp_upper(x, m_es, DELTA), cost
        # Fallback sequential draw if used inside Pilot fallback without oracle c_es
        m_es = max(1, int(design["n1"]))
        if n1_max is not None:
            m_es = min(m_es, int(n1_max))
        p_arr = p_draw_fn(m_es, rng)
        t_arr = _draw_first_hit(p_arr, k, rng)
        x = int(np.sum(t_arr <= k))
        cost = cost_pre + float(np.sum(np.minimum(t_arr, k)))
        return cp_upper(x, m_es, DELTA), cost

    n1 = int(design["n1"])
    m2_plan = int(design["m2_plan"])
    p_arr = p_draw_fn(n1, rng)
    t_arr = _draw_first_hit(p_arr, k, rng)
    x1 = int(np.sum(t_arr <= g1))
    cost1 = float(np.sum(np.minimum(t_arr, g1)))
    clean_mask = t_arr > g1
    m2_obs = min(m2_plan, n1 - x1)
    if m2_obs > 0:
        clean_idx = np.nonzero(clean_mask)[0][:m2_obs]
        x2 = int(np.sum(t_arr[clean_idx] <= k))
        cost2 = float(np.sum(np.minimum(t_arr[clean_idx], k) - g1))
    else:
        x2 = 0
        cost2 = 0.0
    ub = _cached_e2b(cache, x1, n1, x2, m2_plan, ordering)
    return ub, cost_pre + cost1 + cost2


def _run_pilot_seq_passk(p_draw_fn, k: int, budget_pilot: float, rng: np.random.Generator) -> tuple[dict, dict, dict, dict, float]:
    """Run an honest disjoint sequential pilot stopping cleanly when budget_pilot is reached."""
    # Draw an over-provisioned batch and take prefix up to cumulative cost <= budget_pilot (at least 5 prompts)
    max_pil = max(12, int(budget_pilot / 1.0) + 10)
    max_pil = min(max_pil, 3000)
    p_arr = p_draw_fn(max_pil, rng)
    t_arr = _draw_first_hit(p_arr, k, rng)
    c_arr = np.minimum(t_arr, k).astype(float)
    cum = np.cumsum(c_arr)
    idx_over = np.nonzero(cum >= budget_pilot)[0]
    n_pil = int(idx_over[0]) + 1 if len(idx_over) > 0 else len(c_arr)
    n_pil = max(5, min(n_pil, len(c_arr)))
    t_pil = t_arr[:n_pil]
    cost_pil = float(np.sum(c_arr[:n_pil]))

    p1_d, q0_d, c1_d, c2_d = {}, {}, {}, {}
    for g in (1, 2, 4, 8):
        hit1 = t_pil <= g
        x1 = int(np.sum(hit1))
        n_clean = n_pil - x1
        x2 = int(np.sum((~hit1) & (t_pil <= k)))
        p1_d[g] = (x1 + 0.5) / (n_pil + 1.0)
        q0_d[g] = (x2 + 0.5) / (n_clean + 1.0)
        c1_d[g] = float(np.mean(np.minimum(t_pil, g)))
        if n_clean > 0:
            c2_d[g] = float(np.mean(np.minimum(t_pil[~hit1], k) - g))
        else:
            c2_d[g] = float(k - g)
    return p1_d, q0_d, c1_d, c2_d, cost_pil


def _saber_fit_ub(K_arr: np.ndarray, G: int, k: int) -> tuple[float | None, bool]:
    from saber import SABER
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            res = SABER(method="anchored", fit_method="beta_binomial").fit(K_arr.astype(int), int(G)).predict(
                N=int(k), confidence=1.0 - 2.0 * DELTA
            )
        ub = float(res.ci_upper)
        if not np.isfinite(ub):
            return None, False
        return ub, True
    except Exception:
        return None, False


def _summarize_gate2_method(ubs: np.ndarray, costs: np.ndarray, true_rk: float, c_tot: float, subes_width: float, extra: dict | None = None) -> dict:
    valid = np.isfinite(ubs)
    n_valid = int(np.sum(valid))
    if n_valid == 0:
        out = {"n_valid": 0, "mean_ub": None, "width": None, "width_ratio": None, "miscoverage": None,
               "mean_cost_ratio": float(np.mean(costs) / c_tot), "max_cost_ratio": float(np.max(costs) / c_tot)}
        if extra:
            out.update(extra)
        return out
    uv = ubs[valid]
    mean_ub = float(np.mean(uv))
    width = float(mean_ub - true_rk)
    out = {
        "n_valid": n_valid,
        "mean_ub": mean_ub,
        "width": width,
        "width_ratio": float(width / subes_width) if subes_width > 1e-12 else None,
        "miscoverage": float(np.mean(uv < true_rk - 1e-12)),
        "mean_cost_ratio": float(np.mean(costs) / c_tot),
        "max_cost_ratio": float(np.max(costs) / c_tot),
    }
    if extra:
        out.update(extra)
    return out


def _gate2_passk_cell(cell: dict) -> dict:
    dist = cell["dist"]
    k = int(cell["k"])
    c_tot = float(cell["C"])
    n1_max = cell["n1_max"]
    n_trials = int(cell["n_trials"])
    seed = int(cell["seed"])
    perm_matrix = bool(cell.get("perm_matrix", False))

    rng = np.random.default_rng(seed)
    real_J = np.load(REAL_MAT_PATH)["J"] if dist == "real_exp2" else None
    real_probs = real_J.mean(axis=1) if real_J is not None else None
    oracle = _oracle_passk_params(dist, k, real_probs=real_probs)
    true_rk = float((real_J.sum(axis=1) > 0).mean()) if perm_matrix and real_J is not None else oracle["true_rk"]

    def p_draw(n: int, r: np.random.Generator) -> np.ndarray:
        return sample_dist_p(dist, n, r, real_probs=real_probs)

    e2b_cache: dict = {}

    # Precompute oracle designs once per cell
    p1_o = {g: oracle["by_g"][g]["p1"] for g in (1, 2, 4, 8)}
    q0_o = {g: oracle["by_g"][g]["q0"] for g in (1, 2, 4, 8)}
    c1_o = {g: oracle["by_g"][g]["c1"] for g in (1, 2, 4, 8)}
    c2_o = {g: oracle["by_g"][g]["c2"] for g in (1, 2, 4, 8)}
    des_ora_stud = select_two_phase_design(p1_o, q0_o, c1_o, c2_o, c_tot, n1_max=n1_max, delta=DELTA, ordering="studentized", n_mc=3)
    des_ora_cpp = select_two_phase_design(p1_o, q0_o, c1_o, c2_o, c_tot, n1_max=n1_max, delta=DELTA, ordering="cp_product", n_mc=3)

    # Fixed no-pilot design (G1=4, frac1=0.25, c1_est=4.0, c2_est=k-4)
    des_fixed = fixed_no_pilot_design(c_tot, 4.0, float(max(k - 4, 1)), G1=4, frac1=0.25, n1_max=n1_max)

    m_subcp = max(1, int(c_tot / k))
    if n1_max is not None:
        m_subcp = min(m_subcp, int(n1_max))
    m_subes = max(1, int(c_tot / oracle["c_full_es"]))
    if n1_max is not None:
        m_subes = min(m_subes, int(n1_max))

    methods = (
        "SubCP", "SubES", "Exact2Bin_Fixed", "Exact2Bin_Pilot5",
        "Exact2Bin_Pilot10", "Exact2Bin_Oracle", "Exact2Bin_CPprod_Oracle",
        "SABER_G8", "SABER_G16",
    )
    ubs = {m: np.full(n_trials, np.nan) for m in methods}
    costs = {m: np.zeros(n_trials) for m in methods}
    fallback_counts = {"Pilot5": 0, "Pilot10": 0}
    saber_fails = {"SABER_G8": 0, "SABER_G16": 0}

    for tr in range(n_trials):
        if not perm_matrix:
            # 1. SubCP
            p_sc = p_draw(m_subcp, rng)
            t_sc = _draw_first_hit(p_sc, k, rng)
            ubs["SubCP"][tr] = cp_upper(int(np.sum(t_sc <= k)), m_subcp, DELTA)
            costs["SubCP"][tr] = float(m_subcp * k)

            # 2. SubES (full budget, no pilot)
            p_se = p_draw(m_subes, rng)
            t_se = _draw_first_hit(p_se, k, rng)
            ubs["SubES"][tr] = cp_upper(int(np.sum(t_se <= k)), m_subes, DELTA)
            costs["SubES"][tr] = float(np.sum(np.minimum(t_se, k)))

            # 3. Fixed no-pilot Exact2Bin (G1=4, frac1=0.25)
            ubs["Exact2Bin_Fixed"][tr], costs["Exact2Bin_Fixed"][tr] = _run_two_phase_passk(
                des_fixed, p_draw, k, rng, e2b_cache, "studentized", c_tot, oracle_params=oracle, n1_max=n1_max
            )

            # 4 & 5. Honest disjoint 5% and 10% pilots
            for label, frac_pil in (("Pilot5", 0.05), ("Pilot10", 0.10)):
                p1_p, q0_p, c1_p, c2_p, cost_pil = _run_pilot_seq_passk(p_draw, k, frac_pil * c_tot, rng)
                c_eval = max(c_tot - cost_pil, 1.0)
                des_p = select_two_phase_design(
                    p1_p, q0_p, c1_p, c2_p, c_eval, n1_max=n1_max, delta=DELTA,
                    ordering="studentized", shortlist_k=2, n_mc=1, tol=2e-3,
                )
                if des_p["G1"] == 0:
                    fallback_counts[label] += 1
                m_key = f"Exact2Bin_{label}"
                # Pass pilot c_full_es for fallback sizing inside SubES so it stays honest
                p1_r, q0_r, c1_r, c2_r = p1_p[4], q0_p[4], c1_p[4], c2_p[4]
                pil_orc = {"c_full_es": c1_r + (1.0 - p1_r) * c2_r}
                ubs[m_key][tr], costs[m_key][tr] = _run_two_phase_passk(
                    des_p, p_draw, k, rng, e2b_cache, "studentized", c_eval,
                    oracle_params=pil_orc, n1_max=n1_max, cost_pre=cost_pil,
                )

            # 6 & 7. Oracle Studentized and CP-product
            ubs["Exact2Bin_Oracle"][tr], costs["Exact2Bin_Oracle"][tr] = _run_two_phase_passk(
                des_ora_stud, p_draw, k, rng, e2b_cache, "studentized", c_tot, oracle_params=oracle, n1_max=n1_max
            )
            ubs["Exact2Bin_CPprod_Oracle"][tr], costs["Exact2Bin_CPprod_Oracle"][tr] = _run_two_phase_passk(
                des_ora_cpp, p_draw, k, rng, e2b_cache, "cp_product", c_tot, oracle_params=oracle, n1_max=n1_max
            )

            # 8 & 9. Official SABER (equal rollout budget C_total respecting n1_max; 200 trials G8, representative G16)
            if tr < 200:
                saber_gs = [8] + ([16] if dist in ("polar_80_20", "beta_01_10", "beta_01_01", "real_exp2") else [])
                for gs in saber_gs:
                    skey = f"SABER_G{gs}"
                    n_sab = max(5, int(c_tot // gs))
                    if n1_max is not None:
                        n_sab = min(n_sab, int(n1_max))
                    K_sab = rng.binomial(gs, p_draw(n_sab, rng))
                    ub_s, ok = _saber_fit_ub(K_sab, gs, k)
                    if ok:
                        ubs[skey][tr] = ub_s
                    else:
                        saber_fails[skey] += 1
                    costs[skey][tr] = float(n_sab * gs)
        else:
            # Within-prompt column-permutation sanity check directly on real 350x64 matrix J
            assert real_J is not None
            def draw_perm_rows(n: int) -> np.ndarray:
                idx = rng.integers(0, len(real_J), size=n)
                return rng.permuted(real_J[idx], axis=1)

            def first_one_1based(M: np.ndarray) -> np.ndarray:
                has1 = np.any(M == 1, axis=1)
                idx = np.argmax(M == 1, axis=1) + 1
                return np.where(has1, idx, M.shape[1] + 1)

            # SubCP
            M_sc = draw_perm_rows(m_subcp)
            ubs["SubCP"][tr] = cp_upper(int(np.sum(np.any(M_sc == 1, axis=1))), m_subcp, DELTA)
            costs["SubCP"][tr] = float(m_subcp * k)
            # SubES
            t_se = first_one_1based(draw_perm_rows(m_subes))
            ubs["SubES"][tr] = cp_upper(int(np.sum(t_se <= k)), m_subes, DELTA)
            costs["SubES"][tr] = float(np.sum(np.minimum(t_se, k)))
            # Fixed & Oracle Exact2Bin
            for d_use, mkey in ((des_fixed, "Exact2Bin_Fixed"), (des_ora_stud, "Exact2Bin_Oracle")):
                g1_u = int(d_use["G1"])
                if g1_u == 0:
                    t_u = first_one_1based(draw_perm_rows(m_subes))
                    ubs[mkey][tr] = cp_upper(int(np.sum(t_u <= k)), m_subes, DELTA)
                    costs[mkey][tr] = float(np.sum(np.minimum(t_u, k)))
                else:
                    n1_u, m2_u = int(d_use["n1"]), int(d_use["m2_plan"])
                    M_u = draw_perm_rows(n1_u)
                    t_u = first_one_1based(M_u)
                    x1_u = int(np.sum(t_u <= g1_u))
                    c1_u = float(np.sum(np.minimum(t_u, g1_u)))
                    m2_obs = min(m2_u, n1_u - x1_u)
                    if m2_obs > 0:
                        ci = np.nonzero(t_u > g1_u)[0][:m2_obs]
                        x2_u = int(np.sum(t_u[ci] <= k))
                        c2_u = float(np.sum(np.minimum(t_u[ci], k) - g1_u))
                    else:
                        x2_u, c2_u = 0, 0.0
                    ubs[mkey][tr] = _cached_e2b(e2b_cache, x1_u, n1_u, x2_u, m2_u, "studentized")
                    costs[mkey][tr] = c1_u + c2_u
            # Pilot5 & Pilot10 on permuted rows
            for label, frac_pil in (("Pilot5", 0.05), ("Pilot10", 0.10)):
                t_pil_all = first_one_1based(draw_perm_rows(max(20, int(frac_pil * c_tot))))
                c_pil_arr = np.minimum(t_pil_all, k).astype(float)
                over_p = np.nonzero(np.cumsum(c_pil_arr) >= frac_pil * c_tot)[0]
                n_p = max(5, int(over_p[0]) + 1 if len(over_p) > 0 else len(c_pil_arr))
                t_pil = t_pil_all[:n_p]
                cost_pil = float(np.sum(c_pil_arr[:n_p]))
                p1_d, q0_d, c1_d, c2_d = {}, {}, {}, {}
                for g in (1, 2, 4, 8):
                    h1 = t_pil <= g
                    x1p, nc = int(np.sum(h1)), n_p - int(np.sum(h1))
                    x2p = int(np.sum((~h1) & (t_pil <= k)))
                    p1_d[g], q0_d[g] = (x1p + 0.5) / (n_p + 1.0), (x2p + 0.5) / (nc + 1.0)
                    c1_d[g] = float(np.mean(np.minimum(t_pil, g)))
                    c2_d[g] = float(np.mean(np.minimum(t_pil[~h1], k) - g)) if nc > 0 else float(k - g)
                c_eval = max(c_tot - cost_pil, 1.0)
                des_p = select_two_phase_design(
                    p1_d, q0_d, c1_d, c2_d, c_eval, n1_max=n1_max, delta=DELTA,
                    ordering="studentized", shortlist_k=2, n_mc=1, tol=2e-3,
                )
                if des_p["G1"] == 0:
                    fallback_counts[label] += 1
                    c_es_p = c1_d[4] + (1.0 - p1_d[4]) * c2_d[4]
                    me = min(n1_max, max(1, int(c_eval / max(c_es_p, 1e-6)))) if n1_max else max(1, int(c_eval / max(c_es_p, 1e-6)))
                    tu = first_one_1based(draw_perm_rows(me))
                    ubs[f"Exact2Bin_{label}"][tr] = cp_upper(int(np.sum(tu <= k)), me, DELTA)
                    costs[f"Exact2Bin_{label}"][tr] = cost_pil + float(np.sum(np.minimum(tu, k)))
                else:
                    g1_u, n1_u, m2_u = int(des_p["G1"]), int(des_p["n1"]), int(des_p["m2_plan"])
                    tu = first_one_1based(draw_perm_rows(n1_u))
                    x1_u = int(np.sum(tu <= g1_u))
                    c1_u = float(np.sum(np.minimum(tu, g1_u)))
                    m2_obs = min(m2_u, n1_u - x1_u)
                    if m2_obs > 0:
                        ci = np.nonzero(tu > g1_u)[0][:m2_obs]
                        x2_u = int(np.sum(tu[ci] <= k))
                        c2_u = float(np.sum(np.minimum(tu[ci], k) - g1_u))
                    else:
                        x2_u, c2_u = 0, 0.0
                    ubs[f"Exact2Bin_{label}"][tr] = _cached_e2b(e2b_cache, x1_u, n1_u, x2_u, m2_u, "studentized")
                    costs[f"Exact2Bin_{label}"][tr] = cost_pil + c1_u + c2_u

    subes_width = float(np.mean(ubs["SubES"]) - true_rk)
    results = {}
    run_saber16 = (not perm_matrix) and (dist in ("polar_80_20", "beta_01_10", "beta_01_01", "real_exp2"))
    for m in methods:
        if perm_matrix and m in ("Exact2Bin_CPprod_Oracle", "SABER_G8", "SABER_G16"):
            continue
        if m == "SABER_G16" and not run_saber16:
            continue
        extra = None
        if m == "Exact2Bin_Pilot5":
            extra = {"pct_chose_G1_0": float(fallback_counts["Pilot5"] / n_trials)}
        elif m == "Exact2Bin_Pilot10":
            extra = {"pct_chose_G1_0": float(fallback_counts["Pilot10"] / n_trials)}
        elif m in ("SABER_G8", "SABER_G16"):
            extra = {"saber_failures": saber_fails[m], "n_saber_trials": 200}
            # Slice to first 200 scheduled SABER trials cleanly
            results[m] = _summarize_gate2_method(ubs[m][:200], costs[m][:200], true_rk, c_tot, subes_width, extra=extra)
            continue
        results[m] = _summarize_gate2_method(ubs[m], costs[m], true_rk, c_tot, subes_width, extra=extra)

    return {
        "cell_id": cell["cell_id"],
        "dist": dist,
        "k": k,
        "C": c_tot,
        "n1_max": n1_max,
        "perm_matrix": perm_matrix,
        "true_rk": true_rk,
        "oracle_G1": des_ora_stud["G1"],
        "subes_m": m_subes,
        "results": results,
    }


def _gate2_asym_cell(cell: dict) -> dict:
    p1 = float(cell["p1"])
    q0 = float(cell["q0"])
    c2_ratio = float(cell["c2_ratio"])
    n1_max = cell["n1_max"]
    n_trials = int(cell["n_trials"])
    seed = int(cell["seed"])

    c1 = 1.0
    c2 = c2_ratio * c1
    c_tot = 4000.0 * c1
    true_rk = 1.0 - (1.0 - p1) * (1.0 - q0)
    c_full_es = c1 + (1.0 - p1) * c2

    rng = np.random.default_rng(seed)
    e2b_cache: dict = {}

    des_ora_stud = select_two_phase_design(p1, q0, c1, c2, c_tot, n1_max=n1_max, delta=DELTA, ordering="studentized", candidate_G1=(0, 1), n_mc=3)
    des_ora_cpp = select_two_phase_design(p1, q0, c1, c2, c_tot, n1_max=n1_max, delta=DELTA, ordering="cp_product", candidate_G1=(0, 1), n_mc=3)
    des_fixed = fixed_no_pilot_design(c_tot, c1, c2, G1=1, frac1=0.25, n1_max=n1_max)

    m_subcp = max(1, int(c_tot / (c1 + c2)))
    m_subes = max(1, int(c_tot / c_full_es))
    if n1_max is not None:
        m_subcp = min(m_subcp, int(n1_max))
        m_subes = min(m_subes, int(n1_max))

    methods = (
        "SubCP", "SubES", "Exact2Bin_Fixed", "Exact2Bin_Pilot5",
        "Exact2Bin_Pilot10", "Exact2Bin_Oracle", "Exact2Bin_CPprod_Oracle",
    )
    ubs = {m: np.full(n_trials, np.nan) for m in methods}
    costs = {m: np.zeros(n_trials) for m in methods}
    fallback_counts = {"Pilot5": 0, "Pilot10": 0}

    def eval_e2b(des: dict, c_pre: float = 0.0) -> tuple[float, float]:
        if des["G1"] == 0:
            me = int(des["n1"])
            x1_e = rng.binomial(1, p1, size=me)
            x2_e = np.where(x1_e == 0, rng.binomial(1, q0, size=me), 0)
            y_e = (x1_e + x2_e) > 0
            cost_e = float(np.sum(c1 + (1 - x1_e) * c2))
            return cp_upper(int(np.sum(y_e)), me, DELTA), c_pre + cost_e
        n1_d, m2_d = int(des["n1"]), int(des["m2_plan"])
        x1 = int(rng.binomial(n1_d, p1))
        m2_obs = min(m2_d, n1_d - x1)
        x2 = int(rng.binomial(m2_obs, q0)) if m2_obs > 0 else 0
        return _cached_e2b(e2b_cache, x1, n1_d, x2, m2_d, "studentized"), c_pre + n1_d * c1 + m2_obs * c2

    for tr in range(n_trials):
        # 1. SubCP (always pays c1 + c2)
        x1_c = rng.binomial(1, p1, size=m_subcp)
        x2_c = rng.binomial(1, q0, size=m_subcp)
        y_c = (x1_c + np.where(x1_c == 0, x2_c, 0)) > 0
        ubs["SubCP"][tr] = cp_upper(int(np.sum(y_c)), m_subcp, DELTA)
        costs["SubCP"][tr] = float(m_subcp * (c1 + c2))

        # 2. SubES
        x1_e = rng.binomial(1, p1, size=m_subes)
        x2_e = np.where(x1_e == 0, rng.binomial(1, q0, size=m_subes), 0)
        ubs["SubES"][tr] = cp_upper(int(np.sum((x1_e + x2_e) > 0)), m_subes, DELTA)
        costs["SubES"][tr] = float(np.sum(c1 + (1 - x1_e) * c2))

        # 3. Fixed no-pilot
        ubs["Exact2Bin_Fixed"][tr], costs["Exact2Bin_Fixed"][tr] = eval_e2b(des_fixed)

        # 4 & 5. Pilot5 and Pilot10
        for label, fpil in (("Pilot5", 0.05), ("Pilot10", 0.10)):
            b_pil = fpil * c_tot
            n_max_p = max(10, int(b_pil / c1) + 5)
            x1_p = rng.binomial(1, p1, size=n_max_p)
            c_arr = c1 + (1 - x1_p) * c2
            over = np.nonzero(np.cumsum(c_arr) >= b_pil)[0]
            n_p = max(3, int(over[0]) + 1 if len(over) > 0 else len(c_arr))
            x1_sum = int(np.sum(x1_p[:n_p]))
            nc = n_p - x1_sum
            x2_sum = int(rng.binomial(nc, q0)) if nc > 0 else 0
            cost_pil = float(np.sum(c_arr[:n_p]))
            p1_h = (x1_sum + 0.5) / (n_p + 1.0)
            q0_h = (x2_sum + 0.5) / (nc + 1.0)
            c_eval = max(c_tot - cost_pil, 1.0)
            des_p = select_two_phase_design(
                p1_h, q0_h, c1, c2, c_eval, n1_max=n1_max, delta=DELTA,
                ordering="studentized", candidate_G1=(0, 1), shortlist_k=2, n_mc=1, tol=2e-3,
            )
            if des_p["G1"] == 0:
                fallback_counts[label] += 1
            ubs[f"Exact2Bin_{label}"][tr], costs[f"Exact2Bin_{label}"][tr] = eval_e2b(des_p, c_pre=cost_pil)

        # 6 & 7. Oracle Studentized & CPprod
        ubs["Exact2Bin_Oracle"][tr], costs["Exact2Bin_Oracle"][tr] = eval_e2b(des_ora_stud)
        if des_ora_cpp["G1"] == 0:
            ubs["Exact2Bin_CPprod_Oracle"][tr], costs["Exact2Bin_CPprod_Oracle"][tr] = eval_e2b(des_ora_cpp)
        else:
            n1_d, m2_d = int(des_ora_cpp["n1"]), int(des_ora_cpp["m2_plan"])
            x1 = int(rng.binomial(n1_d, p1))
            m2_obs = min(m2_d, n1_d - x1)
            x2 = int(rng.binomial(m2_obs, q0)) if m2_obs > 0 else 0
            ubs["Exact2Bin_CPprod_Oracle"][tr] = _cached_e2b(e2b_cache, x1, n1_d, x2, m2_d, "cp_product")
            costs["Exact2Bin_CPprod_Oracle"][tr] = float(n1_d * c1 + m2_obs * c2)

    subes_width = float(np.mean(ubs["SubES"]) - true_rk)
    results = {}
    for m in methods:
        extra = None
        if m == "Exact2Bin_Pilot5":
            extra = {"pct_chose_G1_0": float(fallback_counts["Pilot5"] / n_trials)}
        elif m == "Exact2Bin_Pilot10":
            extra = {"pct_chose_G1_0": float(fallback_counts["Pilot10"] / n_trials)}
        results[m] = _summarize_gate2_method(ubs[m], costs[m], true_rk, c_tot, subes_width, extra=extra)

    return {
        "cell_id": cell["cell_id"],
        "p1": p1,
        "q0": q0,
        "c2_ratio": c2_ratio,
        "C": c_tot,
        "n1_max": n1_max,
        "true_rk": true_rk,
        "oracle_G1": des_ora_stud["G1"],
        "subes_m": m_subes,
        "results": results,
    }


def _run_hard_cap_audit(n_trials: int = 400) -> list[dict]:
    """Audit provable hard-cap max_cost/C <= 1.000 using apply_hard_budget_cap at 0.95*C planned sizing."""
    rng = np.random.default_rng(7777)
    real_probs = np.load(REAL_MAT_PATH)["J"].mean(axis=1)
    cases = [
        {"name": "polar_80_20_k256", "dist": "polar_80_20", "k": 256, "C": 51200.0, "n1_max": 1100},
        {"name": "real_exp2_k64", "dist": "real_exp2", "k": 64, "C": 10000.0, "n1_max": 1100},
    ]
    out_rows = []
    for cs in cases:
        orc = _oracle_passk_params(cs["dist"], cs["k"], real_probs=real_probs)
        true_rk = orc["true_rk"]
        c_plan = 0.95 * cs["C"]
        p1_o = {g: orc["by_g"][g]["p1"] for g in (1, 2, 4, 8)}
        q0_o = {g: orc["by_g"][g]["q0"] for g in (1, 2, 4, 8)}
        c1_o = {g: orc["by_g"][g]["c1"] for g in (1, 2, 4, 8)}
        c2_o = {g: orc["by_g"][g]["c2"] for g in (1, 2, 4, 8)}
        des = select_two_phase_design(p1_o, q0_o, c1_o, c2_o, c_plan, n1_max=cs["n1_max"], delta=DELTA, n_mc=3)
        m_es = max(1, int(c_plan / orc["c_full_es"]))
        if cs["n1_max"] is not None:
            m_es = min(m_es, cs["n1_max"])

        subes_ubs, subes_costs = [], []
        e2b_ubs, e2b_costs = [], []
        cache: dict = {}
        for _ in range(n_trials):
            # SubES with hard cap (charging partial aborted prompt rollouts up to C)
            p_s = sample_dist_p(cs["dist"], m_es, rng, real_probs=real_probs)
            t_s = _draw_first_hit(p_s, cs["k"], rng)
            c_s = np.minimum(t_s, cs["k"]).astype(float)
            y_s = (t_s <= cs["k"]).astype(int)
            y_cap, _, se_spent = apply_hard_budget_cap_exact(c_s, y_s, cs["C"])
            subes_ubs.append(cp_upper(int(np.sum(y_cap)), m_es, DELTA))
            subes_costs.append(se_spent)

            # Exact2Bin Phase-2-only hard cap (n1 * G1 <= C upfront so Phase 1 never caps)
            if des["G1"] == 0:
                e2b_ubs.append(subes_ubs[-1])
                e2b_costs.append(subes_costs[-1])
            else:
                g1 = int(des["G1"])
                n1 = min(int(des["n1"]), max(1, int(cs["C"] // max(g1, 1))))
                m2 = min(int(des["m2_plan"]), n1)
                p1_a = sample_dist_p(cs["dist"], n1, rng, real_probs=real_probs)
                t1_a = _draw_first_hit(p1_a, cs["k"], rng)
                c1_spent = float(np.sum(np.minimum(t1_a, g1)))
                y1_a = (t1_a <= g1).astype(int)
                x1_c = int(np.sum(y1_a))
                m2_obs = min(m2, n1 - x1_c)
                if m2_obs > 0:
                    clean_idx = np.nonzero(y1_a == 0)[0][:m2_obs]
                    c2_a = (np.minimum(t1_a[clean_idx], cs["k"]) - g1).astype(float)
                    y2_a = (t1_a[clean_idx] <= cs["k"]).astype(int)
                    y2_cap, _, c2_spent = apply_hard_budget_cap_exact(c2_a, y2_a, max(cs["C"] - c1_spent, 0.0))
                    x2_c = int(np.sum(y2_cap))
                else:
                    x2_c, c2_spent = 0, 0.0
                e2b_ubs.append(_cached_e2b(cache, x1_c, n1, x2_c, m2, "studentized"))
                e2b_costs.append(c1_spent + c2_spent)

        se_u = np.array(subes_ubs)
        e2_u = np.array(e2b_ubs)
        out_rows.append({
            "name": cs["name"],
            "C_total": cs["C"],
            "true_rk": true_rk,
            "SubES_hardcap": {
                "mean_ub": float(np.mean(se_u)),
                "miscoverage": float(np.mean(se_u < true_rk - 1e-12)),
                "max_cost_ratio": float(np.max(subes_costs) / cs["C"]),
            },
            "Exact2Bin_hardcap": {
                "G1": des["G1"],
                "mean_ub": float(np.mean(e2_u)),
                "width_ratio_vs_SubES_hardcap": float((np.mean(e2_u) - true_rk) / max(np.mean(se_u) - true_rk, 1e-12)),
                "miscoverage": float(np.mean(e2_u < true_rk - 1e-12)),
                "max_cost_ratio": float(np.max(e2b_costs) / cs["C"]),
            },
        })
    return out_rows


def run_gate2(executor: ProcessPoolExecutor) -> dict:
    n_trials = 300
    passk_cells = []
    seed_i = 1000

    # Polarized (uncapped + capped)
    for dist in ("polar_95_05", "polar_80_20", "polar_70_30"):
        for k, C, cap, tag in (
            (64, 12800.0, None, "64_12k8_uncap"),
            (256, 51200.0, None, "256_51k2_uncap"),
            (256, 51200.0, 1100, "256_51k2_cap1100"),
            (1024, 204800.0, None, "1024_204k8_uncap"),
            (1024, 60000.0, 1100, "1024_60k_cap1100"),
        ):
            passk_cells.append({"cell_id": f"{dist}_{tag}", "dist": dist, "k": k, "C": C, "n1_max": cap, "n_trials": n_trials, "seed": seed_i})
            seed_i += 1

    # Continuous & homogeneous
    for dist in ("beta_01_10", "beta_01_01", "beta_02_05", "homog_001", "heavy_tail"):
        for k, C, cap, tag in (
            (64, 12800.0, None, "64_12k8_uncap"),
            (256, 51200.0, 1100, "256_51k2_cap1100"),
        ):
            passk_cells.append({"cell_id": f"{dist}_{tag}", "dist": dist, "k": k, "C": C, "n1_max": cap, "n_trials": n_trials, "seed": seed_i})
            seed_i += 1

    # Real Exp 2 empirical matrix + within-prompt permutation check
    for k, C, cap, pm, tag in (
        (64, 10000.0, 1100, False, "real_64_10k_cap1100"),
        (64, 40000.0, None, False, "real_64_40k_uncap"),
        (64, 40000.0, 1100, False, "real_64_40k_cap1100"),
        (256, 51200.0, 1100, False, "real_256_51k2_cap1100"),
        (64, 10000.0, 1100, True, "real_64_10k_perm_sanity"),
    ):
        passk_cells.append({"cell_id": tag, "dist": "real_exp2", "k": k, "C": C, "n1_max": cap, "perm_matrix": pm, "n_trials": n_trials, "seed": seed_i})
        seed_i += 1

    # Asymmetric red-teaming (all 12 capped cells + 4 uncapped c2/c1=40 cells)
    asym_cells = []
    for p1, q0 in ((0.20, 0.005), (0.30, 0.010), (0.30, 0.100), (0.295, 0.418)):
        for c2r in (10.0, 40.0, 100.0):
            caps = (None, 1100) if c2r == 40.0 else (1100,)
            for cap in caps:
                cap_s = "uncap" if cap is None else "cap1100"
                asym_cells.append({
                    "cell_id": f"asym_p{p1}_q{q0}_r{int(c2r)}_{cap_s}",
                    "p1": p1, "q0": q0, "c2_ratio": c2r, "n1_max": cap, "n_trials": n_trials, "seed": seed_i,
                })
                seed_i += 1

    t_g2 = time.time()
    fut_to_meta = {}
    for idx, c in enumerate(passk_cells):
        fut_to_meta[executor.submit(_gate2_passk_cell, c)] = ("passk", idx)
    for idx, c in enumerate(asym_cells):
        fut_to_meta[executor.submit(_gate2_asym_cell, c)] = ("asym", idx)

    passk_results: list[dict] = [{} for _ in passk_cells]
    asym_results: list[dict] = [{} for _ in asym_cells]
    done_cnt = 0
    total_cnt = len(fut_to_meta)
    for fut in as_completed(fut_to_meta):
        kind, idx = fut_to_meta[fut]
        res = fut.result()
        if kind == "passk":
            passk_results[idx] = res
        else:
            asym_results[idx] = res
        done_cnt += 1
        r = res["results"]
        w_sub = r["SubES"]["width"]
        fx = r["Exact2Bin_Fixed"]["width_ratio"]
        p5 = r["Exact2Bin_Pilot5"]["width_ratio"]
        p10 = r["Exact2Bin_Pilot10"]["width_ratio"]
        ora = r["Exact2Bin_Oracle"]["width_ratio"]
        print(
            f"  [Gate 2 {done_cnt:2d}/{total_cnt} | {time.time() - t_g2:5.1f}s] {res['cell_id']:30s} "
            f"SubES_w={w_sub:.4f} | w/SubES Fixed={fx:.2f} P5={p5:.2f} P10={p10:.2f} Ora={ora:.2f}",
            flush=True,
        )

    hardcap_results = _run_hard_cap_audit(n_trials=n_trials)
    return {
        "passk_cells": passk_results,
        "asym_cells": asym_results,
        "hardcap_audit": hardcap_results,
    }


# ---------------------------------------------------------------------------
# Gate 3: Offline Fixed-G Audit (1B)
# ---------------------------------------------------------------------------

def _gate3_worker(task: tuple) -> dict:
    dist, G, k, n, n_trials, seed = task
    rng = np.random.default_rng(seed)
    real_probs = np.load(REAL_MAT_PATH)["J"].mean(axis=1) if dist == "real_exp2" else None
    orc = _oracle_passk_params(dist, k, real_probs=real_probs)
    true_rk = orc["true_rk"]

    # Ground-truth witness evaluated on large sample from the same law
    p_pop = real_probs if dist == "real_exp2" else sample_dist_p(dist, 200000, rng)
    K_pop = rng.binomial(G, p_pop)
    pi_pop = np.bincount(K_pop, minlength=G + 1) / len(K_pop)

    # Check Theorem 1b exact discrete Bernstein proxy on pilot training sample
    p_tr = sample_dist_p(dist, n, rng, real_probs=real_probs)
    K_tr = rng.binomial(G, p_tr)
    pi_tr = np.bincount(K_tr, minlength=G + 1) / n
    h_poly = solve_bernstein_witness(G, k, pi_tr, n, DELTA, mode="upper", range_caps=GATE3_CAPS, K_train=K_tr)
    cfg_poly = TPISWConfig.pure_polynomial(G, k, h_poly, mode="upper")
    b_max = float(h_poly.max())

    # Exact population supremum over p in [0,1] for theorem 1b ratio vs union_kp
    from scipy.special import comb
    p_grid = np.linspace(0.0, 1.0, 1001)
    k_vec = np.arange(G + 1)
    B_mat = comb(G, k_vec)[None, :] * (p_grid[:, None] ** k_vec[None, :]) * ((1.0 - p_grid)[:, None] ** (G - k_vec[None, :]))
    expected_h = B_mat @ h_poly
    true_phi = 1.0 - (1.0 - p_grid) ** k
    max_deficit = float(np.max(true_phi - expected_h))
    thm1b_ratio = float((pi_pop @ h_poly) / max(true_rk, 1e-12))

    res_acc = {m: [] for m in ("poly_BET", "poly_EB", "union_kp", "cp_atleast1")}
    miss = {m: 0 for m in res_acc}
    for _ in range(n_trials):
        p_s = sample_dist_p(dist, n, rng, real_probs=real_probs)
        K_s = rng.binomial(G, p_s)

        ub_bet = float(tp_pisw_bound(K_s, np.zeros(n), np.zeros(n), cfg_poly, delta=DELTA)["bound"])
        Z = h_poly[K_s]
        a_h, b_h = float(h_poly.min()), float(h_poly.max())
        eb = float(Z.mean() + np.sqrt(2.0 * Z.var(ddof=1) * np.log(2.0 / DELTA) / n) + 7.0 * (b_h - a_h) * np.log(2.0 / DELTA) / (3.0 * max(n - 1, 1)))
        ub_eb = min(1.0, eb)
        ub_un = min(1.0, k * float(betting_mixture_bounds(K_s / float(G), DELTA, a=0.0, b=1.0).upper))
        p_ge1_ub = cp_upper(int(np.sum(K_s >= 1)), n, DELTA)
        ub_cp1 = min(1.0, (k / float(G)) * p_ge1_ub)

        for name_m, v in (("poly_BET", ub_bet), ("poly_EB", ub_eb), ("union_kp", ub_un), ("cp_atleast1", ub_cp1)):
            res_acc[name_m].append(v)
            if v < true_rk - 1e-12:
                miss[name_m] += 1

    methods_out = {}
    for name_m, vals in res_acc.items():
        arr = np.asarray(vals, dtype=float)
        methods_out[name_m] = {
            "mean_ub": float(np.mean(arr)),
            "excess": float(np.mean(arr) - true_rk),
            "miscoverage": float(miss[name_m] / n_trials),
        }
    return {
        "dist": dist,
        "G": G,
        "k": k,
        "n": n,
        "true_rk": true_rk,
        "witness_b": b_max,
        "max_dominance_deficit": max_deficit,
        "thm1b_ratio": thm1b_ratio,
        "methods": methods_out,
    }


def run_gate3(executor: ProcessPoolExecutor) -> dict:
    tasks = []
    seed = 5000
    for dist in ("beta_01_10", "beta_01_01", "polar_95_05", "homog_001"):
        for G in (2, 4, 8, 16):
            for k in (64, 256, 1024):
                tasks.append((dist, G, k, 1000, 100, seed))
                seed += 1
    for G in (4, 8, 16):
        tasks.append(("real_exp2", G, 64, 350, 100, seed))
        seed += 1
    rows = list(executor.map(_gate3_worker, tasks))
    return {"cells": rows, "total_cells": len(rows)}


# ---------------------------------------------------------------------------
# Gate 4: Exact2Bin Screening Heuristic Calibration (1C)
# ---------------------------------------------------------------------------

def _gate4_chunk(args: tuple[int, int]) -> list[dict]:
    n_chunk, seed = args
    rng = np.random.default_rng(seed)
    n1_val, m2_val = 400, 80
    n1_s, m2_s = 600, 120
    tau = 0.25
    rows = []
    cache_val: dict = {}
    cache_s: dict = {}
    for i in range(n_chunk):
        p1 = float(rng.uniform(0.05, 0.24))
        q0 = float(rng.uniform(0.02, 0.20))
        rk = 1.0 - (1.0 - p1) * (1.0 - q0)

        x1_v = int(rng.binomial(n1_val, p1))
        m2v_obs = min(m2_val, n1_val - x1_v)
        x2_v = int(rng.binomial(m2v_obs, q0)) if m2v_obs > 0 else 0
        rk_val_hat = 1.0 - (1.0 - x1_v / n1_val) * (1.0 - x2_v / max(m2v_obs, 1))
        val_ub = _cached_e2b(cache_val, x1_v, n1_val, x2_v, m2_val, "studentized")

        pred = predict_exact2bin_ds_pass(
            x1_v, n1_val, x2_v, m2v_obs, n1_s, m2_s, delta=DELTA, tau=tau, n_boot=120, seed=seed * 1000 + i
        )

        x1_s = int(rng.binomial(n1_s, p1))
        m2s_obs = min(m2_s, n1_s - x1_s)
        x2_s = int(rng.binomial(m2s_obs, q0)) if m2s_obs > 0 else 0
        ub_s = _cached_e2b(cache_s, x1_s, n1_s, x2_s, m2_s, "studentized")
        ds_pass = int(ub_s <= tau + 1e-12)

        rows.append({
            "true_rk": rk,
            "rk_val_hat": rk_val_hat,
            "val_ub": val_ub,
            "p_hat_pass": float(pred["p_hat_pass"]),
            "ds_pass": ds_pass,
        })
    return rows


def run_gate4(executor: ProcessPoolExecutor) -> dict:
    n_total = 600
    n_workers = 8
    per_w = [n_total // n_workers + (1 if i < n_total % n_workers else 0) for i in range(n_workers)]
    chunks = [(c, 9000 + i) for i, c in enumerate(per_w)]
    all_rows = []
    for part in executor.map(_gate4_chunk, chunks):
        all_rows.extend(part)

    probs = np.array([r["p_hat_pass"] for r in all_rows])
    ds_pass = np.array([r["ds_pass"] for r in all_rows], dtype=int)
    val_ub = np.array([r["val_ub"] for r in all_rows])
    val_hat = np.array([r["rk_val_hat"] for r in all_rows])
    tau = 0.25

    brier = float(np.mean((probs - ds_pass) ** 2))

    # Reliability bins [0,0.2), [0.2,0.4), [0.4,0.6), [0.6,0.8), [0.8,1.0]
    bins = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)]
    rel_curve = []
    for lo, hi in bins:
        m = (probs >= lo) & (probs < hi)
        cnt = int(np.sum(m))
        if cnt == 0:
            rel_curve.append({"bin": [lo, min(hi, 1.0)], "n": 0, "mean_pred": None, "emp_pass_rate": None})
        else:
            k_p = int(np.sum(ds_pass[m]))
            ci = cp_two_sided_ci(k_p, cnt)
            rel_curve.append({
                "bin": [lo, min(hi, 1.0)],
                "n": cnt,
                "mean_pred": float(np.mean(probs[m])),
                "emp_pass_rate": float(k_p / cnt),
                "ci_95": [ci[0], ci[1]],
            })

    def eval_rule(mask: np.ndarray) -> dict:
        n_acc = int(np.sum(mask))
        if n_acc == 0:
            return {"n_accept": 0, "accept_rate": 0.0, "n_nsf": 0, "nsf_rate": None, "nsf_ci_95": None}
        n_nsf = int(np.sum(1 - ds_pass[mask]))
        ci = cp_two_sided_ci(n_nsf, n_acc)
        return {
            "n_accept": n_acc,
            "accept_rate": float(n_acc / len(ds_pass)),
            "n_nsf": n_nsf,
            "nsf_rate": float(n_nsf / n_acc),
            "nsf_ci_95": [ci[0], ci[1]],
        }

    return {
        "n_trials": len(all_rows),
        "tau": tau,
        "brier_score": brier,
        "reliability_curve": rel_curve,
        "rules": {
            "Exact2Bin_Screen_ge_0.80": eval_rule(probs >= 0.80),
            "Exact2Bin_Screen_ge_0.90": eval_rule(probs >= 0.90),
            "Naive_ValUB_le_tau": eval_rule(val_ub <= tau + 1e-12),
            "Naive_ValMean_le_tau": eval_rule(val_hat <= tau + 1e-12),
        },
    }


def main() -> None:
    t0 = time.time()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=8) as executor:
        print("[Gate 1] Running exact small-n enumeration coverage check...", flush=True)
        g1 = run_gate1(executor)
        print(f"[Gate 1] Done in {time.time() - t0:.1f}s | all_pass={g1['all_pass']}", flush=True)

        t1 = time.time()
        print("[Gate 2] Running online equal-compute crossover + SABER + hard-cap audit...", flush=True)
        g2 = run_gate2(executor)
        print(f"[Gate 2] Done in {time.time() - t1:.1f}s | passk={len(g2['passk_cells'])}, asym={len(g2['asym_cells'])}", flush=True)

        t2 = time.time()
        print("[Gate 3] Running offline fixed-G audit (1B)...", flush=True)
        g3 = run_gate3(executor)
        print(f"[Gate 3] Done in {time.time() - t2:.1f}s | cells={g3['total_cells']}", flush=True)

        t3 = time.time()
        print("[Gate 4] Running Exact2Bin screening heuristic calibration (1C)...", flush=True)
        g4 = run_gate4(executor)
        print(f"[Gate 4] Done in {time.time() - t3:.1f}s | brier={g4['brier_score']:.4f}", flush=True)

    payload = {
        "total_runtime_s": float(time.time() - t0),
        "gate1": g1,
        "gate2": g2,
        "gate3": g3,
        "gate4": g4,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"Saved CPU Gate results to {OUT_PATH} (total {payload['total_runtime_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
