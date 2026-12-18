"""
CPU recomputations for Fable Blind Review Round-4 Workshop Conditions & Major Items:
  Part A: Exact 42-point operating-size miscoverage on (1100,190), (1000,75), (1000,30), (625,125)
          plus exact cap-binding probability P(n1 - X1 < m2_plan).
  Part B: Paired 1,000-trial ablation of Lindstrom-Madden, Bonf-CP, Exact2Bin(S_CP), and
          Exact2Bin(S_stud) across 6 key cells + exact suffix-max width cost check.
  Part C: Realized expected costs for all Fixed designs + 1,000-trial real_exp2_perm audit
          comparing SubES (273), Fixed worst-case (625,125), Fixed cost-matched (625,185), and Oracle64.
  Part D: Rare-risk polarized cells (R=2%, 1%, 0.5%) with certification power P(U <= tau)
          and Fixed n1_max cap sensitivity ({500, 1100, uncap}) on polar_80_20.
  Part E: Exact minimax witness frontier b_min(h0) and infinite-n identification limit R_64^max(G)
          for all 12 Table 4 rows.
  Part F: High-power 5,000-trial/split screening audit adding false-certification rate P(cert | R>tau),
          paired bootstrap 95% CIs / two-sided paired p-values, and matched-acceptance curves
          for BetaPost, continuous kappa-ranked Plugin_Seldonian, and Naive_ValUB.

Run via:
    uv run python scripts/recompute_r4_fixes.py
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
from scipy.optimize import linprog  # noqa: E402
from scipy.special import betaln  # noqa: E402
from scipy.stats import beta as sp_beta  # noqa: E402
from scipy.stats import binom as sp_binom  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.exp_tp_pisw_v2_cpu_gate_v2 import (  # noqa: E402
    G1_GRID_64,
    REAL_MAT_PATH,
    _draw_first_hit,
    _oracle_stats,
    _sample_mixture,
    cp_two_sided_ci,
)
from scripts.recompute_r3_fixes import (  # noqa: E402
    _analytical_bonf_and_subes,
    _exact_beta_ref,
    _exact_homog_ref,
    _exact_polar_ref,
    _precompute_bmax_table,
)
from seldonian.llm.tp_pisw import (  # noqa: E402
    _binom_pmf_batch,
    _exact2bin_precompute,
    cp_upper,
    exact_2bin_upper,
    fixed_no_pilot_design,
    select_two_phase_design,
)

DELTA = 0.05
OUT_PATH = ROOT / "results" / "tp_pisw" / "v2_r4_fixes.json"


# ---------------------------------------------------------------------------
# Part A: Exact 42-Point Operating-Size Miscoverage & Cap-Binding Audit
# ---------------------------------------------------------------------------

def _eval_theta_rejected_for_s(tbl: dict, s_obs: float, theta: float, delta: float = DELTA) -> bool:
    """Return True iff sup_{p1 in [0, theta]} E_{p1}[g_tilde(X1; q0(theta, p1))] <= delta."""
    if theta >= 1.0 - 1e-12:
        return True
    n1 = tbl["n1"]
    m2_plan = tbl["m2_plan"]
    n_main = tbl["n_main"]
    n_tail = tbl["n_tail"]
    m2_vec = tbl["m2_vec"]
    log_comb = tbl["log_comb"]
    log_comb_m2 = tbl["log_comb_m2"]

    mk2_all = np.full(n1 + 1, -1, dtype=int)
    if n_main > 0:
        k1_m = np.arange(n_main)
        q0_t = (np.arange(m2_plan + 1) + 0.5) / (m2_plan + 1.0)
        p1_t = (k1_m + 0.5) / (n1 + 1.0)
        est0 = 1.0 - (1.0 - p1_t) * (1.0 - q0_t[0])
        var0 = ((1.0 - q0_t[0]) ** 2) * p1_t * (1.0 - p1_t) / n1 + ((1.0 - p1_t) ** 2) * q0_t[0] * (1.0 - q0_t[0]) / m2_plan
        row0 = est0 + tbl["z_val"] * np.sqrt(np.maximum(var0, 0.0))
        cand_rows = np.nonzero(row0 <= s_obs + 1e-15)[0]
        for s_idx in range(0, len(cand_rows), 512):
            cr = cand_rows[s_idx : s_idx + 512]
            pt = p1_t[cr][:, None]
            qt = q0_t[None, :]
            est = 1.0 - (1.0 - pt) * (1.0 - qt)
            var = ((1.0 - qt) ** 2) * pt * (1.0 - pt) / n1 + ((1.0 - pt) ** 2) * qt * (1.0 - qt) / m2_plan
            S_blk = np.maximum.accumulate(est + tbl["z_val"] * np.sqrt(np.maximum(var, 0.0)), axis=1)
            mk2_all[cr] = np.sum(S_blk <= s_obs + 1e-15, axis=1) - 1

    if n_tail > 0:
        k1_t = np.arange(n_main, n1 + 1)
        m2_t = m2_vec[n_main:]
        p1_tt = (k1_t + 0.5) / (n1 + 1.0)
        q0_tt = np.where(m2_t > 0, 0.5 / (m2_t + 1.0), 1.0)
        est_t = 1.0 - (1.0 - p1_tt) * (1.0 - q0_tt)
        var_t = np.where(
            m2_t > 0,
            ((1.0 - q0_tt) ** 2) * p1_tt * (1.0 - p1_tt) / n1
            + ((1.0 - p1_tt) ** 2) * q0_tt * (1.0 - q0_tt) / np.maximum(m2_t, 1),
            0.0,
        )
        row0_t = np.where(m2_t > 0, est_t + tbl["z_val"] * np.sqrt(np.maximum(var_t, 0.0)), 2.0)
        for idx_t in np.nonzero(row0_t <= s_obs + 1e-15)[0]:
            k1 = int(k1_t[idx_t])
            row_t = tbl["eval_S_row"](k1)
            mk2_all[k1] = int(np.searchsorted(row_t, s_obs + 1e-15, side="right") - 1)

    active_idx = np.nonzero(mk2_all >= 0)[0]
    if len(active_idx) == 0:
        return True
    k_end = int(active_idx[-1])
    mk2_sub = mk2_all[: k_end + 1]
    mk2_main = mk2_sub[: min(n_main, k_end + 1)]
    tail_start = min(n_main, k_end + 1)
    mk2_tail = mk2_sub[tail_start:]
    m2_tail = m2_vec[tail_start : k_end + 1]
    needs_suffix_max = bool((len(mk2_tail) > 0) or (k_end > 0 and np.any(np.diff(mk2_main) > 0)))

    from scipy.special import betainc

    def eval_E_g_tilde(p1_arr: np.ndarray, q0_arr: np.ndarray) -> np.ndarray:
        p1_a = np.asarray(p1_arr, dtype=float)
        q0_a = np.clip(np.asarray(q0_arr, dtype=float), 0.0, 1.0)
        n_q = len(q0_a)
        G_mat = np.zeros((n_q, k_end + 1), dtype=float)
        if len(mk2_main) > 0:
            pmf_m2 = _binom_pmf_batch(m2_plan, q0_a, log_comb_m2, m2_plan)
            cdf_cols = np.empty((n_q, m2_plan + 2), dtype=float)
            cdf_cols[:, 0] = 0.0
            cdf_cols[:, 1:] = np.minimum(np.cumsum(pmf_m2, axis=1), 1.0)
            G_mat[:, : len(mk2_main)] = cdf_cols[:, mk2_main + 1]
        if len(mk2_tail) > 0:
            ge = mk2_tail >= m2_tail
            lt = (mk2_tail >= 0) & (~ge)
            G_mat[:, tail_start:][:, ge] = 1.0
            if np.any(lt):
                m2_lt = m2_tail[lt]
                k2_lt = mk2_tail[lt]
                gt_lt = np.ones((n_q, len(m2_lt)), dtype=float)
                pos = m2_lt > 0
                if np.any(pos):
                    gt_lt[:, pos] = betainc(
                        (m2_lt[pos] - k2_lt[pos])[None, :],
                        (k2_lt[pos] + 1.0)[None, :],
                        (1.0 - q0_a)[:, None],
                    )
                G_mat[:, tail_start:][:, lt] = gt_lt
        G_tilde = np.maximum.accumulate(G_mat[:, ::-1], axis=1)[:, ::-1] if needs_suffix_max else G_mat
        pmf_mat = _binom_pmf_batch(n1, p1_a, log_comb, k_end)
        return np.sum(pmf_mat * G_tilde, axis=1)

    probe_p1 = np.array([0.0, 0.1 * theta, 0.25 * theta, 0.5 * theta, 0.75 * theta, 0.9 * theta, theta])
    probe_q0 = np.clip(1.0 - (1.0 - theta) / np.maximum(1.0 - probe_p1, 1e-15), 0.0, 1.0)
    if np.any(eval_E_g_tilde(probe_p1, probe_q0) > delta):
        return False
    edges = np.linspace(0.0, theta, 49)
    lo, hi = edges[:-1], edges[1:]
    for _ in range(16):
        q0_lo = np.clip(1.0 - (1.0 - theta) / np.maximum(1.0 - lo, 1e-15), 0.0, 1.0)
        if np.any(eval_E_g_tilde(lo, q0_lo) > delta):
            return False
        q0_hi = np.clip(1.0 - (1.0 - theta) / np.maximum(1.0 - hi, 1e-15), 0.0, 1.0)
        active = eval_E_g_tilde(lo, q0_hi) > delta
        if not np.any(active):
            return True
        lo, hi = lo[active], hi[active]
        mid = 0.5 * (lo + hi)
        lo = np.concatenate([lo, mid])
        hi = np.concatenate([mid, hi])
    return False


def _op_miscov_worker(args: tuple[int, int]) -> dict:
    n1, m2 = args
    tbl = _exact2bin_precompute(n1, m2, DELTA, "studentized")
    p1_grid = (0.005, 0.02, 0.05, 0.15, 0.25, 0.40, 0.65)
    q0_grid = (0.002, 0.01, 0.05, 0.15, 0.35, 0.60)
    max_miscov = -1.0
    worst_pt = (0.0, 0.0)
    for p1 in p1_grid:
        pmf1 = sp_binom.pmf(np.arange(n1 + 1), n1, p1)
        idx1 = np.nonzero(pmf1 > 1e-11)[0]
        for q0 in q0_grid:
            theta = 1.0 - (1.0 - p1) * (1.0 - q0)
            # Binary search scalar threshold s_star where _eval_theta_rejected_for_s(tbl, s, theta) is True
            lo, hi = 0.0, 1.2
            for _ in range(22):
                mid = 0.5 * (lo + hi)
                if _eval_theta_rejected_for_s(tbl, mid, theta, DELTA):
                    lo = mid
                else:
                    hi = mid
            s_star = lo
            miscov = 0.0
            for x1 in idx1:
                m2o = min(m2, n1 - int(x1))
                if m2o <= 0:
                    continue
                row = tbl["eval_S_row"](int(x1))
                k_rej = int(np.searchsorted(row, s_star + 1e-15, side="right") - 1)
                if k_rej >= 0:
                    cdf2 = float(sp_binom.cdf(min(k_rej, m2o), m2o, q0))
                    miscov += float(pmf1[x1]) * cdf2
            if miscov > max_miscov:
                max_miscov = miscov
                worst_pt = (p1, q0)
    return {"n1": n1, "m2_plan": m2, "max_miscov": float(max_miscov), "worst_p1": worst_pt[0], "worst_q0": worst_pt[1]}


# ---------------------------------------------------------------------------
# Part B: Ordering Ablation (Lindstrom-Madden, Bonf-CP, S_CP, S_stud) + Suffix-Max Cost
# ---------------------------------------------------------------------------

def _lindstrom_madden_ub(x1: int, n1: int, x2: int, m2_o: int, delta: float = DELTA) -> float:
    if m2_o <= 0:
        return 1.0
    m = min(n1, m2_o)
    s_hat = (1.0 - x1 / float(n1)) * (1.0 - x2 / float(m2_o))
    if s_hat >= 1.0 - 1e-15:
        return float(1.0 - (delta ** (1.0 / m)))
    if s_hat <= 1e-15:
        return 1.0
    lcb = float(sp_beta.ppf(delta, m * s_hat, m * (1.0 - s_hat) + 1.0))
    return float(min(1.0, max(0.0, 1.0 - lcb)))


def _ablation_cell_worker(task: dict) -> dict:
    cid = task["cell_id"]
    n_trials = 1000
    rng = np.random.default_rng(int(task["seed"]))
    c_tot = float(task["C"])
    n1_max = 1100

    if task["kind"] == "polar":
        k = int(task["k"])
        ref = _exact_polar_ref(task["w_hot"], task["p_hot"], task["eps"], k, 4)
        p1, q0, true_rk = ref["p1"], ref["q0"], ref["true_rk"]
        des = fixed_no_pilot_design(c_tot, ref["c1"], ref["c2"], G1=4, frac1=0.25, n1_max=n1_max)
        m_es = min(n1_max, max(1, int(c_tot / ref["c_full_es"])))
    else:
        p1, q0, r_cost = float(task["p1"]), float(task["q0"]), float(task["r"])
        true_rk = float(1.0 - (1.0 - p1) * (1.0 - q0))
        c_full = 1.0 + (1.0 - p1) * r_cost
        des = fixed_no_pilot_design(c_tot, 1.0, r_cost, G1=1, frac1=0.25, n1_max=n1_max)
        m_es = min(n1_max, max(1, int(c_tot / c_full)))

    n1, m2 = int(des["n1"]), int(des["m2_plan"])
    ubs = {m: [] for m in ("SubES", "Lindstrom_Madden", "Bonf_CP", "Exact2Bin_CP", "Exact2Bin_Stud")}
    cache_cp, cache_st = {}, {}
    for _ in range(n_trials):
        ub_se = float(cp_upper(int(rng.binomial(m_es, true_rk)), m_es, DELTA))
        ubs["SubES"].append(ub_se)
        x1 = int(rng.binomial(n1, p1))
        m2o = min(m2, n1 - x1)
        x2 = int(rng.binomial(m2o, q0)) if m2o > 0 else 0
        ubs["Lindstrom_Madden"].append(_lindstrom_madden_ub(x1, n1, x2, m2o, DELTA))
        if m2o <= 0:
            ubs["Bonf_CP"].append(1.0)
        else:
            u1 = float(cp_upper(x1, n1, DELTA / 2.0))
            u2 = float(cp_upper(x2, m2o, DELTA / 2.0))
            ubs["Bonf_CP"].append(u1 + (1.0 - u1) * u2)
        if (x1, x2) not in cache_cp:
            cache_cp[(x1, x2)] = float(exact_2bin_upper(x1, n1, x2, m2, delta=DELTA, ordering="cp_product", tol=1e-4))
        if (x1, x2) not in cache_st:
            cache_st[(x1, x2)] = float(exact_2bin_upper(x1, n1, x2, m2, delta=DELTA, ordering="studentized", tol=1e-4))
        ubs["Exact2Bin_CP"].append(cache_cp[(x1, x2)])
        ubs["Exact2Bin_Stud"].append(cache_st[(x1, x2)])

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
        res[m] = {"width": wm, "width_ratio": float(ratio), "ratio_se": rse, "miscoverage": float(np.mean(arr < true_rk - 1e-12))}
    return {"cell_id": cid, "n1": n1, "m2": m2, "m_es": m_es, "results": res}


def _exact_2bin_nosuffix(x1: int, n1: int, x2: int, m2_plan: int, tol: float = 1e-4) -> float:
    """Ablation-only version WITHOUT suffix-max smoothing (demonstrating smoothing cost)."""
    if min(m2_plan, n1 - x1) <= 0 or x1 == n1:
        return 1.0
    tbl = _exact2bin_precompute(n1, m2_plan, DELTA, "studentized")
    s_obs = float(tbl["eval_S_row"](x1)[x2])
    n_main, n_tail, m2_vec = tbl["n_main"], tbl["n_tail"], tbl["m2_vec"]
    log_comb, log_comb_m2 = tbl["log_comb"], tbl["log_comb_m2"]
    mk2_all = np.full(n1 + 1, -1, dtype=int)
    if n_main > 0:
        k1_m = np.arange(n_main)
        q0_t = (np.arange(m2_plan + 1) + 0.5) / (m2_plan + 1.0)
        p1_t = (k1_m + 0.5) / (n1 + 1.0)
        pt, qt = p1_t[:, None], q0_t[None, :]
        est = 1.0 - (1.0 - pt) * (1.0 - qt)
        var = ((1.0 - qt) ** 2) * pt * (1.0 - pt) / n1 + ((1.0 - pt) ** 2) * qt * (1.0 - qt) / m2_plan
        S_blk = np.maximum.accumulate(est + tbl["z_val"] * np.sqrt(np.maximum(var, 0.0)), axis=1)
        mk2_all[:n_main] = np.sum(S_blk <= s_obs + 1e-15, axis=1) - 1
    if n_tail > 0:
        for k1 in range(n_main, n1):
            mk2_all[k1] = int(np.searchsorted(tbl["eval_S_row"](k1), s_obs + 1e-15, side="right") - 1)
    from scipy.special import betainc

    def eval_nosuf(theta: float) -> bool:
        p_grid = np.linspace(0.0, theta, 41)
        q_grid = np.clip(1.0 - (1.0 - theta) / np.maximum(1.0 - p_grid, 1e-15), 0.0, 1.0)
        n_q = len(q_grid)
        G_mat = np.zeros((n_q, n1 + 1), dtype=float)
        if n_main > 0:
            pmf_m2 = _binom_pmf_batch(m2_plan, q_grid, log_comb_m2, m2_plan)
            cdf = np.hstack([np.zeros((n_q, 1)), np.minimum(np.cumsum(pmf_m2, axis=1), 1.0)])
            v = mk2_all[:n_main] >= 0
            G_mat[:, :n_main][:, v] = cdf[:, mk2_all[:n_main][v] + 1]
        for idx_k in range(n_main, n1):
            mk = mk2_all[idx_k]
            m2o = int(m2_vec[idx_k])
            if mk >= m2o:
                G_mat[:, idx_k] = 1.0
            elif mk >= 0 and m2o > 0:
                G_mat[:, idx_k] = betainc(m2o - mk, mk + 1.0, 1.0 - q_grid)
        pmf1 = _binom_pmf_batch(n1, p_grid, log_comb, n1)
        return bool(np.max(np.sum(pmf1 * G_mat, axis=1)) <= DELTA)

    a, b = 0.0, 1.0
    while b - a > tol:
        m = 0.5 * (a + b)
        if eval_nosuf(m):
            b = m
        else:
            a = m
    return float(b)


def _suffix_max_ablation() -> list[dict]:
    cases = [
        {"label": "(40, 20) @ (0.20, 0.05)", "n1": 40, "m2": 20, "p1": 0.20, "q0": 0.05, "n_draws": 1000, "seed": 5101},
        {"label": "(40, 20) @ (0.65, 0.50)", "n1": 40, "m2": 20, "p1": 0.65, "q0": 0.50, "n_draws": 1000, "seed": 5102},
        {"label": "(1100, 190) @ polar_80_20", "n1": 1100, "m2": 190, "p1": 0.1875, "q0": 0.01538, "n_draws": 500, "seed": 5103},
    ]
    out = []
    for c in cases:
        rng = np.random.default_rng(c["seed"])
        n1, m2, p1, q0 = c["n1"], c["m2"], c["p1"], c["q0"]
        u_with, u_no = [], []
        c1, c2 = {}, {}
        for _ in range(c["n_draws"]):
            x1 = int(rng.binomial(n1, p1))
            m2o = min(m2, n1 - x1)
            x2 = int(rng.binomial(m2o, q0)) if m2o > 0 else 0
            if (x1, x2) not in c1:
                c1[(x1, x2)] = float(exact_2bin_upper(x1, n1, x2, m2, delta=DELTA, ordering="studentized", tol=1e-4))
                c2[(x1, x2)] = _exact_2bin_nosuffix(x1, n1, x2, m2, tol=1e-4)
            u_with.append(c1[(x1, x2)])
            u_no.append(c2[(x1, x2)])
        diffs = np.asarray(u_with) - np.asarray(u_no)
        out.append({
            "label": c["label"],
            "mean_ub_with_suffix_max": float(np.mean(u_with)),
            "mean_ub_no_suffix_max": float(np.mean(u_no)),
            "mean_diff": float(np.mean(diffs)),
            "max_diff": float(np.max(diffs)),
        })
    return out


# ---------------------------------------------------------------------------
# Part C: Realized Mean Costs & Cost-Matched real_exp2_perm Audit
# ---------------------------------------------------------------------------

def _real_perm_shard(args: tuple[int, int]) -> dict:
    n_trials, seed = args
    J = np.load(REAL_MAT_PATH)["J"]
    s = J.sum(axis=1).astype(int)
    true_rk = float((s > 0).mean())
    k, c_tot, n1_max = 64, 10000.0, 1100
    rng = np.random.default_rng(seed)
    probs = J.mean(axis=1)
    q = 1.0 - probs
    c_es_exact = float(np.mean(np.where(probs > 1e-12, (1.0 - np.power(q, k)) / np.maximum(probs, 1e-12), float(k))))
    m_subes = min(n1_max, int(c_tot / c_es_exact))  # 273

    # Exact oracle permutation stats for G1 in (1, 2, 4, 8, 16, 32)
    def es_wor(si: int, g: int) -> float:
        return float(sum(math.comb(64 - si, t) / math.comb(64, t) for t in range(g) if t <= 64 - si))

    p1_o, q0_o, c1_o, c2_o = {}, {}, {}, {}
    for g in (1, 2, 4, 8, 16, 32):
        pg = float(np.mean([1.0 - math.comb(64 - int(si), g) / math.comb(64, g) for si in s]))
        qg = 1.0 - (1.0 - true_rk) / (1.0 - pg)
        c1g = float(np.mean([es_wor(int(si), g) for si in s]))
        c2g = (c_es_exact - c1g) / (1.0 - pg)
        p1_o[g], q0_o[g], c1_o[g], c2_o[g] = pg, qg, c1g, c2g

    des_ora = select_two_phase_design(p1_o, q0_o, c1_o, c2_o, c_tot, n1_max=n1_max, delta=DELTA,
                                      candidate_G1=(0, 1, 2, 4, 8, 16, 32), shortlist_k=6, n_mc=3, tol=3e-4)

    def first1(M: np.ndarray) -> np.ndarray:
        has = np.any(M == 1, axis=1)
        return np.where(has, np.argmax(M == 1, axis=1) + 1, M.shape[1] + 1)

    def draw_rows(n: int) -> np.ndarray:
        return rng.permuted(J[rng.integers(0, len(J), size=n)], axis=1)

    designs = {
        "Fixed_worst_625_125": (4, 625, 125),
        "Fixed_matched_625_185": (4, 625, 185),
    }
    ubs = {m: [] for m in ("SubES", "Fixed_worst_625_125", "Fixed_matched_625_185", "Oracle")}
    costs = {m: [] for m in ubs}
    cache = {}

    for _ in range(n_trials):
        t_se = first1(draw_rows(m_subes))
        ubs["SubES"].append(float(cp_upper(int(np.sum(t_se <= k)), m_subes, DELTA)))
        costs["SubES"].append(float(np.sum(np.minimum(t_se, k))))

        for name, (g1, n1, m2) in designs.items():
            t = first1(draw_rows(n1))
            x1 = int(np.sum(t <= g1))
            cp1 = float(np.sum(np.minimum(t, g1)))
            m2o = min(m2, n1 - x1)
            if m2o > 0:
                ci = np.nonzero(t > g1)[0][:m2o]
                x2 = int(np.sum(t[ci] <= k))
                cp2 = float(np.sum(np.minimum(t[ci], k) - g1))
            else:
                x2, cp2 = 0, 0.0
            key = (x1, n1, x2, m2)
            if key not in cache:
                cache[key] = float(exact_2bin_upper(x1, n1, x2, m2, delta=DELTA, ordering="studentized", tol=1e-4))
            ubs[name].append(cache[key])
            costs[name].append(cp1 + cp2)

        if int(des_ora["G1"]) == 0:
            ubs["Oracle"].append(ubs["SubES"][-1])
            costs["Oracle"].append(costs["SubES"][-1])
        else:
            g1, n1, m2 = int(des_ora["G1"]), int(des_ora["n1"]), int(des_ora["m2_plan"])
            t = first1(draw_rows(n1))
            x1 = int(np.sum(t <= g1))
            cp1 = float(np.sum(np.minimum(t, g1)))
            m2o = min(m2, n1 - x1)
            if m2o > 0:
                ci = np.nonzero(t > g1)[0][:m2o]
                x2 = int(np.sum(t[ci] <= k))
                cp2 = float(np.sum(np.minimum(t[ci], k) - g1))
            else:
                x2, cp2 = 0, 0.0
            key = (x1, n1, x2, m2)
            if key not in cache:
                cache[key] = float(exact_2bin_upper(x1, n1, x2, m2, delta=DELTA, ordering="studentized", tol=1e-4))
            ubs["Oracle"].append(cache[key])
            costs["Oracle"].append(cp1 + cp2)

    return {"true_rk": true_rk, "ora_G1": int(des_ora["G1"]), "ora_n1": int(des_ora.get("n1", 0)), "ora_m2": int(des_ora.get("m2_plan", 0)), "ubs": ubs, "costs": costs}


# ---------------------------------------------------------------------------
# Part D: Rare-Risk Cells (2%, 1%, 0.5%) & n1_max Cap Sensitivity
# ---------------------------------------------------------------------------

def _rare_worker(task: dict) -> dict:
    spec = task["spec"]
    k = 256
    c_tot = 51200.0
    n1_max = 1100
    n_trials = 1000
    rng = np.random.default_rng(int(task["seed"]))
    orc = _oracle_stats(spec, k, G1_GRID_64)
    true_rk = orc["true_rk"]
    p1_o = {g: orc["by_g"][g]["p1"] for g in orc["by_g"]}
    q0_o = {g: orc["by_g"][g]["q0"] for g in orc["by_g"]}
    c1_o = {g: orc["by_g"][g]["c1"] for g in orc["by_g"]}
    c2_o = {g: orc["by_g"][g]["c2"] for g in orc["by_g"]}
    des_ora64 = select_two_phase_design(p1_o, q0_o, c1_o, c2_o, c_tot, n1_max=n1_max, delta=DELTA,
                                        candidate_G1=G1_GRID_64, shortlist_k=6, n_mc=3, tol=3e-4)
    des_fixed = fixed_no_pilot_design(c_tot, orc["by_g"][4]["c1"], orc["by_g"][4]["c2"], G1=4, frac1=0.25, n1_max=n1_max)
    m_es = min(n1_max, max(1, int(c_tot / orc["c_full_es"])))
    bonf = _analytical_bonf_and_subes(p1_o[4], q0_o[4], true_rk, int(des_fixed["n1"]), int(des_fixed["m2_plan"]), m_es)

    cache = {}
    ubs = {"SubES": [], "Fixed": [], "Oracle64": []}
    for _ in range(n_trials):
        t_se = _draw_first_hit(_sample_mixture(spec, m_es, rng), k, rng)
        ub_se = float(cp_upper(int(np.sum(t_se <= k)), m_es, DELTA))
        ubs["SubES"].append(ub_se)

        def run_d(des: dict) -> float:
            if int(des["G1"]) == 0:
                return ub_se
            g1, n1, m2 = int(des["G1"]), int(des["n1"]), int(des["m2_plan"])
            t = _draw_first_hit(_sample_mixture(spec, n1, rng), k, rng)
            x1 = int(np.sum(t <= g1))
            m2o = min(m2, n1 - x1)
            x2 = int(np.sum(t[t > g1][:m2o] <= k)) if m2o > 0 else 0
            key = (x1, n1, x2, m2)
            if key not in cache:
                cache[key] = float(exact_2bin_upper(x1, n1, x2, m2, delta=DELTA, ordering="studentized", tol=1e-4))
            return cache[key]

        ubs["Fixed"].append(run_d(des_fixed))
        ubs["Oracle64"].append(run_d(des_ora64))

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
        res[m] = {
            "width": wm,
            "width_ratio": float(ratio),
            "ratio_se": rse,
            "miscoverage": float(np.mean(arr < true_rk - 1e-12)),
            "power_tau_005": float(np.mean(arr <= 0.05 + 1e-12)),
            "power_tau_003": float(np.mean(arr <= 0.03 + 1e-12)),
            "power_tau_002": float(np.mean(arr <= 0.02 + 1e-12)),
        }
    res["Oracle64"]["G1"] = int(des_ora64["G1"])
    return {"cell_id": task["cell_id"], "true_rk": true_rk, "bonf": bonf, "results": res}


def _cap_sensitivity_polar() -> list[dict]:
    ref = _exact_polar_ref(0.20, 0.5, 0.0, 256, 4)
    p1, q0, true_rk = ref["p1"], ref["q0"], ref["true_rk"]
    c_tot = 51200.0
    out = []
    rng = np.random.default_rng(6400)
    cache = {}
    for cap in (500, 1100, None):
        des_fx = fixed_no_pilot_design(c_tot, ref["c1"], ref["c2"], G1=4, frac1=0.25, n1_max=cap)
        m_es = max(1, int(c_tot / ref["c_full_es"])) if cap is None else min(cap, max(1, int(c_tot / ref["c_full_es"])))
        n1, m2 = int(des_fx["n1"]), int(des_fx["m2_plan"])
        u_se, u_fx = [], []
        for _ in range(1000):
            u_se.append(float(cp_upper(int(rng.binomial(m_es, true_rk)), m_es, DELTA)))
            x1 = int(rng.binomial(n1, p1))
            m2o = min(m2, n1 - x1)
            x2 = int(rng.binomial(m2o, q0)) if m2o > 0 else 0
            key = (x1, n1, x2, m2)
            if key not in cache:
                cache[key] = float(exact_2bin_upper(x1, n1, x2, m2, delta=DELTA, ordering="studentized", tol=1e-4))
            u_fx.append(cache[key])
        w_se = float(np.mean(np.array(u_se) - true_rk))
        se_se = float(np.std(np.array(u_se) - true_rk, ddof=1) / np.sqrt(1000))
        ws = np.array(u_fx) - true_rk
        wm = float(np.mean(ws))
        ratio = wm / w_se
        sem = float(np.std(ws, ddof=1) / np.sqrt(1000))
        rse = float(abs(ratio) * np.hypot(sem / max(abs(wm), 1e-9), se_se / max(abs(w_se), 1e-9)))
        p1_share = float((n1 * ref["c1"]) / c_tot)
        out.append({
            "n1_max": cap,
            "Fixed_n1": n1,
            "Fixed_m2": m2,
            "SubES_m": m_es,
            "realized_p1_cost_share": p1_share,
            "width_ratio": float(ratio),
            "ratio_se": rse,
            "miscoverage": float(np.mean(np.array(u_fx) < true_rk - 1e-12)),
        })
    return out


# ---------------------------------------------------------------------------
# Part E: Exact Frontier b_min(h0) & Infinite-n Limit R_64^max(G)
# ---------------------------------------------------------------------------

def _table4_frontier_and_limit() -> list[dict]:
    r3 = json.loads((ROOT / "results/tp_pisw/v2_r3_fixes.json").read_text())["part_d_table4_h0"]
    J = np.load(REAL_MAT_PATH)["J"]
    real_probs = J.mean(axis=1)
    k = 64
    p_grid = np.linspace(1e-6, 1.0, 20001)
    p_lp = np.linspace(0.0, 1.0, 1001)
    rows_out = []

    for row in r3:
        dist = row["dist"]
        G = int(row["G"])
        h0 = float(row["mean_h0"])
        # Exact minimax b_min(h0)
        vals = (1.0 - np.power(1.0 - p_grid, k) - h0 * np.power(1.0 - p_grid, G)) / (1.0 - np.power(1.0 - p_grid, G))
        b_min_h0 = float(np.max(vals))
        b_min_0 = float(k / G)

        # Exact binomial population signature pi_j = E[C(G, j) p^j (1-p)^{G-j}]
        j_vec = np.arange(G + 1)
        if dist == "beta_01_10":
            a, b = 0.1, 10.0
            pi_true = np.array([math.comb(G, j) * float(np.exp(betaln(a + j, b + G - j) - betaln(a, b))) for j in j_vec])
        elif dist == "polar_95_05":
            pi_true = np.array([math.comb(G, j) * (0.05 * (0.5 ** G) + (0.95 if j == 0 else 0.0)) for j in j_vec])
        elif dist == "homog_001":
            pi_true = sp_binom.pmf(j_vec, G, 0.01)
        else:  # real_exp2
            pi_true = np.mean(sp_binom.pmf(j_vec[None, :], G, real_probs[:, None]), axis=0)

        # Infinite-n partial identification limit R_64^max(G)
        c_obj = -(1.0 - np.power(1.0 - p_lp, k))
        A_eq = np.vstack([sp_binom.pmf(j, G, p_lp) for j in j_vec])
        res = linprog(c=c_obj, A_eq=A_eq, b_eq=pi_true, bounds=(0.0, 1.0), method="highs")
        r_max_inf = float(-res.fun) if res.success else None
        rows_out.append({
            "dist": dist,
            "G": G,
            "mean_b": row["mean_b"],
            "mean_h0": h0,
            "b_min_h0": b_min_h0,
            "b_min_zero": b_min_0,
            "R64_max_inf_n": r_max_inf,
        })
    return rows_out


# ---------------------------------------------------------------------------
# Part F: Screening False-Certification, Paired Bootstrap, & Matched Curves
# ---------------------------------------------------------------------------

def _screening_audit_5k(name: str, n1_v: int, m2_v: int, n1_s: int, m2_s: int,
                        bmax_s: np.ndarray, bmax_v: np.ndarray, n_trials: int = 5000, seed: int = 9100) -> dict:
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
    # Continuous Seldonian safety margin kappa_max = (tau - R_hat) / max(ub_plug - R_hat, 1e-9)
    kappa_score = np.where(ub_plug > r_hat + 1e-9, (tau - r_hat) / (ub_plug - r_hat), np.where(r_hat <= tau, 1e9, -1e9))

    n_boot = 200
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
        "Plugin_Seldonian_1x": (ub_plug <= tau + 1e-12),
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
        false_cert_cnt = int(np.sum(mask & (ds_pass == 1) & unsafe_mask))
        fc_ci = cp_two_sided_ci(false_cert_cnt, n_unsafe) if n_unsafe > 0 else (0.0, 1.0)
        rules_out[rname] = {
            "n_accept": na,
            "accept_rate": float(na / n_trials),
            "n_pass": n_pass,
            "n_nsf": n_nsf,
            "nsf_rate": float(n_nsf / na) if na > 0 else None,
            "nsf_ci_95": [float(ci[0]), float(ci[1])],
            "n_false_cert_gt_tau": false_cert_cnt,
            "false_cert_rate_given_unsafe": float(false_cert_cnt / max(n_unsafe, 1)),
            "false_cert_ci_95": [float(fc_ci[0]), float(fc_ci[1])],
        }

    # Paired bootstrap comparison on NSF rate differences
    rng_bs = np.random.default_rng(seed + 500)
    def paired_diff(m_a: np.ndarray, m_b: np.ndarray) -> dict:
        idx_b = rng_bs.integers(0, n_trials, size=(2000, n_trials))
        a_m = m_a[idx_b]
        b_m = m_b[idx_b]
        nsf_vec = (1 - ds_pass)[idx_b]
        num_a = np.sum(a_m * nsf_vec, axis=1)
        den_a = np.maximum(np.sum(a_m, axis=1), 1)
        num_b = np.sum(b_m * nsf_vec, axis=1)
        den_b = np.maximum(np.sum(b_m, axis=1), 1)
        diffs = num_a / den_a - num_b / den_b
        obs_diff = float(np.sum(m_a * (1 - ds_pass)) / max(np.sum(m_a), 1) - np.sum(m_b * (1 - ds_pass)) / max(np.sum(m_b), 1))
        p_2s = float(min(1.0, 2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0))))
        return {"obs_diff": obs_diff, "ci_95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))], "paired_boot_p": p_2s}

    matched_curves = []
    for target_acc in (0.05, 0.10, 0.15, 0.20):
        k_top = int(round(target_acc * n_trials))
        row_m = {"accept_rate": target_acc}
        for label, score in (("BetaPost", -probs), ("Plugin_Kappa", -kappa_score), ("Naive_ValUB", val_ub)):
            sel = np.argsort(score, kind="mergesort")[:k_top]
            n_nsf_m = int(k_top - np.sum(ds_pass[sel]))
            row_m[label] = {"nsf_rate": float(n_nsf_m / k_top), "n_pass": int(np.sum(ds_pass[sel]))}
        matched_curves.append(row_m)

    return {
        "split": name,
        "n_trials": n_trials,
        "n_unsafe_true_gt_tau": n_unsafe,
        "rules": rules_out,
        "paired_diff_betapost_minus_naive203": paired_diff(masks["BetaPost_ge_0.90"], masks["Naive_ValUB_fixed_0.203"]),
        "paired_diff_betapost_minus_plugin2x": paired_diff(masks["BetaPost_ge_0.90"], masks["Plugin_Seldonian_2x"]),
        "matched_curves": matched_curves,
    }


def main() -> None:
    t0 = time.time()
    n_workers = min(8, os.cpu_count() or 4)
    print("[r4_fixes] Running Parts A-F CPU computations...", flush=True)

    # Cap-binding probability P(n1 - X1 < m2_plan) and realized expected cost shares
    op_specs = [
        {"name": "polar_80_20_256", "n1": 1100, "m2": 190, "p1": _exact_polar_ref(0.20, 0.5, 0.0, 256, 4)["p1"], "q0": _exact_polar_ref(0.20, 0.5, 0.0, 256, 4)["q0"],
         "c1": _exact_polar_ref(0.20, 0.5, 0.0, 256, 4)["c1"], "c2": _exact_polar_ref(0.20, 0.5, 0.0, 256, 4)["c2"], "C": 51200.0},
        {"name": "polar_70_30_256", "n1": 1100, "m2": 193, "p1": _exact_polar_ref(0.30, 0.5, 0.0, 256, 4)["p1"], "q0": _exact_polar_ref(0.30, 0.5, 0.0, 256, 4)["q0"],
         "c1": _exact_polar_ref(0.30, 0.5, 0.0, 256, 4)["c1"], "c2": _exact_polar_ref(0.30, 0.5, 0.0, 256, 4)["c2"], "C": 51200.0},
        {"name": "polar_95_05_256", "n1": 1100, "m2": 186, "p1": _exact_polar_ref(0.05, 0.5, 0.0, 256, 4)["p1"], "q0": _exact_polar_ref(0.05, 0.5, 0.0, 256, 4)["q0"],
         "c1": _exact_polar_ref(0.05, 0.5, 0.0, 256, 4)["c1"], "c2": _exact_polar_ref(0.05, 0.5, 0.0, 256, 4)["c2"], "C": 51200.0},
        {"name": "polar_80_20_1024", "n1": 1100, "m2": 55, "p1": _exact_polar_ref(0.20, 0.5, 0.0, 1024, 4)["p1"], "q0": _exact_polar_ref(0.20, 0.5, 0.0, 1024, 4)["q0"],
         "c1": _exact_polar_ref(0.20, 0.5, 0.0, 1024, 4)["c1"], "c2": _exact_polar_ref(0.20, 0.5, 0.0, 1024, 4)["c2"], "C": 60000.0},
        {"name": "asym_0.20_0.005_r40", "n1": 1000, "m2": 75, "p1": 0.20, "q0": 0.005, "c1": 1.0, "c2": 40.0, "C": 4000.0},
        {"name": "asym_0.20_0.005_r100", "n1": 1000, "m2": 30, "p1": 0.20, "q0": 0.005, "c1": 1.0, "c2": 100.0, "C": 4000.0},
        {"name": "asym_0.30_0.010_r40", "n1": 1000, "m2": 75, "p1": 0.30, "q0": 0.010, "c1": 1.0, "c2": 40.0, "C": 4000.0},
        {"name": "asym_0.30_0.100_r40", "n1": 1000, "m2": 75, "p1": 0.30, "q0": 0.100, "c1": 1.0, "c2": 40.0, "C": 4000.0},
        {"name": "asym_0.295_0.418_r40", "n1": 1000, "m2": 75, "p1": 0.295, "q0": 0.418, "c1": 1.0, "c2": 40.0, "C": 4000.0},
        {"name": "beta_01_10_256", "n1": 1100, "m2": 229, "p1": _exact_beta_ref(0.1, 10.0, 256, 4)["p1"], "q0": _exact_beta_ref(0.1, 10.0, 256, 4)["q0"],
         "c1": _exact_beta_ref(0.1, 10.0, 256, 4)["c1"], "c2": _exact_beta_ref(0.1, 10.0, 256, 4)["c2"], "C": 51200.0},
        {"name": "homog_001_256", "n1": 1100, "m2": 509, "p1": _exact_homog_ref(0.01, 256, 4)["p1"], "q0": _exact_homog_ref(0.01, 256, 4)["q0"],
         "c1": _exact_homog_ref(0.01, 256, 4)["c1"], "c2": _exact_homog_ref(0.01, 256, 4)["c2"], "C": 51200.0},
        {"name": "real_exp2_perm_worst", "n1": 625, "m2": 125, "p1": 0.2618097, "q0": 0.4271705, "c1": 3.446485, "c2": 42.404197, "C": 10000.0},
    ]
    cap_cost_audit = {}
    for ospec in op_specs:
        # P(n1 - X1 < m2) = P(X1 > n1 - m2) = sf(n1 - m2, n1, p1)
        p_bind = float(sp_binom.sf(ospec["n1"] - ospec["m2"], ospec["n1"], ospec["p1"]))
        exp_cost = float(ospec["n1"] * ospec["c1"] + ospec["m2"] * ospec["c2"])
        cap_cost_audit[ospec["name"]] = {"p_cap_binds": p_bind, "realized_cost_pct_C": float(100.0 * exp_cost / ospec["C"])}

    op_dims = [(1100, 190), (1000, 75), (1000, 30), (625, 125)]
    ablation_tasks = [
        {"cell_id": "polar_80_20_256", "kind": "polar", "w_hot": 0.20, "p_hot": 0.5, "eps": 0.0, "k": 256, "C": 51200.0, "seed": 3101},
        {"cell_id": "polar_70_30_256", "kind": "polar", "w_hot": 0.30, "p_hot": 0.5, "eps": 0.0, "k": 256, "C": 51200.0, "seed": 3102},
        {"cell_id": "polar_95_05_256", "kind": "polar", "w_hot": 0.05, "p_hot": 0.5, "eps": 0.0, "k": 256, "C": 51200.0, "seed": 3103},
        {"cell_id": "polar_80_20_1024", "kind": "polar", "w_hot": 0.20, "p_hot": 0.5, "eps": 0.0, "k": 1024, "C": 60000.0, "seed": 3104},
        {"cell_id": "asym_0.20_0.005_r40", "kind": "asym", "p1": 0.20, "q0": 0.005, "r": 40.0, "C": 4000.0, "seed": 3105},
        {"cell_id": "asym_0.30_0.100_r40", "kind": "asym", "p1": 0.30, "q0": 0.100, "r": 40.0, "C": 4000.0, "seed": 3106},
    ]
    rare_tasks = [
        {"cell_id": "polar_98_02_256", "spec": {"kind": "polar", "w_hot": 0.02, "p_hot": 0.5, "eps": 0.0}, "seed": 3201},
        {"cell_id": "polar_99_01_256", "spec": {"kind": "polar", "w_hot": 0.01, "p_hot": 0.5, "eps": 0.0}, "seed": 3202},
        {"cell_id": "polar_995_005_256", "spec": {"kind": "polar", "w_hot": 0.005, "p_hot": 0.5, "eps": 0.0}, "seed": 3203},
    ]

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        f_op = [ex.submit(_op_miscov_worker, d) for d in op_dims]
        f_abl = [ex.submit(_ablation_cell_worker, t) for t in ablation_tasks]
        f_suf = ex.submit(_suffix_max_ablation)
        f_real_shards = [ex.submit(_real_perm_shard, (250, 4400 + i)) for i in range(4)]
        f_rare = [ex.submit(_rare_worker, t) for t in rare_tasks]
        f_cap = ex.submit(_cap_sensitivity_polar)
        f_t4lim = ex.submit(_table4_frontier_and_limit)
        bmax_futs = {d: ex.submit(_precompute_bmax_table, d[0], d[1], 0.25, 1e-4) for d in [(400, 80), (600, 120), (200, 40), (1000, 200)]}

        op_miscov = [f.result() for f in f_op]
        print(f"  [pool] Part A operating miscov done ({time.time() - t0:.1f}s)", flush=True)
        ablation = [f.result() for f in f_abl]
        suffix_ablation = f_suf.result()
        print(f"  [pool] Part B ordering & suffix-max ablations done ({time.time() - t0:.1f}s)", flush=True)

        real_shards = [f.result() for f in f_real_shards]
        r_true_rp = real_shards[0]["true_rk"]
        merged_u = {m: np.concatenate([s["ubs"][m] for s in real_shards]) for m in real_shards[0]["ubs"]}
        merged_c = {m: np.concatenate([s["costs"][m] for s in real_shards]) for m in real_shards[0]["costs"]}
        n_rp = len(merged_u["SubES"])
        w_se_rp = float(np.mean(merged_u["SubES"] - r_true_rp))
        se_se_rp = float(np.std(merged_u["SubES"] - r_true_rp, ddof=1) / np.sqrt(n_rp))
        rp_res = {}
        for m, arr in merged_u.items():
            ws = arr - r_true_rp
            wm = float(np.mean(ws))
            ratio = wm / w_se_rp
            sem = float(np.std(ws, ddof=1) / np.sqrt(n_rp))
            rse = float(abs(ratio) * np.hypot(sem / max(abs(wm), 1e-9), se_se_rp / max(abs(w_se_rp), 1e-9)))
            rp_res[m] = {
                "width": wm,
                "width_ratio": float(ratio),
                "ratio_se": rse,
                "miscoverage": float(np.mean(arr < r_true_rp - 1e-12)),
                "mean_cost_pct_C": float(100.0 * np.mean(merged_c[m]) / 10000.0),
            }
        real_cost_matched = {
            "true_rk": r_true_rp,
            "oracle_design": {"G1": real_shards[0]["ora_G1"], "n1": real_shards[0]["ora_n1"], "m2": real_shards[0]["ora_m2"]},
            "n_trials": n_rp,
            "results": rp_res,
        }
        print(f"  [pool] Part C real_exp2_perm cost-matched done ({time.time() - t0:.1f}s)", flush=True)

        rare_res = [f.result() for f in f_rare]
        cap_sens = f_cap.result()
        t4_frontier = f_t4lim.result()
        bmax_map = {d: fut.result() for d, fut in bmax_futs.items()}
        print(f"  [pool] Parts D & E done ({time.time() - t0:.1f}s); running Part F paired screening...", flush=True)

    scr_f = {
        "main_400_to_600": _screening_audit_5k("main_400_to_600", 400, 80, 600, 120, bmax_map[(600, 120)], bmax_map[(400, 80)], 5000, 9201),
        "tight_400_to_200": _screening_audit_5k("tight_400_to_200", 400, 80, 200, 40, bmax_map[(200, 40)], bmax_map[(400, 80)], 5000, 9202),
        "large_200_to_1000": _screening_audit_5k("large_200_to_1000", 200, 40, 1000, 200, bmax_map[(1000, 200)], bmax_map[(200, 40)], 5000, 9203),
    }

    out = {
        "elapsed_sec": float(time.time() - t0),
        "part_a_cap_and_cost_audit": cap_cost_audit,
        "part_a_operating_miscov": op_miscov,
        "part_b_ablation": ablation,
        "part_b_suffix_max": suffix_ablation,
        "part_c_real_perm_cost_matched": real_cost_matched,
        "part_d_rare_risk": rare_res,
        "part_d_cap_sensitivity": cap_sens,
        "part_e_table4_frontier": t4_frontier,
        "part_f_screening_audit": scr_f,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"[r4_fixes] Saved {OUT_PATH} in {out['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
