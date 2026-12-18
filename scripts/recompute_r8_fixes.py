"""
CPU recomputations for Round-8 Fable Review items:
  Part A: Resolve homog_001 (1.504x vs ~1.02x) and beta_01_10 (1.057x) using parallel
          exact binomial summation for beta_01_10 (1100,229 | 254), beta_01_10 WC (1100,185),
          homog_001 WC (1100,185), and 1,000-draw deduplicated parallel MC for homog_001
          oracle-cost (1100,509 | 554), plus 1,000-trial Pilot5/Pilot10 runs.
  Part B: Full Berger-Boos (gamma=1e-3) exact miscoverage audit across all 4 small-n
          10x10 grids and all 4 operating-size 42-point grids (direct exact R_k check).
  Part C: Exact Berger-Boos (gamma=1e-3) binomial summation widths across the remaining
          Table 2 cells (polar_98_02, 99_01, 995_005, eps=1e-4, 3e-4, asym cells).

Run via:
    uv run python scripts/recompute_r8_fixes.py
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

import numpy as np  # noqa: E402
from scipy.special import betainc  # noqa: E402
from scipy.stats import beta as sp_beta  # noqa: E402
from scipy.stats import binom as sp_binom  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.exp_tp_pisw_v2_cpu_gate_v2 import G1_GRID_64, _draw_first_hit, _sample_mixture  # noqa: E402
from scripts.recompute_r2_fixes import _run_pilot_seq  # noqa: E402
from scripts.recompute_r3_fixes import _exact_beta_ref, _exact_homog_ref  # noqa: E402
from scripts.recompute_r7_fixes import _bb_exact_cell_worker  # noqa: E402
from seldonian.llm.tp_pisw import (  # noqa: E402
    _binom_pmf_batch,
    _exact2bin_precompute,
    cp_upper,
    exact_2bin_upper,
    select_two_phase_design,
)

DELTA = 0.05
OUT_PATH = ROOT / "results" / "tp_pisw" / "v2_r8_fixes.json"


def _exact_subes_sum(m_es: int, true_rk: float, c_full_es: float, c_tot: float) -> dict:
    pmf = sp_binom.pmf(np.arange(m_es + 1), m_es, true_rk)
    idx = np.nonzero(pmf > 1e-11)[0]
    w_sum, miss_sum = 0.0, 0.0
    for x_i in idx:
        x = int(x_i)
        p = float(pmf[x])
        u = float(cp_upper(x, m_es, DELTA))
        w_sum += p * (u - true_rk)
        if u < true_rk - 1e-12:
            miss_sum += p
    return {
        "m_es": m_es,
        "abs_width": float(w_sum),
        "miscoverage": float(miss_sum),
        "expected_cost_pct_C": float(100.0 * m_es * c_full_es / c_tot),
    }


def _eval_pair_batch_worker(task: dict) -> dict:
    """Evaluate a batch of (x1, x2) pairs in parallel for exact sum or deduplicated MC."""
    n1 = int(task["n1"])
    m2 = int(task["m2"])
    pairs = task["pairs"]
    vals = []
    for x1, x2 in pairs:
        u = float(exact_2bin_upper(int(x1), n1, int(x2), m2, delta=DELTA, ordering="studentized", tol=1e-4))
        vals.append((int(x1), int(x2), u))
    return {"task_type": "pair_batch", "tag": task["tag"], "vals": vals}


def _pilot_shard(args: tuple) -> dict:
    cid, spec, n_trials, seed = args
    k, c_tot, n1_max = 256, 51200.0, 1100
    rng = np.random.default_rng(seed)
    cache: dict[tuple[int, int, int, int], float] = {}
    ubs = {"Pilot5": [], "Pilot10": []}
    costs = {"Pilot5": [], "Pilot10": []}
    g0_cnt = {"Pilot5": 0, "Pilot10": 0}

    def eval_e2b(x1: int, n1: int, x2: int, m2: int) -> float:
        key = (x1, n1, x2, m2)
        if key not in cache:
            cache[key] = float(exact_2bin_upper(x1, n1, x2, m2, delta=DELTA, ordering="studentized", tol=1e-4))
        return cache[key]

    for _ in range(n_trials):
        for lbl, fpil in (("Pilot5", 0.05), ("Pilot10", 0.10)):
            p1_p, q0_p, c1_p, c2_p, c_pil = _run_pilot_seq(spec, k, fpil * c_tot, rng, G1_GRID_64)
            c_ev = max(c_tot - c_pil, 1.0)
            des_p = select_two_phase_design(
                p1_p, q0_p, c1_p, c2_p, c_ev, n1_max=n1_max, delta=DELTA,
                candidate_G1=G1_GRID_64, shortlist_k=6, n_mc=3, tol=3e-4,
            )
            if int(des_p["G1"]) == 0:
                g0_cnt[lbl] += 1
                pil_es = c1_p[4] + (1.0 - p1_p[4]) * c2_p[4]
                me = min(n1_max, max(1, int(c_ev / max(pil_es, 1e-6))))
                tp = _draw_first_hit(_sample_mixture(spec, me, rng), k, rng)
                ubs[lbl].append(float(cp_upper(int(np.sum(tp <= k)), me, DELTA)))
                costs[lbl].append(c_pil + float(np.sum(np.minimum(tp, k))))
            else:
                g1p, n1p, m2p = int(des_p["G1"]), int(des_p["n1"]), int(des_p["m2_plan"])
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
                ubs[lbl].append(eval_e2b(x1p, n1p, x2p, m2p))
                costs[lbl].append(c_pil + cp1p + cp2p)

    return {"task_type": "pilot", "cid": cid, "ubs": ubs, "costs": costs, "g0_cnt": g0_cnt}


def _bb_is_rejected_at_theta(x1: int, n1: int, x2: int, m2_plan: int, theta: float, tbl: dict, gamma_bb: float = 0.001) -> bool:
    """Direct exact test of U_BB(x1, x2) < theta without 26-step bisection."""
    if min(m2_plan, n1 - x1) <= 0 or x1 == n1 or theta >= 1.0 - 1e-12:
        return False
    p1_lo_bb = float(sp_beta.ppf(gamma_bb / 2.0, x1, n1 - x1 + 1)) if x1 > 0 else 0.0
    if theta < p1_lo_bb:
        return False
    p1_hi_bb = float(sp_beta.ppf(1.0 - gamma_bb / 2.0, x1 + 1, n1 - x1)) if x1 < n1 else 1.0

    n_main = tbl["n_main"]
    m2_vec = tbl["m2_vec"]
    log_comb = tbl["log_comb"]
    log_comb_m2 = tbl["log_comb_m2"]
    s_obs = float(tbl["eval_S_row"](x1)[x2])

    mk2_all = np.full(n1 + 1, -1, dtype=int)
    if n_main > 0:
        q0_t = (np.arange(m2_plan + 1) + 0.5) / (m2_plan + 1.0)
        p1_t = (np.arange(n_main) + 0.5) / (n1 + 1.0)
        est0 = 1.0 - (1.0 - p1_t) * (1.0 - q0_t[0])
        var0 = ((1.0 - q0_t[0]) ** 2) * p1_t * (1.0 - p1_t) / n1 + ((1.0 - p1_t) ** 2) * q0_t[0] * (1.0 - q0_t[0]) / m2_plan
        cand = np.nonzero(est0 + tbl["z_val"] * np.sqrt(np.maximum(var0, 0.0)) <= s_obs + 1e-15)[0]
        for s_idx in range(0, len(cand), 512):
            cr = cand[s_idx : s_idx + 512]
            pt = p1_t[cr][:, None]
            qt = q0_t[None, :]
            est = 1.0 - (1.0 - pt) * (1.0 - qt)
            var = ((1.0 - qt) ** 2) * pt * (1.0 - pt) / n1 + ((1.0 - pt) ** 2) * qt * (1.0 - qt) / m2_plan
            S_blk = np.maximum.accumulate(est + tbl["z_val"] * np.sqrt(np.maximum(var, 0.0)), axis=1)
            mk2_all[cr] = np.sum(S_blk <= s_obs + 1e-15, axis=1) - 1
    for k1 in range(n_main, n1):
        mk2_all[k1] = int(np.searchsorted(tbl["eval_S_row"](k1), s_obs + 1e-15, side="right") - 1)

    active_idx = np.nonzero(mk2_all >= 0)[0]
    if len(active_idx) == 0:
        return True
    k_end = int(active_idx[-1])
    mk2_sub = mk2_all[: k_end + 1]
    mk2_main = mk2_sub[: min(n_main, k_end + 1)]
    tail_start = min(n_main, k_end + 1)
    mk2_tail = mk2_sub[tail_start:]
    m2_tail = m2_vec[tail_start : k_end + 1]
    needs_suffix = bool((len(mk2_tail) > 0) or (k_end > 0 and np.any(np.diff(mk2_main) > 0)))
    delta_eff = DELTA - gamma_bb

    def eval_E(p1_arr: np.ndarray, q0_arr: np.ndarray) -> np.ndarray:
        p1_a = np.asarray(p1_arr, dtype=float)
        q0_a = np.clip(np.asarray(q0_arr, dtype=float), 0.0, 1.0)
        n_q = len(q0_a)
        G_mat = np.zeros((n_q, k_end + 1), dtype=float)
        if len(mk2_main) > 0:
            pmf_m2 = _binom_pmf_batch(m2_plan, q0_a, log_comb_m2, m2_plan)
            cdf = np.empty((n_q, m2_plan + 2), dtype=float)
            cdf[:, 0] = 0.0
            cdf[:, 1:] = np.minimum(np.cumsum(pmf_m2, axis=1), 1.0)
            G_mat[:, : len(mk2_main)] = cdf[:, mk2_main + 1]
        if len(mk2_tail) > 0:
            ge = mk2_tail >= m2_tail
            lt = (mk2_tail >= 0) & (~ge)
            G_mat[:, tail_start:][:, ge] = 1.0
            if np.any(lt):
                m2_lt = m2_tail[lt]
                k2_lt = mk2_tail[lt]
                gt = np.ones((n_q, len(m2_lt)), dtype=float)
                pos = m2_lt > 0
                if np.any(pos):
                    gt[:, pos] = betainc((m2_lt[pos] - k2_lt[pos])[None, :], (k2_lt[pos] + 1.0)[None, :], (1.0 - q0_a)[:, None])
                G_mat[:, tail_start:][:, lt] = gt
        G_tilde = np.maximum.accumulate(G_mat[:, ::-1], axis=1)[:, ::-1] if needs_suffix else G_mat
        pmf1 = _binom_pmf_batch(n1, p1_a, log_comb, k_end)
        return np.sum(pmf1 * G_tilde, axis=1)

    hi_cap = min(theta, p1_hi_bb)
    lo_cap = p1_lo_bb
    if hi_cap <= lo_cap + 1e-15:
        q0_v = np.clip(1.0 - (1.0 - theta) / max(1.0 - lo_cap, 1e-15), 0.0, 1.0)
        return float(eval_E(np.array([lo_cap]), np.array([q0_v]))[0]) <= delta_eff
    edges = np.linspace(lo_cap, hi_cap, 33)
    lo, hi = edges[:-1], edges[1:]
    for _ in range(14):
        q_lo = np.clip(1.0 - (1.0 - theta) / np.maximum(1.0 - lo, 1e-15), 0.0, 1.0)
        if np.any(eval_E(lo, q_lo) > delta_eff):
            return False
        q_hi = np.clip(1.0 - (1.0 - theta) / np.maximum(1.0 - hi, 1e-15), 0.0, 1.0)
        active = eval_E(lo, q_hi) > delta_eff
        if not np.any(active):
            return True
        lo, hi = lo[active], hi[active]
        mid = 0.5 * (lo + hi)
        lo = np.concatenate([lo, mid])
        hi = np.concatenate([mid, hi])
    return False


def _bb_miscov_worker(task: dict) -> dict:
    n1, m2 = int(task["n1"]), int(task["m2"])
    tbl = _exact2bin_precompute(n1, m2, DELTA, "studentized")
    p1_grid = task["p1_grid"]
    q0_grid = task["q0_grid"]
    max_miscov = -1.0
    worst_pt = (0.0, 0.0)
    for p1 in p1_grid:
        pmf1 = sp_binom.pmf(np.arange(n1 + 1), n1, p1)
        idx1 = np.nonzero(pmf1 > 1e-9)[0]
        for q0 in q0_grid:
            rk = float(1.0 - (1.0 - p1) * (1.0 - q0))
            theta_chk = rk - 1e-12
            miss = 0.0
            for x1_i in idx1:
                x1 = int(x1_i)
                m2o = min(m2, n1 - x1)
                if m2o <= 0 or x1 == n1:
                    continue
                if not _bb_is_rejected_at_theta(x1, n1, 0, m2, theta_chk, tbl, gamma_bb=0.001):
                    continue
                lo, hi = 0, m2o
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if _bb_is_rejected_at_theta(x1, n1, mid, m2, theta_chk, tbl, gamma_bb=0.001):
                        lo = mid
                    else:
                        hi = mid - 1
                miss += float(pmf1[x1]) * float(sp_binom.cdf(lo, m2o, q0))
            if miss > max_miscov:
                max_miscov, worst_pt = miss, (p1, q0)
    return {
        "task_type": "bb_grid",
        "n1": n1,
        "m2_plan": m2,
        "grid_type": task["grid_type"],
        "max_miscov": float(max_miscov),
        "worst_pt": [float(worst_pt[0]), float(worst_pt[1])],
    }


def _bb_cell_wrapper(task: dict) -> dict:
    res = _bb_exact_cell_worker(task)
    res["task_type"] = "bb_cell"
    return res


def _build_exact_pairs(n1: int, m2_plan: int, p1: float, q0: float, c1: float, c2: float, c_tot: float, wt_thr: float) -> tuple[list[tuple[int, int]], dict[tuple[int, int], float], float, float]:
    pmf1 = sp_binom.pmf(np.arange(n1 + 1), n1, p1)
    idx1 = np.nonzero(pmf1 > 1e-8)[0]
    pmf2_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    weights: dict[tuple[int, int], float] = {}
    exp_m2 = 0.0
    for x1_i in idx1:
        x1 = int(x1_i)
        p_1 = float(pmf1[x1])
        m2o = min(m2_plan, n1 - x1)
        exp_m2 += p_1 * m2o
        if m2o <= 0:
            weights[(x1, 0)] = p_1
            continue
        if m2o not in pmf2_cache:
            pmf2 = sp_binom.pmf(np.arange(m2o + 1), m2o, q0)
            pmf2_cache[m2o] = (pmf2, np.nonzero(pmf2 > 1e-8)[0])
        pmf2, idx2 = pmf2_cache[m2o]
        for x2_i in idx2:
            x2 = int(x2_i)
            wt = p_1 * float(pmf2[x2])
            if wt >= wt_thr:
                weights[(x1, x2)] = wt
    pairs = list(weights.keys())
    cov = float(sum(weights.values()))
    exp_cost_pct = 100.0 * (n1 * c1 + exp_m2 * c2) / c_tot
    return pairs, weights, cov, exp_cost_pct


def main() -> None:
    t0 = time.time()
    n_workers = min(8, os.cpu_count() or 4)
    print(f"[r8_fixes] Starting parallel R8 run with {n_workers} workers...", flush=True)

    b_ref = _exact_beta_ref(0.1, 10.0, 256, 4)
    h_ref = _exact_homog_ref(0.01, 256, 4)
    orc_meta = {}
    pair_specs = {}
    batch_tasks = []

    for cid, ref in (("homog_001", h_ref), ("beta_01_10", b_ref)):
        p1, q0, c1, c2 = ref["p1"], ref["q0"], ref["c1"], ref["c2"]
        m_es_ora = min(1100, int(51200.0 / ref["c_full_es"]))
        m_es_wc = 200
        m2_ora = max(1, int((51200.0 - 1100 * c1) / c2))
        m2_wc = 185

        se_ora = _exact_subes_sum(m_es_ora, ref["true_rk"], ref["c_full_es"], 51200.0)
        se_wc = _exact_subes_sum(m_es_wc, ref["true_rk"], ref["c_full_es"], 51200.0)
        orc_meta[cid] = {
            "true_rk": float(ref["true_rk"]),
            "p1": float(p1),
            "q0": float(q0),
            "c1_4": float(c1),
            "c2_4": float(c2),
            "c_full_es": float(ref["c_full_es"]),
            "SubES_Ora": se_ora,
            "SubES_WC": se_wc,
        }

        if cid == "beta_01_10":
            for tag, m2p in (("beta_Fixed_Ora", m2_ora), ("beta_Fixed_WC", m2_wc)):
                pairs, weights, cov, exp_cost = _build_exact_pairs(1100, m2p, p1, q0, c1, c2, 51200.0, 1e-8)
                pair_specs[tag] = {"cid": cid, "mode": "exact", "n1": 1100, "m2": m2p, "weights": weights, "cov": cov, "exp_cost_pct_C": exp_cost}
                chunks = np.array_split(pairs, 4)
                for ch in chunks:
                    if len(ch) > 0:
                        batch_tasks.append({"tag": tag, "n1": 1100, "m2": m2p, "pairs": [(int(a), int(b)) for a, b in ch]})
        else:
            # homog_001 Fixed_WC: exact weighted summation covering >99.9% probability mass
            pairs_wc, weights_wc, cov_wc, exp_cost_wc = _build_exact_pairs(1100, m2_wc, p1, q0, c1, c2, 51200.0, 1e-6)
            pair_specs["homog_Fixed_WC"] = {"cid": cid, "mode": "exact", "n1": 1100, "m2": m2_wc, "weights": weights_wc, "cov": cov_wc, "exp_cost_pct_C": exp_cost_wc}
            for ch in np.array_split(pairs_wc, 8):
                if len(ch) > 0:
                    batch_tasks.append({"tag": "homog_Fixed_WC", "n1": 1100, "m2": m2_wc, "pairs": [(int(a), int(b)) for a, b in ch]})

            # homog_001 Fixed_Ora (1100, 509): 1,000 deduplicated draws evaluated in parallel (~491 unique pairs)
            rng_d = np.random.default_rng(9150)
            x1_d = rng_d.binomial(1100, p1, size=1000)
            m2_d = np.minimum(m2_ora, 1100 - x1_d)
            x2_d = rng_d.binomial(m2_d, q0)
            draws_ora = [(int(a), int(b)) for a, b in zip(x1_d, x2_d)]
            uniq_ora = sorted(set(draws_ora))
            exp_cost_ora = 100.0 * (1100 * c1 + m2_ora * c2) / 51200.0
            pair_specs["homog_Fixed_Ora"] = {"cid": cid, "mode": "mc_1k", "n1": 1100, "m2": m2_ora, "draws": draws_ora, "exp_cost_pct_C": exp_cost_ora}
            for ch in np.array_split(uniq_ora, 16):
                if len(ch) > 0:
                    batch_tasks.append({"tag": "homog_Fixed_Ora", "n1": 1100, "m2": m2_ora, "pairs": [(int(a), int(b)) for a, b in ch]})

    shards = []
    for i in range(4):
        shards.append(("homog_001", {"kind": "homog", "p": 0.01}, 250, 9100 + i))
        shards.append(("beta_01_10", {"kind": "beta", "a": 0.1, "b": 10.0}, 250, 9200 + i))

    p1_10 = (0.01, 0.02, 0.04, 0.08, 0.15, 0.20, 0.30, 0.40, 0.50, 0.65)
    q0_10 = (0.005, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.65)
    p1_42 = (0.005, 0.02, 0.05, 0.15, 0.25, 0.40, 0.65)
    q0_42 = (0.002, 0.01, 0.05, 0.15, 0.35, 0.60)
    bb_grid_tasks = [
        {"n1": 40, "m2": 20, "grid_type": "10x10", "p1_grid": p1_10, "q0_grid": q0_10},
        {"n1": 40, "m2": 40, "grid_type": "10x10", "p1_grid": p1_10, "q0_grid": q0_10},
        {"n1": 60, "m2": 30, "grid_type": "10x10", "p1_grid": p1_10, "q0_grid": q0_10},
        {"n1": 80, "m2": 20, "grid_type": "10x10", "p1_grid": p1_10, "q0_grid": q0_10},
        {"n1": 1100, "m2": 190, "grid_type": "42pt", "p1_grid": p1_42, "q0_grid": q0_42},
        {"n1": 1000, "m2": 75, "grid_type": "42pt", "p1_grid": p1_42, "q0_grid": q0_42},
        {"n1": 1000, "m2": 30, "grid_type": "42pt", "p1_grid": p1_42, "q0_grid": q0_42},
        {"n1": 625, "m2": 125, "grid_type": "42pt", "p1_grid": p1_42, "q0_grid": q0_42},
    ]

    bb_more_cells = [
        {"cell_id": "polar_98_02_256", "kind": "polar", "w_hot": 0.02, "p_hot": 0.5, "eps": 0.0, "k": 256, "C": 51200.0},
        {"cell_id": "polar_99_01_256", "kind": "polar", "w_hot": 0.01, "p_hot": 0.5, "eps": 0.0, "k": 256, "C": 51200.0},
        {"cell_id": "polar_995_005_256", "kind": "polar", "w_hot": 0.005, "p_hot": 0.5, "eps": 0.0, "k": 256, "C": 51200.0},
        {"cell_id": "polar_80_20_eps1e4", "kind": "polar", "w_hot": 0.20, "p_hot": 0.5, "eps": 1e-4, "k": 256, "C": 51200.0},
        {"cell_id": "polar_80_20_eps3e4", "kind": "polar", "w_hot": 0.20, "p_hot": 0.5, "eps": 3e-4, "k": 256, "C": 51200.0},
        {"cell_id": "asym_0.20_0.005_r100", "kind": "asym", "p1": 0.20, "q0": 0.005, "r": 100.0, "C": 4000.0},
        {"cell_id": "asym_0.30_0.010_r40", "kind": "asym", "p1": 0.30, "q0": 0.010, "r": 40.0, "C": 4000.0},
        {"cell_id": "asym_0.295_0.418_r40", "kind": "asym", "p1": 0.295, "q0": 0.418, "r": 40.0, "C": 4000.0},
    ]

    print(f"[r8_fixes] Submitting {len(batch_tasks)} fixed batches, {len(shards)} pilot shards, {len(bb_grid_tasks)} BB grids, {len(bb_more_cells)} BB cells...", flush=True)
    pair_lookup: dict[str, dict[tuple[int, int], float]] = {t: {} for t in pair_specs}
    sh_res, bg_res, bc_res = [], [], []
    done_cnt = 0
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = (
            [ex.submit(_eval_pair_batch_worker, bt) for bt in batch_tasks]
            + [ex.submit(_pilot_shard, sh) for sh in shards]
            + [ex.submit(_bb_miscov_worker, t) for t in bb_grid_tasks]
            + [ex.submit(_bb_cell_wrapper, c) for c in bb_more_cells]
        )
        n_futs = len(futs)
        for f in as_completed(futs):
            res = f.result()
            done_cnt += 1
            tt = res["task_type"]
            if tt == "pair_batch":
                lk = pair_lookup[res["tag"]]
                for x1, x2, u in res["vals"]:
                    lk[(x1, x2)] = u
                if done_cnt % 6 == 0:
                    print(f"[r8_fixes] Progress {done_cnt}/{n_futs} ({time.time()-t0:.1f}s)", flush=True)
            elif tt == "pilot":
                sh_res.append(res)
                print(f"[r8_fixes] Pilot shard {res['cid']} done ({done_cnt}/{n_futs}, {time.time()-t0:.1f}s)", flush=True)
            elif tt == "bb_grid":
                bg_res.append(res)
                print(
                    f"[r8_fixes] BB grid ({res['n1']},{res['m2_plan']}) {res['grid_type']}: max_miscov={res['max_miscov']:.6f} @ {res['worst_pt']}",
                    flush=True,
                )
            else:
                bc_res.append(res)
                print(f"[r8_fixes] BB cell {res['cell_id']}: {res['width_ratio']:.4f}x (miss={res['miscov']:.5f})", flush=True)

    bg_order = {(t["n1"], t["m2"]): i for i, t in enumerate(bb_grid_tasks)}
    bg_res.sort(key=lambda r: bg_order[(r["n1"], r["m2_plan"])])
    bc_order = {c["cell_id"]: i for i, c in enumerate(bb_more_cells)}
    bc_res.sort(key=lambda r: bc_order[r["cell_id"]])

    for tag, spec in pair_specs.items():
        cid = spec["cid"]
        rk = orc_meta[cid]["true_rk"]
        w_ora = orc_meta[cid]["SubES_Ora"]["abs_width"]
        w_wc = orc_meta[cid]["SubES_WC"]["abs_width"]
        lk = pair_lookup[tag]
        if spec["mode"] == "exact":
            w_sum = sum(wt * (lk[k] - rk) for k, wt in spec["weights"].items()) / spec["cov"]
            miss_sum = sum(wt for k, wt in spec["weights"].items() if lk[k] < rk - 1e-12)
            entry = {
                "n1": spec["n1"],
                "m2_plan": spec["m2"],
                "abs_width": float(w_sum),
                "ratio_vs_subes_ora": float(w_sum / w_ora),
                "ratio_vs_subes_wc": float(w_sum / w_wc),
                "miscoverage": float(miss_sum),
                "expected_cost_pct_C": float(spec["exp_cost_pct_C"]),
                "mass_covered": float(spec["cov"]),
                "mode": "exact",
            }
        else:
            ubs = np.array([lk[k] for k in spec["draws"]], dtype=float)
            ws = ubs - rk
            wm = float(np.mean(ws))
            se = float(np.std(ws, ddof=1) / np.sqrt(len(ws)))
            entry = {
                "n1": spec["n1"],
                "m2_plan": spec["m2"],
                "abs_width": wm,
                "ratio_vs_subes_ora": float(wm / w_ora),
                "ratio_se_vs_ora": float(se / w_ora),
                "ratio_vs_subes_wc": float(wm / w_wc),
                "miscoverage": float(np.mean(ubs < rk - 1e-12)),
                "expected_cost_pct_C": float(spec["exp_cost_pct_C"]),
                "n_draws": len(spec["draws"]),
                "n_unique_pairs": len(lk),
                "mode": "mc_1k_dedup",
            }
        field = "Fixed_Ora" if tag.endswith("Ora") else "Fixed_WC"
        orc_meta[cid][field] = entry

    pilot_summary = {}
    for cid in ("homog_001", "beta_01_10"):
        part = [r for r in sh_res if r["cid"] == cid]
        rk = orc_meta[cid]["true_rk"]
        w_ora_exact = orc_meta[cid]["SubES_Ora"]["abs_width"]
        res_m = {}
        for m in ("Pilot5", "Pilot10"):
            arr = np.concatenate([r["ubs"][m] for r in part])
            cs = np.concatenate([r["costs"][m] for r in part])
            ws = arr - rk
            wm = float(np.mean(ws))
            n_tot = len(arr)
            sem = float(np.std(ws, ddof=1) / np.sqrt(n_tot))
            res_m[m] = {
                "n_trials": n_tot,
                "abs_width": wm,
                "ratio_vs_exact_subes_ora": float(wm / w_ora_exact),
                "ratio_se_vs_ora": float(sem / w_ora_exact),
                "miscoverage": float(np.mean(arr < rk - 1e-12)),
                "g0_rate": float(sum(r["g0_cnt"][m] for r in part) / n_tot),
                "mean_cost_pct_C": float(100.0 * np.mean(cs) / 51200.0),
            }
        pilot_summary[cid] = res_m

    out = {
        "elapsed_sec": float(time.time() - t0),
        "part_a_exact_reconciled": orc_meta,
        "part_a_pilots_1k": pilot_summary,
        "part_b_berger_boos_miscov_grids": bg_res,
        "part_c_berger_boos_exact_cells": bc_res,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"[r8_fixes] Saved {OUT_PATH} in {out['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
