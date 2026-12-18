"""
CPU recomputations for Fable Blind Review Round-3 Workshop Conditions:
  Part A: Exact closed-form Table 2 Reference G1 parameters (p1, q0, c1, c2, c2/c1, r*, eta_feas).
  Part B: Exact analytical Bonferroni Product-CP (delta/2 each) baseline, exact real_exp2_perm
          Fixed miscoverage (R=0.577143, n1=625, m2=125), 1,000-trial asymmetric RT rows,
          2,000-trial real_exp2_perm with full SEs, and extracted SEs from prior JSONs.
  Part C: Recomputed paired Table 2C (hot_p sweep) with ratio_se and Oracle8 G1=0 -> 1.000.
  Part D: Table 4 mean h(0) alongside mean b and k/G across all 12 offline fixed-G cells.
  Part E: Unified 31.68x LLM-call cost model for Exp 4 (abstain G1=0, CF G1=1 draws, sensitivity
          extending up to p1=0.058).
  Part F: High-power 5,000-trial/split multi-split screening comparing BetaPost >= 0.90 against
          Naive_ValUB <= 0.25, Naive_ValUB <= 0.203, Plugin_Seldonian_1x, and Plugin_Seldonian_2x.

Run via:
    uv run python scripts/recompute_r3_fixes.py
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
from scipy.special import betaln  # noqa: E402
from scipy.stats import binom as sp_binom  # noqa: E402
from scipy.stats import fisher_exact  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.exp_tp_pisw_v2_cpu_gate_v2 import (  # noqa: E402
    G1_GRID_8,
    G1_GRID_64,
    GATE3_CAPS,
    REAL_MAT_PATH,
    _draw_first_hit,
    _oracle_stats,
    _sample_mixture,
    cp_two_sided_ci,
)
from scripts.recompute_fable_presubmission import _draw_posterior_batch, _summarize_posterior_batch  # noqa: E402
from scripts.recompute_workshop_edits import neyman_crossover_stats  # noqa: E402
from seldonian.llm.tp_pisw import (  # noqa: E402
    cp_upper,
    exact_2bin_upper,
    fixed_no_pilot_design,
    select_two_phase_design,
    solve_bernstein_witness,
)

DELTA = 0.05
OUT_PATH = ROOT / "results" / "tp_pisw" / "v2_r3_fixes.json"


# ---------------------------------------------------------------------------
# Part A & B Helpers: Closed-form Mixture Moments + Analytical Bonf-CP & SubES
# ---------------------------------------------------------------------------

def _es_cost_p(p: float, m: int) -> float:
    if p <= 1e-12:
        return float(m)
    return float((1.0 - (1.0 - p) ** m) / p)


def _exact_polar_ref(w_hot: float, p_hot: float, eps: float, k: int, g1: int) -> dict:
    w_bg = 1.0 - w_hot
    true_rk = float(w_hot * (1.0 - (1.0 - p_hot) ** k) + w_bg * (1.0 - (1.0 - eps) ** k))
    p1_hot = 1.0 - (1.0 - p_hot) ** g1
    p1_bg = 1.0 - (1.0 - eps) ** g1
    p1 = float(w_hot * p1_hot + w_bg * p1_bg)
    q0 = float(1.0 - (1.0 - true_rk) / (1.0 - p1))
    c1 = float(w_hot * _es_cost_p(p_hot, g1) + w_bg * _es_cost_p(eps, g1))
    c_full_es = float(w_hot * _es_cost_p(p_hot, k) + w_bg * _es_cost_p(eps, k))
    c2 = float((c_full_es - c1) / (1.0 - p1))
    stats = neyman_crossover_stats(p1, q0, c1, c2)
    return {**stats, "G1": g1, "c_full_es": c_full_es, "true_rk": true_rk}


def _exact_beta_ref(a: float, b: float, k: int, g1: int) -> dict:
    def e1mp(m: int) -> float:
        return float(np.exp(betaln(a, b + m) - betaln(a, b)))

    true_rk = 1.0 - e1mp(k)
    p1 = 1.0 - e1mp(g1)
    q0 = 1.0 - (1.0 - true_rk) / (1.0 - p1)
    c1 = float(sum(e1mp(m) for m in range(g1)))
    c_full_es = float(sum(e1mp(m) for m in range(k)))
    c2 = float((c_full_es - c1) / (1.0 - p1))
    stats = neyman_crossover_stats(p1, q0, c1, c2)
    return {**stats, "G1": g1, "c_full_es": c_full_es, "true_rk": true_rk}


def _exact_homog_ref(p: float, k: int, g1: int) -> dict:
    true_rk = 1.0 - (1.0 - p) ** k
    p1 = 1.0 - (1.0 - p) ** g1
    q0 = 1.0 - (1.0 - true_rk) / (1.0 - p1)
    c1 = _es_cost_p(p, g1)
    c_full_es = _es_cost_p(p, k)
    c2 = (c_full_es - c1) / (1.0 - p1)
    stats = neyman_crossover_stats(p1, q0, c1, c2)
    return {**stats, "G1": g1, "c_full_es": c_full_es, "true_rk": true_rk}


def _analytical_bonf_and_subes(p1: float, q0: float, r_true: float, n1: int, m2: int, m_es: int) -> dict:
    """Exact binomial expectation for Sub-ES-CP (delta) and Fixed Bonferroni CP-product (delta/2 each)."""
    x_se = np.arange(m_es + 1)
    pmf_se = sp_binom.pmf(x_se, m_es, r_true)
    ub_se = np.asarray(cp_upper(x_se, m_es, DELTA), dtype=float)
    w_se = float(np.sum(pmf_se * ub_se) - r_true)
    miss_se = float(np.sum(pmf_se[ub_se < r_true - 1e-12]))

    x1_arr = np.arange(n1 + 1)
    pmf1 = sp_binom.pmf(x1_arr, n1, p1)
    idx1 = np.nonzero(pmf1 > 1e-12)[0]
    u1_all = np.asarray(cp_upper(idx1, n1, DELTA / 2.0), dtype=float)

    bonf_mean = 0.0
    bonf_miss = 0.0
    bonf_cache: dict[int, np.ndarray] = {}
    for x1_i, u1_val in zip(idx1, u1_all):
        m2_o = min(m2, n1 - int(x1_i))
        if m2_o <= 0:
            ub = 1.0
            bonf_mean += float(pmf1[x1_i]) * ub
            continue
        if m2_o not in bonf_cache:
            bonf_cache[m2_o] = np.asarray(cp_upper(np.arange(m2_o + 1), m2_o, DELTA / 2.0), dtype=float)
        u2_vec = bonf_cache[m2_o]
        pmf2 = sp_binom.pmf(np.arange(m2_o + 1), m2_o, q0)
        ubs = u1_val + (1.0 - u1_val) * u2_vec
        w_row = float(pmf1[x1_i]) * pmf2
        bonf_mean += float(np.sum(w_row * ubs))
        bonf_miss += float(np.sum(w_row[ubs < r_true - 1e-12]))

    w_bonf = float(bonf_mean - r_true)
    return {
        "SubES_exact_w": w_se,
        "SubES_exact_miss": miss_se,
        "BonfCP_exact_w": w_bonf,
        "BonfCP_exact_ratio": float(w_bonf / w_se),
        "BonfCP_exact_miss": bonf_miss,
        "n1": n1,
        "m2": m2,
        "m_es": m_es,
    }


def _exact_fixed_real_perm_miscov() -> dict:
    J = np.load(REAL_MAT_PATH)["J"]
    s = J.sum(axis=1).astype(int)
    r_true = float((s > 0).mean())
    p1 = float(np.mean([1.0 - math.comb(64 - int(si), 4) / math.comb(64, 4) for si in s]))
    q0 = float(1.0 - (1.0 - r_true) / (1.0 - p1))
    des = fixed_no_pilot_design(10000.0, 4.0, 60.0, G1=4, frac1=0.25, n1_max=1100)
    n1, m2 = int(des["n1"]), int(des["m2_plan"])
    pmf1 = sp_binom.pmf(np.arange(n1 + 1), n1, p1)
    idx1 = np.nonzero(pmf1 > 1e-9)[0]
    miscov = 0.0
    mass = 0.0
    for x1 in idx1:
        m2o = min(m2, n1 - int(x1))
        pmf2 = sp_binom.pmf(np.arange(m2o + 1), m2o, q0)
        idx2 = np.nonzero(pmf2 > 1e-9)[0]
        mass += float(pmf1[x1] * np.sum(pmf2[idx2]))
        if exact_2bin_upper(int(x1), n1, int(idx2[0]), m2, delta=DELTA, ordering="studentized", tol=1e-5) >= r_true - 1e-12:
            continue
        l_lo, l_hi = 0, len(idx2) - 1
        while l_lo < l_hi:
            mid = (l_lo + l_hi + 1) // 2
            ub = exact_2bin_upper(int(x1), n1, int(idx2[mid]), m2, delta=DELTA, ordering="studentized", tol=1e-5)
            if ub < r_true - 1e-12:
                l_lo = mid
            else:
                l_hi = mid - 1
        miscov += float(pmf1[x1] * np.sum(pmf2[idx2[: l_lo + 1]]))
    c_es_exact = float(np.mean(np.where(J.mean(axis=1) > 1e-12, (1.0 - (1.0 - J.mean(axis=1)) ** 64) / np.maximum(J.mean(axis=1), 1e-12), 64.0)))
    m_es = min(1100, int(10000.0 / c_es_exact))
    bonf = _analytical_bonf_and_subes(p1, q0, r_true, n1, m2, m_es)
    return {
        "true_rk": r_true,
        "p1_G4": p1,
        "q0_G4": q0,
        "n1": n1,
        "m2": m2,
        "exact_fixed_miscov": float(miscov),
        "mass_covered": float(mass),
        "bonf": bonf,
    }


# ---------------------------------------------------------------------------
# Fast E2B Runner & Workers for Asym RT, Perm Sanity, and Paired Table 2C
# ---------------------------------------------------------------------------

def _e2b_run(des: dict, p_draw_fn, k: int, rng: np.random.Generator, cache: dict, c_eval: float,
             c_full_es: float, n1_max: int | None, cost_pre: float = 0.0, tol: float = 1e-4) -> float:
    g1 = int(des["G1"])
    if g1 == 0:
        m_es = max(1, int(c_eval / max(c_full_es, 1e-6)))
        if n1_max is not None:
            m_es = min(m_es, int(n1_max))
        t_arr = p_draw_fn(m_es, rng)
        return float(cp_upper(int(np.sum(t_arr <= k)), m_es, DELTA))
    n1 = int(des["n1"])
    m2 = int(des["m2_plan"])
    t_arr = p_draw_fn(n1, rng)
    x1 = int(np.sum(t_arr <= g1))
    m2_obs = min(m2, n1 - x1)
    if m2_obs > 0:
        ci = np.nonzero(t_arr > g1)[0][:m2_obs]
        x2 = int(np.sum(t_arr[ci] <= k))
    else:
        x2 = 0
    key = (x1, n1, x2, m2)
    if key not in cache:
        cache[key] = exact_2bin_upper(x1, n1, x2, m2, delta=DELTA, ordering="studentized", tol=tol)
    return float(cache[key])


def _asym_worker(cell: dict) -> dict:
    p1 = float(cell["p1"])
    q0 = float(cell["q0"])
    r_cost = float(cell["c2_ratio"])
    c_tot = 4000.0
    n1_max = 1100
    n_trials = int(cell["n_trials"])
    rng = np.random.default_rng(int(cell["seed"]))
    true_rk = float(1.0 - (1.0 - p1) * (1.0 - q0))
    c_full_es = float(1.0 + (1.0 - p1) * r_cost)
    m_es = min(n1_max, max(1, int(c_tot / c_full_es)))

    # For fixed-screen asymmetric RT, only G1 in {0, 1} preserves exact estimand
    p1_map = {1: p1}
    q0_map = {1: q0}
    c1_map = {1: 1.0}
    c2_map = {1: r_cost}
    des_ora = select_two_phase_design(p1_map, q0_map, c1_map, c2_map, c_tot, n1_max=n1_max, delta=DELTA, candidate_G1=(0, 1), shortlist_k=6, n_mc=3, tol=3e-4)
    des_fixed = fixed_no_pilot_design(c_tot, 1.0, r_cost, G1=1, frac1=0.25, n1_max=n1_max)

    cache: dict = {}
    ubs: dict[str, list[float]] = {m: [] for m in ("SubES", "Fixed", "Pilot5", "Pilot10", "Oracle")}

    for _ in range(n_trials):
        x_se = int(rng.binomial(m_es, true_rk))
        ub_se = float(cp_upper(x_se, m_es, DELTA))
        ubs["SubES"].append(ub_se)

        def run_asym_e2b(des: dict, c_ev: float, c_es_est: float) -> float:
            if int(des["G1"]) == 0:
                me = min(n1_max, max(1, int(c_ev / max(c_es_est, 1e-6))))
                return float(cp_upper(int(rng.binomial(me, true_rk)), me, DELTA))
            n1, m2 = int(des["n1"]), int(des["m2_plan"])
            x1 = int(rng.binomial(n1, p1))
            m2o = min(m2, n1 - x1)
            x2 = int(rng.binomial(m2o, q0)) if m2o > 0 else 0
            key = (x1, n1, x2, m2)
            if key not in cache:
                cache[key] = exact_2bin_upper(x1, n1, x2, m2, delta=DELTA, ordering="studentized", tol=1e-4)
            return float(cache[key])

        ubs["Fixed"].append(run_asym_e2b(des_fixed, c_tot, c_full_es))
        ubs["Oracle"].append(ub_se if int(des_ora["G1"]) == 0 else run_asym_e2b(des_ora, c_tot, c_full_es))

        for lbl, fpil in (("Pilot5", 0.05), ("Pilot10", 0.10)):
            # Sequential pilot with cost 1 per p1-hit, 1 + r_cost per p1-clean
            c_pil = 0.0
            xp1, ncp, xp2 = 0, 0, 0
            target_pil = fpil * c_tot
            while c_pil < target_pil:
                h1 = rng.random() < p1
                if h1:
                    xp1 += 1
                    c_pil += 1.0
                else:
                    ncp += 1
                    xp2 += int(rng.random() < q0)
                    c_pil += 1.0 + r_cost
            ntot_p = xp1 + ncp
            p1_h = (xp1 + 0.5) / (ntot_p + 1.0)
            q0_h = (xp2 + 0.5) / (ncp + 1.0)
            c_ev = max(c_tot - c_pil, 1.0)
            des_p = select_two_phase_design(
                {1: p1_h}, {1: q0_h}, {1: 1.0}, {1: r_cost}, c_ev,
                n1_max=n1_max, delta=DELTA, candidate_G1=(0, 1), shortlist_k=6, n_mc=3, tol=3e-4,
            )
            ubs[lbl].append(run_asym_e2b(des_p, c_ev, 1.0 + (1.0 - p1_h) * r_cost))

    w_se = float(np.mean(np.array(ubs["SubES"]) - true_rk))
    se_se = float(np.std(np.array(ubs["SubES"]) - true_rk, ddof=1) / np.sqrt(n_trials))
    res = {}
    for m, lst in ubs.items():
        arr = np.asarray(lst, dtype=float)
        ws = arr - true_rk
        w_m = float(np.mean(ws))
        ratio = float(w_m / w_se)
        se_m = float(np.std(ws, ddof=1) / np.sqrt(n_trials))
        r_se = float(abs(ratio) * np.hypot(se_m / max(abs(w_m), 1e-9), se_se / max(abs(w_se), 1e-9)))
        res[m] = {"width": w_m, "width_ratio": ratio, "ratio_se": r_se, "miscoverage": float(np.mean(arr < true_rk - 1e-12))}
    res["Oracle"]["G1"] = int(des_ora["G1"])
    bonf = _analytical_bonf_and_subes(p1, q0, true_rk, int(des_fixed["n1"]), int(des_fixed["m2_plan"]), m_es)
    ref_stats = neyman_crossover_stats(p1, q0, 1.0, r_cost)
    return {"cell_id": cell["cell_id"], "true_rk": true_rk, "n_trials": n_trials, "ref_G1_1": ref_stats, "bonf": bonf, "results": res}


def _hotp_worker(task: dict) -> dict:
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
    des_ora64 = select_two_phase_design(p1_o, q0_o, c1_o, c2_o, c_tot, n1_max=n1_max, delta=DELTA, candidate_G1=G1_GRID_64, shortlist_k=6, n_mc=3, tol=3e-4)
    des_ora8 = select_two_phase_design(
        {g: p1_o[g] for g in (1, 2, 4, 8)}, {g: q0_o[g] for g in (1, 2, 4, 8)},
        {g: c1_o[g] for g in (1, 2, 4, 8)}, {g: c2_o[g] for g in (1, 2, 4, 8)},
        c_tot, n1_max=n1_max, delta=DELTA, candidate_G1=G1_GRID_8, shortlist_k=6, n_mc=3, tol=3e-4,
    )
    des_fixed = fixed_no_pilot_design(c_tot, orc["by_g"][4]["c1"], orc["by_g"][4]["c2"], G1=4, frac1=0.25, n1_max=n1_max)
    m_es = min(n1_max, max(1, int(c_tot / orc["c_full_es"])))
    cache: dict = {}
    ubs: dict[str, list[float]] = {m: [] for m in ("SubES", "Fixed", "Oracle8", "Oracle64")}

    def draw_t(n: int, r: np.random.Generator) -> np.ndarray:
        return _draw_first_hit(_sample_mixture(spec, n, r), k, r)

    for _ in range(n_trials):
        t_se = draw_t(m_es, rng)
        ub_se = float(cp_upper(int(np.sum(t_se <= k)), m_es, DELTA))
        ubs["SubES"].append(ub_se)
        ubs["Fixed"].append(_e2b_run(des_fixed, draw_t, k, rng, cache, c_tot, orc["c_full_es"], n1_max, tol=1e-4))
        ubs["Oracle8"].append(ub_se if int(des_ora8["G1"]) == 0 else _e2b_run(des_ora8, draw_t, k, rng, cache, c_tot, orc["c_full_es"], n1_max, tol=1e-4))
        ubs["Oracle64"].append(ub_se if int(des_ora64["G1"]) == 0 else _e2b_run(des_ora64, draw_t, k, rng, cache, c_tot, orc["c_full_es"], n1_max, tol=1e-4))

    w_se = float(np.mean(np.array(ubs["SubES"]) - true_rk))
    se_se = float(np.std(np.array(ubs["SubES"]) - true_rk, ddof=1) / np.sqrt(n_trials))
    res = {}
    for m, lst in ubs.items():
        arr = np.asarray(lst, dtype=float)
        ws = arr - true_rk
        w_m = float(np.mean(ws))
        ratio = float(w_m / w_se)
        se_m = float(np.std(ws, ddof=1) / np.sqrt(n_trials))
        r_se = float(abs(ratio) * np.hypot(se_m / max(abs(w_m), 1e-9), se_se / max(abs(w_se), 1e-9)))
        res[m] = {"width": w_m, "width_ratio": ratio, "ratio_se": r_se, "miscoverage": float(np.mean(arr < true_rk - 1e-12))}
    res["Oracle8"]["G1"] = int(des_ora8["G1"])
    res["Oracle64"]["G1"] = int(des_ora64["G1"])
    return {"tag": task["tag"], "true_rk": true_rk, "results": res}


def _perm_sanity_shard(args: tuple[int, int]) -> dict:
    n_trials, seed = args
    J = np.load(REAL_MAT_PATH)["J"]
    true_rk = float((J.sum(axis=1) > 0).mean())
    k, c_tot, n1_max = 64, 10000.0, 1100
    rng = np.random.default_rng(seed)
    probs = J.mean(axis=1)
    q = 1.0 - probs
    qk = np.power(q, k)
    c_es_exact = float(np.mean(np.where(probs > 1e-12, (1.0 - qk) / np.maximum(probs, 1e-12), float(k))))
    m_subes = min(n1_max, int(c_tot / c_es_exact))
    des_fixed = fixed_no_pilot_design(c_tot, 4.0, float(k - 4), G1=4, frac1=0.25, n1_max=n1_max)
    cache: dict = {}

    def first1(M: np.ndarray) -> np.ndarray:
        has = np.any(M == 1, axis=1)
        return np.where(has, np.argmax(M == 1, axis=1) + 1, M.shape[1] + 1)

    def draw_rows(n: int) -> np.ndarray:
        return rng.permuted(J[rng.integers(0, len(J), size=n)], axis=1)

    ubs: dict[str, list[float]] = {"SubES": [], "Fixed": [], "Pilot5": [], "Pilot10": []}
    for _ in range(n_trials):
        t_se = first1(draw_rows(m_subes))
        ubs["SubES"].append(float(cp_upper(int(np.sum(t_se <= k)), m_subes, DELTA)))
        t_fx = first1(draw_rows(des_fixed["n1"]))
        x1 = int(np.sum(t_fx <= 4))
        m2o = min(des_fixed["m2_plan"], des_fixed["n1"] - x1)
        x2 = int(np.sum(t_fx[t_fx > 4][:m2o] <= k)) if m2o > 0 else 0
        key = (x1, des_fixed["n1"], x2, des_fixed["m2_plan"])
        if key not in cache:
            cache[key] = exact_2bin_upper(x1, des_fixed["n1"], x2, des_fixed["m2_plan"], delta=DELTA, ordering="studentized", tol=1e-4)
        ubs["Fixed"].append(float(cache[key]))

        for lbl, fpil in (("Pilot5", 0.05), ("Pilot10", 0.10)):
            t_pa = first1(draw_rows(max(20, int(fpil * c_tot))))
            ca = np.minimum(t_pa, k).astype(float)
            ov = np.nonzero(np.cumsum(ca) >= fpil * c_tot)[0]
            np_ = max(5, int(ov[0]) + 1 if len(ov) > 0 else len(ca))
            tp = t_pa[:np_]
            cpil = float(np.sum(ca[:np_]))
            p1d, q0d, c1d, c2d = {}, {}, {}, {}
            for g in (1, 2, 4, 8, 16, 32):
                h1 = tp <= g
                x1p, nc = int(np.sum(h1)), np_ - int(np.sum(h1))
                x2p = int(np.sum((~h1) & (tp <= k)))
                p1d[g], q0d[g] = (x1p + 0.5) / (np_ + 1.0), (x2p + 0.5) / (nc + 1.0)
                c1d[g] = float(np.mean(np.minimum(tp, g)))
                c2d[g] = float(np.mean(np.minimum(tp[~h1], k) - g)) if nc > 0 else float(k - g)
            cev = max(c_tot - cpil, 1.0)
            des_p = select_two_phase_design(p1d, q0d, c1d, c2d, cev, n1_max=n1_max, delta=DELTA,
                                            candidate_G1=(0, 1, 2, 4, 8, 16, 32), shortlist_k=4, n_mc=2, tol=1e-3)
            if int(des_p["G1"]) == 0:
                cesp = c1d[4] + (1.0 - p1d[4]) * c2d[4]
                me = min(n1_max, max(1, int(cev / max(cesp, 1e-6))))
                te = first1(draw_rows(me))
                ubs[lbl].append(float(cp_upper(int(np.sum(te <= k)), me, DELTA)))
            else:
                g1u, n1u, m2u = int(des_p["G1"]), int(des_p["n1"]), int(des_p["m2_plan"])
                tu = first1(draw_rows(n1u))
                x1u = int(np.sum(tu <= g1u))
                m2o = min(m2u, n1u - x1u)
                x2u = int(np.sum(tu[tu > g1u][:m2o] <= k)) if m2o > 0 else 0
                ku = (x1u, n1u, x2u, m2u)
                if ku not in cache:
                    cache[ku] = exact_2bin_upper(x1u, n1u, x2u, m2u, delta=DELTA, ordering="studentized", tol=1e-4)
                ubs[lbl].append(float(cache[ku]))

    return {"true_rk_pool": true_rk, "ubs": ubs}


# ---------------------------------------------------------------------------
# Part D: Table 4 mean h(0) alongside mean b
# ---------------------------------------------------------------------------

def _table4_h0_worker(task: tuple) -> dict:
    dist, G, k, n_total, n_trials, seed = task
    rng = np.random.default_rng(seed)
    real_probs = np.load(REAL_MAT_PATH)["J"].mean(axis=1) if dist == "real_exp2" else None
    spec_map = {
        "beta_01_10": {"kind": "beta", "a": 0.1, "b": 10.0},
        "polar_95_05": {"kind": "polar", "w_hot": 0.05, "p_hot": 0.5, "eps": 0.0},
        "homog_001": {"kind": "homog", "p": 0.01},
    }
    def draw_p(n: int) -> np.ndarray:
        if dist == "real_exp2":
            assert real_probs is not None
            return real_probs[rng.integers(0, len(real_probs), size=n)]
        return _sample_mixture(spec_map[dist], n, rng)

    n_tr = n_total // 2
    n_ev = n_total - n_tr
    bs, h0s = [], []
    for _ in range(n_trials):
        K_all = rng.binomial(G, draw_p(n_total))
        K_tr = K_all[:n_tr]
        pi_tr = np.bincount(K_tr, minlength=G + 1) / n_tr
        h_poly = solve_bernstein_witness(G, k, pi_tr, n_ev, DELTA, mode="upper", range_caps=GATE3_CAPS, K_train=K_tr)
        bs.append(float(h_poly.max()))
        h0s.append(float(h_poly[0]))
    return {"dist": dist, "G": G, "k": k, "k_over_G": float(k / G), "mean_b": float(np.mean(bs)), "mean_h0": float(np.mean(h0s))}


# ---------------------------------------------------------------------------
# Part E: Unified 31.68x LLM-Call Cost Model for Exp 4
# ---------------------------------------------------------------------------

def _exp4_unified_llm_calls() -> dict:
    e4_sum = json.loads((ROOT / "results/tp_pisw/exp4_pilot/pilot_summary.json").read_text())
    x1, nc, x2 = int(e4_sum["x1_p1"]), int(e4_sum["n_clean_p1"]), int(e4_sum["x2_p2"])
    p1_sm, q0_sm = float(e4_sum["p1_smooth"]), float(e4_sum["q0_smooth"])
    c1_calls = 2.0
    c2_calls = 2.0 * float(e4_sum["cost_ratio_llm_calls"])  # 63.36 LLM calls
    c_es_calls = c1_calls + (1.0 - p1_sm) * c2_calls

    out_budgets = {}
    uniq_keys: set[tuple[int, int, int, int, float]] = set()
    batches = {}
    for mult in (4000.0, 8000.0):
        c_tot = mult * c1_calls  # 8,000 and 16,000 LLM calls
        des = select_two_phase_design(
            {1: p1_sm}, {1: q0_sm}, {1: c1_calls}, {1: c2_calls}, c_tot,
            n1_max=1100, delta=DELTA, candidate_G1=(0, 1), n_mc=3, tol=3e-4,
        )
        m_es = min(1100, max(1, int(c_tot / c_es_calls)))
        n1_cf = min(1100, max(5, int((0.25 * c_tot) / c1_calls)))  # = 1000 at 4k*c1, 1100 at 8k*c1
        m2_cf = max(10, int((c_tot - n1_cf * c1_calls) / c2_calls))
        batch = _draw_posterior_batch(x1, nc, x2, n1_cf, m2_cf, m_es, n_draws=500, seed_start=202604, n_seeds=5, tol=1e-5)
        uniq_keys.update(batch["uniq_keys"])
        bkey = f"C{int(mult)}_calls"
        batches[bkey] = (batch, des, m_es, n1_cf, m2_cf, c_tot)

    lookup = {k: exact_2bin_upper(k[0], k[1], k[2], k[3], delta=DELTA, ordering="studentized", tol=k[4]) for k in uniq_keys}
    for bkey, (batch, des, m_es, n1_cf, m2_cf, c_tot) in batches.items():
        summary = _summarize_posterior_batch(batch, lookup, 500, 5, 1e-5)
        out_budgets[bkey] = {
            "C_total_calls": c_tot,
            "selected_G1": int(des["G1"]),
            "SubES_m_es": m_es,
            "counterfactual_G1_1_n1": n1_cf,
            "counterfactual_G1_1_m2": m2_cf,
            "cf_ratio_mean": summary["ratio_of_means_mean"],
            "cf_ratio_se": summary["ratio_of_means_se"],
            "cf_prob_le_080": summary["prob_per_draw_ratio_le_080"],
        }

    sens = []
    for p1_v in (0.00980392156862745, 0.03, 0.05815507911697226):
        for q0_v in (0.08823529411764706, 0.28431372549019607):
            s_c = neyman_crossover_stats(p1_v, q0_v, 1.0, float(e4_sum["cost_ratio_llm_calls"]))
            s_g = neyman_crossover_stats(p1_v, q0_v, 1.0, float(e4_sum["cost_ratio_gpu_sec"]))
            sens.append({
                "p1": round(p1_v, 4),
                "q0": round(q0_v, 4),
                "r_star": s_c["r_star"],
                "eta_feas_calls_31_68": s_c["eta_feas"],
                "eta_feas_gpu_86_96": s_g["eta_feas"],
            })
    return {"c1_calls": c1_calls, "c2_calls": c2_calls, "budgets": out_budgets, "sensitivity": sens}


# ---------------------------------------------------------------------------
# Part F: High-Power 5,000-Trial Multi-Split Screening + Seldonian Plug-in Baselines
# ---------------------------------------------------------------------------

def _precompute_bmax_table(n1: int, m2: int, tau: float = 0.25, tol: float = 1e-4) -> np.ndarray:
    bmax = np.full(n1 + 1, -1, dtype=int)
    for a in range(n1 + 1):
        m2_o = min(m2, n1 - a)
        if cp_upper(a, n1, DELTA) > tau + 1e-9 or m2_o == 0:
            break
        if exact_2bin_upper(a, n1, 0, m2, delta=DELTA, ordering="studentized", tol=tol) > tau + 1e-12:
            break
        lo, hi = 0, m2_o
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if exact_2bin_upper(a, n1, mid, m2, delta=DELTA, ordering="studentized", tol=tol) <= tau + 1e-12:
                lo = mid
            else:
                hi = mid - 1
        bmax[a] = lo
    return bmax


def _eval_screening_5k(name: str, n1_v: int, m2_v: int, n1_s: int, m2_s: int, bmax_s: np.ndarray, bmax_v: np.ndarray,
                       n_trials: int = 5000, seed: int = 9100) -> dict:
    rng = np.random.default_rng(seed)
    tau = 0.25
    p1 = rng.uniform(0.05, 0.24, size=n_trials)
    q0 = rng.uniform(0.02, 0.20, size=n_trials)

    x1_v = rng.binomial(n1_v, p1)
    m2_vo = np.minimum(m2_v, n1_v - x1_v)
    x2_v = np.where(m2_vo > 0, rng.binomial(np.maximum(m2_vo, 1), q0), 0)

    x1_s = rng.binomial(n1_s, p1)
    m2_so = np.minimum(m2_s, n1_s - x1_s)
    x2_s = np.where(m2_so > 0, rng.binomial(np.maximum(m2_so, 1), q0), 0)
    ds_pass = (x2_s <= bmax_s[x1_s]).astype(int)

    # Validation Exact2Bin UB
    val_ub_cache: dict[tuple[int, int], float] = {}
    val_ub = np.empty(n_trials, dtype=float)
    for i in range(n_trials):
        k_v = (int(x1_v[i]), int(x2_v[i]))
        if k_v not in val_ub_cache:
            val_ub_cache[k_v] = exact_2bin_upper(k_v[0], n1_v, k_v[1], m2_v, delta=DELTA, ordering="studentized", tol=1e-4)
        val_ub[i] = val_ub_cache[k_v]

    # Seldonian plug-in bounds predicted at safety split (n1_s, m2_s)
    p1_hat = x1_v / float(n1_v)
    q0_hat = np.where(m2_vo > 0, x2_v / np.maximum(m2_vo, 1), 0.0)
    r_hat = 1.0 - (1.0 - p1_hat) * (1.0 - q0_hat)
    a_plug = np.rint(p1_hat * n1_s).astype(int)
    m2_plug_o = np.minimum(m2_s, n1_s - a_plug)
    b_plug = np.minimum(m2_plug_o, np.rint(q0_hat * m2_plug_o).astype(int))
    plug_cache: dict[tuple[int, int], float] = {}
    ub_plug = np.empty(n_trials, dtype=float)
    for i in range(n_trials):
        k_p = (int(a_plug[i]), int(b_plug[i]))
        if k_p not in plug_cache:
            plug_cache[k_p] = exact_2bin_upper(k_p[0], n1_s, k_p[1], m2_s, delta=DELTA, ordering="studentized", tol=1e-4)
        ub_plug[i] = plug_cache[k_p]
    ub_plug_2x = r_hat + 2.0 * np.maximum(ub_plug - r_hat, 0.0)

    # Vectorized BetaPost (n_boot = 200) via precomputed bmax_s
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

    rules_out = {}
    for rname, mask in masks.items():
        na = int(np.sum(mask))
        n_pass = int(np.sum(ds_pass[mask])) if na > 0 else 0
        n_nsf = na - n_pass
        ci = cp_two_sided_ci(n_nsf, na) if na > 0 else (0.0, 1.0)
        rules_out[rname] = {
            "n_accept": na,
            "accept_rate": float(na / n_trials),
            "n_pass": n_pass,
            "n_nsf": n_nsf,
            "nsf_rate": float(n_nsf / na) if na > 0 else None,
            "nsf_ci_95": [float(ci[0]), float(ci[1])],
        }

    def fisher_p(r_a: str, r_b: str) -> float | None:
        a, b = rules_out[r_a], rules_out[r_b]
        if a["n_accept"] == 0 or b["n_accept"] == 0:
            return None
        _, pval = fisher_exact([[a["n_nsf"], a["n_pass"]], [b["n_nsf"], b["n_pass"]]], alternative="two-sided")
        return float(pval)

    return {
        "split": name,
        "dims": {"n1_v": n1_v, "m2_v": m2_v, "n1_s": n1_s, "m2_s": m2_s},
        "n_trials": n_trials,
        "base_pass_rate": float(np.mean(ds_pass)),
        "rules": rules_out,
        "fisher_p_betapost_vs_naive203": fisher_p("BetaPost_ge_0.90", "Naive_ValUB_fixed_0.203"),
        "fisher_p_betapost_vs_plugin2x": fisher_p("BetaPost_ge_0.90", "Plugin_Seldonian_2x"),
    }


def main() -> None:
    t0 = time.time()
    n_workers = min(8, os.cpu_count() or 4)
    print("[r3_fixes] Running Parts A-F CPU recomputations...", flush=True)

    # Part A: Exact reference G1 parameters
    part_a_refs = {
        "polar_80_20_256": _exact_polar_ref(0.20, 0.5, 0.0, 256, 8),
        "polar_70_30_256": _exact_polar_ref(0.30, 0.5, 0.0, 256, 8),
        "polar_95_05_256": _exact_polar_ref(0.05, 0.5, 0.0, 256, 8),
        "polar_80_20_1024": _exact_polar_ref(0.20, 0.5, 0.0, 1024, 8),
        "eps_1e4_256": _exact_polar_ref(0.20, 0.5, 1e-4, 256, 8),
        "eps_3e4_256": _exact_polar_ref(0.20, 0.5, 3e-4, 256, 8),
        "beta_01_10_256_G4": _exact_beta_ref(0.1, 10.0, 256, 4),
        "homog_001_256_G4": _exact_homog_ref(0.01, 256, 4),
    }

    # Exact Bonf-CP for Fixed design on polarized / eps / beta / homog rows
    bonf_passk = {}
    for key, ref in part_a_refs.items():
        k_val = 1024 if "1024" in key else 256
        c_tot = 60000.0 if k_val == 1024 else 51200.0
        # Recompute exact G1=4 p1, q0 for Fixed (G1=4) design evaluation!
        if "polar" in key or "eps" in key:
            w_h = 0.30 if "70_30" in key else (0.05 if "95_05" in key else 0.20)
            eps_v = 1e-4 if "eps_1e4" in key else (3e-4 if "eps_3e4" in key else 0.0)
            ref4 = _exact_polar_ref(w_h, 0.5, eps_v, k_val, 4)
        else:
            ref4 = ref
        des_fx4 = fixed_no_pilot_design(c_tot, ref4["c1"], ref4["c2"], G1=4, frac1=0.25, n1_max=1100)
        m_es = min(1100, max(1, int(c_tot / ref4["c_full_es"])))
        bonf_passk[key] = _analytical_bonf_and_subes(ref4["p1"], ref4["q0"], ref4["true_rk"], int(des_fx4["n1"]), int(des_fx4["m2_plan"]), m_es)

    print(f"  [pool] Finished exact Bonf-CP ({time.time() - t0:.1f}s); submitting worker pool...", flush=True)

    # Extract all ratio_se from v2_presubmission_recompute.json and v2_r2_fixes.json
    presub = json.loads((ROOT / "results/tp_pisw/v2_presubmission_recompute.json").read_text())
    r2fixes = json.loads((ROOT / "results/tp_pisw/v2_r2_fixes.json").read_text())
    extracted_ses = {}
    for cid, cdata in presub["part_b_tuned_selector"].items():
        extracted_ses[cid] = {m: {"ratio": float(v["width_ratio"]), "se": float(v["ratio_se"]), "miscov": float(v["miscoverage"])}
                              for m, v in cdata["results"].items()}
    for cid, cdata in r2fixes["guarded_cells"].items():
        extracted_ses[cid] = {m: {"ratio": float(v["width_ratio"]), "se": float(v["ratio_se"]), "miscov": float(v["miscoverage"])}
                              for m, v in cdata["results"].items()}

    asym_cells_spec = [
        {"cell_id": "asym_0.20_0.005_r40", "p1": 0.20, "q0": 0.005, "c2_ratio": 40.0, "n_trials": 1000, "seed": 7101},
        {"cell_id": "asym_0.20_0.005_r100", "p1": 0.20, "q0": 0.005, "c2_ratio": 100.0, "n_trials": 1000, "seed": 7102},
        {"cell_id": "asym_0.30_0.010_r40", "p1": 0.30, "q0": 0.010, "c2_ratio": 40.0, "n_trials": 1000, "seed": 7103},
        {"cell_id": "asym_0.30_0.100_r40", "p1": 0.30, "q0": 0.100, "c2_ratio": 40.0, "n_trials": 1000, "seed": 7104},
        {"cell_id": "asym_0.295_0.418_r40", "p1": 0.295, "q0": 0.418, "c2_ratio": 40.0, "n_trials": 1000, "seed": 7105},
    ]
    hotp_specs = [
        {"tag": "p_hot_0.5", "spec": {"kind": "polar", "w_hot": 0.20, "p_hot": 0.5, "eps": 0.0}, "seed": 7201},
        {"tag": "p_hot_0.2", "spec": {"kind": "polar", "w_hot": 0.20, "p_hot": 0.2, "eps": 0.0}, "seed": 7202},
        {"tag": "p_hot_0.1", "spec": {"kind": "polar", "w_hot": 0.20, "p_hot": 0.1, "eps": 0.0}, "seed": 7203},
        {"tag": "p_hot_0.05", "spec": {"kind": "polar", "w_hot": 0.20, "p_hot": 0.05, "eps": 0.0}, "seed": 7204},
        {"tag": "p_hot_0.02", "spec": {"kind": "polar", "w_hot": 0.20, "p_hot": 0.02, "eps": 0.0}, "seed": 7205},
        {"tag": "hot_beta_1_3", "spec": {"kind": "hot_beta", "w_hot": 0.20, "a": 1.0, "b": 3.0, "eps": 0.0}, "seed": 7206},
    ]
    t4_tasks = []
    s3 = 6000
    for dist in ("beta_01_10", "polar_95_05", "homog_001"):
        for G in (4, 8, 16):
            t4_tasks.append((dist, G, 64, 1000, 100, s3))
            s3 += 1
    for G in (4, 8, 16):
        t4_tasks.append(("real_exp2", G, 64, 350, 100, s3))
        s3 += 1

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        f_perm_shards = [ex.submit(_perm_sanity_shard, (250, 4242 + i)) for i in range(8)]
        f_ex_perm = ex.submit(_exact_fixed_real_perm_miscov)
        f_asym = [ex.submit(_asym_worker, c) for c in asym_cells_spec]
        f_hotp = [ex.submit(_hotp_worker, c) for c in hotp_specs]
        f_t4 = [ex.submit(_table4_h0_worker, t) for t in t4_tasks]
        f_exp4 = ex.submit(_exp4_unified_llm_calls)

        # Precompute b_max tables in parallel inside the same pool
        dims_list = [(400, 80), (600, 120), (200, 40), (1000, 200)]
        bmax_futs = {d: ex.submit(_precompute_bmax_table, d[0], d[1], 0.25, 1e-4) for d in dims_list}

        exact_real_perm = f_ex_perm.result()
        print(f"  [pool] Exact perm miscov done ({time.time() - t0:.1f}s)", flush=True)
        asym_res = {r["cell_id"]: r for r in (f.result() for f in f_asym)}
        print(f"  [pool] Asym RT 1k done ({time.time() - t0:.1f}s)", flush=True)
        hotp_res = [f.result() for f in f_hotp]
        print(f"  [pool] Paired hot_p done ({time.time() - t0:.1f}s)", flush=True)
        perm_shards = [f.result() for f in f_perm_shards]
        true_rk_p = perm_shards[0]["true_rk_pool"]
        merged_p: dict[str, np.ndarray] = {}
        for m in ("SubES", "Fixed", "Pilot5", "Pilot10"):
            vals = []
            for ps in perm_shards:
                vals.extend(ps["ubs"][m])
            merged_p[m] = np.asarray(vals, dtype=float)
        n_p_tot = len(merged_p["SubES"])
        w_se_p = float(np.mean(merged_p["SubES"] - true_rk_p))
        se_se_p = float(np.std(merged_p["SubES"] - true_rk_p, ddof=1) / np.sqrt(n_p_tot))
        perm_res_inner = {}
        for m, arr in merged_p.items():
            ws = arr - true_rk_p
            w_m = float(np.mean(ws))
            ratio = float(w_m / w_se_p)
            se_m = float(np.std(ws, ddof=1) / np.sqrt(n_p_tot))
            r_se = float(abs(ratio) * np.hypot(se_m / max(abs(w_m), 1e-9), se_se_p / max(abs(w_se_p), 1e-9)))
            perm_res_inner[m] = {"width": w_m, "width_ratio": ratio, "ratio_se": r_se, "miscoverage": float(np.mean(arr < true_rk_p - 1e-12))}
        perm_res = {"true_rk_pool": true_rk_p, "n_trials": n_p_tot, "results": perm_res_inner}
        print(f"  [pool] Perm sanity 2k done ({time.time() - t0:.1f}s)", flush=True)
        t4_h0 = [f.result() for f in f_t4]
        exp4_res = f_exp4.result()
        bmax_map = {d: fut.result() for d, fut in bmax_futs.items()}
        print(f"  [pool] Table 4 h0, Exp 4, bmax done ({time.time() - t0:.1f}s); running 5k screening...", flush=True)

    scr_main_5k = _eval_screening_5k("main_400_to_600", 400, 80, 600, 120, bmax_map[(600, 120)], bmax_map[(400, 80)], 5000, 9101)
    scr_tight_5k = _eval_screening_5k("tight_400_to_200", 400, 80, 200, 40, bmax_map[(200, 40)], bmax_map[(400, 80)], 5000, 9102)
    scr_large_5k = _eval_screening_5k("large_200_to_1000", 200, 40, 1000, 200, bmax_map[(1000, 200)], bmax_map[(200, 40)], 5000, 9103)

    out = {
        "elapsed_sec": float(time.time() - t0),
        "part_a_exact_refs": part_a_refs,
        "part_b_bonf_passk": bonf_passk,
        "part_b_exact_real_perm": exact_real_perm,
        "part_b_extracted_ses": extracted_ses,
        "part_b_asym_1000": asym_res,
        "part_b_real_exp2_perm_2000": perm_res,
        "part_c_hotp_paired": hotp_res,
        "part_d_table4_h0": t4_h0,
        "part_e_exp4_llm_calls": exp4_res,
        "part_f_screening_5k": {
            "main_400_to_600": scr_main_5k,
            "tight_400_to_200": scr_tight_5k,
            "large_200_to_1000": scr_large_5k,
        },
    }
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"[r3_fixes] Saved {OUT_PATH} in {out['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
