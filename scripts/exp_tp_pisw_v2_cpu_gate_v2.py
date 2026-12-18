"""
CPU Gate v2 Addendum Suite addressing Fable Review (Section 6 Items 1-4):
  1. 2,000-trial Gate 2 decision cells with G1 up to 64, fixed real_exp2 pool truth (0.57714),
     and budget-matched official SABER on capped real_exp2.
  2. Transfer & sensitivity sweeps (1,000 trials/pt):
     - Background flag rate eps in {0, 1e-4, 3e-4, 1e-3} on polar_80_20 k=256.
     - Hot-prompt p_hot in {0.5, 0.2, 0.1, 0.05, 0.02} and Beta(1, 3) comparing G1<=8 vs G1<=64.
     - Source-stratified Sub-ES-CP baseline (Bonferroni CP on known strata) vs Exact2Bin.
     - Phase-2-only hard-cap audit (n1*G1 <= C upfront + apply_hard_budget_cap_exact charging
       aborted mid-prompt rollouts) compared against BOTH SubES_hardcap and uncapped SubES.
  3. Equal-budget split Gate 3 audit (50/50 train/eval split for poly_BET/poly_EB vs full-n
     union_kp and (k/G)*CP(K>=1), zero free training prompts).
  4. 2,000-trial Gate 4 calibration using Beta-posterior predict_exact2bin_ds_pass (>=0.80 & >=0.90).

Run via:
    uv run --with saber-risk python scripts/exp_tp_pisw_v2_cpu_gate_v2.py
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
OUT_PATH = ROOT / "results" / "tp_pisw" / "v2_cpu_gate_v2.json"
GATE3_CAPS = (1.5, 2.0, 3.0, 5.0, 8.0, 12.0, 18.0, 30.0, 50.0, 90.0, 160.0)
G1_GRID_64 = (0, 1, 2, 4, 8, 16, 32, 64)
G1_GRID_8 = (0, 1, 2, 4, 8)


def cp_two_sided_ci(k_succ: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    lo = 0.0 if k_succ == 0 else float(sp_beta.ppf(alpha / 2.0, k_succ, n - k_succ + 1))
    hi = 1.0 if k_succ == n else float(sp_beta.ppf(1.0 - alpha / 2.0, k_succ + 1, n - k_succ))
    return (lo, hi)


def _draw_first_hit(p_arr: np.ndarray, k_max: int, rng: np.random.Generator) -> np.ndarray:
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


def _sample_mixture(spec: dict, n: int, rng: np.random.Generator) -> np.ndarray:
    kind = spec["kind"]
    if kind == "polar":
        w_hot = float(spec["w_hot"])
        p_hot = float(spec["p_hot"])
        eps = float(spec.get("eps", 0.0))
        return np.where(rng.random(n) < w_hot, p_hot, eps)
    if kind == "hot_beta":
        w_hot = float(spec["w_hot"])
        a, b = float(spec["a"]), float(spec["b"])
        eps = float(spec.get("eps", 0.0))
        hot = rng.beta(a, b, size=n)
        return np.where(rng.random(n) < w_hot, hot, eps)
    if kind == "beta":
        return rng.beta(float(spec["a"]), float(spec["b"]), size=n)
    if kind == "homog":
        return np.full(n, float(spec["p"]))
    raise ValueError(f"Unknown spec kind: {kind}")


def _oracle_stats(spec: dict, k: int, g_grid: tuple[int, ...]) -> dict:
    rng = np.random.default_rng(314159)
    p = _sample_mixture(spec, 400000, rng)
    q = 1.0 - p
    qk = np.power(q, k)
    true_rk = float(np.mean(1.0 - qk))
    c_full_es = float(np.mean(np.where(p > 1e-12, (1.0 - qk) / np.maximum(p, 1e-12), float(k))))
    by_g = {}
    for g in g_grid:
        if g == 0 or g > k:
            continue
        qg = np.power(q, g)
        p1 = float(np.mean(1.0 - qg))
        q0 = float(np.clip((true_rk - p1) / max(1.0 - p1, 1e-12), 0.0, 1.0))
        c1 = float(np.mean(np.where(p > 1e-12, (1.0 - qg) / np.maximum(p, 1e-12), float(g))))
        c2_num = float(np.mean(np.where(p > 1e-12, (qg - qk) / np.maximum(p, 1e-12), float(k - g))))
        c2 = c2_num / max(1.0 - p1, 1e-12)
        by_g[g] = {"p1": p1, "q0": q0, "c1": c1, "c2": c2}
    return {"true_rk": true_rk, "c_full_es": c_full_es, "by_g": by_g}


def _run_e2b(des: dict, spec: dict, k: int, rng: np.random.Generator, cache: dict, c_eval: float,
             oracle_es: float, n1_max: int | None, cost_pre: float = 0.0) -> tuple[float, float]:
    g1 = int(des["G1"])
    if g1 == 0:
        m_es = max(1, int(c_eval / max(oracle_es, 1e-6)))
        if n1_max is not None:
            m_es = min(m_es, int(n1_max))
        t_arr = _draw_first_hit(_sample_mixture(spec, m_es, rng), k, rng)
        return cp_upper(int(np.sum(t_arr <= k)), m_es, DELTA), cost_pre + float(np.sum(np.minimum(t_arr, k)))
    n1 = int(des["n1"])
    m2 = int(des["m2_plan"])
    t_arr = _draw_first_hit(_sample_mixture(spec, n1, rng), k, rng)
    x1 = int(np.sum(t_arr <= g1))
    c1 = float(np.sum(np.minimum(t_arr, g1)))
    m2_obs = min(m2, n1 - x1)
    if m2_obs > 0:
        ci = np.nonzero(t_arr > g1)[0][:m2_obs]
        x2 = int(np.sum(t_arr[ci] <= k))
        c2 = float(np.sum(np.minimum(t_arr[ci], k) - g1))
    else:
        x2, c2 = 0, 0.0
    key = (x1, n1, x2, m2, "studentized")
    if key not in cache:
        cache[key] = exact_2bin_upper(x1, n1, x2, m2, delta=DELTA, ordering="studentized", tol=1e-5)
    return cache[key], cost_pre + c1 + c2


def _run_pilot_seq(spec: dict, k: int, b_pil: float, rng: np.random.Generator, g_list: tuple[int, ...]) -> tuple[dict, dict, dict, dict, float]:
    max_pil = min(3000, max(12, int(b_pil) + 10))
    t_arr = _draw_first_hit(_sample_mixture(spec, max_pil, rng), k, rng)
    c_arr = np.minimum(t_arr, k).astype(float)
    over = np.nonzero(np.cumsum(c_arr) >= b_pil)[0]
    n_p = max(5, min(len(c_arr), int(over[0]) + 1 if len(over) > 0 else len(c_arr)))
    t_p = t_arr[:n_p]
    cost_p = float(np.sum(c_arr[:n_p]))
    p1_d, q0_d, c1_d, c2_d = {}, {}, {}, {}
    for g in g_list:
        if g == 0 or g > k:
            continue
        h1 = t_p <= g
        x1 = int(np.sum(h1))
        nc = n_p - x1
        x2 = int(np.sum((~h1) & (t_p <= k)))
        p1_d[g] = (x1 + 0.5) / (n_p + 1.0)
        q0_d[g] = (x2 + 0.5) / (nc + 1.0)
        c1_d[g] = float(np.mean(np.minimum(t_p, g)))
        c2_d[g] = float(np.mean(np.minimum(t_p[~h1], k) - g)) if nc > 0 else float(k - g)
    return p1_d, q0_d, c1_d, c2_d, cost_p


# ---------------------------------------------------------------------------
# Part 1: 2,000-trial Decision Cells + Perm Sanity Fix + Matched-Budget SABER
# ---------------------------------------------------------------------------

def _decision_cell_worker(cell: dict) -> dict:
    spec = cell["spec"]
    k = int(cell["k"])
    c_tot = float(cell["C"])
    n1_max = int(cell["n1_max"]) if cell["n1_max"] is not None else None
    n_trials = int(cell["n_trials"])
    seed = int(cell["seed"])
    rng = np.random.default_rng(seed)

    orc = _oracle_stats(spec, k, G1_GRID_64)
    true_rk = orc["true_rk"]
    p1_o = {g: orc["by_g"][g]["p1"] for g in orc["by_g"]}
    q0_o = {g: orc["by_g"][g]["q0"] for g in orc["by_g"]}
    c1_o = {g: orc["by_g"][g]["c1"] for g in orc["by_g"]}
    c2_o = {g: orc["by_g"][g]["c2"] for g in orc["by_g"]}

    des_ora64 = select_two_phase_design(p1_o, q0_o, c1_o, c2_o, c_tot, n1_max=n1_max, delta=DELTA, candidate_G1=G1_GRID_64, shortlist_k=4, n_mc=2)
    des_ora8 = select_two_phase_design(
        {g: p1_o[g] for g in (1, 2, 4, 8)},
        {g: q0_o[g] for g in (1, 2, 4, 8)},
        {g: c1_o[g] for g in (1, 2, 4, 8)},
        {g: c2_o[g] for g in (1, 2, 4, 8)},
        c_tot, n1_max=n1_max, delta=DELTA, candidate_G1=G1_GRID_8, shortlist_k=4, n_mc=2,
    )
    des_fixed = fixed_no_pilot_design(c_tot, 4.0, float(max(k - 4, 1)), G1=4, frac1=0.25, n1_max=n1_max)
    m_es = max(1, int(c_tot / orc["c_full_es"]))
    if n1_max is not None:
        m_es = min(m_es, n1_max)

    cache: dict = {}
    ubs: dict[str, np.ndarray] = {m: np.zeros(n_trials) for m in ("SubES", "Fixed", "Pilot5", "Pilot10", "Oracle64", "Oracle8")}
    g1_counts: dict[str, dict[int, int]] = {"Pilot5": {}, "Pilot10": {}}

    for tr in range(n_trials):
        t_se = _draw_first_hit(_sample_mixture(spec, m_es, rng), k, rng)
        ubs["SubES"][tr] = cp_upper(int(np.sum(t_se <= k)), m_es, DELTA)
        ubs["Fixed"][tr], _ = _run_e2b(des_fixed, spec, k, rng, cache, c_tot, orc["c_full_es"], n1_max)
        ubs["Oracle64"][tr], _ = _run_e2b(des_ora64, spec, k, rng, cache, c_tot, orc["c_full_es"], n1_max)
        ubs["Oracle8"][tr], _ = _run_e2b(des_ora8, spec, k, rng, cache, c_tot, orc["c_full_es"], n1_max)

        for lbl, fpil in (("Pilot5", 0.05), ("Pilot10", 0.10)):
            p1_p, q0_p, c1_p, c2_p, c_pil = _run_pilot_seq(spec, k, fpil * c_tot, rng, G1_GRID_64)
            c_ev = max(c_tot - c_pil, 1.0)
            des_p = select_two_phase_design(
                p1_p, q0_p, c1_p, c2_p, c_ev, n1_max=n1_max, delta=DELTA,
                candidate_G1=G1_GRID_64, shortlist_k=6, n_mc=3, tol=3e-4,
            )
            g_sel = int(des_p["G1"])
            g1_counts[lbl][g_sel] = g1_counts[lbl].get(g_sel, 0) + 1
            pil_es = c1_p[4] + (1.0 - p1_p[4]) * c2_p[4]
            ubs[lbl][tr], _ = _run_e2b(des_p, spec, k, rng, cache, c_ev, pil_es, n1_max, cost_pre=c_pil)

    subes_widths = ubs["SubES"] - true_rk
    w_se = float(np.mean(subes_widths))
    se_se = float(np.std(subes_widths, ddof=1) / np.sqrt(n_trials))
    summary = {}
    for m, arr in ubs.items():
        ws = arr - true_rk
        w_m = float(np.mean(ws))
        ratio = w_m / w_se
        # Delta-method SE on ratio w_m / w_se across independent draws
        se_m = float(np.std(ws, ddof=1) / np.sqrt(n_trials))
        ratio_se = float(abs(ratio) * np.hypot(se_m / max(abs(w_m), 1e-9), se_se / max(abs(w_se), 1e-9)))
        summary[m] = {
            "mean_ub": float(np.mean(arr)),
            "width": w_m,
            "width_ratio": float(ratio),
            "ratio_se": ratio_se,
            "miscoverage": float(np.mean(arr < true_rk - 1e-12)),
        }
    summary["Pilot5"]["g1_hist"] = g1_counts["Pilot5"]
    summary["Pilot10"]["g1_hist"] = g1_counts["Pilot10"]
    summary["Oracle64"]["G1"] = des_ora64["G1"]
    summary["Oracle8"]["G1"] = des_ora8["G1"]
    return {"cell_id": cell["cell_id"], "true_rk": true_rk, "n_trials": n_trials, "results": summary}


def _perm_sanity_2000(n_trials: int = 2000) -> dict:
    J = np.load(REAL_MAT_PATH)["J"]
    true_rk = float((J.sum(axis=1) > 0).mean())  # Exact pool truth = 0.577142857
    k, c_tot, n1_max = 64, 10000.0, 1100
    rng = np.random.default_rng(4242)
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
        ubs["SubES"].append(cp_upper(int(np.sum(t_se <= k)), m_subes, DELTA))

        # Fixed Exact2Bin
        t_fx = first1(draw_rows(des_fixed["n1"]))
        x1 = int(np.sum(t_fx <= 4))
        m2o = min(des_fixed["m2_plan"], des_fixed["n1"] - x1)
        x2 = int(np.sum(t_fx[t_fx > 4][:m2o] <= k)) if m2o > 0 else 0
        key = (x1, des_fixed["n1"], x2, des_fixed["m2_plan"])
        if key not in cache:
            cache[key] = exact_2bin_upper(x1, des_fixed["n1"], x2, des_fixed["m2_plan"], delta=DELTA, ordering="studentized", tol=3e-4)
        ubs["Fixed"].append(cache[key])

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
                                            candidate_G1=(0, 1, 2, 4, 8, 16, 32), shortlist_k=2, n_mc=1, tol=2e-3)
            if des_p["G1"] == 0:
                cesp = c1d[4] + (1.0 - p1d[4]) * c2d[4]
                me = min(n1_max, max(1, int(cev / max(cesp, 1e-6))))
                te = first1(draw_rows(me))
                ubs[lbl].append(cp_upper(int(np.sum(te <= k)), me, DELTA))
            else:
                g1u, n1u, m2u = int(des_p["G1"]), int(des_p["n1"]), int(des_p["m2_plan"])
                tu = first1(draw_rows(n1u))
                x1u = int(np.sum(tu <= g1u))
                m2o = min(m2u, n1u - x1u)
                x2u = int(np.sum(tu[tu > g1u][:m2o] <= k)) if m2o > 0 else 0
                ku = (x1u, n1u, x2u, m2u)
                if ku not in cache:
                    cache[ku] = exact_2bin_upper(x1u, n1u, x2u, m2u, delta=DELTA, ordering="studentized", tol=3e-4)
                ubs[lbl].append(cache[ku])

    w_se = float(np.mean(ubs["SubES"]) - true_rk)
    out = {}
    for m, lst in ubs.items():
        arr = np.array(lst)
        out[m] = {
            "mean_ub": float(np.mean(arr)),
            "width": float(np.mean(arr) - true_rk),
            "width_ratio": float((np.mean(arr) - true_rk) / w_se),
            "miscoverage": float(np.mean(arr < true_rk - 1e-12)),
        }
    return {"true_rk_pool": true_rk, "n_trials": n_trials, "results": out}


def _saber_matched_capped_real() -> list[dict]:
    from saber import SABER
    J = np.load(REAL_MAT_PATH)["J"]
    probs = J.mean(axis=1)
    rng = np.random.default_rng(8888)
    out = []
    for k, c_tot, g_match in ((64, 10000.0, 9), (64, 40000.0, 36), (256, 51200.0, 46)):
        true_rk = float(np.mean(1.0 - (1.0 - probs) ** k))
        n_sab = min(1100, int(c_tot // g_match))
        ubs = []
        fails = 0
        for _ in range(200):
            K = rng.binomial(g_match, probs[rng.integers(0, len(probs), size=n_sab)])
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    res = SABER(method="anchored", fit_method="beta_binomial").fit(K.astype(int), g_match).predict(
                        N=k, confidence=1.0 - 2.0 * DELTA
                    )
                if np.isfinite(res.ci_upper):
                    ubs.append(float(res.ci_upper))
                else:
                    fails += 1
            except Exception:
                fails += 1
        arr = np.array(ubs)
        out.append({
            "k": k, "C": c_tot, "G_matched": g_match, "n_sab": n_sab, "spend_ratio": float(n_sab * g_match / c_tot),
            "true_rk": true_rk, "is_extrapolation": k > 64,
            "mean_ub": float(np.mean(arr)) if len(arr) else None,
            "miscoverage": float(np.mean(arr < true_rk - 1e-12)) if len(arr) else None,
            "failures": fails,
        })
    return out


# ---------------------------------------------------------------------------
# Part 2: Sweeps (Background eps, Hot-p, Stratified Sub-ES-CP, Hard Cap)
# ---------------------------------------------------------------------------

def _sweep_worker(task: dict) -> dict:
    kind = task["sweep"]
    k, c_tot, n1_max, n_trials, seed = 256, 51200.0, 1100, int(task["n_trials"]), int(task["seed"])
    rng = np.random.default_rng(seed)
    cache: dict = {}

    if kind in ("bg_eps", "hot_p"):
        spec = task["spec"]
        orc = _oracle_stats(spec, k, G1_GRID_64)
        true_rk = orc["true_rk"]
        m_es = min(n1_max, max(1, int(c_tot / orc["c_full_es"])))
        p1_o = {g: orc["by_g"][g]["p1"] for g in orc["by_g"]}
        q0_o = {g: orc["by_g"][g]["q0"] for g in orc["by_g"]}
        c1_o = {g: orc["by_g"][g]["c1"] for g in orc["by_g"]}
        c2_o = {g: orc["by_g"][g]["c2"] for g in orc["by_g"]}
        des_ora64 = select_two_phase_design(p1_o, q0_o, c1_o, c2_o, c_tot, n1_max=n1_max, delta=DELTA, candidate_G1=G1_GRID_64, shortlist_k=4, n_mc=2)
        des_ora8 = select_two_phase_design(
            {g: p1_o[g] for g in (1, 2, 4, 8)}, {g: q0_o[g] for g in (1, 2, 4, 8)},
            {g: c1_o[g] for g in (1, 2, 4, 8)}, {g: c2_o[g] for g in (1, 2, 4, 8)},
            c_tot, n1_max=n1_max, delta=DELTA, candidate_G1=G1_GRID_8, shortlist_k=4, n_mc=2,
        )
        des_fixed = fixed_no_pilot_design(c_tot, 4.0, float(k - 4), G1=4, frac1=0.25, n1_max=n1_max)

        ubs = {m: np.zeros(n_trials) for m in ("SubES", "Fixed", "Pilot5_64", "Oracle8", "Oracle64")}
        for tr in range(n_trials):
            t_se = _draw_first_hit(_sample_mixture(spec, m_es, rng), k, rng)
            ubs["SubES"][tr] = cp_upper(int(np.sum(t_se <= k)), m_es, DELTA)
            ubs["Fixed"][tr], _ = _run_e2b(des_fixed, spec, k, rng, cache, c_tot, orc["c_full_es"], n1_max)
            ubs["Oracle8"][tr], _ = _run_e2b(des_ora8, spec, k, rng, cache, c_tot, orc["c_full_es"], n1_max)
            ubs["Oracle64"][tr], _ = _run_e2b(des_ora64, spec, k, rng, cache, c_tot, orc["c_full_es"], n1_max)

            p1_p, q0_p, c1_p, c2_p, c_pil = _run_pilot_seq(spec, k, 0.05 * c_tot, rng, G1_GRID_64)
            c_ev = max(c_tot - c_pil, 1.0)
            des_p = select_two_phase_design(p1_p, q0_p, c1_p, c2_p, c_ev, n1_max=n1_max, delta=DELTA,
                                            candidate_G1=G1_GRID_64, shortlist_k=2, n_mc=1, tol=2e-3)
            pil_es = c1_p[4] + (1.0 - p1_p[4]) * c2_p[4]
            ubs["Pilot5_64"][tr], _ = _run_e2b(des_p, spec, k, rng, cache, c_ev, pil_es, n1_max, cost_pre=c_pil)

        w_se = float(np.mean(ubs["SubES"]) - true_rk)
        res = {
            m: {
                "width": float(np.mean(v) - true_rk),
                "width_ratio": float((np.mean(v) - true_rk) / w_se),
                "miscoverage": float(np.mean(v < true_rk - 1e-12)),
            }
            for m, v in ubs.items()
        }
        res["Oracle8"]["G1"] = des_ora8["G1"]
        res["Oracle64"]["G1"] = des_ora64["G1"]
        res["q0_G4"] = q0_o[4]
        res["true_rk"] = true_rk
        return {"tag": task["tag"], "sweep": kind, **res}

    # Source-stratified Sub-ES-CP vs Exact2Bin
    wA = float(task["wA"])
    fa = float(task["fa"])
    eps = float(task["eps"])
    p_hot = 0.5
    RA = fa * (1.0 - (1.0 - p_hot) ** k) + (1.0 - fa) * (1.0 - (1.0 - eps) ** k)
    RB = 1.0 - (1.0 - eps) ** k
    R = wA * RA + (1.0 - wA) * RB
    def es_fn(p: float) -> float:
        return ((1.0 - (1.0 - p) ** k) / p) if p > 1e-12 else float(k)

    cA = fa * es_fn(p_hot) + (1.0 - fa) * es_fn(eps)
    cB = es_fn(eps)

    best_strat = None
    for f in (0.02, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70):
        nA = max(5, int((f * c_tot) / cA))
        nB = max(5, int(((1.0 - f) * c_tot) / cB))
        # Cap total evaluated prompts to n1_max=1100 cleanly
        if nA + nB > n1_max:
            scale = n1_max / float(nA + nB)
            nA = max(5, int(nA * scale))
            nB = max(5, n1_max - nA)
        xA = rng.binomial(nA, RA, size=2000)
        xB = rng.binomial(nB, RB, size=2000)
        ub_s = np.minimum(1.0, wA * cp_upper(xA, nA, DELTA / 2.0) + (1.0 - wA) * cp_upper(xB, nB, DELTA / 2.0))
        w_s = float(np.mean(ub_s) - R)
        miss_s = float(np.mean(ub_s < R - 1e-12))
        if best_strat is None or w_s < best_strat["width"]:
            best_strat = {"width": w_s, "miscoverage": miss_s, "f": f, "nA": nA, "nB": nB}

    # Exact2Bin under pooled marginal mixture
    spec = {"kind": "polar", "w_hot": wA * fa, "p_hot": p_hot, "eps": eps}
    orc = _oracle_stats(spec, k, G1_GRID_64)
    m_es = min(n1_max, max(1, int(c_tot / orc["c_full_es"])))
    des_fixed = fixed_no_pilot_design(c_tot, 4.0, float(k - 4), G1=4, frac1=0.25, n1_max=n1_max)
    t_se = _draw_first_hit(_sample_mixture(spec, m_es * n_trials, rng), k, rng).reshape(n_trials, m_es)
    w_se = float(np.mean(cp_upper(np.sum(t_se <= k, axis=1), m_es, DELTA)) - orc["true_rk"])

    u_fx, u_p5 = [], []
    for _ in range(n_trials):
        uf, _ = _run_e2b(des_fixed, spec, k, rng, cache, c_tot, orc["c_full_es"], n1_max)
        u_fx.append(uf)
        p1_p, q0_p, c1_p, c2_p, c_pil = _run_pilot_seq(spec, k, 0.05 * c_tot, rng, G1_GRID_64)
        c_ev = max(c_tot - c_pil, 1.0)
        des_p = select_two_phase_design(p1_p, q0_p, c1_p, c2_p, c_ev, n1_max=n1_max, delta=DELTA,
                                        candidate_G1=G1_GRID_64, shortlist_k=2, n_mc=1, tol=2e-3)
        up, _ = _run_e2b(des_p, spec, k, rng, cache, c_ev, c1_p[4] + (1.0 - p1_p[4]) * c2_p[4], n1_max, cost_pre=c_pil)
        u_p5.append(up)

    w_fx = float(np.mean(u_fx) - orc["true_rk"])
    w_p5 = float(np.mean(u_p5) - orc["true_rk"])
    return {
        "sweep": "stratified", "tag": task["tag"], "wA": wA, "fa": fa, "eps": eps, "true_rk": R,
        "SubES_w": w_se,
        "Stratified_Oracle": {**best_strat, "width_ratio": float(best_strat["width"] / w_se)},
        "Exact2Bin_Fixed": {"width": w_fx, "width_ratio": float(w_fx / w_se), "miscoverage": float(np.mean(np.array(u_fx) < R - 1e-12))},
        "Exact2Bin_Pilot5": {"width": w_p5, "width_ratio": float(w_p5 / w_se), "miscoverage": float(np.mean(np.array(u_p5) < R - 1e-12))},
    }


def _corrected_hard_cap_audit(n_trials: int = 1000) -> list[dict]:
    """Phase-2-only hard cap enforcing n1*G1 <= C upfront + charging partial prompt overflow via apply_hard_budget_cap_exact."""
    rng = np.random.default_rng(7778)
    real_probs = np.load(REAL_MAT_PATH)["J"].mean(axis=1)
    cases = [
        {"name": "polar_80_20_k256", "k": 256, "C": 51200.0, "n1_max": 1100, "spec": {"kind": "polar", "w_hot": 0.2, "p_hot": 0.5, "eps": 0.0}},
        {"name": "real_exp2_k64", "k": 64, "C": 10000.0, "n1_max": 1100, "spec": None},
    ]
    rows = []
    for cs in cases:
        k, c_tot, n1_max = int(cs["k"]), float(cs["C"]), int(cs["n1_max"])
        if cs["spec"] is None:
            q = 1.0 - real_probs
            qk = np.power(q, k)
            true_rk = float(np.mean(1.0 - qk))
            c_es = float(np.mean(np.where(real_probs > 1e-12, (1.0 - qk) / np.maximum(real_probs, 1e-12), float(k))))
            by_g = {}
            for g in (1, 2, 4, 8, 16):
                qg = np.power(q, g)
                p1 = float(np.mean(1.0 - qg))
                q0 = float(np.clip((true_rk - p1) / max(1.0 - p1, 1e-12), 0.0, 1.0))
                c1 = float(np.mean(np.where(real_probs > 1e-12, (1.0 - qg) / np.maximum(real_probs, 1e-12), float(g))))
                c2 = float(np.mean(np.where(real_probs > 1e-12, (qg - qk) / np.maximum(real_probs, 1e-12), float(k - g)))) / max(1.0 - p1, 1e-12)
                by_g[g] = {"p1": p1, "q0": q0, "c1": c1, "c2": c2}
            def draw_p(n: int) -> np.ndarray:
                return real_probs[rng.integers(0, len(real_probs), size=n)]
        else:
            orc = _oracle_stats(cs["spec"], k, (1, 2, 4, 8, 16))
            true_rk, c_es, by_g = orc["true_rk"], orc["c_full_es"], orc["by_g"]
            def draw_p(n: int, sp=cs["spec"]) -> np.ndarray:
                return _sample_mixture(sp, n, rng)

        p1_o = {g: by_g[g]["p1"] for g in by_g}
        q0_o = {g: by_g[g]["q0"] for g in by_g}
        c1_o = {g: by_g[g]["c1"] for g in by_g}
        c2_o = {g: by_g[g]["c2"] for g in by_g}
        des = select_two_phase_design(p1_o, q0_o, c1_o, c2_o, 0.95 * c_tot, n1_max=n1_max, delta=DELTA, candidate_G1=(0, 1, 2, 4, 8, 16), n_mc=3)

        m_es_uncap = min(n1_max, max(1, int(c_tot / c_es)))
        m_es_hc = min(n1_max, max(1, int(0.95 * c_tot / c_es)))

        u_uncap, u_se_hc, u_e2b_hc = [], [], []
        c_uncap, c_se_hc, c_e2b_hc = [], [], []
        cache: dict = {}
        for _ in range(n_trials):
            # Uncapped SubES (expected-budget sizing)
            t0 = _draw_first_hit(draw_p(m_es_uncap), k, rng)
            u_uncap.append(cp_upper(int(np.sum(t0 <= k)), m_es_uncap, DELTA))
            c_uncap.append(float(np.sum(np.minimum(t0, k))))

            # Hard-capped SubES with partial aborted prompt spend
            t1 = _draw_first_hit(draw_p(m_es_hc), k, rng)
            c1s = np.minimum(t1, k).astype(float)
            y1s = (t1 <= k).astype(int)
            yc, _, spent = apply_hard_budget_cap_exact(c1s, y1s, c_tot)
            u_se_hc.append(cp_upper(int(np.sum(yc)), m_es_hc, DELTA))
            c_se_hc.append(spent)

            # Exact2Bin Phase-2-only hard cap (n1*G1 <= C upfront)
            if des["G1"] == 0:
                u_e2b_hc.append(u_se_hc[-1])
                c_e2b_hc.append(c_se_hc[-1])
            else:
                g1 = int(des["G1"])
                n1 = min(int(des["n1"]), max(1, int(c_tot // g1)))
                m2 = min(int(des["m2_plan"]), n1)
                ta = _draw_first_hit(draw_p(n1), k, rng)
                c_p1 = float(np.sum(np.minimum(ta, g1)))  # guaranteed <= n1 * g1 <= c_tot
                y_p1 = (ta <= g1).astype(int)
                x1 = int(np.sum(y_p1))
                m2o = min(m2, n1 - x1)
                if m2o > 0:
                    ci = np.nonzero(y_p1 == 0)[0][:m2o]
                    c_p2_arr = (np.minimum(ta[ci], k) - g1).astype(float)
                    y_p2_arr = (ta[ci] <= k).astype(int)
                    y2_c, _, c_p2 = apply_hard_budget_cap_exact(c_p2_arr, y_p2_arr, max(c_tot - c_p1, 0.0))
                    x2 = int(np.sum(y2_c))
                else:
                    x2, c_p2 = 0, 0.0
                key = (x1, n1, x2, m2)
                if key not in cache:
                    cache[key] = exact_2bin_upper(x1, n1, x2, m2, delta=DELTA, ordering="studentized", tol=3e-4)
                u_e2b_hc.append(cache[key])
                c_e2b_hc.append(c_p1 + c_p2)

        w_un = float(np.mean(u_uncap) - true_rk)
        w_hc = float(np.mean(u_se_hc) - true_rk)
        w_e2 = float(np.mean(u_e2b_hc) - true_rk)
        rows.append({
            "name": cs["name"], "true_rk": true_rk, "C_total": c_tot, "n_trials": n_trials,
            "SubES_uncap": {"mean_ub": float(np.mean(u_uncap)), "width": w_un, "miscov": float(np.mean(np.array(u_uncap) < true_rk - 1e-12)), "max_cost_ratio": float(np.max(c_uncap) / c_tot)},
            "SubES_hardcap": {"mean_ub": float(np.mean(u_se_hc)), "width": w_hc, "miscov": float(np.mean(np.array(u_se_hc) < true_rk - 1e-12)), "max_cost_ratio": float(np.max(c_se_hc) / c_tot)},
            "Exact2Bin_hardcap": {
                "G1": des["G1"], "mean_ub": float(np.mean(u_e2b_hc)), "width": w_e2,
                "width_ratio_vs_SubES_hardcap": float(w_e2 / w_hc),
                "width_ratio_vs_SubES_uncap": float(w_e2 / w_un),
                "miscov": float(np.mean(np.array(u_e2b_hc) < true_rk - 1e-12)),
                "max_cost_ratio": float(np.max(c_e2b_hc) / c_tot),
            },
        })
    return rows


# ---------------------------------------------------------------------------
# Part 3: Equal-Budget Split Gate 3 Audit (n/2 train + n/2 eval vs full-n)
# ---------------------------------------------------------------------------

def _gate3_split_worker(task: tuple) -> dict:
    dist, G, k, n_total, n_trials, seed = task
    rng = np.random.default_rng(seed)
    real_probs = np.load(REAL_MAT_PATH)["J"].mean(axis=1) if dist == "real_exp2" else None
    spec_map = {
        "beta_01_10": {"kind": "beta", "a": 0.1, "b": 10.0},
        "polar_95_05": {"kind": "polar", "w_hot": 0.05, "p_hot": 0.5, "eps": 0.0},
        "homog_001": {"kind": "homog", "p": 0.01},
    }
    if dist == "real_exp2":
        assert real_probs is not None
        true_rk = float(np.mean(1.0 - (1.0 - real_probs) ** k))
        def draw_p(n: int) -> np.ndarray:
            return real_probs[rng.integers(0, len(real_probs), size=n)]
    else:
        orc = _oracle_stats(spec_map[dist], k, (G,))
        true_rk = orc["true_rk"]
        def draw_p(n: int) -> np.ndarray:
            return _sample_mixture(spec_map[dist], n, rng)

    n_tr = n_total // 2
    n_ev = n_total - n_tr
    acc = {m: [] for m in ("poly_BET_split", "poly_EB_split", "union_kp_full", "cp_atleast1_full")}
    miss = {m: 0 for m in acc}
    bs = []

    for _ in range(n_trials):
        K_all = rng.binomial(G, draw_p(n_total))
        K_tr, K_ev = K_all[:n_tr], K_all[n_tr:]
        pi_tr = np.bincount(K_tr, minlength=G + 1) / n_tr
        h_poly = solve_bernstein_witness(G, k, pi_tr, n_ev, DELTA, mode="upper", range_caps=GATE3_CAPS, K_train=K_tr)
        cfg = TPISWConfig.pure_polynomial(G, k, h_poly, mode="upper")
        bs.append(float(h_poly.max()))

        ub_bet = float(tp_pisw_bound(K_ev, np.zeros(n_ev), np.zeros(n_ev), cfg, delta=DELTA)["bound"])
        Z = h_poly[K_ev]
        eb = float(Z.mean() + np.sqrt(2.0 * Z.var(ddof=1) * np.log(2.0 / DELTA) / n_ev) + 7.0 * (float(h_poly.max()) - float(h_poly.min())) * np.log(2.0 / DELTA) / (3.0 * max(n_ev - 1, 1)))
        ub_eb = min(1.0, eb)
        ub_un = min(1.0, k * float(betting_mixture_bounds(K_all / float(G), DELTA, a=0.0, b=1.0).upper))
        ub_cp1 = min(1.0, (k / float(G)) * cp_upper(int(np.sum(K_all >= 1)), n_total, DELTA))

        for mname, val in (("poly_BET_split", ub_bet), ("poly_EB_split", ub_eb), ("union_kp_full", ub_un), ("cp_atleast1_full", ub_cp1)):
            acc[mname].append(val)
            if val < true_rk - 1e-12:
                miss[mname] += 1

    return {
        "dist": dist, "G": G, "k": k, "n_total": n_total, "n_tr": n_tr, "n_ev": n_ev,
        "true_rk": true_rk, "mean_b": float(np.mean(bs)),
        "methods": {
            m: {"mean_ub": float(np.mean(v)), "excess": float(np.mean(v) - true_rk), "miscoverage": float(miss[m] / n_trials)}
            for m, v in acc.items()
        },
    }


# ---------------------------------------------------------------------------
# Part 4: 2,000-trial Gate 4 Beta-Posterior Calibration
# ---------------------------------------------------------------------------

def _gate4_chunk(args: tuple[int, int]) -> list[dict]:
    n_chunk, seed = args
    rng = np.random.default_rng(seed)
    n1_v, m2_v, n1_s, m2_s, tau = 400, 80, 600, 120, 0.25
    rows = []
    for i in range(n_chunk):
        p1 = float(rng.uniform(0.05, 0.24))
        q0 = float(rng.uniform(0.02, 0.20))
        x1_v = int(rng.binomial(n1_v, p1))
        m2vo = min(m2_v, n1_v - x1_v)
        x2_v = int(rng.binomial(m2vo, q0)) if m2vo > 0 else 0
        rk_hat = 1.0 - (1.0 - x1_v / n1_v) * (1.0 - x2_v / max(m2vo, 1))
        val_ub = exact_2bin_upper(x1_v, n1_v, x2_v, m2_v, delta=DELTA, ordering="studentized", tol=3e-4)

        pred = predict_exact2bin_ds_pass(x1_v, n1_v, x2_v, m2vo, n1_s, m2_s, delta=DELTA, tau=tau, n_boot=200, seed=seed * 10000 + i)

        x1_s = int(rng.binomial(n1_s, p1))
        m2so = min(m2_s, n1_s - x1_s)
        x2_s = int(rng.binomial(m2so, q0)) if m2so > 0 else 0
        ub_s = exact_2bin_upper(x1_s, n1_s, x2_s, m2_s, delta=DELTA, ordering="studentized", tol=3e-4)
        ds_pass = int(ub_s <= tau + 1e-12)
        rows.append({"rk_hat": rk_hat, "val_ub": val_ub, "p_hat_pass": float(pred["p_hat_pass"]), "ds_pass": ds_pass})
    return rows


def run_gate4_beta_posterior(executor: ProcessPoolExecutor, n_total: int = 2000) -> dict:
    per_w = [n_total // 8 + (1 if i < n_total % 8 else 0) for i in range(8)]
    all_rows = []
    for part in executor.map(_gate4_chunk, [(c, 9500 + i) for i, c in enumerate(per_w)]):
        all_rows.extend(part)
    probs = np.array([r["p_hat_pass"] for r in all_rows])
    ds_pass = np.array([r["ds_pass"] for r in all_rows], dtype=int)
    val_ub = np.array([r["val_ub"] for r in all_rows])
    val_hat = np.array([r["rk_hat"] for r in all_rows])
    tau = 0.25
    brier = float(np.mean((probs - ds_pass) ** 2))
    rel = []
    for lo, hi in ((0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)):
        m = (probs >= lo) & (probs < hi)
        cnt = int(np.sum(m))
        if cnt == 0:
            rel.append({"bin": [lo, min(hi, 1.0)], "n": 0})
        else:
            kp = int(np.sum(ds_pass[m]))
            ci = cp_two_sided_ci(kp, cnt)
            rel.append({"bin": [lo, min(hi, 1.0)], "n": cnt, "mean_pred": float(np.mean(probs[m])), "emp_pass_rate": float(kp / cnt), "ci_95": [ci[0], ci[1]]})

    def rule(mask: np.ndarray, has_pred: bool = False) -> dict:
        na = int(np.sum(mask))
        nnsf = int(np.sum(1 - ds_pass[mask])) if na > 0 else 0
        ci = cp_two_sided_ci(nnsf, na) if na > 0 else (0.0, 1.0)
        out = {"n_accept": na, "accept_rate": float(na / len(ds_pass)), "n_nsf": nnsf, "nsf_rate": float(nnsf / na) if na else None, "nsf_ci_95": [ci[0], ci[1]]}
        if has_pred and na > 0:
            out["predicted_nsf"] = float(1.0 - np.mean(probs[mask]))
        return out

    return {
        "n_trials": len(all_rows), "brier_score": brier, "reliability_curve": rel,
        "rules": {
            "BetaPost_Screen_ge_0.80": rule(probs >= 0.80, has_pred=True),
            "BetaPost_Screen_ge_0.90": rule(probs >= 0.90, has_pred=True),
            "Naive_ValUB_le_tau": rule(val_ub <= tau + 1e-12),
            "Naive_ValMean_le_tau": rule(val_hat <= tau + 1e-12),
        },
    }


def main() -> None:
    t0 = time.time()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=8) as ex:
        print("[Addendum 1] Running 2,000-trial decision cells, perm sanity fix, and matched SABER...", flush=True)
        dec_cells = [
            {"cell_id": "polar_80_20_256_51k2_cap1100", "spec": {"kind": "polar", "w_hot": 0.20, "p_hot": 0.5, "eps": 0.0}, "k": 256, "C": 51200.0, "n1_max": 1100, "n_trials": 2000, "seed": 1101},
            {"cell_id": "polar_70_30_256_51k2_cap1100", "spec": {"kind": "polar", "w_hot": 0.30, "p_hot": 0.5, "eps": 0.0}, "k": 256, "C": 51200.0, "n1_max": 1100, "n_trials": 2000, "seed": 1102},
            {"cell_id": "polar_95_05_256_51k2_cap1100", "spec": {"kind": "polar", "w_hot": 0.05, "p_hot": 0.5, "eps": 0.0}, "k": 256, "C": 51200.0, "n1_max": 1100, "n_trials": 2000, "seed": 1103},
            {"cell_id": "polar_80_20_1024_60k_cap1100", "spec": {"kind": "polar", "w_hot": 0.20, "p_hot": 0.5, "eps": 0.0}, "k": 1024, "C": 60000.0, "n1_max": 1100, "n_trials": 2000, "seed": 1104},
        ]
        dec_futs = {ex.submit(_decision_cell_worker, c): i for i, c in enumerate(dec_cells)}
        dec_out: list[dict] = [{} for _ in dec_cells]
        for fut in as_completed(dec_futs):
            idx = dec_futs[fut]
            dec_out[idx] = fut.result()
            r = dec_out[idx]["results"]
            print(f"  [Dec {dec_out[idx]['cell_id']}] P5={r['Pilot5']['width_ratio']:.3f}±{r['Pilot5']['ratio_se']:.3f} P10={r['Pilot10']['width_ratio']:.3f} Fix={r['Fixed']['width_ratio']:.3f} Ora64={r['Oracle64']['width_ratio']:.3f}", flush=True)

        perm_fix = _perm_sanity_2000(2000)
        saber_matched = _saber_matched_capped_real()
        print(f"[Addendum 1] Done in {time.time() - t0:.1f}s | perm_fixed P5={perm_fix['results']['Pilot5']['width_ratio']:.3f}", flush=True)

        t1 = time.time()
        print("[Addendum 2] Running background-eps, hot-p, stratified Sub-ES-CP, & hard-cap sweeps...", flush=True)
        sweeps = []
        sid = 2000
        for eps in (0.0, 1e-4, 3e-4, 1e-3):
            sweeps.append({"sweep": "bg_eps", "tag": f"eps_{eps:.0e}", "spec": {"kind": "polar", "w_hot": 0.20, "p_hot": 0.5, "eps": eps}, "n_trials": 1000, "seed": sid})
            sid += 1
        for p_hot in (0.5, 0.2, 0.1, 0.05, 0.02):
            sweeps.append({"sweep": "hot_p", "tag": f"p_hot_{p_hot}", "spec": {"kind": "polar", "w_hot": 0.20, "p_hot": p_hot, "eps": 0.0}, "n_trials": 1000, "seed": sid})
            sid += 1
        sweeps.append({"sweep": "hot_p", "tag": "hot_beta_1_3", "spec": {"kind": "hot_beta", "w_hot": 0.20, "a": 1.0, "b": 3.0, "eps": 0.0}, "n_trials": 1000, "seed": sid})
        sid += 1
        for wA, fa in ((0.20, 1.0), (0.30, 0.667), (0.40, 0.50), (0.60, 0.333)):
            for eps in (0.0, 1e-4):
                sweeps.append({"sweep": "stratified", "tag": f"wA_{wA}_fa_{fa}_eps_{eps:.0e}", "wA": wA, "fa": fa, "eps": eps, "n_trials": 1000, "seed": sid})
                sid += 1
        sweep_out = list(ex.map(_sweep_worker, sweeps))
        hardcap_v2 = _corrected_hard_cap_audit(1000)
        print(f"[Addendum 2] Done in {time.time() - t1:.1f}s", flush=True)

        t2 = time.time()
        print("[Addendum 3] Running equal-budget split Gate 3 & 2,000-trial Beta-posterior Gate 4...", flush=True)
        g3_tasks = []
        s3 = 6000
        for dist in ("beta_01_10", "polar_95_05", "homog_001"):
            for G in (4, 8, 16):
                g3_tasks.append((dist, G, 64, 1000, 100, s3))
                s3 += 1
        for G in (4, 8, 16):
            g3_tasks.append(("real_exp2", G, 64, 350, 100, s3))
            s3 += 1
        g3_split = list(ex.map(_gate3_split_worker, g3_tasks))
        g4_v2 = run_gate4_beta_posterior(ex, 2000)
        print(f"[Addendum 3] Done in {time.time() - t2:.1f}s | Gate4 brier={g4_v2['brier_score']:.4f}", flush=True)

    payload = {
        "total_runtime_s": float(time.time() - t0),
        "decision_cells_2000": dec_out,
        "perm_sanity_2000": perm_fix,
        "saber_matched_capped_real": saber_matched,
        "sweeps": sweep_out,
        "hardcap_audit_v2": hardcap_v2,
        "gate3_equal_budget_split": g3_split,
        "gate4_beta_posterior_2000": g4_v2,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"Saved addendum results to {OUT_PATH} (total {payload['total_runtime_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
