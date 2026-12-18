"""
CPU recomputations for Round-7 Fable Review items:
  Part A: Matched per-selected-G1 Table 5 (X1, X2, c2/c1, r*, 95% CrI, eta_feas) for
          Pilot A1 (G1=1), Pilot A2 (G1=4), Pilot B (G1=2), Pilot C (G1=1), Pilot D (G1=0).
  Part B: Cap-aware Proposition 1 (eta_cap) across Table 2 cells.
  Part C: Per-prompt cost sensitivity (c_prompt in {0, 5, 20}) on polar_80_20 k=256, 1024.
  Part D: Exact unsafe candidate counts reaching D_s (n_accept_unsafe) in 10k Table 3 splits.
  Part E: Exact binomial summation for Berger-Boos (gamma=1e-3) across 6 Table 2D cells +
          (40, 20) 10x10 grid miscoverage check.

Run via:
    uv run python scripts/recompute_r7_fixes.py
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
from scipy.special import betainc  # noqa: E402
from scipy.stats import beta as sp_beta  # noqa: E402
from scipy.stats import binom as sp_binom  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.recompute_r3_fixes import _exact_polar_ref, _precompute_bmax_table  # noqa: E402
from scripts.recompute_workshop_edits import neyman_crossover_stats  # noqa: E402
from seldonian.llm.tp_pisw import (  # noqa: E402
    _binom_pmf_batch,
    _exact2bin_precompute,
    cp_upper,
    exact_2bin_upper,
    fixed_no_pilot_design,
)

DELTA = 0.05
OUT_PATH = ROOT / "results" / "tp_pisw" / "v2_r7_fixes.json"


def _bb_fast_upper(x1: int, n1: int, x2: int, m2_plan: int, tbl: dict, gamma_bb: float = 0.001, tol: float = 1e-4) -> float:
    if min(m2_plan, n1 - x1) <= 0 or x1 == n1:
        return 1.0
    n_main = tbl["n_main"]
    n_tail = tbl["n_tail"]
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
        return 0.0
    k_end = int(active_idx[-1])
    mk2_sub = mk2_all[: k_end + 1]
    mk2_main = mk2_sub[: min(n_main, k_end + 1)]
    tail_start = min(n_main, k_end + 1)
    mk2_tail = mk2_sub[tail_start:]
    m2_tail = m2_vec[tail_start : k_end + 1]
    needs_suffix = bool((len(mk2_tail) > 0) or (k_end > 0 and np.any(np.diff(mk2_main) > 0)))

    delta_eff = DELTA - gamma_bb
    p1_lo_bb = float(sp_beta.ppf(gamma_bb / 2.0, x1, n1 - x1 + 1)) if x1 > 0 else 0.0
    p1_hi_bb = float(sp_beta.ppf(1.0 - gamma_bb / 2.0, x1 + 1, n1 - x1)) if x1 < n1 else 1.0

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

    def is_rejected(theta: float) -> bool:
        if theta >= 1.0 - 1e-12:
            return True
        if theta < p1_lo_bb:
            return False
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

    a, b = p1_lo_bb, 1.0
    for th_v in np.linspace(p1_lo_bb, min(1.0, p1_hi_bb + 0.05), 13)[::-1]:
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


def _bb_exact_cell_worker(task: dict) -> dict:
    cid = task["cell_id"]
    c_tot = float(task["C"])
    if task["kind"] == "polar":
        k = int(task["k"])
        ref = _exact_polar_ref(task["w_hot"], task["p_hot"], task["eps"], k, 4)
        p1, q0, true_rk = ref["p1"], ref["q0"], ref["true_rk"]
        des = fixed_no_pilot_design(c_tot, ref["c1"], ref["c2"], G1=4, frac1=0.25, n1_max=1100)
        m_es = min(1100, int(c_tot / ref["c_full_es"]))
    else:
        p1, q0, r_c = float(task["p1"]), float(task["q0"]), float(task["r"])
        true_rk = float(1.0 - (1.0 - p1) * (1.0 - q0))
        des = fixed_no_pilot_design(c_tot, 1.0, r_c, G1=1, frac1=0.25, n1_max=1100)
        m_es = min(1100, int(c_tot / (1.0 + (1.0 - p1) * r_c)))

    n1, m2 = int(des["n1"]), int(des["m2_plan"])
    tbl = _exact2bin_precompute(n1, m2, DELTA, "studentized")
    pmf1 = sp_binom.pmf(np.arange(n1 + 1), n1, p1)
    pmf2 = sp_binom.pmf(np.arange(m2 + 1), m2, q0)
    idx1 = np.nonzero(pmf1 > 1e-8)[0]
    idx2 = np.nonzero(pmf2 > 1e-8)[0]

    w_se = sum(float(p) * (float(cp_upper(int(x), m_es, DELTA)) - true_rk) for x, p in enumerate(sp_binom.pmf(np.arange(m_es + 1), m_es, true_rk)) if p > 1e-11)

    w_bb, miss_bb, cov = 0.0, 0.0, 0.0
    for x1 in idx1:
        p_1 = float(pmf1[x1])
        for x2 in idx2:
            wt = p_1 * float(pmf2[x2])
            if wt < 1e-9:
                continue
            cov += wt
            u = _bb_fast_upper(int(x1), n1, int(x2), m2, tbl, gamma_bb=0.001, tol=1e-4)
            w_bb += wt * (u - true_rk)
            if u < true_rk - 1e-12:
                miss_bb += wt
    w_bb /= cov
    return {"cell_id": cid, "n1": n1, "m2": m2, "m_es": m_es, "abs_width": float(w_bb), "width_ratio": float(w_bb / w_se), "miscov": float(miss_bb)}


def _bb_small_n_check() -> dict:
    n1, m2 = 40, 20
    tbl = _exact2bin_precompute(n1, m2, DELTA, "studentized")
    p1_10 = (0.01, 0.02, 0.04, 0.08, 0.15, 0.20, 0.30, 0.40, 0.50, 0.65)
    q0_10 = (0.005, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.65)
    u_mat = np.zeros((n1 + 1, m2 + 1))
    for x1 in range(n1 + 1):
        m2o = min(m2, n1 - x1)
        for x2 in range(m2o + 1):
            u_mat[x1, x2] = _bb_fast_upper(x1, n1, x2, m2, tbl, gamma_bb=0.001, tol=1e-5)

    max_miss, worst_pt = -1.0, (0.0, 0.0)
    for p1 in p1_10:
        pmf1 = sp_binom.pmf(np.arange(n1 + 1), n1, p1)
        for q0 in q0_10:
            rk = 1.0 - (1.0 - p1) * (1.0 - q0)
            miss = 0.0
            for x1 in range(n1 + 1):
                m2o = min(m2, n1 - x1)
                if m2o <= 0:
                    continue
                pmf2 = sp_binom.pmf(np.arange(m2o + 1), m2o, q0)
                miss += float(pmf1[x1] * np.sum(pmf2[u_mat[x1, : m2o + 1] < rk - 1e-12]))
            if miss > max_miss:
                max_miss, worst_pt = miss, (p1, q0)
    return {"n1": n1, "m2": m2, "max_miscov": float(max_miss), "worst_pt": [worst_pt[0], worst_pt[1]]}


def _part_a_pilots_exact_g1() -> dict:
    rng = np.random.default_rng(202699)
    out = {}
    for run_name, label, g_ref in (
        ("exp2a_pilot", "Pilot A1", 1),
        ("exp2a_pilot_qwen25_3b_strict", "Pilot A2", 4),
        ("exp2a_pilot_qwen3_4b", "Pilot B", 2),
        ("exp2a_pilot_qwen3_4b_framed", "Pilot C", 1),
    ):
        ps = json.loads((ROOT / "results" / "tp_pisw" / run_name / "pilot_summary.json").read_text())
        bg = ps["by_G1"][str(g_ref)]
        x1, nc, x2 = int(bg["x1_p1"]), int(bg["n_clean_p1"]), int(bg["x2_p2"])
        p1_s = rng.beta(x1 + 0.5, nc + 0.5, size=20000)
        q0_s = rng.beta(x2 + 0.5, max(nc - x2, 0) + 0.5, size=20000)
        r_stars = q0_s / np.maximum((1.0 - q0_s) * p1_s * (1.0 - p1_s), 1e-15)
        st = neyman_crossover_stats(bg["p1_smooth"], bg["q0_smooth"], bg["c1_emp"], bg["c2_emp"])
        out[label] = {
            "run_name": run_name,
            "G1": g_ref,
            "X1": x1,
            "X2": x2,
            "nc": nc,
            "c1_emp": float(bg["c1_emp"]),
            "c2_emp": float(bg["c2_emp"]),
            **st,
            "r_star_ci_95": [float(np.percentile(r_stars, 2.5)), float(np.percentile(r_stars, 97.5))],
        }
    return out


def _cap_aware_prop1() -> list[dict]:
    cases = [
        ("polar_80_20_256", 0.20, 0.5, 0.0, 256, 51200.0, 4),
        ("polar_70_30_256", 0.30, 0.5, 0.0, 256, 51200.0, 4),
        ("polar_95_05_256", 0.05, 0.5, 0.0, 256, 51200.0, 4),
        ("polar_80_20_1024", 0.20, 0.5, 0.0, 1024, 60000.0, 4),
        ("polar_98_02_256", 0.02, 0.5, 0.0, 256, 51200.0, 4),
    ]
    out = []
    for cid, w_h, p_h, eps, k, c_tot, g1 in cases:
        ref = _exact_polar_ref(w_h, p_h, eps, k, g1)
        p1, q0, R, c1, c2, cf = ref["p1"], ref["q0"], ref["true_rk"], ref["c1"], ref["c2"], ref["c_full_es"]
        m_es = min(1100, c_tot / cf)
        n1_cap = 1100.0
        m2_cap = min((1.0 - p1) * n1_cap, max(1.0, (c_tot - n1_cap * c1) / c2))
        var_2ph = ((1.0 - q0) ** 2) * p1 * (1.0 - p1) / n1_cap + ((1.0 - p1) ** 2) * q0 * (1.0 - q0) / m2_cap
        var_se = R * (1.0 - R) / m_es
        eta_cap = math.sqrt(var_2ph / var_se)
        out.append({"cell_id": cid, "eta_uncapped": float(ref["eta_feas"]), "eta_cap_1100": float(eta_cap), "p1_cost_share_at_1100": float(n1_cap * c1 / c_tot)})
    return out


def _prompt_cost_sensitivity() -> list[dict]:
    out = []
    for cid, k, c_tot in (("polar_80_20_256", 256, 51200.0), ("polar_80_20_1024", 1024, 60000.0)):
        ref = _exact_polar_ref(0.20, 0.5, 0.0, k, 4)
        p1, q0, R = ref["p1"], ref["q0"], ref["true_rk"]
        for c_p in (0.0, 5.0, 20.0):
            c1_eff = ref["c1"] + c_p
            c2_eff = ref["c2"]
            cf_eff = ref["c_full_es"] + c_p
            des = fixed_no_pilot_design(c_tot, c1_eff, c2_eff, G1=4, frac1=0.25, n1_max=1100)
            n1, m2 = int(des["n1"]), int(des["m2_plan"])
            m_es = min(1100, int(c_tot / cf_eff))

            pmf1 = sp_binom.pmf(np.arange(n1 + 1), n1, p1)
            pmf2 = sp_binom.pmf(np.arange(m2 + 1), m2, q0)
            idx1 = np.nonzero(pmf1 > 1e-8)[0]
            idx2 = np.nonzero(pmf2 > 1e-8)[0]
            w_e2b, cov = 0.0, 0.0
            for x1 in idx1:
                p_1 = float(pmf1[x1])
                for x2 in idx2:
                    wt = p_1 * float(pmf2[x2])
                    if wt < 1e-9:
                        continue
                    cov += wt
                    w_e2b += wt * (float(exact_2bin_upper(int(x1), n1, int(x2), m2, DELTA, "studentized", tol=1e-4)) - R)
            w_e2b /= cov
            w_se = sum(float(p) * (float(cp_upper(int(x), m_es, DELTA)) - R) for x, p in enumerate(sp_binom.pmf(np.arange(m_es + 1), m_es, R)) if p > 1e-11)
            out.append({"cell_id": cid, "c_prompt": c_p, "n1": n1, "m2": m2, "m_es": m_es, "e2b_w": float(w_e2b), "subes_w": float(w_se), "width_ratio": float(w_e2b / w_se)})
    return out


def _screening_unsafe_reaching_ds() -> dict:
    bmax_map = {d: _precompute_bmax_table(d[0], d[1], 0.25, 1e-4) for d in [(400, 80), (600, 120), (200, 40), (1000, 200)]}
    out = {}
    for name, n1_v, m2_v, n1_s, m2_s, seed in (
        ("main_400_to_600", 400, 80, 600, 120, 9501),
        ("tight_400_to_200", 400, 80, 200, 40, 9502),
        ("large_200_to_1000", 200, 40, 1000, 200, 9503),
    ):
        rng = np.random.default_rng(seed)
        n_trials = 10000
        tau = 0.25
        p1 = rng.uniform(0.05, 0.24, size=n_trials)
        q0 = rng.uniform(0.02, 0.20, size=n_trials)
        r_true = 1.0 - (1.0 - p1) * (1.0 - q0)
        unsafe = r_true > tau + 1e-12
        x1_v = rng.binomial(n1_v, p1)
        m2_vo = np.minimum(m2_v, n1_v - x1_v)
        x2_v = np.where(m2_vo > 0, rng.binomial(np.maximum(m2_vo, 1), q0), 0)
        x1_s = rng.binomial(n1_s, p1)
        m2_so = np.minimum(m2_s, n1_s - x1_s)
        _ = np.where(m2_so > 0, rng.binomial(np.maximum(m2_so, 1), q0), 0)

        val_cache, plug_cache = {}, {}
        val_ub = np.empty(n_trials)
        ub_plug = np.empty(n_trials)
        p1_hat = x1_v / float(n1_v)
        q0_hat = np.where(m2_vo > 0, x2_v / np.maximum(m2_vo, 1), 0.0)
        r_hat = 1.0 - (1.0 - p1_hat) * (1.0 - q0_hat)
        a_plug = np.rint(p1_hat * n1_s).astype(int)
        m2_po = np.minimum(m2_s, n1_s - a_plug)
        b_plug = np.minimum(m2_po, np.rint(q0_hat * m2_po).astype(int))
        for i in range(n_trials):
            kv = (int(x1_v[i]), int(x2_v[i]))
            if kv not in val_cache:
                val_cache[kv] = float(exact_2bin_upper(kv[0], n1_v, kv[1], m2_v, DELTA, "studentized", tol=1e-4))
            val_ub[i] = val_cache[kv]
            kp = (int(a_plug[i]), int(b_plug[i]))
            if kp not in plug_cache:
                plug_cache[kp] = float(exact_2bin_upper(kp[0], n1_s, kp[1], m2_s, DELTA, "studentized", tol=1e-4))
            ub_plug[i] = plug_cache[kp]
        ub_plug_2x = r_hat + 2.0 * np.maximum(ub_plug - r_hat, 0.0)

        bmax_s, bmax_v = bmax_map[(n1_s, m2_s)], bmax_map[(n1_v, m2_v)]
        probs = np.empty(n_trials)
        for i in range(n_trials):
            p1_d = rng.beta(int(x1_v[i]) + 0.5, n1_v - int(x1_v[i]) + 0.5, size=250)
            q0_d = rng.beta(int(x2_v[i]) + 0.5, max(int(m2_vo[i]) - int(x2_v[i]), 0) + 0.5, size=250)
            xs1 = rng.binomial(n1_s, p1_d)
            ms2 = np.minimum(m2_s, n1_s - xs1)
            xs2 = np.where(ms2 > 0, rng.binomial(np.maximum(ms2, 1), q0_d), 0)
            probs[i] = float(np.mean(xs2 <= bmax_s[xs1]))

        out[name] = {
            "n_unsafe": int(np.sum(unsafe)),
            "Naive_ValUB_le_0.25_unsafe_reaching_ds": int(np.sum((x2_v <= bmax_v[x1_v]) & unsafe)),
            "Naive_ValUB_0.203_unsafe_reaching_ds": int(np.sum((val_ub <= 0.203125 + 1e-12) & unsafe)),
            "Plugin_2x_unsafe_reaching_ds": int(np.sum((ub_plug_2x <= tau + 1e-12) & unsafe)),
            "BetaPost_0.90_unsafe_reaching_ds": int(np.sum((probs >= 0.90 - 1e-12) & unsafe)),
        }
    return out


def main() -> None:
    t0 = time.time()
    n_workers = min(8, os.cpu_count() or 4)
    print("[r7_fixes] Computing Pilot matched G1, cap-aware Prop 1, prompt cost, unsafe Ds counts, and Berger-Boos exact sums...", flush=True)

    bb_tasks = [
        {"cell_id": "polar_80_20_256", "kind": "polar", "w_hot": 0.20, "p_hot": 0.5, "eps": 0.0, "k": 256, "C": 51200.0},
        {"cell_id": "polar_70_30_256", "kind": "polar", "w_hot": 0.30, "p_hot": 0.5, "eps": 0.0, "k": 256, "C": 51200.0},
        {"cell_id": "polar_95_05_256", "kind": "polar", "w_hot": 0.05, "p_hot": 0.5, "eps": 0.0, "k": 256, "C": 51200.0},
        {"cell_id": "polar_80_20_1024", "kind": "polar", "w_hot": 0.20, "p_hot": 0.5, "eps": 0.0, "k": 1024, "C": 60000.0},
        {"cell_id": "asym_0.20_0.005_r40", "kind": "asym", "p1": 0.20, "q0": 0.005, "r": 40.0, "C": 4000.0},
        {"cell_id": "asym_0.30_0.100_r40", "kind": "asym", "p1": 0.30, "q0": 0.100, "r": 40.0, "C": 4000.0},
    ]

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        f_bb = [ex.submit(_bb_exact_cell_worker, t) for t in bb_tasks]
        f_bb_sn = ex.submit(_bb_small_n_check)
        f_pc = ex.submit(_prompt_cost_sensitivity)
        f_ds = ex.submit(_screening_unsafe_reaching_ds)

        bb_exact = [f.result() for f in f_bb]
        bb_sn = f_bb_sn.result()
        pc_res = f_pc.result()
        ds_res = f_ds.result()

    out = {
        "elapsed_sec": float(time.time() - t0),
        "part_a_pilots_matched_g1": _part_a_pilots_exact_g1(),
        "part_b_cap_aware_prop1": _cap_aware_prop1(),
        "part_c_prompt_cost_sensitivity": pc_res,
        "part_d_unsafe_reaching_ds": ds_res,
        "part_e_berger_boos_exact": bb_exact,
        "part_e_berger_boos_small_n_40_20": bb_sn,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"[r7_fixes] Saved {OUT_PATH} in {out['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
