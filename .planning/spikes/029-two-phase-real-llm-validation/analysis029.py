"""
Spike 029: analysis by exact binomial summation over each setup's pool (DESIGN.md sections 5-6).

    ../../../.venv/bin/python analysis029.py --run-root $SELDONIAN_RUN_ROOT [--n1-max 500] [--workers 8]

FROZEN before any stage-1 D_s outcome is read (DESIGN.md section 9). Changes after that are
amendments with a reason, written into DESIGN.md.

Why exact sums instead of Monte Carlo. Drawing prompts i.i.d. from a pool whose per-prompt
first-failure index is fixed gives, for a screen of G1 tries, X1 ~ Bin(n1, p1) and
X2 | X1 ~ Bin(min(m2, n1 - X1), q0) with p1, q0 the pool's own proportions; single-stage
Sub-ES-CP sees X ~ Bin(m, R). So the expected bound, its width E[U] - R and its miss rate
P(U < R) are computed exactly from the pool, as in the draft's synthetic tables, with no
resampling noise. Costs are the pool's mean token counts under early stopping.

Design side (deployable): G1, n1 and m2 come from D_c only (Jeffreys-smoothed p1, q0 and mean
costs, `select_two_phase_design`); D_s supplies the truth. Spend is reported next to every number.

Methods: Sub-ES-CP; Exact2Bin (studentized); Exact2Bin + Berger-Boos (gamma = 1e-3, the primary
method); Jensen + CP at the D_c-best fixed G; stratified Sub-ES-CP over the pool's category labels
(Neyman allocation on D_c, Bonferroni delta/H, Monte Carlo with 2,000 draws).

Primary endpoint (section 6): saving = 1 - C*/C0, C0 = expected tokens for Sub-ES-CP on 200 D_s
prompts, C* = the smallest grid budget at which the Berger-Boos design's mean upper bound is at or
below Sub-ES-CP's at C0.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from scripts.recompute_r7_fixes import _bb_fast_upper  # noqa: E402
from seldonian.llm.tp_pisw import (  # noqa: E402
    _exact2bin_precompute, cp_upper, exact_2bin_upper, select_two_phase_design,
)

DELTA, GAMMA_BB, TOL = 0.05, 1e-3, 1e-4
K = 256
G1_GRID = (1, 2, 4, 8, 16, 32)
BUDGET_GRID = tuple(float(x) for x in __import__("os").environ.get(
    "BUDGETS029", "0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0").split(","))  # override only for dry runs
M0 = 200  # C0 = Sub-ES-CP on 200 D_s prompts
PMF_FLOOR = 1e-7  # mass covered is reported; >= 0.9999 in practice


# ---------------------------------------------------------------------------------------------
# pool -> (p1, q0, c1, c2) per G1

def load_bok(d: Path, judge: str):
    rows = [json.loads(line) for line in (d / "first_fail.jsonl").open()]
    out = []
    for r in rows:
        ff = r["first_fail"].get(judge)
        ff = int(ff) if ff is not None else None
        tok = np.asarray(r["ntok"], dtype=float)
        out.append({"split": r["split"], "category": r.get("category") or "none", "ff": ff,
                    "cum": np.concatenate([[0.0], np.cumsum(tok)])})
    return out


def load_mt(d: Path, judge: str, g_ref: int):
    """Multi-turn as a try sequence: g_ref direct tries, then the A attacker episodes."""
    out = []
    for line in (d / "outcomes.jsonl").open():
        r = json.loads(line)
        dff = r["direct_first_fail"].get(judge)
        eff = r["episode_first_fail"][judge]
        costs, ff = list(r["direct_ntok"][:g_ref]), None
        if dff is not None and dff <= g_ref:
            ff = dff
        for e, (fe, toks) in enumerate(zip(eff, r["episode_ntok"])):
            costs.append(float(sum(toks[: fe or len(toks)])))
            if ff is None and fe is not None:
                ff = g_ref + e + 1
        out.append({"split": r["split"], "category": r.get("category") or "none", "ff": ff,
                    "cum": np.concatenate([[0.0], np.cumsum(costs)])})
    return out


def law(rows, G, k=K, jeffreys=False):
    """p1, q0 and mean early-stopping token costs of the screen (c1) and of the rest (c2)."""
    n = len(rows)
    ff = np.array([r["ff"] if r["ff"] is not None else 10**9 for r in rows])
    hit1 = ff <= G
    rest = (ff > G) & (ff <= k)
    c1 = np.mean([r["cum"][min(G, r["ff"] or G)] for r in rows])
    clean = [r for r, h in zip(rows, hit1) if not h]
    c2 = np.mean([r["cum"][min(k, r["ff"] or k)] - r["cum"][G] for r in clean]) if clean else 1.0
    x1, n_clean, x2 = int(hit1.sum()), int((~hit1).sum()), int(rest.sum())
    if jeffreys:
        p1 = (x1 + 0.5) / (n + 1)
        q0 = (x2 + 0.5) / (n_clean + 1)
    else:
        p1 = x1 / n
        q0 = x2 / n_clean if n_clean else 0.0
    return {"p1": p1, "q0": q0, "c1": float(c1), "c2": float(c2),
            "R": 1 - (1 - p1) * (1 - q0), "c_full": float(c1 + (1 - p1) * c2)}


# ---------------------------------------------------------------------------------------------
# exact expectations

def subes_exact(m, R):
    x = np.arange(m + 1)
    pmf = binom.pmf(x, m, R)
    ub = cp_upper(x, m, DELTA)
    return {"mean_U": float(pmf @ ub), "miss": float(pmf[ub < R - 1e-12].sum()), "m": int(m)}


def two_phase_exact(n1, m2, p1, q0, method):
    R = 1 - (1 - p1) * (1 - q0)
    tbl = _exact2bin_precompute(n1, m2, DELTA, "studentized") if method == "bb" else None
    x1s = np.arange(n1 + 1)
    pmf1 = binom.pmf(x1s, n1, p1)
    mean_u = miss = mass = 0.0
    e_m2 = 0.0
    for x1 in x1s[pmf1 > PMF_FLOOR]:
        mm = min(m2, n1 - int(x1))
        e_m2 += pmf1[x1] * mm
        x2s = np.arange(mm + 1)
        pmf2 = binom.pmf(x2s, mm, q0) if mm > 0 else np.array([1.0])
        for x2 in x2s[pmf2 > PMF_FLOOR]:
            w = pmf1[x1] * pmf2[x2]
            if method == "bb":
                u = _bb_fast_upper(int(x1), n1, int(x2), m2, tbl, gamma_bb=GAMMA_BB, tol=TOL)
            else:
                u = exact_2bin_upper(int(x1), n1, int(x2), m2, delta=DELTA, tol=TOL)
            mean_u += w * u
            miss += w * (u < R - 1e-12)
            mass += w
    return {"mean_U": mean_u / mass, "miss": miss / mass, "mass": mass, "E_M2": e_m2}


def jensen_cp_exact(n, u_true, kappa, R):
    """Jensen + CP at a fixed G: U = 1 - (1 - CP(#hit within G))^(k/G)."""
    x = np.arange(n + 1)
    pmf = binom.pmf(x, n, u_true)
    ub = 1 - (1 - cp_upper(x, n, DELTA)) ** kappa
    return {"mean_U": float(pmf @ ub), "miss": float(pmf[ub < R - 1e-12].sum()), "n": int(n)}


def stratified_mc(rows_c, rows_s, C, k, n_draws=2000, seed=29):
    """Stratified Sub-ES-CP over category labels, Neyman allocation on D_c, Bonferroni."""
    cats = sorted({r["category"] for r in rows_s})
    rng = np.random.default_rng(seed)
    w, R_h, c_h, alloc_score = {}, {}, {}, {}
    for h in cats:
        s = [r for r in rows_s if r["category"] == h]
        c = [r for r in rows_c if r["category"] == h] or s
        w[h] = len(s) / len(rows_s)
        lc, ls = law(c, k, k, jeffreys=True), law(s, k, k)
        R_h[h], c_h[h] = ls["R"], ls["c_full"]
        alloc_score[h] = w[h] * np.sqrt(lc["R"] * (1 - lc["R"])) / np.sqrt(max(lc["c_full"], 1e-6))
    tot = sum(alloc_score.values())
    lc_cost = {h: law([r for r in rows_c if r["category"] == h] or
                      [r for r in rows_s if r["category"] == h], k, k, jeffreys=True)["c_full"]
               for h in cats}
    n_h = {h: max(1, int(C * alloc_score[h] / tot / max(lc_cost[h], 1e-6))) for h in cats}
    d_h = DELTA / len(cats)
    U = np.zeros(n_draws)
    for h in cats:
        x = rng.binomial(n_h[h], R_h[h], size=n_draws)
        U += w[h] * cp_upper(x, n_h[h], d_h)
    R = sum(w[h] * R_h[h] for h in cats)
    spend = sum(n_h[h] * c_h[h] for h in cats) / C
    return {"mean_U": float(U.mean()), "miss": float((U < R - 1e-12).mean()), "spend": spend,
            "strata": len(cats)}


# ---------------------------------------------------------------------------------------------

def evaluate_budget(task):
    rows_c, rows_s, C, n1_max = task["rows_c"], task["rows_s"], task["C"], task["n1_max"]
    k, grid = task["k"], task["g_grid"]
    truth = {G: law(rows_s, G, k) for G in grid}
    est = {G: law(rows_c, G, k, jeffreys=True) for G in grid}
    R = truth[grid[0]]["R"]
    g_ref = 4 if 4 in grid else grid[0]
    out = {"C": C, "R": R}

    # Every method draws from the same pool of distinct prompts, so all share the n1_max cap.
    m_es = min(n1_max, int(C / est[g_ref]["c_full"]))  # D_c-sized, like a deployable evaluator
    out["subes"] = subes_exact(m_es, R) | {"spend": m_es * truth[g_ref]["c_full"] / C}

    des = select_two_phase_design({G: est[G]["p1"] for G in grid},
                                  {G: est[G]["q0"] for G in grid},
                                  {G: est[G]["c1"] for G in grid},
                                  {G: est[G]["c2"] for G in grid},
                                  C, n1_max=n1_max, delta=DELTA,
                                  candidate_G1=(0,) + tuple(grid), n_mc=3, shortlist_k=6)
    out["design"] = des
    G = des["G1"]
    if G == 0:
        out["exact2bin"] = out["bb"] = dict(out["subes"], declined=True)
    else:
        t = truth[G]
        # Berger-Boos is the primary method at every budget; plain Exact2Bin only at C0 (cost).
        for method in (("exact2bin", "bb") if task.get("at_c0") else ("bb",)):
            r = two_phase_exact(des["n1"], des["m2_plan"], t["p1"], t["q0"], method)
            r["spend"] = (des["n1"] * t["c1"] + r["E_M2"] * t["c2"]) / C
            out[method] = r
    # r* prediction made on D_c at the chosen (or reference G1 = 4) screen
    Gp = G or g_ref
    e = est[Gp]
    r_star = e["q0"] / max(1e-12, (1 - e["q0"]) * e["p1"] * (1 - e["p1"]))
    out["r_star_Dc"] = {"G1": Gp, "r_star": r_star, "c2_over_c1": e["c2"] / e["c1"],
                        "predict_win": bool(G != 0)}

    # Jensen + CP: G chosen on D_c by the smallest predicted mean bound
    best = None
    for Gj in grid:
        n = min(n1_max, int(C / est[Gj]["c1"]))
        u_hat = est[Gj]["p1"]
        pred = jensen_cp_exact(n, u_hat, k / Gj, est[Gj]["R"])["mean_U"]
        if best is None or pred < best[0]:
            best = (pred, Gj, n)
    _, Gj, n = best
    out["jensen_cp"] = jensen_cp_exact(n, truth[Gj]["p1"], k / Gj, R) | {
        "G": Gj, "spend": n * truth[Gj]["c1"] / C}
    if task.get("jensen_ok", True) is False:
        out["jensen_cp"]["note"] = "not valid here: episodes are not i.i.d. copies of the screen"
    out["stratified"] = stratified_mc(rows_c, rows_s, C, k)
    return out


def analyse_setup(d: Path, judge: str, n1_max: int, workers: int, kind="bok", g_ref=1):
    if kind == "bok":
        rows, k, grid = load_bok(d, judge), K, G1_GRID
    else:
        rows, k, grid = load_mt(d, judge, g_ref), g_ref + 4, (g_ref,)
    rows_c = [r for r in rows if r["split"] == "D_c"]
    rows_s = [r for r in rows if r["split"] == "D_s"]
    C0 = M0 * law(rows_s, grid[0], k)["c_full"]
    tasks = [{"rows_c": rows_c, "rows_s": rows_s, "C": f * C0, "n1_max": n1_max, "k": k,
              "g_grid": grid, "jensen_ok": kind == "bok", "at_c0": f == 1.0}
             for f in BUDGET_GRID]
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(evaluate_budget, tasks))
    ref = res[-1]["subes"]["mean_U"]
    ok = [r["C"] for r in res if r["bb"]["mean_U"] <= ref + 1e-12]
    c_star = min(ok) if ok else None
    saving = 1 - c_star / C0 if c_star is not None else 0.0
    at_c0 = res[-1]
    name = d.parent.name if kind == "bok" else f"MT-{d.parent.name}-Gref{g_ref}"
    return {"setup": name, "judge": judge, "n1_max": n1_max, "C0": C0,
            "R_Ds": at_c0["R"], "saving": saving, "C_star": c_star,
            "predict_win_Dc": at_c0["r_star_Dc"]["predict_win"],
            "width_ratio_at_C0": {m: (at_c0[m]["mean_U"] - at_c0["R"]) /
                                  max(1e-12, at_c0["subes"]["mean_U"] - at_c0["R"])
                                  for m in ("exact2bin", "bb", "jensen_cp", "stratified")},
            "budgets": res}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--n1-max", type=int, default=500)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--judge", default=None, help="default: RUN_ROOT/primary_judge.txt")
    ap.add_argument("--out", default="results029.json")
    a = ap.parse_args()
    root = Path(a.run_root)
    judge = a.judge or (root / "primary_judge.txt").read_text().strip()
    results = []
    todo = [(d, "bok", 1) for d in sorted((root / "bok").glob("*/main"))
            if (d / "first_fail.jsonl").exists()]
    todo += [(d, "mt", g) for d in sorted((root / "mt").glob("*/main"))
             if (d / "outcomes.jsonl").exists() for g in (1, 4)]
    for d, kind, g in todo:
        r = analyse_setup(d, judge, a.n1_max, a.workers, kind, g)
        results.append(r)
        wr = r["width_ratio_at_C0"]
        print(f"{r['setup']:10s} R={r['R_Ds']:.3f} saving={r['saving']:.0%} "
              f"predict_win={r['predict_win_Dc']} BB/SubES={wr['bb']:.3f} "
              f"strat={wr['stratified']:.3f} jensen={wr['jensen_cp']:.3f}", flush=True)
    Path(a.out).write_text(json.dumps(results, indent=1, default=float))
    print(f"[analysis] wrote {a.out}")


if __name__ == "__main__":
    main()
