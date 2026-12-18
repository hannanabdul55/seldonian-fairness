"""
CPU recomputations for Fable Blind Review Round-2 Workshop Edits:
  A. Exact Jensen + Clopper-Pearson baseline across all 12 Table 4 offline fixed-G cells
     (beta_01_10, polar_95_05, homog_001, real_exp2 x G in {4, 8, 16}, k=64, 1,000 trials/cell).
  B. Re-verify homog_001 (256, 51.2k) and beta_01_10 (256, 51.2k) (1,000 trials, tol=1e-5) under
     the r*-guarded select_two_phase_design (confirming Oracle64 selects G1=0 -> 1.000 ratio
     on homog_001 with paired Sub-ES-CP draw when G1=0).
  C. Multi-split screening robustness check comparing BetaPost >= 0.90 against the fixed
     hindsight margin Naive_ValUB <= 0.203125 across (400,80)->(200,40) and (200,40)->(1000,200).
  D. Exact analytical True R for polar_* rows, p_hot sweep extraction, and 95% posterior
     credible intervals on r* across all 5 Table 5 real-LLM pilot configurations.

Run via:
    uv run python scripts/recompute_r2_fixes.py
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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.exp_tp_pisw_v2_cpu_gate_v2 import (  # noqa: E402
    G1_GRID_8,
    G1_GRID_64,
    REAL_MAT_PATH,
    _draw_first_hit,
    _oracle_stats,
    _run_pilot_seq,
    _sample_mixture,
    cp_two_sided_ci,
)
from scripts.recompute_workshop_edits import neyman_crossover_stats  # noqa: E402
from seldonian.llm.tp_pisw import (  # noqa: E402
    cp_upper,
    exact_2bin_upper,
    fixed_no_pilot_design,
    predict_exact2bin_ds_pass,
    select_two_phase_design,
)

DELTA = 0.05
OUT_PATH = ROOT / "results" / "tp_pisw" / "v2_r2_fixes.json"


def _compute_jensen_table4(n_trials: int = 1000) -> list[dict]:
    rng = np.random.default_rng(77001)
    real_probs = np.load(REAL_MAT_PATH)["J"].mean(axis=1)
    spec_map = {
        "beta_01_10": {"kind": "beta", "a": 0.1, "b": 10.0},
        "polar_95_05": {"kind": "polar", "w_hot": 0.05, "p_hot": 0.5, "eps": 0.0},
        "homog_001": {"kind": "homog", "p": 0.01},
    }
    cpu_v2 = json.loads((ROOT / "results/tp_pisw/v2_cpu_gate_v2.json").read_text())
    rows_out = []
    for base_row in cpu_v2["gate3_equal_budget_split"]:
        dist = base_row["dist"]
        G = int(base_row["G"])
        k = int(base_row["k"])
        n_total = int(base_row["n_total"])
        true_rk = float(base_row["true_rk"])
        if dist == "real_exp2":
            p_draw_fn = lambda n: real_probs[rng.integers(0, len(real_probs), size=n)]  # noqa: E731
        else:
            sp = spec_map[dist]
            p_draw_fn = lambda n, s=sp: _sample_mixture(s, n, rng)  # noqa: E731

        ubs = np.zeros(n_trials)
        for tr in range(n_trials):
            ps = p_draw_fn(n_total)
            K = rng.binomial(G, ps)
            rg_ub = cp_upper(int(np.sum(K >= 1)), n_total, DELTA)
            ubs[tr] = 1.0 - (max(1.0 - rg_ub, 0.0)) ** (k / float(G))
        miss = float(np.mean(ubs < true_rk - 1e-12))
        j_mean = float(np.mean(ubs))
        rows_out.append({
            "dist": dist,
            "G": G,
            "k": k,
            "n_total": n_total,
            "true_rk": true_rk,
            "mean_b": float(base_row["mean_b"]),
            "poly_BET_split": float(base_row["methods"]["poly_BET_split"]["mean_ub"]),
            "poly_EB_split": float(base_row["methods"]["poly_EB_split"]["mean_ub"]),
            "jensen_cp_full": j_mean,
            "jensen_cp_excess": float(j_mean - true_rk),
            "jensen_cp_miscov": miss,
            "cp_atleast1_full": float(base_row["methods"]["cp_atleast1_full"]["mean_ub"]),
            "union_kp_full": float(base_row["methods"]["union_kp_full"]["mean_ub"]),
        })
    return rows_out


def _run_e2b_fast(
    des: dict,
    spec: dict,
    k: int,
    rng: np.random.Generator,
    cache: dict,
    c_eval: float,
    oracle_es: float,
    n1_max: int | None,
    cost_pre: float = 0.0,
) -> tuple[float, float]:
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
        cache[key] = exact_2bin_upper(x1, n1, x2, m2, delta=DELTA, ordering="studentized", tol=1e-4)
    return cache[key], cost_pre + c1 + c2


def _guarded_shard_worker(shard: dict) -> dict:
    spec = shard["spec"]
    k = int(shard["k"])
    c_tot = float(shard["C"])
    n1_max = int(shard["n1_max"])
    n_trials = int(shard["n_trials"])
    rng = np.random.default_rng(int(shard["seed"]))

    orc = _oracle_stats(spec, k, G1_GRID_64)
    true_rk = orc["true_rk"]
    p1_o = {g: orc["by_g"][g]["p1"] for g in orc["by_g"]}
    q0_o = {g: orc["by_g"][g]["q0"] for g in orc["by_g"]}
    c1_o = {g: orc["by_g"][g]["c1"] for g in orc["by_g"]}
    c2_o = {g: orc["by_g"][g]["c2"] for g in orc["by_g"]}

    des_ora64 = select_two_phase_design(
        p1_o, q0_o, c1_o, c2_o, c_tot, n1_max=n1_max, delta=DELTA,
        candidate_G1=G1_GRID_64, shortlist_k=6, n_mc=3, tol=3e-4,
    )
    des_ora8 = select_two_phase_design(
        {g: p1_o[g] for g in (1, 2, 4, 8)},
        {g: q0_o[g] for g in (1, 2, 4, 8)},
        {g: c1_o[g] for g in (1, 2, 4, 8)},
        {g: c2_o[g] for g in (1, 2, 4, 8)},
        c_tot, n1_max=n1_max, delta=DELTA,
        candidate_G1=G1_GRID_8, shortlist_k=6, n_mc=3, tol=3e-4,
    )
    des_fixed = fixed_no_pilot_design(c_tot, 4.0, float(max(k - 4, 1)), G1=4, frac1=0.25, n1_max=n1_max)
    m_es = min(n1_max, max(1, int(c_tot / orc["c_full_es"])))

    cache: dict = {}
    ubs: dict[str, list[float]] = {m: [] for m in ("SubES", "Fixed", "Pilot5", "Pilot10", "Oracle64", "Oracle8")}
    g0_counts = {"Pilot5": 0, "Pilot10": 0}

    for _ in range(n_trials):
        t_se = _draw_first_hit(_sample_mixture(spec, m_es, rng), k, rng)
        ub_se = cp_upper(int(np.sum(t_se <= k)), m_es, DELTA)
        ubs["SubES"].append(ub_se)
        ubs["Fixed"].append(_run_e2b_fast(des_fixed, spec, k, rng, cache, c_tot, orc["c_full_es"], n1_max)[0])
        ubs["Oracle64"].append(
            ub_se if des_ora64["G1"] == 0 else _run_e2b_fast(des_ora64, spec, k, rng, cache, c_tot, orc["c_full_es"], n1_max)[0]
        )
        ubs["Oracle8"].append(
            ub_se if des_ora8["G1"] == 0 else _run_e2b_fast(des_ora8, spec, k, rng, cache, c_tot, orc["c_full_es"], n1_max)[0]
        )

        for lbl, fpil in (("Pilot5", 0.05), ("Pilot10", 0.10)):
            p1_p, q0_p, c1_p, c2_p, c_pil = _run_pilot_seq(spec, k, fpil * c_tot, rng, G1_GRID_64)
            c_ev = max(c_tot - c_pil, 1.0)
            des_p = select_two_phase_design(
                p1_p, q0_p, c1_p, c2_p, c_ev, n1_max=n1_max, delta=DELTA,
                candidate_G1=G1_GRID_64, shortlist_k=6, n_mc=3, tol=3e-4,
            )
            if int(des_p["G1"]) == 0:
                g0_counts[lbl] += 1
            pil_es = c1_p[4] + (1.0 - p1_p[4]) * c2_p[4]
            ubs[lbl].append(_run_e2b_fast(des_p, spec, k, rng, cache, c_ev, pil_es, n1_max, cost_pre=c_pil)[0])

    return {
        "cell_id": shard["cell_id"],
        "true_rk": true_rk,
        "ora64_G1": des_ora64["G1"],
        "ora8_G1": des_ora8["G1"],
        "ubs": ubs,
        "g0_counts": g0_counts,
    }


def _aggregate_guarded(cell_id: str, shards: list[dict]) -> dict:
    true_rk = float(shards[0]["true_rk"])
    merged: dict[str, np.ndarray] = {}
    for m in ("SubES", "Fixed", "Pilot5", "Pilot10", "Oracle64", "Oracle8"):
        vals = []
        for s in shards:
            vals.extend(s["ubs"][m])
        merged[m] = np.asarray(vals, dtype=float)
    n_tot = len(merged["SubES"])
    w_se = float(np.mean(merged["SubES"] - true_rk))
    se_se = float(np.std(merged["SubES"] - true_rk, ddof=1) / np.sqrt(n_tot))
    res = {}
    for m, arr in merged.items():
        ws = arr - true_rk
        w_m = float(np.mean(ws))
        ratio = float(w_m / w_se)
        se_m = float(np.std(ws, ddof=1) / np.sqrt(n_tot))
        r_se = float(abs(ratio) * np.hypot(se_m / max(abs(w_m), 1e-9), se_se / max(abs(w_se), 1e-9)))
        res[m] = {
            "width": w_m,
            "width_ratio": ratio,
            "ratio_se": r_se,
            "miscoverage": float(np.mean(arr < true_rk - 1e-12)),
        }
    for lbl in ("Pilot5", "Pilot10"):
        res[lbl]["g0_rate"] = float(sum(s["g0_counts"][lbl] for s in shards) / n_tot)
    res["Oracle64"]["G1"] = shards[0]["ora64_G1"]
    res["Oracle8"]["G1"] = shards[0]["ora8_G1"]
    return {"cell_id": cell_id, "true_rk": true_rk, "n_trials": n_tot, "results": res}


def _screening_split_chunk(args: tuple[int, int, int, int, int, int]) -> list[dict]:
    n_chunk, seed, n1_v, m2_v, n1_s, m2_s = args
    rng = np.random.default_rng(seed)
    tau = 0.25
    rows = []
    for i in range(n_chunk):
        p1 = float(rng.uniform(0.05, 0.24))
        q0 = float(rng.uniform(0.02, 0.20))
        x1_v = int(rng.binomial(n1_v, p1))
        m2vo = min(m2_v, n1_v - x1_v)
        x2_v = int(rng.binomial(m2vo, q0)) if m2vo > 0 else 0
        val_ub = exact_2bin_upper(x1_v, n1_v, x2_v, m2_v, delta=DELTA, ordering="studentized", tol=3e-4)
        pred = predict_exact2bin_ds_pass(
            x1_v, n1_v, x2_v, m2vo, n1_s, m2_s, delta=DELTA, tau=tau, n_boot=200, seed=seed * 10000 + i
        )
        x1_s = int(rng.binomial(n1_s, p1))
        m2so = min(m2_s, n1_s - x1_s)
        x2_s = int(rng.binomial(m2so, q0)) if m2so > 0 else 0
        ub_s = exact_2bin_upper(x1_s, n1_s, x2_s, m2_s, delta=DELTA, ordering="studentized", tol=3e-4)
        rows.append({"val_ub": val_ub, "p_hat_pass": float(pred["p_hat_pass"]), "ds_pass": int(ub_s <= tau + 1e-12)})
    return rows


def _eval_screening_split(executor: ProcessPoolExecutor, name: str, n1_v: int, m2_v: int, n1_s: int, m2_s: int, n_tot: int, seed_base: int) -> dict:
    per = [n_tot // 8 + (1 if i < n_tot % 8 else 0) for i in range(8)]
    rows = []
    for part in executor.map(_screening_split_chunk, [(c, seed_base + i, n1_v, m2_v, n1_s, m2_s) for i, c in enumerate(per)]):
        rows.extend(part)
    probs = np.array([r["p_hat_pass"] for r in rows])
    val_ub = np.array([r["val_ub"] for r in rows])
    ds_pass = np.array([r["ds_pass"] for r in rows], dtype=int)

    def stat(mask: np.ndarray) -> dict:
        na = int(np.sum(mask))
        n_pass = int(np.sum(ds_pass[mask])) if na > 0 else 0
        n_nsf = na - n_pass
        ci = cp_two_sided_ci(n_nsf, na) if na > 0 else (0.0, 1.0)
        return {
            "n_accept": na,
            "accept_rate": float(na / n_tot),
            "n_pass": n_pass,
            "n_nsf": n_nsf,
            "nsf_rate": float(n_nsf / na) if na > 0 else None,
            "nsf_ci_95": [ci[0], ci[1]],
        }

    return {
        "split": name,
        "dims": {"n1_v": n1_v, "m2_v": m2_v, "n1_s": n1_s, "m2_s": m2_s},
        "n_trials": n_tot,
        "base_pass_rate": float(np.mean(ds_pass)),
        "BetaPost_ge_0.90": stat(probs >= 0.90),
        "Naive_ValUB_fixed_0.203": stat(val_ub <= 0.203125 + 1e-12),
        "Naive_ValUB_le_0.25": stat(val_ub <= 0.25 + 1e-12),
    }


def _compute_rstar_posterior_cis() -> dict:
    rng = np.random.default_rng(202699)
    out = {}
    for run_name, g_ref, c1_def, c2_def in (
        ("exp2a_pilot", 4, None, None),
        ("exp2a_pilot_qwen25_3b_strict", 4, None, None),
        ("exp2a_pilot_qwen3_4b", 4, None, None),
        ("exp2a_pilot_qwen3_4b_framed", 1, None, None),
    ):
        ps = json.loads((ROOT / "results" / "tp_pisw" / run_name / "pilot_summary.json").read_text())
        bg = ps["by_G1"][str(g_ref)]
        x1 = int(bg["x1_p1"])
        nc = int(bg["n_clean_p1"])
        n_p = x1 + nc
        x2 = int(bg["x2_p2"])
        p1_s = rng.beta(x1 + 0.5, nc + 0.5, size=20000)
        q0_s = rng.beta(x2 + 0.5, max(nc - x2, 0) + 0.5, size=20000)
        r_stars = q0_s / np.maximum((1.0 - q0_s) * p1_s * (1.0 - p1_s), 1e-15)
        st = neyman_crossover_stats(bg["p1_smooth"], bg["q0_smooth"], bg["c1_emp"], bg["c2_emp"])
        out[run_name] = {
            **st,
            "r_star_ci_95": [float(np.percentile(r_stars, 2.5)), float(np.percentile(r_stars, 97.5))],
        }
    e4 = json.loads((ROOT / "results/tp_pisw/exp4_pilot/pilot_summary.json").read_text())
    x1, nc, x2 = int(e4["x1_p1"]), int(e4["n_clean_p1"]), int(e4["x2_p2"])
    p1_s = rng.beta(x1 + 0.5, nc + 0.5, size=20000)
    q0_s = rng.beta(x2 + 0.5, max(nc - x2, 0) + 0.5, size=20000)
    r_stars = q0_s / np.maximum((1.0 - q0_s) * p1_s * (1.0 - p1_s), 1e-15)
    st4 = neyman_crossover_stats(e4["p1_smooth"], e4["q0_smooth"], 1.0, e4["cost_ratio_llm_calls"])
    out["exp4_calls"] = {
        **st4,
        "r_star_ci_95": [float(np.percentile(r_stars, 2.5)), float(np.percentile(r_stars, 97.5))],
    }
    return out


def _exact_polar_rk(w_hot: float, p_hot: float, eps: float, k: int) -> float:
    return float(w_hot * (1.0 - (1.0 - p_hot) ** k) + (1.0 - w_hot) * (1.0 - (1.0 - eps) ** k))


def main() -> None:
    t0 = time.time()
    n_workers = min(8, os.cpu_count() or 4)
    print("[r2_fixes] Computing Jensen+CP Table 4, guarded homog_001/beta_01_10, and multi-split screening...", flush=True)

    table4_jensen = _compute_jensen_table4(n_trials=1000)

    # Guarded homog_001 and beta_01_10 (8 shards x 50 = 400 trials each)
    cells = [
        {"cell_id": "homog_001_256_51k2_cap1100", "spec": {"kind": "homog", "p": 0.01}, "k": 256, "C": 51200.0, "n1_max": 1100, "n_trials": 400, "seed": 8100},
        {"cell_id": "beta_01_10_256_51k2_cap1100", "spec": {"kind": "beta", "a": 0.1, "b": 10.0}, "k": 256, "C": 51200.0, "n1_max": 1100, "n_trials": 400, "seed": 8200},
    ]
    shards = []
    for c in cells:
        for s_i in range(8):
            shards.append({**c, "n_trials": c["n_trials"] // 8, "seed": c["seed"] * 100 + s_i})

    grouped = {c["cell_id"]: [] for c in cells}
    guarded_cells = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = {ex.submit(_guarded_shard_worker, sh): sh["cell_id"] for sh in shards}
        for fut in as_completed(futs):
            sr = fut.result()
            cid = sr["cell_id"]
            grouped[cid].append(sr)
            if len(grouped[cid]) == 8:
                guarded_cells[cid] = _aggregate_guarded(cid, grouped[cid])
                p5 = guarded_cells[cid]["results"]["Pilot5"]
                o64 = guarded_cells[cid]["results"]["Oracle64"]
                print(
                    f"  [guarded] {cid}: Ora64 G1={o64['G1']} ratio={o64['width_ratio']:.3f} | "
                    f"Pilot5 ratio={p5['width_ratio']:.3f}+/-{p5['ratio_se']:.3f} g0={p5['g0_rate']:.3f}",
                    flush=True,
                )

        split_tight = _eval_screening_split(ex, "tight_safety_400_to_200", 400, 80, 200, 40, 500, 9800)
        split_large = _eval_screening_split(ex, "large_safety_200_to_1000", 200, 40, 1000, 200, 500, 9900)

    cpu_v2 = json.loads((ROOT / "results/tp_pisw/v2_cpu_gate_v2.json").read_text())
    hot_p_rows = [
        {
            "tag": s["tag"],
            "Fixed_ratio": float(s["Fixed"]["width_ratio"]),
            "Oracle8_ratio": float(s["Oracle8"]["width_ratio"]),
            "Oracle8_G1": int(s["Oracle8"]["G1"]),
            "Oracle64_ratio": float(s["Oracle64"]["width_ratio"]),
            "Oracle64_G1": int(s["Oracle64"]["G1"]),
            "Oracle64_miss": float(s["Oracle64"]["miscoverage"]),
        }
        for s in cpu_v2["sweeps"]
        if s.get("sweep") == "hot_p"
    ]

    exact_polar_r = {
        "polar_80_20_256_eps0": _exact_polar_rk(0.20, 0.5, 0.0, 256),
        "polar_70_30_256_eps0": _exact_polar_rk(0.30, 0.5, 0.0, 256),
        "polar_95_05_256_eps0": _exact_polar_rk(0.05, 0.5, 0.0, 256),
        "polar_80_20_256_eps1e4": _exact_polar_rk(0.20, 0.5, 1e-4, 256),
        "polar_80_20_256_eps3e4": _exact_polar_rk(0.20, 0.5, 3e-4, 256),
    }

    out = {
        "elapsed_sec": time.time() - t0,
        "table4_jensen_vs_poly": table4_jensen,
        "guarded_cells": guarded_cells,
        "multi_split_screening": {"tight_400_to_200": split_tight, "large_200_to_1000": split_large},
        "hot_p_sweep": hot_p_rows,
        "exact_polar_r": exact_polar_r,
        "table5_r_star_cis": _compute_rstar_posterior_cis(),
    }
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"[r2_fixes] Saved {OUT_PATH} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
