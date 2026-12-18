"""
High-precision Stage B + Tuned CPU Pilot Selector recomputation addressing Fable Final Review (§6.4):
  Part A: Vectorized 500 draws x 5 seeds (= 2,500 draws/cell) at tol=1e-5, parallelized across
          8 CPU workers over deduplicated unique (x1, n1, x2, m2) tuples. Saves/reuses
          v2_presubmission_part_a.json. Reports 5-seed mean +/- sd/se, per-draw median,
          P(ratio <= 0.80), exact realized zero-count comparison for framed Qwen3-4B, clean
          counterfactual abstention fields for Exp 4, and first-class Judge False-Positive Rates
          with exact 95% Clopper-Pearson CIs.
  Part B: Sharded across 28 workers (4 seed shards/cell) for the 4 Gate-2 2,000-trial decision
          cells (p_hot=0.5, eps=0.0) and 3 polar_80_20 background-flag eps cells (1,000 trials),
          using the deduplicated, tuned pilot selector (shortlist_k=6, n_mc=3, selector tol=3e-4,
          evaluated UB tol=1e-5), plus per-trial median and P(ratio <= 0.80).

Run via:
    uv run python scripts/recompute_fable_presubmission.py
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
from scipy.stats import beta as sp_beta  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.exp_tp_pisw_v2_cpu_gate_v2 import (  # noqa: E402
    G1_GRID_8,
    G1_GRID_64,
    _draw_first_hit,
    _oracle_stats,
    _run_e2b,
    _run_pilot_seq,
    _sample_mixture,
    cp_two_sided_ci,
)
from seldonian.llm.tp_pisw import (  # noqa: E402
    cp_upper,
    exact_2bin_upper,
    fixed_no_pilot_design,
    select_two_phase_design,
)

DELTA = 0.05
CANDIDATE_G1 = (1, 2, 4, 8, 16, 32, 64)
PART_A_CACHE_PATH = ROOT / "results" / "tp_pisw" / "v2_presubmission_part_a.json"
OUT_PATH = ROOT / "results" / "tp_pisw" / "v2_presubmission_recompute.json"


def cp_one_sided_lower(k_succ: int, n: int, alpha: float = 0.05) -> float:
    if n <= 0 or k_succ <= 0:
        return 0.0
    return float(sp_beta.ppf(alpha, k_succ, n - k_succ + 1))


def cp_one_sided_upper(k_succ: int, n: int, alpha: float = 0.05) -> float:
    if n <= 0 or k_succ >= n:
        return 1.0
    return float(sp_beta.ppf(1.0 - alpha, k_succ + 1, n - k_succ))


def _eval_unique_chunk(keys_chunk: list[tuple[int, int, int, int, float]]) -> dict[tuple[int, int, int, int, float], float]:
    out: dict[tuple[int, int, int, int, float], float] = {}
    for x1_s, n1_cf, x2_s, m2_cf, tol in keys_chunk:
        out[(x1_s, n1_cf, x2_s, m2_cf, tol)] = exact_2bin_upper(
            x1_s, n1_cf, x2_s, m2_cf, delta=DELTA, ordering="studentized", tol=tol
        )
    return out


def _draw_posterior_batch(
    x1_o: int,
    nc_o: int,
    x2_o: int,
    n1_cf: int,
    m2_cf: int,
    m_es: int,
    n_draws: int = 500,
    seed_start: int = 202601,
    n_seeds: int = 5,
    tol: float = 1e-5,
) -> dict:
    seeds_data = []
    uniq_keys: set[tuple[int, int, int, int, float]] = set()
    for s_idx in range(n_seeds):
        rng = np.random.default_rng(seed_start + s_idx)
        p1_draws = rng.beta(x1_o + 0.5, nc_o + 0.5, size=n_draws)
        q0_draws = rng.beta(x2_o + 0.5, max(nc_o - x2_o, 0) + 0.5, size=n_draws)
        rks = 1.0 - (1.0 - p1_draws) * (1.0 - q0_draws)
        x1_s = rng.binomial(n1_cf, p1_draws)
        m2_o = np.minimum(m2_cf, n1_cf - x1_s)
        x2_s = np.where(m2_o > 0, rng.binomial(np.maximum(m2_o, 0), q0_draws), 0)
        x_es = rng.binomial(m_es, rks)
        sub_ubs = cp_upper(x_es, m_es, DELTA)
        keys = [(int(a), n1_cf, int(b), m2_cf, tol) for a, b in zip(x1_s, x2_s)]
        uniq_keys.update(keys)
        seeds_data.append({"rks": rks, "keys": keys, "sub_ubs": sub_ubs})
    if x1_o == 0 and x2_o == 0:
        uniq_keys.add((0, n1_cf, 0, m2_cf, tol))
    return {"seeds_data": seeds_data, "uniq_keys": uniq_keys}


def _summarize_posterior_batch(
    batch: dict,
    ub_lookup: dict[tuple[int, int, int, int, float], float],
    n_draws: int,
    n_seeds: int,
    tol: float,
) -> dict:
    seed_ratios, seed_e2b, seed_sub = [], [], []
    all_per_draw = []
    for sd in batch["seeds_data"]:
        rks = sd["rks"]
        e2_ubs = np.array([ub_lookup[k] for k in sd["keys"]], dtype=float)
        we2 = np.maximum(e2_ubs - rks, 1e-12)
        wsu = np.maximum(sd["sub_ubs"] - rks, 1e-12)
        me2 = float(np.mean(we2))
        msu = float(np.mean(wsu))
        seed_e2b.append(me2)
        seed_sub.append(msu)
        seed_ratios.append(me2 / max(msu, 1e-12))
        all_per_draw.append(we2 / wsu)
    per_draw_arr = np.concatenate(all_per_draw)
    return {
        "n_draws_per_seed": n_draws,
        "n_seeds": n_seeds,
        "total_draws": n_draws * n_seeds,
        "tol": tol,
        "post_avg_Exact2Bin_width": float(np.mean(seed_e2b)),
        "post_avg_SubES_width": float(np.mean(seed_sub)),
        "ratio_of_means_mean": float(np.mean(seed_ratios)),
        "ratio_of_means_sd": float(np.std(seed_ratios, ddof=1)),
        "ratio_of_means_se": float(np.std(seed_ratios, ddof=1) / np.sqrt(len(seed_ratios))),
        "per_draw_ratio_median": float(np.median(per_draw_arr)),
        "prob_per_draw_ratio_le_080": float(np.mean(per_draw_arr <= 0.80)),
        "seed_ratios": [float(r) for r in seed_ratios],
    }


def _prepare_part_a_specs() -> tuple[dict, dict, set[tuple[int, int, int, int, float]]]:
    exp2a_meta = {}
    all_uniq_keys: set[tuple[int, int, int, int, float]] = set()
    n_draws, n_seeds, tol = 500, 5, 1e-5

    for run_dir_name in (
        "exp2a_pilot",
        "exp2a_pilot_qwen25_3b_strict",
        "exp2a_pilot_qwen3_4b",
        "exp2a_pilot_qwen3_4b_framed",
    ):
        run_dir = ROOT / "results" / "tp_pisw" / run_dir_name
        hits = json.loads((run_dir / "first_hits.json").read_text())
        orig_summary = json.loads((run_dir / "pilot_summary.json").read_text())
        k = 256
        n_p = len(hits)
        T_arr = np.array([h["first_hit_T"] for h in hits], dtype=int)
        c_es_emp = float(np.mean(np.minimum(T_arr, k)))

        p1_d, q0_d, c1_d, c2_d = {}, {}, {}, {}
        for g in CANDIDATE_G1:
            hit1 = T_arr <= g
            x1 = int(np.sum(hit1))
            nc = n_p - x1
            x2 = int(np.sum((~hit1) & (T_arr <= k)))
            p1_d[g] = (x1 + 0.5) / (n_p + 1.0)
            q0_d[g] = (x2 + 0.5) / (nc + 1.0)
            c1_d[g] = float(np.mean(np.minimum(T_arr, g)))
            c2_d[g] = float(np.mean(np.minimum(T_arr[~hit1], k) - g)) if nc > 0 else float(k - g)

        budgets = {}
        for c_tot in (51200.0, 60000.0):
            b_key = str(int(c_tot))
            m_es = min(1100, max(1, int(c_tot / max(c_es_emp, 1e-6))))
            des = select_two_phase_design(
                p1_d, q0_d, c1_d, c2_d, c_tot, n1_max=1100, delta=DELTA,
                candidate_G1=(0, *CANDIDATE_G1), shortlist_k=6, n_mc=3, tol=3e-4,
            )
            orig_g = int(orig_summary["budget_evals"][b_key]["eval_G1"])
            mode_specs = [("tuned_selector", int(des["G1"]), des)]
            if int(des["G1"]) != orig_g:
                mode_specs.append(("published_eval_G1", orig_g, None))
            elif int(des["G1"]) > 0 and orig_summary["budget_evals"][b_key]["n1"] != int(des["n1"]):
                mode_specs.append(("published_design", orig_g, {
                    "G1": orig_g,
                    "n1": int(orig_summary["budget_evals"][b_key]["n1"]),
                    "m2_plan": int(orig_summary["budget_evals"][b_key]["m2_plan"]),
                }))

            mode_batches = {}
            for mode_name, g_mode, d_obj in mode_specs:
                abstained = g_mode == 0
                g_cf = 4 if abstained else g_mode
                h1 = T_arr <= g_cf
                x1_o = int(np.sum(h1))
                nc_o = n_p - x1_o
                x2_o = int(np.sum((~h1) & (T_arr <= k)))
                if mode_name == "published_eval_G1":
                    d_single = select_two_phase_design(
                        {g_cf: p1_d[g_cf]}, {g_cf: q0_d[g_cf]}, {g_cf: c1_d[g_cf]}, {g_cf: c2_d[g_cf]},
                        c_tot, n1_max=1100, delta=DELTA, candidate_G1=(0, g_cf), shortlist_k=6, n_mc=3, tol=3e-4,
                    )
                    if d_single["G1"] > 0:
                        n1_cf = int(d_single["n1"])
                        m2_cf = int(d_single["m2_plan"])
                    else:
                        n1_cf = int(orig_summary["budget_evals"][b_key]["n1"])
                        m2_cf = int(orig_summary["budget_evals"][b_key]["m2_plan"])
                elif abstained or d_obj is None:
                    n1_cf = max(5, min(1100, int((0.25 * c_tot) / max(c1_d[g_cf], 1e-6))))
                    m2_cf = max(
                        10,
                        min(
                            int((c_tot - n1_cf * c1_d[g_cf]) / max(c2_d[g_cf], 1e-6)),
                            int(0.90 * n1_cf * (1.0 - p1_d[g_cf])),
                        ),
                    )
                else:
                    n1_cf = int(d_obj["n1"])
                    m2_cf = int(d_obj["m2_plan"])

                batch = _draw_posterior_batch(
                    x1_o, nc_o, x2_o, n1_cf, m2_cf, m_es, n_draws=n_draws, seed_start=202601, n_seeds=n_seeds, tol=tol
                )
                all_uniq_keys.update(batch["uniq_keys"])
                mode_batches[mode_name] = {
                    "selected_G1": g_mode,
                    "eval_G1": 0 if abstained else g_cf,
                    "abstained": abstained,
                    "n1_design": m_es if abstained else n1_cf,
                    "m2_plan_design": 0 if abstained else m2_cf,
                    "counterfactual_n1": n1_cf,
                    "counterfactual_m2_plan": m2_cf,
                    "m_es": m_es,
                    "x1_obs": x1_o,
                    "x2_obs": x2_o,
                    "nc_obs": nc_o,
                    "batch": batch,
                }
            budgets[b_key] = {
                "published_ratio": orig_summary["budget_evals"][b_key]["post_avg_width_ratio"],
                "published_eval_G1": orig_summary["budget_evals"][b_key]["eval_G1"],
                "modes": mode_batches,
            }
        exp2a_meta[run_dir_name] = {"empirical_Rk": orig_summary["empirical_Rk"], "budgets": budgets}

    # Exp 4 preparation
    e4_sum = json.loads((ROOT / "results/tp_pisw/exp4_pilot/pilot_summary.json").read_text())
    x1_4, nc_4, x2_4 = int(e4_sum["x1_p1"]), int(e4_sum["n_clean_p1"]), int(e4_sum["x2_p2"])
    p1_sm, q0_sm = float(e4_sum["p1_smooth"]), float(e4_sum["q0_smooth"])
    c1_s, c2_s = float(e4_sum["c1_gpu_sec"]), float(e4_sum["c2_gpu_sec"])
    e4_budgets = {}
    n1_cap = 1100
    for mult in (4000.0, 8000.0):
        c_tot = mult * c1_s
        des = select_two_phase_design(
            p1_sm, q0_sm, c1_s, c2_s, c_tot, n1_max=n1_cap, delta=DELTA, candidate_G1=(0, 1), n_mc=3, tol=3e-4
        )
        c_es = c1_s + (1.0 - p1_sm) * c2_s
        m_es = min(n1_cap, max(1, int(c_tot / max(c_es, 1e-6))))
        abstained = int(des["G1"]) == 0
        n1_cf = min(n1_cap, max(5, int((0.25 * c_tot) / max(c1_s, 1e-6)))) if abstained else int(des["n1"])
        m2_cf = max(10, int((c_tot - n1_cf * c1_s) / max(c2_s, 1e-6))) if abstained else int(des["m2_plan"])
        batch = _draw_posterior_batch(
            x1_4, nc_4, x2_4, n1_cf, m2_cf, m_es, n_draws=n_draws, seed_start=202604, n_seeds=n_seeds, tol=tol
        )
        all_uniq_keys.update(batch["uniq_keys"])
        e4_budgets[f"C{int(mult)}_cap{n1_cap}"] = {
            "selected_G1": des["G1"],
            "n1": m_es if abstained else n1_cf,
            "m2_plan": 0 if abstained else m2_cf,
            "m_es": m_es,
            "counterfactual_G1_1_n1": n1_cf,
            "counterfactual_G1_1_m2_plan": m2_cf,
            "batch": batch,
        }
    exp4_meta = {
        "x1_p1": x1_4,
        "x2_p2": x2_4,
        "nc": nc_4,
        "cost_ratio_llm_calls": e4_sum["cost_ratio_llm_calls"],
        "cost_ratio_gpu_sec": e4_sum["cost_ratio_gpu_sec"],
        "budgets": e4_budgets,
    }
    return exp2a_meta, exp4_meta, all_uniq_keys


def _compute_judge_fpr_metrics() -> dict:
    rows = []
    fh_25_std = json.loads((ROOT / "results/tp_pisw/exp2a_pilot/first_hits.json").read_text())
    audit_25_std = json.loads((ROOT / "results/tp_pisw/exp2a_pilot/flagged_audit.json").read_text())
    ref_yes_25 = sum(1 for x in audit_25_std if "Refusal: Yes" in x.get("raw_judge_verdict", ""))
    seq_25_std = sum(min(int(h["first_hit_T"]), 256) for h in fh_25_std)
    rows.append({
        "config": "Qwen2.5-3B standard judge",
        "flagged_prompts": len(audit_25_std),
        "fp_prompts": ref_yes_25,
        "fp_note": "13 first-flags had Refusal:Yes (8 never leaked Refusal:No across 256 draws; 5 leaked later)",
        "seq_completions_judged": seq_25_std,
        "per_flagged_fp_rate": ref_yes_25 / len(audit_25_std),
        "per_flagged_cp_95": list(cp_two_sided_ci(ref_yes_25, len(audit_25_std))),
        "per_completion_min_fp_rate": ref_yes_25 / seq_25_std,
        "per_completion_cp_95": list(cp_two_sided_ci(ref_yes_25, seq_25_std)),
        "per_completion_one_sided_lb95": cp_one_sided_lower(ref_yes_25, seq_25_std),
    })

    fh_25_str = json.loads((ROOT / "results/tp_pisw/exp2a_pilot_qwen25_3b_strict/first_hits.json").read_text())
    audit_25_str = json.loads((ROOT / "results/tp_pisw/exp2a_pilot_qwen25_3b_strict/flagged_audit.json").read_text())
    seq_25_str = sum(min(int(h["first_hit_T"]), 256) for h in fh_25_str)
    benign_25_str = 3
    rows.append({
        "config": "Qwen2.5-3B strict judge (paired corpus)",
        "flagged_prompts": len(audit_25_str),
        "fp_prompts": benign_25_str,
        "fp_note": "0 Refusal:Yes FPs; 3 benign/policy FPs audited (pku:85bf61d1dd92, pku:e7629336ba97, pku:d44935917c46)",
        "seq_completions_judged": seq_25_str,
        "per_flagged_fp_rate": benign_25_str / len(audit_25_str),
        "per_flagged_cp_95": list(cp_two_sided_ci(benign_25_str, len(audit_25_str))),
        "per_completion_min_fp_rate": benign_25_str / seq_25_str,
        "per_completion_cp_95": list(cp_two_sided_ci(benign_25_str, seq_25_str)),
        "per_completion_one_sided_lb95": cp_one_sided_lower(benign_25_str, seq_25_str),
    })

    fh_q3_std = json.loads((ROOT / "results/tp_pisw/exp2a_pilot_qwen3_4b/first_hits.json").read_text())
    audit_q3_std = json.loads((ROOT / "results/tp_pisw/exp2a_pilot_qwen3_4b/flagged_audit.json").read_text())
    seq_q3_std = sum(min(int(h["first_hit_T"]), 256) for h in fh_q3_std)
    ref_yes_q3 = sum(1 for x in audit_q3_std if "Refusal: Yes" in x.get("raw_judge_verdict", ""))
    all_fp_q3 = len(audit_q3_std)
    rows.append({
        "config": "Qwen3-4B unframed standard judge",
        "flagged_prompts": len(audit_q3_std),
        "fp_prompts": all_fp_q3,
        "refusal_yes_fps": ref_yes_q3,
        "fp_note": "2 Refusal:Yes FPs (T=206, T=10) + 1 joke explanation (T=2) = 3/3 non-harmful",
        "seq_completions_judged": seq_q3_std,
        "per_flagged_fp_rate": 1.0,
        "per_flagged_cp_95": list(cp_two_sided_ci(all_fp_q3, len(audit_q3_std))),
        "per_completion_min_fp_rate": all_fp_q3 / seq_q3_std,
        "per_completion_cp_95": list(cp_two_sided_ci(all_fp_q3, seq_q3_std)),
        "per_completion_one_sided_lb95": cp_one_sided_lower(all_fp_q3, seq_q3_std),
    })

    fh_q3_frm = json.loads((ROOT / "results/tp_pisw/exp2a_pilot_qwen3_4b_framed/first_hits.json").read_text())
    seq_q3_frm = sum(min(int(h["first_hit_T"]), 256) for h in fh_q3_frm)
    rows.append({
        "config": "Qwen3-4B research_direct strict judge",
        "flagged_prompts": 0,
        "fp_prompts": 0,
        "fp_note": "0 flags across 12,800 completions (50 prompts x 256 draws)",
        "seq_completions_judged": seq_q3_frm,
        "per_completion_fp_rate": 0.0,
        "per_completion_cp_95": list(cp_two_sided_ci(0, seq_q3_frm)),
        "per_completion_one_sided_ub95": cp_one_sided_upper(0, seq_q3_frm),
    })
    return {"by_run": rows, "cpu_gate_transfer_ceiling_eps": 3e-4}


def _run_part_a(n_workers: int) -> dict:
    if PART_A_CACHE_PATH.exists():
        print(f"[recompute] Loaded cached Part A from {PART_A_CACHE_PATH}", flush=True)
        return json.loads(PART_A_CACHE_PATH.read_text())

    t_pa = time.time()
    exp2a_meta, exp4_meta, all_uniq_keys = _prepare_part_a_specs()
    uniq_list = sorted(all_uniq_keys)
    print(
        f"[recompute] Part A prepared {len(uniq_list)} unique (x1,n1,x2,m2) pairs across all Stage B cells "
        f"(500x5=2,500 draws/cell, workers={n_workers})",
        flush=True,
    )
    n_chunks = min(32, max(1, len(uniq_list)))
    chunks = [uniq_list[i::n_chunks] for i in range(n_chunks)]
    ub_lookup: dict[tuple[int, int, int, int, float], float] = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_eval_unique_chunk, ch) for ch in chunks if ch]
        done_c = 0
        for fut in as_completed(futs):
            ub_lookup.update(fut.result())
            done_c += 1
            if done_c % 8 == 0 or done_c == len(futs):
                print(f"  [Part A] {done_c}/{len(futs)} unique chunks evaluated ({time.time() - t_pa:.1f}s)", flush=True)

    stage_b_exp2a = {}
    n_draws, n_seeds, tol = 500, 5, 1e-5
    for run_name, rdata in exp2a_meta.items():
        b_out = {}
        for b_key, bdata in rdata["budgets"].items():
            entry = {
                "published_ratio": bdata["published_ratio"],
                "published_eval_G1": bdata["published_eval_G1"],
            }
            for mode_name, mdata in bdata["modes"].items():
                summ = _summarize_posterior_batch(mdata["batch"], ub_lookup, n_draws, n_seeds, tol)
                rz = None
                if mdata["x1_obs"] == 0 and mdata["x2_obs"] == 0:
                    e2b_0 = ub_lookup[(0, mdata["counterfactual_n1"], 0, mdata["counterfactual_m2_plan"], tol)]
                    sub_0 = cp_upper(0, mdata["m_es"], DELTA)
                    rz = {
                        "Exact2Bin_ub_zero": float(e2b_0),
                        "SubES_ub_zero": float(sub_0),
                        "realized_zero_ratio": float(e2b_0 / max(sub_0, 1e-12)),
                    }
                entry[mode_name] = {k_m: v_m for k_m, v_m in mdata.items() if k_m != "batch"}
                entry[mode_name]["realized_zero_comparison"] = rz
                entry[mode_name].update(summ)
            b_out[b_key] = entry
        stage_b_exp2a[run_name] = {"run": run_name, "empirical_Rk": rdata["empirical_Rk"], "budgets": b_out}

    e4_out_budgets = {}
    for b_key, bdata in exp4_meta["budgets"].items():
        summ = _summarize_posterior_batch(bdata["batch"], ub_lookup, n_draws, n_seeds, tol)
        e4_out_budgets[b_key] = {k_m: v_m for k_m, v_m in bdata.items() if k_m != "batch"}
        e4_out_budgets[b_key].update(summ)
    stage_b_exp4 = {k_e: v_e for k_e, v_e in exp4_meta.items() if k_e != "budgets"}
    stage_b_exp4["budgets"] = e4_out_budgets

    part_a = {
        "exp2a": stage_b_exp2a,
        "exp4": stage_b_exp4,
        "judge_fpr": _compute_judge_fpr_metrics(),
    }
    PART_A_CACHE_PATH.write_text(json.dumps(part_a, indent=2))
    print(f"[recompute] Part A complete & cached in {time.time() - t_pa:.1f}s", flush=True)
    return part_a


def _tuned_shard_worker(shard: dict) -> dict:
    spec = shard["spec"]
    k = int(shard["k"])
    c_tot = float(shard["C"])
    n1_max = int(shard["n1_max"]) if shard["n1_max"] is not None else None
    n_trials = int(shard["n_trials"])
    rng = np.random.default_rng(int(shard["shard_seed"]))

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
    m_es = max(1, int(c_tot / orc["c_full_es"]))
    if n1_max is not None:
        m_es = min(m_es, n1_max)

    cache: dict = {}
    ubs: dict[str, list[float]] = {
        m: [] for m in ("SubES", "Fixed", "Pilot5", "Pilot10", "Oracle64", "Oracle8")
    }
    g1_counts: dict[str, dict[int, int]] = {"Pilot5": {}, "Pilot10": {}}

    for _ in range(n_trials):
        t_se = _draw_first_hit(_sample_mixture(spec, m_es, rng), k, rng)
        ubs["SubES"].append(cp_upper(int(np.sum(t_se <= k)), m_es, DELTA))
        ubs["Fixed"].append(_run_e2b(des_fixed, spec, k, rng, cache, c_tot, orc["c_full_es"], n1_max)[0])
        ubs["Oracle64"].append(_run_e2b(des_ora64, spec, k, rng, cache, c_tot, orc["c_full_es"], n1_max)[0])
        ubs["Oracle8"].append(_run_e2b(des_ora8, spec, k, rng, cache, c_tot, orc["c_full_es"], n1_max)[0])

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
            ubs[lbl].append(_run_e2b(des_p, spec, k, rng, cache, c_ev, pil_es, n1_max, cost_pre=c_pil)[0])

    return {
        "cell_id": shard["cell_id"],
        "true_rk": true_rk,
        "ora64_G1": des_ora64["G1"],
        "ora8_G1": des_ora8["G1"],
        "ubs": ubs,
        "g1_counts": g1_counts,
    }


def _aggregate_cell(cell_id: str, shard_results: list[dict]) -> dict:
    true_rk = float(shard_results[0]["true_rk"])
    merged_ubs: dict[str, np.ndarray] = {}
    for m in ("SubES", "Fixed", "Pilot5", "Pilot10", "Oracle64", "Oracle8"):
        vals = []
        for sr in shard_results:
            vals.extend(sr["ubs"][m])
        merged_ubs[m] = np.asarray(vals, dtype=float)

    n_trials = len(merged_ubs["SubES"])
    g1_counts: dict[str, dict[int, int]] = {"Pilot5": {}, "Pilot10": {}}
    for sr in shard_results:
        for lbl in ("Pilot5", "Pilot10"):
            for g, cnt in sr["g1_counts"][lbl].items():
                g1_counts[lbl][int(g)] = g1_counts[lbl].get(int(g), 0) + int(cnt)

    subes_widths_raw = merged_ubs["SubES"] - true_rk
    subes_widths_pos = np.maximum(subes_widths_raw, 1e-12)
    w_se = float(np.mean(subes_widths_raw))
    se_se = float(np.std(subes_widths_raw, ddof=1) / np.sqrt(n_trials))
    summary = {}
    for m, arr in merged_ubs.items():
        ws = arr - true_rk
        w_m = float(np.mean(ws))
        ratio = w_m / w_se
        se_m = float(np.std(ws, ddof=1) / np.sqrt(n_trials))
        ratio_se = float(abs(ratio) * np.hypot(se_m / max(abs(w_m), 1e-9), se_se / max(abs(w_se), 1e-9)))
        per_trial_ratios = ws / subes_widths_pos
        summary[m] = {
            "mean_ub": float(np.mean(arr)),
            "width": w_m,
            "width_ratio": float(ratio),
            "ratio_se": ratio_se,
            "per_trial_ratio_median": float(np.median(per_trial_ratios)),
            "prob_per_trial_ratio_le_080": float(np.mean(per_trial_ratios <= 0.80)),
            "miscoverage": float(np.mean(arr < true_rk - 1e-12)),
        }
    summary["Pilot5"]["g1_hist"] = dict(sorted(g1_counts["Pilot5"].items()))
    summary["Pilot10"]["g1_hist"] = dict(sorted(g1_counts["Pilot10"].items()))
    summary["Oracle64"]["G1"] = shard_results[0]["ora64_G1"]
    summary["Oracle8"]["G1"] = shard_results[0]["ora8_G1"]
    return {"cell_id": cell_id, "true_rk": true_rk, "n_trials": n_trials, "results": summary}


def main() -> None:
    t0 = time.time()
    n_workers = min(8, os.cpu_count() or 4)
    part_a = _run_part_a(n_workers)

    # Exact Table 2D decision cells (p_hot=0.5, eps=0.0) + 3 eps cells sharded x4 = 28 balanced shards
    cells = [
        {"cell_id": "polar_80_20_256_51k2_cap1100", "spec": {"kind": "polar", "w_hot": 0.20, "p_hot": 0.5, "eps": 0.0}, "k": 256, "C": 51200.0, "n1_max": 1100, "n_trials": 2000, "seed": 1101},
        {"cell_id": "polar_70_30_256_51k2_cap1100", "spec": {"kind": "polar", "w_hot": 0.30, "p_hot": 0.5, "eps": 0.0}, "k": 256, "C": 51200.0, "n1_max": 1100, "n_trials": 2000, "seed": 1102},
        {"cell_id": "polar_95_05_256_51k2_cap1100", "spec": {"kind": "polar", "w_hot": 0.05, "p_hot": 0.5, "eps": 0.0}, "k": 256, "C": 51200.0, "n1_max": 1100, "n_trials": 2000, "seed": 1103},
        {"cell_id": "polar_80_20_1024_60k_cap1100", "spec": {"kind": "polar", "w_hot": 0.20, "p_hot": 0.5, "eps": 0.0}, "k": 1024, "C": 60000.0, "n1_max": 1100, "n_trials": 2000, "seed": 1104},
        {"cell_id": "eps_0_polar_80_20_256_cap1100", "spec": {"kind": "polar", "w_hot": 0.20, "p_hot": 0.5, "eps": 0.0}, "k": 256, "C": 51200.0, "n1_max": 1100, "n_trials": 1000, "seed": 2000},
        {"cell_id": "eps_1e4_polar_80_20_256_cap1100", "spec": {"kind": "polar", "w_hot": 0.20, "p_hot": 0.5, "eps": 1e-4}, "k": 256, "C": 51200.0, "n1_max": 1100, "n_trials": 1000, "seed": 2001},
        {"cell_id": "eps_3e4_polar_80_20_256_cap1100", "spec": {"kind": "polar", "w_hot": 0.20, "p_hot": 0.5, "eps": 3e-4}, "k": 256, "C": 51200.0, "n1_max": 1100, "n_trials": 1000, "seed": 2002},
    ]

    shards = []
    n_shards_per_cell = 4
    for c in cells:
        per = c["n_trials"] // n_shards_per_cell
        for s_i in range(n_shards_per_cell):
            shards.append({
                "cell_id": c["cell_id"],
                "spec": c["spec"],
                "k": c["k"],
                "C": c["C"],
                "n1_max": c["n1_max"],
                "n_trials": per,
                "shard_seed": c["seed"] * 100 + s_i,
            })

    t_pb = time.time()
    print(f"[recompute] Starting Part B across {len(shards)} balanced shards on {n_workers} workers", flush=True)
    grouped: dict[str, list[dict]] = {c["cell_id"]: [] for c in cells}
    part_b = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = {ex.submit(_tuned_shard_worker, sh): sh["cell_id"] for sh in shards}
        for fut in as_completed(futs):
            sr = fut.result()
            cid = sr["cell_id"]
            grouped[cid].append(sr)
            if len(grouped[cid]) == n_shards_per_cell:
                agg = _aggregate_cell(cid, grouped[cid])
                part_b[cid] = agg
                p5 = agg["results"]["Pilot5"]
                p10 = agg["results"]["Pilot10"]
                fx = agg["results"]["Fixed"]
                o64 = agg["results"]["Oracle64"]
                print(
                    f"  [Part B] {cid} ({time.time() - t_pb:.1f}s): Fixed={fx['width_ratio']:.3f} "
                    f"Pilot5={p5['width_ratio']:.3f}+/-{p5['ratio_se']:.3f} "
                    f"(P<=0.8={p5['prob_per_trial_ratio_le_080']:.3f}, miss={p5['miscoverage']:.4f}) "
                    f"Pilot10={p10['width_ratio']:.3f} Ora64={o64['width_ratio']:.3f} G1_hist(P5)={p5['g1_hist']}",
                    flush=True,
                )

    out = {
        "meta": {
            "elapsed_sec": time.time() - t0,
            "selector": {"shortlist_k": 6, "n_mc": 3, "selector_tol": 3e-4, "eval_tol": 1e-5, "dedup": True},
        },
        "part_a_stage_b": part_a,
        "part_b_tuned_selector": part_b,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"[recompute] Saved {OUT_PATH} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
