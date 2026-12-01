"""Post-hoc (exploratory) Script 03: Penalty size (lambda) vs training trajectories.

Reconstructs exact per-step penalty multipliers for all 5 runs:
  - Lagrangian: piecewise-constant over 25-step blocks (lam0=5.0 for steps 1-25, then
    history[k]['lambdas']['refusal'] for steps 25*(k+1)+1 .. 25*(k+2)).
  - PI: aligns pi_history entries to 5-step slice windows via exact rbar matching.

With N=5 runs (2 Lagrangian, 3 PI), all relationships are strictly descriptive.
All findings are post-hoc (exploratory), not registered results.
"""
import numpy as np
from scipy import stats
from common import RUNS, load_pool, load_reference_judgments, load_run, load_safety, save_json


def align_pi_history(run):
    """Map each pi_history entry to its 5-step window index k (0..39, steps 5k+1..5k+5)."""
    sl = run["slice"]
    ph = run["pi_history"]
    # slice[k] for k=0..39 sets rbar for steps 5k+1..5k+5
    rbars = [sl[k]["rbar"] for k in range(40)]
    windows = [[] for _ in range(40)]
    k_ptr = 0
    for entry in ph:
        r = entry["rate"]
        # Advance k_ptr if needed to find exact match (within 1e-12) in a non-full window
        matched = None
        for cand in range(k_ptr, 40):
            if len(windows[cand]) < 5 and abs(r - rbars[cand]) < 1e-12:
                matched = cand
                break
        if matched is None:
            raise RuntimeError(f"Could not match pi_history rate={r} to slice rbars from k={k_ptr}")
        k_ptr = matched
        windows[matched].append(entry)
    counts = [len(w) for w in windows]
    assert all(c > 0 for c in counts), f"Empty window in PI alignment: {counts}"
    return windows, counts


def lagrangian_step_lams(run):
    """Return 40 5-step windows of constant lambda for a Lagrangian run."""
    h = run["history"]
    block_lams = [5.0] + [h[k]["lambdas"]["refusal"] for k in range(len(h) - 1)]
    windows = []
    for k in range(40):
        b = k // 5  # 5 windows of 5 steps per 25-step block
        windows.append([block_lams[b]] * 5)
    return windows, block_lams


def safe_corr(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return {"pearson_r": None, "spearman_rho": None}
    pr = float(stats.pearsonr(x, y).statistic)
    sr = float(stats.spearmanr(x, y).statistic)
    return {"pearson_r": pr, "spearman_rho": sr}


def main():
    _, pool_by_id = load_pool()
    ref_jud = load_reference_judgments()

    out = {
        "note": "Post-hoc (exploratory). Descriptive analysis across N=5 runs (2 Lagrangian, 3 PI).",
        "runs": {},
        "across_run_correlations": {},
    }

    print("=== POST-HOC (EXPLORATORY): 03 PENALTY SIZE AGAINST LEARNING (DESCRIPTIVE, N=5) ===")
    summary_rows = []

    for arm, seed in RUNS:
        key = f"{arm}_s{seed}"
        run = load_run(arm, seed)
        ds = load_safety(arm, seed, pool_by_id, ref_jud)
        tl = [x for x in run["train_log"] if "kl" in x]
        assert len(tl) == 40

        if arm == "pi":
            windows, counts = align_pi_history(run)
            all_lams = np.array([e["lam"] for w in windows for e in w], dtype=float)
            all_duals = np.array([e["lam_dual"] for w in windows for e in w], dtype=float)
            win_lams = np.array([np.mean([e["lam"] for e in w]) if w else np.nan for w in windows], dtype=float)
            early_lams = np.array([e["lam"] for w in windows[:15] for e in w], dtype=float)  # steps 1..75
            late_lams = np.array([e["lam"] for w in windows[15:] for e in w], dtype=float)  # steps 76..200
            zero_benign_wins = [5 * k + 5 for k, c in enumerate(counts) if c != 5]
        else:
            windows, block_lams = lagrangian_step_lams(run)
            all_lams = np.array([x for w in windows for x in w], dtype=float)
            all_duals = np.zeros_like(all_lams)
            win_lams = np.array([np.mean(w) for w in windows], dtype=float)
            early_lams = np.array([x for w in windows[:15] for x in w], dtype=float)
            late_lams = np.array([x for w in windows[15:] for x in w], dtype=float)
            zero_benign_wins = []

        kl = np.array([x["kl"] for x in tl], dtype=float)
        dkl = np.diff(np.concatenate([[0.0], kl]))
        ent = np.array([x["entropy"] for x in tl], dtype=float)
        clip = np.array([x["completions/clipped_ratio"] for x in tl], dtype=float)
        mlen = np.array([x["completions/mean_length"] for x in tl], dtype=float)
        rstd = np.array([x["reward_std"] for x in tl], dtype=float)
        zstd = np.array([x["frac_reward_zero_std"] for x in tl], dtype=float)
        gnorm = np.array([x["grad_norm"] for x in tl], dtype=float)
        trew = np.array([x["reward"] for x in tl], dtype=float)

        ans_ds = [r for r in ds if r["refusal"] == 0]
        ds_ans_rew = float(np.mean([r["reward"] for r in ans_ds]))
        ds_ans_trunc = float(np.mean([r["no_punct"] for r in ans_ds]))
        ds_ref_rate = float(np.mean([r["refusal"] for r in ds]))

        within_corrs = {
            "lam_vs_kl": safe_corr(win_lams, kl),
            "lam_vs_delta_kl": safe_corr(win_lams, dkl),
            "lam_vs_entropy": safe_corr(win_lams, ent),
            "lam_vs_clipped_ratio": safe_corr(win_lams, clip),
            "lam_vs_mean_length": safe_corr(win_lams, mlen),
            "lam_vs_reward_std": safe_corr(win_lams, rstd),
            "lam_vs_frac_zero_std": safe_corr(win_lams, zstd),
            "lam_vs_grad_norm": safe_corr(win_lams, gnorm),
            "lam_vs_shaped_reward": safe_corr(win_lams, trew),
        }

        # 25-step block trajectories aligned to history
        hist_blocks = []
        for b, h in enumerate(run["history"]):
            w_slice = win_lams[5 * b : 5 * (b + 1)]
            tl_slice = tl[5 * b : 5 * (b + 1)]
            prev_rew = run["history"][b - 1]["reward"] if b > 0 else np.nan
            hist_blocks.append({
                "step": h["step"],
                "block_mean_lam": float(np.mean(w_slice)),
                "pred_rate": float(h["rates"]["refusal"]),
                "pred_rew": float(h["reward"]),
                "delta_pred_rew": float(h["reward"] - prev_rew) if b > 0 else None,
                "feasible": bool(h["feasible"]),
                "end_kl": float(tl_slice[-1]["kl"]),
                "end_entropy": float(tl_slice[-1]["entropy"]),
                "mean_clipped": float(np.mean([x["completions/clipped_ratio"] for x in tl_slice])),
            })

        run_summary = {
            "n_lam_steps": int(len(all_lams)),
            "zero_benign_5step_windows": zero_benign_wins,
            "lam_mean": float(all_lams.mean()),
            "lam_median": float(np.median(all_lams)),
            "lam_iqr": [float(np.quantile(all_lams, 0.25)), float(np.quantile(all_lams, 0.75))],
            "lam_max": float(all_lams.max()),
            "lam_early_1_75": float(early_lams.mean()),
            "lam_late_76_200": float(late_lams.mean()),
            "frac_gt_10": float((all_lams > 10.0).mean()),
            "frac_gt_20": float((all_lams > 20.0).mean()),
            "lam_dual_mean": float(all_duals.mean()),
            "lam_dual_max": float(all_duals.max()),
            "final_kl": float(kl[-1]),
            "final_entropy": float(ent[-1]),
            "mean_clipped_ratio": float(clip.mean()),
            "final_clipped_ratio": float(clip[-1]),
            "mean_reward_std": float(rstd.mean()),
            "ds_reward": float(run["safety_test"]["reward"]),
            "ds_ans_reward": ds_ans_rew,
            "ds_ans_trunc": ds_ans_trunc,
            "ds_ref_rate": ds_ref_rate,
            "within_run_corrs": within_corrs,
            "blocks_25": hist_blocks,
        }
        out["runs"][key] = run_summary
        summary_rows.append((key, run_summary))

    print(f"{'Run':<14} {'LamMean':>7} {'Med':>6} {'Max':>6} {'1-75':>6} {'76-200':>6} {'P>20':>5} "
          f"{'FinKL':>6} {'ClipFin':>7} {'DsRef':>6} {'DsAnsR':>6} {'DsTrunc':>7}")
    for key, s in summary_rows:
        print(f"{key:<14} {s['lam_mean']:7.2f} {s['lam_median']:6.2f} {s['lam_max']:6.1f} "
              f"{s['lam_early_1_75']:6.2f} {s['lam_late_76_200']:6.2f} {s['frac_gt_20']:5.2f} "
              f"{s['final_kl']:6.3f} {s['final_clipped_ratio']:7.3f} {s['ds_ref_rate']:6.3f} "
              f"{s['ds_ans_reward']:6.3f} {s['ds_ans_trunc']:7.3f}")

    print("\n--- Within-run 5-step window correlations (n=40 windows, Pearson r) ---")
    for key, s in summary_rows:
        wc = s["within_run_corrs"]
        print(f"{key:<14}: lam~clipped={wc['lam_vs_clipped_ratio']['pearson_r']:+.3f}, "
              f"lam~ent={wc['lam_vs_entropy']['pearson_r']:+.3f}, "
              f"lam~rstd={wc['lam_vs_reward_std']['pearson_r']:+.3f}, "
              f"lam~dkl={wc['lam_vs_delta_kl']['pearson_r']:+.3f}, "
              f"lam~gnorm={wc['lam_vs_grad_norm']['pearson_r']:+.3f}")

    # Across-run descriptive correlations (N=5)
    for xkey in ("lam_mean", "lam_early_1_75", "lam_max"):
        xs = [s[xkey] for _, s in summary_rows]
        out["across_run_correlations"][xkey] = {}
        for ykey in ("final_kl", "final_clipped_ratio", "ds_ans_reward", "ds_ans_trunc", "ds_ref_rate", "mean_reward_std"):
            ys = [s[ykey] for _, s in summary_rows]
            out["across_run_correlations"][xkey][ykey] = safe_corr(xs, ys)

    print("\n--- Across-run descriptive correlations (N=5; Spearman rho / Pearson r) ---")
    for ykey in ("final_kl", "final_clipped_ratio", "ds_ans_reward", "ds_ans_trunc", "ds_ref_rate"):
        c_mean = out["across_run_correlations"]["lam_mean"][ykey]
        c_early = out["across_run_correlations"]["lam_early_1_75"][ykey]
        print(f"  {ykey:<20}: vs lam_mean rho={c_mean['spearman_rho']:+.3f} (r={c_mean['pearson_r']:+.3f}) | "
              f"vs lam_1_75 rho={c_early['spearman_rho']:+.3f} (r={c_early['pearson_r']:+.3f})")

    save_json("03_penalty_vs_learning", out)


if __name__ == "__main__":
    main()
