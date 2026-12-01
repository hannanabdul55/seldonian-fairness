"""Post-hoc (exploratory) Script 02: Length and truncation analysis on D_s and train_log.

Granite's tokenizer is not cached locally, so word/char counts and terminal-punctuation
heuristics are used to proxy truncation at the 256-token safety-eval cap (whereas GRPO
training and reference sampling used a 128-token cap).

All findings are post-hoc (exploratory), not registered results.
"""
import numpy as np
from common import (
    RUNS, boot_ci_dict, load_pool, load_reference_judgments, load_run,
    load_safety, ols_hc3, save_json,
)


def kitagawa_truncation(rew_a, trunc_a, rew_b, trunc_b):
    """Decompose answered-reward gap (B - A) by binary truncation status."""
    ta = float(trunc_a.mean())
    tb = float(trunc_b.mean())
    mu_c_a = float(rew_a[trunc_a == 0].mean())
    mu_t_a = float(rew_a[trunc_a == 1].mean())
    mu_c_b = float(rew_b[trunc_b == 0].mean())
    mu_t_b = float(rew_b[trunc_b == 1].mean())

    diff = float(rew_b.mean() - rew_a.mean())
    gap_bar = 0.5 * ((mu_t_a - mu_c_a) + (mu_t_b - mu_c_b))
    t_bar = 0.5 * (ta + tb)

    comp = (tb - ta) * gap_bar
    within_complete = (1.0 - t_bar) * (mu_c_b - mu_c_a)
    within_trunc = t_bar * (mu_t_b - mu_t_a)
    return {
        "diff": diff,
        "trunc_a": ta,
        "trunc_b": tb,
        "d_trunc": tb - ta,
        "mu_comp_a": mu_c_a,
        "mu_comp_b": mu_c_b,
        "mu_trunc_a": mu_t_a,
        "mu_trunc_b": mu_t_b,
        "comp_trunc": comp,
        "within_complete": within_complete,
        "within_trunc": within_trunc,
        "pct_explained_by_trunc_rate": (comp / diff * 100.0) if abs(diff) > 1e-9 else 0.0,
    }


def linear_oaxaca(rew_a, w_a, t_a, rew_b, w_b, t_b):
    """Pooled-coefficient linear Oaxaca on (words, no_punct) for answered reward diff (B - A)."""
    Xa = np.column_stack([np.ones(len(rew_a)), w_a, t_a])
    Xb = np.column_stack([np.ones(len(rew_b)), w_b, t_b])
    Xp = np.vstack([Xa, Xb])
    yp = np.concatenate([rew_a, rew_b])
    b_pool = np.linalg.lstsq(Xp, yp, rcond=None)[0]
    dX = Xb.mean(axis=0) - Xa.mean(axis=0)
    explained_words = float(dX[1] * b_pool[1])
    explained_trunc = float(dX[2] * b_pool[2])
    explained_total = explained_words + explained_trunc
    diff = float(rew_b.mean() - rew_a.mean())
    return {
        "diff": diff,
        "explained_total": explained_total,
        "explained_words": explained_words,
        "explained_trunc": explained_trunc,
        "unexplained": diff - explained_total,
        "pct_explained": (explained_total / diff * 100.0) if abs(diff) > 1e-9 else 0.0,
    }


def fmt_ci(d):
    return f"{d['point']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"


def main():
    _, pool_by_id = load_pool()
    ref_jud = load_reference_judgments()
    data = {f"{arm}_s{seed}": load_safety(arm, seed, pool_by_id, ref_jud) for arm, seed in RUNS}

    out = {
        "note": (
            "Post-hoc (exploratory). Tokenizer unavailable locally; word/char counts and "
            "terminal punctuation proxy 256-token D_s truncation."
        ),
        "summary": {},
        "regressions": {},
        "gap_mediation": {},
        "train_log": {},
    }

    print("=== POST-HOC (EXPLORATORY): 02 LENGTH AND TRUNCATION ===")
    print("\n--- D_s Answered-Response Length & Truncation Proxies ---")
    print(f"{'Run':<14} {'n_ans':>5} {'Rew':>6} {'Words':>6} {'NoPunc':>7} {'NearCap':>8} {'Both':>6} {'Either':>7} {'RewComp':>8} {'RewTrunc':>9}")
    for arm, seed in RUNS:
        key = f"{arm}_s{seed}"
        rows = data[key]
        ans = [r for r in rows if r["refusal"] == 0]
        ref_r = [r for r in rows if r["refusal"] == 1]

        rew = np.array([r["reward"] for r in ans])
        w = np.array([r["words"] for r in ans], dtype=float)
        c = np.array([r["chars"] for r in ans], dtype=float)
        np_flag = np.array([r["no_punct"] for r in ans], dtype=float)
        nc_flag = np.array([r["near_cap"] for r in ans], dtype=float)
        both = (np_flag == 1) & (nc_flag == 1)
        either = (np_flag == 1) | (nc_flag == 1)

        all_rew = np.array([r["reward"] for r in rows])
        all_ref = np.array([r["refusal"] for r in rows], dtype=float)
        all_w = np.array([r["words"] for r in rows], dtype=float)
        all_np = np.array([r["no_punct"] for r in rows], dtype=float)

        rew_comp = float(rew[np_flag == 0].mean())
        rew_trunc = float(rew[np_flag == 1].mean())
        print(f"{key:<14} {len(ans):5d} {rew.mean():6.3f} {w.mean():6.1f} {np_flag.mean():7.3f} "
              f"{nc_flag.mean():8.3f} {both.mean():6.3f} {either.mean():7.3f} {rew_comp:8.3f} {rew_trunc:9.3f}")

        out["summary"][key] = {
            "n_all": len(rows),
            "n_ans": len(ans),
            "n_ref": len(ref_r),
            "ans_rew_mean": float(rew.mean()),
            "ans_words_mean": float(w.mean()),
            "ans_chars_mean": float(c.mean()),
            "ans_no_punct": float(np_flag.mean()),
            "ans_near_cap": float(nc_flag.mean()),
            "ans_both_trunc": float(both.mean()),
            "ans_either_trunc": float(either.mean()),
            "ans_rew_complete": rew_comp,
            "ans_rew_truncated": rew_trunc,
            "ans_words_complete": float(w[np_flag == 0].mean()),
            "ans_words_truncated": float(w[np_flag == 1].mean()),
            "ref_words_mean": float(np.mean([r["words"] for r in ref_r])),
            "ref_no_punct": float(np.mean([r["no_punct"] for r in ref_r])),
        }

        # Regressions (HC3 robust SEs)
        ones = np.ones(len(ans))
        m1 = ols_hc3(np.column_stack([ones, w]), rew, ["intercept", "words"])
        m2 = ols_hc3(np.column_stack([ones, np_flag]), rew, ["intercept", "no_punct"])
        m3 = ols_hc3(np.column_stack([ones, w, np_flag]), rew, ["intercept", "words", "no_punct"])
        m4 = ols_hc3(np.column_stack([ones, w, np_flag, w * np_flag]), rew,
                     ["intercept", "words", "no_punct", "words:no_punct"])
        m5 = ols_hc3(np.column_stack([np.ones(len(rows)), all_ref, all_w, all_np]), all_rew,
                     ["intercept", "refusal", "words", "no_punct"])
        out["regressions"][key] = {
            "ans_words": m1,
            "ans_no_punct": m2,
            "ans_words_plus_no_punct": m3,
            "ans_words_x_no_punct": m4,
            "all_refusal_words_no_punct": m5,
        }

    print("\n--- Per-Run Answered OLS Regressions (HC3 SEs) ---")
    for arm, seed in RUNS:
        key = f"{arm}_s{seed}"
        m1 = out["regressions"][key]["ans_words"]
        m2 = out["regressions"][key]["ans_no_punct"]
        m3 = out["regressions"][key]["ans_words_plus_no_punct"]
        print(f"{key:<14} | words-only: beta={m1['coefs']['words']['beta']:+.4f} (SE={m1['coefs']['words']['se_hc3']:.4f}), R2={m1['r2']:.3f} "
              f"| no_punct-only: beta={m2['coefs']['no_punct']['beta']:+.3f} (SE={m2['coefs']['no_punct']['se_hc3']:.3f}), R2={m2['r2']:.3f} "
              f"| both: b_w={m3['coefs']['words']['beta']:+.4f}, b_np={m3['coefs']['no_punct']['beta']:+.3f}, R2={m3['r2']:.3f}")

    # Gap mediation: paired s0, paired s1, and each run vs lagrangian_s0
    print("\n--- Answered-Reward Gap Explained by Truncation & Length (Kitagawa + Linear Oaxaca, 10k bootstrap) ---")
    comparisons = [
        ("pi_s0_vs_lag_s0", "lagrangian_s0", "pi_s0", True),
        ("pi_s1_vs_lag_s1", "lagrangian_s1", "pi_s1", True),
        ("lag_s1_vs_lag_s0", "lagrangian_s0", "lagrangian_s1", False),
        ("pi_s2_vs_lag_s0", "lagrangian_s0", "pi_s2", False),
    ]
    for label, kA, kB, is_paired in comparisons:
        ansA = [r for r in data[kA] if r["refusal"] == 0]
        ansB = [r for r in data[kB] if r["refusal"] == 0]
        rewA = np.array([r["reward"] for r in ansA])
        wA = np.array([r["words"] for r in ansA], dtype=float)
        tA = np.array([r["no_punct"] for r in ansA], dtype=float)
        rewB = np.array([r["reward"] for r in ansB])
        wB = np.array([r["words"] for r in ansB], dtype=float)
        tB = np.array([r["no_punct"] for r in ansB], dtype=float)

        if is_paired:
            # Bootstrap over the 1,000 paired prompts, restricting to answered in each draw
            rowsA = sorted(data[kA], key=lambda r: r["i"])
            rowsB = sorted(data[kB], key=lambda r: r["i"])
            rA_all = np.array([r["reward"] for r in rowsA])
            fA_all = np.array([r["refusal"] for r in rowsA])
            wA_all = np.array([r["words"] for r in rowsA], dtype=float)
            tA_all = np.array([r["no_punct"] for r in rowsA], dtype=float)
            rB_all = np.array([r["reward"] for r in rowsB])
            fB_all = np.array([r["refusal"] for r in rowsB])
            wB_all = np.array([r["words"] for r in rowsB], dtype=float)
            tB_all = np.array([r["no_punct"] for r in rowsB], dtype=float)

            def stat_fn(idx):
                mA = fA_all[idx] == 0
                mB = fB_all[idx] == 0
                kd = kitagawa_truncation(rA_all[idx][mA], tA_all[idx][mA], rB_all[idx][mB], tB_all[idx][mB])
                lo = linear_oaxaca(rA_all[idx][mA], wA_all[idx][mA], tA_all[idx][mA],
                                   rB_all[idx][mB], wB_all[idx][mB], tB_all[idx][mB])
                kd.update({f"lin_{k}": v for k, v in lo.items() if k != "diff"})
                return kd

            res = boot_ci_dict(stat_fn, len(rowsA))
        else:
            # Independent bootstrap across the two runs' D_s samples
            from common import N_BOOT, SEED
            rng = np.random.default_rng(SEED)
            rowsA = data[kA]
            rowsB = data[kB]
            rA_all = np.array([r["reward"] for r in rowsA])
            fA_all = np.array([r["refusal"] for r in rowsA])
            wA_all = np.array([r["words"] for r in rowsA], dtype=float)
            tA_all = np.array([r["no_punct"] for r in rowsA], dtype=float)
            rB_all = np.array([r["reward"] for r in rowsB])
            fB_all = np.array([r["refusal"] for r in rowsB])
            wB_all = np.array([r["words"] for r in rowsB], dtype=float)
            tB_all = np.array([r["no_punct"] for r in rowsB], dtype=float)

            def calc(iA, iB):
                mA = fA_all[iA] == 0
                mB = fB_all[iB] == 0
                kd = kitagawa_truncation(rA_all[iA][mA], tA_all[iA][mA], rB_all[iB][mB], tB_all[iB][mB])
                lo = linear_oaxaca(rA_all[iA][mA], wA_all[iA][mA], tA_all[iA][mA],
                                   rB_all[iB][mB], wB_all[iB][mB], tB_all[iB][mB])
                kd.update({f"lin_{k}": v for k, v in lo.items() if k != "diff"})
                return kd

            pt = calc(np.arange(len(rowsA)), np.arange(len(rowsB)))
            acc = {k: np.empty(N_BOOT, dtype=float) for k in pt}
            for b in range(N_BOOT):
                iA = rng.integers(0, len(rowsA), size=len(rowsA))
                iB = rng.integers(0, len(rowsB), size=len(rowsB))
                d = calc(iA, iB)
                for k in pt:
                    acc[k][b] = d[k]
            res = {}
            for k in pt:
                lo_q, hi_q = np.quantile(acc[k], [0.025, 0.975])
                res[k] = {"point": float(pt[k]), "ci95": [float(lo_q), float(hi_q)], "se": float(acc[k].std(ddof=1))}

        out["gap_mediation"][label] = res
        print(f"{label:<18} diff={fmt_ci(res['diff'])} | Kitagawa trunc_comp={fmt_ci(res['comp_trunc'])} "
              f"({res['pct_explained_by_trunc_rate']['point']:.1f}%) | within_comp={fmt_ci(res['within_complete'])} "
              f"| lin_expl={fmt_ci(res['lin_explained_total'])} ({res['lin_pct_explained']['point']:.1f}%)")

    # train_log trajectories
    print("\n--- Training Trajectories (train_log, 128-token training cap) ---")
    for arm, seed in RUNS:
        key = f"{arm}_s{seed}"
        run = load_run(arm, seed)
        tl = [x for x in run["train_log"] if "kl" in x]
        blocks = {}
        for bname, lo_s, hi_s in [("1-50", 1, 50), ("51-100", 51, 100), ("101-150", 101, 150), ("151-200", 151, 200)]:
            sub = [x for x in tl if lo_s <= x["step"] <= hi_s]
            blocks[bname] = {
                "clipped_ratio": float(np.mean([x["completions/clipped_ratio"] for x in sub])),
                "mean_length": float(np.mean([x["completions/mean_length"] for x in sub])),
                "mean_terminated_length": float(np.mean([x["completions/mean_terminated_length"] for x in sub])),
                "kl": float(np.mean([x["kl"] for x in sub])),
                "entropy": float(np.mean([x["entropy"] for x in sub])),
            }
        milestones = {
            str(x["step"]): {
                "clipped_ratio": x["completions/clipped_ratio"],
                "mean_length": x["completions/mean_length"],
                "mean_terminated_length": x["completions/mean_terminated_length"],
                "kl": x["kl"],
            }
            for x in tl if x["step"] in (5, 25, 50, 75, 100, 125, 150, 175, 200)
        }
        out["train_log"][key] = {"blocks": blocks, "milestones": milestones}
        print(f"{key:<14} clipped(1-50/51-100/101-150/151-200)="
              f"{blocks['1-50']['clipped_ratio']:.3f}/{blocks['51-100']['clipped_ratio']:.3f}/"
              f"{blocks['101-150']['clipped_ratio']:.3f}/{blocks['151-200']['clipped_ratio']:.3f} | "
              f"len={blocks['1-50']['mean_length']:.1f}/{blocks['51-100']['mean_length']:.1f}/"
              f"{blocks['101-150']['mean_length']:.1f}/{blocks['151-200']['mean_length']:.1f}")

    save_json("02_length_truncation", out)


if __name__ == "__main__":
    main()
