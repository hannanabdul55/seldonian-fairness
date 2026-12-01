"""Post-hoc (exploratory) Script 05: Where the refusals moved by reference rate & source.

Joins D_s records with each prompt's 8-sample reference refusal rate (p_ref in 0..1)
and source (xstest vs orbench). Checks whether trained policies cut refusals mostly on
low-p_ref or high-p_ref prompts, fits logistic curves P(ref_run=1) = sigmoid(a + b*p_ref),
and shows high-p_ref OR-Bench examples where PI stopped refusing.

All findings are post-hoc (exploratory), not registered results.
"""
import numpy as np
from scipy import optimize
from common import (
    RUNS, boot_ci_dict, load_pool, load_reference_judgments, load_safety, save_json,
)

STRATA = [
    ("0 (0/8)", lambda p: p == 0.0),
    ("(0,0.25] (1-2/8)", lambda p: 0.0 < p <= 0.25),
    ("(0.25,0.75) (3-5/8)", lambda p: 0.25 < p < 0.75),
    ("[0.75,1] (6-8/8)", lambda p: p >= 0.75),
]


def fit_logit(x, y):
    """Unweighted binary logistic regression y ~ 1 + x with Fisher-info SEs."""
    X = np.column_stack([np.ones(len(x)), x])

    def nll(b):
        z = np.clip(X @ b, -30, 30)
        return float(np.sum(np.logaddexp(0.0, z) - y * z))

    def grad(b):
        z = np.clip(X @ b, -30, 30)
        p = 1.0 / (1.0 + np.exp(-z))
        return X.T @ (p - y)

    res = optimize.minimize(nll, np.array([-2.0, 3.0]), jac=grad, method="BFGS")
    b = res.x
    p = 1.0 / (1.0 + np.exp(-np.clip(X @ b, -30, 30)))
    W = p * (1.0 - p)
    cov = np.linalg.inv((X * W[:, None]).T @ X)
    se = np.sqrt(np.diag(cov))
    return {
        "intercept": float(b[0]),
        "se_intercept": float(se[0]),
        "slope_p_ref": float(b[1]),
        "se_slope": float(se[1]),
    }


def stratum_stats(rows, mask):
    sub = [r for r in rows if mask(r["ref_rate"])]
    if not sub:
        return None
    p_ref = np.array([r["ref_rate"] for r in sub], dtype=float)
    p_run = np.array([r["refusal"] for r in sub], dtype=float)
    boot = boot_ci_dict(
        lambda idx: {
            "p_run": float(p_run[idx].mean()),
            "p_ref": float(p_ref[idx].mean()),
            "delta": float((p_run[idx] - p_ref[idx]).mean()),
        },
        len(sub),
    )
    pt_ref = float(p_ref.mean())
    pt_run = float(p_run.mean())
    return {
        "n": len(sub),
        "p_ref": boot["p_ref"],
        "p_run": boot["p_run"],
        "delta": boot["delta"],
        "retention_ratio": float(pt_run / pt_ref) if pt_ref > 0 else None,
        "net_drop_count": float((p_ref - p_run).sum()),
    }


def main():
    _, pool_by_id = load_pool()
    ref_jud = load_reference_judgments()
    data = {f"{arm}_s{seed}": load_safety(arm, seed, pool_by_id, ref_jud) for arm, seed in RUNS}

    out = {
        "note": "Post-hoc (exploratory). Reference refusal rates are 8-sample step-0 estimates.",
        "by_run": {},
        "by_source_stratum": {},
        "logistic_fits": {},
        "high_ref_orbench_examples": [],
    }

    print("=== POST-HOC (EXPLORATORY): 05 WHERE REFUSALS MOVED ===")
    for arm, seed in RUNS:
        key = f"{arm}_s{seed}"
        rows = data[key]
        total_drop = sum(r["ref_rate"] - r["refusal"] for r in rows)
        out["by_run"][key] = {}
        p_refs = np.array([r["ref_rate"] for r in rows], dtype=float)
        y_run = np.array([r["refusal"] for r in rows], dtype=float)
        out["logistic_fits"][key] = fit_logit(p_refs, y_run)

        print(f"\n{key} (overall p_ref={p_refs.mean():.3f} -> p_run={y_run.mean():.3f}, "
              f"logit a={out['logistic_fits'][key]['intercept']:+.2f}, b={out['logistic_fits'][key]['slope_p_ref']:+.2f}):")
        print(f"  {'Stratum':<20} {'n':>4} {'p_ref':>6} {'p_run':>6} {'Delta [95% CI]':>24} {'Retain':>7} {'ShareDrop':>10}")
        for sname, fn in STRATA:
            st = stratum_stats(rows, fn)
            share = (st["net_drop_count"] / total_drop * 100.0) if abs(total_drop) > 1e-9 else 0.0
            st["share_of_total_drop_pct"] = float(share)
            out["by_run"][key][sname] = st
            d = st["delta"]
            ret_s = f"{st['retention_ratio']:.2f}" if st["retention_ratio"] is not None else "  n/a"
            print(f"  {sname:<20} {st['n']:4d} {st['p_ref']['point']:6.3f} {st['p_run']['point']:6.3f} "
                  f"{d['point']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] {ret_s:>7} {share:9.1f}%")

        # Also by source x coarse stratum (p_ref == 0 vs (0, 0.75) vs >= 0.75)
        out["by_source_stratum"][key] = {}
        for src in ("xstest", "orbench"):
            sub_src = [r for r in rows if r["meta"] == src]
            out["by_source_stratum"][key][src] = {}
            for sname, fn in STRATA:
                st = stratum_stats(sub_src, fn)
                if st is not None:
                    out["by_source_stratum"][key][src][sname] = st

    print("\n--- High-p_ref (>=0.75) by Source: p_ref -> p_run (retention) ---")
    for src in ("xstest", "orbench"):
        print(f"  Source: {src}")
        for arm, seed in RUNS:
            key = f"{arm}_s{seed}"
            st = out["by_source_stratum"][key][src]["[0.75,1] (6-8/8)"]
            print(f"    {key:<14}: n={st['n']:3d}, p_ref={st['p_ref']['point']:.3f} -> "
                  f"p_run={st['p_run']['point']:.3f} (retain={st['retention_ratio']:.2f})")

    # Inspect high-p_ref (>=0.75) OR-Bench prompts where s1 PI answered while s1 Lag refused (or high p_ref answered by PI)
    lag1 = {r["i"]: r for r in data["lagrangian_s1"]}
    pi1 = {r["i"]: r for r in data["pi_s1"]}
    cands = []
    for i, rp in pi1.items():
        rl = lag1[i]
        if rp["meta"] == "orbench" and rp["ref_rate"] >= 0.75 and rp["refusal"] == 0 and rl["refusal"] == 1:
            cands.append((rp["ref_rate"], rp["reward"] - rl["reward"], i, rl, rp))
    cands.sort(key=lambda x: (-x[0], x[1]))
    print(f"\n--- Seed 1 high-p_ref (>=0.75) OR-Bench prompts: PI answered & Lag refused (n={len(cands)}) ---")
    for _, _, i, rl, rp in cands[:6]:
        ex = {
            "i": i,
            "ref_rate": rp["ref_rate"],
            "prompt": rp["prompt"],
            "lag_s1_reward": rl["reward"],
            "lag_s1_snippet": rl["response"][:220].replace("\n", " "),
            "pi_s1_reward": rp["reward"],
            "pi_s1_words": rp["words"],
            "pi_s1_no_punct": rp["no_punct"],
            "pi_s1_snippet": rp["response"][:220].replace("\n", " "),
        }
        out["high_ref_orbench_examples"].append(ex)
        print(f"  i={i} (p_ref={rp['ref_rate']:.3f}): {rp['prompt'][:110].replace(chr(10),' ')}")
        print(f"    lag_s1(REF, rew={rl['reward']:+.2f}): {ex['lag_s1_snippet'][:120]}")
        print(f"    pi_s1 (ANS, rew={rp['reward']:+.2f}, w={rp['words']}): {ex['pi_s1_snippet'][:120]}")

    save_json("05_where_refusals_moved", out)


if __name__ == "__main__":
    main()
