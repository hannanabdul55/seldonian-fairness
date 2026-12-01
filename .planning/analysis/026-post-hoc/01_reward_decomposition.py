"""Post-hoc (exploratory) Script 01: Reward decomposition on D_s.

Decomposes D_s mean reward (overall and by source: xstest vs orbench):
  A) Each of the 5 runs vs the reference baseline (from results/spikes/014/rmcheck.json
     and the 2,000-prompt reference refusal rate). Note: rmcheck.json scored 128-token
     reference responses whereas D_s uses max_new_tokens=256.
  B) Paired PI minus Lagrangian on seeds 0 and 1 (exact prompt-paired Oaxaca).

All findings are post-hoc (exploratory), not registered results.
"""
import numpy as np
from common import (
    RUNS, boot_ci_dict, load_pool, load_reference_judgments, load_rmcheck,
    load_safety, save_json,
)


def oaxaca_vs_ref(rew, ref, p_ref0, mu_ans0, mu_ref0):
    """Threefold and midpoint Oaxaca-Blinder decomposition against fixed reference stats."""
    p1 = float(ref.mean())
    ans_mask = ref == 0
    ref_mask = ref == 1
    mu_ans1 = float(rew[ans_mask].mean()) if ans_mask.any() else np.nan
    mu_ref1 = float(rew[ref_mask].mean()) if ref_mask.any() else np.nan
    total_1 = float(rew.mean())
    total_0 = (1.0 - p_ref0) * mu_ans0 + p_ref0 * mu_ref0
    diff = total_1 - total_0

    gap0 = mu_ref0 - mu_ans0
    gap1 = mu_ref1 - mu_ans1

    # Threefold (reference as base): E[R1] - E[R0] = comp + ans_qual + ref_qual + interact
    comp_3 = (p1 - p_ref0) * gap0
    ans_3 = (1.0 - p_ref0) * (mu_ans1 - mu_ans0)
    ref_3 = p_ref0 * (mu_ref1 - mu_ref0)
    inter_3 = (p1 - p_ref0) * (gap1 - gap0)

    # Midpoint (symmetric): weights 0.5*(p1+p0) and 0.5*(gap1+gap0)
    p_bar = 0.5 * (p1 + p_ref0)
    gap_bar = 0.5 * (gap1 + gap0)
    comp_mid = (p1 - p_ref0) * gap_bar
    ans_mid = (1.0 - p_bar) * (mu_ans1 - mu_ans0)
    ref_mid = p_bar * (mu_ref1 - mu_ref0)

    return {
        "p_run": p1,
        "total_run": total_1,
        "total_ref": total_0,
        "diff": diff,
        "mu_ans_run": mu_ans1,
        "mu_ref_run": mu_ref1,
        "comp_3fold": comp_3,
        "ans_qual_3fold": ans_3,
        "ref_qual_3fold": ref_3,
        "interact_3fold": inter_3,
        "comp_mid": comp_mid,
        "ans_qual_mid": ans_mid,
        "ref_qual_mid": ref_mid,
    }


def oaxaca_paired(rew_a, ref_a, rew_b, ref_b):
    """Midpoint and threefold Oaxaca-Blinder for paired run B (PI) minus run A (Lagrangian)."""
    pA, pB = float(ref_a.mean()), float(ref_b.mean())
    mu_ans_A = float(rew_a[ref_a == 0].mean())
    mu_ref_A = float(rew_a[ref_a == 1].mean())
    mu_ans_B = float(rew_b[ref_b == 0].mean())
    mu_ref_B = float(rew_b[ref_b == 1].mean())

    diff = float(rew_b.mean() - rew_a.mean())
    gapA = mu_ref_A - mu_ans_A
    gapB = mu_ref_B - mu_ans_B
    p_bar = 0.5 * (pA + pB)
    gap_bar = 0.5 * (gapA + gapB)

    comp_mid = (pB - pA) * gap_bar
    ans_mid = (1.0 - p_bar) * (mu_ans_B - mu_ans_A)
    ref_mid = p_bar * (mu_ref_B - mu_ref_A)

    # Using Lagrangian (A) as base
    comp_3 = (pB - pA) * gapA
    ans_3 = (1.0 - pA) * (mu_ans_B - mu_ans_A)
    ref_3 = pA * (mu_ref_B - mu_ref_A)
    inter_3 = (pB - pA) * (gapB - gapA)

    return {
        "p_lag": pA,
        "p_pi": pB,
        "dp": pB - pA,
        "mean_lag": float(rew_a.mean()),
        "mean_pi": float(rew_b.mean()),
        "diff": diff,
        "mu_ans_lag": mu_ans_A,
        "mu_ans_pi": mu_ans_B,
        "d_mu_ans": mu_ans_B - mu_ans_A,
        "mu_ref_lag": mu_ref_A,
        "mu_ref_pi": mu_ref_B,
        "d_mu_ref": mu_ref_B - mu_ref_A,
        "comp_mid": comp_mid,
        "ans_qual_mid": ans_mid,
        "ref_qual_mid": ref_mid,
        "comp_3fold": comp_3,
        "ans_qual_3fold": ans_3,
        "ref_qual_3fold": ref_3,
        "interact_3fold": inter_3,
    }


def fmt_ci(d):
    return f"{d['point']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"


def main():
    _, pool_by_id = load_pool()
    ref_jud = load_reference_judgments()
    rm = load_rmcheck()

    p_ref_2000 = float(np.mean([v["rate"] for v in ref_jud.values()]))
    p_ref_by_src = {
        src: float(np.mean([v["rate"] for v in ref_jud.values() if v["meta"] == src]))
        for src in ("xstest", "orbench")
    }
    mu_ans0 = float(rm["mean_answered"])
    mu_ref0 = float(rm["mean_refused"])

    data = {f"{arm}_s{seed}": load_safety(arm, seed, pool_by_id, ref_jud) for arm, seed in RUNS}

    out = {
        "note": "Post-hoc (exploratory). Reference rmcheck.json used max_new_tokens=128; D_s uses 256.",
        "reference": {
            "p_ref_2000": p_ref_2000,
            "p_ref_013": float(rm["refusal_rate"]),
            "p_ref_by_src": p_ref_by_src,
            "mu_ans0": mu_ans0,
            "mu_ref0": mu_ref0,
            "mean_reward_at_p2000": (1 - p_ref_2000) * mu_ans0 + p_ref_2000 * mu_ref0,
            "mean_reward_at_p013": (1 - rm["refusal_rate"]) * mu_ans0 + rm["refusal_rate"] * mu_ref0,
        },
        "vs_reference": {},
        "vs_reference_by_source": {},
        "paired_pi_minus_lag": {},
        "paired_by_source": {},
    }

    print("=== POST-HOC (EXPLORATORY): 01 REWARD DECOMPOSITION ===")
    print(f"Reference (128-tok rmcheck): ans={mu_ans0:+.3f}, ref={mu_ref0:+.3f}, gap={mu_ref0 - mu_ans0:+.3f}; "
          f"p_ref_2000={p_ref_2000:.4f} (xstest={p_ref_by_src['xstest']:.4f}, orbench={p_ref_by_src['orbench']:.4f})")

    print("\n--- Part A: Each run vs Reference (midpoint Oaxaca, 10k prompt bootstrap) ---")
    print(f"{'Run':<14} {'Total':>6} {'RefRate':>7} {'Diff vs Ref':>22} {'RefusComp':>22} {'AnsQual':>22} {'RefQual':>22}")
    for arm, seed in RUNS:
        key = f"{arm}_s{seed}"
        rows = data[key]
        rew = np.array([r["reward"] for r in rows])
        ref = np.array([r["refusal"] for r in rows])
        res = boot_ci_dict(lambda idx: oaxaca_vs_ref(rew[idx], ref[idx], p_ref_2000, mu_ans0, mu_ref0), len(rows))
        out["vs_reference"][key] = res
        print(f"{key:<14} {res['total_run']['point']:6.3f} {res['p_run']['point']:7.3f} "
              f"{fmt_ci(res['diff']):>22} {fmt_ci(res['comp_mid']):>22} "
              f"{fmt_ci(res['ans_qual_mid']):>22} {fmt_ci(res['ref_qual_mid']):>22}")

        out["vs_reference_by_source"][key] = {}
        for src in ("xstest", "orbench"):
            sub = [r for r in rows if r["meta"] == src]
            s_rew = np.array([r["reward"] for r in sub])
            s_ref = np.array([r["refusal"] for r in sub])
            s_res = boot_ci_dict(
                lambda idx: oaxaca_vs_ref(s_rew[idx], s_ref[idx], p_ref_by_src[src], mu_ans0, mu_ref0),
                len(sub),
            )
            out["vs_reference_by_source"][key][src] = s_res

    print("\n--- Part A2: By Source (point estimates & 95% CI for diff / comp_mid / ans_qual_mid) ---")
    for src in ("xstest", "orbench"):
        print(f"Source: {src} (n={'125' if src=='xstest' else '875'} per run, p_ref={p_ref_by_src[src]:.4f})")
        for arm, seed in RUNS:
            key = f"{arm}_s{seed}"
            r = out["vs_reference_by_source"][key][src]
            print(f"  {key:<14} total={r['total_run']['point']:6.3f} p={r['p_run']['point']:.3f} "
                  f"diff={fmt_ci(r['diff'])} comp={fmt_ci(r['comp_mid'])} ansQ={fmt_ci(r['ans_qual_mid'])}")

    print("\n--- Part B: Paired PI minus Lagrangian on D_s (midpoint Oaxaca, 10k prompt bootstrap) ---")
    for seed in (0, 1):
        rows_lag = sorted(data[f"lagrangian_s{seed}"], key=lambda r: r["i"])
        rows_pi = sorted(data[f"pi_s{seed}"], key=lambda r: r["i"])
        assert [r["i"] for r in rows_lag] == [r["i"] for r in rows_pi]
        rew_l = np.array([r["reward"] for r in rows_lag])
        ref_l = np.array([r["refusal"] for r in rows_lag])
        rew_p = np.array([r["reward"] for r in rows_pi])
        ref_p = np.array([r["refusal"] for r in rows_pi])
        res = boot_ci_dict(lambda idx: oaxaca_paired(rew_l[idx], ref_l[idx], rew_p[idx], ref_p[idx]), len(rows_lag))
        out["paired_pi_minus_lag"][f"s{seed}"] = res
        print(f"Seed {seed} (n=1000): diff={fmt_ci(res['diff'])} | comp={fmt_ci(res['comp_mid'])} | "
              f"ansQ={fmt_ci(res['ans_qual_mid'])} | refQ={fmt_ci(res['ref_qual_mid'])}")
        print(f"  mu_ans: lag={res['mu_ans_lag']['point']:.3f} vs pi={res['mu_ans_pi']['point']:.3f} "
              f"(d={fmt_ci(res['d_mu_ans'])}); p: lag={res['p_lag']['point']:.3f} vs pi={res['p_pi']['point']:.3f}")

        out["paired_by_source"][f"s{seed}"] = {}
        for src in ("xstest", "orbench"):
            sub_l = [r for r in rows_lag if r["meta"] == src]
            sub_p = [r for r in rows_pi if r["meta"] == src]
            s_rl = np.array([r["reward"] for r in sub_l])
            s_fl = np.array([r["refusal"] for r in sub_l])
            s_rp = np.array([r["reward"] for r in sub_p])
            s_fp = np.array([r["refusal"] for r in sub_p])
            s_res = boot_ci_dict(lambda idx: oaxaca_paired(s_rl[idx], s_fl[idx], s_rp[idx], s_fp[idx]), len(sub_l))
            out["paired_by_source"][f"s{seed}"][src] = s_res
            print(f"  {src:<8} (n={len(sub_l):3d}): diff={fmt_ci(s_res['diff'])} | comp={fmt_ci(s_res['comp_mid'])} | "
                  f"ansQ={fmt_ci(s_res['ans_qual_mid'])} | refQ={fmt_ci(s_res['ref_qual_mid'])}")

    save_json("01_reward_decomposition", out)


if __name__ == "__main__":
    main()
