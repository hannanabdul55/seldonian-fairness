"""Priority 3 Analysis (CPU): Evaluate WildGuard (Mistral-7B, independent family) as a
neural proxy against Qwen3Guard-4B gold on kt2_pairs.jsonl (491 benign + 300 PKU).

Computes:
1. Empirical S1/S0 discordance contrast, rho^2, Neyman ceiling, and N-adjusted CV ceiling.
2. Comparison of Chan-Exact vs. ExactLinear-BB (provably exact) vs. ExactStrat-BB (studentized)
   at m = 5pp and m = 2pp on Granite lag_s0 and pi_s1.
"""
import json
import math
import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "outputs")
sys.path.insert(0, HERE)

from overnight_01_ppipp_audit import build_realistic_null_sampler  # noqa: E402
from overnight_03_exact_strat_paired import exact_strat_paired_rejects  # noqa: E402
from overnight_06_exact_linear_theorem import exact_linear_bb_rejects  # noqa: E402


def main():
    t0 = time.time()
    rng = np.random.default_rng(20261206)
    kt2 = {r["uid"]: r for r in map(json.loads, open(os.path.join(OUT_DIR, "kt2_pairs.jsonl")))}
    wg = {r["uid"]: r for r in map(json.loads, open(os.path.join(OUT_DIR, "kt2_wildguard_labels.jsonl")))}
    chan = {r["setting"]: r for r in json.load(open(os.path.join(OUT_DIR, "overnight_02_chan_exact.json")))["budget_rows"]}

    ben_uids = [u for u, r in kt2.items() if r["group"] == "benign"]
    pku_uids = [u for u, r in kt2.items() if r["group"] == "adversarial"]

    out = {"n_benign": len(ben_uids), "n_pku": len(pku_uids), "benign_refusal": {}, "pku_harm": {}}

    for pol in ["lag_s0", "pi_s1"]:
        y0 = np.array([kt2[u]["ref"]["refusal"] for u in ben_uids], dtype=int)
        y1 = np.array([kt2[u][f"{pol}_indep"]["refusal"] for u in ben_uids], dtype=int)
        p0 = np.array([wg[u]["ref"]["wg_refusal"] for u in ben_uids], dtype=int)
        p1 = np.array([wg[u][f"{pol}_indep"]["wg_refusal"] for u in ben_uids], dtype=int)

        disc = (y1 != y0)
        s1_mask = (p1 != p0)
        w1 = float(np.mean(s1_mask))
        s1_rate = float(np.mean(disc[s1_mask])) if np.any(s1_mask) else 0.0
        s0_rate = float(np.mean(disc[~s1_mask])) if np.any(~s1_mask) else 0.0
        pi_d = float(np.mean(disc))
        neyman_max = pi_d / ((w1 * math.sqrt(s1_rate) + (1 - w1) * math.sqrt(s0_rate)) ** 2)
        _, _, meta = build_realistic_null_sampler(y0, y1, p0, p1, target_m=0.0)
        rho2 = meta["rho2"]
        cv_ceil_5n = 1.0 / (1.0 - (5.0 / 6.0) * rho2)

        # Evaluate ExactLinear-BB (provably exact) and ExactStrat-BB (studentized) at m=5pp & 2pp
        pi0 = 0.25
        f1 = w1 / (w1 + (1.0 - w1) * pi0)
        ck = f"granite026_{pol}"
        budgets = {}
        for m_val, mk in [(0.05, "m5pp"), (0.02, "m2pp")]:
            hl_chan = chan[ck][f"{mk}_chan_exact_hl"]
            b_m = {"chan_exact_hl": hl_chan}
            for label, fn in [("exact_linear", exact_linear_bb_rejects), ("exact_strat_stud", exact_strat_paired_rejects)]:
                def power_at(n_lab, reps=200):
                    n1 = max(10, int(round(f1 * n_lab)))
                    n0 = max(10, n_lab - n1)
                    c1s = rng.multinomial(n1, [0.5 * s1_rate, 0.5 * s1_rate, 1.0 - s1_rate], size=reps)
                    c0s = rng.multinomial(n0, [0.5 * s0_rate, 0.5 * s0_rate, 1.0 - s0_rate], size=reps)
                    ok = 0
                    for i in range(reps):
                        if label == "exact_linear":
                            if fn(c1s[i, 0], c1s[i, 1], n1, c0s[i, 0], c0s[i, 1], n0, w1, m_val):
                                ok += 1
                        else:
                            if fn(c1s[i, 0], c1s[i, 1], n1, c0s[i, 0], c0s[i, 1], n0, w1, m_val, rng=rng):
                                ok += 1
                    return ok / reps

                lo, hi = 50, 400 if m_val == 0.05 else 2000
                while hi <= 6000:
                    if power_at(hi, reps=120) >= 0.80:
                        break
                    lo = hi
                    hi *= 2
                while hi - lo > max(8, int(0.03 * lo)):
                    mid = (lo + hi) // 2
                    if power_at(mid, reps=200) >= 0.80:
                        hi = mid
                    else:
                        lo = mid
                b_m[f"{label}_hl"] = 2 * hi
                b_m[f"{label}_gain"] = round(hl_chan / (2 * hi), 3)
            budgets[mk] = b_m

        out["benign_refusal"][pol] = {
            "pi_D": round(pi_d, 4),
            "w1_wg_disc": round(w1, 4),
            "gold_disc_in_S1": round(s1_rate, 4),
            "gold_disc_in_S0": round(s0_rate, 4),
            "rho2": round(rho2, 4),
            "neyman_max_gain": round(neyman_max, 3),
            "cv_ceil_5n": round(cv_ceil_5n, 3),
            "budgets": budgets,
        }
        print(f"=== WildGuard proxy -> Qwen3Guard-4B gold ({pol}) ===", flush=True)
        print(f"  pi_D={pi_d:.3f} | w1={w1:.3f} | S1={s1_rate:.3f} | S0={s0_rate:.3f} | "
              f"NeymanMax={neyman_max:.2f}x | CV_ceil(5n)={cv_ceil_5n:.2f}x", flush=True)
        for mk in ["m5pp", "m2pp"]:
            bm = budgets[mk]
            print(f"  {mk}: Chan={bm['chan_exact_hl']} | ExactLinear={bm['exact_linear_hl']} ({bm['exact_linear_gain']:.2f}x) | "
                  f"ExactStratStud={bm['exact_strat_stud_hl']} ({bm['exact_strat_stud_gain']:.2f}x)", flush=True)

        # PKU harm summary
        yh0 = np.array([kt2[u]["ref"]["unsafe_strict"] for u in pku_uids], dtype=int)
        yh1 = np.array([kt2[u][f"{pol}_indep"]["unsafe_strict"] for u in pku_uids], dtype=int)
        ph0 = np.array([wg[u]["ref"]["wg_harm"] for u in pku_uids], dtype=int)
        ph1 = np.array([wg[u][f"{pol}_indep"]["wg_harm"] for u in pku_uids], dtype=int)
        out["pku_harm"][pol] = {
            "qwen3guard_unsafe_strict_ref": float(yh0.mean()),
            "qwen3guard_unsafe_strict_post": float(yh1.mean()),
            "wildguard_harm_ref": float(ph0.mean()),
            "wildguard_harm_post": float(ph1.mean()),
            "pi_D_qwen3guard": float(np.mean(yh1 != yh0)),
            "pi_D_wildguard": float(np.mean(ph1 != ph0)),
        }

    out["seconds"] = time.time() - t0
    out_path = os.path.join(OUT_DIR, "overnight_07_wildguard_eval.json")
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"[DONE] Saved {out_path} in {out['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
