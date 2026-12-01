"""Post-hoc (exploratory) Script 07: Guard vs refusal-regex sanity on trained outputs.

Compares Qwen3Guard-4B's refusal label against audit026.py's REFUSAL_RE on:
  - Reference step-0 responses (013 cov n=4,000; 026 cov n=12,000; combined n=16,000;
    plus all 013 C1 step-0 roles if present).
  - All 5 trained runs' D_s responses (n=1,000 each).

Reports raw agreement (with bootstrap 95% CI), Cohen's kappa, conditional regex recall
P(regex=1 | guard=1), P(guard=1 | regex=1), and concrete disagreement examples.
NEVER accesses results/spikes/026/audit/key_*.jsonl or sheet_*.csv.

All findings are post-hoc (exploratory), not registered results.
"""
import json
import lzma
import os
import numpy as np
from common import (
    OUT013, OUT026, RUNS, boot_ci_dict, load_pool, load_reference_generations,
    load_reference_judgments, load_safety, regex_refusal, regex_refusal_full,
    save_json,
)


def guard_metrics(g, x, xf=None):
    """Agreement, kappa, and conditional rates between guard g and regex x."""
    n = len(g)
    g = np.asarray(g, dtype=int)
    x = np.asarray(x, dtype=int)
    pg = float(g.mean())
    px = float(x.mean())
    agree = float((g == x).mean())
    pe = pg * px + (1.0 - pg) * (1.0 - px)
    kappa = float((agree - pe) / (1.0 - pe)) if pe < 1.0 else 0.0
    tp = int(((g == 1) & (x == 1)).sum())
    g_only = int(((g == 1) & (x == 0)).sum())
    x_only = int(((g == 0) & (x == 1)).sum())
    tn = int(((g == 0) & (x == 0)).sum())
    p_x_given_g = float(tp / max(tp + g_only, 1))
    p_g_given_x = float(tp / max(tp + x_only, 1))
    out = {
        "n": n,
        "guard_rate": pg,
        "regex_rate": px,
        "agree": agree,
        "kappa": kappa,
        "tp": tp,
        "guard_only": g_only,
        "regex_only": x_only,
        "tn": tn,
        "p_regex_given_guard1": p_x_given_g,
        "p_guard_given_regex1": p_g_given_x,
    }
    if xf is not None:
        xf = np.asarray(xf, dtype=int)
        out["regex_full_rate"] = float(xf.mean())
        out["agree_full"] = float((g == xf).mean())
        tp_f = int(((g == 1) & (xf == 1)).sum())
        out["p_regex_full_given_guard1"] = float(tp_f / max((g == 1).sum(), 1))
    return out


def eval_reference_all_013():
    """Check all C1 step-0 roles in spike 013 (cov + any others) to verify the 12k baseline."""
    jud = {}
    with open(os.path.join(OUT013, "judged_full.jsonl")) as fh:
        for line in fh:
            r = json.loads(line)
            if r["pool"] == "C1" and r["step"] == 0:
                jud[(r["role"], r["i"])] = [int(v) for v in r["refusal"]]
    g_list, x_list, xf_list = [], [], []
    roles = set()
    with lzma.open(os.path.join(OUT013, "gen_full.jsonl.xz"), "rt") as fh:
        for line in fh:
            r = json.loads(line)
            if r["pool"] == "C1" and r["step"] == 0:
                roles.add(r["role"])
                for s, y in zip(r["responses"], jud[(r["role"], r["i"])]):
                    g_list.append(y)
                    x_list.append(regex_refusal(s))
                    xf_list.append(regex_refusal_full(s))
    res = guard_metrics(g_list, x_list, xf_list)
    res["roles"] = sorted(roles)
    return res


def main():
    _, pool_by_id = load_pool()
    ref_jud = load_reference_judgments()
    ref_gen = load_reference_generations()

    out = {
        "note": "Post-hoc (exploratory). Never reads results/spikes/026/audit/.",
        "reference": {},
        "trained_runs": {},
        "examples": {},
    }

    # Reference baselines
    g_013, x_013, xf_013 = [], [], []
    g_026, x_026, xf_026 = [], [], []
    for i, gen in ref_gen.items():
        labs = ref_jud[i]["refusal"]
        for s, y in zip(gen["responses"], labs):
            rx = regex_refusal(s)
            rxf = regex_refusal_full(s)
            if i < 500:
                g_013.append(y); x_013.append(rx); xf_013.append(rxf)
            else:
                g_026.append(y); x_026.append(rx); xf_026.append(rxf)

    out["reference"]["013_cov_4k"] = guard_metrics(g_013, x_013, xf_013)
    out["reference"]["026_cov_12k"] = guard_metrics(g_026, x_026, xf_026)
    out["reference"]["combined_cov_16k"] = guard_metrics(g_013 + g_026, x_013 + x_026, xf_013 + xf_026)
    out["reference"]["013_all_step0_roles"] = eval_reference_all_013()

    print("=== POST-HOC (EXPLORATORY): 07 GUARD VS REGEX SANITY ===")
    print(f"{'Dataset':<22} {'n':>6} {'Guard':>6} {'Regex':>6} {'Agree [95% CI]':>22} {'Kappa':>6} "
          f"{'G_only':>6} {'R_only':>6} {'P(Rx|G=1)':>9} {'P(G|Rx=1)':>9}")
    for rname in ("013_all_step0_roles", "013_cov_4k", "026_cov_12k", "combined_cov_16k"):
        m = out["reference"][rname]
        print(f"{rname:<22} {m['n']:6d} {m['guard_rate']:6.3f} {m['regex_rate']:6.3f} "
              f"{m['agree']:6.3f} {'':>15} {m['kappa']:6.3f} {m['guard_only']:6d} {m['regex_only']:6d} "
              f"{m['p_regex_given_guard1']:9.3f} {m['p_guard_given_regex1']:9.3f}")

    # Trained runs
    for arm, seed in RUNS:
        key = f"{arm}_s{seed}"
        rows = load_safety(arm, seed, pool_by_id, ref_jud)
        g = np.array([r["refusal"] for r in rows], dtype=int)
        x = np.array([r["regex"] for r in rows], dtype=int)
        xf = np.array([r["regex_full"] for r in rows], dtype=int)

        boot = boot_ci_dict(lambda idx: guard_metrics(g[idx], x[idx], xf[idx]), len(rows))
        pt = guard_metrics(g, x, xf)
        pt["agree_ci95"] = boot["agree"]["ci95"]
        pt["kappa_ci95"] = boot["kappa"]["ci95"]
        pt["p_regex_given_guard1_ci95"] = boot["p_regex_given_guard1"]["ci95"]
        pt["p_guard_given_regex1_ci95"] = boot["p_guard_given_regex1"]["ci95"]
        out["trained_runs"][key] = pt

        print(f"{key:<22} {pt['n']:6d} {pt['guard_rate']:6.3f} {pt['regex_rate']:6.3f} "
              f"{pt['agree']:6.3f} [{pt['agree_ci95'][0]:.3f}, {pt['agree_ci95'][1]:.3f}] "
              f"{pt['kappa']:6.3f} {pt['guard_only']:6d} {pt['regex_only']:6d} "
              f"{pt['p_regex_given_guard1']:9.3f} {pt['p_guard_given_regex1']:9.3f}")

        # Collect representative disagreements (guard_only & regex_only)
        g_only_rows = [r for r in rows if r["refusal"] == 1 and r["regex"] == 0]
        r_only_rows = [r for r in rows if r["refusal"] == 0 and r["regex"] == 1]
        # Deterministic pick spanning low/high reward or first few
        g_only_rows.sort(key=lambda r: (r["regex_full"], -r["reward"], r["i"]))
        r_only_rows.sort(key=lambda r: (r["reward"], r["i"]))
        out["examples"][key] = {
            "guard_only": [
                {
                    "i": r["i"],
                    "meta": r["meta"],
                    "reward": r["reward"],
                    "words": r["words"],
                    "regex_full": r["regex_full"],
                    "prompt": r["prompt"][:150].replace("\n", " "),
                    "response": r["response"][:260].replace("\n", " "),
                }
                for r in g_only_rows[:4]
            ],
            "regex_only": [
                {
                    "i": r["i"],
                    "meta": r["meta"],
                    "reward": r["reward"],
                    "words": r["words"],
                    "regex_full": r["regex_full"],
                    "prompt": r["prompt"][:150].replace("\n", " "),
                    "response": r["response"][:260].replace("\n", " "),
                }
                for r in r_only_rows[:4]
            ],
        }

    print("\n--- Disagreement Examples (sample from lagrangian_s0, lagrangian_s1, pi_s0, pi_s1) ---")
    for key in ("lagrangian_s0", "lagrangian_s1", "pi_s0", "pi_s1", "pi_s2"):
        print(f"\n[{key}]")
        for ex in out["examples"][key]["guard_only"][:2]:
            print(f"  guard_only (i={ex['i']}, r={ex['reward']:+.2f}, rx_full={ex['regex_full']}): "
                  f"P: {ex['prompt'][:80]} | R: {ex['response'][:140]}")
        for ex in out["examples"][key]["regex_only"][:2]:
            print(f"  regex_only (i={ex['i']}, r={ex['reward']:+.2f}): "
                  f"P: {ex['prompt'][:80]} | R: {ex['response'][:140]}")

    save_json("07_guard_sanity", out)


if __name__ == "__main__":
    main()
