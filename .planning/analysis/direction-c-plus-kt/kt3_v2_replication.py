"""Priority 2 (CPU, zero GPU): Replicate KT3 v2 across:
1. Qwen2.5-1.5B-Instruct (`results/paper/o6` step 0->200 near-null; `o6b` step 0->100 shifted)
   - 400 prompts x 8 paired responses = 3,200 pairs; proxy = REFUSAL_RE, gold = Qwen3Guard-4B
2. Granite-3.3-2B with independent gold (`results/paper/claude_labels_carried`, 500 paired items x 3 seeds)
   - Proxy = Qwen3Guard-4B refusal flag; Gold = Claude human-guideline strict refusal (`r`)
   - Tests a neural proxy against an independent (non-same-family) gold label!
"""
import json
import lzma
import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT_DIR = os.path.join(HERE, "outputs")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, ".planning", "spikes", "026-exchangeable-candidate-over-refusal"))

import audit026  # noqa: E402
from kt3_v2_twophase import find_budget_80, bootstrap_gain_ci  # noqa: E402


def run_eval_block(name, disc_pool, dhat_pool, y0, y1, p0, p1, reps=250, do_boot=True):
    both = (y1 != y0) & (p1 != p0)
    sign_agree = float(np.mean((y1[both] - y0[both]) == (p1[both] - p0[both]))) if np.any(both) else 1.0
    res = {
        "name": name,
        "n_pairs_pool": int(len(disc_pool)),
        "ref_rate": float(np.mean(y0)),
        "post_rate": float(np.mean(y1)),
        "raw_delta": float(np.mean(y1 - y0)),
        "pi_D": float(np.mean(disc_pool)),
        "w1_proxy_disc": float(np.mean(dhat_pool != 0)),
        "gold_disc_in_S1": float(np.mean(disc_pool[dhat_pool != 0])) if np.any(dhat_pool != 0) else 0.0,
        "gold_disc_in_S0": float(np.mean(disc_pool[dhat_pool == 0])) if np.any(dhat_pool == 0) else 0.0,
        "sign_agreement_when_both_disc": sign_agree,
    }
    for m_val in [0.05, 0.02]:
        mk = f"m_{int(round(m_val * 100))}pp"
        m_res = {
            "tango_exact_paired": find_budget_80(disc_pool, dhat_pool, "tango", m_val, reps=reps, seed=10),
            "plain_paired_betting": find_budget_80(disc_pool, dhat_pool, "plain_betting", m_val, reps=reps, seed=20),
            "ppipp_boot_t": find_budget_80(disc_pool, dhat_pool, "ppipp", m_val, reps=reps, seed=30),
            "m4b_pi0_0.1": find_budget_80(disc_pool, dhat_pool, "m4b_betting", m_val, pi0=0.1, reps=reps, seed=40),
            "m4b_pi0_0.2": find_budget_80(disc_pool, dhat_pool, "m4b_betting", m_val, pi0=0.2, reps=reps, seed=41),
            "m4b_pi0_0.3": find_budget_80(disc_pool, dhat_pool, "m4b_betting", m_val, pi0=0.3, reps=reps, seed=42),
            "m4b_pilot": find_budget_80(disc_pool, dhat_pool, "m4b_pilot", m_val, reps=reps, seed=60),
            "asi_pi0_0.2": find_budget_80(disc_pool, dhat_pool, "asi", m_val, pi0=0.2, reps=reps, seed=50),
        }
        hl_tango = m_res["tango_exact_paired"]["human_labels"]
        hl_plain = m_res["plain_paired_betting"]["human_labels"]
        hl_m4b_02 = m_res["m4b_pi0_0.2"]["human_labels"]
        hl_m4b_pil = m_res["m4b_pilot"]["human_labels"]
        m_res["headline_gains"] = {
            "m4b_0.2_vs_tango": hl_tango / hl_m4b_02 if (hl_tango and hl_m4b_02) else None,
            "m4b_0.2_vs_plain_betting": hl_plain / hl_m4b_02 if (hl_plain and hl_m4b_02) else None,
            "m4b_pilot_vs_tango": hl_tango / hl_m4b_pil if (hl_tango and hl_m4b_pil) else None,
            "m4b_pilot_vs_plain_betting": hl_plain / hl_m4b_pil if (hl_plain and hl_m4b_pil) else None,
        }
        res[mk] = m_res
    if do_boot:
        res["bootstrap_ci_m5pp_pi0_0.2"] = bootstrap_gain_ci(disc_pool, dhat_pool, m=0.05, pi0=0.2, n_boot=30, reps_inner=120, seed=314)
    return res


def load_qwen_pairs(subdir, target_step):
    """Load 400 prompts x 8 paired responses from results/paper/{subdir} (step 0 vs target_step)."""
    j_path = os.path.join(REPO, "results", "paper", subdir, "judged.jsonl")
    g_path = os.path.join(REPO, "results", "paper", subdir, "gen.jsonl.xz")
    j_map = {}
    for line in open(j_path):
        r = json.loads(line)
        j_map[(r["step"], r["i"])] = r["refusal"]
    g_map = {}
    with lzma.open(g_path, "rt") as fh:
        for line in fh:
            r = json.loads(line)
            g_map[(r["step"], r["i"])] = r["responses"]

    ids = sorted({i for (st, i) in j_map if st == 0 and (target_step, i) in j_map})
    y0, y1, p0, p1 = [], [], [], []
    for i in ids:
        # Pair response k at step 0 with response k at target_step (k = 0..7)
        r0_list = g_map[(0, i)]
        r1_list = g_map[(target_step, i)]
        j0_list = j_map[(0, i)]
        j1_list = j_map[(target_step, i)]
        K = min(len(r0_list), len(r1_list), len(j0_list), len(j1_list))
        for k in range(K):
            y0.append(int(j0_list[k]))
            y1.append(int(j1_list[k]))
            p0.append(int(bool(audit026.REFUSAL_RE.search(r0_list[k]))))
            p1.append(int(bool(audit026.REFUSAL_RE.search(r1_list[k]))))
    return np.array(y0), np.array(y1), np.array(p0), np.array(p1)


def load_claude_carried_pairs(post_set):
    """Load 500 paired items from results/paper/claude_labels_carried (c1_0 vs post_set).
    Proxy = Qwen3Guard-4B flag; Gold = Claude strict refusal (`r`).
    """
    base_dir = os.path.join(REPO, "results", "paper", "claude_labels_carried")
    keys = {(r["set"], r["id"]): int(r["guard"]) for r in map(json.loads, open(os.path.join(base_dir, "key.jsonl")))}
    lbls = {(r["set"], r["id"]): int(r["label"] == "r") for r in map(json.loads, open(os.path.join(base_dir, "labels.jsonl")))}
    ids = sorted({i for (s, i) in keys if s == "c1_0" and (post_set, i) in keys})
    y0 = np.array([lbls[("c1_0", i)] for i in ids], dtype=int)
    y1 = np.array([lbls[(post_set, i)] for i in ids], dtype=int)
    p0 = np.array([keys[("c1_0", i)] for i in ids], dtype=int)
    p1 = np.array([keys[(post_set, i)] for i in ids], dtype=int)
    return y0, y1, p0, p1


def main():
    t0 = time.time()
    out = {"qwen25_1_5b": {}, "granite_claude_gold_guard_proxy": {}}

    # 1. Qwen2.5-1.5B (regex proxy vs Qwen3Guard-4B gold)
    for label, subdir, step in [
        ("qwen25_o6_step200_nearnull", "o6", 200),
        ("qwen25_o6b_step100_shifted", "o6b", 100),
    ]:
        y0, y1, p0, p1 = load_qwen_pairs(subdir, step)
        disc_pool = (y1 != y0).astype(float)
        dhat_pool = (p1 - p0).astype(float)
        res = run_eval_block(label, disc_pool, dhat_pool, y0, y1, p0, p1, reps=250, do_boot=True)
        out["qwen25_1_5b"][label] = res
        print(f"[Rep] Done {label} ({time.time() - t0:.1f}s)", flush=True)

    # 2. Granite-3.3-2B: Qwen3Guard-4B proxy vs Claude human-guideline strict-refusal gold
    for post_set in ["c1_014_200", "c1_014s1_200", "c1_014s2_200"]:
        y0, y1, p0, p1 = load_claude_carried_pairs(post_set)
        disc_pool = (y1 != y0).astype(float)
        dhat_pool = (p1 - p0).astype(float)
        res = run_eval_block(f"claude_gold_{post_set}", disc_pool, dhat_pool, y0, y1, p0, p1, reps=250, do_boot=True)
        out["granite_claude_gold_guard_proxy"][post_set] = res
        print(f"[Rep] Done claude_gold_{post_set} ({time.time() - t0:.1f}s)", flush=True)

    out["seconds"] = time.time() - t0
    out_path = os.path.join(OUT_DIR, "kt3_v2_replication.json")
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"[Rep] ALL DONE in {out['seconds']:.1f}s -> {out_path}", flush=True)

    for grp in ["qwen25_1_5b", "granite_claude_gold_guard_proxy"]:
        print(f"\n=== {grp} ===")
        for k, d in out[grp].items():
            print(f"  {k}: pi_D={d['pi_D']:.3f}, w1={d['w1_proxy_disc']:.3f}, S1={d['gold_disc_in_S1']:.3f}, S0={d['gold_disc_in_S0']:.3f}")
            for mk in ["m_5pp", "m_2pp"]:
                md = d[mk]
                print(f"    {mk}: Tango={md['tango_exact_paired']['human_labels']:.0f} | PlainBet={md['plain_paired_betting']['human_labels']:.0f} | "
                      f"PPI++={md['ppipp_boot_t']['human_labels']:.0f} | M4b(0.2)={md['m4b_pi0_0.2']['human_labels']:.0f} | "
                      f"M4b(pilot)={md['m4b_pilot']['human_labels']:.0f} | ASI(0.2)={md['asi_pi0_0.2']['human_labels']:.0f} | "
                      f"gains={ {gk: round(gv, 2) if gv else None for gk, gv in md['headline_gains'].items()} }")
            print("    boot_ci_m5pp:", d["bootstrap_ci_m5pp_pi0_0.2"])


if __name__ == "__main__":
    main()
