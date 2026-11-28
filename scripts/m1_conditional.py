"""Conditional miss rates of the bootstrap-t rows: P(U < p | a limit was returned). Not registered.

Added 2026-11-16 after an outside review of the workshop version. Reads the per-cell miss and no-limit shares
stored by scripts/m1_abstention_mc.py; no draw is redone. A cell is over if miss / (1 - no_limit) exceeds
delta + 2 se, with se from the draws that returned a limit. Writes results/paper/m1_conditional.md.

    python3 scripts/m1_conditional.py
"""
import json
import math
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ROWS = [("PPI++, bootstrap-t", ["017_boot"]),
        ("StratPPI estimator, bootstrap-t, proportional", ["p14_a_sboot_mid_0.05", "p14_b_sboot"]),
        ("cluster bootstrap-t by user task, AgentDojo", ["ad_t_user_a"]),
        ("pigeonhole bootstrap-t, AgentDojo, injection tasks fixed", ["tw_pig_t_a"])]


def main():
    g = json.load(open(os.path.join(ROOT, "results/paper/m1_abstention_mc.json")))["groups"]
    L = ["# Conditional miss rates given a limit (not registered)", "",
         "| bound | cells | cells with any no-limit | largest no-limit share | largest miss given a limit | cells over given a limit |",
         "|---|---|---|---|---|---|"]
    for name, groups in ROWS:
        cells = [c for k in groups for c in g[k]["cells"]]
        cond, over = [], 0
        for c in cells:
            keep = c["reps"] * (1 - c["no_limit"])
            m = c["miss"] / (1 - c["no_limit"])
            cond.append(m)
            over += m > c["delta"] + 2 * math.sqrt(c["delta"] * (1 - c["delta"]) / keep)
        L.append(f"| {name} | {len(cells)} | {sum(c['no_limit'] > 0 for c in cells)} | "
                 f"{max(c['no_limit'] for c in cells):.2f} | {max(cond):.3f} | {over} |")
    open(os.path.join(ROOT, "results/paper/m1_conditional.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
