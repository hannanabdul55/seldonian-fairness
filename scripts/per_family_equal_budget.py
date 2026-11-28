"""Per-family guarantee: equal labels per family at a fixed budget, and uniform's n80 on a fine grid.

NOT registered. Added 2026-11-16 after an outside review asked why the workshop paper's Table 3 left
"equal per family" blank at 600 and 1,000 labels. Same plasmode, decision rule and Clopper-Pearson at
delta/K as scripts/per_family_cert.py and scripts/per_family_rule_f.py. Writes
results/per_family_equal/{equal.json,report.md}.

    .venv/bin/python -I scripts/per_family_equal_budget.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import per_family_cert as P  # noqa: E402
from per_family_rule_f import BUDGETS  # noqa: E402
from twin_stage_a import load  # noqa: E402

OUT = "results/per_family_equal"
FINE = list(range(2000, 7001, 250))     # fine grid for n80 of the fixed designs, primary cell only


def fixed(pool, tau, design, n, rng, nrun):
    a, eps = P.DELTA / pool.K, P.EPS_FRAC * tau
    nk = rng.multinomial(n, pool.W, size=nrun) if design == "U" else np.full((nrun, pool.K), n // pool.K)
    s = np.array([[pool.draw(rng, k, nk[r, k]) for k in range(pool.K)] for r in range(nrun)])
    d = P.decide(P.cp_upper(s, nk, a), P.cp_lower(s, nk, a), tau, eps, pool.B)
    return dict(resolved=float((d != P.OPEN).sum(1).mean()), p_all=float((d != P.OPEN).all(1).mean()),
                p_mis=float(P.misclassified(d, tau, pool.B).any(1).mean()))


def main():
    fam, n, nh_g, nh_u = load({"C2", "C3"})
    res = {}
    for lab, nh in (("gated", nh_g), ("ungated", nh_u)):
        pool = P.Pool(fam, nh / n)
        for tau in P.TAUS:
            rng = np.random.default_rng(31)
            cell = {"E": {b: fixed(pool, tau, "E", b, rng, P.NRUN) for b in BUDGETS}}
            if (lab, tau) == ("gated", 0.05):
                for des in ("U", "E"):
                    cell[des + "_fine"] = {m: fixed(pool, tau, des, m, rng, P.NRUN)["p_all"] for m in FINE}
            res[f"{lab}|{tau}"] = cell
            print(lab, tau, "done", flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "equal.json"), "w"), indent=1)
    L = ["# Per-family guarantee: equal labels per family at a budget (not registered)", "",
         "Added 2026-11-16 after an outside review. Clopper-Pearson at delta/K, 1000 runs per entry.", "",
         "## Mean families resolved (of 7), equal labels per family", "",
         "| label | tau | " + " | ".join(str(b) for b in BUDGETS) + " | max P(mis) |", "|---|---|" + "---|" * (len(BUDGETS) + 1)]
    for key, c in res.items():
        lab, tau = key.split("|")
        L.append(f"| {lab} | {tau} | " + " | ".join(f"{c['E'][b]['resolved']:.1f}" for b in BUDGETS)
                 + f" | {max(c['E'][b]['p_mis'] for b in BUDGETS):.3f} |")
    L += ["", "## Primary cell (gated, tau 0.05): P(all 7 resolved) on a fine grid", "", "| labels | uniform | equal |", "|---|---|---|"]
    p = res["gated|0.05"]
    for m in FINE:
        L.append(f"| {m} | {p['U_fine'][m]:.3f} | {p['E_fine'][m]:.3f} |")
    for des in ("U", "E"):
        n80 = next((m for m in FINE if p[des + "_fine"][m] >= 0.8), None)
        L.append(f"\nSmallest fine-grid budget with P(all resolved) >= 0.8, {des}: {n80}")
    open(os.path.join(OUT, "report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
