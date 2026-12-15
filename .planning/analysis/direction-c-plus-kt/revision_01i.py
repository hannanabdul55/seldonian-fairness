"""Revision 01i: computations requested by the seventh independent review.

Adds sections X, Y, Z to outputs/revision_01.json (run after revision_01h.py).

X. Monte Carlo uncertainty of the finite-pool ExactLinear-BB v2 label budgets (overnight_08, proxy-ceiling ladder):
   power at each reported budget with R = 4000 replicates (with its Monte Carlo SE), and a re-estimated budget from
   a bisection that uses R = 2000 replicates per step and common random numbers across steps.
Y. The same for the ExactSigned3 budgets of review_01 (lag_s0 + WildGuard, pure D_s), plus a Monte Carlo size check
   of ExactSigned3 at m = 2pp at the review_01 null corners (R = 2000 per corner) at the 2pp budget.
Z. Tango-Exact (Pair + Chan-Exact) rejection probability at interior null points Delta > m, by exact enumeration,
   at every sample size used for the m = 5pp and m = 2pp budgets of Table 1 (extends section K, which covered n = 300).
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import revision_01  # noqa: E402,F401  (sets the spike import paths)
from overnight_01_ppipp_audit import load_all_7_settings  # noqa: E402
from overnight_08_exact_linear_v2 import exact_linear_bb_v2_rejects  # noqa: E402
from review_01_signed_3stratum import exact_3stratum_bb_rejects  # noqa: E402
from revision_01 import OUT, PairedExact  # noqa: E402

OUTD = os.path.join(HERE, "outputs")


def ladder_specs():
    settings_map = {n: (y0, y1, p0, p1) for n, y0, y1, p0, p1 in load_all_7_settings()}
    kt2 = {r["uid"]: r for r in map(json.loads, open(os.path.join(OUTD, "kt2_pairs.jsonl")))}
    wg = {r["uid"]: r for r in map(json.loads, open(os.path.join(OUTD, "kt2_wildguard_labels.jsonl")))}
    ben = [u for u, r in kt2.items() if r["group"] == "benign"]
    specs = []
    for name in ["claude_gold_c1_014_200", "qwen25_o6_s200", "granite026_lag_s0"]:
        specs.append((name,) + settings_map[name])
    for pol in ["lag_s0", "pi_s1"]:
        y0 = np.array([kt2[u]["ref"]["refusal"] for u in ben], dtype=int)
        y1 = np.array([kt2[u][f"{pol}_indep"]["refusal"] for u in ben], dtype=int)
        p0 = np.array([wg[u]["ref"]["wg_refusal"] for u in ben], dtype=int)
        p1 = np.array([wg[u][f"{pol}_indep"]["wg_refusal"] for u in ben], dtype=int)
        specs.append((f"wildguard_{pol}", y0, y1, p0, p1))
    rows = []
    for label, y0, y1, p0, p1 in specs:
        disc, s1m = (y1 != y0), (p1 != p0)
        w1 = float(np.mean(s1m))
        rows.append((label, w1, float(np.mean(disc[s1m])), float(np.mean(disc[~s1m]))))
    return rows


def el_power(n_pairs, w1, s1, s0, m, R, seed):
    rng = np.random.default_rng(seed)
    f1 = w1 / (w1 + (1.0 - w1) * 0.25)
    n1 = max(10, int(round(f1 * n_pairs)))
    n0 = max(10, n_pairs - n1)
    c1 = rng.multinomial(n1, [0.5 * s1, 0.5 * s1, 1.0 - s1], size=R)
    c0 = rng.multinomial(n0, [0.5 * s0, 0.5 * s0, 1.0 - s0], size=R)
    ok = sum(exact_linear_bb_v2_rejects(c1[i, 0], c1[i, 1], n1, c0[i, 0], c0[i, 1], n0, w1, m) for i in range(R))
    return ok / R


def bisect(power_fn, lo, hi):
    while power_fn(hi) < 0.80:
        lo, hi = hi, hi * 2
    while hi - lo > max(4, int(0.01 * lo)):
        mid = (lo + hi) // 2
        if power_fn(mid) >= 0.80:
            hi = mid
        else:
            lo = mid
    return hi


def section_x(out):
    lad = {r["label"]: r for r in json.load(open(os.path.join(OUTD, "overnight_08_exact_linear_v2.json")))["proxy_ceiling_ladder"]}
    rows = []
    for label, w1, s1, s0 in ladder_specs():
        for m, key in ((0.05, "exlin_fp_5pp"), (0.02, "exlin_fp_2pp")):
            rep_labels = lad[label][key]
            n_rep = rep_labels // 2
            pw = el_power(n_rep, w1, s1, s0, m, 4000, 11)
            se = math.sqrt(pw * (1 - pw) / 4000)
            n80 = bisect(lambda n: el_power(n, w1, s1, s0, m, 2000, 12), int(0.6 * n_rep), int(1.2 * n_rep))
            row = {"setting": label, "m": m, "reported_labels": rep_labels, "power_at_reported": round(pw, 4),
                   "power_se": round(se, 4), "reestimated_labels_R2000": 2 * n80,
                   "tango_exact_labels": lad[label]["chan_5pp" if m == 0.05 else "chan_2pp"]}
            rows.append(row)
            print(row, flush=True)
    out["X_exact_linear_budget_mc"] = {"note": "Finite-pool ExactLinear-BB v2, Delta = 0, pi0 = 0.25 allocation as in "
                                       "overnight_08; labels = 2 x pairs.", "rows": rows}


def signed3_setup():
    rv = json.load(open(os.path.join(OUTD, "review_01_signed_3stratum.json")))
    s3 = rv["pure_ds_ceilings"]["lag_s0"]["wildguard"]["strata_3"]
    w_side = 0.5 * (s3["-1"]["w"] + s3["1"]["w"])
    ws = (w_side, 1.0 - 2.0 * w_side, w_side)
    prec = 0.5 * (s3["-1"]["p10"] + s3["1"]["p01"])
    s0_disc = s3["0"]["p01"] + s3["0"]["p10"]
    sd_side, sd_0 = math.sqrt(prec * (1 - prec)), math.sqrt(s0_disc)
    f_side = (w_side * sd_side) / (2 * w_side * sd_side + ws[1] * sd_0)
    return rv, ws, prec, s0_disc, f_side


def s3_ns(n, f_side):
    n_s = max(12, int(round(f_side * n)))
    return (n_s, max(20, n - 2 * n_s), n_s)


def s3_reject_rate(n, ps, ws, f_side, m, R, seed):
    rng = np.random.default_rng(seed)
    ns = s3_ns(n, f_side)
    cs = [rng.multinomial(k, [p[0], p[1], 1 - p[0] - p[1]], size=R) for k, p in zip(ns, ps)]
    ok = sum(exact_3stratum_bb_rejects([(c[i, 0], c[i, 1]) for c in cs], ns, ws, m) for i in range(R))
    return ok / R


def section_y(out):
    rv, ws, prec, s0, f_side = signed3_setup()
    alt = [(0.0, prec), (0.5 * s0, 0.5 * s0), (prec, 0.0)]
    rows = []
    for r in rv["signed_3stratum_exact_test"]:
        m = 0.05 if r["margin"] == "m5pp" else 0.02
        n_rep = r["exact_3stratum_fp_hl"] // 2
        pw = s3_reject_rate(n_rep, alt, ws, f_side, m, 2000, 21)
        n80 = bisect(lambda n: s3_reject_rate(n, alt, ws, f_side, m, 1000, 22), int(0.6 * n_rep), int(1.2 * n_rep))
        row = {"margin": r["margin"], "reported_labels": r["exact_3stratum_fp_hl"], "power_at_reported": round(pw, 4),
               "power_se": round(math.sqrt(pw * (1 - pw) / 2000), 4), "reestimated_labels_R1000": 2 * n80,
               "chan_exact_labels_mc": r["chan_exact_hl"]}
        rows.append(row)
        print(row, flush=True)
    # size at 2pp corners, at the 2pp reported budget
    m = 0.02
    n2 = next(r for r in rv["signed_3stratum_exact_test"] if r["margin"] == "m2pp")["exact_3stratum_fp_hl"] // 2
    corners = {}
    for label, th, dl in [
        ("S0_holds_all", (prec, s0 + 0.08, prec), (0.0, 0.0)),
        ("S0_holds_all_lowtheta", (prec, 0.10, prec), (0.0, 0.0)),
        ("Sminus_regresses", (prec, s0, prec), (prec, -prec)),
        ("Splus_max_Sminus_min", (0.6, s0, 0.6), (-0.6, 0.6)),
        ("high_theta_everywhere", (0.9, 0.3, 0.9), (0.0, 0.0)),
    ]:
        d_m1, d_p1 = dl
        d0 = (m - ws[0] * d_m1 - ws[2] * d_p1) / ws[1]
        th = list(th)
        if abs(d0) > th[1]:
            th[1] = min(1.0, abs(d0) + 0.02)
        ps = [((th[0] + d_m1) / 2, (th[0] - d_m1) / 2), ((th[1] + d0) / 2, (th[1] - d0) / 2),
              ((th[2] + d_p1) / 2, (th[2] - d_p1) / 2)]
        if any(min(p) < 0 for p in ps):
            continue
        rr = s3_reject_rate(n2, ps, ws, f_side, m, 2000, 23)
        corners[label] = {"reject_rate": rr, "mc_se": round(math.sqrt(max(rr, 1e-4) * (1 - rr) / 2000), 4)}
        print("2pp corner", label, corners[label], flush=True)
    out["Y_signed3_budget_mc_and_2pp_size"] = {"budgets": rows, "size_2pp_corners_n": n2, "size_2pp_corners": corners}


def section_z(out):
    C = out["C_D_exact_sample_sizes_and_size"]
    ns = {0.05: {100, 200, 300, 400, 800}, 0.02: set()}
    for row in C.values():
        ns[0.05].add(row["m5pp"]["chan_exact_labels"] // 2)
        ns[0.02].add(row["m2pp"]["chan_exact_labels"] // 2)
    res = []
    for m, nset in ns.items():
        for n in sorted(nset):
            eng = PairedExact(n, m, n_theta=201 if n > 1000 else 401)
            reg = eng.reject_chan()
            worst, where = 0.0, None
            for d in (m + 0.01, m + 0.03, m + 0.05, m + 0.10):
                for t in np.linspace(d, 1.0, 80):
                    v = eng.prob(reg, (t + d) / 2, (t - d) / 2)
                    if v > worst:
                        worst, where = v, (round(d, 3), round(float(t), 3))
            row = {"m": m, "n": n, "interior_max_reject_prob": round(worst, 5), "at_delta_theta": where}
            res.append(row)
            print(row, flush=True)
    out["Z_tango_exact_interior_nulls"] = res


def main():
    out = json.load(open(OUT))
    for fn in (section_z, section_y, section_x):
        fn(out)
        with open(OUT, "w") as fh:
            json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
