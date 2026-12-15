"""Revision 01g: PPI++ power questions from the fifth independent review.

Adds sections R and S to outputs/revision_01.json (run after revision_01e.py). All power runs use the
bootstrap-t of revision_01e.upper_bounds with B = 199 (as in section O); section N shows that B = 199 and
B = 999 give sizes within about 0.01 at these n.

R. PPI++ against HUMAN gold. Null and Delta = 0 laws are built from the 300 registered D_s(s0) pairs with
   A1's registered labels as gold and each judge (WildGuard, Qwen3Guard-4B, regex) as proxy, with the same
   construction as the automated-gold settings. Reports uncalibrated size at the calibrated n, and n for 80%
   power for oracle-calibrated PPI++, uncalibrated PPI++, and Tango-Exact.
S. A FEASIBLE calibration of PPI++. For each replicate, the null law is re-estimated from that replicate's own
   labeled pairs (proxy confusion rates and discordance, shifted to Delta = m, as in the sampler), the
   rejection threshold is set to the 5% quantile of the bootstrap-t upper bound over 400 simulated null
   samples from that estimate (capped at m), and the test rejects if the observed upper bound is below it.
   Size (at the true null law) and power (at Delta = 0) are estimated with 1,000 outer replicates at the
   oracle-calibrated n80 of each setting.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import revision_01 as R1  # noqa: E402  (sets the spike import paths)
from overnight_01_ppipp_audit import build_realistic_null_sampler, load_all_7_settings  # noqa: E402
from revision_01 import OUT, n80_bisect, paired_power  # noqa: E402
from revision_01e import DELTA, M, upper_bounds  # noqa: E402

HC = os.path.join(HERE, "human_cert")
B = 199


def human_settings():
    last = {}
    for line in open(os.path.join(HC, "labels_v2_ah.jsonl")):
        if line.strip():
            r = json.loads(line)
            last[r["item_id"]] = r["label"]
    ds = R1.assemble_pairs(last)
    y0, y1, _, _ = R1.primary_counts(ds)
    out = {}
    for key, name in (("wg_refusal", "WildGuard"), ("qg_refusal", "Qwen3Guard-4B"), ("regex_refusal", "regex")):
        p0 = np.array([p["ref"][key] for p in ds], dtype=int)
        p1 = np.array([p["lag_s0"][key] for p in ds], dtype=int)
        out[f"human_gold_lag_s0_{name}"] = (y0, y1, p0, p1)
    return out


def calibrated_power_row(name, y, rng, R_null=10000, R_alt=4000):
    o_null, p_null, meta = build_realistic_null_sampler(*y, target_m=M)
    o_alt, p_alt, meta_a = build_realistic_null_sampler(*y, target_m=0.0)
    th = meta_a["pi_D"]
    cache = {}

    def powers(n):
        if n not in cache:
            ub_n, _ = upper_bounds(p_null, o_null, R_null, n, B, rng)
            c = min(M, float(np.quantile(ub_n, DELTA, method="lower")))
            if np.mean(ub_n < c) > DELTA:
                c = np.nextafter(c, -np.inf)
            ub_a, _ = upper_bounds(p_alt, o_alt, R_alt, n, B, rng)
            cache[n] = (float(np.mean(ub_a < c)), float(np.mean(ub_a < M)), c, float(np.mean(ub_n < M)))
        return cache[n]

    n_cal = n80_bisect(lambda n: powers(n)[0], 40, 200)
    n_unc = n80_bisect(lambda n: powers(n)[1], 40, 200)
    n_te = n80_bisect(lambda n: paired_power(n, M, th, 0.0, "chan"), 40, 300)
    return {"setting": name, "pi_D": round(th, 4), "rho2": round(meta["rho2"], 3),
            "n80_ppipp_calibrated": n_cal, "n80_ppipp_uncalibrated": n_unc, "n80_tango_exact": n_te,
            "gain_calibrated_vs_te": round(n_te / n_cal, 3), "gain_uncalibrated_vs_te": round(n_te / n_unc, 3),
            "uncalibrated_size_at_n_cal": round(powers(n_cal)[3], 4)}


def null_law_from_counts(cnt, n, m):
    """Plug-in null law (same 9-cell layout as build_realistic_null_sampler) from one labeled sample."""
    disc = cnt[:6].sum()
    if disc > 0:
        p_match, p_miss, p_flip = (cnt[0] + cnt[3]) / disc, (cnt[1] + cnt[4]) / disc, (cnt[2] + cnt[5]) / disc
    else:
        p_match, p_miss, p_flip = 0.6, 0.4, 0.0
    conc = cnt[6:].sum()
    p_fa = (cnt[6] + cnt[8]) / conc if conc > 0 else 0.05
    theta = max(disc / n, m)
    p01, p10 = 0.5 * (theta + m), 0.5 * (theta - m)
    p00 = max(0.0, 1.0 - p01 - p10)
    probs = np.array([p01 * p_match, p01 * p_miss, p01 * p_flip,
                      p10 * p_match, p10 * p_miss, p10 * p_flip,
                      p00 * 0.5 * p_fa, p00 * (1 - p_fa), p00 * 0.5 * p_fa])
    return probs / probs.sum()


def feasible_row(name, y, n, rng, R_out=1000, R_in=400):
    res = {"setting": name, "n": n}
    for law, tgt in (("size", M), ("power", 0.0)):
        o, p, _ = build_realistic_null_sampler(*y, target_m=tgt)
        ub, _, cnt = upper_bounds(p, o, R_out, n, B, rng, return_counts=True)
        rej = 0
        for i in range(R_out):
            if not np.isfinite(ub[i]) or ub[i] >= M:
                continue
            p_hat = null_law_from_counts(cnt[i], n, M)
            ub_in, _ = upper_bounds(p_hat, o, R_in, n, B, rng)
            c = min(M, float(np.quantile(ub_in, DELTA, method="lower")))
            rej += int(ub[i] < c)
        res[law] = round(rej / R_out, 4)
        res[f"{law}_uncalibrated"] = round(float(np.mean(ub < M)), 4)
    print(res, flush=True)
    return res


def main():
    out = json.load(open(OUT))
    rng = np.random.default_rng(20261209)
    hs = human_settings()
    rows = []
    for name, y in hs.items():
        rows.append(calibrated_power_row(name, y, rng))
        print(rows[-1], flush=True)
    out["R_ppipp_human_gold"] = {
        "note": "As section O, with the 300 registered pairs, A1's registered labels as gold (u mapped worst-case) "
                "and each judge as proxy. B = 199.",
        "rows": rows,
    }
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    auto = {k: (a, b, c, d) for k, a, b, c, d in load_all_7_settings()}
    o_rows = {r["setting"]: r for r in out["O_ppipp_size_calibrated_power"]["rows"]}
    feas = []
    for name in ("granite026_lag_s0", "qwen25_o6_s200", "claude_gold_c1_014_200"):
        feas.append(feasible_row(name, auto[name], o_rows[name]["n80_ppipp_calibrated"], rng))
    wg = "human_gold_lag_s0_WildGuard"
    feas.append(feasible_row(wg, hs[wg], next(r for r in rows if r["setting"] == wg)["n80_ppipp_calibrated"], rng))
    out["S_ppipp_feasible_calibration"] = {
        "note": "Per-replicate plug-in null law from the replicate's labeled pairs, threshold = 5% quantile of the "
                "bootstrap-t upper bound over 400 simulated null samples (capped at m). 1,000 outer replicates "
                "(MC SE about 0.007 for size, 0.013 for power) at the oracle-calibrated n80. B = 199.",
        "rows": feas,
    }
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
