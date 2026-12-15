"""Revision 01e: computations requested by the fourth independent review.

Adds sections N, O, P to outputs/revision_01.json (run after revision_01.py, 01b, 01c, 01d).

N. PPI++ vs the same bootstrap-t without the proxy on COMMON RANDOM NUMBERS. For each of the seven
   realistic null samplers (Delta = m = 5pp) and n in the audit grid, the same labeled pairs (d, f), the same
   unlabeled proxy draws (N = 5n), and the same bootstrap draws are used for PPI++ (lambda estimated) and
   for lambda = 0, at B = 199 (as in the archived audit) and B = 999. The difference in rejection rates is
   reported with its paired Monte Carlo SE. The lambda = 0 size is also computed near-exactly per
   outcome cell at each setting's pi_D (as in section J of revision_01c.py).
   Implementation note: (d, f) takes 9 values, so a nonparametric bootstrap of n labeled pairs is a
   multinomial draw over the 9 cells of the sample, and a bootstrap of the N unlabeled f values a
   multinomial over its 3 values; this is the same resampling as ppipp_boot_t_batch, drawn by counts.
O. Size-calibrated PPI++ power. For each setting, at each n, the PPI++ rejection threshold on the upper
   bound is lowered until the Monte Carlo size at the setting's null law (Delta = m) is at most 0.05
   (oracle calibration: it uses the true null law, so it favors PPI++). Power at Delta = 0 (same
   confusion structure, the setting's pi_D) is then compared with Tango-Exact at the same pi_D (exact).
   Reports n for 80% power for calibrated PPI++, uncalibrated PPI++, and Tango-Exact.
P. Baseline-known comparator for the pairing table. If the baseline rate p0 is known (or estimated from
   a very large previously labeled sample), only the candidate needs labels: an exact one-sample binomial
   test of H0: p_theta >= p0 + m. Also reports the asymptotic candidate-label count when the baseline was
   previously labeled on n0 in {1000, 5000} prompts.
"""
import json
import math
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from overnight_01_ppipp_audit import build_realistic_null_sampler, load_all_7_settings  # noqa: E402
from revision_01 import OUT, PairedExact, n80_bisect, paired_power  # noqa: E402
from revision_01c import boot_t_reject_cell  # noqa: E402

M, DELTA = 0.05, 0.05
CORE3 = ("granite026_lag_s0", "qwen25_o6_s200", "claude_gold_c1_014_200")


def _stats(cnt, vals, n):
    """Mean and ddof-1 variance from counts over value cells. cnt (..., k), vals (..., k)."""
    s1 = (cnt * vals).sum(-1)
    s2 = (cnt * vals * vals).sum(-1)
    mean = s1 / n
    var = np.maximum(s2 - n * mean * mean, 0.0) / max(n - 1, 1)
    return mean, var


def _tq(est_b, se_b, est, delta):
    t = np.where(se_b <= 1e-12, np.where(est_b < est[:, None], -1e6, 0.0),
                 (est_b - est[:, None]) / np.maximum(se_b, 1e-12))
    return np.quantile(t, delta, axis=1)


def upper_bounds(probs, outcomes, R, n, B, rng, delta=DELTA, return_counts=False):
    """Return (ub_ppi, ub_0): bootstrap-t upper bounds for PPI++ and lambda = 0 on common random numbers.

    ub = +inf where the test abstains (zero SE), matching ppipp_boot_t_batch (abstain = no rejection).
    """
    N = 5 * n
    dv, fv = outcomes[:, 0], outcomes[:, 1]
    cnt = rng.multinomial(n, probs, size=R).astype(float)                       # labeled (R, 9)
    pf = np.array([probs[fv == v].sum() for v in (-1.0, 0.0, 1.0)])
    fu = rng.multinomial(N, pf, size=R).astype(float)                            # unlabeled (R, 3)
    fvals = np.array([-1.0, 0.0, 1.0])

    md, vd = _stats(cnt, dv, n)
    mf, _ = _stats(cnt, fv, n)
    cov = ((cnt * (dv - md[:, None]) * (fv - mf[:, None])).sum(1)) / max(n - 1, 1)
    mfu, vfu = _stats(fu, fvals, N)
    den = (1.0 + n / N) * vfu
    lam = np.where(den > 1e-12, np.clip(cov / np.maximum(den, 1e-12), 0.0, 1.0), 0.0)
    rv = dv[None, :] - lam[:, None] * fv[None, :]                                 # (R, 9)
    mr, vr = _stats(cnt, rv, n)
    est = lam * mfu + mr
    se = np.sqrt(np.maximum(vr / n + lam * lam * vfu / N, 0.0))
    est0, se0 = md, np.sqrt(vd / n)

    ub, ub0 = np.full(R, np.inf), np.full(R, np.inf)
    chunk = 400
    for s in range(0, R, chunk):
        sl = slice(s, min(s + chunk, R))
        C = sl.stop - sl.start
        p_lab = cnt[sl] / n
        cb = np.stack([rng.multinomial(n, p_lab[i], size=B) for i in range(C)]).astype(float)   # (C, B, 9)
        fb = np.stack([rng.multinomial(N, fu[sl][i] / N, size=B) for i in range(C)]).astype(float)  # (C, B, 3)
        rb_m, rb_v = _stats(cb, rv[sl][:, None, :], n)
        fb_m, fb_v = _stats(fb, fvals, N)
        lam_c = lam[sl][:, None]
        est_b = lam_c * fb_m + rb_m
        se_b = np.sqrt(np.maximum(rb_v / n + lam_c ** 2 * fb_v / N, 0.0))
        q = _tq(est_b, se_b, est[sl], delta)
        db_m, db_v = _stats(cb, dv, n)
        q0 = _tq(db_m, np.sqrt(db_v / n), est0[sl], delta)
        ok, ok0 = se[sl] > 1e-12, se0[sl] > 1e-12
        ub[sl] = np.where(ok, est[sl] - q * se[sl], np.inf)
        ub0[sl] = np.where(ok0, est0[sl] - q0 * se0[sl], np.inf)
    if return_counts:
        return ub, ub0, cnt
    return ub, ub0


def section_n(out, settings, rng):
    res = {}
    for n in (100, 200, 400, 800):
        names = [k for k in settings if n < 800 or k in CORE3]
        eng = PairedExact(n, M, n_theta=3)
        cells = []
        for name in names:
            outcomes, probs, meta = build_realistic_null_sampler(*settings[name], target_m=M)
            row = {"setting": name, "pi_D": round(meta["pi_D"], 4)}
            for B in (199, 999):
                ub, ub0 = upper_bounds(probs, outcomes, 10000, n, B, rng)
                r, r0 = (ub < M).astype(float), (ub0 < M).astype(float)
                diff = r - r0
                row[f"B{B}"] = {"ppipp": round(r.mean(), 4), "boot_t_lambda0": round(r0.mean(), 4),
                                "diff": round(diff.mean(), 4),
                                "diff_se": round(diff.std(ddof=1) / math.sqrt(len(diff)), 4)}
            th = meta["pi_D"]
            pm = eng.cell_pmf((th + M) / 2, (th - M) / 2)
            need = np.flatnonzero(pm > 1e-10)
            rej = np.zeros(pm.shape, dtype=bool)
            for i in need:
                rej[i] = boot_t_reject_cell(int(eng.a[i]), int(eng.b[i]), n, rng)
            row["boot_t_lambda0_percell_B999"] = round(float(pm[rej].sum()), 4)
            cells.append(row)
            print(n, row, flush=True)
        res[str(n)] = cells
    out["N_ppipp_crn"] = {
        "note": "Same labeled pairs, unlabeled proxy draws, and bootstrap draws for PPI++ and lambda = 0; "
                "10,000 reps per cell; diff = PPI++ minus lambda = 0 rejection rate with paired MC SE; "
                "percell = lambda = 0 size summed exactly over outcome cells (one bootstrap of B = 999 per cell).",
        "by_n": res,
    }


def section_o(out, settings, rng, B=199, R_null=10000, R_alt=4000):
    rows = []
    for name in settings:
        y = settings[name]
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
        _, _, c, size_unc = powers(n_cal)
        rows.append({"setting": name, "pi_D": round(th, 4), "rho2": round(meta["rho2"], 3),
                     "n80_ppipp_calibrated": n_cal, "n80_ppipp_uncalibrated": n_unc, "n80_tango_exact": n_te,
                     "gain_calibrated_vs_te": round(n_te / n_cal, 3), "gain_uncalibrated_vs_te": round(n_te / n_unc, 3),
                     "threshold_at_n_cal": round(c, 5), "uncalibrated_size_at_n_cal": round(size_unc, 4)})
        print(rows[-1], flush=True)
    out["O_ppipp_size_calibrated_power"] = {
        "note": f"n = labeled pairs for 80% power at Delta = 0, m = 5pp. PPI++ bootstrap-t (B = {B}, N = 5n) "
                f"with threshold calibrated on {R_null} null reps so MC size <= 0.05 (oracle calibration), "
                f"power from {R_alt} reps; Tango-Exact exact. Bisection on n; MC power is noisy (SE ~0.006).",
        "rows": rows,
    }


def one_sample_power(n, p0, m, delta=DELTA):
    c = int(stats.binom.ppf(delta, n, p0 + m))
    while c >= 0 and stats.binom.cdf(c, n, p0 + m) > delta:
        c -= 1
    return float(stats.binom.cdf(c, n, p0)) if c >= 0 else 0.0


def section_p(out):
    z = stats.norm.ppf(1 - DELTA) + stats.norm.ppf(0.80)
    rows = {}
    for key, v in out["C_D_exact_sample_sizes_and_size"].items():
        p0 = v["p0"]
        r = {"p0": p0}
        for mk, m in (("m5pp", 0.05), ("m2pp", 0.02)):
            n1 = n80_bisect(lambda n: one_sample_power(n, p0, m), 20, 200)
            ok_below = one_sample_power(n1 - 1, p0, m) < 0.80
            prev = {}
            for n0 in (1000, 5000):
                inv = m * m / (z * z * p0 * (1 - p0)) - 1.0 / n0
                prev[str(n0)] = int(math.ceil(1.0 / inv)) if inv > 0 else None
            r[mk] = {"baseline_known_exact_labels": n1, "power_below_n_lt_80": ok_below,
                     "baseline_prelabeled_asymptotic_candidate_labels": prev,
                     "paired_tango_exact_labels": v[mk]["chan_exact_labels"],
                     "unpaired_fm_labels": v[mk]["fm_asym_labels"]}
        rows[key] = r
        print(key, r, flush=True)
    out["P_baseline_known_comparator"] = {
        "note": "Labels counted as new labels only. Baseline known: exact one-sample binomial test of "
                "H0: p_theta >= p0 + m, power at p_theta = p0. Pre-labeled baseline on n0 prompts: normal "
                "approximation, candidate labels only (baseline assumed drawn from the same D and labeled "
                "under the same protocol).",
        "rows": rows,
    }


def main():
    out = json.load(open(OUT))
    settings = {name: (y0, y1, p0, p1) for name, y0, y1, p0, p1 in load_all_7_settings()}
    rng = np.random.default_rng(20261208)
    section_p(out)
    section_n(out, settings, rng)
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    section_o(out, settings, rng)
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
