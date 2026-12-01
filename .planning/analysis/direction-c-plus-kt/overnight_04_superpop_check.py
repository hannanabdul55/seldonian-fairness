"""Overnight Item 4b (CPU): Verify ExactStrat-BB under SUPER-POPULATION w1 uncertainty
(exact 1 - gamma/4 Clopper-Pearson interval [w1_lo, w1_hi] from N=2000 cheap GPU-scored pairs).
"""
import json
import math
import os
import sys
import time
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "outputs")
sys.path.insert(0, HERE)

from overnight_03_exact_strat_paired import t_strat_vec, cp_two_sided  # noqa: E402


def exact_strat_superpop_rejects(n01_1, n10_1, n1, n01_0, n10_0, n0, N1_pool, N_pool, m,
                                 delta=0.05, gamma=0.004, B_screen=1200, B_refine=5000, rng=None):
    """Super-population exact unconditional Berger-Boos test incorporating uncertainty in w1 = P(S1)
    from N_pool cheaply proxy-scored pairs (N1_pool ~ Binomial(N_pool, w1)).
    """
    if rng is None:
        rng = np.random.default_rng(0)
    w1_hat = N1_pool / N_pool
    t_obs = float(t_strat_vec(float(n01_1), float(n10_1), float(n1),
                              float(n01_0), float(n10_0), float(n0), w1_hat, m))
    if t_obs > -1.35:
        return False

    # Exact 1 - gamma Berger-Boos intervals (gamma/4 each for w1, theta1, theta0, Delta1)
    w1_lo, w1_hi = cp_two_sided(int(N1_pool), int(N_pool), gamma / 4.0)
    th1_lo, th1_hi = cp_two_sided(int(n01_1 + n10_1), int(n1), gamma / 4.0)
    th0_lo, th0_hi = cp_two_sided(int(n01_0 + n10_0), int(n0), gamma / 4.0)
    p01_1_lo, p01_1_hi = cp_two_sided(int(n01_1), int(n1), gamma / 8.0)
    p10_1_lo, p10_1_hi = cp_two_sided(int(n10_1), int(n1), gamma / 8.0)
    d1_lo_base = max(-1.0, p01_1_lo - p10_1_hi)
    d1_hi_base = min(1.0, p01_1_hi - p10_1_lo)

    thresh = delta - gamma
    pts = []
    for w1 in [w1_lo, w1_hat, w1_hi]:
        w0 = 1.0 - w1
        d1_lo = max(d1_lo_base, (m - w0 * th0_hi) / max(w1, 1e-9), -th1_hi)
        d1_hi = min(d1_hi_base, (m + w0 * th0_hi) / max(w1, 1e-9), th1_hi)
        if d1_lo > d1_hi:
            continue
        for d1 in np.linspace(d1_lo, d1_hi, 4):
            d0 = (m - w1 * d1) / w0
            t1_l, t1_h = max(th1_lo, abs(d1)), th1_hi
            t0_l, t0_h = max(th0_lo, abs(d0)), th0_hi
            if t1_l > t1_h + 1e-12 or t0_l > t0_h + 1e-12:
                continue
            for t1 in ([t1_l, t1_h] if t1_h > t1_l + 1e-6 else [t1_l]):
                for t0 in ([t0_l, t0_h] if t0_h > t0_l + 1e-6 else [t0_l]):
                    pts.append((w1, d1, t1, d0, t0))
    if not pts:
        return True

    scores = []
    for (w1, d1, t1, d0, t0) in pts:
        p01_1 = max(0.0, min(1.0, 0.5 * (t1 + d1)))
        p10_1 = max(0.0, min(1.0, 0.5 * (t1 - d1)))
        p00_1 = max(0.0, 1.0 - p01_1 - p10_1)
        p01_0 = max(0.0, min(1.0, 0.5 * (t0 + d0)))
        p10_0 = max(0.0, min(1.0, 0.5 * (t0 - d0)))
        p00_0 = max(0.0, 1.0 - p01_0 - p10_0)
        c1 = rng.multinomial(n1, [p01_1, p10_1, p00_1], size=B_screen)
        c0 = rng.multinomial(n0, [p01_0, p10_0, p00_0], size=B_screen)
        # Note: statistic uses observed w1_hat (or simulated w1_sim ~ Bin(N, w1)/N)!
        w1_sim = rng.binomial(N_pool, w1, size=B_screen) / float(N_pool)
        ts = t_strat_vec(c1[:, 0], c1[:, 1], float(n1), c0[:, 0], c0[:, 1], float(n0), w1_sim, m)
        p_hat = float(np.mean(ts <= t_obs + 1e-12))
        if p_hat - 2.5 * math.sqrt(max(p_hat * (1.0 - p_hat), 1e-6) / B_screen) > thresh:
            return False
        scores.append((p_hat, (w1, p01_1, p10_1, p00_1, p01_0, p10_0, p00_0)))

    scores.sort(key=lambda x: x[0], reverse=True)
    for _, (w1, p01_1, p10_1, p00_1, p01_0, p10_0, p00_0) in scores[:3]:
        c1 = rng.multinomial(n1, [p01_1, p10_1, p00_1], size=B_refine)
        c0 = rng.multinomial(n0, [p01_0, p10_0, p00_0], size=B_refine)
        w1_sim = rng.binomial(N_pool, w1, size=B_refine) / float(N_pool)
        ts = t_strat_vec(c1[:, 0], c1[:, 1], float(n1), c0[:, 0], c0[:, 1], float(n0), w1_sim, m)
        p_hat = float(np.mean(ts <= t_obs + 1e-12))
        p_ub = p_hat + 2.0 * math.sqrt(max(p_hat * (1.0 - p_hat), 1e-6) / B_refine)
        if p_ub > thresh:
            return False
    return True


def main():
    t0 = time.time()
    rng = np.random.default_rng(20261204)
    # Test granite026_lag_s0 (w1=0.128, S1=0.619, S0=0.028) at m=5pp with N_pool=2000
    w1, s1, s0 = 0.128, 0.619, 0.028
    N_pool = 2000
    pi0 = 0.25
    f1 = w1 / (w1 + (1.0 - w1) * pi0)

    # Check power at n_lab = 219 (438 labels — the finite-pool budget) and n_lab = 235 (470 labels)
    results = []
    for n_lab in [219, 235, 250]:
        n1 = int(round(f1 * n_lab))
        n0 = n_lab - n1
        ok = 0
        reps = 200
        N1s = rng.binomial(N_pool, w1, size=reps)
        c1s = rng.multinomial(n1, [0.5 * s1, 0.5 * s1, 1.0 - s1], size=reps)
        c0s = rng.multinomial(n0, [0.5 * s0, 0.5 * s0, 1.0 - s0], size=reps)
        for i in range(reps):
            if exact_strat_superpop_rejects(c1s[i, 0], c1s[i, 1], n1, c0s[i, 0], c0s[i, 1], n0, N1s[i], N_pool, 0.05, rng=rng):
                ok += 1
        row = {"n_lab": n_lab, "human_labels": 2 * n_lab, "N_pool": N_pool, "power": ok / reps, "gain_vs_chan_578": round(578 / (2 * n_lab), 3)}
        results.append(row)
        print(f"  superpop lag_s0 m5pp: hl={2*n_lab} (n1={n1}, n0={n0}, N_pool={N_pool}) -> power={row['power']:.3f}, gain_vs_chan={row['gain_vs_chan_578']:.2f}x", flush=True)

    # Validity check under adversarial 100%-FN proxy with super-population w1 uncertainty
    rej = 0
    reps = 300
    n1, n0 = 70, 149
    N1s = rng.binomial(N_pool, w1, size=reps)
    c1s = rng.multinomial(n1, [0.0, 0.0, 1.0], size=reps)
    c0s = rng.multinomial(n0, [0.05 / (1.0 - w1), 0.0, 1.0 - 0.05 / (1.0 - w1)], size=reps)
    for i in range(reps):
        if exact_strat_superpop_rejects(c1s[i, 0], c1s[i, 1], n1, c0s[i, 0], c0s[i, 1], n0, N1s[i], N_pool, 0.05, rng=rng):
            rej += 1
    out = {"granite_lag_s0_m5pp_superpop": results, "adversarial_100pct_FN_type1": rej / reps, "seconds": time.time() - t0}
    with open(os.path.join(OUT_DIR, "overnight_04_superpop_check.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"  adversarial 100%-FN superpop type1 = {rej/reps:.4f} (done in {out['seconds']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
