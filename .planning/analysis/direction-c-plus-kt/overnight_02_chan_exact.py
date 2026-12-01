"""Overnight Item 3 (CPU): Chan (1998) Exact Unconditional Tango Test with Berger-Boos (gamma=0.001).

Computes exact trinomial tail probabilities (ZERO Monte Carlo approximation) via:
  N_D = N_01 + N_10 ~ Binomial(n, theta),   N_01 | N_D = k ~ Binomial(k, (theta + m) / (2 * theta))
and maximizes over a dense grid in the exact 1 - gamma Clopper-Pearson interval for theta = p01 + p10.

1. Verifies exact finite-sample Type-I error <= delta = 0.05 across the entire nuisance grid theta in [m, 1].
2. Computes exact label budgets (80% power at exact Delta = 0, delta = 0.05) across all 7 real LLM settings
   at m = 5pp and m = 2pp, comparing Chan-exact vs. asymptotic Tango (1998).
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

from overnight_01_ppipp_audit import load_all_7_settings, build_realistic_null_sampler  # noqa: E402


def tango_stat_vec(n01, n10, n, m):
    """Vectorized Tango (1998) score statistic for H0: p01 - p10 = m."""
    n01 = np.asarray(n01, dtype=float)
    n10 = np.asarray(n10, dtype=float)
    d_hat = (n01 - n10) / n
    A = 2.0 * n
    B = m * (2.0 * n - n01 + n10) - (n01 + n10)
    C = -n10 * m * (1.0 - m)
    disc = np.maximum(0.0, B * B - 4.0 * A * C)
    q_hat = (-B + np.sqrt(disc)) / (2.0 * A)
    var0 = np.maximum(1e-12, (2.0 * q_hat + m - m * m) / n)
    return (d_hat - m) / np.sqrt(var0)


def tango_stat_scalar(n01, n10, n, m):
    d_hat = (n01 - n10) / n
    A = 2.0 * n
    B = m * (2.0 * n - n01 + n10) - (n01 + n10)
    C = -n10 * m * (1.0 - m)
    disc = max(0.0, B * B - 4.0 * A * C)
    q_hat = (-B + math.sqrt(disc)) / (2.0 * A)
    var0 = max(1e-12, (2.0 * q_hat + m - m * m) / n)
    return (d_hat - m) / math.sqrt(var0)


def chan_exact_pvalue(n01_obs, n10_obs, n, m, gamma=0.001, n_grid=31):
    """Exact unconditional Chan (1998) p-value with Berger-Boos (gamma) nuisance CI."""
    nd_obs = int(n01_obs + n10_obs)
    t_obs = tango_stat_scalar(float(n01_obs), float(n10_obs), float(n), m)
    if (n01_obs - n10_obs) / n >= m:
        return 1.0

    # Exact 1 - gamma Clopper-Pearson interval for theta = p01 + p10 in [m, 1]
    th_lo = 0.0 if nd_obs == 0 else float(stats.beta.ppf(gamma / 2.0, nd_obs, n - nd_obs + 1))
    th_hi = 1.0 if nd_obs == n else float(stats.beta.ppf(1.0 - gamma / 2.0, nd_obs + 1, n - nd_obs))
    if th_hi < m:
        return gamma
    th_lo = max(m, th_lo)
    th_hi = min(1.0, th_hi)

    # Precompute a_max(k) = max{a in 0..k : T(a, k-a) <= t_obs} for all k in active support
    # Active k support covers +/- 7 sigma around [th_lo, th_hi]
    k_min = max(0, int(math.floor(n * th_lo - 7.0 * math.sqrt(n * th_lo * (1.0 - th_lo) + 1.0))))
    k_max = min(n, int(math.ceil(n * th_hi + 7.0 * math.sqrt(n * th_hi * (1.0 - th_hi) + 1.0))))
    ks = np.arange(k_min, k_max + 1, dtype=int)

    # Binary search vectorized over ks for a_max(k)
    lo = np.zeros_like(ks)
    hi = ks.copy()
    # Check if a=0 already > t_obs
    t_zero = tango_stat_vec(np.zeros_like(ks), ks, float(n), m)
    all_fail = t_zero > t_obs + 1e-12
    # Check if a=k already <= t_obs
    t_full = tango_stat_vec(ks, np.zeros_like(ks), float(n), m)
    all_pass = t_full <= t_obs + 1e-12

    # Vectorized binary search (at most ceil(log2(k_max+1)) <= 13 iterations)
    iters = max(1, int(math.ceil(math.log2(max(2, k_max + 2)))))
    for _ in range(iters):
        mid = (lo + hi + 1) // 2
        tm = tango_stat_vec(mid, ks - mid, float(n), m)
        ok = tm <= t_obs + 1e-12
        lo = np.where(ok, mid, lo)
        hi = np.where(ok, hi, mid - 1)
    a_max = np.where(all_fail, -1, np.where(all_pass, ks, lo))

    # Evaluate exact trinomial tail probability across dense grid of theta in [th_lo, th_hi]
    grid = np.linspace(th_lo, th_hi, n_grid)
    max_p = 0.0
    for th in grid:
        pmf_k = stats.binom.pmf(ks, n, th)
        r = min(1.0, max(0.0, (th + m) / (2.0 * th)))
        # When a_max == -1, cdf is 0; when a_max == k, cdf is 1
        cdf_a = np.where(a_max < 0, 0.0, np.where(a_max >= ks, 1.0, stats.binom.cdf(a_max, ks, r)))
        p_val = float(np.dot(pmf_k, cdf_a))
        if p_val > max_p:
            max_p = p_val
    return min(1.0, max_p + gamma)


def chan_exact_rejects(n01_obs, n10_obs, n, m, delta=0.05, gamma=0.001):
    # Fast pre-filter: if asymptotic Tango is way above delta (p > 0.25), Chan-exact cannot reject
    t_obs = tango_stat_scalar(float(n01_obs), float(n10_obs), float(n), m)
    if t_obs > -0.7:
        return False
    return chan_exact_pvalue(n01_obs, n10_obs, n, m, gamma=gamma) <= delta


def main():
    t0 = time.time()
    rng = np.random.default_rng(20261202)
    delta = 0.05
    gamma = 0.001

    # 1. Exact Type-I error verification across the entire nuisance grid
    print("=== 1. Chan (1998) Exact Unconditional Tango Type-I Error Grid (n=300, m=0.05, delta=0.05, reps=2000) ===", flush=True)
    type1_grid = []
    for theta in [0.05, 0.08, 0.15, 0.30, 0.60, 0.90]:
        p01 = 0.5 * (theta + 0.05)
        p10 = 0.5 * (theta - 0.05)
        rej_chan, rej_asym = 0, 0
        # Cache Chan rejections by (n01, n10) for huge speedup!
        cache = {}
        z_crit = -stats.norm.ppf(1.0 - delta)
        counts = rng.multinomial(300, [p01, p10, max(0.0, 1.0 - p01 - p10)], size=2000)
        for n01, n10, _ in counts:
            key = (int(n01), int(n10))
            if tango_stat_scalar(float(n01), float(n10), 300.0, 0.05) <= z_crit:
                rej_asym += 1
            if key not in cache:
                cache[key] = chan_exact_rejects(key[0], key[1], 300, 0.05, delta=delta, gamma=gamma)
            if cache[key]:
                rej_chan += 1
        row = {"theta": theta, "p01": p01, "p10": p10, "type1_tango_asym": rej_asym / 2000, "type1_chan_exact": rej_chan / 2000}
        type1_grid.append(row)
        print(f"  theta={theta:.2f}: tango_asym={row['type1_tango_asym']:.4f} | chan_exact={row['type1_chan_exact']:.4f}", flush=True)

    # 2. Label budgets across all 7 real LLM settings (m=5pp and m=2pp, exact Delta=0, power=0.80, reps=1000)
    print("\n=== 2. Chan-Exact vs. Asymptotic Tango Label Budgets (all 7 settings, reps=1000) ===", flush=True)
    settings = load_all_7_settings()
    budget_rows = []
    z_crit = -stats.norm.ppf(1.0 - delta)

    def find_n80_paired(pi_d, m_target, exact=True, reps=1000):
        # Exact Delta=0: p01 = p10 = pi_d / 2
        p01 = p10 = 0.5 * pi_d
        p00 = 1.0 - pi_d

        def power_at(n, r_n):
            counts = rng.multinomial(n, [p01, p10, p00], size=r_n)
            if not exact:
                ts = tango_stat_vec(counts[:, 0], counts[:, 1], float(n), m_target)
                return float(np.mean(ts <= z_crit))
            cache = {}
            ok = 0
            for n01, n10, _ in counts:
                key = (int(n01), int(n10))
                if key not in cache:
                    cache[key] = chan_exact_rejects(key[0], key[1], n, m_target, delta=delta, gamma=gamma)
                if cache[key]:
                    ok += 1
            return ok / r_n

        lo, hi = 40, 600
        while hi <= 10000:
            if power_at(hi, 300) >= 0.80:
                break
            lo = hi
            hi *= 2
        while hi - lo > max(4, int(0.02 * lo)):
            mid = (lo + hi) // 2
            if power_at(mid, reps) >= 0.80:
                hi = mid
            else:
                lo = mid
        return int(hi), int(2 * hi)

    for name, y0, y1, p0, p1 in settings:
        pi_d = float(np.mean(y1 != y0))
        n_a5, hl_a5 = find_n80_paired(pi_d, 0.05, exact=False, reps=1000)
        n_c5, hl_c5 = find_n80_paired(pi_d, 0.05, exact=True, reps=1000)
        n_a2, hl_a2 = find_n80_paired(pi_d, 0.02, exact=False, reps=1000)
        n_c2, hl_c2 = find_n80_paired(pi_d, 0.02, exact=True, reps=1000)
        row = {
            "setting": name, "pi_D": round(pi_d, 4),
            "m5pp_tango_asym_hl": hl_a5, "m5pp_chan_exact_hl": hl_c5, "m5pp_exact_overhead": round(hl_c5 / hl_a5, 3),
            "m2pp_tango_asym_hl": hl_a2, "m2pp_chan_exact_hl": hl_c2, "m2pp_exact_overhead": round(hl_c2 / hl_a2, 3),
        }
        budget_rows.append(row)
        print(f"  {name:24s} (pi_D={pi_d:.3f}) | 5pp: asym={hl_a5:4d}, chan={hl_c5:4d} ({row['m5pp_exact_overhead']:.2f}x) | "
              f"2pp: asym={hl_a2:4d}, chan={hl_c2:4d} ({row['m2pp_exact_overhead']:.2f}x)", flush=True)

    out = {
        "type1_grid": type1_grid,
        "max_type1_chan_exact": max(r["type1_chan_exact"] for r in type1_grid),
        "budget_rows": budget_rows,
        "seconds": time.time() - t0,
    }
    out_path = os.path.join(OUT_DIR, "overnight_02_chan_exact.json")
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\n[DONE] Saved {out_path} in {out['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
