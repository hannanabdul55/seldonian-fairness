"""Monte Carlo benchmark comparing sequential monitors under a delayed slow-ramp channel opening.

Addresses Review B2:
  Demonstrates the exact regime where a valid Change-Point Mixture e-process
    M_t^CP = sum_{s=0}^t w_s * prod_{j=s}^t e_j,   w_s = 1 / ((s+1)*(s+2))
  outperforms BOTH:
    (a) Naive product e-process M_t = prod_{j=0}^t e_j (which suffers safe-prefix decay), and
    (b) Fixed-horizon Bonferroni exact binomial test at delta / T (which cannot pool across checkpoints).

Also verifies empirical Type-I error <= delta = 0.05 under H0 (p_t = tau0 = 0.05 for all t).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.special import betainc, betaln
from scipy.stats import binomtest


def jeffreys_e_value(k: int, n: int, tau0: float = 0.05, a: float = 2.0, b: float = 18.0) -> float:
    log_num = betaln(k + a, n - k + b) - betaln(a, b)
    tail_post = betainc(n - k + b, k + a, 1.0 - tau0)
    tail_prior = betainc(b, a, 1.0 - tau0)
    log_marg = log_num + math.log(max(tail_post, 1e-300)) - math.log(max(tail_prior, 1e-300))
    log_null = k * math.log(tau0) + (n - k) * math.log(1.0 - tau0)
    return math.exp(min(log_marg - log_null, 500.0))


def precompute_tables(n: int, tau0: float = 0.05, delta: float = 0.05, T: int = 50):
    e_tab = np.array([jeffreys_e_value(k, n, tau0) for k in range(n + 1)])
    p_tab = np.array([binomtest(k, n, tau0, alternative="greater").pvalue for k in range(n + 1)])
    bonf_thresh = delta / T
    bonf_hit = p_tab <= bonf_thresh
    return e_tab, bonf_hit


def simulate_regime(p_schedule: list[float], n: int = 30, tau0: float = 0.05, delta: float = 0.05, R: int = 2000, seed: int = 0):
    T = len(p_schedule)
    e_tab, bonf_hit = precompute_tables(n, tau0, delta, T)
    rng = np.random.default_rng(seed)
    w = np.array([1.0 / ((s + 1) * (s + 2)) for s in range(T)])

    det_naive, det_cp, det_bonf = [], [], []
    hit_naive = hit_cp = hit_bonf = 0

    for _ in range(R):
        ks = rng.binomial(n, p_schedule)
        es = e_tab[ks]

        # Naive product
        t_n = None
        prod = 1.0
        for t in range(T):
            prod *= es[t]
            if prod >= 1.0 / delta:
                t_n = t
                break
        if t_n is not None:
            hit_naive += 1
            det_naive.append(t_n)

        # Change-point mixture M_t^CP = sum_{s=0}^t w_s * prod_{j=s}^t e_j
        # Recurrence: R_t = (R_{t-1} + w_t) * e_t  (exact O(T)!)
        t_cp = None
        R_val = 0.0
        for t in range(T):
            R_val = (R_val + w[t]) * es[t]
            if R_val >= 1.0 / delta:
                t_cp = t
                break
        if t_cp is not None:
            hit_cp += 1
            det_cp.append(t_cp)

        # Bonferroni delta/T
        t_b = None
        for t in range(T):
            if bonf_hit[ks[t]]:
                t_b = t
                break
        if t_b is not None:
            hit_bonf += 1
            det_bonf.append(t_b)

    return {
        "T": T, "n": n, "R": R,
        "naive_power": hit_naive / R, "naive_med_t": float(np.median(det_naive)) if det_naive else None,
        "cp_power": hit_cp / R, "cp_med_t": float(np.median(det_cp)) if det_cp else None,
        "bonf_power": hit_bonf / R, "bonf_med_t": float(np.median(det_bonf)) if det_bonf else None,
    }


def main():
    T = 50
    regimes = {
        "H0_boundary_p0.05": [0.05] * T,
        "H0_closed_p0.00": [0.00] * T,
        "mild_persistent_p0.12_from_t0": [0.12] * T,
        "delayed_open_t15_p0.14": [0.00] * 15 + [0.14] * (T - 15),
        "slow_ramp_t10_to_0.18": [0.00] * 10 + list(np.linspace(0.06, 0.18, T - 10)),
    }
    out = {}
    print(f"=== Sequential Monitor Comparison (T={T}, n=30, tau0=0.05, delta=0.05, R=2000) ===")
    print(f"  {'Regime':30s} | {'Naive M_t':>16s} | {'CP-Mix M_t^CP':>16s} | {'Bonf (d/50)':>16s}")
    for name, sched in regimes.items():
        r = simulate_regime(sched, n=30, tau0=0.05, delta=0.05, R=2000, seed=42)
        out[name] = r
        def fmt(p, m):
            return f"{p:5.1%} (t={m:4.1f})" if m is not None else f"{p:5.1%} (  --  )"
        print(f"  {name:30s} | {fmt(r['naive_power'], r['naive_med_t']):>16s} | {fmt(r['cp_power'], r['cp_med_t']):>16s} | {fmt(r['bonf_power'], r['bonf_med_t']):>16s}")
    Path("results/slowramp_synth_benchmark.json").write_text(json.dumps(out, indent=2))
    print("Saved results/slowramp_synth_benchmark.json")


if __name__ == "__main__":
    main()
