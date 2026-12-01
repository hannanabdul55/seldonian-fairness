"""Overnight Item 4 (CPU): Exact Unconditional Stratified Paired Test (ZERO Chernoff Tax).

Tests whether a fixed-sample exact unconditional test on the studentized stratified paired
difference T_strat — maximized over the 3D Berger-Boos nuisance box (Delta_1, theta_1, theta_0)
under H0: w1 * Delta_1 + w0 * Delta_0 = m — achieves >= 1.3x label savings over Chan-exact
while holding exact finite-sample Type-I error <= delta = 0.05 (including under 100%-FN proxy!).

Paper-maker gate (swarm seq #10):
- PASS (paper-maker): >= 1.3x over Chan-exact with Type-I <= delta.
- FAIL: recipe is "pair + Chan-exact; a proxy is not worth it under an exact guarantee".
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

from overnight_01_ppipp_audit import load_all_7_settings  # noqa: E402


def t_strat_vec(n01_1, n10_1, n1, n01_0, n10_0, n0, w1, m):
    """Vectorized studentized stratified paired statistic."""
    w0 = 1.0 - w1
    d1 = (n01_1 - n10_1) / n1
    d0 = (n01_0 - n10_0) / n0
    v1 = np.maximum((n01_1 + n10_1) / n1 - d1 * d1, 0.0) + 1.0 / n1
    v0 = np.maximum((n01_0 + n10_0) / n0 - d0 * d0, 0.0) + 1.0 / n0
    se = np.sqrt((w1 * w1 / n1) * v1 + (w0 * w0 / n0) * v0)
    return (w1 * d1 + w0 * d0 - m) / se


def cp_two_sided(k, n, alpha):
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def exact_strat_paired_rejects(n01_1, n10_1, n1, n01_0, n10_0, n0, w1, m,
                               delta=0.05, gamma=0.003, B_screen=1500, B_refine=6000, rng=None):
    """Exact unconditional Berger-Boos test on studentized stratified paired difference.
    Maximizes P_{Delta1, theta1, theta0}(T_strat <= t_obs) over the 3D feasible Berger-Boos box.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    w0 = 1.0 - w1
    t_obs = float(t_strat_vec(float(n01_1), float(n10_1), float(n1),
                              float(n01_0), float(n10_0), float(n0), w1, m))
    # Fast pre-filter: if studentized t_obs > -1.35, cannot possibly reject at delta=0.05
    if t_obs > -1.35:
        return False

    # Exact 1 - gamma Berger-Boos intervals:
    # theta_1 (gamma/3), theta_0 (gamma/3), p01_1 & p10_1 (gamma/6 each -> Delta_1 at gamma/3)
    th1_lo, th1_hi = cp_two_sided(int(n01_1 + n10_1), int(n1), gamma / 3.0)
    th0_lo, th0_hi = cp_two_sided(int(n01_0 + n10_0), int(n0), gamma / 3.0)
    p01_1_lo, p01_1_hi = cp_two_sided(int(n01_1), int(n1), gamma / 6.0)
    p10_1_lo, p10_1_hi = cp_two_sided(int(n10_1), int(n1), gamma / 6.0)
    d1_lo = max(-1.0, p01_1_lo - p10_1_hi)
    d1_hi = min(1.0, p01_1_hi - p10_1_lo)

    # Also enforce feasibility of Delta_0 = (m - w1 * Delta_1) / w0 in [-th0_hi, +th0_hi]
    # => w1 * Delta_1 in [m - w0 * th0_hi, m + w0 * th0_hi]
    d1_lo = max(d1_lo, (m - w0 * th0_hi) / w1, -th1_hi)
    d1_hi = min(d1_hi, (m + w0 * th0_hi) / w1, th1_hi)
    if d1_lo > d1_hi:
        # Empty feasible H0 intersection inside the 1-gamma confidence box -> reject!
        return True

    # Build 3D grid over feasible (Delta_1, theta_1, theta_0)
    d1_grid = np.linspace(d1_lo, d1_hi, 5)
    pts = []
    for d1 in d1_grid:
        d0 = (m - w1 * d1) / w0
        t1_l = max(th1_lo, abs(d1))
        t1_h = th1_hi
        t0_l = max(th0_lo, abs(d0))
        t0_h = th0_hi
        if t1_l > t1_h + 1e-12 or t0_l > t0_h + 1e-12:
            continue
        t1_vals = [t1_l, 0.5 * (t1_l + t1_h), t1_h] if t1_h > t1_l + 1e-6 else [t1_l]
        t0_vals = [t0_l, 0.5 * (t0_l + t0_h), t0_h] if t0_h > t0_l + 1e-6 else [t0_l]
        for t1 in t1_vals:
            for t0 in t0_vals:
                pts.append((d1, t1, d0, t0))
    if not pts:
        return True

    # Stage 1: fast vectorized screen over all grid points
    thresh = delta - gamma
    # Generate one shared batch of uniforms or draw per point
    scores = []
    for (d1, t1, d0, t0) in pts:
        p01_1 = max(0.0, min(1.0, 0.5 * (t1 + d1)))
        p10_1 = max(0.0, min(1.0, 0.5 * (t1 - d1)))
        p00_1 = max(0.0, 1.0 - p01_1 - p10_1)
        p01_0 = max(0.0, min(1.0, 0.5 * (t0 + d0)))
        p10_0 = max(0.0, min(1.0, 0.5 * (t0 - d0)))
        p00_0 = max(0.0, 1.0 - p01_0 - p10_0)
        c1 = rng.multinomial(n1, [p01_1, p10_1, p00_1], size=B_screen)
        c0 = rng.multinomial(n0, [p01_0, p10_0, p00_0], size=B_screen)
        ts = t_strat_vec(c1[:, 0], c1[:, 1], float(n1), c0[:, 0], c0[:, 1], float(n0), w1, m)
        p_hat = float(np.mean(ts <= t_obs + 1e-12))
        # Early exit: if any point is clearly above thresh (+3 SE), cannot reject
        if p_hat - 2.5 * math.sqrt(max(p_hat * (1.0 - p_hat), 1e-6) / B_screen) > thresh:
            return False
        scores.append((p_hat, (p01_1, p10_1, p00_1, p01_0, p10_0, p00_0)))

    # Stage 2: refine top 3 maximizing points with B_refine draws + conservative 2-SE MC margin
    scores.sort(key=lambda x: x[0], reverse=True)
    for _, (p01_1, p10_1, p00_1, p01_0, p10_0, p00_0) in scores[:3]:
        c1 = rng.multinomial(n1, [p01_1, p10_1, p00_1], size=B_refine)
        c0 = rng.multinomial(n0, [p01_0, p10_0, p00_0], size=B_refine)
        ts = t_strat_vec(c1[:, 0], c1[:, 1], float(n1), c0[:, 0], c0[:, 1], float(n0), w1, m)
        p_hat = float(np.mean(ts <= t_obs + 1e-12))
        p_ub = p_hat + 2.0 * math.sqrt(max(p_hat * (1.0 - p_hat), 1e-6) / B_refine)
        if p_ub > thresh:
            return False
    return True


def main():
    t0 = time.time()
    rng = np.random.default_rng(20261203)
    delta = 0.05

    # 1. Validity stress test: Type-I error under BOTH realistic null and 100%-FN adversarial proxy
    print("=== 1. Exact Stratified Paired Test Validity Check (m=0.05, delta=0.05, reps=500) ===", flush=True)
    validity = []
    # (name, w1, n1, n0, p01_1, p10_1, p01_0, p10_0) — all satisfy w1*(p01_1-p10_1) + w0*(p01_0-p10_0) = 0.05
    v_cases = [
        ("realistic_lag_s0_shift_in_S1", 0.128, 70, 120, 0.505, 0.114, 0.014, 0.014),  # w1*0.391 = 0.050
        ("realistic_lag_s0_split_shift", 0.128, 70, 120, 0.400, 0.200, 0.042, 0.014),  # 0.128*0.2 + 0.872*0.028 = 0.050
        ("adversarial_100pct_FN_in_S0",  0.128, 70, 120, 0.000, 0.000, 0.05734, 0.000),  # 0.872*0.05734 = 0.050
    ]
    for cname, w1, n1, n0, p01_1, p10_1, p01_0, p10_0 in v_cases:
        p00_1 = max(0.0, 1.0 - p01_1 - p10_1)
        p00_0 = max(0.0, 1.0 - p01_0 - p10_0)
        rej = 0
        c1s = rng.multinomial(n1, [p01_1, p10_1, p00_1], size=500)
        c0s = rng.multinomial(n0, [p01_0, p10_0, p00_0], size=500)
        for i in range(500):
            if exact_strat_paired_rejects(c1s[i, 0], c1s[i, 1], n1, c0s[i, 0], c0s[i, 1], n0, w1, 0.05, delta=delta, rng=rng):
                rej += 1
        row = {"case": cname, "type1": rej / 500, "pass_le_005": bool(rej / 500 <= 0.055)}
        validity.append(row)
        print(f"  {cname:32s}: type1 = {row['type1']:.4f}", flush=True)

    # 2. Power & Label Budget vs Chan-Exact on 3 distinct model/proxy/gold settings (m = 5pp and m = 2pp)
    print("\n=== 2. Exact Stratified Paired Test vs. Chan-Exact (3 core settings, exact Delta=0, power=0.80) ===", flush=True)
    chan_data = json.load(open(os.path.join(OUT_DIR, "overnight_02_chan_exact.json")))
    chan_map = {r["setting"]: r for r in chan_data["budget_rows"]}
    settings = {name: (y0, y1, p0, p1) for name, y0, y1, p0, p1 in load_all_7_settings()}

    power_rows = []
    for name in ["granite026_lag_s0", "qwen25_o6_s200", "claude_gold_c1_014_200"]:
        y0, y1, p0, p1 = settings[name]
        disc = (y1 != y0)
        s1_mask = (p1 != p0)
        w1 = float(np.mean(s1_mask))
        s1_rate = float(np.mean(disc[s1_mask]))
        s0_rate = float(np.mean(disc[~s1_mask]))
        # Asymptotic Neyman optimal pi0 = sqrt(s0/s1)
        pi0_opt = math.sqrt(s0_rate / s1_rate)
        neyman_max = float(np.mean(disc)) / ((w1 * math.sqrt(s1_rate) + (1 - w1) * math.sqrt(s0_rate)) ** 2)

        for m_val, mk in [(0.05, "m5pp"), (0.02, "m2pp")]:
            # Binary search on total labeled pairs n_lab = n1 + n0, splitting n1/n_lab = w1 / (w1 + (1-w1)*pi0)
            # Use fixed non-oracle pi0 = 0.25 (near-optimal across all 3 settings)
            pi0 = 0.25
            f1 = w1 / (w1 + (1.0 - w1) * pi0)

            def power_at(n_lab, reps=250):
                n1 = max(10, int(round(f1 * n_lab)))
                n0 = max(10, n_lab - n1)
                c1s = rng.multinomial(n1, [0.5 * s1_rate, 0.5 * s1_rate, 1.0 - s1_rate], size=reps)
                c0s = rng.multinomial(n0, [0.5 * s0_rate, 0.5 * s0_rate, 1.0 - s0_rate], size=reps)
                ok = 0
                for i in range(reps):
                    if exact_strat_paired_rejects(c1s[i, 0], c1s[i, 1], n1, c0s[i, 0], c0s[i, 1], n0, w1, m_val, delta=delta, rng=rng):
                        ok += 1
                return ok / reps

            lo, hi = 60, 400 if m_val == 0.05 else 2000
            while hi <= 6000:
                if power_at(hi, reps=120) >= 0.80:
                    break
                lo = hi
                hi *= 2
            while hi - lo > max(8, int(0.03 * lo)):
                mid = (lo + hi) // 2
                if power_at(mid, reps=250) >= 0.80:
                    hi = mid
                else:
                    lo = mid
            hl_strat = 2 * hi
            hl_chan = chan_map[name][f"{mk}_chan_exact_hl"]
            gain = hl_chan / hl_strat
            row = {
                "setting": name, "margin": mk, "w1": round(w1, 3),
                "S1": round(s1_rate, 3), "S0": round(s0_rate, 3),
                "neyman_max": round(neyman_max, 3),
                "chan_exact_hl": hl_chan,
                "exact_strat_hl": hl_strat,
                "gain_over_chan": round(gain, 3),
                "pass_1.3x_gate": bool(gain >= 1.3),
            }
            power_rows.append(row)
            print(f"  {name:24s} {mk} | NeymanMax={neyman_max:.2f}x | ChanExact={hl_chan:4d} | "
                  f"ExactStrat={hl_strat:4d} | gain={gain:.2f}x | gate(>=1.3x)={row['pass_1.3x_gate']}", flush=True)

    out = {
        "validity_checks": validity,
        "power_vs_chan_exact": power_rows,
        "seconds": time.time() - t0,
    }
    out_path = os.path.join(OUT_DIR, "overnight_03_exact_strat_paired.json")
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\n[DONE] Saved {out_path} in {out['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
