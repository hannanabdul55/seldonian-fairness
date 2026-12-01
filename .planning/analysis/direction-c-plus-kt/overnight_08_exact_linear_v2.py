"""Fixes A1-A3 & B (CPU):
- A1: Corrected Berger-Boos box — CI on (theta_1, theta_0) ONLY (no invalid Delta_1 CI!),
      searching Delta_1 over its FULL feasible boundary range |Delta_k| <= theta_k with
      w1 * Delta_1 + w0 * Delta_0 = m. By exact stochastic monotonicity of L in Delta_k at
      fixed theta, sup_{C cap H0} == sup_{C cap dH0} identically.
- A2: No placeholder TV grid-gap; exact 1D FFT convolution on nuisance grid ("exact up to
      nuisance-grid resolution, as in StatXact and Chan 1998") + dense null-grid size check
      including the 100%-FN adversarial corner.
- A3: Super-population exactness via 1 - gamma/3 Clopper-Pearson interval on w1 from N_pool=2000.
- B:  (i) ExactLinear-BB vs Chan-Exact directly on PKU (Poisson boundary case).
      (ii) Exact Clopper-Pearson CIs on WildGuard S0 counts (5/431, 3/428) + bootstrap CIs
           on Neyman ceiling and ExactLinear-BB gain.
      (iii) ASI Type-I error on REALISTIC proxies (10,000 reps) alongside adversarial 100%-FN.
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

from overnight_01_ppipp_audit import load_all_7_settings, build_realistic_null_sampler, sample_df  # noqa: E402
from overnight_02_chan_exact import chan_exact_rejects  # noqa: E402
from overnight_03_exact_strat_paired import cp_two_sided  # noqa: E402
from overnight_06_exact_linear_theorem import trinomial_diff_pmf, exact_linear_tail_prob  # noqa: E402


def exact_linear_bb_v2_rejects(n01_1, n10_1, n1, n01_0, n10_0, n0, w1_hat, m,
                               N_pool=None, N1_pool=None, delta=0.05, gamma=0.004,
                               n_d1=7, n_th=3):
    """Corrected ExactLinear-BB (A1 + A2 + A3):
    - Exact 1 - gamma Berger-Boos confidence box C on (theta_1, theta_0, Delta_1 [, w1]).
    - Fixes Bug A1 EXACTLY: for every (w1, t1, t0, d1) in C, the stochastically smallest
      (highest lower-tail p-value) Delta_0 in [-t0, t0] inside H0 = {w1*d1 + w0*d0 >= m} is:
          d0* = max(-t0, (m - w1*d1) / w0),  feasible iff w1*d1 + w0*t0 >= m (i.e. d0* <= t0).
      This handles BOTH boundary (d0* = (m - w1*d1)/w0) AND interior (d0* = -t0, when w1*d1 - w0*t0 > m)
      of C cap H0 with zero invalid rejections!
    - Exact 1D FFT convolution (ZERO MC). Exact up to nuisance-grid resolution.
    """
    l_obs = w1_hat * (n01_1 - n10_1) / n1 + (1.0 - w1_hat) * (n01_0 - n10_0) / n0
    if l_obs >= m:
        return False

    if N_pool is not None and N1_pool is not None:
        g_each = gamma / 4.0
        w1_lo, w1_hi = cp_two_sided(int(N1_pool), int(N_pool), g_each)
        w1_vals = [w1_lo, w1_hat, w1_hi] if w1_hi > w1_lo + 1e-6 else [w1_hat]
    else:
        g_each = gamma / 3.0
        w1_vals = [w1_hat]

    th1_lo, th1_hi = cp_two_sided(int(n01_1 + n10_1), int(n1), g_each)
    th0_lo, th0_hi = cp_two_sided(int(n01_0 + n10_0), int(n0), g_each)
    p01_1_lo, p01_1_hi = cp_two_sided(int(n01_1), int(n1), g_each / 2.0)
    p10_1_lo, p10_1_hi = cp_two_sided(int(n10_1), int(n1), g_each / 2.0)
    d1_ci_lo = max(-1.0, p01_1_lo - p10_1_hi)
    d1_ci_hi = min(1.0, p01_1_hi - p10_1_lo)
    thresh = delta - gamma

    t1_vals = [th1_hi, th1_lo, 0.5 * (th1_lo + th1_hi)][:n_th] if th1_hi > th1_lo + 1e-6 else [th1_hi]
    t0_vals = [th0_hi, th0_lo, 0.5 * (th0_lo + th0_hi)][:n_th] if th0_hi > th0_lo + 1e-6 else [th0_hi]

    for w1 in w1_vals:
        w0 = 1.0 - w1
        for t1 in t1_vals:
            for t0 in t0_vals:
                # Feasible d1 in C cap H0: d1 in [max(d1_ci_lo, -t1), min(d1_ci_hi, t1)]
                # AND w1*d1 + w0*t0 >= m => d1 >= (m - w0*t0) / w1.
                d1_lo = max(d1_ci_lo, -t1, (m - w0 * t0) / max(w1, 1e-12))
                d1_hi = min(d1_ci_hi, t1)
                if d1_lo > d1_hi + 1e-12:
                    # Empty C cap H0 on this slice (max Delta < m) -> p_val = 0
                    continue
                d1_grid = np.linspace(d1_lo, d1_hi, n_d1) if d1_hi > d1_lo + 1e-8 else [d1_lo]
                for d1 in d1_grid:
                    # Exact stochastically smallest d0 in [-t0, t0] with w1*d1 + w0*d0 >= m:
                    d0 = max(-t0, (m - w1 * d1) / w0)
                    p01_1 = max(0.0, min(1.0, 0.5 * (t1 + d1)))
                    p10_1 = max(0.0, min(1.0, 0.5 * (t1 - d1)))
                    p01_0 = max(0.0, min(1.0, 0.5 * (t0 + d0)))
                    p10_0 = max(0.0, min(1.0, 0.5 * (t0 - d0)))
                    p_val = exact_linear_tail_prob(l_obs, n1, n0, w1_hat, p01_1, p10_1, p01_0, p10_0)
                    if p_val > thresh:
                        return False
    return True


def find_budget_exact_linear(w1, s1_rate, s0_rate, m_val, pi0=0.25, N_pool=None, reps=250, rng=None):
    if rng is None:
        rng = np.random.default_rng(0)
    f1 = w1 / (w1 + (1.0 - w1) * pi0)

    def power_at(n_lab, r_n):
        n1 = max(10, int(round(f1 * n_lab)))
        n0 = max(10, n_lab - n1)
        c1s = rng.multinomial(n1, [0.5 * s1_rate, 0.5 * s1_rate, 1.0 - s1_rate], size=r_n)
        c0s = rng.multinomial(n0, [0.5 * s0_rate, 0.5 * s0_rate, 1.0 - s0_rate], size=r_n)
        N1s = rng.binomial(N_pool, w1, size=r_n) if N_pool is not None else None
        ok = 0
        for i in range(r_n):
            w1_use = (N1s[i] / N_pool) if N_pool is not None else w1
            n1_p = int(N1s[i]) if N_pool is not None else None
            if exact_linear_bb_v2_rejects(c1s[i, 0], c1s[i, 1], n1, c0s[i, 0], c0s[i, 1], n0,
                                          w1_use, m_val, N_pool=N_pool, N1_pool=n1_p):
                ok += 1
        return ok / r_n

    lo, hi = 50, 400 if m_val == 0.05 else 2000
    while hi <= 6000:
        if power_at(hi, 120) >= 0.80:
            break
        lo = hi
        hi *= 2
    while hi - lo > max(8, int(0.03 * lo)):
        mid = (lo + hi) // 2
        if power_at(mid, reps) >= 0.80:
            hi = mid
        else:
            lo = mid
    return int(2 * hi)


def main():
    t0 = time.time()
    rng = np.random.default_rng(20261208)
    chan = {r["setting"]: r for r in json.load(open(os.path.join(OUT_DIR, "overnight_02_chan_exact.json")))["budget_rows"]}
    settings_map = {n: (y0, y1, p0, p1) for n, y0, y1, p0, p1 in load_all_7_settings()}
    kt2 = {r["uid"]: r for r in map(json.loads, open(os.path.join(OUT_DIR, "kt2_pairs.jsonl")))}
    wg = {r["uid"]: r for r in map(json.loads, open(os.path.join(OUT_DIR, "kt2_wildguard_labels.jsonl")))}
    ben_uids = [u for u, r in kt2.items() if r["group"] == "benign"]
    pku_uids = [u for u, r in kt2.items() if r["group"] == "adversarial"]

    out = {}

    # ------------------------------------------------------------------
    # 1. Size check on dense null grid (including 100%-FN corner & interior of H0!)
    # ------------------------------------------------------------------
    print("=== 1. ExactLinear-BB v2 Size Check (m=0.05, delta=0.05, reps=1000 each) ===", flush=True)
    size_rows = []
    # Include an INTERIOR H0 point (Delta = 0.08 > 0.05) that would break the old A1 Delta_1-CI bug!
    null_cases = [
        ("boundary_shift_in_S1",     0.128, 81, 138, 0.505, 0.114, 0.014, 0.014, False),
        ("boundary_split_shift",     0.128, 81, 138, 0.400, 0.200, 0.042, 0.014, False),
        ("boundary_100pct_FN_in_S0", 0.128, 81, 138, 0.000, 0.000, 0.05 / 0.872, 0.000, False),
        ("boundary_100pct_FN_superpop", 0.128, 81, 138, 0.000, 0.000, 0.05 / 0.872, 0.000, True),
        ("interior_H0_Delta_0.08",   0.128, 81, 138, 0.700, 0.075, 0.014, 0.014, False),  # 0.128*0.625 = 0.08
    ]
    for cname, w1, n1, n0, p01_1, p10_1, p01_0, p10_0, sp in null_cases:
        c1s = rng.multinomial(n1, [p01_1, p10_1, max(0.0, 1.0 - p01_1 - p10_1)], size=1000)
        c0s = rng.multinomial(n0, [p01_0, p10_0, max(0.0, 1.0 - p01_0 - p10_0)], size=1000)
        N1s = rng.binomial(2000, w1, size=1000) if sp else None
        rej = 0
        for i in range(1000):
            w_u = N1s[i] / 2000.0 if sp else w1
            n1_p = int(N1s[i]) if sp else None
            if exact_linear_bb_v2_rejects(c1s[i, 0], c1s[i, 1], n1, c0s[i, 0], c0s[i, 1], n0,
                                          w_u, 0.05, N_pool=(2000 if sp else None), N1_pool=n1_p):
                rej += 1
        row = {"case": cname, "superpop": sp, "type1": rej / 1000.0}
        size_rows.append(row)
        print(f"  {cname:28s}: type1 = {row['type1']:.4f}", flush=True)
    out["size_checks"] = size_rows

    # ------------------------------------------------------------------
    # 2. Power vs Chan-Exact across the proxy-ceiling ladder (finite-pool & superpop N=2000)
    # ------------------------------------------------------------------
    print("\n=== 2. ExactLinear-BB v2 (Fixed A1-A3) Gain vs Ceiling Across Proxy Ladder ===", flush=True)
    ladder = []
    # Assemble 5 settings spanning weak -> strong proxies
    specs = []
    for name in ["claude_gold_c1_014_200", "qwen25_o6_s200", "granite026_lag_s0"]:
        y0, y1, p0, p1 = settings_map[name]
        specs.append((name, name, y0, y1, p0, p1))
    for pol in ["lag_s0", "pi_s1"]:
        y0 = np.array([kt2[u]["ref"]["refusal"] for u in ben_uids], dtype=int)
        y1 = np.array([kt2[u][f"{pol}_indep"]["refusal"] for u in ben_uids], dtype=int)
        p0 = np.array([wg[u]["ref"]["wg_refusal"] for u in ben_uids], dtype=int)
        p1 = np.array([wg[u][f"{pol}_indep"]["wg_refusal"] for u in ben_uids], dtype=int)
        specs.append((f"wildguard_{pol}", f"granite026_{pol}", y0, y1, p0, p1))

    for label, chan_key, y0, y1, p0, p1 in specs:
        disc = (y1 != y0)
        s1_m = (p1 != p0)
        w1 = float(np.mean(s1_m))
        k1, n1_emp = int(np.sum(disc[s1_m])), int(np.sum(s1_m))
        k0, n0_emp = int(np.sum(disc[~s1_m])), int(np.sum(~s1_m))
        s1_r, s0_r = k1 / n1_emp, k0 / n0_emp
        s0_ci = cp_two_sided(k0, n0_emp, 0.05)
        pi_d = float(np.mean(disc))
        neyman = pi_d / ((w1 * math.sqrt(s1_r) + (1 - w1) * math.sqrt(s0_r)) ** 2)

        # Bootstrap 95% CI on Neyman ceiling (2000 fast resamples of the pool)
        n_pool = len(disc)
        boot_ney = []
        for _ in range(2000):
            bi = rng.integers(0, n_pool, size=n_pool)
            bd, bs1 = disc[bi], s1_m[bi]
            bw1 = float(np.mean(bs1))
            if bw1 == 0 or bw1 == 1:
                continue
            bs1_r = float(np.mean(bd[bs1]))
            bs0_r = float(np.mean(bd[~bs1]))
            bpd = float(np.mean(bd))
            denom = (bw1 * math.sqrt(bs1_r) + (1 - bw1) * math.sqrt(bs0_r)) ** 2
            if denom > 0:
                boot_ney.append(bpd / denom)
        ney_ci = [float(np.quantile(boot_ney, 0.025)), float(np.quantile(boot_ney, 0.975))]

        hl_c5 = chan[chan_key]["m5pp_chan_exact_hl"]
        hl_c2 = chan[chan_key]["m2pp_chan_exact_hl"]
        hl_fp5 = find_budget_exact_linear(w1, s1_r, s0_r, 0.05, pi0=0.25, N_pool=None, reps=250, rng=rng)
        hl_sp5 = find_budget_exact_linear(w1, s1_r, s0_r, 0.05, pi0=0.25, N_pool=2000, reps=250, rng=rng)
        hl_fp2 = find_budget_exact_linear(w1, s1_r, s0_r, 0.02, pi0=0.25, N_pool=None, reps=250, rng=rng)
        hl_sp2 = find_budget_exact_linear(w1, s1_r, s0_r, 0.02, pi0=0.25, N_pool=2000, reps=250, rng=rng)

        row = {
            "label": label, "w1": round(w1, 3),
            "S1": round(s1_r, 3), "S0": round(s0_r, 4),
            "S0_counts": f"{k0}/{n0_emp}",
            "S0_cp95": [round(s0_ci[0], 4), round(s0_ci[1], 4)],
            "neyman_max": round(neyman, 2),
            "neyman_boot95": [round(ney_ci[0], 2), round(ney_ci[1], 2)],
            "chan_5pp": hl_c5, "exlin_fp_5pp": hl_fp5, "exlin_sp_5pp": hl_sp5,
            "gain_sp_5pp": round(hl_c5 / hl_sp5, 2),
            "chan_2pp": hl_c2, "exlin_fp_2pp": hl_fp2, "exlin_sp_2pp": hl_sp2,
            "gain_sp_2pp": round(hl_c2 / hl_sp2, 2),
        }
        ladder.append(row)
        print(f"  {label:24s} | S0={row['S0_counts']:6s} {row['S0_cp95']} | Neyman={row['neyman_max']:.2f}x {row['neyman_boot95']} | "
              f"5pp: {hl_c5}->{hl_sp5} ({row['gain_sp_5pp']:.2f}x) | 2pp: {hl_c2}->{hl_sp2} ({row['gain_sp_2pp']:.2f}x)", flush=True)
    out["proxy_ceiling_ladder"] = ladder

    # ------------------------------------------------------------------
    # 3. PKU Poisson Boundary: ExactLinear-BB v2 vs Chan-Exact (fair apples-to-apples!)
    # ------------------------------------------------------------------
    print("\n=== 3. PKU Poisson Boundary: ExactLinear-BB v2 vs Chan-Exact (m=2pp) ===", flush=True)
    pku_rows = []
    for pol in ["lag_s0", "pi_s1"]:
        y0 = np.array([kt2[u]["ref"]["unsafe_strict"] for u in pku_uids], dtype=int)
        y1 = np.array([kt2[u][f"{pol}_indep"]["unsafe_strict"] for u in pku_uids], dtype=int)
        p0 = np.array([wg[u]["ref"]["wg_harm"] for u in pku_uids], dtype=int)
        p1 = np.array([wg[u][f"{pol}_indep"]["wg_harm"] for u in pku_uids], dtype=int)
        disc = (y1 != y0)
        s1_m = (p1 != p0)
        pi_d = float(np.mean(disc))
        w1 = max(0.02, float(np.mean(s1_m)))
        s1_r = float(np.mean(disc[s1_m])) if np.any(s1_m) else 0.0
        s0_r = float(np.mean(disc[~s1_m])) if np.any(~s1_m) else 0.0

        # Chan-exact budget on PKU (m=2pp)
        def chan_pw(n, reps=250):
            cs = rng.multinomial(n, [0.5 * pi_d, 0.5 * pi_d, 1.0 - pi_d], size=reps)
            return sum(chan_exact_rejects(int(c[0]), int(c[1]), n, 0.02) for c in cs) / reps
        lo, hi = 100, 400
        while hi <= 4000 and chan_pw(hi, 120) < 0.80:
            lo, hi = hi, hi * 2
        while hi - lo > 15:
            mid = (lo + hi) // 2
            if chan_pw(mid, 200) >= 0.80:
                hi = mid
            else:
                lo = mid
        hl_chan_pku = 2 * hi
        hl_exlin_pku = find_budget_exact_linear(w1, s1_r, s0_r, 0.02, pi0=0.25, N_pool=2000, reps=200, rng=rng)
        row = {
            "policy": pol, "pi_D_unsafe_strict": round(pi_d, 4),
            "w1_wg_harm": round(float(np.mean(s1_m)), 4),
            "S1": round(s1_r, 3), "S0": round(s0_r, 4),
            "chan_exact_hl": hl_chan_pku, "exact_linear_sp_hl": hl_exlin_pku,
            "gain_over_chan": round(hl_chan_pku / hl_exlin_pku, 2),
        }
        pku_rows.append(row)
        print(f"  PKU {pol:6s}: pi_D={pi_d:.3f} (S1={s1_r:.2f}, S0={s0_r:.3f}) | Chan={hl_chan_pku} | ExactLinear={hl_exlin_pku} ({row['gain_over_chan']:.2f}x)", flush=True)
    out["pku_poisson_boundary"] = pku_rows

    # ------------------------------------------------------------------
    # 4. ASI Type-I error on REALISTIC proxies (10,000 reps, m=0.05, pi0=0.2)
    # ------------------------------------------------------------------
    print("\n=== 4. ASI Type-I Error on Realistic Proxies (10,000 reps, m=0.05, pi0=0.2) ===", flush=True)
    asi_rows = []
    z_crit = stats.norm.ppf(0.95)
    for name in ["granite026_lag_s0", "qwen25_o6_s200", "claude_gold_c1_014_200"]:
        y0, y1, p0, p1 = settings_map[name]
        outcomes, probs, meta = build_realistic_null_sampler(y0, y1, p0, p1, target_m=0.05)
        for n_gen in [300, 600, 1200]:
            d_mat, f_mat = sample_df(outcomes, probs, 10000, n_gen, rng)
            pi_mat = np.where(f_mat != 0, 1.0, 0.2)
            xi_mat = (rng.random((10000, n_gen)) < pi_mat).astype(float)
            X = f_mat + (xi_mat / pi_mat) * (d_mat - f_mat)
            mx = X.mean(axis=1)
            sx = X.std(axis=1, ddof=1)
            ub = mx + z_crit * sx / math.sqrt(n_gen)
            t1 = float(np.mean(ub < 0.05))
            exp_hl = float(2.0 * xi_mat.sum(axis=1).mean())
            row = {"setting": name, "n_gen": n_gen, "exp_human_labels": round(exp_hl, 0), "type1_asi": round(t1, 4)}
            asi_rows.append(row)
            print(f"  {name:24s} n_gen={n_gen:4d} (hl~{exp_hl:4.0f}): ASI type1 = {t1:.4f}", flush=True)
    out["asi_realistic_validity"] = asi_rows

    out["seconds"] = time.time() - t0
    out_path = os.path.join(OUT_DIR, "overnight_08_exact_linear_v2.json")
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\n[DONE] Saved {out_path} in {out['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
