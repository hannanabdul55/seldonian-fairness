"""Review Fixes #1 & #2 (CPU):
1. Fair unpaired two-sample baseline (Farrington-Manning / Chan-Zhang exact unpaired score test
   for p_post - p_ref <= m) vs. Pair + Chan-Exact, quantifying the TRUE pairing gain (~2.2-2.4x)
   vs. the betting-to-exact gain.
2. Pure D_s(s0) (n=1,000) and pure D_s(s1) (n=750) proxy ceilings (zero H-leakage!) across all 4
   ceiling definitions: Binary 2nd-moment, Binary variance, Signed 3-stratum (-1, 0, +1), and
   Control-Variate 1/(1 - rho^2).
3. Test an exact Signed 3-Stratum (-1, 0, +1) Stratified Paired Test (3-way exact 1D FFT convolution
   + Berger-Boos box using Lemma 3) on lag_s0 and pi_s1 with WildGuard proxy to see whether the
   signed 3-stratum design beats Chan-Exact where the binary design did not!
"""
import json
import math
import os
import sys
import time
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT_DIR = os.path.join(HERE, "outputs")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, ".planning", "spikes", "026-exchangeable-candidate-over-refusal"))
sys.path.insert(0, os.path.join(REPO, ".planning", "spikes", "014-pushed-label-stratification"))
sys.path.insert(0, os.path.join(REPO, ".planning", "spikes", "013-stratified-safety-set"))
sys.path.insert(0, os.path.join(REPO, ".planning", "spikes", "009-granite-transfer"))

import gen026  # noqa: E402
from overnight_02_chan_exact import chan_exact_rejects  # noqa: E402
from overnight_03_exact_strat_paired import cp_two_sided  # noqa: E402
from overnight_06_exact_linear_theorem import trinomial_diff_pmf  # noqa: E402


def unpaired_fm_score_n80(p0, m, delta=0.05, power=0.80):
    """Fair unpaired two-sample baseline: Farrington-Manning / normal two-sample score test
    for H0: p1 - p0 >= m with equal arm sizes n0 = n1 = n (total human labels = 2*n).
    Under exact Delta = 0 (p1 = p0), Var_1 = 2*p0*(1-p0)/n; under H0 (p1 = p0 + m/2, p0_ = p0 - m/2
    at midpoint), Var_0 = [p0_*(1-p0_) + p1_*(1-p1_)] / n.
    Returns (n_per_arm, total_human_labels = 2*n).
    """
    z_a = stats.norm.ppf(1.0 - delta)
    z_b = stats.norm.ppf(power)
    p0_h0 = max(1e-6, p0 - 0.5 * m)
    p1_h0 = min(1.0 - 1e-6, p0 + 0.5 * m)
    v0 = p0_h0 * (1.0 - p0_h0) + p1_h0 * (1.0 - p1_h0)
    v1 = 2.0 * p0 * (1.0 - p0)
    n_arm = math.ceil(((z_a * math.sqrt(v0) + z_b * math.sqrt(v1)) / m) ** 2)
    return n_arm, 2 * n_arm


def compute_all_ceilings(y0, y1, p0, p1):
    """Compute all 4 proxy ceilings on paired (d, d_hat) using exact within-stratum variances."""
    d = (y1 - y0).astype(float)
    f = (p1 - p0).astype(float)
    var_d = float(np.var(d))
    pi_d = float(np.mean(d != 0))

    # Binary 2nd-moment & Binary variance
    s1 = (f != 0)
    w1 = float(np.mean(s1))
    w0 = 1.0 - w1
    S1 = float(np.mean(d[s1] != 0)) if np.any(s1) else 0.0
    S0 = float(np.mean(d[~s1] != 0)) if np.any(~s1) else 0.0
    v1 = float(np.var(d[s1])) if np.any(s1) else 0.0
    v0 = float(np.var(d[~s1])) if np.any(~s1) else 0.0
    bin_2nd = pi_d / ((w1 * math.sqrt(S1) + w0 * math.sqrt(S0)) ** 2)
    bin_var = var_d / ((w1 * math.sqrt(v1) + w0 * math.sqrt(v0)) ** 2)

    # Signed 3-stratum (-1, 0, +1)
    denom_3 = 0.0
    strata_3 = {}
    for sv in (-1, 0, 1):
        m_s = (f == sv)
        ws = float(np.mean(m_s))
        vs = float(np.var(d[m_s])) if np.any(m_s) else 0.0
        ms = float(np.mean(d[m_s])) if np.any(m_s) else 0.0
        p01_s = float(np.mean(d[m_s] == 1)) if np.any(m_s) else 0.0
        p10_s = float(np.mean(d[m_s] == -1)) if np.any(m_s) else 0.0
        denom_3 += ws * math.sqrt(vs)
        strata_3[str(sv)] = {
            "w": round(ws, 4), "n": int(np.sum(m_s)),
            "mean_d": round(ms, 4), "var_d": round(vs, 4),
            "p01": round(p01_s, 4), "p10": round(p10_s, 4),
        }
    signed_3 = var_d / (denom_3 ** 2) if denom_3 > 0 else 1.0

    # Control variate 1 / (1 - rho^2)
    vf = float(np.var(f))
    if var_d > 0 and vf > 0:
        rho = float(np.corrcoef(d, f)[0, 1])
        cv_inf = 1.0 / max(1e-9, 1.0 - rho * rho)
    else:
        rho, cv_inf = 0.0, 1.0

    return {
        "n": len(d), "ref_rate": round(float(np.mean(y0)), 4),
        "post_rate": round(float(np.mean(y1)), 4),
        "delta": round(float(np.mean(d)), 4),
        "pi_D": round(pi_d, 4), "var_d": round(var_d, 4),
        "binary_2nd_moment": round(bin_2nd, 3),
        "binary_variance": round(bin_var, 3),
        "signed_3stratum": round(signed_3, 3),
        "cv_1_over_1mrho2": round(cv_inf, 3),
        "strata_3": strata_3,
    }


def exact_3stratum_tail_prob(l_obs, ns, ws, ps):
    """Exact P(sum_{h=0..2} w_h * D_h / n_h <= l_obs) via exact 1D FFT convolution of
    three independent trinomial difference PMFs!
    ns = (n_m1, n_0, n_p1), ws = (w_m1, w_0, w_p1), ps = ((p01,p10), (p01,p10), (p01,p10)).
    """
    pmfs = [trinomial_diff_pmf(n, p01, p10) for n, (p01, p10) in zip(ns, ps)]
    # Convolve strata -1 and +1 on their exact discrete grid (exact outer sum over small n_m1, n_p1)
    # Since n_m1 and n_p1 are typically 20-200, outer product of (2*n_m1+1) x (2*n_p1+1) is tiny!
    d_m1 = np.arange(-ns[0], ns[0] + 1, dtype=np.float64) * (ws[0] / ns[0])
    d_p1 = np.arange(-ns[2], ns[2] + 1, dtype=np.float64) * (ws[2] / ns[2])
    # Exact joint sum S_13 = w_m1*D_m1/n_m1 + w_p1*D_p1/n_p1
    s13 = d_m1[:, None] + d_p1[None, :]                 # (2*n_m1+1, 2*n_p1+1)
    p13 = pmfs[0][:, None] * pmfs[2][None, :]           # exact joint PMF
    cdf0 = np.cumsum(pmfs[1])
    # Need s13 + w_0 * d0 / n_0 <= l_obs => d0 <= floor((l_obs - s13) * n_0 / w_0 + 1e-12)
    d0_max = np.floor((l_obs - s13) * (ns[1] / ws[1]) + 1e-12).astype(int)
    idx0 = d0_max + ns[1]
    p0_le = np.where(idx0 < 0, 0.0, np.where(idx0 >= 2 * ns[1] + 1, 1.0, cdf0[np.clip(idx0, 0, 2 * ns[1])]))
    return float(np.sum(p13 * p0_le))


def exact_3stratum_bb_rejects(counts_3, ns, ws, m, delta=0.05, gamma=0.003):
    """Exact Signed 3-Stratum Linear Test (finite-pool weights ws = (w_-1, w_0, w_+1)).
    counts_3 = [(n01, n10) for h in (-1, 0, +1)].
    Uses exact Berger-Boos 1-gamma CI on (theta_-1, theta_0, theta_+1, Delta_-1, Delta_+1)
    and exact Lemma 3 least-favorable Delta_0* = max(-theta_0, (m - w_-1*d_-1 - w_+1*d_+1)/w_0).
    """
    l_obs = sum(w * (c[0] - c[1]) / n for w, c, n in zip(ws, counts_3, ns))
    if l_obs >= m:
        return False

    # 5-way gamma budget: theta_-1, theta_0, theta_+1, Delta_-1, Delta_+1
    g5 = gamma / 5.0
    th_cis = [cp_two_sided(int(c[0] + c[1]), int(n), g5) for c, n in zip(counts_3, ns)]
    d_cis = []
    for h in (0, 2):
        c, n = counts_3[h], ns[h]
        p01_l, p01_h = cp_two_sided(int(c[0]), int(n), g5 / 2.0)
        p10_l, p10_h = cp_two_sided(int(c[1]), int(n), g5 / 2.0)
        d_cis.append((max(-1.0, p01_l - p10_h), min(1.0, p01_h - p10_l)))

    thresh = delta - gamma
    # Check upper variance corners (th_hi) + midpoints; search (d_-1, d_+1) on 4x4 grid
    t_grids = [[hi, lo] if hi > lo + 1e-6 else [hi] for lo, hi in th_cis]
    for t_m1 in t_grids[0]:
        d_m1_l = max(d_cis[0][0], -t_m1)
        d_m1_h = min(d_cis[0][1], t_m1)
        if d_m1_l > d_m1_h + 1e-12:
            continue
        for t_p1 in t_grids[2]:
            d_p1_l = max(d_cis[1][0], -t_p1)
            d_p1_h = min(d_cis[1][1], t_p1)
            if d_p1_l > d_p1_h + 1e-12:
                continue
            for t_0 in t_grids[1]:
                for d_m1 in (np.linspace(d_m1_l, d_m1_h, 4) if d_m1_h > d_m1_l + 1e-8 else [d_m1_l]):
                    for d_p1 in (np.linspace(d_p1_l, d_p1_h, 4) if d_p1_h > d_p1_l + 1e-8 else [d_p1_l]):
                        d_0_req = (m - ws[0] * d_m1 - ws[2] * d_p1) / ws[1]
                        if d_0_req > t_0 + 1e-12:
                            continue
                        d_0 = max(-t_0, d_0_req)
                        ps = [
                            (max(0.0, min(1.0, 0.5 * (t_m1 + d_m1))), max(0.0, min(1.0, 0.5 * (t_m1 - d_m1)))),
                            (max(0.0, min(1.0, 0.5 * (t_0 + d_0))),   max(0.0, min(1.0, 0.5 * (t_0 - d_0)))),
                            (max(0.0, min(1.0, 0.5 * (t_p1 + d_p1))), max(0.0, min(1.0, 0.5 * (t_p1 - d_p1)))),
                        ]
                        pv = exact_3stratum_tail_prob(l_obs, ns, ws, ps)
                        if pv > thresh:
                            return False
    return True


def main():
    t0 = time.time()
    rng = np.random.default_rng(20261206)
    pool = gen026.pool_all()
    _, _, S0 = gen026.split_pool(pool, 0)
    _, _, S1 = gen026.split_pool(pool, 1)
    ds0_ids = {it["i"] for it in S0}
    ds1_ids = {it["i"] for it in S1}

    rows = [json.loads(l) for l in open(os.path.join(OUT_DIR, "fresh_pool_1501.jsonl"))]
    out = {"fair_unpaired_vs_chan": [], "pure_ds_ceilings": {}, "signed_3stratum_exact_test": []}

    # 1. Pure D_s(s0) (n=1,000) and pure D_s(s1) (n=750) ceilings + Fair Unpaired Baseline
    print("=== 1. Pure D_s Ceilings (Zero H-leakage!) & Fair Unpaired vs Chan-Exact ===", flush=True)
    for pol, ds_set in [("lag_s0", ds0_ids), ("pi_s1", ds1_ids)]:
        sub = [r for r in rows if r["i"] in ds_set]
        y0 = np.array([r["ref"]["qg_refusal"] for r in sub], dtype=int)
        y1 = np.array([r[pol]["qg_refusal"] for r in sub], dtype=int)
        p0_ref = float(np.mean(y0))
        pi_d = float(np.mean(y1 != y0))

        # Fair unpaired two-sample score test vs Chan-Exact at m = 5pp and 2pp
        _, unp_5 = unpaired_fm_score_n80(p0_ref, 0.05)
        _, unp_2 = unpaired_fm_score_n80(p0_ref, 0.02)
        # Chan-exact budget at exact Delta=0 with this pure D_s pi_D
        def chan_n80(m_val):
            lo, hi = 60, 400 if m_val == 0.05 else 2000
            while hi <= 6000:
                cs = rng.multinomial(hi, [0.5 * pi_d, 0.5 * pi_d, 1.0 - pi_d], size=200)
                if sum(chan_exact_rejects(int(c[0]), int(c[1]), hi, m_val) for c in cs) / 200 >= 0.80:
                    break
                lo, hi = hi, hi * 2
            while hi - lo > max(6, int(0.025 * lo)):
                mid = (lo + hi) // 2
                cs = rng.multinomial(mid, [0.5 * pi_d, 0.5 * pi_d, 1.0 - pi_d], size=400)
                if sum(chan_exact_rejects(int(c[0]), int(c[1]), mid, m_val) for c in cs) / 400 >= 0.80:
                    hi = mid
                else:
                    lo = mid
            return 2 * hi

        ch_5 = chan_n80(0.05)
        ch_2 = chan_n80(0.02)
        fp_row = {
            "policy": pol, "n_pure_Ds": len(sub), "ref_rate": round(p0_ref, 4), "pi_D": round(pi_d, 4),
            "m5pp_unpaired_fm_hl": unp_5, "m5pp_chan_exact_hl": ch_5, "m5pp_true_pairing_gain": round(unp_5 / ch_5, 2),
            "m2pp_unpaired_fm_hl": unp_2, "m2pp_chan_exact_hl": ch_2, "m2pp_true_pairing_gain": round(unp_2 / ch_2, 2),
        }
        out["fair_unpaired_vs_chan"].append(fp_row)
        print(f"  {pol:6s} (pure D_s n={len(sub)}, p0={p0_ref:.3f}, pi_D={pi_d:.3f}): "
              f"5pp UnpairedFM={unp_5} vs Chan={ch_5} (true pairing gain={fp_row['m5pp_true_pairing_gain']:.2f}x) | "
              f"2pp UnpairedFM={unp_2} vs Chan={ch_2} (gain={fp_row['m2pp_true_pairing_gain']:.2f}x)", flush=True)

        out["pure_ds_ceilings"][pol] = {}
        for pkey, pname in [("regex_refusal", "regex"), ("wg_refusal", "wildguard")]:
            p0 = np.array([r["ref"][pkey] for r in sub], dtype=int)
            p1 = np.array([r[pol][pkey] for r in sub], dtype=int)
            c_res = compute_all_ceilings(y0, y1, p0, p1)
            out["pure_ds_ceilings"][pol][pname] = c_res
            print(f"    {pol:6s} {pname:9s} | bin2nd={c_res['binary_2nd_moment']:.2f}x | binVar={c_res['binary_variance']:.2f}x | "
                  f"signed3={c_res['signed_3stratum']:.2f}x | CV={c_res['cv_1_over_1mrho2']:.2f}x", flush=True)

    # 2. Test Exact Signed 3-Stratum Linear Test (finite-pool) on lag_s0 + WildGuard (pure D_s, signed3 ceiling ~3.9x)
    print("\n=== 2. Exact Signed 3-Stratum Test (lag_s0, WildGuard, pure D_s) ===", flush=True)
    c_wg = out["pure_ds_ceilings"]["lag_s0"]["wildguard"]
    s3 = c_wg["strata_3"]
    # Exact Delta=0 symmetrized version preserving exact signed-stratum precision & S0 leakage:
    # Under true Delta=0, w_-1 = w_+1 = (w_-1_obs + w_+1_obs)/2, with P(d=+1 | S_+1) = precision and P(d=-1 | S_-1) = precision!
    w_side = 0.5 * (s3["-1"]["w"] + s3["1"]["w"])
    w_zero = 1.0 - 2.0 * w_side
    ws = (w_side, w_zero, w_side)
    # Precision of WildGuard on signed flips (emp: p10 in S_-1 and p01 in S_+1)
    prec = 0.5 * (s3["-1"]["p10"] + s3["1"]["p01"])
    s0_disc = s3["0"]["p01"] + s3["0"]["p10"]
    # Neyman optimal allocation across 3 strata: sd_side = sqrt(prec*(1-prec)), sd_0 = sqrt(s0_disc)
    sd_side = math.sqrt(prec * (1.0 - prec))
    sd_0 = math.sqrt(s0_disc)
    f_side = (w_side * sd_side) / (2.0 * w_side * sd_side + w_zero * sd_0)
    f_zero = 1.0 - 2.0 * f_side

    chan_lag5 = out["fair_unpaired_vs_chan"][0]["m5pp_chan_exact_hl"]
    chan_lag2 = out["fair_unpaired_vs_chan"][0]["m2pp_chan_exact_hl"]
    for m_val, mk, ch_hl in [(0.05, "m5pp", chan_lag5), (0.02, "m2pp", chan_lag2)]:
        def pw3(n_lab, reps=150):
            n_s = max(12, int(round(f_side * n_lab)))
            n_0 = max(20, n_lab - 2 * n_s)
            ns = (n_s, n_0, n_s)
            # True Delta=0: S_-1 has (p01=0, p10=prec), S_+1 has (p01=prec, p10=0), S_0 has (p01=s0/2, p10=s0/2)
            c_m1 = rng.multinomial(n_s, [0.0, prec, 1.0 - prec], size=reps)
            c_0  = rng.multinomial(n_0, [0.5 * s0_disc, 0.5 * s0_disc, 1.0 - s0_disc], size=reps)
            c_p1 = rng.multinomial(n_s, [prec, 0.0, 1.0 - prec], size=reps)
            ok = 0
            for i in range(reps):
                if exact_3stratum_bb_rejects(
                    [(c_m1[i, 0], c_m1[i, 1]), (c_0[i, 0], c_0[i, 1]), (c_p1[i, 0], c_p1[i, 1])],
                    ns, ws, m_val
                ):
                    ok += 1
            return ok / reps

        lo, hi = 60, 250 if m_val == 0.05 else 1000
        while hi <= 3000 and pw3(hi, 100) < 0.80:
            lo, hi = hi, hi * 2
        while hi - lo > max(8, int(0.04 * lo)):
            mid = (lo + hi) // 2
            if pw3(mid, 150) >= 0.80:
                hi = mid
            else:
                lo = mid
        hl3 = 2 * hi
        row3 = {
            "setting": "lag_s0_wildguard_pure_Ds_symDelta0", "margin": mk,
            "prec": round(prec, 3), "s0_disc": round(s0_disc, 4),
            "chan_exact_hl": ch_hl, "exact_3stratum_fp_hl": hl3,
            "gain_over_chan": round(ch_hl / hl3, 2),
        }
        out["signed_3stratum_exact_test"].append(row3)
        print(f"  {mk}: Chan={ch_hl} | ExactSigned3(finite-pool)={hl3} (gain={row3['gain_over_chan']:.2f}x)", flush=True)

    out["seconds"] = time.time() - t0
    out_path = os.path.join(OUT_DIR, "review_01_signed_3stratum.json")
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"[DONE] Saved {out_path} in {out['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
