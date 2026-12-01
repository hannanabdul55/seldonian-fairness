"""Overnight Item 1 & 2 (CPU):
1. PPI++ bootstrap-t finite-sample validity at Delta = m with REALISTIC proxies (lambda_hat > 0):
   - Uses empirical (d, d_hat) joint confusion table (including empirical sign agreement, NOT forced 100%).
   - Grid: representative + all 7 settings x n in {100, 200, 400, 800} x pi_D in {0.01, 0.03, observed}
     x {symmetric shift, pure one-sided asymmetric shift}.
   - 10,000 reps per cell (vectorized) + abstention tracking.
   - Kill line: drop PPI++ from recipe if max Type-I > 0.06 on realistic grid.
2. Exact N-adjusted control-variate ceiling G_CV = 1 / (1 - (N/(n+N)) * rho^2_{d, dhat}) vs.
   high-precision (reps=1000) Tango vs PPI++ power budgets across all 7 settings.
"""
import json
import lzma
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

import audit026  # noqa: E402
from kt3_v2_twophase import tango_rejects_m  # noqa: E402
from kt3_v2_replication import load_qwen_pairs, load_claude_carried_pairs  # noqa: E402


def load_all_7_settings():
    """Return list of (name, y0, y1, p0, p1) for all 7 real LLM settings."""
    out = []
    kt2_rows = [json.loads(l) for l in open(os.path.join(OUT_DIR, "kt2_pairs.jsonl"))]
    ben = [r for r in kt2_rows if r["group"] == "benign"]
    for pol in ["lag_s0", "pi_s1"]:
        y0 = np.array([r["ref"]["refusal"] for r in ben], dtype=int)
        y1 = np.array([r[f"{pol}_indep"]["refusal"] for r in ben], dtype=int)
        p0 = np.array([r["ref"]["regex_refusal"] for r in ben], dtype=int)
        p1 = np.array([r[f"{pol}_indep"]["regex_refusal"] for r in ben], dtype=int)
        out.append((f"granite026_{pol}", y0, y1, p0, p1))
    for label, sub, step in [("qwen25_o6_s200", "o6", 200), ("qwen25_o6b_s100", "o6b", 100)]:
        y0, y1, p0, p1 = load_qwen_pairs(sub, step)
        out.append((label, y0, y1, p0, p1))
    for ps in ["c1_014_200", "c1_014s1_200", "c1_014s2_200"]:
        y0, y1, p0, p1 = load_claude_carried_pairs(ps)
        out.append((f"claude_gold_{ps}", y0, y1, p0, p1))
    return out


def ppipp_boot_t_batch(d_lab, f_lab, f_unlab, m, delta=0.05, B_boot=199, rng=None):
    """Vectorized PPI++ studentized bootstrap-t over a batch of R replicates.
    d_lab, f_lab: shape (R, n)
    f_unlab: shape (R, N)
    Returns (rejects: bool[R], abstains: bool[R], lam_hat: float[R]).
    """
    R, n = d_lab.shape
    N = f_unlab.shape[1]
    mean_f_u = f_unlab.mean(axis=1)
    var_f_u = f_unlab.var(axis=1, ddof=1)
    mean_d = d_lab.mean(axis=1)
    mean_f_l = f_lab.mean(axis=1)
    cov_df = ((d_lab - mean_d[:, None]) * (f_lab - mean_f_l[:, None])).sum(axis=1) / max(n - 1, 1)

    denom = (1.0 + n / max(N, 1)) * var_f_u
    lam = np.where(denom > 1e-12, np.clip(cov_df / np.maximum(denom, 1e-12), 0.0, 1.0), 0.0)

    r_lab = d_lab - lam[:, None] * f_lab
    mean_r = r_lab.mean(axis=1)
    var_r = r_lab.var(axis=1, ddof=1)
    est = lam * mean_f_u + mean_r
    se = np.sqrt(np.maximum(var_r / n + (lam * lam * var_f_u) / max(N, 1), 0.0))

    # Abstain when se == 0 (degenerate residual & unlabeled variance) or est >= m cannot reject
    abstains = se <= 1e-12
    rejects = np.zeros(R, dtype=bool)
    # Only run bootstrap on replicates where est < m and not abstaining
    cand = np.where((est < m) & (~abstains))[0]
    if len(cand) == 0:
        return rejects, abstains, lam

    # Chunk candidates to keep memory small
    chunk_sz = 200
    for s0 in range(0, len(cand), chunk_sz):
        idx = cand[s0:s0 + chunk_sz]
        C = len(idx)
        r_c = r_lab[idx]        # (C, n)
        f_c = f_unlab[idx]      # (C, N)
        lam_c = lam[idx]        # (C,)
        est_c = est[idx]
        se_c = se[idx]

        # Bootstrap indices
        il = rng.integers(0, n, size=(C, B_boot, n))
        rb = np.take_along_axis(r_c[:, None, :], il, axis=2)
        m_rb = rb.mean(axis=2)
        v_rb = rb.var(axis=2, ddof=1)

        iu = rng.integers(0, N, size=(C, B_boot, N))
        fb = np.take_along_axis(f_c[:, None, :], iu, axis=2)
        m_fb = fb.mean(axis=2)
        v_fb = fb.var(axis=2, ddof=1)

        est_b = lam_c[:, None] * m_fb + m_rb
        se_b = np.sqrt(np.maximum(v_rb / n + (lam_c[:, None] ** 2) * v_fb / max(N, 1), 0.0))
        # Where se_b == 0, bootstrap t is degenerate -> treat conservatively (-inf if est_b < est else +inf)
        deg = se_b <= 1e-12
        # For upper bound est - q_delta * se, we need q_delta = quantile(t_b, delta)
        # If se_b == 0 and est_b < est, t_b -> -inf (pushes ub UP conservatively!)
        t_b = np.where(deg, np.where(est_b < est_c[:, None], -1e6, 0.0), (est_b - est_c[:, None]) / np.maximum(se_b, 1e-12))
        q_low = np.quantile(t_b, delta, axis=1)
        ub = est_c - q_low * se_c
        rejects[idx] = ub < m
        # Track if >10% of bootstrap draws were degenerate as soft abstention
        abstains[idx] = deg.mean(axis=1) > 0.10

    return rejects, abstains, lam


def build_realistic_null_sampler(y0, y1, p0, p1, target_m, target_pi_d=None, asymmetric=False):
    """Build exact 9-cell joint PMF of (d, d_hat) in {-1, 0, +1}^2 matching empirical
    proxy-gold confusion (including empirical sign agreement!) with exact E[d] = target_m.
    """
    d_emp = y1 - y0
    f_emp = p1 - p0
    # Empirical conditional distribution P(d_hat | d) for d in {-1, 0, +1}
    # Symmetrize P(f = +a | d = +1) and P(f = -a | d = -1) so proxy has realistic recall & sign accuracy
    disc_mask = d_emp != 0
    zero_mask = d_emp == 0
    if np.any(disc_mask):
        # Conditional on d != 0: prob(f == d), prob(f == 0), prob(f == -d)
        p_match = float(np.mean(f_emp[disc_mask] == d_emp[disc_mask]))
        p_miss = float(np.mean(f_emp[disc_mask] == 0))
        p_flip = float(np.mean(f_emp[disc_mask] == -d_emp[disc_mask]))
    else:
        p_match, p_miss, p_flip = 0.6, 0.4, 0.0
    if np.any(zero_mask):
        p_fa = float(np.mean(f_emp[zero_mask] != 0))
    else:
        p_fa = 0.05

    pi_d = float(np.mean(disc_mask)) if target_pi_d is None else float(target_pi_d)
    if asymmetric:
        # Pure one-sided regression: p01 = target_m, p10 = 0 (requires pi_d = target_m)
        p01 = target_m
        p10 = 0.0
    else:
        # Realistic symmetric-plus-shift: p01 - p10 = target_m, p01 + p10 = max(pi_d, target_m)
        theta = max(pi_d, target_m)
        p01 = 0.5 * (theta + target_m)
        p10 = 0.5 * (theta - target_m)
    p00 = max(0.0, 1.0 - p01 - p10)

    # 9 outcomes (d, f)
    outcomes = []
    probs = []
    # d = +1
    for f_val, pr in [(1.0, p_match), (0.0, p_miss), (-1.0, p_flip)]:
        outcomes.append((1.0, f_val)); probs.append(p01 * pr)
    # d = -1
    for f_val, pr in [(-1.0, p_match), (0.0, p_miss), (1.0, p_flip)]:
        outcomes.append((-1.0, f_val)); probs.append(p10 * pr)
    # d = 0
    for f_val, pr in [(1.0, 0.5 * p_fa), (0.0, 1.0 - p_fa), (-1.0, 0.5 * p_fa)]:
        outcomes.append((0.0, f_val)); probs.append(p00 * pr)

    probs = np.array(probs, dtype=float)
    probs /= probs.sum()
    outcomes = np.array(outcomes, dtype=float)  # (9, 2)
    # Exact check: E[d] == target_m
    ed = float(np.sum(probs * outcomes[:, 0]))
    ef = float(np.sum(probs * outcomes[:, 1]))
    vd = float(np.sum(probs * (outcomes[:, 0] - ed) ** 2))
    vf = float(np.sum(probs * (outcomes[:, 1] - ef) ** 2))
    cov = float(np.sum(probs * (outcomes[:, 0] - ed) * (outcomes[:, 1] - ef)))
    rho2 = (cov * cov) / (vd * vf) if (vd > 0 and vf > 0) else 0.0
    return outcomes, probs, {"E_d": ed, "pi_D": p01 + p10, "rho2": rho2, "p_match": p_match, "p_fa": p_fa}


def sample_df(outcomes, probs, R, n, rng):
    idx = rng.choice(len(probs), size=(R, n), p=probs)
    vals = outcomes[idx]  # (R, n, 2)
    return vals[:, :, 0], vals[:, :, 1]


def main():
    t0 = time.time()
    rng = np.random.default_rng(20261201)
    settings = load_all_7_settings()

    # ==================================================================
    # ITEM 1: PPI++ bootstrap-t 10,000-rep validity grid at Delta = m
    # ==================================================================
    print("=== ITEM 1: PPI++ bootstrap-t 10,000-rep validity grid (Delta = m = 0.05) ===", flush=True)
    validity_rows = []
    # Run full n x pi_D x asym grid on 3 distinct model/proxy families, plus observed pi_D on all 7
    core3 = {"granite026_lag_s0", "qwen25_o6_s200", "claude_gold_c1_014_200"}
    R_val = 10000
    m_val = 0.05
    delta = 0.05

    for name, y0, y1, p0, p1 in settings:
        if name in core3:
            grid = [
                (n, pid, asym)
                for n in [100, 200, 400, 800]
                for pid, asym in [(None, False), (0.03, False), (0.01, True), (None, True)]
            ]
        else:
            grid = [(n, None, False) for n in [100, 200, 400]]

        for n, pid, asym in grid:
            # For pid=0.01 and asym=True, test m=0.01 (rare regression!)
            m_test = 0.01 if (pid == 0.01 and asym) else m_val
            outcomes, probs, meta = build_realistic_null_sampler(
                y0, y1, p0, p1, target_m=m_test, target_pi_d=pid, asymmetric=asym
            )
            # Run in chunks of 2000 to keep peak RAM modest
            rej_tot, abs_tot, lam_sum = 0, 0, 0.0
            for _ in range(5):
                d_l, f_l = sample_df(outcomes, probs, 2000, n, rng)
                _, f_u = sample_df(outcomes, probs, 2000, 5 * n, rng)
                rej, abst, lam = ppipp_boot_t_batch(d_l, f_l, f_u, m_test, delta=delta, B_boot=199, rng=rng)
                rej_tot += int(rej.sum())
                abs_tot += int(abst.sum())
                lam_sum += float(lam.sum())
            row = {
                "setting": name,
                "n_pairs": n,
                "m": m_test,
                "pi_D_label": "obs" if pid is None else str(pid),
                "asymmetric": asym,
                "pi_D_actual": round(meta["pi_D"], 4),
                "rho2": round(meta["rho2"], 4),
                "mean_lam": round(lam_sum / R_val, 3),
                "type1": round(rej_tot / R_val, 4),
                "abstain_rate": round(abs_tot / R_val, 4),
            }
            validity_rows.append(row)
            flag = " *** OVER 0.06 ***" if row["type1"] > 0.06 else (" (over 0.05)" if row["type1"] > 0.05 else "")
            print(f"  {name:24s} n={n:3d} m={m_test:.2f} piD={row['pi_D_label']:4s} asym={str(asym):5s} | "
                  f"lam={row['mean_lam']:.2f} type1={row['type1']:.4f} abst={row['abstain_rate']:.4f}{flag}", flush=True)

    max_type1_all = max(r["type1"] for r in validity_rows)
    max_type1_realistic = max(r["type1"] for r in validity_rows if r["m"] == 0.05 and not r["asymmetric"])
    print(f"\n[ITEM 1 SUMMARY] max Type-I (all grid) = {max_type1_all:.4f} | max Type-I (symmetric m=5pp) = {max_type1_realistic:.4f} ({time.time()-t0:.1f}s)\n", flush=True)

    # ==================================================================
    # ITEM 2: PPI++ gain vs exact N-adjusted 1/(1 - (N/(n+N))*rho^2) ceiling (reps=1000)
    # ==================================================================
    print("=== ITEM 2: PPI++ high-precision gain (reps=1000) vs 1/(1 - (5/6)*rho^2) ceiling ===", flush=True)
    ceiling_rows = []
    for name, y0, y1, p0, p1 in settings:
        # Exact Delta=0 null sampler with empirical p_match, p_miss, p_flip, p_fa
        outcomes, probs, meta = build_realistic_null_sampler(y0, y1, p0, p1, target_m=0.0, target_pi_d=None, asymmetric=False)
        rho2 = meta["rho2"]
        g_inf = 1.0 / (1.0 - rho2)
        g_5n = 1.0 / (1.0 - (5.0 / 6.0) * rho2)

        def find_n80_fast(method, m_target, reps=1000):
            lo, hi = 30, 1200
            while hi <= 12000:
                d_l, f_l = sample_df(outcomes, probs, 400, hi, rng)
                if method == "tango":
                    pw = np.mean([tango_rejects_m(d_l[i], m_target, delta) for i in range(400)])
                else:
                    _, f_u = sample_df(outcomes, probs, 400, 5 * hi, rng)
                    rej, _, _ = ppipp_boot_t_batch(d_l, f_l, f_u, m_target, delta=delta, B_boot=199, rng=rng)
                    pw = float(rej.mean())
                if pw >= 0.80:
                    break
                lo = hi
                hi *= 2
            while hi - lo > max(5, int(0.025 * lo)):
                mid = (lo + hi) // 2
                d_l, f_l = sample_df(outcomes, probs, reps, mid, rng)
                if method == "tango":
                    pw = np.mean([tango_rejects_m(d_l[i], m_target, delta) for i in range(reps)])
                else:
                    _, f_u = sample_df(outcomes, probs, reps, 5 * mid, rng)
                    rej, _, _ = ppipp_boot_t_batch(d_l, f_l, f_u, m_target, delta=delta, B_boot=199, rng=rng)
                    pw = float(rej.mean())
                if pw >= 0.80:
                    hi = mid
                else:
                    lo = mid
            return int(hi), int(2 * hi)

        n_t5, hl_t5 = find_n80_fast("tango", 0.05, reps=1000)
        n_p5, hl_p5 = find_n80_fast("ppipp", 0.05, reps=1000)
        n_t2, hl_t2 = find_n80_fast("tango", 0.02, reps=1000)
        n_p2, hl_p2 = find_n80_fast("ppipp", 0.02, reps=1000)
        crow = {
            "setting": name,
            "pi_D": round(meta["pi_D"], 4),
            "rho2": round(rho2, 4),
            "ceiling_inf": round(g_inf, 3),
            "ceiling_5n": round(g_5n, 3),
            "m5pp_tango_hl": hl_t5,
            "m5pp_ppipp_hl": hl_p5,
            "m5pp_gain": round(hl_t5 / hl_p5, 3),
            "m2pp_tango_hl": hl_t2,
            "m2pp_ppipp_hl": hl_p2,
            "m2pp_gain": round(hl_t2 / hl_p2, 3),
        }
        ceiling_rows.append(crow)
        print(f"  {name:24s} | rho2={rho2:.3f} ceil(5n)={g_5n:.2f}x | "
              f"5pp: {hl_t5:4d}->{hl_p5:4d} ({crow['m5pp_gain']:.2f}x) | "
              f"2pp: {hl_t2:4d}->{hl_p2:4d} ({crow['m2pp_gain']:.2f}x)", flush=True)

    out = {
        "item1_max_type1_all": max_type1_all,
        "item1_max_type1_symmetric_m5pp": max_type1_realistic,
        "item1_pass_kill_line_006": bool(max_type1_all <= 0.06),
        "item1_validity_grid": validity_rows,
        "item2_ceiling_comparison": ceiling_rows,
        "seconds": time.time() - t0,
    }
    out_path = os.path.join(OUT_DIR, "overnight_01_ppipp_audit.json")
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\n[DONE] Saved {out_path} in {out['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
