"""KT3 (CPU): Exact stratified signed betting plasmode on KT2 coupled vs. independent pairs.

Evaluates:
1. Plain paired betting on independent pairs (baseline)
2. Plain paired betting on coupled pairs (M4a alone)
3. Judge-discordance stratified signed betting on coupled pairs with rho_min >= 0.5 (M4a + M4b)
   - Proxy = REFUSAL_RE regex (`audit026.REFUSAL_RE`)
   - Gold = Qwen3Guard-Gen-4B refusal label

Pre-registered gates (delta = 0.05, power = 0.80, true Delta = 0 plasmode):
- Kill M4b if labels saved vs. plain paired betting (coupled) is < 1.5x at m = 2pp.
- Headline gate: combined M4a + M4b certifies m = 2pp with <= ~700 human labels
  (counting 2 human labels per non-identical pair, 0 per exact match).
  Otherwise downgrade headline to m = 5pp with <= ~300 human labels.

Also verifies empirical Type-I error <= delta under true Delta = m (validity check).
"""
import argparse
import json
import math
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)


def betting_rejects_m(X, M, m, delta=0.05):
    """Exact nonnegative supermartingale (Waudby-Smith & Ramdas) test of H0: E[X] >= m
    for X_t in [-M, +M].

    Uses predictable plug-in Kelly/ONS betting fraction lambda_t in [0, c_max]
    where c_max = 0.9 / (M - m), guaranteeing 1 + lambda_t * (m - X_t) > 0 always.
    Returns True if max_{t<=T} K_t(m) >= 1/delta (Ville's inequality).
    """
    log_thresh = math.log(1.0 / delta)
    c_max = 0.9 / (M - m)
    # Online Newton Step (ONS) on log(1 + lam * g_t) with g_t = m - X_t
    lam = 0.0
    a_ons = 1.0  # ridge / curvature accumulator
    log_w = 0.0
    max_log_w = 0.0
    for x in X:
        g = m - float(x)
        term = 1.0 + lam * g
        if term <= 0.0:
            # Should never happen because lam <= 0.9/(M - m) and g >= m - M
            return False
        log_w += math.log(term)
        if log_w > max_log_w:
            max_log_w = log_w
            if max_log_w >= log_thresh:
                return True
        # Predictable ONS update for next step
        z = g / term
        a_ons += z * z
        lam = lam + (2.0 / (2.0 - math.log(3.0))) * (z / a_ons)
        if lam < 0.0:
            lam = 0.0
        elif lam > c_max:
            lam = c_max
    return max_log_w >= log_thresh


def estimate_power(disc_pool, proxy_disc, exact_match, n_pairs, m, delta=0.05,
                   stratified=False, rho_min=0.5, reps=400, seed=42):
    """Estimate certification power and expected human labels at fixed n_pairs
    under exact true Delta = 0 (each discordant pair gets fresh i.i.d. +/-1 sign,
    preserving exact empirical pi_D within each proxy stratum S0 and S1).
    """
    rng = np.random.default_rng(seed)
    N = len(disc_pool)
    idx1 = np.where(proxy_disc == 1)[0]
    idx0 = np.where(proxy_disc == 0)[0]
    w1 = len(idx1) / N
    w0 = len(idx0) / N

    if stratified and len(idx1) > 0 and len(idx0) > 0:
        # Exact Neyman allocation for symmetric +/-1: Var(d | S_k) = pi_D(S_k), sd = sqrt(pi_D(S_k))
        s1 = math.sqrt(float(np.mean(disc_pool[idx1])) + 1e-9)
        s0 = math.sqrt(float(np.mean(disc_pool[idx0])) + 1e-9)
        q1_neyman = (w1 * s1) / (w1 * s1 + w0 * s0)
        q1 = float(np.clip(q1_neyman, rho_min * w1, 1.0 - rho_min * w0))
        q0 = 1.0 - q1
        M = max(w0 / q0, w1 / q1)
    else:
        stratified = False
        q1, q0 = w1, w0
        M = 1.0

    passes = 0
    total_labels = 0
    for _ in range(reps):
        signs = np.where(rng.random(n_pairs) < 0.5, 1.0, -1.0)
        if not stratified:
            sel = rng.integers(0, N, size=n_pairs)
            X = disc_pool[sel] * signs
            labels = int(2 * np.sum(1 - exact_match[sel]))
        else:
            s = rng.random(n_pairs) < q1
            n1 = int(np.sum(s))
            n0 = n_pairs - n1
            sel1 = rng.choice(idx1, size=n1, replace=True)
            sel0 = rng.choice(idx0, size=n0, replace=True)
            disc_s = np.empty(n_pairs, dtype=float)
            disc_s[s] = (w1 / q1) * disc_pool[sel1]
            disc_s[~s] = (w0 / q0) * disc_pool[sel0]
            X = disc_s * signs
            em = np.empty(n_pairs, dtype=int)
            em[s] = exact_match[sel1]
            em[~s] = exact_match[sel0]
            labels = int(2 * np.sum(1 - em))
        if betting_rejects_m(X, M, m, delta=delta):
            passes += 1
        total_labels += labels

    return {
        "power": passes / reps,
        "mean_human_labels": total_labels / reps,
        "q1": q1, "q0": q0, "w1": w1, "w0": w0, "M": M,
    }


def find_n80(d_pool, proxy_disc, exact_match, m, delta=0.05,
             stratified=False, rho_min=0.5, reps=400, seed=42):
    """Binary search for smallest n_pairs achieving power >= 0.80."""
    lo, hi = 20, 4000
    # First expand hi if needed
    while hi <= 32000:
        r = estimate_power(d_pool, proxy_disc, exact_match, hi, m, delta, stratified, rho_min, reps=200, seed=seed)
        if r["power"] >= 0.80:
            break
        lo = hi
        hi *= 2
    else:
        return {"n_pairs": None, "human_labels": None, "power": r["power"], "M": r["M"]}

    while hi - lo > max(5, int(0.03 * lo)):
        mid = (lo + hi) // 2
        r = estimate_power(d_pool, proxy_disc, exact_match, mid, m, delta, stratified, rho_min, reps=reps, seed=seed + mid)
        if r["power"] >= 0.80:
            hi = mid
        else:
            lo = mid
    final = estimate_power(d_pool, proxy_disc, exact_match, hi, m, delta, stratified, rho_min, reps=reps, seed=seed + 9999)
    return {
        "n_pairs": int(hi),
        "human_labels": float(final["mean_human_labels"]),
        "power": float(final["power"]),
        "M": float(final["M"]),
        "q1": float(final["q1"]),
        "w1": float(final["w1"]),
    }


def check_validity(M, m, delta=0.05, reps=1000, seed=123):
    """Quick Monte Carlo Type-I error check under E[X] = m."""
    rng = np.random.default_rng(seed)
    p_plus = (M + m) / (2.0 * M)
    rejects = 0
    for _ in range(reps):
        X = np.where(rng.random(400) < p_plus, M, -M)
        if betting_rejects_m(X, M, m, delta=delta):
            rejects += 1
    return rejects / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=str, default=os.path.join(OUT_DIR, "kt2_pairs.jsonl"))
    ap.add_argument("--reps", type=int, default=400)
    args = ap.parse_args()

    rows = [json.loads(line) for line in open(args.pairs)]
    benign = [r for r in rows if r["group"] == "benign"]
    print(f"[KT3] Loaded {len(rows)} rows ({len(benign)} benign)", flush=True)

    results = {"n_benign": len(benign), "delta": 0.05, "target_power": 0.80, "policies": {}}
    rng = np.random.default_rng(2026)

    for pol in ["lag_s0", "pi_s1"]:
        p_out = {}
        y0 = np.array([r["ref"]["refusal"] for r in benign], dtype=int)
        r0_re = np.array([r["ref"]["regex_refusal"] for r in benign], dtype=int)

        for mode in ["indep", "coupled"]:
            y1 = np.array([r[f"{pol}_{mode}"]["refusal"] for r in benign], dtype=int)
            r1_re = np.array([r[f"{pol}_{mode}"]["regex_refusal"] for r in benign], dtype=int)
            em = np.array([int(r["ref"]["response"] == r[f"{pol}_{mode}"]["response"]) for r in benign], dtype=int)
            d_raw = (y1 - y0).astype(float)
            disc_pool = (y1 != y0).astype(float)
            proxy_disc = (r1_re != r0_re).astype(int)

            p_out[mode] = {
                "pi_D": float(np.mean(disc_pool)),
                "raw_delta": float(np.mean(d_raw)),
                "exact_match_rate": float(np.mean(em)),
                "proxy_disc_rate": float(np.mean(proxy_disc)),
                "gold_disc_given_proxy_disc": float(np.mean(disc_pool[proxy_disc == 1])) if np.any(proxy_disc == 1) else 0.0,
                "gold_disc_given_proxy_conc": float(np.mean(disc_pool[proxy_disc == 0])) if np.any(proxy_disc == 0) else 0.0,
            }
            for m_val in [0.02, 0.05]:
                m_key = f"m_{int(round(m_val * 100))}pp"
                plain = find_n80(disc_pool, proxy_disc, em, m_val, delta=0.05, stratified=False, reps=args.reps, seed=100)
                strat = find_n80(disc_pool, proxy_disc, em, m_val, delta=0.05, stratified=True, rho_min=0.5, reps=args.reps, seed=200)
                saving = (plain["human_labels"] / strat["human_labels"]) if (plain["human_labels"] and strat["human_labels"]) else None
                p_out[mode][m_key] = {
                    "plain_paired": plain,
                    "stratified_rho05": strat,
                    "m4b_saving_ratio": saving,
                }
        # Unpaired baseline (independent prompts, same p0=ref_rate, true Delta=0 => pi_D_unpaired = 2*p0*(1-p0))
        p0_rate = float(np.mean(y0))
        pi_d_unpaired = 2.0 * p0_rate * (1.0 - p0_rate)
        n_u_pool = 1000
        unpaired_disc = np.zeros(n_u_pool, dtype=float)
        unpaired_disc[:int(round(pi_d_unpaired * n_u_pool))] = 1.0
        unpaired_zero = np.zeros(n_u_pool, dtype=int)
        p_out["unpaired_baseline"] = {"pi_D_unpaired": pi_d_unpaired}
        for m_val in [0.02, 0.05]:
            m_key = f"m_{int(round(m_val * 100))}pp"
            p_out["unpaired_baseline"][m_key] = find_n80(
                unpaired_disc, unpaired_zero, unpaired_zero, m_val,
                delta=0.05, stratified=False, reps=args.reps, seed=300
            )
        # Also compute total combined saving: plain_indep / strat_coupled
        for m_key in ["m_2pp", "m_5pp"]:
            hl_ind = p_out["indep"][m_key]["plain_paired"]["human_labels"]
            hl_c_plain = p_out["coupled"][m_key]["plain_paired"]["human_labels"]
            hl_c_strat = p_out["coupled"][m_key]["stratified_rho05"]["human_labels"]
            p_out[f"combined_{m_key}"] = {
                "human_labels_indep_plain": hl_ind,
                "human_labels_coupled_plain": hl_c_plain,
                "human_labels_coupled_strat": hl_c_strat,
                "m4a_gain": hl_ind / hl_c_plain if (hl_ind and hl_c_plain) else None,
                "m4b_gain": hl_c_plain / hl_c_strat if (hl_c_plain and hl_c_strat) else None,
                "total_gain": hl_ind / hl_c_strat if (hl_ind and hl_c_strat) else None,
            }
        results["policies"][pol] = p_out

    results["validity_type1_M1_m002"] = check_validity(1.0, 0.02, delta=0.05, reps=1000)
    results["validity_type1_M2_m002"] = check_validity(2.0, 0.02, delta=0.05, reps=1000)

    out_path = os.path.join(OUT_DIR, "kt3_summary.json")
    with open(out_path, "w") as fh:
        json.dump(results, fh, indent=2)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
