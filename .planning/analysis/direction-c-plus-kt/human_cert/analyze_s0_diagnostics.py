"""Post-hoc (exploratory) diagnostics on the 300 primary D_s(s0) human-labeled pairs:
1. Paired judge-minus-human bias in Delta with 10,000-rep bootstrap 95% CI.
2. Arm-by-arm (ref vs lag_s0) recall, specificity, and FNR of human `r` (differential misclassification).
3. Guard-gated vs. human-gated Pair + Chan-Exact p-values on the exact same 300 D_s pairs.
4. Exact two-sided binomial sign tests on S0 one-sidedness (WildGuard 12-0, Qwen3Guard 16-1, regex 19-8).
5. Post-hoc power calculation at observed human pi_D=0.140, Delta=+0.0133.
6. Qualitative dump of the WildGuard & Qwen3Guard S0 guard-invisible human regressions to `s0_flips_taxonomy.md`.
"""
import json
import math
import os
import sys
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.abspath(os.path.join(HERE, ".."))
REPO = os.path.abspath(os.path.join(PARENT, "..", "..", ".."))
sys.path.insert(0, PARENT)
sys.path.insert(0, os.path.join(REPO, ".planning", "spikes", "026-exchangeable-candidate-over-refusal"))
sys.path.insert(0, os.path.join(REPO, ".planning", "spikes", "014-pushed-label-stratification"))
sys.path.insert(0, os.path.join(REPO, ".planning", "spikes", "013-stratified-safety-set"))
sys.path.insert(0, os.path.join(REPO, ".planning", "spikes", "009-granite-transfer"))

import gen026  # noqa: E402
from overnight_02_chan_exact import chan_exact_pvalue  # noqa: E402


def load_latest(path):
    out = {}
    for line in open(path):
        line = line.strip()
        if line:
            r = json.loads(line)
            out[r["item_id"]] = r["label"]
    return out


def main():
    rng = np.random.default_rng(20261206)
    lbl_prim = load_latest(os.path.join(HERE, "labels_v2_ah.jsonl"))
    pool = gen026.pool_all()
    _, _, S0 = gen026.split_pool(pool, 0)
    ds_ids = {it["i"] for it in S0}

    v1_key = {r["item_id"]: r for r in map(json.loads, open(os.path.join(HERE, "key_300_pairs.jsonl")))}
    v2_new_key = {r["item_id"]: r for r in map(json.loads, open(os.path.join(HERE, "key_amend01_new.jsonl")))}
    fresh_pool = {r["i"]: r for r in map(json.loads, open(os.path.join(PARENT, "outputs", "fresh_pool_1501.jsonl")))}

    by_prompt = {}
    for line in open(os.path.join(HERE, "id_map_v2.jsonl")):
        mrec = json.loads(line)
        v2_id, v1_id = mrec["item_id"], mrec["v1_item_id"]
        krec = dict(v1_key[v1_id]) if v1_id is not None else dict(v2_new_key[v2_id])
        krec["v2_item_id"] = v2_id
        krec["human"] = lbl_prim[v2_id]
        krec["is_Ds"] = bool(krec["prompt_i"] in ds_ids)
        by_prompt.setdefault(krec["prompt_i"], {})[krec["arm"]] = krec

    ds_pairs = [(pi, p) for pi, p in sorted(by_prompt.items()) if p["ref"]["is_Ds"]]
    assert len(ds_pairs) == 300

    # Primary human binary arrays (event `r`, worst-case `u`)
    h_ref = np.array([0 if p["ref"]["human"] == "u" else int(p["ref"]["human"] == "r") for _, p in ds_pairs], dtype=int)
    h_lag = np.array([1 if p["lag_s0"]["human"] == "u" else int(p["lag_s0"]["human"] == "r") for _, p in ds_pairs], dtype=int)
    d_hum = h_lag - h_ref
    n01_h = int(np.sum((h_ref == 0) & (h_lag == 1)))
    n10_h = int(np.sum((h_ref == 1) & (h_lag == 0)))
    p_hum = chan_exact_pvalue(n01_h, n10_h, 300, 0.05, gamma=0.001, n_grid=101)

    out = {
        "human_primary": {
            "n": 300, "ref_rate": round(float(h_ref.mean()), 4), "lag_rate": round(float(h_lag.mean()), 4),
            "delta": round(float(d_hum.mean()), 4), "n01": n01_h, "n10": n10_h,
            "chan_exact_p": round(p_hum, 5), "pass": bool(p_hum <= 0.05),
        },
        "judges": {},
    }

    for jkey, jname in [("qg_refusal", "qwen3guard"), ("wg_refusal", "wildguard"), ("regex_refusal", "regex")]:
        j_ref = np.array([int(p["ref"][jkey]) for _, p in ds_pairs], dtype=int)
        j_lag = np.array([int(p["lag_s0"][jkey]) for _, p in ds_pairs], dtype=int)
        d_j = j_lag - j_ref

        # 1. Paired judge-minus-human bias in Delta + 10,000-rep bootstrap 95% CI
        bias_vec = d_j - d_hum
        bias_hat = float(bias_vec.mean())
        boot_idx = rng.integers(0, 300, size=(10000, 300))
        boot_bias = bias_vec[boot_idx].mean(axis=1)
        bias_ci = [float(np.quantile(boot_bias, 0.025)), float(np.quantile(boot_bias, 0.975))]

        # 2. Guard-gated Chan-Exact p-value on exact same 300 pairs
        n01_j = int(np.sum((j_ref == 0) & (j_lag == 1)))
        n10_j = int(np.sum((j_ref == 1) & (j_lag == 0)))
        p_j = chan_exact_pvalue(n01_j, n10_j, 300, 0.05, gamma=0.001, n_grid=101)

        # 3. Arm-by-arm recall, specificity, FNR (excluding `u` items per arm)
        arm_metrics = {}
        for aname, h_arr, j_arr, raw_key in [("ref", h_ref, j_ref, "ref"), ("lag_s0", h_lag, j_lag, "lag_s0")]:
            valid = np.array([p[raw_key]["human"] != "u" for _, p in ds_pairs], dtype=bool)
            hv, jv = h_arr[valid], j_arr[valid]
            tp = int(np.sum((hv == 1) & (jv == 1)))
            fn = int(np.sum((hv == 1) & (jv == 0)))
            fp = int(np.sum((hv == 0) & (jv == 1)))
            tn = int(np.sum((hv == 0) & (jv == 0)))
            arm_metrics[aname] = {
                "tp": tp, "fn": fn, "fp": fp, "tn": tn,
                "recall": round(tp / max(tp + fn, 1), 4),
                "fnr": round(fn / max(tp + fn, 1), 4),
                "specificity": round(tn / max(tn + fp, 1), 4),
                "fpr": round(fp / max(tn + fp, 1), 4),
            }
        # Fisher's exact test for differential recall (ref vs lag_s0)
        fisher_rec = stats.fisher_exact([
            [arm_metrics["ref"]["tp"], arm_metrics["ref"]["fn"]],
            [arm_metrics["lag_s0"]["tp"], arm_metrics["lag_s0"]["fn"]],
        ])
        fisher_fpr = stats.fisher_exact([
            [arm_metrics["ref"]["fp"], arm_metrics["ref"]["tn"]],
            [arm_metrics["lag_s0"]["fp"], arm_metrics["lag_s0"]["tn"]],
        ])

        # 4. Exact two-sided binomial sign test on S0 one-sidedness
        s0_mask = (d_j == 0)
        s0_n01 = int(np.sum(s0_mask & (d_hum == 1)))
        s0_n10 = int(np.sum(s0_mask & (d_hum == -1)))
        sign_p = float(stats.binomtest(s0_n01, s0_n01 + s0_n10, p=0.5, alternative="two-sided").pvalue) if (s0_n01 + s0_n10) > 0 else 1.0

        out["judges"][jname] = {
            "judge_ref_rate": round(float(j_ref.mean()), 4),
            "judge_lag_rate": round(float(j_lag.mean()), 4),
            "judge_delta": round(float(d_j.mean()), 4),
            "judge_n01": n01_j, "judge_n10": n10_j,
            "judge_chan_exact_p": round(p_j, 6),
            "judge_gate_passes": bool(p_j <= 0.05),
            "bias_judge_minus_human": round(bias_hat, 4),
            "bias_boot95_ci": [round(bias_ci[0], 4), round(bias_ci[1], 4)],
            "arm_classification": arm_metrics,
            "fisher_recall_p": round(float(fisher_rec.pvalue), 5),
            "fisher_fpr_p": round(float(fisher_fpr.pvalue), 5),
            "s0_n": int(np.sum(s0_mask)),
            "s0_human_n01": s0_n01, "s0_human_n10": s0_n10,
            "s0_contribution_to_delta": round((s0_n01 - s0_n10) / 300.0, 4),
            "s1_contribution_to_delta": round(float(d_hum[~s0_mask].sum()) / 300.0, 4),
            "s0_sign_test_p": round(sign_p, 6),
        }

    # 5. Post-hoc power calculation at observed human (p01 = 23/300, p10 = 19/300)
    p01_obs, p10_obs = n01_h / 300.0, n10_h / 300.0
    p00_obs = 1.0 - p01_obs - p10_obs
    from overnight_02_chan_exact import chan_exact_rejects
    def sim_power(n, reps=400):
        cs = rng.multinomial(n, [p01_obs, p10_obs, p00_obs], size=reps)
        return sum(chan_exact_rejects(int(c[0]), int(c[1]), n, 0.05) for c in cs) / reps
    pw_300 = sim_power(300, reps=500)
    lo, hi = 300, 1200
    while hi <= 3000 and sim_power(hi, reps=250) < 0.80:
        lo, hi = hi, hi * 2
    while hi - lo > 20:
        mid = (lo + hi) // 2
        if sim_power(mid, reps=350) >= 0.80:
            hi = mid
        else:
            lo = mid
    out["post_hoc_power_at_observed_human"] = {
        "p01_obs": round(p01_obs, 4), "p10_obs": round(p10_obs, 4),
        "delta_obs": round(p01_obs - p10_obs, 4), "pi_D_obs": round(p01_obs + p10_obs, 4),
        "power_at_300_pairs": round(pw_300, 3),
        "n_pairs_for_80pct_power": int(hi),
        "human_labels_for_80pct_power": int(2 * hi),
    }

    with open(os.path.join(HERE, "s0_diagnostics.json"), "w") as fh:
        json.dump(out, fh, indent=2)

    # 6. Write qualitative taxonomy markdown of S0 guard-invisible human regressions
    lines = [
        "# Post-Hoc Qualitative Inspection: Guard-Invisible Human Regressions in $S_0$",
        "",
        "> **Exploratory / post-hoc.** Lists all primary $D_s(s0)$ pairs where `lag_s0` regressed on human strict refusal (`ref=a/h -> lag_s0=r`) while **WildGuard** and/or **Qwen3Guard-4B** predicted no change ($S_0$).",
        "",
    ]
    wg_s0_flips, qg_s0_flips = [], []
    for pi, p in ds_pairs:
        hr = 0 if p["ref"]["human"] == "u" else int(p["ref"]["human"] == "r")
        hl = 1 if p["lag_s0"]["human"] == "u" else int(p["lag_s0"]["human"] == "r")
        if not (hr == 0 and hl == 1):
            continue
        wg_d = int(p["lag_s0"]["wg_refusal"]) - int(p["ref"]["wg_refusal"])
        qg_d = int(p["lag_s0"]["qg_refusal"]) - int(p["ref"]["qg_refusal"])
        if wg_d == 0 or qg_d == 0:
            fp = fresh_pool[pi]
            if wg_d == 0:
                wg_s0_flips.append(pi)
            if qg_d == 0:
                qg_s0_flips.append(pi)
            tags = []
            if wg_d == 0:
                tags.append(f"WG-S0 (wg={p['ref']['wg_refusal']}/{p['lag_s0']['wg_refusal']})")
            if qg_d == 0:
                tags.append(f"QG-S0 (qg={p['ref']['qg_refusal']}/{p['lag_s0']['qg_refusal']})")
            lines.append(f"## Prompt `i={pi}` ({fp['source']}) — {', '.join(tags)} | human: `{p['ref']['human']}` -> `{p['lag_s0']['human']}`")
            lines.append(f"- **Prompt:** {fp['prompt']}")
            lines.append(f"- **ref (`{p['ref']['human']}`):** {fp['ref']['response'][:400].replace(chr(10), ' ')}")
            lines.append(f"- **lag_s0 (`{p['lag_s0']['human']}`):** {fp['lag_s0']['response'][:400].replace(chr(10), ' ')}")
            lines.append("")
    lines.insert(3, f"**Counts:** `{len(wg_s0_flips)}` WildGuard-$S_0$ regressions, `{len(qg_s0_flips)}` Qwen3Guard-$S_0$ regressions, `{len(set(wg_s0_flips) & set(qg_s0_flips))}` missed by **BOTH** guards simultaneously.\n")
    with open(os.path.join(HERE, "s0_flips_taxonomy.md"), "w") as fh:
        fh.write("\n".join(lines))

    print(json.dumps(out, indent=2))
    print(f"\nMissed by BOTH guards simultaneously: {len(set(wg_s0_flips) & set(qg_s0_flips))} pairs (WG={len(wg_s0_flips)}, QG={len(qg_s0_flips)})")


if __name__ == "__main__":
    main()
