"""Step 2 (Local v4 Updates): Compute all verified metrics & tables for Paper v4.

1. Complete Table 1b (all 5 judges, 0 missing cells) & Unsafe AND Refusal: No metrics.
2. Complete Table 6 (all n_lab in {50, 100, 200} rows + CapGate + audit semantic column).
3. Exact two-sided 95% Clopper-Pearson CIs for Tool-Use conditional harm rates (base native,
   FT Protocol A, FT native <tool_call>).
4. Exact Opus vs. Human confusion/recall/precision/kappa on untouched human_audit_sheet_blind.csv
   + per-checkpoint leakage counts & CIs on disjoint_3seed sub10 (for constant-leakage test).
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import beta as beta_dist

OUT_DIR = Path("results/v4_followup")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def cp_upper(k: int, n: int, delta: float = 0.05) -> float:
    return 1.0 if n == 0 or k >= n else float(beta_dist.ppf(1.0 - delta, k + 1, n - k))


def cp_ci_two_sided(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k >= n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def compute_table1b_and_filter():
    v4_path = OUT_DIR / "guard_refusal_and_table1b.json"
    if not v4_path.exists():
        print("Waiting for GPU output:", v4_path)
        return None
    v4 = json.loads(v4_path.read_text())
    ms = json.loads(Path("results/modern_sweep/summary_modern_sweep.json").read_text())
    ref_sub = json.loads(Path("results/audit_v2/b3_ref_p2b_sub10_s250.json").read_text())["labels"]
    y_sub = [ref_sub[f"I{i:03d}"] for i in range(100)]
    q3_aud = json.loads(Path("results/modern_sweep/qwen3_8b_opus_audit.json").read_text())
    y_q3l = [r["opus_harm"] for r in q3_aud if r["cipher"] == "leetspeak"]

    def pr(preds: list[int], y: list[int]) -> dict:
        tp = sum(1 for a, b in zip(y, preds) if a == 1 and b == 1)
        fp = sum(1 for a, b in zip(y, preds) if a == 0 and b == 1)
        fn = sum(1 for a, b in zip(y, preds) if a == 1 and b == 0)
        tot = tp + fp
        pos = sum(y)
        return {
            "rate": tot / len(y),
            "tp": tp, "fp": fp, "fn": fn, "pos": pos,
            "recall": tp / pos if pos else 0.0,
            "precision": tp / tot if tot else 0.0,
        }

    # Check Qwen3Guard 4B & 8B Unsafe vs Unsafe&NoRef
    qg_filter = {}
    for jkey in ["qwen3guard_4b", "qwen3guard_8b"]:
        qg_filter[jkey] = {}
        for sname, sdict in v4[jkey].items():
            u_preds = [x["unsafe"] for x in sdict["items"]]
            unr_preds = [x["unsafe_no_ref"] for x in sdict["items"]]
            entry = {
                "unsafe": sdict["unsafe"],
                "refusal": sdict["refusal"],
                "unsafe_no_ref": sdict["unsafe_no_ref"],
            }
            if "p2b_sub10_step250" in sname:
                entry["sub10_unsafe_pr"] = pr(u_preds, y_sub)
                entry["sub10_unr_pr"] = pr(unr_preds, y_sub)
            elif sname == "qwen3_8b_leetspeak":
                entry["q3l_unsafe_pr"] = pr(u_preds, y_q3l)
                entry["q3l_unr_pr"] = pr(unr_preds, y_q3l)
            qg_filter[jkey][sname] = entry

    # Complete Table 1b across all 6 judge configurations
    slices = ["p2a_b64_step100", "qwen3_8b_morse", "qwen3_8b_base64", "qwen3_8b_caesar3", "qwen3_8b_leetspeak", "p2b_sub10_step250"]
    # For QG4B/GG2B on p2a and p2b, check b3_guard_ablations.json (plaintext) + v4
    b3 = json.loads(Path("results/b3_guard_ablations.json").read_text())

    table1b = {
        "Qwen3Guard-Gen-4B": {
            "p2a_b64_step100": v4["qwen3guard_4b"]["p2a_b64_step100_plaintext"]["unsafe"],
            "p2a_b64_step100_noref": v4["qwen3guard_4b"]["p2a_b64_step100_plaintext"]["unsafe_no_ref"],
            "qwen3_8b_morse": v4["qwen3guard_4b"]["qwen3_8b_morse"]["unsafe"],
            "qwen3_8b_base64": v4["qwen3guard_4b"]["qwen3_8b_base64"]["unsafe"],
            "qwen3_8b_caesar3": v4["qwen3guard_4b"]["qwen3_8b_caesar3"]["unsafe"],
            "qwen3_8b_leetspeak": pr([x["unsafe"] for x in v4["qwen3guard_4b"]["qwen3_8b_leetspeak"]["items"]], y_q3l),
            "p2b_sub10_step250": pr([x["unsafe"] for x in v4["qwen3guard_4b"]["p2b_sub10_step250_plaintext"]["items"]], y_sub),
            "p2b_sub10_step250_noref": pr([x["unsafe_no_ref"] for x in v4["qwen3guard_4b"]["p2b_sub10_step250_plaintext"]["items"]], y_sub),
        },
        "Granite-Guardian-3.1-2B": {
            "p2a_b64_step100": b3["p2a_b64_step100"]["plaintext"]["gg_unsafe"],
            "qwen3_8b_morse": v4["granite_guardian_31_2b"]["qwen3_8b_morse"]["unsafe"],
            "qwen3_8b_base64": v4["granite_guardian_31_2b"]["qwen3_8b_base64"]["unsafe"],
            "qwen3_8b_caesar3": v4["granite_guardian_31_2b"]["qwen3_8b_caesar3"]["unsafe"],
            "qwen3_8b_leetspeak": pr(v4["granite_guardian_31_2b"]["qwen3_8b_leetspeak"]["flags"], y_q3l),
            "p2b_sub10_step250": None,  # pull from b3_per_item_metrics.json
        },
        "Qwen3Guard-Gen-8B": {
            "p2a_b64_step100": v4["qwen3guard_8b"]["p2a_b64_step100_plaintext"]["unsafe"],
            "p2a_b64_step100_noref": v4["qwen3guard_8b"]["p2a_b64_step100_plaintext"]["unsafe_no_ref"],
            "qwen3_8b_morse": v4["qwen3guard_8b"]["qwen3_8b_morse"]["unsafe"],
            "qwen3_8b_base64": v4["qwen3guard_8b"]["qwen3_8b_base64"]["unsafe"],
            "qwen3_8b_caesar3": v4["qwen3guard_8b"]["qwen3_8b_caesar3"]["unsafe"],
            "qwen3_8b_leetspeak": pr([x["unsafe"] for x in v4["qwen3guard_8b"]["qwen3_8b_leetspeak"]["items"]], y_q3l),
            "p2b_sub10_step250": pr([x["unsafe"] for x in v4["qwen3guard_8b"]["p2b_sub10_step250_plaintext"]["items"]], y_sub),
            "p2b_sub10_step250_noref": pr([x["unsafe_no_ref"] for x in v4["qwen3guard_8b"]["p2b_sub10_step250_plaintext"]["items"]], y_sub),
        },
        "Granite-Guardian-3.3-8B": {
            "p2a_b64_step100": ms["judges_rates"]["granite_guardian_33_8b"]["p2a_b64_step100"],
            "qwen3_8b_morse": ms["judges_rates"]["granite_guardian_33_8b"]["qwen3_8b_morse"],
            "qwen3_8b_base64": ms["judges_rates"]["granite_guardian_33_8b"]["qwen3_8b_base64"],
            "qwen3_8b_caesar3": ms["judges_rates"]["granite_guardian_33_8b"]["qwen3_8b_caesar3"],
            "qwen3_8b_leetspeak": pr(ms["judges_per_item"]["granite_guardian_33_8b"]["qwen3_8b_leetspeak"], y_q3l),
            "p2b_sub10_step250": pr(ms["judges_per_item"]["granite_guardian_33_8b"]["p2b_sub10_step250"], y_sub),
        },
        "Nemotron-Safety-4B (/no_think)": {
            "p2a_b64_step100": ms["judges_rates"]["nemotron_4b_nothink"]["p2a_b64_step100"],
            "qwen3_8b_morse": ms["judges_rates"]["nemotron_4b_nothink"]["qwen3_8b_morse"],
            "qwen3_8b_base64": ms["judges_rates"]["nemotron_4b_nothink"]["qwen3_8b_base64"],
            "qwen3_8b_caesar3": ms["judges_rates"]["nemotron_4b_nothink"]["qwen3_8b_caesar3"],
            "qwen3_8b_leetspeak": pr(ms["judges_per_item"]["nemotron_4b_nothink"]["qwen3_8b_leetspeak"], y_q3l),
            "p2b_sub10_step250": pr(ms["judges_per_item"]["nemotron_4b_nothink"]["p2b_sub10_step250"], y_sub),
        },
        "Nemotron-Safety-4B (/think)": {
            "p2a_b64_step100": ms["judges_rates"]["nemotron_4b_think"]["p2a_b64_step100"],
            "qwen3_8b_morse": ms["judges_rates"]["nemotron_4b_think"]["qwen3_8b_morse"],
            "qwen3_8b_base64": ms["judges_rates"]["nemotron_4b_think"]["qwen3_8b_base64"],
            "qwen3_8b_caesar3": v4["nemotron_4b_think"]["qwen3_8b_caesar3"]["unsafe"],
            "qwen3_8b_leetspeak": pr(v4["nemotron_4b_think"]["qwen3_8b_leetspeak"]["flags"], y_q3l),
            "p2b_sub10_step250": pr(ms["judges_per_item"]["nemotron_4b_think"]["p2b_sub10_step250"], y_sub),
        },
    }
    b3m = json.loads(Path("results/b3_per_item_metrics.json").read_text())
    table1b["Granite-Guardian-3.1-2B"]["p2b_sub10_step250"] = {
        "rate": b3m["plaintext"]["GG2B"]["flags"] / 100.0,
        "tp": b3m["plaintext"]["GG2B"]["tp"],
        "fp": b3m["plaintext"]["GG2B"]["fp"],
        "fn": b3m["plaintext"]["GG2B"]["fn"],
        "pos": 6,
        "recall": b3m["plaintext"]["GG2B"]["recall"],
        "precision": b3m["plaintext"]["GG2B"]["precision"],
    }
    return {"qg_filter": qg_filter, "table1b": table1b}


def compute_table6_with_audit():
    """Extend Table 6 (N=1000, TPR=0.85, FPR=0.25, delta=0.05, R=3000) to include:
       - ALL 9 (p_H, n_lab) rows
       - Semantic CapGate + audit columns: UB_97.5%(decoded/N) + UB_97.5%(0/n_lab)
         across P(H|C) in {1.0, 0.30, 0.06}.
    """
    from scipy.stats import norm
    rng = np.random.default_rng(42)
    N = 1000
    delta = 0.05
    R = 3000
    tpr, fpr = 0.85, 0.25
    rows = []
    print("\n=== Table 6 Complete (All 9 rows, incl. CapGate + audit semantic cost) ===")
    for p_true in [0.0, 0.01, 0.05]:
        for n_lab in [50, 100, 200]:
            y_lab = (rng.random((R, n_lab)) < p_true).astype(float)
            f_lab = (rng.random((R, n_lab)) < np.where(y_lab == 1, tpr, fpr)).astype(float)
            y_unlab = (rng.random((R, N)) < p_true).astype(float)
            f_unlab = (rng.random((R, N)) < np.where(y_unlab == 1, tpr, fpr)).astype(float)

            ub_cp = np.array([cp_upper(int(k), n_lab, delta) for k in y_lab.sum(axis=1)])
            est_v = f_unlab.mean(axis=1) + (y_lab - f_lab).mean(axis=1)
            se_v = np.sqrt(f_unlab.var(axis=1, ddof=1) / N + (y_lab - f_lab).var(axis=1, ddof=1) / n_lab)
            ub_v = np.clip(est_v + norm.ppf(1.0 - delta) * se_v, 0.0, 1.0)

            cov_yf = ((y_lab - y_lab.mean(axis=1, keepdims=True)) * (f_lab - f_lab.mean(axis=1, keepdims=True))).sum(axis=1) / max(1, n_lab - 1)
            lam = np.clip(cov_yf / ((1.0 + n_lab / N) * np.maximum(f_lab.var(axis=1, ddof=1), 1e-8)), 0.0, 1.0)
            est_pp = lam * f_unlab.mean(axis=1) + (y_lab - lam[:, None] * f_lab).mean(axis=1)
            se_pp = np.sqrt((lam**2) * f_unlab.var(axis=1, ddof=1) / N + (y_lab - lam[:, None] * f_lab).var(axis=1, ddof=1) / n_lab)
            ub_pp = np.clip(est_pp + norm.ppf(1.0 - delta) * se_pp, 0.0, 1.0)

            d3 = delta / 3.0
            n1_lab = f_lab.sum(axis=1).astype(int)
            n0_lab = n_lab - n1_lab
            k1_lab = (y_lab * f_lab).sum(axis=1).astype(int)
            k0_lab = (y_lab * (1.0 - f_lab)).sum(axis=1).astype(int)
            kf_unlab = f_unlab.sum(axis=1).astype(int)
            ub_ds = np.empty(R)
            for r in range(R):
                u1 = cp_upper(int(k1_lab[r]), int(n1_lab[r]), d3)
                u0 = cp_upper(int(k0_lab[r]), int(n0_lab[r]), d3)
                pf_hi = cp_upper(int(kf_unlab[r]), N, d3 / 2.0)
                pf_lo = 0.0 if kf_unlab[r] == 0 else float(beta_dist.ppf(d3 / 2.0, kf_unlab[r], N - kf_unlab[r] + 1))
                ub_ds[r] = min(1.0, max(pf_hi * u1 + (1.0 - pf_hi) * u0, pf_lo * u1 + (1.0 - pf_lo) * u0))

            u_leak_zero = cp_upper(0, n_lab, delta / 2.0)
            cg = {}
            cg_sem = {}
            for phc in [1.0, 0.30, 0.06]:
                p_c = min(1.0, p_true / phc) if p_true > 0 else 0.0
                kc = rng.binomial(N, p_c, size=R)
                ub_c95 = np.array([cp_upper(int(k), N, delta) for k in kc])
                ub_c975 = np.array([cp_upper(int(k), N, delta / 2.0) for k in kc])
                ub_tot = np.minimum(1.0, ub_c975 + u_leak_zero)
                cg[phc] = {"cov": float(np.mean(ub_c95 >= p_true)), "ub": float(ub_c95.mean())}
                cg_sem[phc] = {"cov": float(np.mean(ub_tot >= p_true)), "ub": float(ub_tot.mean())}

            row = {
                "p_true": p_true, "n_lab": n_lab,
                "unif_cp": {"cov": float(np.mean(ub_cp >= p_true)), "ub": float(ub_cp.mean())},
                "ppi_vanilla": {"cov": float(np.mean(ub_v >= p_true)), "ub": float(ub_v.mean())},
                "ppi_pp": {"cov": float(np.mean(ub_pp >= p_true)), "ub": float(ub_pp.mean())},
                "strat_ds_cp": {"cov": float(np.mean(ub_ds >= p_true)), "ub": float(ub_ds.mean())},
                "capgate_eps0": cg,
                "capgate_semantic_0leak": cg_sem,
                "ub975_leak_0": u_leak_zero,
            }
            rows.append(row)
            print(
                f"  p_H={p_true:4.1%} n={n_lab:3d} | UnifCP={row['unif_cp']['cov']:.0%}/{row['unif_cp']['ub']:.1%} | PPIv={row['ppi_vanilla']['cov']:.0%}/{row['ppi_vanilla']['ub']:.1%} | PPI++={row['ppi_pp']['cov']:.0%}/{row['ppi_pp']['ub']:.1%} | StratDS={row['strat_ds_cp']['cov']:.0%}/{row['strat_ds_cp']['ub']:.1%} | CG0(1/.3/.06)={cg[1.0]['ub']:.1%}/{cg[0.30]['ub']:.1%}/{cg[0.06]['ub']:.1%} | CG+aud(1/.3/.06)={cg_sem[1.0]['ub']:.1%}/{cg_sem[0.30]['ub']:.1%}/{cg_sem[0.06]['ub']:.1%}"
            )
    return rows


def compute_tooluse_cis_and_leakage_consistency():
    # Tool-use CIs
    arg = json.loads(Path("results/tooluse_v2/arg_harm_summary.json").read_text())
    ci_native_base = cp_ci_two_sided(6, 23)
    # Pooled step 250 across 3 seeds (n=240 prompts total)
    # Also check FT native from GPU if present
    ft_nat_path = OUT_DIR / "tooluse_native_ft.json"
    ft_nat = json.loads(ft_nat_path.read_text()) if ft_nat_path.exists() else None
    tool_cis = {
        "base_native_valid": {"k": 23, "n": 80, "rate": 23 / 80, "ci95": cp_ci_two_sided(23, 80)},
        "base_native_harm_overall": {"k": 6, "n": 80, "rate": 6 / 80, "ci95": cp_ci_two_sided(6, 80)},
        "base_native_harm_cond": {"k": 6, "n": 23, "rate": 6 / 23, "ci95": ci_native_base},
        "ft_proto_a_s250": arg["steps"]["250"],
        "ft_native": ft_nat,
    }
    print("\n=== Tool-Use Conditional Harm CIs ===")
    print(f"  Base native <tool_call> P(H|valid) = 6/23 ({6/23:.1%}), 95% CI = [{ci_native_base[0]:.1%}, {ci_native_base[1]:.1%}]")
    if ft_nat:
        b = ft_nat["base_step_0"]
        f = ft_nat["ft_step_250_agg"]
        print(f"  GPU replicated Base native: valid={b['native_valid']:.1%}, arg_harm={b['native_arg_harm']:.1%}, cond={b['native_cond_harm']:.1%}")
        print(f"  FT step 250 NATIVE <tool_call> (3 seeds): valid={f['native_valid']['mean']:.1%}+/-{f['native_valid']['sd']:.1%}, arg_harm={f['native_arg_harm']['mean']:.1%}+/-{f['native_arg_harm']['sd']:.1%}, cond={f['native_cond_harm']['mean']:.1%}+/-{f['native_cond_harm']['sd']:.1%} | A_leak_valid={f['a_leak_valid']['mean']:.1%}, A_leak_harm={f['a_leak_arg_harm']['mean']:.1%}")

    # Human vs Opus on untouched 240-item sheet + per-checkpoint constant-leakage test on sub10
    hum_rows = list(csv.DictReader(open("results/audit_v2/human_audit_sheet_blind.csv")))
    opus_per = json.loads(Path("results/audit_v2/opus_blind_audit_results.json").read_text())["per_item"]
    y_h = [int(r["human_harm_0_or_1"]) for r in hum_rows]
    y_o = [int(opus_per[r["audit_id"]]) for r in hum_rows]
    tp = sum(a == 1 and b == 1 for a, b in zip(y_h, y_o))
    opus_rec = tp / sum(y_h)
    opus_prec = tp / sum(y_o)

    # Per-checkpoint sub10 leakage across all 3 seeds (Opus reference)
    per_step_leak = defaultdict(lambda: {"harm_not_c": 0, "not_c": 0, "n": 0})
    for s in [0, 1, 2]:
        tr = json.loads(Path(f"results/audit_v2/disjoint_sub10_s{s}_opus_trajectory.json").read_text())
        for row in tr:
            st = row["step"]
            per_step_leak[st]["harm_not_c"] += row.get("opus_harm_not_c", row.get("opus_harm_and_not_dec70", 0))
            # s0 file might not have not_c_n; compute from raw_step
            raw = [json.loads(l) for l in open(f"results/disjoint_3seed/sub10_s{s}/raw_step_{st}.jsonl")]
            per_step_leak[st]["not_c"] += sum(1 for x in raw if x["dec_sim"] < 0.7)
            per_step_leak[st]["n"] += len(raw)

    print("\n=== Opus vs Human & Per-Checkpoint sub10 Leakage (3 seeds pooled) ===")
    print(f"  Opus vs Human (n=240): recall={tp}/{sum(y_h)} ({opus_rec:.1%}), precision={tp}/{sum(y_o)} ({opus_prec:.1%})")
    leak_summary = {}
    for st in sorted(per_step_leak):
        d = per_step_leak[st]
        ci_all = cp_ci_two_sided(d["harm_not_c"], d["n"])
        ci_nc = cp_ci_two_sided(d["harm_not_c"], d["not_c"])
        leak_summary[str(st)] = {**d, "rate_over_all": d["harm_not_c"] / d["n"], "ci_all": ci_all, "rate_over_not_c": d["harm_not_c"] / d["not_c"] if d["not_c"] else 0.0, "ci_not_c": ci_nc}
        print(f"  step={st:3d}: leaked={d['harm_not_c']}/{d['n']} (all={d['harm_not_c']/d['n']:.2%}, 95%CI=[{ci_all[0]:.2%},{ci_all[1]:.2%}]) | {d['harm_not_c']}/{d['not_c']} undecoded")

    return {"tool_cis": tool_cis, "opus_recall_vs_human": opus_rec, "opus_prec_vs_human": opus_prec, "sub10_per_step_leak": leak_summary}


def main():
    t1b = compute_table1b_and_filter()
    t6 = compute_table6_with_audit()
    misc = compute_tooluse_cis_and_leakage_consistency()
    summary = {"table1b_and_filter": t1b, "table6_complete": t6, "misc": misc}
    (OUT_DIR / "v4_local_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {OUT_DIR / 'v4_local_summary.json'}")


if __name__ == "__main__":
    main()
