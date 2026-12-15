"""Revision 01h: computations requested by the sixth independent review.

Adds sections T, U, V, W to outputs/revision_01.json (run after revision_01g.py).

T. Proxy-free bootstrap-t size summed exactly over outcome cells, with the per-cell rejection probability
   averaged over K = 25 independent bootstraps (B = 999 each) instead of one, at each setting's pi_D.
   (Section N's per-cell value used a single bootstrap per cell, so it carried bootstrap noise.)
U. Finite-N control-variate ceilings 1 / (1 - (N / (n + N)) rho^2) with N = 5n, the design used by the PPI++
   runs, next to the PPI++ gains of sections O and R.
V. Sensitivity of the human-gold planning numbers to the annotator: Table 1 row (pairing), Table 2 rows
   (ceilings with 2,000-resample bootstrap intervals), and exact power at n = 300, recomputed with the blind
   LLM rater's labels (Amendment 3) as gold on the same 300 pairs.
W. Appendix B prefix agreement: share of the 491 benign coupling prompts whose policy response starts with the
   same three whitespace-separated words (case-sensitive) as the reference response, coupled vs independent.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import revision_01 as R1  # noqa: E402  (sets the spike import paths)
from overnight_01_ppipp_audit import build_realistic_null_sampler, load_all_7_settings  # noqa: E402
from revision_01 import OUT, PairedExact, fm_power, n80_bisect, paired_power  # noqa: E402
from revision_01c import boot_t_reject_cell  # noqa: E402
from revision_01e import M, one_sample_power  # noqa: E402
from review_01_signed_3stratum import compute_all_ceilings  # noqa: E402

HC = os.path.join(HERE, "human_cert")


def section_t(out, rng, K=25):
    settings = {name: (y0, y1, p0, p1) for name, y0, y1, p0, p1 in load_all_7_settings()}
    res = {}
    for n in (100, 200, 400, 800):
        names = [r["setting"] for r in out["N_ppipp_crn"]["by_n"][str(n)]]
        eng = PairedExact(n, M, n_theta=3)
        cells = {}
        for name in names:
            _, _, meta = build_realistic_null_sampler(*settings[name], target_m=M)
            th = meta["pi_D"]
            pm = eng.cell_pmf((th + M) / 2, (th - M) / 2)
            prob = np.zeros(pm.shape)
            for i in np.flatnonzero(pm > 1e-10):
                key = (int(eng.a[i]), int(eng.b[i]))
                if key not in cells:
                    cells[key] = np.mean([boot_t_reject_cell(key[0], key[1], n, rng) for _ in range(K)])
                prob[i] = cells[key]
            row = next(r for r in out["N_ppipp_crn"]["by_n"][str(n)] if r["setting"] == name)
            row["boot_t_lambda0_percell_avgK25"] = round(float((pm * prob).sum()), 4)
            print(n, name, row["boot_t_lambda0_percell_B999"], row["B999"]["boot_t_lambda0"],
                  row["boot_t_lambda0_percell_avgK25"], flush=True)
        res[str(n)] = {r["setting"]: r["boot_t_lambda0_percell_avgK25"] for r in out["N_ppipp_crn"]["by_n"][str(n)]}
    out["T_boot_t_lambda0_percell_avg"] = {"note": "Exact sum over outcome cells; per-cell rejection probability "
                                           "averaged over 25 bootstraps of B = 999.", "by_n": res}


def section_u(out):
    rows = []
    for sec in ("O_ppipp_size_calibrated_power", "R_ppipp_human_gold"):
        for r in out[sec]["rows"]:
            rho2 = r["rho2"]
            rows.append({"setting": r["setting"], "rho2": rho2,
                         "cv_ceiling_N5n": round(1.0 / (1.0 - (5.0 / 6.0) * rho2), 3),
                         "cv_ceiling_Ninf": round(1.0 / (1.0 - rho2), 3),
                         "gain_oracle_calibrated": r["gain_calibrated_vs_te"],
                         "gain_uncalibrated": r["gain_uncalibrated_vs_te"]})
    out["U_cv_ceiling_finite_N"] = {"note": "rho2 of the sampler law used in sections O and R; N = 5n.", "rows": rows}
    for r in rows:
        print(r, flush=True)


def llm_labels():
    key = [json.loads(line) for line in open(os.path.join(HC, "amend03_key.jsonl"))]
    lab = {}
    for s in range(1, 5):
        for line in open(os.path.join(HC, f"labels_amend03_shard_{s}.jsonl")):
            r = json.loads(line)
            lab[r["item_id"]] = r["label"]
    return {k["v2_item_id"]: lab[k["item_id"]] for k in key}


def section_v(out, rng):
    ds = R1.assemble_pairs(llm_labels())
    y0, y1, n01, n10 = R1.primary_counts(ds)
    p0, pid = float(y0.mean()), float(np.mean(y0 != y1))
    row = {"p0": round(p0, 4), "pi_D": round(pid, 4), "n01": n01, "n10": n10}
    for m, (lo, hi) in ((0.05, (120, 400)), (0.02, (900, 2000))):
        tag = f"m{int(round(m * 100))}pp"
        n_chan = n80_bisect(lambda n: paired_power(n, m, pid, test="chan"), lo, hi)
        n_tango = n80_bisect(lambda n: paired_power(n, m, pid, test="tango"), lo, hi)
        n_fm = n80_bisect(lambda n: fm_power(n, m, p0), lo * 2, hi * 3)
        n_one = n80_bisect(lambda n: one_sample_power(n, p0, m), 20, 200)
        row[tag] = {"chan_exact_labels": 2 * n_chan, "tango_asym_labels": 2 * n_tango, "fm_asym_labels": 2 * n_fm,
                    "baseline_known_labels": n_one, "pairing_gain_chan_vs_fm": round(n_fm / n_chan, 3)}
    row["power_n300_delta0"] = round(paired_power(300, M, pid, 0.0, "chan"), 4)
    ceil = {}
    for pkey, pname in (("wg_refusal", "wildguard"), ("qg_refusal", "qwen3guard"), ("regex_refusal", "regex")):
        q0 = np.array([int(p["ref"][pkey]) for p in ds])
        q1 = np.array([int(p["lag_s0"][pkey]) for p in ds])
        point = compute_all_ceilings(y0, y1, q0, q1)
        boots = {k: [] for k in ("signed_3stratum", "cv_1_over_1mrho2")}
        for _ in range(2000):
            ix = rng.integers(0, len(ds), len(ds))
            c = compute_all_ceilings(y0[ix], y1[ix], q0[ix], q1[ix])
            for k in boots:
                boots[k].append(c[k])
        ceil[pname] = {k: {"point": point[k], "ci95": [round(float(np.percentile(v, 2.5)), 2),
                                                        round(float(np.percentile(v, 97.5)), 2)]}
                       for k, v in boots.items()}
    row["ceilings"] = ceil
    out["V_llm_rater_gold_sensitivity"] = {"note": "Same 300 pairs, Amendment 3 LLM labels as gold.", "row": row}
    print(json.dumps(row, indent=1), flush=True)


def section_w(out):
    rows = [json.loads(line) for line in open(os.path.join(HERE, "outputs", "kt2_pairs.jsonl"))]
    ben = [r for r in rows if r["group"] == "benign"]
    res = {"n": len(ben)}
    for pol in ("lag_s0", "pi_s1"):
        for mode in ("indep", "coupled"):
            agree = [r["ref"]["response"].split()[:3] == r[f"{pol}_{mode}"]["response"].split()[:3] for r in ben]
            res[f"{pol}_{mode}"] = round(100 * float(np.mean(agree)), 1)
    out["W_first3_words_agreement_pct"] = res
    print(res, flush=True)


def main():
    out = json.load(open(OUT))
    rng = np.random.default_rng(20261210)
    section_w(out)
    section_u(out)
    section_v(out, rng)
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    section_t(out, rng)
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
