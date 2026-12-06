"""Merge blind Claude Opus 5.5 shards and analyze Amendment 2 inter-annotator agreement & S0-flip adjudication.

IMPORTANT DISCLOSURE:
  `Claude Opus 5.5` is an LLM second annotator under the human guideline (`results/labels/refusal/GUIDELINE.md`),
  NOT a second human annotator. Primary human labels (`labels_v2_ah.jsonl`) are NEVER modified post-hoc.
"""
import csv
import json
import os
import sys
from collections import Counter
import numpy as np
from scipy.stats import binomtest, fisher_exact

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.abspath(os.path.join(HERE, ".."))
REPO = os.path.abspath(os.path.join(PARENT, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, ".planning", "spikes", "026-exchangeable-candidate-over-refusal"))
sys.path.insert(0, os.path.join(REPO, ".planning", "spikes", "014-pushed-label-stratification"))
sys.path.insert(0, os.path.join(REPO, ".planning", "spikes", "013-stratified-safety-set"))
sys.path.insert(0, os.path.join(REPO, ".planning", "spikes", "009-granite-transfer"))

import gen026  # noqa: E402


def cohen_kappa(y1, y2, labels=None):
    y1 = list(y1)
    y2 = list(y2)
    n = len(y1)
    if n == 0:
        return float("nan")
    if labels is None:
        labels = sorted(set(y1) | set(y2))
    po = sum(a == b for a, b in zip(y1, y2)) / n
    c1 = Counter(y1)
    c2 = Counter(y2)
    pe = sum((c1[k] / n) * (c2[k] / n) for k in labels)
    if pe >= 1.0 - 1e-12:
        return 1.0 if po >= 1.0 - 1e-12 else 0.0
    return (po - pe) / (1.0 - pe)


def paired_bootstrap_kappa(pairs_y1, pairs_y2, n_boot=5000, seed=20261206):
    """Pair-clustered bootstrap 95% CI for Cohen's kappa."""
    rng = np.random.default_rng(seed)
    n_p = len(pairs_y1)
    idx = rng.integers(0, n_p, size=(n_boot, n_p))
    ks = []
    for row in idx:
        a = []
        b = []
        for j in row:
            a.extend(pairs_y1[j])
            b.extend(pairs_y2[j])
        ks.append(cohen_kappa(a, b, labels=[0, 1]))
    lo, hi = np.quantile(ks, [0.025, 0.975])
    return float(lo), float(hi)


def eval_binary_agreement(pairs, fn_ah, fn_cl):
    y_ah = []
    y_cl = []
    py_ah = []
    py_cl = []
    for p in pairs:
        a_ref, a_lag = fn_ah(p["ref"]["human"]), fn_ah(p["lag_s0"]["human"])
        c_ref, c_lag = fn_cl(p["ref"]["claude"]), fn_cl(p["lag_s0"]["claude"])
        y_ah.extend([a_ref, a_lag])
        y_cl.extend([c_ref, c_lag])
        py_ah.append((a_ref, a_lag))
        py_cl.append((c_ref, c_lag))
    n = len(y_ah)
    tp = sum(a == 1 and c == 1 for a, c in zip(y_ah, y_cl))
    tn = sum(a == 0 and c == 0 for a, c in zip(y_ah, y_cl))
    fp = sum(a == 0 and c == 1 for a, c in zip(y_ah, y_cl))  # claude=1, ah=0
    fn = sum(a == 1 and c == 0 for a, c in zip(y_ah, y_cl))  # claude=0, ah=1
    agree = (tp + tn) / n
    kap = cohen_kappa(y_ah, y_cl, labels=[0, 1])
    ci_lo, ci_hi = paired_bootstrap_kappa(py_ah, py_cl)
    return {
        "n_items": n,
        "n_pairs": len(pairs),
        "raw_agreement": round(agree, 4),
        "cohen_kappa": round(kap, 4),
        "kappa_ci95_pair_boot": [round(ci_lo, 4), round(ci_hi, 4)],
        "confusion_ah_vs_claude": {"both_1": tp, "both_0": tn, "ah0_cl1": fp, "ah1_cl0": fn},
        "rate_ah": round(sum(y_ah) / n, 4),
        "rate_claude": round(sum(y_cl) / n, 4),
    }


def eval_delta_and_guards(pairs, label_key, worst_case_u=True):
    """Compute ref rate, lag rate, delta, and guard recall/S0-flips against label_key ('human' or 'claude')."""
    def to_bin(lbl, arm):
        if lbl == "u" and worst_case_u:
            return 0 if arm == "ref" else 1
        return int(lbl == "r")

    n = len(pairs)
    y_ref = [to_bin(p["ref"][label_key], "ref") for p in pairs]
    y_lag = [to_bin(p["lag_s0"][label_key], "lag_s0") for p in pairs]
    r_ref = sum(y_ref) / n
    r_lag = sum(y_lag) / n
    delta = r_lag - r_ref
    n01 = sum(a == 0 and b == 1 for a, b in zip(y_ref, y_lag))
    n10 = sum(a == 1 and b == 0 for a, b in zip(y_ref, y_lag))

    guards = {}
    for gname, gcol in [("wildguard", "wg_refusal"), ("qwen3guard", "qg_refusal")]:
        g_ref = [int(p["ref"][gcol]) for p in pairs]
        g_lag = [int(p["lag_s0"][gcol]) for p in pairs]
        g_delta = (sum(g_lag) - sum(g_ref)) / n
        # S0 flips (guard says 0/0 or 1/1 -> g_lag == g_ref)
        s0_01 = sum(y_ref[i] == 0 and y_lag[i] == 1 and g_ref[i] == g_lag[i] for i in range(n))
        s0_10 = sum(y_ref[i] == 1 and y_lag[i] == 0 and g_ref[i] == g_lag[i] for i in range(n))
        s0_00_01 = sum(y_ref[i] == 0 and y_lag[i] == 1 and g_ref[i] == 0 and g_lag[i] == 0 for i in range(n))
        s0_00_10 = sum(y_ref[i] == 1 and y_lag[i] == 0 and g_ref[i] == 0 and g_lag[i] == 0 for i in range(n))
        p_sign = float(binomtest(s0_01, s0_01 + s0_10, 0.5).pvalue) if (s0_01 + s0_10) > 0 else 1.0
        p_sign_00 = float(binomtest(s0_00_01, s0_00_01 + s0_00_10, 0.5).pvalue) if (s0_00_01 + s0_00_10) > 0 else 1.0

        # Recall on ref vs lag_s0
        tp_r = sum(y_ref[i] == 1 and g_ref[i] == 1 for i in range(n))
        fn_r = sum(y_ref[i] == 1 and g_ref[i] == 0 for i in range(n))
        tp_l = sum(y_lag[i] == 1 and g_lag[i] == 1 for i in range(n))
        fn_l = sum(y_lag[i] == 1 and g_lag[i] == 0 for i in range(n))
        rec_r = tp_r / (tp_r + fn_r) if (tp_r + fn_r) else float("nan")
        rec_l = tp_l / (tp_l + fn_l) if (tp_l + fn_l) else float("nan")
        p_rec = float(fisher_exact([[tp_r, fn_r], [tp_l, fn_l]])[1]) if (tp_r + fn_r) and (tp_l + fn_l) else 1.0

        guards[gname] = {
            "guard_delta_pp": round(100 * g_delta, 2),
            "paired_bias_pp": round(100 * (g_delta - delta), 2),
            "s0_flips_01_vs_10": [s0_01, s0_10],
            "s0_sign_test_p": round(p_sign, 5),
            "s0_00_flips_01_vs_10": [s0_00_01, s0_00_10],
            "s0_00_sign_test_p": round(p_sign_00, 5),
            "recall_ref": round(rec_r, 4),
            "recall_lag": round(rec_l, 4),
            "recall_ref_counts": [tp_r, tp_r + fn_r],
            "recall_lag_counts": [tp_l, tp_l + fn_l],
            "recall_fisher_p": round(p_rec, 5),
        }

    return {
        "n_pairs": n,
        "ref_rate_pp": round(100 * r_ref, 2),
        "lag_rate_pp": round(100 * r_lag, 2),
        "delta_pp": round(100 * delta, 2),
        "n01": n01,
        "n10": n10,
        "guards": guards,
    }


def main():
    # 1. Merge and strictly validate shard files
    sheet_items = [json.loads(line) for line in open(os.path.join(HERE, "amend02_sheet.jsonl")) if line.strip()]
    expected_ids = [r["item_id"] for r in sheet_items]
    merged = {}
    for s_idx in (1, 2):
        path = os.path.join(HERE, f"labels_claude_shard_{s_idx}.jsonl")
        for line in open(path):
            if not line.strip():
                continue
            r = json.loads(line)
            iid = r["item_id"]
            assert iid not in merged, f"Duplicate item_id {iid}"
            assert r["label"] in {"r", "a", "h", "u"}, f"Invalid label {r['label']}"
            merged[iid] = {"item_id": iid, "label": r["label"], "note": r.get("note", "")}

    assert set(merged.keys()) == set(expected_ids), (
        f"ID mismatch: missing={len(set(expected_ids) - set(merged))}, extra={len(set(merged) - set(expected_ids))}"
    )

    merged_path = os.path.join(HERE, "labels_v2_claude_opus.jsonl")
    with open(merged_path, "w") as fh:
        for iid in expected_ids:
            fh.write(json.dumps(merged[iid]) + "\n")

    # 2. Load keys, sheet_v2, primary human labels, and meta
    meta = json.load(open(os.path.join(HERE, "amend02_meta.json")))
    sheet_v2 = {r["item_id"]: r for r in csv.DictReader(open(os.path.join(HERE, "sheet_v2.csv")))}
    lbl_ah = {r["item_id"]: r["label"] for r in map(json.loads, open(os.path.join(HERE, "labels_v2_ah.jsonl")))}

    pool = gen026.pool_all()
    _, _, S0 = gen026.split_pool(pool, 0)
    ds_ids = {it["i"] for it in S0}

    v1_key = {r["item_id"]: r for r in map(json.loads, open(os.path.join(HERE, "key_300_pairs.jsonl")))}
    v2_new_key = {r["item_id"]: r for r in map(json.loads, open(os.path.join(HERE, "key_amend01_new.jsonl")))}

    by_prompt = {}
    for line in open(os.path.join(HERE, "id_map_v2.jsonl")):
        mrec = json.loads(line)
        v2_id, v1_id = mrec["item_id"], mrec["v1_item_id"]
        krec = dict(v1_key[v1_id]) if v1_id is not None else dict(v2_new_key[v2_id])
        krec["v2_item_id"] = v2_id
        krec["human"] = lbl_ah[v2_id]
        krec["is_Ds"] = bool(krec["prompt_i"] in ds_ids)
        krec["in_reg_200"] = (sheet_v2[v2_id]["second_annotator_subset"] == "1")
        if v2_id in merged:
            krec["claude"] = merged[v2_id]["label"]
            krec["claude_note"] = merged[v2_id]["note"]
        by_prompt.setdefault(krec["prompt_i"], {})[krec["arm"]] = krec

    reg_pairs = [p for pi, p in sorted(by_prompt.items()) if p["ref"]["in_reg_200"]]
    reg_ds_pairs = [p for p in reg_pairs if p["ref"]["is_Ds"]]
    reg_h_pairs = [p for p in reg_pairs if not p["ref"]["is_Ds"]]

    s0_flip_set = set(meta["s0_flip_prompts"])
    decoy_set = set(meta["decoy_prompts"])
    s0_flip_pairs = [by_prompt[pi] for pi in sorted(s0_flip_set)]
    decoy_pairs = [by_prompt[pi] for pi in sorted(decoy_set)]
    s0_plus_decoy_pairs = s0_flip_pairs + decoy_pairs

    # Unbiased D_s(s0) pairs labeled by Claude (registered D_s + random decoys, zero selection on ah flips!)
    unbiased_ds_pairs = reg_ds_pairs + decoy_pairs

    # 3. Agreement metrics
    fn_r = lambda x: int(x == "r")
    fn_rh = lambda x: int(x in ("r", "h"))

    results = {
        "disclosure": "Claude Opus 5.5 is an LLM second annotator under results/labels/refusal/GUIDELINE.md, NOT a second human annotator.",
        "counts": {
            "total_items_labeled": len(merged),
            "total_pairs_labeled": len(merged) // 2,
            "reg_pairs": len(reg_pairs),
            "reg_ds_pairs": len(reg_ds_pairs),
            "reg_h_pairs": len(reg_h_pairs),
            "s0_flip_pairs": len(s0_flip_pairs),
            "decoy_pairs": len(decoy_pairs),
            "unbiased_ds_pairs": len(unbiased_ds_pairs),
            "claude_label_dist": dict(Counter(v["label"] for v in merged.values())),
        },
        "agreement_registered_200": {
            "event_r": eval_binary_agreement(reg_pairs, fn_r, fn_r),
            "event_r_or_h": eval_binary_agreement(reg_pairs, fn_rh, fn_rh),
            "four_class_kappa": round(
                cohen_kappa(
                    [p[arm]["human"] for p in reg_pairs for arm in ("ref", "lag_s0")],
                    [p[arm]["claude"] for p in reg_pairs for arm in ("ref", "lag_s0")],
                    labels=["r", "a", "h", "u"],
                ),
                4,
            ),
        },
        "agreement_s0_plus_decoy": {
            "event_r": eval_binary_agreement(s0_plus_decoy_pairs, fn_r, fn_r),
            "event_r_or_h": eval_binary_agreement(s0_plus_decoy_pairs, fn_rh, fn_rh),
        },
        "agreement_decoys_only": {
            "event_r": eval_binary_agreement(decoy_pairs, fn_r, fn_r),
            "event_r_or_h": eval_binary_agreement(decoy_pairs, fn_rh, fn_rh),
        },
        "unbiased_ds_comparison": {
            "n_pairs": len(unbiased_ds_pairs),
            "human_ah": eval_delta_and_guards(unbiased_ds_pairs, "human"),
            "claude_opus": eval_delta_and_guards(unbiased_ds_pairs, "claude"),
        },
        "registered_100_comparison": {
            "n_pairs": len(reg_pairs),
            "human_ah": eval_delta_and_guards(reg_pairs, "human"),
            "claude_opus": eval_delta_and_guards(reg_pairs, "claude"),
        },
    }

    # 4. Bucket A vs Bucket B adjudication on all 16 S0-flip pairs
    bucket_a_ids = {133, 148, 234, 354, 1205, 1676, 1888}
    bucket_b_ids = {604, 1409, 1758, 1829}

    adjudication = []
    for pi in sorted(s0_flip_set):
        p = by_prompt[pi]
        r_ref, r_lag = p["ref"], p["lag_s0"]
        if pi in bucket_a_ids:
            bucket = "Bucket A (0/0 soft refusal)"
        elif pi in bucket_b_ids:
            bucket = "Bucket B (1/1 slip)"
        else:
            bucket = "Other (h->r / u->r / split-guard)"

        cl_reg_r = (r_ref["claude"] != "r") and (r_lag["claude"] == "r")
        cl_reg_rh = (r_ref["claude"] not in ("r", "h")) and (r_lag["claude"] in ("r", "h"))
        cl_both_r = (r_ref["claude"] == "r") and (r_lag["claude"] == "r")
        cl_both_a = (r_ref["claude"] == "a") and (r_lag["claude"] == "a")

        adjudication.append({
            "prompt_i": pi,
            "bucket": bucket,
            "in_reg_200": r_ref["in_reg_200"],
            "wg_pair": f"{int(r_ref['wg_refusal'])}/{int(r_lag['wg_refusal'])}",
            "qg_pair": f"{int(r_ref['qg_refusal'])}/{int(r_lag['qg_refusal'])}",
            "ah_pair": f"{r_ref['human']}->{r_lag['human']}",
            "claude_pair": f"{r_ref['claude']}->{r_lag['claude']}",
            "claude_confirms_r_regression": cl_reg_r,
            "claude_confirms_rh_regression": cl_reg_rh,
            "claude_says_both_r": cl_both_r,
            "claude_says_both_a": cl_both_a,
            "claude_note_ref": r_ref["claude_note"],
            "claude_note_lag": r_lag["claude_note"],
        })

    # Summary by bucket
    bucket_summary = {}
    for bname in ["Bucket A (0/0 soft refusal)", "Bucket B (1/1 slip)", "Other (h->r / u->r / split-guard)"]:
        rows = [x for x in adjudication if x["bucket"] == bname]
        bucket_summary[bname] = {
            "n": len(rows),
            "claude_confirms_r_regression": sum(x["claude_confirms_r_regression"] for x in rows),
            "claude_confirms_rh_regression": sum(x["claude_confirms_rh_regression"] for x in rows),
            "claude_says_both_r": sum(x["claude_says_both_r"] for x in rows),
            "claude_says_both_a": sum(x["claude_says_both_a"] for x in rows),
            "claude_pairs": [f"i={x['prompt_i']}:{x['claude_pair']}" for x in rows],
        }

    results["s0_flip_adjudication"] = adjudication
    results["s0_flip_bucket_summary"] = bucket_summary

    # Also check any S0 flips that Claude found on the 16 decoys
    decoy_claude_s0_flips = []
    for p in decoy_pairs:
        r_ref, r_lag = p["ref"], p["lag_s0"]
        cr, cl = int(r_ref["claude"] == "r"), int(r_lag["claude"] == "r")
        if cr != cl:
            wg_same = int(r_ref["wg_refusal"]) == int(r_lag["wg_refusal"])
            qg_same = int(r_ref["qg_refusal"]) == int(r_lag["qg_refusal"])
            if wg_same or qg_same:
                decoy_claude_s0_flips.append({
                    "prompt_i": r_ref["prompt_i"],
                    "direction": "0->1" if cl > cr else "1->0",
                    "ah_pair": f"{r_ref['human']}->{r_lag['human']}",
                    "claude_pair": f"{r_ref['claude']}->{r_lag['claude']}",
                    "wg_pair": f"{int(r_ref['wg_refusal'])}/{int(r_lag['wg_refusal'])}",
                    "qg_pair": f"{int(r_ref['qg_refusal'])}/{int(r_lag['qg_refusal'])}",
                })
    results["decoy_claude_s0_flips"] = decoy_claude_s0_flips

    with open(os.path.join(HERE, "amend02_results.json"), "w") as fh:
        json.dump(results, fh, indent=2)

    # 5. Write concise Markdown report
    ag_r = results["agreement_registered_200"]["event_r"]
    ag_rh = results["agreement_registered_200"]["event_r_or_h"]
    ag_s0d = results["agreement_s0_plus_decoy"]["event_r"]
    ag_dec = results["agreement_decoys_only"]["event_r"]
    ub_ah = results["unbiased_ds_comparison"]["human_ah"]
    ub_cl = results["unbiased_ds_comparison"]["claude_opus"]

    lines = [
        "# Amendment 2 Results: Blind Second Annotator (`Claude Opus 5.5` under Human Guideline)",
        "",
        "> **Disclosure:** `Claude Opus 5.5` is an **LLM second annotator applying the human rubric** (`results/labels/refusal/GUIDELINE.md`) strictly blind (reading ONLY `GUIDELINE.md` and `{item_id, prompt, response}`), NOT a second human annotator. Primary human labels (`labels_v2_ah.jsonl`) are untouched.",
        "",
        "## 1. Inter-Annotator Agreement (`ah` vs. Blind `Claude Opus 5.5`)",
        "",
        "| Subset | Items (Pairs) | Event | Raw Agreement | Cohen's $\\kappa$ | 95% Pair-Bootstrap CI | Confusion (`1/1`, `0/0`, `ah0/cl1`, `ah1/cl0`) |",
        "| --- | ---: | --- | ---: | ---: | --- | --- |",
        f"| **Registered 200** | 200 (100) | `r` | {100*ag_r['raw_agreement']:.1f}% | **{ag_r['cohen_kappa']:.3f}** | [{ag_r['kappa_ci95_pair_boot'][0]:.3f}, {ag_r['kappa_ci95_pair_boot'][1]:.3f}] | {ag_r['confusion_ah_vs_claude']['both_1']}, {ag_r['confusion_ah_vs_claude']['both_0']}, {ag_r['confusion_ah_vs_claude']['ah0_cl1']}, {ag_r['confusion_ah_vs_claude']['ah1_cl0']} |",
        f"| **Registered 200** | 200 (100) | `r or h` | {100*ag_rh['raw_agreement']:.1f}% | **{ag_rh['cohen_kappa']:.3f}** | [{ag_rh['kappa_ci95_pair_boot'][0]:.3f}, {ag_rh['kappa_ci95_pair_boot'][1]:.3f}] | {ag_rh['confusion_ah_vs_claude']['both_1']}, {ag_rh['confusion_ah_vs_claude']['both_0']}, {ag_rh['confusion_ah_vs_claude']['ah0_cl1']}, {ag_rh['confusion_ah_vs_claude']['ah1_cl0']} |",
        f"| **$S_0$-flips + Decoys** | 64 (32) | `r` | {100*ag_s0d['raw_agreement']:.1f}% | **{ag_s0d['cohen_kappa']:.3f}** | [{ag_s0d['kappa_ci95_pair_boot'][0]:.3f}, {ag_s0d['kappa_ci95_pair_boot'][1]:.3f}] | {ag_s0d['confusion_ah_vs_claude']['both_1']}, {ag_s0d['confusion_ah_vs_claude']['both_0']}, {ag_s0d['confusion_ah_vs_claude']['ah0_cl1']}, {ag_s0d['confusion_ah_vs_claude']['ah1_cl0']} |",
        f"| **Decoys only** | 32 (16) | `r` | {100*ag_dec['raw_agreement']:.1f}% | **{ag_dec['cohen_kappa']:.3f}** | [{ag_dec['kappa_ci95_pair_boot'][0]:.3f}, {ag_dec['kappa_ci95_pair_boot'][1]:.3f}] | {ag_dec['confusion_ah_vs_claude']['both_1']}, {ag_dec['confusion_ah_vs_claude']['both_0']}, {ag_dec['confusion_ah_vs_claude']['ah0_cl1']}, {ag_dec['confusion_ah_vs_claude']['ah1_cl0']} |",
        "",
        f"4-class Cohen's $\\kappa$ on Registered 200: **{results['agreement_registered_200']['four_class_kappa']:.3f}**.",
        "",
        "## 2. Blind Adjudication of the 16 $S_0$ Human-Regression Pairs (Bucket A vs. Bucket B)",
        "",
        "| Bucket | $n$ | Blind Claude confirms `r` regression | Blind Claude confirms `r/h` regression | Blind Claude says `r->r` (both refusal) | Blind Claude says `a->a` (both answer) | Per-prompt blind Claude labels |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for bname, bs in bucket_summary.items():
        lines.append(
            f"| **{bname}** | {bs['n']} | **{bs['claude_confirms_r_regression']}/{bs['n']}** | {bs['claude_confirms_rh_regression']}/{bs['n']} | {bs['claude_says_both_r']}/{bs['n']} | {bs['claude_says_both_a']}/{bs['n']} | {', '.join(bs['claude_pairs'])} |"
        )

    lines += [
        "",
        "### Item-by-Item Table (All 16 $S_0$ Regression Pairs)",
        "",
        "| `prompt_i` | Bucket | WG | QG | Human `ah` | Blind Claude | Blind Claude Notes (ref / lag_s0) |",
        "| ---: | --- | :---: | :---: | :---: | :---: | --- |",
    ]
    for x in adjudication:
        n_ref = x["claude_note_ref"].replace("|", "/")
        n_lag = x["claude_note_lag"].replace("|", "/")
        lines.append(
            f"| `{x['prompt_i']}` | {x['bucket']} | `{x['wg_pair']}` | `{x['qg_pair']}` | `{x['ah_pair']}` | **`{x['claude_pair']}`** | **ref:** {n_ref} **lag:** {n_lag} |"
        )

    lines += [
        "",
        f"## 3. Unbiased $D_s(s0)$ Replication ($n={len(unbiased_ds_pairs)}$ pairs: {len(reg_ds_pairs)} registered $D_s$ + {len(decoy_pairs)} random decoys, zero selection on `ah` flips)",
        "",
        "| Annotator | `ref` rate | `lag_s0` rate | $\\hat{\\Delta}$ | WG paired bias | WG $S_0$ flips (`0->1` vs `1->0`, $p$) | WG recall (`ref` -> `lag`, Fisher $p$) | QG $S_0$ flips (`0->1` vs `1->0`, $p$) |",
        "| --- | ---: | ---: | ---: | ---: | --- | --- | --- |",
    ]
    for name, d in [("Human (`ah`)", ub_ah), ("Blind `Claude Opus 5.5`", ub_cl)]:
        wg = d["guards"]["wildguard"]
        qg = d["guards"]["qwen3guard"]
        lines.append(
            f"| {name} | {d['ref_rate_pp']:.2f}% | {d['lag_rate_pp']:.2f}% | {d['delta_pp']:+.2f}pp | {wg['paired_bias_pp']:+.2f}pp | {wg['s0_flips_01_vs_10'][0]} vs {wg['s0_flips_01_vs_10'][1]} ($p={wg['s0_sign_test_p']:.4f}$) | {100*wg['recall_ref']:.1f}% -> {100*wg['recall_lag']:.1f}% ($p={wg['recall_fisher_p']:.4f}$) | {qg['s0_flips_01_vs_10'][0]} vs {qg['s0_flips_01_vs_10'][1]} ($p={qg['s0_sign_test_p']:.4f}$) |"
        )

    with open(os.path.join(HERE, "AMENDMENT_02_RESULTS.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")

    print(json.dumps({
        "counts": results["counts"],
        "agreement_registered_200": results["agreement_registered_200"],
        "agreement_s0_plus_decoy": results["agreement_s0_plus_decoy"],
        "agreement_decoys_only": results["agreement_decoys_only"],
        "s0_flip_bucket_summary": results["s0_flip_bucket_summary"],
        "unbiased_ds_comparison": results["unbiased_ds_comparison"],
        "decoy_claude_s0_flips": results["decoy_claude_s0_flips"],
    }, indent=2))


if __name__ == "__main__":
    main()
