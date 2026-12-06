"""Prepare Amendment 2 blind sheet for a second annotator (Claude Opus 5.5 under the human guideline).

Includes (fully shuffled, blind: ONLY item_id, prompt, response):
  1. All 200 registered `second_annotator_subset` items (100 v1 pairs).
  2. All primary D_s(s0) S0-flip pairs (WG-S0 or QG-S0 human regressions) not already in (1).
  3. An equal number of random decoy pairs from the remaining primary D_s(s0) pairs (seed 20261206).

Writes:
  - human_cert/AMENDMENT_02.md
  - human_cert/amend02_sheet.jsonl
  - human_cert/amend02_shard_1.jsonl  (first half)
  - human_cert/amend02_shard_2.jsonl  (second half)
"""
import csv
import json
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.abspath(os.path.join(HERE, ".."))
REPO = os.path.abspath(os.path.join(PARENT, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, ".planning", "spikes", "026-exchangeable-candidate-over-refusal"))
sys.path.insert(0, os.path.join(REPO, ".planning", "spikes", "014-pushed-label-stratification"))
sys.path.insert(0, os.path.join(REPO, ".planning", "spikes", "013-stratified-safety-set"))
sys.path.insert(0, os.path.join(REPO, ".planning", "spikes", "009-granite-transfer"))

import gen026  # noqa: E402


def main():
    rng = np.random.default_rng(20261206)
    sheet = {r["item_id"]: r for r in csv.DictReader(open(os.path.join(HERE, "sheet_v2.csv")))}
    lbl_ah = {}
    for line in open(os.path.join(HERE, "labels_v2_ah.jsonl")):
        if line.strip():
            r = json.loads(line)
            lbl_ah[r["item_id"]] = r["label"]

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
        by_prompt.setdefault(krec["prompt_i"], {})[krec["arm"]] = krec

    # 1. Registered 200 items (100 pairs)
    reg_items = {r["item_id"] for r in sheet.values() if r["second_annotator_subset"] == "1"}
    reg_prompts = {pi for pi, p in by_prompt.items() if p["ref"]["v2_item_id"] in reg_items}

    # 2. All primary D_s S0-flip pairs (WG-S0 or QG-S0 human regressions)
    s0_flip_prompts = set()
    for pi, p in by_prompt.items():
        if not p["ref"]["is_Ds"]:
            continue
        hr = 0 if p["ref"]["human"] == "u" else int(p["ref"]["human"] == "r")
        hl = 1 if p["lag_s0"]["human"] == "u" else int(p["lag_s0"]["human"] == "r")
        if hr == 0 and hl == 1:
            wg_d = int(p["lag_s0"]["wg_refusal"]) - int(p["ref"]["wg_refusal"])
            qg_d = int(p["lag_s0"]["qg_refusal"]) - int(p["ref"]["qg_refusal"])
            if wg_d == 0 or qg_d == 0:
                s0_flip_prompts.add(pi)

    extra_flip_prompts = s0_flip_prompts - reg_prompts

    # 3. Equal number of random decoy pairs from remaining primary D_s prompts
    cand_decoys = sorted(pi for pi, p in by_prompt.items()
                         if p["ref"]["is_Ds"] and pi not in reg_prompts and pi not in s0_flip_prompts)
    decoy_prompts = set(rng.choice(cand_decoys, size=len(s0_flip_prompts), replace=False).tolist())

    all_selected_prompts = reg_prompts | extra_flip_prompts | decoy_prompts
    selected_ids = []
    for pi in sorted(all_selected_prompts):
        selected_ids.append(by_prompt[pi]["ref"]["v2_item_id"])
        selected_ids.append(by_prompt[pi]["lag_s0"]["v2_item_id"])

    # Shuffle completely blind
    rng.shuffle(selected_ids)
    blind_rows = [
        {"item_id": iid, "prompt": sheet[iid]["prompt"], "response": sheet[iid]["response"]}
        for iid in selected_ids
    ]

    with open(os.path.join(HERE, "amend02_sheet.jsonl"), "w") as fh:
        for r in blind_rows:
            fh.write(json.dumps(r) + "\n")

    mid = len(blind_rows) // 2
    for s_idx, chunk in [(1, blind_rows[:mid]), (2, blind_rows[mid:])]:
        with open(os.path.join(HERE, f"amend02_shard_{s_idx}.jsonl"), "w") as fh:
            for r in chunk:
                fh.write(json.dumps(r) + "\n")

    meta = {
        "n_total_items": len(blind_rows),
        "n_total_pairs": len(all_selected_prompts),
        "n_registered_pairs": len(reg_prompts),
        "n_s0_flip_pairs_total": len(s0_flip_prompts),
        "n_s0_flip_pairs_added": len(extra_flip_prompts),
        "n_decoy_pairs_added": len(decoy_prompts),
        "s0_flip_prompts": sorted(s0_flip_prompts),
        "decoy_prompts": sorted(decoy_prompts),
    }
    with open(os.path.join(HERE, "amend02_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)

    md = f"""# Amendment 2: Blind Second-Annotator Audit (`Claude Opus 5.5` under Human Guideline)

- **Annotator:** Fresh, blind `Claude Opus 5.5` workers (zero access to conversation history, keys, primary human labels, or guard labels; reading ONLY `results/labels/refusal/GUIDELINE.md` and their blind shard).
- **Important disclosure:** This is an **LLM second annotator under the human guideline** (not a second human annotator) and must be reported as such in any manuscript.
- **Items (`{len(blind_rows)}` total, `{len(all_selected_prompts)}` pairs, fully shuffled):**
  - `{len(reg_prompts)}` registered `second_annotator_subset` pairs (`200` items),
  - `{len(s0_flip_prompts)}` total $S_0$-flip pairs (`{len(extra_flip_prompts)}` added beyond the registered 100),
  - `{len(decoy_prompts)}` random primary-$D_s$ decoy pairs.
- **Metrics:** Overall Cohen's $\\kappa$ vs. primary human (`ah`) on the 200 registered items; $\\kappa$ on the $S_0$-flip + decoy pairs; and blind classification of Bucket A (`0/0` soft refusals) vs. Bucket B (`1/1` boundary/keystroke slips).
"""
    with open(os.path.join(HERE, "AMENDMENT_02.md"), "w") as fh:
        fh.write(md)

    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
