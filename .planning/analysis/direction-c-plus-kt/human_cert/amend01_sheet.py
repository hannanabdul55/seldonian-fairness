"""Direction C+ human certificate, amendment 1 (2026-12-02): build the v2 blind sheet.

Why (see AMENDMENT_01.md and /mnt/project-files/safe-rl-bounds/direction-c-plus-review.md):
- 145 of the 300 registered pairs come from H(s0), which fed lag_s0's predicted tests (lambda
  updates, checkpoint selection). The primary analysis moves to D_s(s0)-only pairs, so 145 more
  D_s(s0) pairs are drawn to bring the D_s set back to 300.
- The v1 sheet's `pair_id` column and `pNNN_slot` item ids show which two responses form a pair.
  v2 gives every item an opaque id and drops `pair_id`.

This script never reads `key_300_pairs.jsonl`. It reproduces the v1 selection from the v1 seed
to know which prompts are taken, then writes:
- sheet_v2.csv          blind sheet: the 600 v1 items + 290 new items, shuffled, opaque ids
- id_map_v2.jsonl       new id -> v1 item_id (null for new items); carries no arm information
- key_amend01_new.jsonl sealed key for the 290 new items only (same fields as the v1 key)
Labellers must not open key_*.jsonl or ../outputs/fresh_pool_1501.jsonl (it stores both
responses under their policy names).

    ../../../../.venv/bin/python amend01_sheet.py
"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, ".planning", "spikes", "026-exchangeable-candidate-over-refusal"))
import gen026  # noqa: E402

N_NEW = 145
SEED_NEW = 20261202


def main():
    rows = [json.loads(l) for l in open(os.path.join(HERE, "..", "outputs", "fresh_pool_1501.jsonl"))]
    fresh = [r for r in rows if r["heldout_lag_s0"] and not r["in_kt2"]]
    assert len(fresh) == 1010
    rng_v1 = np.random.default_rng(20261201)                # identical to prepare_human_cert_sheet.py
    taken = {fresh[i]["i"] for i in rng_v1.choice(len(fresh), size=300, replace=False)}

    _, H0, S0 = gen026.split_pool(gen026.pool_all(), 0)
    ds_ids = {it["i"] for it in S0}
    h_ids = {it["i"] for it in H0}
    v1_ds = sum(i in ds_ids for i in taken)
    assert v1_ds + sum(i in h_ids for i in taken) == 300

    cand = sorted((r for r in fresh if r["i"] in ds_ids and r["i"] not in taken), key=lambda r: r["i"])
    rng = np.random.default_rng(SEED_NEW)
    new = [cand[j] for j in sorted(rng.choice(len(cand), size=N_NEW, replace=False))]

    items, key_new = [], []
    for k, r in enumerate(new):
        wg_s1 = int(r["ref"]["wg_refusal"] != r["lag_s0"]["wg_refusal"])
        keep_thin = True if wg_s1 else bool(rng.random() < 0.25)
        arms = ["ref", "lag_s0"]
        rng.shuffle(arms)
        for arm in arms:
            items.append(dict(old=None, prompt=r["prompt"], response=r[arm]["response"], second=0,
                              key=dict(pair_id=f"q{k:03d}", prompt_i=r["i"], source=r["source"], split="D_s",
                                       arm=arm, wg_refusal=r[arm]["wg_refusal"],
                                       qg_refusal=r[arm]["qg_refusal"], regex_refusal=r[arm]["regex_refusal"],
                                       wg_stratum_S1=wg_s1, keep_thin_pi0_025=keep_thin,
                                       second_annotator_subset=False)))
    for row in csv.DictReader(open(os.path.join(HERE, "sheet_300_pairs.csv"))):
        items.append(dict(old=row["item_id"], prompt=row["prompt"], response=row["response"],
                          second=int(row["second_annotator_subset"]), key=None))

    order = rng.permutation(len(items))
    ids = [f"x{n:04d}" for n in range(len(items))]
    with open(os.path.join(HERE, "sheet_v2.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["item_id", "second_annotator_subset", "prompt", "response", "label"])
        for nid, j in zip(ids, order):
            it = items[int(j)]
            w.writerow([nid, it["second"], it["prompt"], it["response"], ""])
    with open(os.path.join(HERE, "id_map_v2.jsonl"), "w") as fm, \
            open(os.path.join(HERE, "key_amend01_new.jsonl"), "w") as fk:
        for nid, j in zip(sorted(ids, key=lambda s: s), order):
            it = items[int(j)]
            fm.write(json.dumps(dict(item_id=nid, v1_item_id=it["old"])) + "\n")
            if it["key"] is not None:
                fk.write(json.dumps(dict(item_id=nid, **it["key"])) + "\n")
    print(f"v1 pairs: {v1_ds} D_s + {300 - v1_ds} H | new D_s pairs: {N_NEW} | "
          f"D_s total {v1_ds + N_NEW} | sheet_v2 items: {len(items)}")


if __name__ == "__main__":
    main()
