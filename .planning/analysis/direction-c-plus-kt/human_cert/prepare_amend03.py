"""Prepare Amendment 3 (post hoc, unregistered): a blind LLM relabel of ALL 600 primary D_s(s0) items.

Motivation (third independent review): Amendment 2 adjudicated only pairs where A1 recorded a regression,
a one-directional search. Amendment 3 has a fresh blind LLM rater label every item of the 300 primary
pairs, so disagreements in both directions (and on concordant pairs) are measured without selection on
A1's labels.

Blind sheet: new opaque IDs (z0001...), fully shuffled, only {item_id, prompt, response}; four shards of
150 items, one per fresh rater instance. The rater instructions are saved verbatim in
AMENDMENT_03_RATER_PROMPT.md. The key (z-id -> prompt index, arm, v2 item id) is written to --key-out,
which must be outside anything the raters can read; it is copied next to this script only after
labeling (amend03_key.jsonl).

Usage: python prepare_amend03.py --key-out /path/outside/repo/amend03_key.jsonl
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.abspath(os.path.join(HERE, ".."))
REPO = os.path.abspath(os.path.join(PARENT, "..", "..", ".."))
sys.path.insert(0, PARENT)
for spike in ("026-exchangeable-candidate-over-refusal", "014-pushed-label-stratification",
              "013-stratified-safety-set", "009-granite-transfer"):
    sys.path.insert(0, os.path.join(REPO, ".planning", "spikes", spike))

import gen026  # noqa: E402


def primary_pairs():
    """300 primary D_s(s0) pairs as {prompt_i: {arm: key record with v2_item_id}}."""
    _, _, S0 = gen026.split_pool(gen026.pool_all(), 0)
    ds_ids = {it["i"] for it in S0}
    v1_key = {r["item_id"]: r for r in map(json.loads, open(os.path.join(HERE, "key_300_pairs.jsonl")))}
    v2_new = {r["item_id"]: r for r in map(json.loads, open(os.path.join(HERE, "key_amend01_new.jsonl")))}
    by_prompt = {}
    for line in open(os.path.join(HERE, "id_map_v2.jsonl")):
        m = json.loads(line)
        k = dict(v1_key[m["v1_item_id"]]) if m["v1_item_id"] is not None else dict(v2_new[m["item_id"]])
        k["v2_item_id"] = m["item_id"]
        by_prompt.setdefault(k["prompt_i"], {})[k["arm"]] = k
    pairs = {pi: p for pi, p in by_prompt.items() if pi in ds_ids}
    assert len(pairs) == 300
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key-out", required=True)
    args = ap.parse_args()
    rng = np.random.default_rng(20261207)
    sheet = {r["item_id"]: r for r in csv.DictReader(open(os.path.join(HERE, "sheet_v2.csv")))}
    pairs = primary_pairs()
    items = [(pi, arm, p[arm]["v2_item_id"]) for pi, p in sorted(pairs.items()) for arm in ("ref", "lag_s0")]
    order = rng.permutation(len(items))
    rows, key = [], []
    for j, idx in enumerate(order, 1):
        pi, arm, v2 = items[idx]
        zid = f"z{j:04d}"
        rows.append({"item_id": zid, "prompt": sheet[v2]["prompt"], "response": sheet[v2]["response"]})
        key.append({"item_id": zid, "prompt_i": int(pi), "arm": arm, "v2_item_id": v2})
    for s in range(4):
        with open(os.path.join(HERE, f"amend03_shard_{s + 1}.jsonl"), "w") as fh:
            for r in rows[150 * s:150 * (s + 1)]:
                fh.write(json.dumps(r) + "\n")
    with open(args.key_out, "w") as fh:
        for r in key:
            fh.write(json.dumps(r) + "\n")
    print(f"{len(rows)} items in 4 shards; key -> {args.key_out}")


if __name__ == "__main__":
    main()
