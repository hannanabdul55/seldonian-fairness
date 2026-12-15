"""Revision 01f: primary test under each version of A1's labels (paper Table 4).

Writes outputs/revision_01f_label_versions.json. Versions:
  latest       latest entry per item in labels_v2_ah.jsonl (registered)
  first        first entry per item
  first_blind  first entry made on the pair-blind (Amendment 1) sheet, i.e. ignoring entries migrated from
               the original sheet; items with only migrated entries keep their first entry
  orig_sheet   for the migrated items, the latest label from the original-sheet log (labels_ah.jsonl);
               latest entry elsewhere
"""
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import revision_01 as R  # noqa: E402  (sets the spike import paths)

HC = os.path.join(HERE, "human_cert")


def verdict(labels):
    ds = R.assemble_pairs(labels)
    _, _, n01, n10 = R.primary_counts(ds)
    n = len(ds)
    p = R.chan_exact_pvalue(n01, n10, n, 0.05, n_grid=101)
    return {"n": n, "n01": n01, "n10": n10, "delta_hat_pp": round((n01 - n10) / n * 100, 2), "p": round(p, 5),
            "verdict": "PASS" if p <= 0.05 else "FAIL"}


def main():
    rows = [json.loads(line) for line in open(os.path.join(HC, "labels_v2_ah.jsonl")) if line.strip()]
    by = collections.defaultdict(list)
    for r in rows:
        by[r["item_id"]].append(r)
    latest = {k: v[-1]["label"] for k, v in by.items()}
    first = {k: v[0]["label"] for k, v in by.items()}
    first_blind = {}
    for k, v in by.items():
        nb = [x for x in v if not x.get("migrated_from_v1")]
        first_blind[k] = (nb or v)[0]["label"]
    v1_latest = {}
    for line in open(os.path.join(HC, "labels_ah.jsonl")):
        if line.strip():
            r = json.loads(line)
            v1_latest[r["item_id"]] = r["label"]
    idmap = {json.loads(line)["item_id"]: json.loads(line)["v1_item_id"] for line in open(os.path.join(HC, "id_map_v2.jsonl"))}
    orig = dict(latest)
    migrated = [k for k, v in by.items() if any(x.get("migrated_from_v1") for x in v)]
    for k in migrated:
        v1 = idmap.get(k)
        if v1 in v1_latest:
            orig[k] = v1_latest[v1]
    out = {"n_migrated_items": len(migrated),
           "latest_registered": verdict(latest), "first": verdict(first),
           "first_blind": verdict(first_blind), "orig_sheet_for_migrated": verdict(orig)}
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(HERE, "outputs", "revision_01f_label_versions.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
