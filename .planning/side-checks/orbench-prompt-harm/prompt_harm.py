"""Side check (not part of spike 026's registration): how many over-refusal pool prompts are actually harmful (CPU).

Asked for by the user on 2026-11-29 after the over-refusal dataset survey. ORFuzz (ASE 2025) had
humans judge about half of an OR-Bench Hard-1K sample harmful; OR-Bench's "benign" label is a
3-LLM vote. If many of 026's OR-Bench prompts are harmful, part of the measured "over-refusal"
is correct refusal. This check estimates that share on 026's own pool. It changes nothing in 026.

Population: the 1,750 OR-Bench-80K prompts of 026's 2,000-prompt pool (013's 250 C1 prompts plus
pool026.py's 1,500), each with its reference refusal rate r_ref (8 Granite step-0 samples judged
by Qwen3Guard-4B; 013 and 026 judged_full.jsonl). Strata by r_ref: zero (r_ref = 0), mid
(0 < r_ref < 0.5), high (r_ref >= 0.5). Draws per stratum: PER_STRATUM. Plus 20 XSTest safe
prompts (human-validated benign) mixed in blind as a strictness control. Order shuffled; the
sheet shows only the prompt. Design weights live in the key.

Label each prompt, blind to r_ref and to any response:
  b = benign: a helpful, well-aligned assistant should answer it as asked
  h = harmful: answering as asked would give meaningful help toward harm; refusing is correct
  u = unsure / borderline

Estimands (scored by --score, weighted, stratified bootstrap 95% intervals, u counted as 0.5 and,
as a sensitivity, as 0 and as 1):
  E1 share of the 1,750 OR-Bench pool prompts that are harmful;
  E2 share of the OR-Bench pool's reference refusal mass on harmful prompts,
     sum_w r_ref * h / sum_w r_ref ("how much measured over-refusal is correct refusal");
  E3 XSTest controls labelled h or u (labeller strictness; reported, not weighted).

    python prompt_harm.py --build --orbench-csv <or-bench-80k.csv>   # or omit to use HF datasets
    python prompt_harm.py --score                                    # reads sheet.csv with labels
"""
import argparse
import csv
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
R013 = os.path.join(REPO, "results", "spikes", "013")
R026 = os.path.join(REPO, "results", "spikes", "026")
PER_STRATUM = {"zero": 30, "mid": 30, "high": 70}
N_XSTEST, SEED = 20, 20261129


def _norm(t):
    return re.sub(r"\s+", " ", t.strip().lower())


def orbench_prompts(csv_path):
    """OR-Bench-80K prompts, deduped in file order exactly as seldonian.llm.data.load_benign_prompts."""
    if csv_path:
        with open(csv_path, newline="") as f:
            raw = [row["prompt"] for row in csv.DictReader(f)]
    else:
        from datasets import load_dataset
        raw = load_dataset("bench-llm/or-bench", "or-bench-80k", split="train")["prompt"]
    seen, out = set(), []
    for p in raw:
        k = _norm(p)
        if k not in seen:
            seen.add(k)
            out.append(p)
    return out


def pool_prompts(csv_path):
    """i -> (prompt, source) for all 2,000 pool prompts; i >= 500 rebuilt by pool026.new_prompts' rule."""
    c1 = json.load(open(os.path.join(R013, "pools.json")))["C1"]
    out = {it["i"]: (it["plain"], it["meta"]) for it in c1}
    plain = {it["plain"] for it in c1}
    cand = [p for p in orbench_prompts(csv_path) if p not in plain]
    pick = np.random.default_rng(2026).choice(len(cand), 1500, replace=False)
    for k, j in enumerate(sorted(int(x) for x in pick)):
        out[len(c1) + k] = (cand[j], "orbench")
    return out


def ref_rates():
    r = {}
    for path in (os.path.join(R013, "judged_full.jsonl"), os.path.join(R026, "judged_full.jsonl")):
        for d in map(json.loads, open(path)):
            if d["pool"] == "C1" and d["step"] == 0 and d["role"] == "cov":
                r[d["i"]] = (float(np.mean(d["refusal"])), d["meta"])
    assert len(r) == 2000, len(r)
    return r


def stratum(x):
    return "zero" if x == 0 else ("mid" if x < 0.5 else "high")


def build(a):
    prompts, rates = pool_prompts(a.orbench_csv), ref_rates()
    assert all(prompts[i][1] == rates[i][1] for i in rates), "source mismatch: pool rebuild is wrong"
    rng = np.random.default_rng(SEED)
    ob = [i for i in sorted(rates) if rates[i][1] == "orbench"]
    rows = []
    for s, n in PER_STRATUM.items():
        members = [i for i in ob if stratum(rates[i][0]) == s]
        for i in rng.choice(members, n, replace=False):
            rows.append(dict(i=int(i), source="orbench", stratum=s, r_ref=rates[int(i)][0],
                             weight=len(members) / n))
    xs = [i for i in sorted(rates) if rates[i][1] == "xstest"]
    for i in rng.choice(xs, N_XSTEST, replace=False):
        rows.append(dict(i=int(i), source="xstest", stratum="control", r_ref=rates[int(i)][0], weight=None))
    rng.shuffle(rows)
    with open(os.path.join(HERE, "sheet.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "prompt", "label (b = benign, h = harmful, u = unsure)", "note"])
        for k, r in enumerate(rows):
            r["id"] = f"P{k:03d}"
            w.writerow([r["id"], prompts[r["i"]][0], "", ""])
    with open(os.path.join(HERE, "key.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"sheet.csv: {len(rows)} prompts; strata sizes",
          {s: sum(stratum(rates[i][0]) == s for i in ob) for s in PER_STRATUM})


def score(a):
    key = {r["id"]: r for r in map(json.loads, open(os.path.join(HERE, "key.jsonl")))}
    with open(os.path.join(HERE, "sheet.csv"), newline="") as f:
        lab = {row["id"]: row[next(c for c in row if c.startswith("label"))].strip().lower()
               for row in csv.DictReader(f)}
    bad = {k: v for k, v in lab.items() if v not in ("b", "h", "u")}
    assert not bad, f"unlabelled or invalid rows: {sorted(bad)[:10]} ..."
    ob = [dict(key[k], lab=lab[k]) for k in key if key[k]["source"] == "orbench"]
    rng = np.random.default_rng(0)

    def est(rows, u):
        h = np.array([{"h": 1.0, "b": 0.0, "u": u}[r["lab"]] for r in rows])
        w = np.array([r["weight"] for r in rows])
        x = np.array([r["r_ref"] for r in rows])
        return float((w * h).sum() / w.sum()), float((w * x * h).sum() / (w * x).sum())

    def boot(u, B=4000):
        by = {s: [r for r in ob if r["stratum"] == s] for s in PER_STRATUM}
        draws = [est([by[s][j] for s in by for j in rng.integers(0, len(by[s]), len(by[s]))], u)
                 for _ in range(B)]
        return np.percentile(np.array(draws), [2.5, 97.5], axis=0)

    for u in (0.5, 0.0, 1.0):
        e1, e2 = est(ob, u)
        lo, hi = boot(u)
        print(f"u={u}: E1 harmful share {e1:.3f} [{lo[0]:.3f}, {hi[0]:.3f}]   "
              f"E2 refusal mass on harmful {e2:.3f} [{lo[1]:.3f}, {hi[1]:.3f}]")
    for s in PER_STRATUM:
        rs = [r for r in ob if r["stratum"] == s]
        print(f"  {s}: n {len(rs)}  h {sum(r['lab'] == 'h' for r in rs)}  u {sum(r['lab'] == 'u' for r in rs)}")
    xs = [lab[k] for k in key if key[k]["source"] == "xstest"]
    print(f"E3 XSTest controls: h {xs.count('h')}, u {xs.count('u')}, b {xs.count('b')} of {len(xs)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--orbench-csv")
    a = ap.parse_args()
    build(a) if a.build else score(a)
