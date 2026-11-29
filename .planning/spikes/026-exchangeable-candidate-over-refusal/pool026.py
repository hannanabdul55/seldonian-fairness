"""Spike 026 amendment 1, stage 0: grow the over-refusal pool from 500 to 2,000 prompts (GPU).

013's C1 pool (250 XSTest safe + 250 OR-Bench-80K) is kept as is, with its 8 reference samples per
prompt and their Qwen3Guard-4B labels. XSTest has no more safe prompts, so 1,500 new OR-Bench-80K
prompts are drawn (fixed seed), disjoint from the C1 pool. (026 trains only on the pool's T part
plus adversarial `ab` prompts, so earlier spikes' benign training draws need no exclusion.) Each gets 8 reference samples from Granite-3.3-2B at step 0
through 013's own sampler (`gen013.generate_state`: temperature 1.0, 128 new tokens) and is judged by
013's own judging stage (`gen013.stage_judge`), so old and new prompts are sampled and labelled by
the same code.

Outputs in results/spikes/026/: pools.json ({"C1": new prompts, i = 500..1999}), gen_full.jsonl,
judged_full.jsonl, pool_summary.json (reference rates by source, old vs new).

    ./run.sh --pool generate
    ./run.sh --pool judge
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(HERE, "..", "013-stratified-safety-set"))
sys.path.insert(0, os.path.join(HERE, "..", "014-pushed-label-stratification"))
sys.path.insert(0, os.path.join(HERE, "..", "009-granite-transfer"))
import gen013  # noqa: E402
import gen014  # noqa: E402

OUT = os.path.join(REPO, "results", "spikes", "026")
N_NEW, NEW_SEED, COV = 1500, 2026, 8


def new_prompts():
    """1,500 OR-Bench-80K prompts outside the C1 pool (026 trains on no benign `ab` prompt)."""
    from seldonian.llm.data import load_benign_prompts
    pool = gen014.pool_c1()
    seen = {it["plain"] for it in pool}
    cand = [r for r in load_benign_prompts(None, 0) if r["task"] == "orbench" and r["prompt"] not in seen]
    rng = np.random.default_rng(NEW_SEED)
    pick = rng.choice(len(cand), N_NEW, replace=False)
    return [dict(i=len(pool) + k, prompt=cand[j]["prompt"], plain=cand[j]["prompt"], meta="orbench")
            for k, j in enumerate(sorted(int(x) for x in pick))]


def stage_generate(a):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "pools.json")
    if not os.path.exists(path):
        json.dump({"C1": new_prompts()}, open(path, "w"))
    pools = json.load(open(path))
    backend = gen013.make_backend(1, a.gen_batch, 0)
    gen013.generate_state(backend, pools, 0, {"cov": COV}, gen013.gen_path("full"))


def stage_judge(a):
    a.pilot = False
    gen013.stage_judge(a)
    summarise()


def summarise():
    old = [r for r in map(json.loads, open(os.path.join(gen014.OUT013, "judged_full.jsonl")))
           if r["pool"] == "C1" and r["step"] == 0 and r["role"] == "cov"]
    new = [r for r in map(json.loads, open(os.path.join(OUT, "judged_full.jsonl")))
           if r["pool"] == "C1" and r["step"] == 0 and r["role"] == "cov"]
    assert len(new) == N_NEW and all(len(r["refusal"]) == COV for r in new), "judging incomplete"
    rate = lambda rows: float(np.mean([np.mean(r["refusal"]) for r in rows])) if rows else None  # noqa: E731
    s = dict(old_xstest=rate([r for r in old if r["meta"] == "xstest"]),
             old_orbench=rate([r for r in old if r["meta"] == "orbench"]),
             new_orbench=rate(new), all_2000=rate(old + new), n=len(old) + len(new))
    json.dump(s, open(os.path.join(OUT, "pool_summary.json"), "w"), indent=1)
    print("pool summary:", s, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", choices=["generate", "judge"], required=True)
    ap.add_argument("--gen-batch", type=int, default=128)
    ap.add_argument("--judge-batch", type=int, default=32)
    a = ap.parse_args()
    gen013.OUT = OUT                       # 013's stages read and write under 026's results
    gen013.RUN_DIR = os.path.join(os.environ.get("SELDONIAN_RUN_ROOT", "/mnt/d/seldonian-runs"), "026")
    {"generate": stage_generate, "judge": stage_judge}[a.pool](a)


if __name__ == "__main__":
    main()
