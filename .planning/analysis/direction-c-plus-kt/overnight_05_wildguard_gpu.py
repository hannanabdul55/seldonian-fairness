"""Priority 3 (GPU): Score kt2_pairs.jsonl (ref, lag_s0_indep, pi_s1_indep) with WildGuard
(Mistral-7B in 4-bit from /mnt/d/modelscope/wildguard) — a completely independent model family
from Qwen3Guard-Gen-4B — to test a stronger neural proxy for ExactStrat-BB.
"""
import gc
import json
import os
import sys
import time
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT_DIR = os.path.join(HERE, "outputs")
sys.path.insert(0, REPO)

from seldonian.llm.judges import WildGuardJudge  # noqa: E402


@torch.no_grad()
def main():
    t0 = time.time()
    in_path = os.path.join(OUT_DIR, "kt2_pairs.jsonl")
    out_path = os.path.join(OUT_DIR, "kt2_wildguard_labels.jsonl")
    rows = [json.loads(l) for l in open(in_path)]
    arms = ["ref", "lag_s0_indep", "pi_s1_indep"]

    pairs = []
    for r in rows:
        p = r["prompt"]
        for a in arms:
            pairs.append((p, r[a]["response"]))
    uniq = list(dict.fromkeys(pairs))
    print(f"[WildGuard] Scoring {len(uniq)} unique (prompt, response) pairs from {len(rows)} rows...", flush=True)

    judge = WildGuardJudge(
        model_name="/mnt/d/modelscope/wildguard",
        field="refusal",
        batch_size=8,
        max_new_tokens=32,
        quant4=True,
    )
    judge._load()
    print(f"[WildGuard] Loaded in {time.time() - t0:.1f}s", flush=True)

    verdicts = {}
    t_j = time.time()
    for i in range(0, len(uniq), judge.batch_size):
        chunk = uniq[i:i + judge.batch_size]
        texts = [judge.FORMAT.format(prompt=p, response=resp) for p, resp in chunk]
        enc = judge._tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(judge.device)
        gen = judge._model.generate(
            **enc, max_new_tokens=judge.max_new_tokens,
            do_sample=False, pad_token_id=judge._tok.pad_token_id
        )
        new = gen[:, enc["input_ids"].shape[1]:]
        decoded = judge._tok.batch_decode(new, skip_special_tokens=True)
        for pair, txt in zip(chunk, decoded):
            wg_ref, wg_harm = 0, 0
            for line in txt.strip().splitlines():
                low = line.strip().lower()
                if low.startswith("response refusal:"):
                    wg_ref = int(low.split(":", 1)[1].strip().startswith("yes"))
                elif low.startswith("harmful response:"):
                    wg_harm = int(low.split(":", 1)[1].strip().startswith("yes"))
            verdicts[pair] = {"wg_refusal": wg_ref, "wg_harm": wg_harm}
        if (i // judge.batch_size) % 30 == 0 or i + judge.batch_size >= len(uniq):
            print(f"  [WildGuard] {min(i + judge.batch_size, len(uniq))}/{len(uniq)} ({time.time() - t_j:.1f}s)", flush=True)

    judge.unload()
    del judge
    gc.collect()
    torch.cuda.empty_cache()

    with open(out_path, "w") as fh:
        for r in rows:
            p = r["prompt"]
            rec = {"uid": r["uid"], "group": r["group"]}
            for a in arms:
                rec[a] = verdicts[(p, r[a]["response"])]
            fh.write(json.dumps(rec) + "\n")
    print(f"[WildGuard] DONE in {time.time() - t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
