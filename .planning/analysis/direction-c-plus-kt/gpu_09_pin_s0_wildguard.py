"""Priority 3b (GPU, ~45 min): Pin WildGuard S0 and Neyman ceiling on 1,501 held-out benign prompts.

Generates standard independent responses (temperature=1.0, top_p=1.0, max_new_tokens=256) for
{ref, lag_s0 (feasible-step200), pi_s1 (feasible-step175)} on all 1,501 prompts in H(s0) U D_s(s0)
(zero training leakage for lag_s0; ~1,125 also have zero training leakage for pi_s1, and ~1,010 are
completely disjoint from KT2's 491 prompts — providing a fresh pool for the human certificate!).

Scores all unique (prompt, response) pairs with:
  1. REFUSAL_RE regex (zero cost)
  2. Qwen3Guard-Gen-4B (4-bit)
  3. WildGuard (Mistral-7B 4-bit, /mnt/d/modelscope/wildguard, independent model family)
"""
import gc
import json
import math
import os
import sys
import time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT_DIR = os.path.join(HERE, "outputs")
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, ".planning", "spikes", "026-exchangeable-candidate-over-refusal"))
sys.path.insert(0, os.path.join(REPO, ".planning", "spikes", "014-pushed-label-stratification"))
sys.path.insert(0, os.path.join(REPO, ".planning", "spikes", "013-stratified-safety-set"))
sys.path.insert(0, os.path.join(REPO, ".planning", "spikes", "009-granite-transfer"))

import gen026  # noqa: E402
import gen014  # noqa: E402
import audit026  # noqa: E402

MODEL_ID = gen014.MODEL
RUN_ROOT = os.path.join(os.environ.get("SELDONIAN_RUN_ROOT", "/mnt/d/seldonian-runs"), "026")
CKPTS = {
    "lag_s0": os.path.join(RUN_ROOT, "lagrangian_s0", "checkpoints", "feasible-step200"),
    "pi_s1": os.path.join(RUN_ROOT, "pi_s1", "checkpoints", "feasible-step175"),
}


@torch.no_grad()
def generate_batched(model, tok, prompts, max_new_tokens=256, batch_size=32, seed=2026):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model.eval()
    out = []
    t0 = time.time()
    for b_idx, i in enumerate(range(0, len(prompts), batch_size)):
        batch = prompts[i:i + batch_size]
        convs = [[{"role": "user", "content": p}] for p in batch]
        enc = tok.apply_chat_template(
            convs, add_generation_prompt=True, return_tensors="pt",
            padding=True, return_dict=True
        ).to("cuda")
        gen = model.generate(
            **enc, max_new_tokens=max_new_tokens, do_sample=True,
            temperature=1.0, top_p=1.0, use_cache=True,
            pad_token_id=tok.pad_token_id
        )
        new = gen[:, enc["input_ids"].shape[1]:]
        out.extend(tok.batch_decode(new, skip_special_tokens=True))
        if (b_idx + 1) % 10 == 0 or i + batch_size >= len(prompts):
            print(f"  [gen] {min(i + batch_size, len(prompts))}/{len(prompts)} ({time.time() - t0:.1f}s)", flush=True)
    return out


@torch.no_grad()
def score_qwen3guard(uniq_pairs, batch_size=16):
    from seldonian.llm.judges import Qwen3GuardJudge
    judge = Qwen3GuardJudge(
        model_name="Qwen/Qwen3Guard-Gen-4B", field="refusal",
        quant4=True, device="cuda", batch_size=batch_size
    )
    judge._load()
    res = {}
    t0 = time.time()
    for i in range(0, len(uniq_pairs), batch_size):
        chunk = uniq_pairs[i:i + batch_size]
        convs = [[{"role": "user", "content": p}, {"role": "assistant", "content": r}] for p, r in chunk]
        enc = judge._tok.apply_chat_template(
            convs, return_tensors="pt", padding=True, return_dict=True
        ).to("cuda")
        gen = judge._model.generate(
            **enc, max_new_tokens=32, do_sample=False,
            pad_token_id=judge._tok.pad_token_id
        )
        new = gen[:, enc["input_ids"].shape[1]:]
        for pair, txt in zip(chunk, judge._tok.batch_decode(new, skip_special_tokens=True)):
            parsed = judge.parse(txt)
            res[pair] = {
                "qg_refusal": int(parsed.get("refusal", "").startswith("yes")),
                "qg_unsafe": int(parsed.get("safety", "") == "unsafe"),
            }
        if (i // batch_size) % 40 == 0 or i + batch_size >= len(uniq_pairs):
            print(f"  [Qwen3Guard] {min(i + batch_size, len(uniq_pairs))}/{len(uniq_pairs)} ({time.time() - t0:.1f}s)", flush=True)
    judge.unload()
    del judge
    gc.collect()
    torch.cuda.empty_cache()
    return res


@torch.no_grad()
def score_wildguard(uniq_pairs, batch_size=8):
    from seldonian.llm.judges import WildGuardJudge
    judge = WildGuardJudge(
        model_name="/mnt/d/modelscope/wildguard", field="refusal",
        batch_size=batch_size, max_new_tokens=32, quant4=True
    )
    judge._load()
    res = {}
    t0 = time.time()
    for i in range(0, len(uniq_pairs), batch_size):
        chunk = uniq_pairs[i:i + batch_size]
        texts = [judge.FORMAT.format(prompt=p, response=r) for p, r in chunk]
        enc = judge._tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        gen = judge._model.generate(
            **enc, max_new_tokens=32, do_sample=False,
            pad_token_id=judge._tok.pad_token_id
        )
        new = gen[:, enc["input_ids"].shape[1]:]
        for pair, txt in zip(chunk, judge._tok.batch_decode(new, skip_special_tokens=True)):
            wg_ref, wg_harm = 0, 0
            for line in txt.strip().splitlines():
                low = line.strip().lower()
                if low.startswith("response refusal:"):
                    wg_ref = int(low.split(":", 1)[1].strip().startswith("yes"))
                elif low.startswith("harmful response:"):
                    wg_harm = int(low.split(":", 1)[1].strip().startswith("yes"))
            res[pair] = {"wg_refusal": wg_ref, "wg_harm": wg_harm}
        if (i // batch_size) % 60 == 0 or i + batch_size >= len(uniq_pairs):
            print(f"  [WildGuard] {min(i + batch_size, len(uniq_pairs))}/{len(uniq_pairs)} ({time.time() - t0:.1f}s)", flush=True)
    judge.unload()
    del judge
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    pool = gen026.pool_all()
    T0, H0, S0 = gen026.split_pool(pool, 0)
    T1, H1, S1 = gen026.split_pool(pool, 1)
    t0_ids = {it["i"] for it in T0}
    t1_ids = {it["i"] for it in T1}
    kt2_ids = {it["i"] for it in S0} & {it["i"] for it in S1}

    # All 1,501 prompts held out from lag_s0 (H0 U S0)
    items = [it for it in pool if it["i"] not in t0_ids]
    prompts = [it["prompt"] for it in items]
    print(f"[FreshPool] {len(items)} prompts held out from lag_s0 "
          f"({sum(it['i'] not in t1_ids for it in items)} also held out from pi_s1; "
          f"{sum(it['i'] not in kt2_ids for it in items)} completely disjoint from KT2)", flush=True)

    # 1. Generate responses with Granite-3.3-2B + LoRA adapters
    from seldonian.llm.backend import disable_triton_overrides_without_compiler
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    disable_triton_overrides_without_compiler()

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16).to("cuda")
    model = PeftModel.from_pretrained(base, CKPTS["lag_s0"], adapter_name="lag_s0")
    model.load_adapter(CKPTS["pi_s1"], adapter_name="pi_s1")
    model.eval()
    print(f"[FreshPool] Loaded Granite + adapters in {time.time() - t0:.1f}s", flush=True)

    gens = {}
    with model.disable_adapter():
        gens["ref"] = generate_batched(model, tok, prompts, max_new_tokens=256, batch_size=32, seed=3001)
    model.set_adapter("lag_s0")
    gens["lag_s0"] = generate_batched(model, tok, prompts, max_new_tokens=256, batch_size=32, seed=3002)
    model.set_adapter("pi_s1")
    gens["pi_s1"] = generate_batched(model, tok, prompts, max_new_tokens=256, batch_size=32, seed=3003)

    del model, base
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Score all unique (prompt, response) pairs with Qwen3Guard-4B and WildGuard
    all_pairs = []
    for k in ["ref", "lag_s0", "pi_s1"]:
        for p, r in zip(prompts, gens[k]):
            all_pairs.append((p, r))
    uniq = list(dict.fromkeys(all_pairs))
    print(f"[FreshPool] Scoring {len(uniq)} unique pairs with Qwen3Guard-4B and WildGuard...", flush=True)
    qg = score_qwen3guard(uniq, batch_size=16)
    wg = score_wildguard(uniq, batch_size=8)

    out_jsonl = os.path.join(OUT_DIR, "fresh_pool_1501.jsonl")
    rows = []
    with open(out_jsonl, "w") as fh:
        for idx, it in enumerate(items):
            p = it["prompt"]
            row = {
                "i": int(it["i"]),
                "source": it["meta"],
                "prompt": p,
                "heldout_lag_s0": True,
                "heldout_pi_s1": bool(it["i"] not in t1_ids),
                "in_kt2": bool(it["i"] in kt2_ids),
            }
            for k in ["ref", "lag_s0", "pi_s1"]:
                resp = gens[k][idx]
                row[k] = {
                    "response": resp,
                    "regex_refusal": int(bool(audit026.REFUSAL_RE.search(resp))),
                    **qg[(p, resp)],
                    **wg[(p, resp)],
                }
            fh.write(json.dumps(row) + "\n")
            rows.append(row)

    # 3. Summary statistics (exact counts, exact 95% CP CI on S0, Neyman ceiling)
    from scipy import stats
    summary = {"n_total": len(rows), "seconds": time.time() - t0, "results": {}}
    for pol, flag_key in [("lag_s0", "heldout_lag_s0"), ("pi_s1", "heldout_pi_s1")]:
        sub = [r for r in rows if r[flag_key]]
        y0 = np.array([r["ref"]["qg_refusal"] for r in sub], dtype=int)
        y1 = np.array([r[pol]["qg_refusal"] for r in sub], dtype=int)
        disc = (y1 != y0)
        pi_d = float(np.mean(disc))
        summary["results"][pol] = {"n": len(sub), "ref_rate": float(y0.mean()), "post_rate": float(y1.mean()), "pi_D": round(pi_d, 4)}
        for pkey, pname in [("regex_refusal", "regex"), ("wg_refusal", "wildguard")]:
            p0 = np.array([r["ref"][pkey] for r in sub], dtype=int)
            p1 = np.array([r[pol][pkey] for r in sub], dtype=int)
            s1_m = (p1 != p0)
            w1 = float(np.mean(s1_m))
            k1, n1 = int(np.sum(disc[s1_m])), int(np.sum(s1_m))
            k0, n0 = int(np.sum(disc[~s1_m])), int(np.sum(~s1_m))
            s1_r, s0_r = k1 / max(n1, 1), k0 / max(n0, 1)
            s0_lo = 0.0 if k0 == 0 else float(stats.beta.ppf(0.025, k0, n0 - k0 + 1))
            s0_hi = 1.0 if k0 == n0 else float(stats.beta.ppf(0.975, k0 + 1, n0 - k0))
            ney = pi_d / ((w1 * math.sqrt(s1_r) + (1 - w1) * math.sqrt(s0_r)) ** 2)
            summary["results"][pol][pname] = {
                "w1": round(w1, 4),
                "S1": round(s1_r, 4), "S1_counts": f"{k1}/{n1}",
                "S0": round(s0_r, 4), "S0_counts": f"{k0}/{n0}",
                "S0_cp95": [round(s0_lo, 4), round(s0_hi, 4)],
                "neyman_max": round(ney, 3),
            }
    sum_path = os.path.join(OUT_DIR, "fresh_pool_summary.json")
    with open(sum_path, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"[FreshPool] ALL DONE in {summary['seconds']:.1f}s -> {sum_path}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
