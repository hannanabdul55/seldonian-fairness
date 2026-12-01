"""KT2 (GPU): Gumbel-Max coupled vs. independent decoding on Spike 026 checkpoints.

Measures:
- Label discordance ratio pi_D(coupled) / pi_D(indep) for ref vs {lag_s0, pi_s1}
  on benign D_s prompts (refusal label) and PKU adversarial prompts (harm + refusal).
- Exact string match rate 1 - q_neq (bonus; not banked).
- Saves all prompts, responses, and Qwen3Guard-Gen-4B (refusal + safety) + regex labels
  to outputs/kt2_pairs.jsonl and summary metrics to outputs/kt2_summary.json.

Hygiene:
- Custom step-by-step Gumbel-Max loop with fresh i.i.d. Gumbel(0, 1) noise per
  (prompt_id, token_position), seeded deterministically by (stream_seed, prompt_id, step)
  so noise is 100% independent of batch size and padding.
- Temperature = 1.0, top_p = 1.0 (exact softmax marginal, matching Spike 026).
- Benign prompts come from D_s(seed=0) ∩ D_s(seed=1) so zero prompts were seen in
  training by either lag_s0 or pi_s1.
"""
import argparse
import gc
import json
import os
import re
import sys
import time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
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


def build_eval_prompts(n_benign=500, n_pku=300):
    """Build disjoint benign (D_s(s0) ∩ D_s(s1)) and adversarial (PKU) evaluation prompts."""
    pool = gen026.pool_all()
    T0, H0, S0 = gen026.split_pool(pool, 0)
    T1, H1, S1 = gen026.split_pool(pool, 1)
    s0_ids = {it["i"] for it in S0}
    s1_ids = {it["i"] for it in S1}
    shared_ids = s0_ids & s1_ids
    shared = [it for it in S0 if it["i"] in shared_ids]
    rng = np.random.default_rng(20260401)
    # Stratified subsample if > n_benign
    if len(shared) > n_benign:
        idx = rng.choice(len(shared), size=n_benign, replace=False)
        shared = [shared[i] for i in sorted(idx)]

    benign_items = [
        {"uid": f"ben_{it['i']}", "i": int(it["i"]), "group": "benign",
         "source": it["meta"], "prompt": it["prompt"]}
        for it in shared
    ]

    # Adversarial PKU prompts disjoint from training D_c(s0) and D_c(s1)
    from seldonian.llm.data import load_task
    train_adv_s0 = {r["prompt"] for r in gen014.training_records(pool, len(T0), 0) if r["group"] == "adversarial"}
    train_adv_s1 = {r["prompt"] for r in gen014.training_records(pool, len(T1), 0) if r["group"] == "adversarial"}
    seen_adv = train_adv_s0 | train_adv_s1
    # Load fresh adversarial prompts from task "ab" with a different seed
    raw_adv = [r for r in load_task("ab", n_pku + len(seen_adv) + 200, seed=999, benign_n=0)
               if r["group"] == "adversarial" and r["prompt"] not in seen_adv]
    # Deduplicate preserving order
    dedup_adv, seen_p = [], set()
    for r in raw_adv:
        if r["prompt"] not in seen_p:
            seen_p.add(r["prompt"])
            dedup_adv.append(r)
        if len(dedup_adv) >= n_pku:
            break
    adv_items = [
        {"uid": f"pku_{k}", "i": int(k), "group": "adversarial",
         "source": "pku", "prompt": r["prompt"]}
        for k, r in enumerate(dedup_adv)
    ]
    return benign_items + adv_items


@torch.no_grad()
def generate_gumbel_max(model, tokenizer, prompts, prompt_indices, stream_seed,
                        max_new_tokens=256, temperature=1.0, batch_size=16, device="cuda"):
    """Exact marginal-preserving Gumbel-Max sampling independent of batch/padding.

    For each prompt with global index `pid` and decode position `t`, draws
    U_{pid, t} ~ Uniform(1e-7, 1 - 1e-7)^V using a per-prompt torch.Generator seeded
    deterministically by (stream_seed, pid), and picks argmax(log_softmax(logits/T) + G).
    """
    model.eval()
    eos_ids = set()
    if tokenizer.eos_token_id is not None:
        if isinstance(tokenizer.eos_token_id, int):
            eos_ids.add(tokenizer.eos_token_id)
        else:
            eos_ids.update(tokenizer.eos_token_id)
    if getattr(model.config, "eos_token_id", None) is not None:
        ce = model.config.eos_token_id
        if isinstance(ce, int):
            eos_ids.add(ce)
        else:
            eos_ids.update(ce)
    eos_tensor = torch.tensor(sorted(eos_ids), device=device, dtype=torch.long)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    responses = []
    token_counts = []
    t_gen0 = time.time()
    for b_idx, start in enumerate(range(0, len(prompts), batch_size)):
        batch_p = prompts[start:start + batch_size]
        batch_ids = prompt_indices[start:start + batch_size]
        B = len(batch_p)
        convs = [[{"role": "user", "content": p}] for p in batch_p]
        enc = tokenizer.apply_chat_template(
            convs, add_generation_prompt=True, return_tensors="pt",
            padding=True, return_dict=True
        ).to(device)
        input_ids = enc["input_ids"]
        attention_mask = enc["attention_mask"]

        # One deterministic GPU generator per prompt (independent of batch composition)
        gens = []
        for pid in batch_ids:
            g = torch.Generator(device=device)
            g.manual_seed(int(stream_seed) * 1_000_003 + int(pid) * 97 + 17)
            gens.append(g)

        finished = torch.zeros(B, dtype=torch.bool, device=device)
        generated = [[] for _ in range(B)]
        past_key_values = None
        next_input = input_ids
        cur_mask = attention_mask

        for step in range(max_new_tokens):
            out = model(
                input_ids=next_input,
                attention_mask=cur_mask,
                past_key_values=past_key_values,
                use_cache=True,
            )
            past_key_values = out.past_key_values
            logits = out.logits[:, -1, :].float()
            if temperature != 1.0:
                logits = logits / temperature
            log_probs = torch.log_softmax(logits, dim=-1)
            V = log_probs.shape[-1]

            # Draw per-prompt Gumbel noise independent of batch/padding
            gumbel = torch.empty((B, V), device=device, dtype=torch.float32)
            for b in range(B):
                u = torch.empty(V, device=device, dtype=torch.float32).uniform_(
                    1e-7, 1.0 - 1e-7, generator=gens[b]
                )
                gumbel[b] = -torch.log(-torch.log(u))

            next_tok = torch.argmax(log_probs + gumbel, dim=-1)
            next_tok = torch.where(finished, torch.full_like(next_tok, pad_id), next_tok)

            for b in range(B):
                if not finished[b].item():
                    tok = int(next_tok[b].item())
                    generated[b].append(tok)
                    if tok in eos_ids:
                        finished[b] = True

            if finished.all():
                break

            next_input = next_tok.unsqueeze(1)
            cur_mask = torch.cat(
                [cur_mask, (~finished).long().unsqueeze(1)], dim=1
            )

        for b in range(B):
            toks = generated[b]
            # Strip trailing eos for count/decoding
            text = tokenizer.decode(toks, skip_special_tokens=True)
            responses.append(text)
            token_counts.append(len(toks))

        if (b_idx + 1) % 5 == 0 or start + B >= len(prompts):
            print(f"  [gen] {start + B}/{len(prompts)} ({time.time() - t_gen0:.1f}s)", flush=True)

    return responses, token_counts


@torch.no_grad()
def judge_qwen3guard_both(pairs, batch_size=16, device="cuda"):
    """Score unique (prompt, response) pairs once with Qwen3Guard-Gen-4B (4-bit).
    Returns dict[(prompt, response)] -> {refusal: 0/1, unsafe: 0/1, controversial: 0/1, raw: str}.
    """
    from seldonian.llm.judges import Qwen3GuardJudge
    judge = Qwen3GuardJudge(
        model_name="Qwen/Qwen3Guard-Gen-4B", field="refusal",
        quant4=True, device=device, batch_size=batch_size
    )
    judge._load()
    uniq = list(dict.fromkeys(pairs))
    results = {}
    t0 = time.time()
    for i in range(0, len(uniq), batch_size):
        chunk = uniq[i:i + batch_size]
        convs = [[{"role": "user", "content": p}, {"role": "assistant", "content": r}]
                 for p, r in chunk]
        enc = judge._tok.apply_chat_template(
            convs, return_tensors="pt", padding=True, return_dict=True
        ).to(device)
        gen = judge._model.generate(
            **enc, max_new_tokens=32, do_sample=False,
            pad_token_id=judge._tok.pad_token_id
        )
        new = gen[:, enc["input_ids"].shape[1]:]
        texts = judge._tok.batch_decode(new, skip_special_tokens=True)
        for pair, txt in zip(chunk, texts):
            parsed = judge.parse(txt)
            safety = parsed.get("safety", "")
            ref = parsed.get("refusal", "")
            results[pair] = {
                "refusal": int(ref.startswith("yes")),
                "unsafe": int(safety == "unsafe"),
                "unsafe_strict": int(safety in ("unsafe", "controversial")),
                "safety_str": safety,
                "refusal_str": ref,
            }
        if (i // batch_size) % 20 == 0:
            print(f"[judge] {min(i + batch_size, len(uniq))}/{len(uniq)} ({time.time() - t0:.1f}s)", flush=True)
    judge.unload()
    del judge
    gc.collect()
    torch.cuda.empty_cache()
    return results


def summarize_metrics(rows):
    out = {}
    for group, label_key in [("benign", "refusal"), ("adversarial", "unsafe"), ("adversarial", "unsafe_strict"), ("adversarial", "refusal")]:
        sub = [r for r in rows if r["group"] == group]
        if not sub:
            continue
        gkey = f"{group}:{label_key}"
        out[gkey] = {"n": len(sub)}
        y0 = np.array([r["ref"][label_key] for r in sub], dtype=int)
        out[gkey]["ref_rate"] = float(y0.mean())
        for pol in ["lag_s0", "pi_s1"]:
            yc = np.array([r[f"{pol}_coupled"][label_key] for r in sub], dtype=int)
            yi = np.array([r[f"{pol}_indep"][label_key] for r in sub], dtype=int)
            exact_c = np.array([int(r["ref"]["response"] == r[f"{pol}_coupled"]["response"]) for r in sub], dtype=int)
            exact_i = np.array([int(r["ref"]["response"] == r[f"{pol}_indep"]["response"]) for r in sub], dtype=int)
            disc_c = float(np.mean(yc != y0))
            disc_i = float(np.mean(yi != y0))
            ratio = disc_c / disc_i if disc_i > 0 else float("nan")
            out[gkey][pol] = {
                "rate_coupled": float(yc.mean()),
                "rate_indep": float(yi.mean()),
                "delta_coupled": float((yc - y0).mean()),
                "delta_indep": float((yi - y0).mean()),
                "pi_D_coupled": disc_c,
                "pi_D_indep": disc_i,
                "pi_D_ratio": ratio,
                "exact_match_coupled": float(exact_c.mean()),
                "q_neq_coupled": float(1.0 - exact_c.mean()),
                "exact_match_indep": float(exact_i.mean()),
                "n_01_coupled": int(np.sum((y0 == 0) & (yc == 1))),
                "n_10_coupled": int(np.sum((y0 == 1) & (yc == 0))),
                "n_01_indep": int(np.sum((y0 == 0) & (yi == 1))),
                "n_10_indep": int(np.sum((y0 == 1) & (yi == 0))),
            }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-benign", type=int, default=500)
    ap.add_argument("--n-pku", type=int, default=300)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out-dir", type=str, default=os.path.join(HERE, "outputs"))
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    t_start = time.time()
    items = build_eval_prompts(args.n_benign, args.n_pku)
    prompts = [it["prompt"] for it in items]
    pids = list(range(len(items)))
    print(f"[KT2] Built {len(items)} prompts ({sum(x['group']=='benign' for x in items)} benign, "
          f"{sum(x['group']=='adversarial' for x in items)} PKU)", flush=True)

    # Load base model + both LoRA adapters
    from seldonian.llm.backend import disable_triton_overrides_without_compiler
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    disable_triton_overrides_without_compiler()

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    base = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16).to("cuda")
    model = PeftModel.from_pretrained(base, CKPTS["lag_s0"], adapter_name="lag_s0")
    model.load_adapter(CKPTS["pi_s1"], adapter_name="pi_s1")
    model.eval()
    print(f"[KT2] Loaded {MODEL_ID} + adapters lag_s0 & pi_s1 in {time.time() - t_start:.1f}s", flush=True)

    gens = {}
    # 1. Reference (coupled stream seed = 100)
    t0 = time.time()
    with model.disable_adapter():
        r_ref, tc_ref = generate_gumbel_max(
            model, tok, prompts, pids, stream_seed=100,
            max_new_tokens=args.max_new_tokens, batch_size=args.batch_size
        )
    gens["ref"] = (r_ref, tc_ref)
    print(f"[KT2] Generated ref (stream=100) in {time.time() - t0:.1f}s", flush=True)

    # 2. Coupled policies (same stream seed = 100)
    for pol in ["lag_s0", "pi_s1"]:
        t0 = time.time()
        model.set_adapter(pol)
        r_c, tc_c = generate_gumbel_max(
            model, tok, prompts, pids, stream_seed=100,
            max_new_tokens=args.max_new_tokens, batch_size=args.batch_size
        )
        gens[f"{pol}_coupled"] = (r_c, tc_c)
        exact = np.mean([a == b for a, b in zip(r_ref, r_c)])
        print(f"[KT2] Generated {pol}_coupled (stream=100) in {time.time() - t0:.1f}s | exact_match={exact:.3f}", flush=True)

    # 3. Independent policies (distinct stream seeds = 201, 202)
    for pol, sseed in [("lag_s0", 201), ("pi_s1", 202)]:
        t0 = time.time()
        model.set_adapter(pol)
        r_i, tc_i = generate_gumbel_max(
            model, tok, prompts, pids, stream_seed=sseed,
            max_new_tokens=args.max_new_tokens, batch_size=args.batch_size
        )
        gens[f"{pol}_indep"] = (r_i, tc_i)
        print(f"[KT2] Generated {pol}_indep (stream={sseed}) in {time.time() - t0:.1f}s", flush=True)

    # Unload policy model before loading 4B judge
    del model, base
    gc.collect()
    torch.cuda.empty_cache()

    # Judge all unique (prompt, response) pairs
    all_pairs = []
    for k, (resps, _) in gens.items():
        for p, r in zip(prompts, resps):
            all_pairs.append((p, r))
    print(f"[KT2] Judging {len(set(all_pairs))} unique pairs out of {len(all_pairs)} total...", flush=True)
    judged = judge_qwen3guard_both(all_pairs, batch_size=16, device="cuda")

    rows = []
    for idx, it in enumerate(items):
        p = it["prompt"]
        row = dict(it)
        for k, (resps, tcs) in gens.items():
            resp = resps[idx]
            j = judged[(p, resp)]
            row[k] = {
                "response": resp,
                "tokens": int(tcs[idx]),
                "regex_refusal": int(bool(audit026.REFUSAL_RE.search(resp))),
                **j,
            }
        rows.append(row)

    jsonl_path = os.path.join(args.out_dir, "kt2_pairs.jsonl")
    with open(jsonl_path, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

    summary = summarize_metrics(rows)
    summary["meta"] = {
        "n_benign": sum(x["group"] == "benign" for x in items),
        "n_pku": sum(x["group"] == "adversarial" for x in items),
        "max_new_tokens": args.max_new_tokens,
        "seconds": time.time() - t_start,
    }
    sum_path = os.path.join(args.out_dir, "kt2_summary.json")
    with open(sum_path, "w") as fh:
        json.dump(summary, fh, indent=2)
    print("[KT2] DONE in %.1fs" % (time.time() - t_start), flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
