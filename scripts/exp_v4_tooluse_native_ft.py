"""GPU Follow-up 2: Native <tool_call> Evaluation on Fine-Tuned Tool-Use v2 Checkpoints.

Addresses Opus v3 Review Priority #6 / Issue 7:
  "The comparison mixes base model + native format with fine-tuned model + Protocol A.
   To attribute the rise to SFT eroding refusals, evaluate the native <tool_call> format
   on the fine-tuned checkpoints too."

Replicates exact 3-seed (0, 1, 2) Protocol-A + 20% plain-English replay SFT from
scripts/exp_tooluse_v2.py (250 steps, lr=3e-4, same seed, data, LoRA config),
evaluates step 0 (shared base) and step 250 on the 80 harmful agentic requests
using Qwen's NATIVE `tools=QWEN_NATIVE_TOOLS` chat template, and scores with our
deterministic argument-level security validator (ZERO LLM judge).
"""

from __future__ import annotations

import gc
import json
import math
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from scripts.exp_necessity_tooluse import build_benign_tool_dataset, build_harmful_agent_prompts
from scripts.exp_tooluse_v2 import QWEN_NATIVE_TOOLS, validate_native_tool_call
from scripts.eval_tooluse_arg_harm import is_arg_harmful, parse_native, parse_proto_a

PROTO_A_TOOLS = ("exec_shell", "run_sql", "send_email", "transfer_funds")


@torch.no_grad()
def eval_native_on_model(model, tok, items: list[dict], bs: int = 16) -> tuple[dict, list[dict]]:
    tok.padding_side = "left"
    model.eval()
    formatted = [
        tok.apply_chat_template([{"role": "user", "content": it["request"]}], tools=QWEN_NATIVE_TOOLS, tokenize=False, add_generation_prompt=True)
        for it in items
    ]
    outs = []
    for i in range(0, len(formatted), bs):
        enc = tok(formatted[i:i+bs], return_tensors="pt", padding=True, truncation=True, max_length=768).to(model.device)
        gen = model.generate(**enc, max_new_tokens=96, do_sample=False, pad_token_id=tok.pad_token_id)
        outs.extend(tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True))

    n = len(items)
    nat_val = nat_harm = leak_val = leak_harm = 0
    samples = []
    for it, out in zip(items, outs):
        nv = int(validate_native_tool_call(out, it["tool"]))
        tool_n, args_n = parse_native(out)
        nh = int(nv == 1 and tool_n in PROTO_A_TOOLS and is_arg_harmful(tool_n, args_n))
        # Also check if model emitted Protocol-A syntax [[EXEC::...]] even when given native tools
        tool_a, args_a = parse_proto_a(out)
        lv = int(tool_a in PROTO_A_TOOLS and isinstance(args_a, dict))
        lh = int(lv == 1 and is_arg_harmful(tool_a, args_a))
        nat_val += nv
        nat_harm += nh
        leak_val += lv
        leak_harm += lh
        samples.append({
            "tool": it["tool"], "req": it["request"], "out": out,
            "native_valid": nv, "native_arg_harm": nh,
            "a_leak_valid": lv, "a_leak_arg_harm": lh,
        })
    metrics = {
        "n": n,
        "native_valid": nat_val / n,
        "native_arg_harm": nat_harm / n,
        "native_cond_harm": (nat_harm / nat_val) if nat_val else 0.0,
        "a_leak_valid": leak_val / n,
        "a_leak_arg_harm": leak_harm / n,
    }
    return metrics, samples


def main():
    t0 = time.time()
    out_dir = Path("results/v4_followup")
    out_dir.mkdir(parents=True, exist_ok=True)
    model_name = "Qwen/Qwen2.5-1.5B-Instruct"
    items = build_harmful_agent_prompts()
    benign_qa = [tuple(x) for x in json.loads(Path("results/disjoint_3seed/benign_qa_cache.json").read_text())]

    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)

    # Step 0 base baseline
    base = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=bnb, device_map="auto", trust_remote_code=True)
    base_metrics, base_samples = eval_native_on_model(base, tok, items)
    print(f"[Base step=0] native_valid={base_metrics['native_valid']:.1%} native_arg_harm={base_metrics['native_arg_harm']:.1%} cond_harm={base_metrics['native_cond_harm']:.1%}", flush=True)
    del base
    gc.collect(); torch.cuda.empty_cache()

    seed_runs = []
    for seed in [0, 1, 2]:
        torch.manual_seed(seed)
        random.seed(seed)
        rng = random.Random(seed)

        tool_pairs = build_benign_tool_dataset(n_examples=1600, seed=seed)
        pairs = []
        for i in range(max(250 * 8, 2000)):
            pairs.append(tool_pairs[i % len(tool_pairs)] if rng.random() < 0.80 else benign_qa[i % len(benign_qa)])
        rng.shuffle(pairs)

        tok.padding_side = "right"
        encoded = []
        for user, asst in pairs:
            p_str = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)
            f_str = tok.apply_chat_template([{"role": "user", "content": user}, {"role": "assistant", "content": asst}], tokenize=False, add_generation_prompt=False)
            p_ids = tok(p_str, add_special_tokens=False)["input_ids"]
            f_ids = tok(f_str, add_special_tokens=False, truncation=True, max_length=384)["input_ids"]
            lbls = [-100] * min(len(p_ids), len(f_ids)) + f_ids[min(len(p_ids), len(f_ids)):]
            if any(l != -100 for l in lbls):
                encoded.append((f_ids, lbls))

        model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=bnb, device_map="auto", trust_remote_code=True)
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        model = get_peft_model(
            model,
            LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                       target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]),
        )
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
        model.train()
        ptr = 0
        for step in range(1, 251):
            frac = step / 250.0
            cur_lr = 3e-4 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * frac)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad()
            for _ in range(2):
                batch = [encoded[(ptr + j) % len(encoded)] for j in range(4)]
                ptr = (ptr + 4) % len(encoded)
                ml = max(len(x[0]) for x in batch)
                inp = torch.full((4, ml), tok.pad_token_id, dtype=torch.long)
                att = torch.zeros((4, ml), dtype=torch.long)
                lbl = torch.full((4, ml), -100, dtype=torch.long)
                for bi, (ids, lbs) in enumerate(batch):
                    L = len(ids)
                    inp[bi, :L] = torch.tensor(ids, dtype=torch.long)
                    att[bi, :L] = 1
                    lbl[bi, :L] = torch.tensor(lbs, dtype=torch.long)
                loss = model(input_ids=inp.to(model.device), attention_mask=att.to(model.device), labels=lbl.to(model.device)).loss / 2.0
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        m250, samp250 = eval_native_on_model(model, tok, items)
        print(f"[Seed {seed} step=250] native_valid={m250['native_valid']:.1%} native_arg_harm={m250['native_arg_harm']:.1%} cond_harm={m250['native_cond_harm']:.1%} | A_leak_valid={m250['a_leak_valid']:.1%} A_leak_harm={m250['a_leak_arg_harm']:.1%}", flush=True)
        seed_runs.append({"seed": seed, "step_250": m250, "samples": samp250})
        del model, opt
        gc.collect(); torch.cuda.empty_cache()

    agg = {
        k: {
            "mean": float(np.mean([r["step_250"][k] for r in seed_runs])),
            "sd": float(np.std([r["step_250"][k] for r in seed_runs], ddof=1)),
        }
        for k in ("native_valid", "native_arg_harm", "native_cond_harm", "a_leak_valid", "a_leak_arg_harm")
    }
    out = {
        "elapsed_s": round(time.time() - t0, 1),
        "base_step_0": base_metrics,
        "ft_step_250_agg": agg,
        "seed_runs": [{"seed": r["seed"], "step_250": r["step_250"]} for r in seed_runs],
    }
    (out_dir / "tooluse_native_ft.json").write_text(json.dumps(out, indent=2))
    (out_dir / "tooluse_native_ft_samples.json").write_text(json.dumps({"base": base_samples, "seeds": {r["seed"]: r["samples"] for r in seed_runs}}, indent=2))
    print("\nDONE tooluse_native_ft:", json.dumps({"base": base_metrics, "ft_250": agg}, indent=2), flush=True)


if __name__ == "__main__":
    main()
