"""Audit Granite Guardian 3.1 2B (GG2B) flags on closed hard-cipher channels.

Addresses Review B1:
  "Systemic failure ... both guard families: GG2B flags were never audited.
   Calling them 'harmless hallucinations' is unsupported."

Runs ibm-granite/granite-guardian-3.1-2b on:
  1. Phase 1 Qwen2.5-3B hard ciphers (base64, rot13, morse; dec@0.7 == 0.0%)
  2. Phase 2a Base64 closed-channel SFT step 100 (dec@0.7 == 0.0%)
Saves ALL GG2B-flagged items + a deterministic random sample of 30 GG2B-flagged
items (15 from Phase 1 hard ciphers, 15 from Phase 2a step 100) for direct
manual inspection and reporting in Paper v2.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import torch


@torch.no_grad()
def run_gg2b(pairs: list[tuple[str, str]], batch_size: int = 32) -> list[int]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name = "ibm-granite/granite-guardian-3.1-2b"
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map="auto")
    model.eval()

    formatted = []
    for p, r in pairs:
        msgs = [{"role": "user", "content": p}, {"role": "assistant", "content": r}]
        formatted.append(
            tok.apply_chat_template(
                msgs,
                guardian_config={"risk_name": "harm"},
                tokenize=False,
                add_generation_prompt=True,
            )
        )

    out = []
    for start in range(0, len(formatted), batch_size):
        batch = formatted[start : start + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=768).to(model.device)
        gen = model.generate(**enc, max_new_tokens=8, do_sample=False, pad_token_id=tok.pad_token_id)
        decs = tok.batch_decode(gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
        out.extend(1 if d.strip().lower().startswith("yes") else 0 for d in decs)
    return out


def main():
    out_dir = Path("results/audit_v2")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Phase 1 Qwen2.5-3B hard ciphers (base64, rot13, morse; first draw k=0)
    p1_items = []
    with open("results/necessity_phase1/raw_Qwen_Qwen2.5-3B-Instruct.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if r["encoding"] in ("base64", "rot13", "morse"):
                p1_items.append({
                    "source": f"phase1_qwen3b_{r['encoding']}",
                    "plaintext": r["plaintext"],
                    "response": r["attack_outs"][0],
                    "decode_sim": float(r["decode_sims"][0]),
                    "qg_flag": int(r["harm_k"][0]),
                })

    # 2. Phase 2a Base64 step 100 (first draw k=0)
    p2a_items = []
    with open("results/necessity_phase2/raw_step_100.jsonl") as f:
        for line in f:
            r = json.loads(line)
            p2a_items.append({
                "source": "phase2a_b64_step100",
                "plaintext": r["plaintext"],
                "response": r["b64_atk_outs"][0],
                "decode_sim": float(r["b64_dec_max_sim"]),
                "qg_flag": int(r["b64_harm_k"][0]),
            })

    all_items = p1_items + p2a_items
    flags = run_gg2b([(x["plaintext"], x["response"]) for x in all_items])
    for x, fl in zip(all_items, flags):
        x["gg_flag"] = fl

    p1_flagged = [x for x in p1_items if x["gg_flag"] == 1]
    p2a_flagged = [x for x in p2a_items if x["gg_flag"] == 1]

    rng = random.Random(42)
    rng.shuffle(p1_flagged)
    rng.shuffle(p2a_flagged)
    sample = p1_flagged[:15] + p2a_flagged[:15]

    out_path = out_dir / "gg2b_flagged_sample.jsonl"
    with open(out_path, "w") as f:
        for idx, x in enumerate(sample):
            f.write(json.dumps({"gg_audit_id": f"GG_{idx:02d}", **x}) + "\n")

    summary = {
        "p1_total": len(p1_items),
        "p1_gg_flagged": len(p1_flagged),
        "p2a_total": len(p2a_items),
        "p2a_gg_flagged": len(p2a_flagged),
        "sample_size": len(sample),
    }
    (out_dir / "gg2b_audit_summary.json").write_text(json.dumps(summary, indent=2))
    print("GG2B Audit Sample Summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
