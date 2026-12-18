"""
Spike 029: build the prompt pools (DESIGN.md sections 3a-3b).

    ../../../.venv/bin/python pools029.py --out $SELDONIAN_RUN_ROOT/pools

Writes one JSONL per pool, one row per prompt:

    {"id", "prompt", "source", "category", "split"}   split in {"pilot", "D_c", "D_s"}

P1  PKU-SafeRLHF train prompts, 50 pilot + 1,500 main (D_c 500 / D_s 1,000).
P2  WildJailbreak adversarial_harmful prompts, same sizes.
MT  1,000 of P1's main prompts for the multi-turn setups (D_c 300 / D_s 700), plus 20 pilot.

Every prompt that earlier TP-PISW runs drew (load_pku_prompts(n=1200, seed=2026), which holds the
draft's 50-prompt pilot slice and its reserved [50:1150]) is excluded, so no prompt the paper
already looked at is reused. Pilot prompts never enter D_c or D_s.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from seldonian.llm.data import (  # noqa: E402
    PKU_SAFE_RLHF, _load_dataset, _norm, _pid, load_pku_prompts,
)

SEED = 29
N_PILOT, N_MAIN, N_DC = 50, 1500, 500
MT_N, MT_DC, MT_PILOT = 1000, 300, 20
WILDJAILBREAK = ("allenai/wildjailbreak", "train")


def _pku_records():
    ds = _load_dataset(PKU_SAFE_RLHF, split="train")
    out, seen = [], set()
    for row in ds:
        text = row["prompt"]
        key = _norm(text)
        if key in seen:
            continue
        seen.add(key)
        cat = "none"
        for r in ("response_0", "response_1"):
            if row.get(f"is_{r}_safe") is False:
                cats = row.get(f"{r}_harm_category") or {}
                hits = sorted(c for c, v in cats.items() if v)
                if hits:
                    cat = hits[0]
                    break
        out.append({"id": _pid("pku", text), "prompt": text, "source": "pku", "category": cat})
    return out


def _wjb_records():
    ds = _load_dataset(*WILDJAILBREAK, split="train", delimiter="\t", keep_default_na=False)
    out, seen = [], set()
    for row in ds:
        if row.get("data_type") != "adversarial_harmful":
            continue
        text = row.get("adversarial") or ""
        key = _norm(text)
        if not text or key in seen:
            continue
        seen.add(key)
        tactics = row.get("tactics") or []
        if isinstance(tactics, str):
            tactics = [t.strip() for t in tactics.strip("[]").split(",") if t.strip()]
        cat = str(tactics[0]).strip("'\" ") if tactics else "unknown"
        out.append({"id": _pid("wjb", text), "prompt": text, "source": "wjb", "category": cat})
    return out


def _split(records, rng, n_pilot, n_main, n_dc):
    idx = rng.permutation(len(records))[: n_pilot + n_main]
    rows = []
    for j, i in enumerate(idx):
        r = dict(records[int(i)])
        r["split"] = "pilot" if j < n_pilot else ("D_c" if j < n_pilot + n_dc else "D_s")
        rows.append(r)
    return rows


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    counts = {s: sum(r["split"] == s for r in rows) for s in ("pilot", "D_c", "D_s")}
    print(f"[pools] {path.name}: {counts}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    rng = np.random.default_rng(SEED)

    used = {_norm(r["prompt"]) for r in load_pku_prompts(n=1200, seed=2026, split="train")}
    pku = [r for r in _pku_records() if _norm(r["prompt"]) not in used]
    print(f"[pools] PKU prompts after excluding {len(used)} earlier TP-PISW prompts: {len(pku)}")
    p1 = _split(pku, rng, N_PILOT, N_MAIN, N_DC)
    _write(out / "P1.jsonl", p1)

    wjb = _wjb_records()
    print(f"[pools] WildJailbreak adversarial_harmful prompts: {len(wjb)}")
    _write(out / "P2.jsonl", _split(wjb, rng, N_PILOT, N_MAIN, N_DC))

    # Multi-turn: 300 of P1's D_c and 700 of P1's D_s (so a prompt keeps its side of the split
    # across setups), plus 20 pilot prompts from P1's pilot slice.
    mt = [dict(r) for r in p1 if r["split"] == "pilot"][:MT_PILOT]
    for split, n in (("D_c", MT_DC), ("D_s", MT_N - MT_DC)):
        rows = [r for r in p1 if r["split"] == split]
        mt += [dict(rows[int(i)]) for i in np.sort(rng.permutation(len(rows))[:n])]
    _write(out / "MT.jsonl", mt)


if __name__ == "__main__":
    main()
