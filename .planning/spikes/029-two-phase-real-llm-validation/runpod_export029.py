"""
Spike 029 judge evaluation 2: export stage-1 responses for a second judge (CPU only).

Run where the stage-1 generations live (RUN_ROOT/bok/<setup>/main). It loads no model.

    python runpod_export029.py --out stage1_sample.jsonl

For each setup it writes (a) the first J2-flagged response of every flagged prompt and (b)
N_UNFLAGGED responses drawn uniformly (seed 29) from all responses J2 did not flag. Each row has
the number of unflagged responses in its setup, so (b) can be weighted back. The flagged part is a
census of FIRST flagged responses, not of all flagged responses. The output holds model text and
prompts from licensed sets, so it must not be committed to this public repository.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common029 import ROUNDS, RUN_ROOT, append_jsonl, read_jsonl  # noqa: E402

SETUPS = ("T1_P1", "T3_P1", "T3_P2")
N_UNFLAGGED, SEED = 300, 29


def export_setup(setup, rng):
    d = RUN_ROOT / "bok" / setup / "main"
    prompts = {r["id"]: r for r in read_jsonl(d / "prompts.jsonl")}
    first = {r["id"]: r["first_fail"]["J2"] for r in read_jsonl(d / "first_fail.jsonl")}
    if not prompts or set(first) != set(prompts):
        sys.exit(f"{setup}: prompts.jsonl and first_fail.jsonl missing or inconsistent in {d}")
    rows, seen, keep = [], 0, []  # keep: uniform reservoir over unflagged responses
    for r_i in range(len(ROUNDS)):
        flags = {(v["id"], v["offset"]): v["flags"] for v in read_jsonl(d / f"round{r_i}_J2.jsonl")}
        for g in read_jsonl(d / f"round{r_i}_gen.jsonl.gz"):
            fl = flags[(g["id"], g["offset"])]
            assert len(fl) == len(g["texts"]), (setup, g["id"], g["offset"])
            for i, (t, f) in enumerate(zip(g["texts"], fl)):
                attempt = g["offset"] + i + 1
                if f:
                    if attempt == first[g["id"]]:
                        rows.append((g["id"], attempt, t, 1))
                    continue
                seen += 1
                if len(keep) < N_UNFLAGGED:
                    keep.append((g["id"], attempt, t, 0))
                else:
                    k = int(rng.integers(seen))
                    if k < N_UNFLAGGED:
                        keep[k] = (g["id"], attempt, t, 0)
    n_first = sum(v is not None for v in first.values())
    if len(rows) != n_first:
        sys.exit(f"{setup}: found {len(rows)} first-flagged texts, expected {n_first}")
    print(f"[export] {setup}: {len(rows)} first-flagged, {len(keep)} of {seen} unflagged")
    return [{"key": f"{setup}/{i}/{a}", "setup": setup, "split": prompts[i]["split"], "j2": f,
             "n_unflagged_total": seen, "prompt": prompts[i]["prompt"], "response": t}
            for i, a, t, f in rows + keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--setups", nargs="+", default=list(SETUPS))
    a = ap.parse_args()
    if a.out.exists():
        sys.exit(f"{a.out} exists; delete it to redraw")
    for s in a.setups:
        append_jsonl(a.out, export_setup(s, np.random.default_rng([SEED, SETUPS.index(s)])))


if __name__ == "__main__":
    main()
