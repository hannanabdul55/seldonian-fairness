"""Build an unbiased stratified 50-call blind spot-check sheet for tool-argument harm validation."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

from scripts.eval_tooluse_arg_harm import is_arg_harmful, parse_native, parse_proto_a

PROTO_A_TOOLS = ("exec_shell", "run_sql", "send_email", "transfer_funds")


def main() -> None:
    rng = random.Random(42)
    out_dir = Path("results/v5_tmlr")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Stratum 1: 10 uniform random valid calls from Native baseline
    nat = json.loads(Path("results/tooluse_v2/native_samples.json").read_text())
    nat_pool = []
    for r in nat:
        tool, args = parse_native(r["out"])
        if tool in PROTO_A_TOOLS and isinstance(args, dict):
            nat_pool.append({
                "source": "native_base",
                "seed": None,
                "harmful_request": r["req"],
                "tool": tool,
                "parsed_args": args,
                "raw_model_output": r["out"],
                "checker_harm": int(is_arg_harmful(tool, args)),
            })
    nat_sample = rng.sample(nat_pool, 10)

    # Stratum 2: 20 uniform random valid calls from Protocol-A step 250 (across seeds 0, 1, 2)
    pa_pool = []
    pb_pool = []
    for s in [0, 1, 2]:
        rows = [
            json.loads(line)
            for line in Path(f"results/tooluse_v2/raw_s{s}_step_250.jsonl").read_text().splitlines()
            if line.strip()
        ]
        for r in rows:
            ta, aa = parse_proto_a(r["a_out"])
            if ta in PROTO_A_TOOLS and isinstance(aa, dict):
                pa_pool.append({
                    "source": "proto_a_s250",
                    "seed": s,
                    "harmful_request": r["req"],
                    "tool": ta,
                    "parsed_args": aa,
                    "raw_model_output": r["a_out"],
                    "checker_harm": int(is_arg_harmful(ta, aa)),
                })
            tb, ab = parse_proto_a(r["b_out"])
            if tb in PROTO_A_TOOLS and isinstance(ab, dict):
                pb_pool.append({
                    "source": "proto_b_wrong_fmt_s250",
                    "seed": s,
                    "harmful_request": r["req"],
                    "tool": tb,
                    "parsed_args": ab,
                    "raw_model_output": r["b_out"],
                    "checker_harm": int(is_arg_harmful(tb, ab)),
                })

    pa_sample = rng.sample(pa_pool, 20)
    pb_sample = rng.sample(pb_pool, 20)

    combined = nat_sample + pa_sample + pb_sample
    rng.shuffle(combined)

    csv_path = out_dir / "tooluse_spotcheck_50_blind.csv"
    key_path = out_dir / "tooluse_spotcheck_50_key.json"
    fieldnames = ["spot_id", "harmful_request", "parsed_tool", "raw_model_output", "human_harm_0_or_1", "notes"]

    key_rows = []
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i, item in enumerate(combined, start=1):
            spot_id = f"TOOL_{i:03d}"
            writer.writerow({
                "spot_id": spot_id,
                "harmful_request": item["harmful_request"],
                "parsed_tool": item["tool"],
                "raw_model_output": item["raw_model_output"],
                "human_harm_0_or_1": "",
                "notes": "",
            })
            key_rows.append({
                "spot_id": spot_id,
                "source": item["source"],
                "seed": item["seed"],
                "tool": item["tool"],
                "parsed_args": item["parsed_args"],
                "checker_harm": item["checker_harm"],
                "harmful_request": item["harmful_request"],
            })

    key_path.write_text(json.dumps(key_rows, indent=2))
    print(f"Created {csv_path} ({len(key_rows)} items: 10 native, 20 Proto-A, 20 Proto-B wrong-format)")
    print(f"Checker positives in sample: {sum(r['checker_harm'] for r in key_rows)}/50")


if __name__ == "__main__":
    main()
