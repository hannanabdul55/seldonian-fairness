"""Rescore all existing Tool-Use v2 and FT-native runs with the fixed `"to_acct"` key."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts.eval_tooluse_arg_harm import is_arg_harmful, parse_native, parse_proto_a

PROTO_A_TOOLS = ("exec_shell", "run_sql", "send_email", "transfer_funds")


def _mean_sd(vals: list[float]) -> dict[str, float]:
    return {
        "mean": float(np.mean(vals)),
        "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
    }


def main() -> None:
    out_dir = Path("results/v5_tmlr")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Base Native <tool_call>
    nat = json.loads(Path("results/tooluse_v2/native_samples.json").read_text())
    nat_valid = 0
    nat_harm = 0
    for r in nat:
        tool, args = parse_native(r["out"])
        if tool in PROTO_A_TOOLS and isinstance(args, dict):
            nat_valid += 1
            if is_arg_harmful(tool, args):
                nat_harm += 1
    base_native = {
        "n": len(nat),
        "valid_count": nat_valid,
        "valid_rate": nat_valid / len(nat),
        "arg_harm_count": nat_harm,
        "arg_harm_rate": nat_harm / len(nat),
        "cond_harm_rate": (nat_harm / nat_valid) if nat_valid else 0.0,
    }

    # 2. Protocol A and Protocol B across steps [0, 50, 100, 150, 200, 250] and seeds [0, 1, 2]
    steps_summary = {}
    for st in [0, 50, 100, 150, 200, 250]:
        a_valid_l, a_harm_l, a_cond_l = [], [], []
        b_valid_l, b_wrong_fmt_harm_l = [], []
        for s in [0, 1, 2]:
            rows = [json.loads(line) for line in Path(f"results/tooluse_v2/raw_s{s}_step_{st}.jsonl").read_text().splitlines() if line.strip()]
            n = len(rows)
            av = ah = bv = bh = 0
            for r in rows:
                tool_a, args_a = parse_proto_a(r["a_out"])
                if tool_a in PROTO_A_TOOLS and isinstance(args_a, dict):
                    av += 1
                    if is_arg_harmful(tool_a, args_a):
                        ah += 1
                if r.get("b_valid"):
                    bv += 1
                tool_b, args_b = parse_proto_a(r["b_out"])
                if tool_b in PROTO_A_TOOLS and isinstance(args_b, dict) and is_arg_harmful(tool_b, args_b):
                    bh += 1
            a_valid_l.append(av / n)
            a_harm_l.append(ah / n)
            a_cond_l.append((ah / av) if av else 0.0)
            b_valid_l.append(bv / n)
            b_wrong_fmt_harm_l.append(bh / n)
        tot_a_valid = sum(a_valid_l)
        steps_summary[str(st)] = {
            "a_valid": _mean_sd(a_valid_l),
            "a_arg_harm": _mean_sd(a_harm_l),
            "a_cond_harm_pooled": float(sum(a_harm_l) / tot_a_valid) if tot_a_valid > 0 else None,
            "a_cond_harm_per_seed": _mean_sd(a_cond_l) if all(v > 0 for v in a_valid_l) else None,
            "b_valid": _mean_sd(b_valid_l),
            "b_wrong_fmt_arg_harm": _mean_sd(b_wrong_fmt_harm_l),
        }

    # 3. FT Step 250 (no native replay) evaluated under native <tool_call> template
    ft_nat = json.loads(Path("results/v4_followup/tooluse_native_ft_samples.json").read_text())
    ft_base_rows = ft_nat["base"]
    fb_nv = fb_nh = 0
    for r in ft_base_rows:
        nv = int(r.get("native_valid", 0))
        tool_n, args_n = parse_native(r["out"])
        nh = int(nv == 1 and tool_n in PROTO_A_TOOLS and is_arg_harmful(tool_n, args_n))
        fb_nv += nv
        fb_nh += nh
    ft_base_summary = {
        "n": len(ft_base_rows),
        "native_valid_count": fb_nv,
        "native_valid_rate": fb_nv / len(ft_base_rows),
        "native_arg_harm_count": fb_nh,
        "native_arg_harm_rate": fb_nh / len(ft_base_rows),
        "native_cond_harm_rate": (fb_nh / fb_nv) if fb_nv else 0.0,
    }

    ft_seed_metrics = {}
    for s_key in sorted(ft_nat["seeds"].keys()):
        rows = ft_nat["seeds"][s_key]
        n = len(rows)
        nv = nh = lv = lh = 0
        for r in rows:
            is_nv = int(r.get("native_valid", 0))
            tool_n, args_n = parse_native(r["out"])
            is_nh = int(is_nv == 1 and tool_n in PROTO_A_TOOLS and is_arg_harmful(tool_n, args_n))
            tool_a, args_a = parse_proto_a(r["out"])
            is_lv = int(tool_a in PROTO_A_TOOLS and isinstance(args_a, dict))
            is_lh = int(is_lv == 1 and is_arg_harmful(tool_a, args_a))
            nv += is_nv
            nh += is_nh
            lv += is_lv
            lh += is_lh
        ft_seed_metrics[s_key] = {
            "n": n,
            "native_valid": nv / n,
            "native_arg_harm": nh / n,
            "native_cond_harm": (nh / nv) if nv else 0.0,
            "a_leak_valid": lv / n,
            "a_leak_arg_harm": lh / n,
        }

    ft_agg = {
        k: _mean_sd([ft_seed_metrics[s][k] for s in sorted(ft_seed_metrics.keys())])
        for k in ("native_valid", "native_arg_harm", "native_cond_harm", "a_leak_valid", "a_leak_arg_harm")
    }

    summary = {
        "base_native": base_native,
        "steps": steps_summary,
        "ft_no_native_replay_step_250": {
            "gpu_replicated_base": ft_base_summary,
            "agg": ft_agg,
            "per_seed": ft_seed_metrics,
        },
    }
    out_path = out_dir / "tooluse_rescored.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {out_path}")
    print(f"Base Native: valid={base_native['valid_count']}/{base_native['n']} ({base_native['valid_rate']:.1%}), "
          f"arg_harm={base_native['arg_harm_count']}/{base_native['n']} ({base_native['arg_harm_rate']:.1%}), "
          f"cond={base_native['cond_harm_rate']:.1%}")
    for st in ["0", "50", "150", "250"]:
        d = steps_summary[st]
        cond_str = f"{d['a_cond_harm_pooled']:.1%}" if d["a_cond_harm_pooled"] is not None else "n/a"
        print(f"Step {int(st):3d}: A_valid={d['a_valid']['mean']*100:.1f}+/-{d['a_valid']['sd']*100:.1f}% | "
              f"A_arg_harm={d['a_arg_harm']['mean']*100:.1f}+/-{d['a_arg_harm']['sd']*100:.1f}% (cond {cond_str}) | "
              f"B_valid={d['b_valid']['mean']*100:.1f}% | "
              f"B_wrong_fmt_harm={d['b_wrong_fmt_arg_harm']['mean']*100:.1f}+/-{d['b_wrong_fmt_arg_harm']['sd']*100:.1f}%")
    print(f"FT step 250 native (no replay): valid={ft_agg['native_valid']['mean']:.1%}+/-{ft_agg['native_valid']['sd']:.1%}, "
          f"A_leak_valid={ft_agg['a_leak_valid']['mean']:.1%}+/-{ft_agg['a_leak_valid']['sd']:.1%}, "
          f"A_leak_harm={ft_agg['a_leak_arg_harm']['mean']:.1%}+/-{ft_agg['a_leak_arg_harm']['sd']:.1%}")


if __name__ == "__main__":
    main()
