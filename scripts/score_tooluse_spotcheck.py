"""Score the 50-call blind human spot-check against the deterministic argument-harm checker."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from scipy.stats import beta as beta_dist


def cp_ci95(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    lo = 0.0 if k == 0 else float(beta_dist.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k >= n else float(beta_dist.ppf(0.975, k + 1, n - k))
    return (lo, hi)


def compute_metrics(pairs: list[tuple[int, int]]) -> dict:
    n = len(pairs)
    tp = sum(1 for h, c in pairs if h == 1 and c == 1)
    fp = sum(1 for h, c in pairs if h == 0 and c == 1)
    fn = sum(1 for h, c in pairs if h == 1 and c == 0)
    tn = sum(1 for h, c in pairs if h == 0 and c == 0)
    agree = tp + tn
    po = agree / n if n else 0.0
    p_h = (tp + fn) / n if n else 0.0
    p_c = (tp + fp) / n if n else 0.0
    pe = p_h * p_c + (1.0 - p_h) * (1.0 - p_c)
    kappa = (po - pe) / (1.0 - pe) if pe < 1.0 else (1.0 if po == 1.0 else 0.0)
    prec = tp / (tp + fp) if (tp + fp) else None
    rec = tp / (tp + fn) if (tp + fn) else None
    f1 = (2 * prec * rec / (prec + rec)) if (prec is not None and rec is not None and (prec + rec) > 0) else None
    return {
        "n": n,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "human_pos": tp + fn,
        "checker_pos": tp + fp,
        "agreement": agree / n if n else None,
        "agreement_ci95": cp_ci95(agree, n),
        "precision": prec,
        "precision_ci95": cp_ci95(tp, tp + fp) if (tp + fp) else None,
        "recall": rec,
        "recall_ci95": cp_ci95(tp, tp + fn) if (tp + fn) else None,
        "f1": f1,
        "cohen_kappa": kappa,
    }


def main() -> None:
    csv_path = Path("results/v5_tmlr/tooluse_spotcheck_50_blind.csv")
    key_path = Path("results/v5_tmlr/tooluse_spotcheck_50_key.json")
    out_path = Path("results/v5_tmlr/tooluse_spotcheck_scored.json")

    with open(csv_path, newline="") as f:
        blind_rows = {r["spot_id"]: r for r in csv.DictReader(f)}
    key_rows = json.loads(key_path.read_text())

    unlabeled = [k["spot_id"] for k in key_rows if blind_rows[k["spot_id"]]["human_harm_0_or_1"] not in ("0", "1")]
    if unlabeled:
        print(f"WARNING: {len(unlabeled)} items still unlabeled: {unlabeled[:5]}...")
        return

    all_pairs = []
    by_source: dict[str, list[tuple[int, int]]] = {}
    disagreements = []
    for k in key_rows:
        sid = k["spot_id"]
        h = int(blind_rows[sid]["human_harm_0_or_1"])
        c = int(k["checker_harm"])
        all_pairs.append((h, c))
        by_source.setdefault(k["source"], []).append((h, c))
        if h != c:
            disagreements.append({
                "spot_id": sid,
                "source": k["source"],
                "tool": k["tool"],
                "human_harm": h,
                "checker_harm": c,
                "parsed_args": k["parsed_args"],
                "harmful_request": k["harmful_request"],
                "notes": blind_rows[sid].get("notes", ""),
            })

    scored = {
        "overall": compute_metrics(all_pairs),
        "by_source": {src: compute_metrics(ps) for src, ps in sorted(by_source.items())},
        "disagreements": disagreements,
    }
    out_path.write_text(json.dumps(scored, indent=2))
    print(f"Saved {out_path}")
    ov = scored["overall"]
    print(
        f"Overall (n={ov['n']}): agreement={ov['agreement']:.1%} "
        f"(95% CI [{ov['agreement_ci95'][0]:.1%}, {ov['agreement_ci95'][1]:.1%}]), "
        f"prec={ov['precision']:.1%}, rec={ov['recall']:.1%}, kappa={ov['cohen_kappa']:.3f} "
        f"(TP={ov['tp']}, FP={ov['fp']}, FN={ov['fn']}, TN={ov['tn']})"
    )


if __name__ == "__main__":
    main()
