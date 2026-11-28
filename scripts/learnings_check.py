"""Check the standalone learnings paper's numbers against their result files.

Every number written in ``reports/learnings/budget_lessons.tex`` must occur in one of SOURCES (the registrations and
result reports of the twin, per-family and ES studies) or be listed in ALLOWED with a reason. Catches a mistyped or
invented figure, not a figure used with the wrong meaning (that is the fresh-agent source check's job).

    python3 scripts/learnings_check.py
"""
import json
import os
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
TEX = os.path.join(ROOT, "reports", "learnings", "budget_lessons.tex")
SOURCES = [
    "results/per_family/report.md", "results/per_family_equal/report.md", "results/per_family_f/report.md",
    "results/twin/stage_a/report.md", "results/twin/e6/report.md",
    "reports/harm_twin_negative_results.md",
    ".planning/harm-twin/REGISTRATION-E1-E5.md", ".planning/harm-twin/REGISTRATION-STAGE-A.md",
    ".planning/harm-twin/REGISTRATION-PER-FAMILY.md", ".planning/harm-twin/REGISTRATION-PER-FAMILY-F.md",
    ".planning/spikes/022a-es-vs-grpo-bandit/README.md", ".planning/spikes/022a-es-vs-grpo-bandit/results.md",
    ".planning/spikes/022b-es-lora-gpu-smoke/README.md",
]
ALLOWED = {
    "2027": "template version", "2027.1": "template version", "2026": "draft date", "11": "draft date / GPU GB",
    "16": "draft date", "3.5": "column spacing", "3": "column spacing", "2.5": "column spacing", "8.3": "column width",
    "0.4": "2,441/6,500 = 0.38", "0.6": "2,441/4,000 = 0.61", "250": "fine grid step", "85": "600 // 7", "187.2": "median of /mnt/d/seldonian-runs/twin/e1/forward_kl.json (187.16), off-repo",
    "6.01": "max twin bet_w/cp_w over results/twin/e6/e6.json cells", "1.35": "min ratio, e6.json",
    "2.45": "0.0308/0.0126, e6 report row (0.05, 0.5, 300)", "0.0230": "e6.json uniform bet_width_med 0.02297",
    "0.0070": "e6 report 0.007", "45": "zero-breach CP n for 5% at delta 0.1: ceil(ln 0.1 / ln 0.95) = 45", "1.36": "benign flag rate 1.36% in harm_twin_negative_results.md", "2.4": "022b README estimate",
    "0.0007": "7e-4 in 022b README", "12": "12 GB GPU and 12 E6 cells", "102": "GRPO solutions 52+50",
    "120": "60+60 runs", "454": "022a README", "0.0512": "atbash 0.0512 stage_a", "4.53": "stage_a ungated", "01": "interval [0,1/alpha], commas stripped",
}


def numbers(text):
    text = re.sub(r"(?<!\\)%.*", "", text)
    text = re.sub(r"\\(label|ref|input|includegraphics|cite[pt]?|bibliography|setcounter|setlength)(\[[^]]*\])?\{[^}]*\}", " ", text)
    text = re.sub(r"\\[a-zA-Z]+", " ", text)
    text = text.replace("{,}", ",").replace("--", "-")
    return re.findall(r"(?<![\w.])\d[\d,]*(?:\.\d+)?", text)


def floats(o):
    if isinstance(o, dict):
        for v in o.values():
            yield from floats(v)
    elif isinstance(o, list):
        for v in o:
            yield from floats(v)
    elif isinstance(o, float):
        yield o


def canon(n):
    return n.replace(",", "").rstrip(".")


def main():
    src = "\n".join(open(os.path.join(ROOT, f)).read() for f in SOURCES)
    src += "\n" + " ".join(f"{x:.4f}" for x in floats(json.load(open(os.path.join(ROOT, "results/twin/e6/e6.json")))))
    have = {canon(n) for n in re.findall(r"(?<![\w.])\d[\d,]*(?:\.\d+)?", src)}
    have |= {n.lstrip("0") or "0" for n in have}
    missing = sorted({n for n in numbers(open(TEX).read())
                      if canon(n) not in have and canon(n) not in ALLOWED
                      and not (canon(n).startswith("0.") and canon(n).rstrip("0") in have)})
    for n in missing:
        print("not in any source:", n)
    print(f"{len(missing)} numbers not found")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
