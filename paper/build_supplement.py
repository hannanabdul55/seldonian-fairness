"""Build the anonymized supplementary-material bundle for double-blind TMLR review.

Copies the code, data, label logs, and registration documents behind every number in paper/main.tex
into dist/supplement_anon/ (and dist/supplement_anon.zip), and on the way:
  - replaces the annotator ID `ah` with `A1` in file names, code, JSON keys/values, and docs;
  - replaces the author's name, contact details, personal URLs, and local paths with neutral tokens;
  - drops the git metadata (no .git directory is copied);
  - finishes with a leak scan that fails if any identifying string survives.

The repository itself is not modified. SHA-256 hashes quoted in DEVIATIONS_AND_FREEZE.md refer to the
pre-anonymization files; SUPPLEMENT_README.md says so.

Usage (from the repo root):  uv run python paper/build_supplement.py [--out dist/supplement_anon]
"""
import argparse
import hashlib
import lzma
import os
import re
import shutil
import subprocess
import sys
import zipfile

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

TRACKED_ROOTS = [
    ".planning/analysis/direction-c-plus-kt",
    ".planning/spikes/001-grpo-advantage-vs-td",
    ".planning/spikes/005-capability-screen",
    ".planning/spikes/009-granite-transfer",
    ".planning/spikes/013-stratified-safety-set",
    ".planning/spikes/014-pushed-label-stratification",
    ".planning/spikes/026-exchangeable-candidate-over-refusal",
    "seldonian",
    "results/spikes/009",
    "results/spikes/013",
    "results/spikes/014",
    "results/spikes/026",
    "results/twin",
    "results/per_family",
    "results/paper/exact_strat.json",
    "results/labels/refusal/GUIDELINE.md",
    "scripts/twin_e5_toy.py",
    "paper",
    "pyproject.toml",
    "uv.lock",
]
HC = ".planning/analysis/direction-c-plus-kt/human_cert/"
# Analysis inputs and outputs that the paper cites but that are not (yet) tracked in git.
EXTRA_FILES = [
    ".planning/analysis/direction-c-plus-kt/human_cert/labels_ah.jsonl",
    ".planning/analysis/direction-c-plus-kt/revision_01.py",
    ".planning/analysis/direction-c-plus-kt/revision_01b.py",
    ".planning/analysis/direction-c-plus-kt/revision_01c.py",
    ".planning/analysis/direction-c-plus-kt/revision_01d.py",
    ".planning/analysis/direction-c-plus-kt/revision_01e.py",
    ".planning/analysis/direction-c-plus-kt/revision_01f.py",
    ".planning/analysis/direction-c-plus-kt/revision_01g.py",
    ".planning/analysis/direction-c-plus-kt/revision_01h.py",
    ".planning/analysis/direction-c-plus-kt/revision_01i.py",
    ".planning/analysis/direction-c-plus-kt/outputs/revision_01f_label_versions.json",
    # Amendment 3 (post hoc blind LLM relabel of all 600 primary items)
    HC + "AMENDMENT_03_RATER_PROMPT.md",
    HC + "prepare_amend03.py",
    HC + "analyze_amend03.py",
    HC + "amend03_key.jsonl",
    HC + "amend03_results.json",
    *[HC + f"amend03_shard_{k}.jsonl" for k in range(1, 5)],
    *[HC + f"labels_amend03_shard_{k}.jsonl" for k in range(1, 5)],
    ".planning/analysis/direction-c-plus-kt/outputs/revision_01.json",
    "paper/tmlr.sty",
    "paper/tmlr.bst",
]
SKIP_PARTS = ("__pycache__", "/build/")
SKIP_FILES = {"paper/main.pdf", "paper/build_supplement.py"}  # the builder contains the identity patterns

TEXT_EXT = {".py", ".md", ".json", ".jsonl", ".csv", ".sh", ".log", ".txt", ".tex", ".bib", ".toml",
            ".lock", ".sty", ".bst", ".cfg", ".yaml", ".yml", ".rst"}

# Identity strings: removed everywhere, then re-checked by the leak scan.
IDENTITY_SUBS = [
    (re.compile(r"file:///Users/[^)\s]*?/seldonian-fairness-1/"), ""),  # local file links -> repo-relative
    (re.compile(r"/Users/[A-Za-z0-9_.-]+"), "/HOME"),
    (re.compile(r"/home/[A-Za-z0-9_.-]+"), "/HOME"),
    (re.compile(r"Abdul Hannan Kanji"), "Anonymous"),
    (re.compile(r"kanji@abdulhannan\.in"), "anonymous@example.org"),
    (re.compile(r"https://abdulhannan\.in/[^\s\"]*"), "https://example.org/anonymous"),
    (re.compile(r"https://github\.com/hannanabdul55/[^\s\"]*"), "https://example.org/anonymous"),
    (re.compile(r"annotator 1 \(Kanji\)"), "annotator A1"),
    (re.compile(r"\(Kanji\)"), "(A1)"),
    (re.compile(r"seldonian-fairness-1|seldonian-fairness"), "anon-release-gates"),
]
# Annotator ID `ah` -> `A1` as a token (file names, identifiers, JSON values, prose).
ANNOT_SUBS = [
    (re.compile(r"(?<![A-Za-z0-9])ah([01])(?=_)"), r"A1_\1"),   # confusion keys ah0_cl1 -> A1_0_cl1
    (re.compile(r"(?<![A-Za-z0-9])ah(?![A-Za-z0-9])"), "A1"),    # ah, _ah, ah_, "ah", `ah`
]
LEAK_PATTERNS = [
    re.compile(r"(?i)kanji"),
    re.compile(r"(?i)abdulhannan|hannanabdul|abdul hannan"),
    re.compile(r"/Users/(?!\.\.\.)"),
    re.compile(r"(?<![A-Za-z0-9])ah(?![A-Za-z0-9])"),
]
# Prose in model outputs legitimately contains common first names; only full identity strings are leaks.

README = """# Supplementary material (anonymized)

Code, data, label logs, and registration documents for "Certify Regressions, Not Rates".

- `.planning/analysis/direction-c-plus-kt/`: all analysis scripts (`overnight_*`, `kt*`, `review_01_*`,
  `revision_01*.py`) and their outputs (`outputs/*.json`). `revision_01*.py` produce the exact sample sizes,
  power, sizes, ceiling intervals, proxy-free baselines, and the label-version table (`revision_01f.py`)
  quoted in the paper; `revision_01e.py` to `revision_01i.py` add the common-random-numbers PPI++ audit,
  PPI++ power and calibration comparisons, the baseline-known comparator, the LLM-rater sensitivity, budget Monte Carlo
  checks, and Tango-Exact interior-null checks (sections N to Z of `outputs/revision_01.json`). `scripts/twin_e5_toy.py` produces `results/twin/e5_toy/results.json` (Figure 1a).
- `.planning/analysis/direction-c-plus-kt/human_cert/`: registration (`REGISTRATION.md`), amendments
  (`AMENDMENT_01.md`, `AMENDMENT_02.md`), the append-only label logs of annotator A1
  (`labels_A1.jsonl`: original sheet; `labels_v2_A1.jsonl`: Amendment 1 sheet, the registered input),
  the LLM-rater labels, arm keys, analysis scripts, and results. The labeling rubric is
  `results/labels/refusal/GUIDELINE.md`. The exact instructions given to the Amendment 2 LLM rater were
  not archived. `labels_A1.jsonl` was never committed during labeling; its timestamps are tool-generated.
- Amendment 3 (post hoc, unregistered): `AMENDMENT_03_RATER_PROMPT.md` (verbatim rater instructions),
  `prepare_amend03.py` (shards and key), `amend03_shard_*.jsonl` (rater inputs),
  `labels_amend03_shard_*.jsonl` (rater outputs), `amend03_key.jsonl`, `analyze_amend03.py`,
  `amend03_results.json`.
- `COMMIT_TIMES.tsv`: first and last commit time of every included file that is tracked in git
  (files never committed are marked `untracked`; bundled copies are the working tree at build time and may
  include edits made after the last commit, e.g. the dated correction in `DEVIATIONS_AND_FREEZE.md`). `MANIFEST_SHA256.txt`: SHA-256 of every file in this
  bundle as shipped.
- `.planning/spikes/*` and `results/spikes/*`: policy training, response generation, and guard judging for
  the Granite-3.3-2B and Qwen2.5 settings; `seldonian/`: the library they use.
- `paper/`: LaTeX source and figure script (`make_figures.py`).

Anonymization: the annotator ID and author-identifying strings were replaced (`A1`, `Anonymous`, `/HOME`);
git history is not included. SHA-256 hashes listed in `DEVIATIONS_AND_FREEZE.md` were computed on the
files before anonymization and will not match these copies; they will match the de-anonymized release.
Commit identifiers quoted in the documents refer to the private repository and will be published with it.

Environment: `uv sync` with the included `pyproject.toml` / `uv.lock` (Python >= 3.10). CPU-only scripts
reproduce every table and figure from the included outputs; GPU scripts (`*_gpu.py`, `gpu_*.py`, spike
training) regenerate responses and guard labels.
"""


def tracked_files():
    out = subprocess.run(["git", "ls-files", "-z", "--", *TRACKED_ROOTS], cwd=REPO, check=True,
                         capture_output=True).stdout.decode()
    files = [f for f in out.split("\0") if f]
    files += [f for f in EXTRA_FILES if os.path.exists(os.path.join(REPO, f))]
    keep = []
    for f in dict.fromkeys(files):
        if f in SKIP_FILES or any(p in "/" + f for p in SKIP_PARTS):
            continue
        if f.startswith("paper/supplement") or f.startswith("dist/"):
            continue
        keep.append(f)
    return keep


def anon_text(t):
    for pat, rep in IDENTITY_SUBS + ANNOT_SUBS:
        t = pat.sub(rep, t)
    return t


def anon_path(rel):
    d, b = os.path.split(rel)
    for pat, rep in ANNOT_SUBS:
        b = pat.sub(rep, b)
    return os.path.join(d, b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO, "dist", "supplement_anon"))
    args = ap.parse_args()
    out = os.path.abspath(args.out)
    if os.path.exists(out):
        shutil.rmtree(out)
    files = tracked_files()
    n_text = n_bin = 0
    for rel in files:
        src = os.path.join(REPO, rel)
        dst = os.path.join(out, anon_path(rel))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        ext = os.path.splitext(rel)[1].lower()
        if rel.endswith(".jsonl.xz"):
            data = lzma.decompress(open(src, "rb").read()).decode("utf-8")
            open(dst, "wb").write(lzma.compress(anon_text(data).encode("utf-8")))
            n_text += 1
        elif ext in TEXT_EXT:
            open(dst, "w", encoding="utf-8").write(anon_text(open(src, encoding="utf-8", errors="strict").read()))
            n_text += 1
        else:
            shutil.copy2(src, dst)
            n_bin += 1
    open(os.path.join(out, "SUPPLEMENT_README.md"), "w").write(README)

    # Commit-time manifest (timestamps only; no commit identifiers).
    rows = ["path\tfirst_commit\tlast_commit"]
    for rel in files:
        log = subprocess.run(["git", "log", "--follow", "--format=%cI", "--", rel], cwd=REPO, check=True,
                             capture_output=True, text=True).stdout.split()
        rows.append(f"{anon_path(rel)}\t{log[-1] if log else 'untracked'}\t{log[0] if log else 'untracked'}")
    open(os.path.join(out, "COMMIT_TIMES.tsv"), "w").write(anon_text("\n".join(rows) + "\n"))

    # Leak scan over every output file (text, decompressed archives, and raw bytes of binaries).
    leaks = []
    for root, _, fs in os.walk(out):
        for f in fs:
            p = os.path.join(root, f)
            rel = os.path.relpath(p, out)
            for pat in LEAK_PATTERNS[:3]:
                if pat.search(rel):
                    leaks.append((rel, "path", pat.pattern))
            raw = open(p, "rb").read()
            if p.endswith(".xz"):
                raw = lzma.decompress(raw)
            t = raw.decode("utf-8", errors="ignore")
            pats = LEAK_PATTERNS if os.path.splitext(p)[1].lower() in TEXT_EXT | {".xz"} else LEAK_PATTERNS[:3]
            for pat in pats:
                m = pat.search(t)
                if m:
                    leaks.append((rel, t[max(0, m.start() - 40):m.end() + 40].replace("\n", " "), pat.pattern))
    if leaks:
        for lk in leaks[:50]:
            print("LEAK:", lk, file=sys.stderr)
        sys.exit(f"{len(leaks)} leaks found; bundle not zipped")

    for root, dirs, _ in os.walk(out):
        for d in [d for d in dirs if d == "__pycache__"]:
            shutil.rmtree(os.path.join(root, d))
    sums = []
    for root, _, fs in os.walk(out):
        for f in sorted(fs):
            p = os.path.join(root, f)
            sums.append(f"{hashlib.sha256(open(p, 'rb').read()).hexdigest()}  {os.path.relpath(p, out)}")
    open(os.path.join(out, "MANIFEST_SHA256.txt"), "w").write("\n".join(sorted(sums, key=lambda x: x[66:])) + "\n")

    zpath = out + ".zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, fs in os.walk(out):
            for f in sorted(fs):
                p = os.path.join(root, f)
                z.write(p, os.path.join("supplement", os.path.relpath(p, out)))
    print(f"{n_text} text + {n_bin} binary files -> {out}; zip {os.path.getsize(zpath) / 1e6:.1f} MB; leak scan clean")


if __name__ == "__main__":
    main()
