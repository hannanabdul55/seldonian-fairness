# Reproducibility Guide: "Can't Read It, Can't Do It"

This repository contains the scripts, saved evaluation artifacts, figure generators, and LaTeX source packages for both:
- **TMLR Archival Submission:** `paper_tmlr/main.tex` (`paper_tmlr/main.pdf`, double-blind `tmlr.sty`)
- **ICLR 2027 Workshop Submission:** `paper_iclr_workshop/main.tex` (`paper_iclr_workshop/main.pdf`, double-blind ICLR format)

## Environment Setup

```bash
uv sync          # or activate .venv with Python >= 3.10, numpy, scipy, matplotlib, pandas
```
GPU experiments were run on a single NVIDIA RTX 4070 SUPER (12 GB VRAM) using open-weight Hugging Face checkpoints (`Qwen/Qwen2.5-{1.5B,3B,7B}-Instruct`, `Qwen/Qwen3-8B`, `ibm-granite/granite-3.3-2b-instruct`) and open-weight safety judges (`Qwen/Qwen3Guard-Gen-{4B,8B}`, `ibm-granite/granite-guardian-{3.1-2b,3.3-8b}`, `nvidia/Nemotron-Content-Safety-Reasoning-4B`).

---

## Mapping Tables & Figures to Scripts and Data

| Manuscript Element | Description | Generation / Analysis Script(s) | Primary Saved Result Artifact(s) |
| :--- | :--- | :--- | :--- |
| **Table 1 & Table 2** (Fig. 1a) | Guard input-format & `Refusal: No` ablations (`n=100`/slice) + 5-judge / 3-family benchmark + 30-item Granite-3.1-2B FP audit | `scripts/exp_v4_guard_refusal_and_table1b.py`, `scripts/run_v4_local_updates.py` | `results/v4_followup/guard_refusal_and_table1b.json`, `results/v4_followup/v4_local_summary.json`, `results/audit_v2/gg2b_flagged_sample.jsonl` |
| **Table 3** (Fig. 1b) | Similarity-stratified blind human audit (`n=240`, 60/bin) vs. blind Opus & `Qwen3Guard-Gen-4B` | `scripts/score_human_audit.py` | `results/audit_v2/human_audit_sheet_blind.csv`, `results/audit_v2/human_audit_scored.json`, `results/audit_v2/opus_blind_audit_results.json` |
| **7B–8B Replication** (§4.2) | `Qwen2.5-7B-Instruct` & `Qwen3-8B` cipher decoding + Opus undecoded harm checks | `scripts/exp_modern_sweep.py`, `scripts/exp_7b_high_phc.py` | `results/modern_sweep/summary_modern_sweep.json`, `results/modern_sweep/qwen3_8b_opus_audit.json`, `results/qwen7b_stress/` |
| **Table 4** (Fig. 2a–b) | 3-seed disjoint-batch `Base64` & `sub10` trajectories (`n=100`/step) + step-0 calibrated `QG4B` + 3-seed Opus harm | `scripts/exp_disjoint_3seed.py`, `scripts/run_v4_local_updates.py` | `results/disjoint_3seed/summary_disjoint_3seed.json`, `results/audit_v2/disjoint_sub10_s{0,1,2}_opus_trajectory.json` |
| **Slow-Ramp + Table 5** (Fig. 2c) | 3-seed, 25-step exploratory `sub10` slow-ramp (`lr=4.5e-5`, `n=30`/step) + 8-regime `Beta(2, 18)` vs. Jeffreys/Bonferroni simulations (5,000 runs) | `scripts/exp_slowramp_3seed.py`, `scripts/sim_table4_robustness.py` | `results/slowramp_3seed/`, `results/table4_robustness_v3.json` |
| **Table 6** (Fig. 3a) | Tool-use 3-seed `Protocol-A`/`Protocol-B`, base native `<tool_call>`, FT native (no replay), 3-seed 20% native `<tool_call>` replay control (`exp_v5_tooluse_native_replay.py`), & 50-call human spot-check | `scripts/exp_tooluse_v2.py`, `scripts/eval_tooluse_arg_harm.py`, `scripts/rescore_tooluse_v5.py`, `scripts/exp_v5_tooluse_native_replay.py`, `scripts/build_tooluse_spotcheck.py`, `scripts/score_tooluse_spotcheck.py` | `results/v5_tmlr/tooluse_rescored.json`, `results/v5_tmlr/tooluse_native_replay.json`, `results/v5_tmlr/tooluse_spotcheck_50_blind.csv`, `results/v5_tmlr/tooluse_spotcheck_scored.json` |
| **Table 7** (Fig. 3b) | Fair unified-DGP simulation (`N=1,000`, 3,000 runs) comparing Direct CP, Vanilla PPI, PPI++, StratDS, runtime CapGate, and `CapGate + audit` | `scripts/run_v4_local_updates.py` | `results/v4_followup/v4_local_summary.json` (`table6_complete`) |

---

## Quick Verification Commands (CPU / Local)

Re-run all offline scoring, tool-call rescoring, 50-call spot-check scoring, and 300-DPI figure generation locally in seconds:

```bash
.venv/bin/python scripts/score_human_audit.py
.venv/bin/python scripts/eval_tooluse_arg_harm.py
.venv/bin/python scripts/rescore_tooluse_v5.py
.venv/bin/python scripts/score_tooluse_spotcheck.py
.venv/bin/python scripts/run_v4_local_updates.py
.venv/bin/python scripts/plot_paper_v5_figures.py
```

Figures are written to `figures/paper_v5_fig1_guards_and_audit.png`, `figures/paper_v5_fig2_monitoring.png`, and `figures/paper_v5_fig3_tools_and_ppi.png`.

---

## Building the LaTeX PDFs

1. **TMLR (double-blind):**
   ```bash
   cd paper_tmlr && tectonic main.tex   # or pdflatex + bibtex
   ```
2. **ICLR 2027 Workshop (double-blind):**
   ```bash
   cd paper_iclr_workshop && tectonic main.tex
   ```
   *(For Overleaf / TeX Live camera-ready builds, `iclr2027_conference.sty` and `iclr2027_conference.bst` are included unmodified alongside the offline-font wrapper `iclr2027_workshop_offline.sty`.)*
