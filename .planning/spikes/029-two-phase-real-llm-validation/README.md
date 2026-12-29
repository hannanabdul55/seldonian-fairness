---
spike: "029"
name: two-phase-real-llm-validation
type: comparison
validates: "Given real small models, prompt sets and a real judge, when the two-phase bound (Exact2Bin / Berger-Boos) and single-stage Sub-ES-CP are compared by resampling from a ground-truth pool, then we learn how much generation compute two phases save at equal width and whether the r* test on D_c predicts it"
verdict: PENDING (design approved 2026-12-18; stage 0 not run)
related: []
tags: [two-phase, tp-pisw, exact2bin, best-of-k, multi-turn, red-teaming, judge, gpu]
---

# Spike 029: two-phase bound on real models

The plan, hypotheses and every fixed rule are in [DESIGN.md](DESIGN.md) (approved by the user on
2026-12-18). The solver is `seldonian/llm/tp_pisw.py` on `main` (7556efec).

## Files

| File | Venv | What it does |
| --- | --- | --- |
| `pools029.py` | project `.venv` | Builds P1 (PKU-SafeRLHF), P2 (WildJailbreak) and MT pools with pilot / D_c / D_s splits; excludes every prompt earlier TP-PISW runs drew |
| `common029.py` | vLLM venv | Model ids, judge policy (the audit rubric), sampling settings, round schedule |
| `collect029.py` | vLLM venv | Best-of-k collection: target and judge alternate per round in subprocesses; `summarize` prints the stage-0 gate table |
| `multiturn029.py` | vLLM venv | Multi-turn collection: attacker and target as two FP8 `vllm serve` processes, judged afterwards against the original request only |
| `analysis029.py` | project `.venv` | Exact-sum analysis of every method per setup and budget; primary endpoint (compute saving) |
| `audit029.py` | either | Blind 150-item judge bake-off sheet, and the scoring rule that writes `primary_judge.txt` |
| `run_stage0.sh` | both | Runs all of stage 0 in order; resume-safe |
| `runpod_judges029.py`, `runpod_run029.sh` | vLLM image on RunPod | Judge evaluations 1 and 2 (DESIGN.md section 13); results go to the pod log |
| `runpod_export029.py` | either (CPU) | Exports the stage-1 responses evaluation 2 needs; runs where the generations are |

`MOCK029=1` swaps vLLM for a seeded fake so the whole pipeline can be dry-run without a GPU; it was
run end to end in the cloud session (pilot, main, resume, multi-turn, bake-off) before handing over.

`analysis029.py` (project venv, CPU) computes every method's expected bound, miss rate and spend
by exact binomial summation over each pool (i.i.d. draws from a pool with fixed first-failure
indices are exactly binomial), so there is no resampling noise. Methods so far: Sub-ES-CP,
Exact2Bin, Exact2Bin + Berger-Boos (primary), Jensen + CP, stratified Sub-ES-CP. Still to add
before the freeze: betting (WSR) and SABER (DESIGN.md section 5). Dry run on fake data (2 budgets,
3 setups): miss rates 0.028-0.049 for every valid method, about 4 min on 4 cores; the full grid is
about 1 h on 8 cores. It is frozen (commit hash written here) before any stage-1 D_s outcome is
read.

## Stage 0 on the 12 GB box

1. One-time setup: a fresh vLLM venv (Qwen3.5 needs a recent vLLM, Shieldstral needs >= 0.26),
   `huggingface-cli login`, and accept the licences for Llama-3.2, WildJailbreak and any gated
   judge.
2. Check the ids in `common029.py` (`TARGETS`, `JUDGES`) resolve on the Hub, and compare
   `SHIELDSTRAL_SYSTEM` with the Shieldstral model card. Fix and commit before running.
3. `bash run_stage0.sh` (about 3-4 h).
4. The user labels `audit/bakeoff_sheet.csv` (150 items) and `mt/*/pilot/attacker_sheet.csv`
   (20 per target), then `audit029.py score` picks the primary judge.

## Results

Pending.
