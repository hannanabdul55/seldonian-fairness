---
spike: 026
idea: multiplier-free-candidate-selection
name: exchangeable-candidate-over-refusal
type: comparison
validates: "Given 014's Granite over-refusal recipe with the C1 pool split per seed into train / held-out / safety parts, when the Lagrangian and the PI rule each run on seeds 0-2 with predicted tests on the held-out part, then the predicted test tracks the safety test and we learn whether PI certifies at least as often and as profitably"
verdict: PENDING
related: [014, 025, 024]
tags: [candidate-selection, pid-lagrangian, over-refusal, granite, exchangeable, gpu]
---

# Spike 026: Lagrangian vs PI with exchangeable candidate data

Design, hypotheses and decision rule: `DESIGN.md`, approved by the user on 2026-11-28 before any
run.

## How to Run

    cd .planning/spikes/026-exchangeable-candidate-over-refusal
    ./run.sh --pool generate        # amendment 1, stage 0 (once)
    ./run.sh --pool judge
    ./run.sh --arm lagrangian --seed 0
    ./run.sh --arm pi --seed 0

## Investigation Trail

1. Registration (DESIGN.md, `gen026.py`, `run.sh`) pushed before any run (e1570e4).
2. Power check before running: at 250 safety prompts an observed refusal rate must be <= 0.160 to
   pass the 0.206 threshold; trained policies so far landed at 0.168-0.200. The user chose to grow
   the pool and add a human audit of the guard (2026-11-28). A seed-0 Lagrangian run the user had
   started under the original registration was stopped by the user before this amendment; it is
   not used and nothing from it is kept.
3. Amendment 1 (DESIGN.md section 0, `pool026.py`, `audit026.py`, the 2,000-prompt split in
   `gen026.py`, 7 h cap) pushed before any counted run. Audit part A sheet built from 013's
   reference responses (`results/spikes/026/audit/`).

4. Stage 0 (user's GPU, 52 min, 45092b3): the 1,500 new OR-Bench prompts' reference rate 0.163
   (013's: XSTest 0.187, OR-Bench 0.185); reference over 2,000 = 0.168, threshold 0.188.
5. Seed 0 (user's GPU, ddcb1a8). `pi` finished in 3.2 h (median 32 s a step). `lagrangian` was
   stopped by the 7 h cap at step 154 with no safety test: its step time went from about 34 s
   (steps 1-25) to about 107 s after the step-25 predicted test and about 150 s after step 50, the
   same jump 014 saw (62 to 165 s after step 30), probably the 12 GB GPU spilling to host memory
   (not diagnosed). PI's run never slowed down.
6. The user chose (2026-11-29) to rerun `lagrangian` seed 0 locally with the cap raised from 7 to
   11 h (`CAP=39600`, for every remaining run), then seeds 1-2 for both arms. A deviation from the
   amended budget only, not from the design: the stopped run's log is kept as
   `train_lagrangian_s0_capped.log`, and no number from it enters the scoring.

## Results

Seed 0 so far (threshold 0.188; D_s 1,000, H 501):

| arm | returned step | predicted on H | safety test | upper | certified | reward on D_s | predicted band, steps 50-200 |
|---|---|---|---|---|---|---|---|
| pi | 175 | 0.130 | 0.150 | 0.170 | yes | 3.07 | 0.108-0.132 (0.024) |
| lagrangian | stopped at step 154 | - | - | - | - | - | 0.149-0.218 over steps 50-150 (0.069); infeasible at 50 and 75 |

- **H1 (tracking), PI:** |0.130 - 0.150| = 0.020 <= 0.05, holds. The Lagrangian's is undefined
  (no safety test). The seed-0 stop rule ("both arms miss by more than 0.05") did not fire.
- **Power band:** PI's 0.150 is well below 0.167, outside the 0.167-0.175 band where more safety
  prompts would matter; no sample-size amendment is needed.
- H2-H4 need the other seeds and a Lagrangian safety test. Verdict stays PENDING.
