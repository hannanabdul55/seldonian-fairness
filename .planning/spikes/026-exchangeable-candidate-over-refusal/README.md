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

## Results

Pending.
