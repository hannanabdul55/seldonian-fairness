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
    ./run.sh --arm lagrangian --seed 0
    ./run.sh --arm pi --seed 0

## Investigation Trail

1. Registration (DESIGN.md, `gen026.py`, `run.sh`) pushed before any run.

## Results

Pending.
