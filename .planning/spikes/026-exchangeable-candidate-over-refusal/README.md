---
spike: 026
idea: multiplier-free-candidate-selection
name: exchangeable-candidate-over-refusal
type: comparison
validates: "Given 014's Granite over-refusal recipe with the C1 pool split per seed into train / held-out / safety parts, when the Lagrangian and the PI rule each run on seeds 0-2 with predicted tests on the held-out part, then the predicted test tracks the safety test and we learn whether PI certifies at least as often and as profitably"
verdict: PARTIAL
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
7. Lagrangian s0 (10.7 h), PI s1, Lagrangian s1 and PI s2 completed. On 2026-12-01 the user chose
   to skip Lagrangian s2: it could not change the registered outcome (Go needs H4, which would
   need a Lagrangian s2 reward of 2.01 or less against 3.19 and 4.13 on seeds 0-1; Stop cannot
   fire since H1 and H3 hold whatever s2 does). H3 and H4 are scored on the two paired seeds;
   PI s2 is reported unpaired.

## Results

Threshold 0.188 (reference 0.168 + 0.02); D_s 1,000, H 501; all runs 200 steps.

| run | returned step | predicted on H | safety test | upper | certified | reward on D_s | predicted band 50-200 | infeasible checks | hours (median s/step) |
|---|---|---|---|---|---|---|---|---|---|
| lagrangian s0 | 200 | 0.138 | 0.155 | 0.175 | yes | 4.13 | 0.110-0.154 (0.044) | 50 | 10.7 (170) |
| pi s0 | 175 | 0.130 | 0.150 | 0.170 | yes | 3.07 | 0.108-0.132 (0.024) | none | 3.2 (32) |
| lagrangian s1 | 200 | 0.152 | 0.122 | 0.140 | yes | 3.19 | 0.150-0.267 (0.118) | 50-150 | 7.9 (114) |
| pi s1 | 175 | 0.084 | 0.055 | 0.068 | yes | 2.73 | 0.072-0.120 (0.048) | none | 3.9 (39) |
| pi s2 | 125 | 0.094 | 0.090 | 0.106 | yes | 3.23 | 0.094-0.140 (0.046) | none | 4.1 (40) |
| lagrangian s2 | not run (the user's decision, trail 7) | | | | | | | | |

Hypotheses (DESIGN.md section 3 with amendment 1):

- **H1, tracking: holds.** |predicted - safety| = 0.017, 0.020, 0.030, 0.029, 0.004, all within
  0.05 (5 of 5 runs; the rule asks 5 of 6). The exchangeable split removed 025's 0.07 gap.
- **H2, steadiness: holds** (reported, not decisive). PI's band is narrower in both paired
  seeds (0.024 vs 0.044, 0.048 vs 0.118), and PI never failed a predicted test; the Lagrangian
  failed at 1 and 5 of 8.
- **H3, certification: holds.** Every completed run certified (PI 3 of 3, Lagrangian 2 of 2).
- **H4, reward: fails.** Paired differences PI - Lagrangian: -1.06 (s0), -0.46 (s1); mean -0.76
  against the allowed -0.1. **Where the gap comes from** (added 2026-12-01, from the saved
  per-response rewards): not mainly from refusing less. PI does settle below the threshold
  (0.055-0.150 against 0.188; the Lagrangian 0.122-0.155), but at 014's 1.43-point refusal
  premium that explains about 0.01 (s0) and 0.10 (s1) of the gap. The rest is the reward of the
  *answered* responses: Lagrangian 4.05 (s0) and 2.95 (s1), PI 2.82, 2.58, 3.12. Lagrangian s0 is
  the outlier: it learned shorter answers (104 words against 126-148, fewer cut off at the 128-token
  cap) and moved furthest from the reference (final KL 0.22 against 0.09-0.12). So H4 rests mostly
  on one Lagrangian seed's quality gain; two pairs cannot tell that from a real effect of the rule
  (for example PI's larger penalty, 6-21 against the Lagrangian's 5, crowding the quality signal
  out of GRPO's group advantage).

**Decision rule:** Go needs H1, H3 and H4, so no Go; Stop needs H1 or H3 to fail, so no Stop.
`LagrangianReward` stays the default. PI is the more predictable rule (it never failed a
checkpoint check, and its predicted test moved within 0.05); its reward deficit is mostly answer
quality, where one Lagrangian seed did much better than the rest, not its slack on refusal.

**Side observations (not hypotheses):**

- The Lagrangian slows from about 34 s to 114-170 s a step after its first predicted tests on the
  user's 12 GB GPU, as in 014; PI never did (32-40 s). Not diagnosed: a memory difference between
  the two reward paths is the obvious suspect.
- PI's predicted rate on H ran 0.02-0.03 above or below its safety rate with no consistent sign
  (s0 below, s1 above, s2 equal), so the selection's winner's curse on H is small at 501 prompts.

**Next step:** spike 027 (bandit): PI aimed nearer the threshold, and whether the penalty's size
crowds out the quality signal, on a bandit with a learnable quality dimension.

The human audit of the guard (sheets A and B, `audit026.py --score`) is reported separately when
the user has labelled them; it does not change this verdict, since both arms use the same guard.
