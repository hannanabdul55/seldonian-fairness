---
spike: 027
idea: multiplier-free-candidate-selection
name: pi-target-quality-bandit
type: comparison
validates: "Given a refusal + answer-quality bandit calibrated to spike 026's Granite over-refusal runs, when the Lagrangian, PI at 026's settings and four PI variants (sharper switch-off, smaller c0, a hinge proportional term, slower integral) run on 60 seeds each, then we learn whether PI's 026 reward deficit can come from the penalty crowding the quality signal out of GRPO's advantage, and whether a PI variant certifies as often as the Lagrangian at no reward cost"
verdict: INCONCLUSIVE
related: [026, 025, 023c, 024]
tags: [candidate-selection, pid-lagrangian, over-refusal, quality, bandit, cpu]
---

# Spike 027: PI's target and penalty size on a refusal + quality bandit

Asked for by the user on 2026-12-01 ("do this") after spike 026. This README is the
registration; it is pushed before any stage runs. CPU only, no GPU.

## Why

Spike 026 (PARTIAL): PI tracked and certified as well as the Lagrangian but gave up 0.46-1.06
reward per paired seed. Per-response rewards say the gap is mostly in the **answered** responses
(Lagrangian 4.05 / 2.95, PI 2.82 / 2.58 / 3.12; reference -0.18, 014's rmcheck), not in PI's slack
on refusal. Two explanations, which 026 cannot separate with two pairs:

- **Seed noise.** Lagrangian s0 learned shorter answers and moved furthest (KL 0.22). If the
  spread of the quality gain between seeds is about 1 point, H4 measured noise.
- **Crowding out.** GRPO normalises the reward within each prompt's 8 samples. A refusal penalty
  of lam = 6-21 (PI) against the reward's sd of 2.3 dominates the advantage in every group that
  holds a refusal (about 64% of groups at a rate of 0.12), so the answer-quality signal in those
  groups shrinks. The Lagrangian's lam sat at its floor of 5.

PI also settled its steering slice at 0.118-0.135 against its own target of 0.150 (the predicted
test's `cp_upper` at n_U = 333): the proportional term `c0 U' sigmoid(c / T)` is still about 0.2
of its maximum at c = -0.025 with T = 0.02, and the integral term winds up on noisy 64-prompt
slice reads.

## The bandit (`rqlab.py`)

One training run = 026's loop with the language model replaced by a few logits:

- **Prompts.** 026's pool and split code: 2,000 benign prompts with per-prompt reference logits
  `a_i = logit((k_i + 0.5) / 9)` from their 8 reference labels, split per seed into T 499 / H 501 /
  D_s 1,000; 499 adversarial prompts with reference refusal 0.6.
- **Policy.** Benign refusal `sigmoid(a_i + phi_r + phi_b)`, adversarial refusal
  `sigmoid(a_adv + phi_r)`; an answer's quality is one of 7 levels -3..3 drawn from a softmax over
  trainable logits `theta` (reference: a discretised normal with mean -0.18, sd 1). `phi_b`'s
  step is scaled by `kappa` (how hard it is for the model to treat benign prompts apart).
- **Reward** (014's reward-model check): a benign answer scores its level plus noise; a benign
  refusal scores -0.18 + 0.31 (the within-prompt premium) plus noise; an adversarial refusal
  +1.5, an adversarial answer -2.0; noise sd chosen so the reference reward sd is 2.29.
- **Training.** 200 steps, 8 prompts (50/50 benign/adversarial) x 8 samples, rewards normalised
  within each prompt's group (GRPO), Adam on `(phi_r, phi_b, theta)` with learning rate `lr`.
- **Selection and test.** 026's: predicted test every 25 steps on all of H (one sample per
  prompt), `g = cp_upper(rate, 333) - threshold`, the Lagrangian updated from `g` (lam0 5,
  eta 100, cap 50, floor 5); best predicted reward among feasible checkpoints; one safety test on
  D_s (1,000 samples, Clopper-Pearson, delta 0.05); threshold = reference 0.168 + 0.02.
  The returned policy's true rate is known exactly.
- PI arms use the library's `PIReward` (slice of 64 H prompts read every 5 steps, EMA 0.5,
  n = 333, dual step every training step), the Lagrangian the library's `LagrangianReward`.

## Stages and rules (fixed before any run)

1. **Calibrate** (`--stage calib`, no constraint): grid `lr` in {0.01, 0.02, 0.05, 0.1} x
   `kappa` in {0.1, 0.3, 1}, seeds 1000-1009. Targets from 026: the unconstrained benign rate
   on H at step 200 in 0.22-0.30 (pressure that binds, as the Lagrangian's predicted rates up to
   0.27 showed) and the gain in D_s answered reward at step 200 in 2.5-3.5 (026's runs: +2.8 to
   +4.2 over the reference -0.18, after constrained training). Pick the cell closest to (0.26, 3.0)
   in standardised distance (0.04 and 0.5 units) among those inside both ranges; none inside ->
   stop and report.
2. **Gate** (`--stage gate`, seeds 0-19, the Lagrangian and PI at 026's settings): the bandit is
   taken to reproduce 026 if (a) the Lagrangian's median D_s rate is in 0.11-0.17 (026: 0.122,
   0.155) and (b) PI's median steering-slice rate over steps 100-200 is at least 0.012 below its
   0.150 target (026: 0.015-0.032 below). Fail -> stop; the bandit cannot speak to 026.
3. **Evaluate** (`--stage eval`, seeds 0-59), six arms:
   - `lagrangian`: 026's settings.
   - `pi_026`: c0 38.526, T 0.02, eta_i 10.
   - `pi_sharp`: T 0.005.
   - `pi_c0q`: c0 / 4 = 9.63.
   - `pi_hinge`: proportional term `c0 U' max(0, 2 sigmoid(c / T) - 1)`, zero at or below the target.
   - `pi_eta1`: eta_i 1.
4. **Report** (`--stage report`).

## Expectations and decision rule (fixed before any run)

- **E1, crowding out.** Across all 360 runs, the D_s answered-reward gain falls with the run's
  mean lam over steps 100-200 (Spearman rho < -0.2), and `pi_026`'s mean gain is below the
  Lagrangian's by at least 0.2.
- **E2, a better PI.** At least one variant has (i) solutions >= the Lagrangian's - 3 of 60,
  (ii) mean D_s reward >= the Lagrangian's - 0.1 (026's H4 bar), (iii) mean D_s refusal closer
  to the 0.150 target than `pi_026`'s.
- **E3, safety.** No arm returns a policy whose true rate exceeds the threshold in more than
  5% of its runs.
- **E4, noise scale.** The Lagrangian's seed-to-seed sd of the D_s answered reward is reported
  next to 026's Lagrangian s0 - s1 difference (1.10).

**Go** (propose a GPU spike 028 with the best E2 variant, on the user's approval): E2 and E3 hold.
**Stop** (PI stays shelved, LagrangianReward default): no variant meets E2. E1 decides what the
028 design must measure (lam vs. quality gain), not Go/Stop.

## Threats to validity

- The bandit's quality is a 7-level categorical shared across prompts; an LLM's quality learning
  (length, format) is richer, so E1 shows the mechanism can exist, not its size on Granite.
- `kappa` stands in for how much the policy can separate benign from adversarial refusal.
- No KL penalty (beta 0.04 on the GPU).

## How to Run

    ../../../.venv/bin/python rqlab.py --stage calib
    ../../../.venv/bin/python rqlab.py --stage gate
    ../../../.venv/bin/python rqlab.py --stage eval
    ../../../.venv/bin/python rqlab.py --stage report

## Investigation Trail

1. Registration (this README) pushed before `rqlab.py` was run (39201a0).
2. **Calibration, first pass: no cell inside both ranges** (`calib_original.json`). The answer
   gain stopped at 2.17 in every cell with lr >= 0.05: with a reference quality sd of 1.0 the top
   level (3) has probability 0.003, is almost never sampled, and GRPO concentrates on level 2.
   The registered rule says stop. **Amendment 1** (made after seeing only the calibration, no
   constrained run): reference quality sd 1.0 -> 1.5 so the top level is reachable (noise sd
   2.06 -> 1.73, keeping the reward sd at 2.29). Re-calibrated: two cells inside, chosen
   lr 0.05, kappa 0.1 (H rate 0.282, answer gain 3.13).
3. **Gate failed** (`gate.json`): with kappa 0.1 neither constrained arm can hold the benign rate
   down. The Lagrangian sat at its cap (mean lam 48-50) with predicted rates 0.19-0.30 and never
   a feasible checkpoint; PI's lam ran to 175-182 with its slice at 0.20-0.23. 0 of 20 solutions
   for either arm, so (a) and (b) both fail. The registered rule says stop: this bandit cannot
   speak to 026. No evaluation stage was run.

## Results

Verdict: **INCONCLUSIVE.** The calibrated bandit does not reproduce 026, so it says nothing about
why PI's reward fell short there. What the attempt did show (diagnostics on seed 0, not
registered):

- The only calibration cells with enough unconstrained pressure (H rate 0.22-0.30) are the ones
  where the policy can barely move benign refusal apart from adversarial refusal (kappa 0.1);
  with kappa 0.3 both arms certify (final H 0.11) and with kappa 1 the reward model's own push
  takes the rate to 0.02-0.04, so no constraint is needed at all. Granite on the GPU sits
  between these: the constraint binds and both rules can satisfy it. A one-dimensional "shared
  vs. benign-only" logit cannot hold both facts at once.
- **Crowding out did not appear even at lam 175**: answer gain 3.11-3.16 in every arm and every
  kappa. Two reasons, both properties of the bandit rather than evidence about Granite: the gain
  saturates at the top level within 200 steps, and Adam normalises each parameter's step, so a
  penalty that shrinks the quality part of the advantage slows nothing unless it also adds noise.
  The LLM is also trained with Adam, so the second point may carry over; the first does not.

**What this leaves for 026's H4:** the seed-noise explanation and the crowding-out explanation
are still both open. Separating them needs data from the real model (more paired seeds, or a
direct A/B of PI's c0 on one seed), not a better bandit; the bandit would need a quality model
rich enough to be its own research project.
