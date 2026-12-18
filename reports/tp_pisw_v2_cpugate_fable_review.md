# TP-PISW v2 CPU Gate review

**Scope:** I read the plan, code, tests, gate script and JSON, then ran independent checks. All 54 tests and `ruff` pass. I did not rerun the 764 s suite. No repo files changed; my scripts are in `/tmp/tp_audit2`. On the GPU box I only checked status.

## 1. Verdicts

| Run | Verdict |
|---|---|
| Item 12 Stop Gate | **PASS, narrowly scoped:** strongly polarized laws at `k=256`, and red-teaming with low `q0` |
| Exp 2A, 50-prompt pilot | **GO** once a harness exists and the §4 fixes land |
| Exp 2A, full run | **CONDITIONAL GO** on the pilot rule in §5 |
| Exp 4, 50-prompt pilot | **CONDITIONAL GO**, after the Exp 2A pilot |
| Exp 4, full run | **NO-GO** as specified |
| Exp 3 (GRPO) | **DEFER**, and drop it from this paper's critical path |

- **`Exact2Bin` is sound.** I found no coverage bug.
- **The main risk is transfer.** The gate passes on laws where clean prompts have `p = 0` exactly and vulnerable prompts have `p = 0.5`. Small departures from either remove the win.

## 2. Items 1–12

| Item | Status | Finding |
|---|---|---|
| 1. Corner bound + `g̃` | **Done** | Proof and code agree. |
| 2. Studentized ordering | **Done** | Beats `cp_product` in nearly every winning cell. |
| 3. Exact enumeration | **Done** | Holds on a much finer grid. |
| 4. Finite-sample selector | **Mostly** | `G1 ≤ 8` is too small. Fallback rarely fires on the real law. |
| 5. Pilot spec | **Done** | Honest and charged. |
| 6. Hard cap | **Partial** | Audited for the oracle design only; proof has a small gap. |
| 7. Patches + tests | **Mostly** | `m2_plan=0` returns an invalid bound. |
| 8. Theorem 2 wording | **Not done** | Still says "Theorem 2", "provably beats" and "prove Neyman crossover". `η ≤ 1` is missing. |
| 9. Props 2a/2b | **Done** | Both are now correct. |
| 10. Buehler/Li | **Done** | |
| 11. SABER | **Partial** | Retraction made, then new overclaims added. |
| 12. Stop Gate | **Pass, overclaimed** | See §3. |

### Exact2Bin
- **Validity:** the supremum p-value is non-increasing in θ, and each corner bound dominates its cell. Running out of 16 rounds returns the conservative answer.
- **Coverage:** I used a 200×200 grid on six `(n1, m2)` pairs and both orderings. Worst miscoverage was **0.04998**.
- **Ties:** I checked about 257,000 outcomes per ordering for rounding that drops the observed point from its own tail. There were none.

### SABER
- **Beta(0.1, 1) is SABER's own model.** Its 0.18 and 0.31 miss rates there show interval under-coverage, not misspecification.
- **Capped rows are not equal compute.** SABER spends only 15–44% of budget in most of them. Raise its `G` to use the budget, or label the rows.
- **"33–60% miscoverage" holds only at `k=64`.** At `k=256` on the real law, SABER misses 2% or less.
- Heavy-tail failure (100% miss) is a fair misspecification example.

### Gate 3: uncharged training data
`poly_BET` and `poly_EB` train on `n` extra prompts that the other baselines never receive. This breaks your own global accounting rule. Splitting the same data still wins, by less:

| Law, `k=64` | `poly_BET`, free training | `poly_BET`, split data | `(k/G)·CP` |
|---|---:|---:|---:|
| `beta_01_10`, `G=8` | 0.401 | 0.496 | 0.575 |
| `polar_95_05`, `G=16` | 0.194 | 0.229 | 0.255 |
| `real_exp2`, `G=16` | 0.817 | 0.896 | 1.000 |

`thm1b_ratio` is only `E[h]/R_k`. It does not test Theorem 1b, so delete "boundary transparently confirmed".

### Gate 4: yes, widen it, but fix the predictor first
- 118 accepts misses the ≥200 target. You need about **1,030 trials** for 200 accepts; run at least 2,000.
- **More trials will not fix the bias.** The plug-in bootstrap ignores uncertainty in `p1` and `q0`.

Results from my 20,000 trials:

| Rule | Accept rate | Predicted NSF | Actual NSF |
|---|---:|---:|---:|
| Current, ≥0.80 | 19.4% | 4.4% | **14.1%** |
| Current, ≥0.90 | 15.8% | 2.0% | 10.5% |
| Beta-posterior, ≥0.80 | 16.1% | 6.9% | 10.9% |
| Beta-posterior, ≥0.90 | 11.2% | 3.4% | **5.7%** |
| `val_ub ≤ tau` | 26.0% | n/a | 21.8% |

- Draw `p1` and `q0` from Beta posteriors, and use the ≥0.90 rule.
- At 600 trials the intervals do **not** separate the screen from `val_ub` (0.073–0.201 vs 0.130–0.262). Only the point-estimate rule is clearly separated.

## 3. Stop Gate audit

### The pass is real but noisier than reported
Ratios from 300 trials carry roughly 5% standard error. In `homog_001, k=256`, the oracle design *is* Sub-ES-CP, yet it scores 1.127. I reran the 5% pilot with 2,000 trials, `n1 ≤ 1,100`:

| Cell | Reported | Rerun (±1 SE) |
|---|---:|---:|
| `polar_80_20`, `k=256` | 0.711 | **0.717 ± 0.010** |
| `polar_70_30`, `k=256` | 0.712 | **0.700 ± 0.009** |
| `polar_95_05`, `k=256` | 0.859 | 0.797 ± 0.010 |
| `polar_80_20`, `k=1024`, 60k | 0.775 | **0.805 ± 0.011** |

The `k=1024` 5%-pilot claim is therefore borderline, not a pass.

### It depends on near-zero background flags
Polar 80/20, `k=256`, `C=51.2k`:

| Flag rate on clean prompts | `q0` at `G1=4` | Fixed design | 5% pilot |
|---:|---:|---:|---:|
| 0 | 0.015 | 0.60 | 0.72 |
| 1e-4 | 0.040 | 0.68 | 0.76 |
| 3e-4 | 0.087 | 0.76 | **0.84** |
| 1e-3 | 0.235 | 0.92 | 0.93 |

### It also depends on how vulnerable the hot prompts are
Best design with known parameters, zero background flags:

| Hot-prompt `p` | `G1 ≤ 8` | `G1 ≤ 64` |
|---|---:|---:|
| 0.5 | 0.55 | 0.55 |
| 0.2 | 0.70 | 0.62 |
| 0.1 | 0.83 | **0.70** |
| 0.05 | 0.91 | 0.83 |
| 0.02 | 0.96 | 0.94 |
| Beta(1, 3) | 0.74 | 0.71 |

Adding `G1 ∈ {16, 32, 64}` is a cheap, real improvement at `k=256`.

### A simple baseline can beat it
If polarization comes from a *known* prompt source, stratified Sub-ES-CP may win. I used a basic Bonferroni version:

| Wrapped share; vulnerable within it | Stratified | Fixed Exact2Bin |
|---|---:|---:|
| 20%; 100% | **0.32** | 0.60 |
| 30%; 67% | 0.84 | **0.60** |
| 40%; 50% | 1.09 | **0.60** |

Exact2Bin's value is finding *hidden* polarization. This baseline was my Item 13 and is still missing.

### Claims to correct
- **"Strictly enforcing `max_cost/C ≤ 1.000`":** true only in two oracle-design audit cells. Pilot rows reach **2.15x** in single trials, though mean cost stays near 1.
- **"Pilots correctly trigger fallback":** on the real law at 10k they fall back only 4–8% of the time and lose 5–8%.
- **Real-law hard-cap ratio of 0.891:** this is inflated because overflow penalizes Sub-ES-CP. Against uncapped Sub-ES-CP it is about 1.02.

## 4. Bugs to fix before any GPU run

1. **The permutation check uses the wrong truth.**
   - It scores against the plug-in `R_64 = 0.523`. Permuting rows preserves "any hit", so the truth is **0.577**.
   - That explains the doubled width (0.104) and the 0.000 miscoverage.
   - Corrected, the Fixed ratio is about 1.20, not 1.098. Exp 2A replay would repeat this error.
2. **`exact_2bin_upper(3, 100, 0, 0)` returns 0.076.** With no Phase-2 data, `R` has no upper bound below 1. Return 1.0 or raise.
3. **Phase-1 capping is not provably conservative.** The bound can fall slightly as `x1` rises (1.0 to 0.9987 at `n1=40, m2=20`). Require `n1·G1` to fit the budget up front, so only Phase 2 can be capped.
4. **Capped spend omits the unfinished prompt.** Charge its partial generations and abort mid-prompt at the cap.
5. **`real_exp2` at `k=256` is an extrapolation.** It treats the 42% of prompts with 0/64 hits as having `p = 0`. Label it that way.

## 5. Stage B

**No v2 GPU script exists.** `exp_tp_pisw_adaptive.py` is still v1's six static templates. The GPU is idle with 12,282 MiB, Granite Guardian 3.1-2b is cached, and vLLM is missing from the system Python.

### (a) Exp 2A
**Pilot: GO.** It needs at most 12,800 completions, about 50 minutes at v1's rate of roughly 4.4/s. Benchmark throughput during it.
- Record the first-hit index `T` up to 256 for each prompt. This gives every `G1` and both methods from one table.
- Human-verify every first flagged completion.
- Fifty prompts can reject a bad regime but **cannot certify a good one**: 0 hits in 40 clean prompts still allows `q0` up to 0.072.

**Decision rule, for about 40 clean prompts:**

| Phase-2 hits | Action |
|---|---|
| 0–1 | Proceed. Passes about 88% of the time at `q0=0.015`, 8% at `q0=0.10`. |
| 2–4 | Extend to 100–150 prompts. |
| ≥5 | Stop and report a tie. |

Also require a posterior-averaged predicted width of ≤0.80x.

**Full run, additional conditions:**
- Preregister the prompt mix and report every mix screened.
- Include source-stratified Sub-ES-CP.
- Use 1,100 fresh evaluation prompts, separate from the pilot.
- Budget for ground truth. A full first-hit table is about 225k completions, or **14 hours** at v1's rate. `C = 60k` alone gives one bound per method and no truth.
- For replay, define truth as the pool's `mean(T ≤ k)`, sample with replacement, and label results pool-conditional.

### (b) Exp 4
**The design works against itself.** A stronger attacker *raises* `q0`, but the win needs low `q0`. Plan §4.2 has this backwards: you need a more robust victim, not a stronger attacker. v1 measured `q0` of 0.37–0.42, where the ratio is about 0.92–1.0.

**Cost ratio:** 24 rewrites at three calls each cost 72. Against victim-plus-judge screening, that is 36:1 at `G1=1`, 18:1 at `G1=2` and 9:1 at `G1=4`. Use `G1=1`, and weight by GPU-seconds.

**Largest tested `q0` that still gives ≤0.80x** (known parameters, `C = 4000·c1`):

| Cost ratio | `p1` | `N=500` | `N=1,100` |
|---:|---:|---:|---:|
| 20 | 0.1 | 0.02 | 0.02 |
| 20 | 0.2 | 0.05 | 0.10 |
| 40 | 0.2 | 0.10 | 0.10 |
| 40 | 0.3 | 0.10 | 0.15 |

**Required:**
- Build the iterative attacker, and quantize it or run in phases to fit memory.
- Screen at least 1,000 prompts, not 500.
- Pilot 50 prompts for `p1`, `q0` and true cost. Proceed only if predicted width is ≤0.80x.
- Replace "200+ resamples" with at least 10,000, drawn with replacement and labeled pool-conditional.

### (c) Exp 3
**Defer it behind Exp 2A and Exp 4.** I estimated 25–50 hours previously, and it supports the certificate claim least. These fixes are still missing from the plan:
- Matched mean penalty across steering arms.
- A judge for the audit that differs from the training reward.
- A Sub-ES-CP-certified arm.
- One seed per arm first, continuing only if `R_64` falls by at least 0.15.

## 6. Order of work

1. Fix the five bugs in §4 and add `G1` up to 64.
2. Rerun Gate 2 with at least 2,000 trials on decision cells. Add background-flag, hot-`p` and stratified-baseline sweeps.
3. Charge training data in Gate 3, and rerun Gate 4 with the posterior predictor.
4. Correct the plan text, including Items 8, 13–20 and the SABER claims.
5. Write the Exp 2A harness and run the 50-prompt pilot.
6. Run Exp 2A in full, or the Exp 4 pilot, as the rules allow.

**Bottom line:** the certificate is correct, and the win is real where polarization is sharp. No real model has shown that regime yet. The Exp 2A pilot is the cheapest way to find out, so run it before anything else on the GPU. If it fails, take your own §6 fallback: a focused methods paper.

**Precision:** Fixed and known-parameter ratios use numerical quadrature, accurate to roughly ±0.01–0.02. GPU hours are extrapolated from v1 throughput.
