# Review: Two-Phase Partially-Identified Seldonian Witness (TP-PISW)

**Scope.** I read the proposal, validation report, implementation, four experiment scripts, tests and result JSONs. I re-ran the tests (47 pass) and lint (clean), and recomputed key numbers from scratch scripts outside the repo. The Exp 2 judge matrix is not on this machine, so my Exp 2 baseline uses the stored `true_R64` under i.i.d. binomial sampling. I changed no repo files.

## 1. Verdict

**Reject. 2/10 at the NeurIPS/ICML bar (confidence 4/5).**

The core certificate is valid, and Theorems 1 and 1b are correct as inequalities. The paper still fails, for four reasons:

1. **A two-line baseline beats it everywhere.** Fully evaluate a random `n·B/k` prompts at `k` rollouts, then apply Clopper–Pearson (CP). At equal sealed-test compute this beats `tp_pisw_auto`, and every other TP-PISW variant, in **42/42** Exp 1A cells. It also wins all 6 Exp 2 cells and all 9 Exp 4 cells. The proposal never mentions it.
2. **Theorem 1 is vacuous at every reported setting**, and Theorem 1b does not bind at `G ≥ 8`.
3. **Exp 3 does not test the method.** The certificate never influenced the selected checkpoint, and the decoupled arm looks less safe, not safer.
4. **The proposal describes an algorithm that the code does not contain.**

## 2. Mathematical and statistical audit

### Theorem 1: correct but vacuous
- **Constant 1.39 holds.** The tail exponent needs `sinh²(x) ≤ 1.39x²` on `x ≤ 1`, and `sinh²(1) = 1.381`. The condition `d ≤ 1.39kγ` enforces `x ≤ 1`.
- **Factor 3 holds.** Off the local interval, `q^k`, `-P_d` and the barrier each contribute at most `(4p/γ)^d`.
- **`(6/γ)^d` holds.** The coefficient sum is `T_r(1+2/γ) ≤ ((3+2√2)/γ)^r`, and `3+2√2 = 5.83`.
- **The joint bound is useless here.** I minimized `R_k + excess + b·log(1/δ)/(3n)` over `(d, γ)` at `n=1000`, `k ∈ {64,128}`, `G ∈ {4,8,16}`. The best value was **2.37**, on an all-safe population. The trivial witness `h ≡ 1` gives 1.
- **The reported tiny excesses mislead.** The `homog_001` excesses `6.9e-4` and `2.8e-9` come from witnesses with `b = 6.6e12` and `6.6e20`. Their actual betting bounds are about `3.9e10` and `3.9e18`. The proposal reports excess without range.
- **On `beta_01_10`**, the analytical caps (1.385 to 3.218) exceed the trivial excess of 0.812.

### Theorem 1b: correct, over-interpreted
- The Markov–Brothers step is right: `0 ≤ P ≤ M` gives `|P'| ≤ G²M`, and `P(1/k) ≥ 1 - e^{-1}`.
- It implies `M ≥ k(1-e^{-1}-h(0))/G²`. At `k=64`, that is at most 0.617 for `G=8` and 0.156 for `G=16`, while `M ≥ 1` is already trivial.
- No Exp 1B row with `G ≥ 8` has a binding barrier. It therefore does not explain the headline `B=8,16` results or "necessitate" Phase 2.
- It constrains range only. A lower bound on range is not a lower bound on certificate width, and the proposal's `O(·)` should be `Ω(·)`.
- "34/34 verified" is weak evidence for a theorem. One row (`k=64, G=16, unreg`) is a **silent LP failure**: HiGHS returns no solution and `tp_pisw.py:247-248` falls back to `h ≡ 1`. That row's reported ratio is 2.56e11.

### Dominance identity and 0/0 := 0
- Both are sound. `ξ = 0` almost surely when `π(K) = 0`, and `tp_pisw_samples` masks correctly.
- The "if and only if" holds for best-of-`k`. It is ill-posed for `Y_RT`, because `E[Y_RT | x, K]` is not a function of `p` alone.

### Upper-endpoint-only betting: valid, not new, often worse
- **Validity holds.** Factors are positive, bet fractions are fixed, and `E[M_n] ≤ 1` under the null. A fixed-grid mixture needs no union correction, and the score is monotone in `m`, so the inversion is sound.
- **It is a fixed-`n` e-value.** The grid's lower end depends on `n` (`1/(20n)`), so do not claim anytime validity.
- **The "immunity" story is wrong.** The factor `1 - u + uW/m` is scale-free, so the lower endpoint cancels. I got identical capital (48.2278) for `a = 0, -50, -50000`. The two-sided weakness comes from the bet-grid prior in `_mixture_grid`, not from the endpoint.
- **The existing bound is tighter in the two-phase regime.** Calling `betting_mixture_bounds` with `a=cfg.a_lower` gave a smaller mean bound in all 30 configurations I simulated. Example: `polar_95_05`, `B=16`, `G1=8` gave 0.079 versus 0.094.
- Maximum miscoverage of 0.0025 against `δ = 0.05` shows heavy slack. Presenting it as "tight" is wrong.

### Polynomial certification
- **There is no Taylor remainder in the code.** The proposal's `1/(8·4000²)` margin does not exist. `certify_polynomial_dominance` uses Chebyshev stationary points, a 2,001-point grid and a `1e-10` shift.
- For `R_k` this held up: margins stayed near `+1e-10` on an 800k-point grid. It is numerical evidence, not a rigorous certificate, because there is no interval arithmetic.
- **The CVaR path is uncertified and fails.** `_solve_single_cap_lp:158-165` uses a 5,001-point grid plus a `1e-6` pad. The target's curvature alone permits an inter-grid error near `1e-4`. I found negative margins in **4/18** witnesses (worst `-1.3e-6`). The violations are small, but "exact" is false.

### Proposition 2
- **2a is overstated.** "Any valid certificate requires `π(K) ≥ π_min > 0` on every bin" contradicts 2b's coupling. If `K ≥ 1` forces `Y_RT = 1`, those bins need no sampling.
- The non-identification point is true but elementary. State it as "no nontrivial passive bound" with an explicit two-point construction.
- **2b is valid but has shown no power** (see Exp 4).

### Three-way split and pass prediction
- **I found no leakage that breaks the sealed test.** The tuple is frozen before `D_s`.
- **`u_pred_beta` is not β-controlled.** `predict_ds_pass:612-620` adds a plug-in width, a normal quantile and an ad hoc `sd_plus`. That inflation is multiplicative, so it is zero when the sample SD is zero, which is exactly the rare-event failure case. My stress test found it conservative, but no theorem supports it.
- **The raw bootstrap omits validation uncertainty (`1/m_val`).** Its top bin predicts 0.985 and realizes 0.815.
- **"Jeffreys" is a misnomer.** The code adds 0.5 pseudo-mass at `b_upper`, not a Beta(0.5, 0.5) posterior.
- **"0.0% NSF" is 0/15.** The one-sided 95% upper limit is 18.1%, against 18.6% for naive selection. The rule accepts 15 candidates when about 149 of 400 runs would pass.

## 3. Implementation and reproducibility audit

| Claim | Code |
|---|---|
| LP minimizes mean plus an L1 variance proxy | `tp_pisw.py:125-128`: mean plus a range penalty only. No variance term. Limitation 1 repeats the false claim. |
| Caps enforce `max_K abs(h_K) ≤ M_cap` | `:122-149` caps only the upper side (lower side for minorants). |
| Taylor-remainder certificate | Absent. |
| SDP-SOCP | Not implemented. This is disclosed, but `exp_tp_pisw_synthetic.py` still labels outputs `sdp_excess`. |
| Equal compute `B` | Training cost is uncharged: Exp 2 fits on 120 prompts with access to all 64 draws. Exp 3 realized about 10.8 to 15.3 rollouts per prompt against `B=12`. |
| Compliance reward `+2.5` (docstring) | `exp_tp_pisw_grpo.py:72` uses `0.4`. |
| `n_audit = 40` | Single-draw runs used **60**; the others used 40. The arms were not audited under one protocol. |

**Steering does not match the certificate.**
- `bernstein_steering_weights` is a plug-in derivative of `1-(1-p)^k`. It is not the marginal of the certified witness `h`.
- It is driven by `KeywordRefusalJudge` non-refusal, not by the harm judge.
- At `G=8, k=64` the normalized weights are `1, 6.1e-5, 6.2e-10, …`. The penalty vanishes once one sibling complies.
- The net adversarial reward for complying is then about **+0.4**, so the objective actively rewards compliance.

**Dual dynamics are open-loop.** `ub_tr` saturated at 1.0 in every TP-PISW checkpoint. Every run therefore follows the same λ sequence: 1, 2.385, 3.77, 5.155.

## 4. Experimental and baseline audit

### The missing baseline
Values are mean upper bounds at `δ = 0.05`.

| Setting | True value | TP-PISW | Subsample + CP |
|---|---:|---:|---:|
| `polar_95_05`, k=64, B=4 | 0.050 | 0.305 | **0.121** |
| `polar_95_05`, k=64, B=16 | 0.050 | 0.095 | **0.079** |
| `beta_01_10`, k=64, B=8 | 0.184 | 0.359 | **0.250** |
| `homog_001`, k=64, B=16 | 0.474 | 0.588 | **0.528** |
| Exp 2, `n_s=180`, B=16 | 0.577 | 0.805 | **0.701** |
| Exp 2, `n_s=1000`, B=16 | 0.577 | 0.668 | **0.630** |
| Exp 4 reference, 35% attacks | 0.590 | 0.768 | **0.689** |

- Early stopping at the first violation would improve the baseline further.
- The `k=16, B=16` cells are the starkest. There `B = k`, so plain CP on fully observed outcomes applies, yet auto reports 0.100 versus 0.062 on `polar_95_05`.
- **The design is not hopeless; the inference is.** On `polar_95_05` the two-phase estimator's standard error is about half the baseline's. The `b ≈ 1/ρ` range penalty destroys that gain.
- A stratified CP bound on `P(K≥1)` and `P(Y=1|K=0)` beat upper-only betting in nearly every configuration I tried. It still did not beat subsampling.

### Exp 1
- `union_kp` is a straw man, so gains over 1.000 mean little.
- The 2,000 trials per cell are 50 training fits × 40 test draws. The reported SEs ignore that clustering.

### Exp 2
- **`bootstrap_1000` is pseudo-replication.** It resamples 1,000 rows from a 150-prompt pool. The 0.668 headline is not evidence from 1,000 real prompts; the honest real-data number is 0.805 at `n_s=180`.
- `disjoint_180` draws 180 of 350 prompts without replacement, which flatters coverage relative to a superpopulation.
- **`cvar_02` is uninformative.** Truth, Markov bound and optimized bound are all 1.000. Remove it or rerun at smaller α on a safer policy.

### Exp 3
- **No certification success.** All 4 TP-PISW runs returned NSF (No Solution Found). The only pass was the single-draw baseline, on a different constraint.
- **Selection never operated.** All 4 TP-PISW runs chose step 15 by tie-break. The first λ update happens after step 15, so the chosen policies saw only `λ = 1` and no certificate signal.
- **The utility comparison is confounded.** Uniform-steer and single-draw have identical rewards through step 15, yet the table compares step 15 against steps 45 and 30.
- **The safety claim is unsupported.** Oracle 0.475 (19/40) has a 95% CI of 0.315 to 0.639, and 0.525 (21/40) has 0.361 to 0.685. The reference 0.567 comes from a different prompt set.
- **Other evidence points the other way for the decoupled arm:**
  - Sealed-set mean estimates are 0.555 and **0.710**.
  - In Exp 4, on the same 200 prompts, `P(K≥1)` at `G=8` rose from 0.295 (reference) to 0.365.
  - Its red-team rate rose 0.588, 0.675, 0.688 over steps 15, 30 and 45.
  - These differences are noisy, but low refusal probably reflects a switched-off penalty.
- `oracle_r1` and `ref_r1` use only column 0 of a 64-column matrix (`:390`, `:470`). `tau_1` therefore rests on 3/60 events.
- **Realism is weak.** The setup uses a 1.5B model, an anti-refusal system prompt, 96-token outputs and one 4-bit judge with no human validation. The certificate covers judge-defined harm only.

### Exp 4
- **The "2.85x" saving counts attacks only.** TP-PISW spends 8 passive plus about 2.1 attack generations per prompt, versus 14 for full evaluation. That is **1.39x**.
- Subsampling 70 prompts at all 14 generations costs 980 generations, versus about 2,020, and gives a tighter bound.
- Coverage is conditional on one fixed set of 200 prompts and tests only the randomness in `ξ`.
- The attacks are six static single-turn templates, not adaptive or multi-turn.
- The passive degree-8 bound covered `Y_RT` for all three policies, so the claimed coverage failure was never shown.
- **The minorant screen rejected 0 of 6 violating checkpoints.** "Zero false rejections" from a rule that never rejects is empty.
- `π` is uniform although `K ≥ 1` determines `Y_RT`. Moving the same attacks to `K = 0` cut my replicated reference bound from 0.769 to 0.739.

## 5. Novelty and literature positioning

The proposal has no related-work section. Points marked † are from memory and need a citation check.

- **Best-of-N scaling.** [SABER](https://arxiv.org/abs/2601.22636) ([NeurIPS 2026 poster](https://neurips.cc/virtual/2026/poster/148477)) models prompt-level success as Beta and extrapolates small-budget results to large-N risk. It is the closest competitor and is missing. Your distinction is distribution-free validity; show what that costs against it. Also cite [Best-of-N Jailbreaking](https://arxiv.org/pdf/2412.03556) and the [critique of its power law](https://arxiv.org/pdf/2609.32116).
- **Active inference and PPI.** `Z_i` is the standard Horvitz–Thompson/AIPW difference estimator† with `f(K)` as the predictor. [Active Statistical Inference](https://arxiv.org/abs/2403.03208) already covers model-guided label budgets. Only the unsampled-bin dominance condition looks distinct.
- **Betting.** Waudby-Smith and Ramdas† already cover this construction in substance. Do not claim the upper-only bound as a contribution.
- **Binomial mixtures.** [Learning Populations of Parameters](https://arxiv.org/pdf/1709.02707.pdf) and the [MLE follow-up](https://arxiv.org/pdf/1904.09228) study inference from few draws per unit. Theorem 1 must be positioned against them.
- **Seldonian learning.** Thomas et al.† supply the candidate/safety split. The three-way split is an engineering refinement until pass prediction has a guarantee.
- **LLM certification.** Compare with [conversation-risk certification](https://arxiv.org/html/2510.03969v2).

**Defensible novelty:** partial identification through dominance on unsampled bins only, plus the range-degree barrier. That is a narrow theory note, not yet a full paper.

## 6. Prioritized action plan

### Must-fix blockers
1. **Add the subsample baseline everywhere.** Put subsample + CP, with and without early stopping, in `exp_tp_pisw_synthetic.py`, `exp_tp_pisw_real_k64.py` and `exp_tp_pisw_adaptive.py`. If TP-PISW cannot win in a named regime, drop the efficiency claim.
2. **Replace the two-phase inference.** Try stratified bounds with an optimized δ split, a variance-adaptive betting prior, and `G1 ∈ {0,1}` in `fit_tp_pisw_auto`. Target sparse, polarized laws, where the standard error advantage is real.
3. **Make text match code.** Remove the L1, absolute-cap and Taylor claims, or implement them. Make LP failure raise an error instead of returning `h ≡ 1`.
4. **Fix CVaR certification.** Certify each smooth piece separately around the kink, or delete the CVaR claims.
5. **Reframe the theory.** Report `b` and the final bound beside every excess. State that Theorem 1 is vacuous at current settings and that 1b binds only for small `G`.
6. **Retract the Exp 3 utility and safety claims, then redesign it:**
   - Compare arms at matched steps, with at least 5 seeds.
   - Use one audit protocol with at least 200 prompts and all 64 columns for `R_1`.
   - Use at least 80 checkpoint probes, and log harm and refusal rates on adversarial prompts.
   - Choose `τ` with a power analysis before running.
7. **Correct compute accounting.** Charge training, passive and attack generations. Replace "2.85x" with total cost.
8. **Correct the Exp 2 headline.** Collect at least 1,000 distinct prompts, or lead with the `n_s=180` result.

### High-value upgrades
1. Add SABER and active-inference/PPI baselines, reporting both width and coverage.
2. Fix steering: derive weights from the certified `h`, drive them with a harm signal, and floor them so the penalty cannot vanish.
3. Restate Proposition 2a, then use `π(K≥1)=0` under coupling in Exp 4.
4. Prove a finite-sample β guarantee for `predict_ds_pass`, or call it a heuristic. Evaluate it on at least 200 accepted candidates.
5. Use genuinely adaptive multi-turn attacks, a second judge and a human-labeled audit.
6. Prove a lower bound on certificate width. A characterization of when two-phase sampling beats subsampling would be the strongest version of this paper.

**What would change my score:** a pre-specified regime where the method beats subsample + CP at fully charged compute, with theory predicting that regime. Without it, I recommend a workshop note on the dominance condition and the range-degree barrier.
