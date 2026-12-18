# Blind Referee Report: "Exact Finite-Sample Two-Phase Certification for Multi-Attempt LLM Failure Risk"

**Basis of review.** I read only the manuscript. I also wrote standalone scripts from the paper's formulas to check its numbers. Results from those scripts are marked **[recomputed]**. I did not check citations online. My session metadata listed repository file names, including some that look like earlier reviews, but I opened none of them.

---

## 1. Summary of Claims and Contributions

The paper studies upper confidence bounds for R = 1 − (1 − p₁)(1 − q₀), where a cheap Phase-1 screen precedes an expensive Phase-2 evaluation. It claims five contributions:

1. **`Exact2Bin`:** an exact test inversion with variable second-stage size M₂(X₁), suffix-max smoothing and corner-bound branch-and-bound.
2. **Crossover rule:** two-phase allocation beats early-stopping Clopper–Pearson (`Sub-ES-CP`) asymptotically iff c̄₂/c̄₁ > r\*. Finite-sample simulations accompany it.
3. **Screening rule:** a posterior-predictive rule for passing candidates from validation to safety testing.
4. **Offline witnesses:** polynomial witnesses for archived fixed-G logs, plus a Markov–Brothers range barrier.
5. **Negative result:** a 50-prompt real-LLM pilot study finding no gain.

---

## 2. Overall Recommendation and Confidence

| Track | Rating | Confidence |
|---|---|---|
| (a) ML/Safety workshop | **6/10, weak accept, conditional on the required edits in §6** | 4/5 |
| (b) Main conference | **4/10, reject** | 4/5 |
| (b) TMLR | **Major revision** | 4/5 |

**Workshop.** The core theory is correct, and the enumeration table reproduces. The paper is unusually open about its limitations. The problems in the offline section and the abstract can be fixed by editing and one added baseline.

**Main conference / TMLR.** Four issues block acceptance:
- A one-line valid baseline beats the proposed offline method in at least 6 of 12 cells.
- The stated reason for the negative result contradicts the paper's own Table 5.
- No real certification run was completed.
- The adaptive selector loses to a fixed design on most of the cells used to promote it.

---

## 3. Strengths

1. **Theorem 1 is correct, and the method is implementable from the text.** My independent implementation matched nine of the ten Table 1 entries to all six printed decimals. The tenth, `(60,30)` studentized, gave 0.049719 against 0.049673, which is consistent with my grid search being slightly less conservative than branch-and-bound. **[recomputed]**
2. **Proposition 1 is clean and useful.** The variance identity, r\* and η_feas are right, and every r\* and η_feas value I checked in Tables 2 and 5 reproduces. **[recomputed]**
3. **The estimand is handled carefully.** Fixing G_ref in the target keeps the compared bounds on the same population quantity.
4. **Compute accounting is strict.** Pilot cost is charged and pilot data are never pooled into inference.
5. **Negative findings are reported**, including a matched-acceptance comparison that undercuts the paper's own screening rule.
6. **The judge audit is informative.** Refusals flagged as unsafe are a real hazard for best-of-k risk estimates.

---

## 4. Weaknesses

### Major

**M1. Table 4 omits a simple valid baseline that beats the proposed method.**
Because k/G ≥ 1, Jensen's inequality gives E[(1−p)^k] ≥ (E[(1−p)^G])^{k/G}. Therefore

R_k ≤ 1 − (1 − R_G)^{k/G}.

Plugging in the full-n Clopper–Pearson upper bound on R_G gives an exact, distribution-free bound. It is never looser than the paper's `(k/G)*CP(K>=1)`, and it needs no LP, sample split or betting. My simulation used n = 1000 and 4,000 trials per cell. **[recomputed]**

| Cell | G | `poly_BET_split` (paper) | Jensen + CP | Better |
|---|:-:|:-:|:-:|---|
| `beta_01_10` | 4 | 0.630 | **0.521** | Jensen |
| `beta_01_10` | 8 | 0.503 | **0.451** | Jensen |
| `beta_01_10` | 16 | 0.389 | **0.372** | Jensen |
| `homog_001` | 4 | 0.676 | **0.565** | Jensen |
| `homog_001` | 8 | 0.630 | **0.538** | Jensen |
| `homog_001` | 16 | 0.590 | **0.521** | Jensen |
| `polar_95_05` | 4 | **0.483** | 0.621 | poly |
| `polar_95_05` | 8 | **0.347** | 0.403 | poly |
| `polar_95_05` | 16 | **0.212** | 0.229 | poly |

- Miscoverage of the Jensen bound was 0 on the beta and polar cells and at most 0.051 on `homog_001`, within noise of 0.05.
- I could not evaluate `real_exp2`, because the paper's baseline is capped at 1.000 there.
- The claim of outperforming baselines "across all 12 benchmark cells" survives only because this comparator is missing.
- The bound is nonlinear in the observed moments, so Theorem 2 does not constrain it.

**M2. The explanation of the negative result contradicts Table 5.**
The abstract says the models "lack the sparse-yet-polarized failure structure required by r\*". Section 6 repeats this. Yet c̄₂/c̄₁ exceeds r\* in **four of five** configurations:

| Run | c̄₂/c̄₁ | r\* | η_feas |
|---|:-:|:-:|:-:|
| 2A-1 | 45.4 | 8.81 | 0.983 |
| 2A-2 | 55.3 | 5.51 | 0.962 |
| 2A-3 | 62.1 | 1.84 | 0.871 |
| 2A-4 | 255 | 1.02 | 0.752 |
| Exp 4 | 31.7 | 40.9 | 1.000 |

By Proposition 1, the first four favour two-phase allocation. The absence of a gain must come from η_feas being near 1 (2A-1, 2A-2), judge false positives (2A-3), or zero-count finite-sample behaviour (2A-4). The r\* condition is not the reason.

**M3. The "negative result" is closer to an untested hypothesis.**
- No real run was completed, so "no real workload yielded a realized certification gain" is true by construction.
- The 0/50 result does not exclude the favourable regime. The paper's own positive cell `polar_95_05` has R = 0.05, and 0/50 has probability 0.95⁵⁰ ≈ 0.077 there. **[recomputed]**
- In Exp 4, r\* = 40.9 rests on p₁ = 0.0098, which is pure Jeffreys smoothing of zero hits. At p₁ = 0.058, the paper's one-sided upper bound, r\* is about 7.3, which reverses the inequality.
- The Exp 4 prediction also depends on the cost unit. The reported GPU-second ratio of 86.96 exceeds 40.9, while the call ratio of 31.68 does not.
- In fairness, η_feas stays at 0.98 or above in both Exp 4 alternatives, so "little to gain" is robust. "Proposition 1 explains the abstention" is not.
- §3.2 reports hard-budget ratios of **0.916x / 0.975x on `real_exp2`**, a real Qwen matrix. These are below 1 and appear to conflict with the abstract and with Limitation 1. They need reconciling.

**M4. The adaptive selector is not shown to be worth using.**
- `Fixed` beats `Pilot5` in all four polarized cells, both `eps` cells and both low-q₀ red-teaming cells.
- `Pilot10` beats `Fixed` only on `polar_80_20` and `polar_70_30` at k = 256, by 0.018 and 0.034.
- The abstract credits the selector with "22%–46%" on red-teaming. The 46% is `Fixed` (0.535); the best pilot figure there is 0.568, or 43%.
- The selector's real value is abstaining on `homog_001`, but it abstains only 5.7–7.0% of the time on `beta_01_10` and loses 9–10%.
- **`Oracle64` scores 1.127 on `homog_001`.** Given true parameters and an option to return `Sub-ES-CP`, it should score 1.000. It is also worse than `Pilot5` (1.023), so it is not an "upper reference bound". This contradicts "defaulting to `Sub-ES-CP` when single-stage wins" and suggests a selector defect, possibly from three-node quadrature.

**M5. The positive regime is narrow and under-explored.**
- All headline gains use p_hot = 0.5 with essentially zero background. Under that law, 8 to 16 draws identify nearly every vulnerable prompt.
- There is no p_hot sweep. This matters more than the `eps` sweep, since p_hot of 0.02–0.1 would raise q₀ sharply.
- A per-draw background of only 3×10⁻⁴ already pushes `Pilot5` to 0.847.
- The motivation is "rare" failures, yet most positive cells have R between 0.2 and 0.3.

**M6. The screening contribution is not demonstrated.**
- At matched acceptance, `BetaPost` is statistically indistinguishable from the naive rule (4.9% vs. 4.4%).
- Its remaining claim is being "budget-aware" across splits, but only **one** budget configuration is reported. The claimed advantage is therefore untested.
- The 0.90 threshold is itself a tuning choice.

### Minor

1. **Proposition 1 proof typo.** The text states u₂²/(1−p₁) = (1−p₁)q₀(1−q₀). In fact u₂²/(1−p₁) = q₀(1−q₀). The needed quantity is (1−p₁)u₂² = (1−p₁)²q₀(1−q₀). The final formulas are correct.
2. **Footnote 1 is off by a factor of ten.** 0.015625 − 0.015175 = 0.00045, which is **0.045 pp**, not 0.45 pp.
3. **Theorem 2 is mostly vacuous where it is invoked.** With h(0) = 0 and k = 64 it requires b ≥ 2.53 at G = 4, but only 0.63 at G = 8 and 0.16 at G = 16. It cannot explain looseness at G = 8.
4. **Threshold inconsistency.** G < √(k/2) at k = 64 gives G ≤ 5, not G ≤ 4. The natural threshold from the theorem is √(0.632k) ≈ 6.4.
5. **Table 3 footnote.** It lists four acceptance points but five NSF values, and says "all three rankings" while showing two.
6. **`True R` appears slightly off.** The closed form gives 0.2000, 0.2202 and 0.2591 for `polar_80_20` at eps ≈ 0, 1e-4 and 3e-4 (k = 256). The table prints 0.201, 0.221 and 0.260. The base `eps` is never stated. **[recomputed]**
7. **Width ratio is ambiguous.** Is it a ratio of means or a mean of ratios? Per-trial U − R can be near zero or negative when a bound misses, which makes per-trial ratios and P(ratio ≤ 0.80) ill-defined.
8. **`Fixed` is mislabelled.** With f₁ = 0.25 on `polar_80_20` (256), the n₁ cap binds and the effective share is about 0.077. **[recomputed]**
9. **Table 2B overclaims.** "Any intra-source heterogeneity" rests on three points with f_A ≤ 0.667. The crossover between 0.667 and 1.0 is unexplored, and `eps` varies across rows.
10. **Zero miscoverage over 100 trials** only supports an upper limit of about 3%. It also signals conservatism.
11. **Undefined distributions.** `heavy_tail` is never defined, and several quoted cells are not tabulated.
12. **Redundant condition.** M₂(k₁) = 0 and k₁ = n₁ are the same event when m₂,plan ≥ 1.

---

## 5. Section-by-Section Technical Audit

### Abstract and §1
- The estimand definitions and the invariance of R_k to G₁ are correct.
- The abstract is far too dense, at five numbered paragraphs with code identifiers.
- Three abstract claims need correction: the 46% attribution (M4), the r\* explanation (M2) and "all 12 cells" (M1).
- The "iff" statement holds for a **fixed G₁**. Since r\* and c̄₂/c̄₁ both depend on G₁, the abstract should say so.
- The Seldonian framing does not address multiplicity when several candidates are tested on the same D_s.

### §2 `Exact2Bin` and Table 1
- **Sampling model:** correct. Clean prompts are exchangeable given X₁, so X₂ | X₁ is Binomial(M₂, q₀).
- **Theorem 1(i):** correct. The written proof should add the final step: R > U implies the p-value at R is at most δ, an event of probability at most δ.
- **Theorem 1(ii), θ-monotonicity:** correct. The case p₁ ≤ θ follows from g̃ being non-increasing in q₀. The case p₁ in (θ, θ′] follows from comparison with the boundary point p₁ = θ, q₀ = 0. Fix the wording "strictly increases … ≥", and move the parenthetical about binomial CDFs, which justifies the next clause.
- **Theorem 1(iii):** correct.
- **Bisection:** "exact" should read "conservative up to `tol`". Branch-and-bound returns an upper envelope, so any accepted upper endpoint remains valid.
- **Table 1:** reproduced. It covers a 10×10 grid, so it is a check and not a supremum.
- **Novelty:** modest. Test inversion is valid for any ordering statistic, and the suffix-max is a computational relaxation. An ablation against a Bonferroni pair of Clopper–Pearson bounds would show what exact inversion buys.

### §3 Proposition 1, Tables 2 and 2B
- **r\* algebra and feasibility:** correct. m₂\*/n₁\* = (1−p₁)√(q₀c̄₁ / [(1−q₀)p₁(1−p₁)c̄₂]), which is below 1−p₁ exactly when c̄₂/c̄₁ > r\*. The boundary case recovers `Sub-ES-CP`.
- **Asymptotics versus practice:** η_feas near 0.26 becomes 0.57 in practice. A version of Proposition 1 that includes the n₁ cap would be more useful.
- **Baseline validity:** exact `Sub-ES-CP` miscoverage ranges from 0.031 to 0.048 on the cells I checked. The reported values above 0.05 are therefore Monte Carlo noise. **[recomputed]**
- **Table 2 r\* column:** it appears to use a different G₁ per row (16 for `polar_80_20` at k = 256, 8 for `polar_95_05`). This should be stated.
- **Pilot10 at k = 1024** is no better than `Pilot5` (0.697 vs. 0.683), which suggests selector noise.

### §4 Screening and Table 3
- The rates and Brier baselines I checked are arithmetically consistent.
- Mid-range overconfidence of 12–13 pp is disclosed.
- The central claim needs several validation/safety budgets, with the naive margin held fixed (M6).

### §5 Offline Fixed-G and Table 4
- **Remark 1:** an informal decomposition, acceptable as a remark.
- **Theorem 2:** correct, including constants. Markov on [0,1] gives 2G²; centring H at b/2 gives bG²; 1 − (1−1/k)^k ≥ 1 − e⁻¹; and the mean value theorem finishes the proof.
- **Interpretation:** overextended. The theorem bounds the range b, not the width of the resulting confidence bound.
- **Dominance certificate:** sensible, but it relies on floating-point root finding. "Certified" needs an error bound or interval arithmetic.
- **Baselines:** inadequate (M1).

### §6 Real-LLM Pilots and Table 5
- The Clopper–Pearson intervals, r\* values and zero-count ratio I checked reproduce. I obtain 0.015168 for `(0/1100, 0/196)`, consistent with the reported 0.015175 at the stated tolerance. **[recomputed]**
- 2A-1 (0.960±0.010) and 2A-2 (0.945±0.016) are called ties although both lie more than three Monte Carlo SEs below 1. State a practical-equivalence margin.
- The Exp 4 sample sizes (`n1 = 45/91`) do not fit the `51.2k / 60k` column header.
- Exp 4's q₀ is called "uninterpretable", yet it is used to confirm Proposition 1. These positions are incompatible.
- 2A-3 and 2A-4 confound framing with judge strictness, as disclosed.
- One annotator and no false-negative audit are serious limits for a judge-validity claim.

### §7 Related Work, Limitations, References
- **Unfinished references:** "SABER Authors" and "Conversation-Risk Certification Authors" are placeholders. The text cites "Kwon et al., 2025", which has no matching entry.
- **Li (2026)** is central to the novelty claim, so the paper should state precisely what is inherited from it.
- **PPI and Active Statistical Inference** are described as purely asymptotic. From memory, both lines of work include non-asymptotic variants; please verify.
- **Missing topics:** Berger–Boos-style nuisance-parameter p-values, and partial-verification designs.
- The limitations list is thorough, but Limitation 1 conflicts with the 0.916x / 0.975x figures (M3).

---

## 6. Questions for Rebuttal and Required Edits

### Questions
1. Does `poly_BET_split` beat the Jensen + Clopper–Pearson bound on `real_exp2`? When should a practitioner prefer the polynomial witness?
2. Why does `Oracle64` fail to choose G₁ = 0 on `homog_001`?
3. How was `Fixed` (G₁ = 4, f₁ = 0.25) chosen, and was that before seeing any results?
4. How do the gains change for p_hot in {0.02, 0.05, 0.1, 0.2}?
5. How do the 0.916x / 0.975x `real_exp2` results fit with "no real workload" showing a gain?
6. How wide is the interval on r\* for each Table 5 row once uncertainty in p₁ and q₀ is propagated?
7. Does the `BetaPost` 0.90 rule hold its NSF target when (n₁, m₂) changes on either split?

### Required for workshop acceptance
1. Add the Jensen baseline to Table 4 and revise contribution 4 and the abstract.
2. Rewrite the r\* explanation of the negative result in the abstract and §6.
3. Describe the pilot study as inconclusive projections, and reconcile the `real_exp2` hard-budget numbers.
4. Correct the 46% attribution, and state plainly that `Fixed` beats `Pilot5` on every favourable cell.
5. Explain or fix the `Oracle64` anomaly.
6. Limit the Theorem 2 interpretation to G values where it binds.
7. Fix the proof typo, the 0.45 pp error, the Table 3 footnote, the base `eps` and `True R` values, the Exp 4 budgets and the placeholder references.
8. Define the width-ratio estimator.

### Additionally required for a main conference or TMLR
1. At least one completed real-LLM certification run with n ≥ 1,000 prompts, ideally on a model with sparse but concentrated failures.
2. A p_hot sweep and a cap-aware version of Proposition 1.
3. A Bonferroni two-bound ablation for `Exact2Bin`.
4. Screening results across several budget splits.
5. Multi-annotator judge validation that includes unflagged outputs.

**Bottom line.** The online inference theory is sound and reproducible. The offline claim does not survive a simple baseline, and the stated reason for the negative result is inconsistent with the paper's own numbers. I support workshop acceptance once the eight listed edits are made, and I do not support main-track acceptance in the current form.
