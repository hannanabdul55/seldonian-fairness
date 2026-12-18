# Blind review: "Exact Finite-Sample Two-Phase Certification for Multi-Attempt LLM Failure Risk"

**Basis:** I read only the manuscript. I recomputed selected numbers with my own code, written from its formulas, and opened no repository code, results or prior reviews. Blinding is imperfect: session context showed me repo filenames (including earlier review files) and the owner's name, but no contents.

## 1. Summary and core claims

Risk is R = 1 − (1−p₁)(1−q₀). A cheap Phase 1 screens n₁ prompts, and an expensive Phase 2 runs on a subsample of the clean ones. Claims:

1. **Validity:** Buehler-type inversion with a studentized ordering is exact, including under data-dependent caps M₂(X₁) (Theorem 1).
2. **Crossover:** two-phase beats single-stage early-stopping Clopper–Pearson (CP) asymptotically iff c̄₂/c̄₁ > r* (Prop. 1).
3. **Width:** 38–45% less excess width on polarized laws, 21–33% on rare-risk laws, 25–44% on synthetic red-teaming with q₀ ≤ 0.10.
4. **Transfer:** no real-LLM pilot met the ≥20% gate.
5. **Extensions:** validation screening, and an offline fixed-G dominance remark.

## 2. Strengths

- **Core theory is correct.** I found no error in Theorem 1(i)–(iii), Prop. 1 or Remark 1.
- **Main numbers reproduce.** My coarser solver gave:

| Cell | Ratio, mine / paper | Miscoverage, mine / paper |
|---|---|---|
| `polar_80_20 (256)` | 0.597 / 0.599 | 0.0281 / 0.028 |
| `polar_98_02` | 0.665 / 0.667 | 3.7e-4 / 4e-4 |
| `(0.20, 0.005, r=40)` | 0.562 / 0.564 | 0.0030 / 0.003 |
| `(0.30, 0.100, r=40)` | 0.744 / 0.747 | 0.0377 / 0.038 |
| Table 1 `(40,40)` at `(0.20, 0.20)` | – | 0.049725 / 0.049725 |
| Table 1 `(40,20)` at `(0.65, 0.65)` | – | 0.049075 / 0.049075 |

- **Other checks pass:** polarized and red-teaming design sizes, Table 3 rates, the prior P(R > 0.25) = 0.4505, and the pilot r* values.
- **Candid reporting:** negative transfer, unequal spend, power reversals and prompt consumption are all disclosed.

## 3. Major weaknesses and audit

### A. Errors to correct

**M1. Table 4's `union_kp_full` column contradicts its definition.** The text defines it as min(1, (k/G)·U_any), using the same U_any as `Jensen + CP`. The Jensen column reproduces; the union column does not:

| Cell | Jensen, mine / paper | Union, mine / paper |
|---|---|---|
| `homog_001`, G=4 | 0.565 / 0.565 | **0.814 / 0.922** |
| `homog_001`, G=16 | 0.521 / 0.522 | **0.673 / 0.911** |
| `beta_01_10`, G=16 | 0.373 / 0.372 | **0.441 / 0.914** |
| `polar_95_05`, G=16 | 0.228 / 0.228 | **0.251 / 1.000** |

The column looks like k times a bound on mean p. Winners do not change, but this baseline is badly understated.

**M2. Table 5, Pilot A1 is internally inconsistent.**
- It lists G₁ = 1 with c̄₂/c̄₁ = 45.4. At G₁ = 1, c̄₁ = 1.
- The 27 never-flagged prompts each cost 255 Phase-2 draws, so c̄₂ ≥ 27·255/46 ≈ 150.
- The reported 8,118 draws imply about 175, giving η ≈ 0.966 rather than 0.983.
- The value 45.4 fits G₁ = 4. The row appears to mix two designs, so its projected ratio needs rechecking.

**M3. Table 2E mislabels a power reversal as Type-I error.**
- The τ = 0.015 header says "Type-I at R ≥ 1%". At R = 1%, R < τ, so certifying is correct.
- There `Sub-ES-CP` has 13.1% power (I get 0.1313) and `Exact2Bin` has 0.0%.
- The text's list of reversals omits this cell.

**M4. The pilot summary is wrong.** The text says `Pilot5` trails `Fixed` on 4/6 polarized/eps cells. Table 2 shows **6/6**: 0.727/0.599, 0.659/0.620, 0.786/0.618, 0.683/0.555, 0.750/0.662, 0.847/0.745. The 4/6 count belongs to `Pilot10`. This understates the weakness of a deployable adaptive variant.

**M5. "`Exact2Bin` guarantees ≤ 0.04938 everywhere" is false as written.** That is a maximum over a finite search on selected designs. Table 1 itself reports 0.049725 at `(40,40)`. The theorem guarantees 0.05.

### B. Substantive concerns

**M6. The default method is beaten by a known refinement.** Berger–Boos (1994) is narrower on all six Table 2D cells, by 0.032–0.067 ratio units, and is also valid. "No γ tuning" is weak when γ = 10⁻³ is a conventional fixed choice. Losing bisection monotonicity is a computational inconvenience, not a statistical reason.

**M7. Headline gains need favorable conditions.**
- They use oracle costs, p_hot = 0.5 and a fixed G₁ = 4. With G₁ = 4, the ratio is 0.884 at p_hot = 0.1 and 0.999 at 0.02.
- `Fixed` loses badly on homogeneous risk (1.504x).
- The abstract credits `Model-Selected` with abstaining "cleanly" but omits that it uses **true law parameters**.

**M8. Prop. 1 does not describe the operating designs.** It omits the n₁ ≤ 1,100 cap, which binds in the headline cells. For `polar_80_20 (256)` I get:

| Quantity | Value |
|---|---|
| Neyman Phase-1 share | ≈ 32% (actual 7.7%) |
| Uncapped η | ≈ 0.40 |
| Cap-aware asymptotic ratio | ≈ 0.54 |
| Exact ratio | 0.599 |

A cap-aware version is easy and more useful.

**M9. Prompts are treated as free.** `Fixed` uses 1,100 prompts against 249 for the baseline in the lead cell. Where held-out prompts are scarce or need curation, "equal compute" is not equal cost. Disclosure is not enough; a per-prompt cost sensitivity is needed.

**M10. There is no positive real-data evidence.** The pilots use the first 50 prompts, non-randomly, with one annotator, and report posterior projections. `real_exp2_perm` only ties, after post-hoc sizing. Real failures look unpolarized, which undercuts the motivating regime.

**M11. The guarantee covers judge flags, not harm.** Pilots show 20–100% false positives among flags where audited, and unflagged outputs were never checked. False negatives would make the bound anti-conservative for true harm. This belongs next to the estimand definition, not only in Limitations.

**M12. "Zero false certifications in 13,500 unsafe draws" is weak evidence.** Most unsafe candidates fail validation before reaching D_s. Report how many actually reached it. At matched acceptance, all three rules are nearly identical, so Section 4 adds little.

**M13. Novelty is modest.** The paper calls itself an application and extension. The inversion follows Buehler/Li and the allocation follows Neyman. New pieces are the variable-cap envelope, which rarely matters at operating sizes, and the explicit r* comparison.

## 4. Minor issues and clarity

- **Density is the largest presentation problem.** There are ten tables, with cells holding up to four quantities. The abstract is nearly unreadable. Sections 4 and 5 belong in an appendix.
- **No figures.** A phase diagram is promised in the Section 3 title but never shown.
- **Limitation 1 range:** "0.817–1.021x" excludes the 0.808x quoted in the same sentence.
- **Table 2F:** `beta_01_01` is itself a Beta law, yet coverage fails (0.180–0.310). "Parametric Beta under-coverage" does not explain why.
- **MOVER:** the exact variant is not specified. Its worst violation is 5.86%, so describe the size as well as the failure.
- **Table 1:** underflow appears as both `< 1e-300` and `0.0`.
- **"Pre-registered gate":** give a registration reference or say "pre-specified".
- **`real_exp2_perm`:** attributing the 0.854 ratio "strictly" to spend, from a square-root match, is too strong.
- **G₁ = 4, f₁ = 0.25:** state whether these were chosen before seeing the benchmark laws.

## 5. Verdict and scores

| Venue | Score | Recommendation |
|---|---|---|
| Workshop | **6/10** | Weak accept, conditional on M1–M5 |
| Main conference / TMLR | **4/10** | Reject; major revision for TMLR |
| Confidence | **4/5** | Theory and key exact cells checked; Monte Carlo, MOVER, LP and GPU results not reproduced |

The core is sound and the negative result is useful. The errors are fixable and none invalidates Theorem 1 or the main exact cells I checked. For TMLR, the gap is evidence and focus.

## 6. Conditions for acceptance

**Workshop (required):**
1. Fix the Table 4 union column or its definition.
2. Reconcile Pilot A1's G₁, cost ratio, η and projected ratio.
3. Correct the Table 2E header and add the R = 1%, τ = 0.015 reversal.
4. Change 4/6 to 6/6 for `Pilot5`, and discuss it.
5. Replace "guarantees ≤ 0.04938 everywhere" with "guarantees ≤ 0.05; observed grid maximum…".
6. State in the abstract that `Model-Selected` uses true parameters and headline gains use oracle costs.
7. Shorten the abstract and move secondary tables to an appendix.

**TMLR (additional):**
1. Run a random real-LLM evaluation with n ≥ 1,000, ideally in a regime where r* predicts a gain.
2. Make Berger–Boos the default, or justify rejecting it with exact-sum comparisons.
3. Add a cap-aware Prop. 1 and a per-prompt cost sensitivity.
4. Lead with a deployable law-agnostic selector, not oracle variants.
5. Audit judge false negatives with at least two annotators and report agreement.
