# Blind review: "Exact Finite-Sample Two-Phase Certification for Multi-Attempt LLM Failure Risk"

**Review basis.** I read only the manuscript. I recomputed many of its numbers with my own code, written from its definitions (scratch scripts in `/tmp/blindrev.M75s`). Session metadata exposed the repository name, author identity and some file names, so author blinding was imperfect. I opened none of those files.

## 1. Summary & Core Claims

The paper certifies R = 1 − (1−p₁)(1−q₀) in two phases: a cheap screen on n₁ prompts, then expensive completion on a subsample of the clean ones. Claims:

1. **Validity:** Buehler-type test inversion stays exact under the random clean-pool cap M₂(X₁) (Theorem 1).
2. **Crossover:** a cost-ratio condition says when two-phase beats single-stage (Proposition 1).
3. **Gains:** excess width falls 38–45% on polarized synthetic laws, 21–33% on rare-risk laws, and 25–44% on synthetic red-teaming.
4. **Real models:** no practical gain, reported as a negative result.

## 2. Strengths

- **Theorem 1 is correct.** I checked (i), (ii) and (iii), including the R = 1 edge cases, the p₁ ∈ (θ, θ′] step and the corner-bound direction. The paper rightly says smoothing is needed for computation, not validity.
- **Proposition 1 algebra is correct,** including r*, η_feas and the cap-aware formula.
- **Most exact numbers reproduce.**
  - Table 1: 13 of 14 checked maxima match to the printed digits. The other, (60, 30), gives 0.04972 on my coarser grid against 0.049673.
  - Table 2: designs, `SubES` widths and `Fixed` ratios match within solver tolerance on every polarized, rare-risk, `eps` and red-teaming cell.
  - Table 3: `Bonf-CP`, `Lindström–Madden` and `MOVER` match on the polarized cells.
  - Table 4: matches to within about 1 pp.
- **The `MOVER` audit is useful.** I confirm 5.54% at (40, 20) and 5.86% at (1000, 30).
- **Candor is unusual:** power reversals, unequal-spend disclosure, rejected pilots and a failed pre-specified gate are all reported.

## 3. Major Weaknesses & Mathematical/Statistical Audit

**M1. The homogeneous `Fixed` ratio of 1.504x appears wrong (Table 2, abstract, Section 3).**
- For the printed design (1100, 509 | 554), the paper's own variance formula gives **1.022**.
- My finite-sample inversion, with caps enforced, gives about **0.98–1.04**. The reported 1.504 ± 0.060 is roughly 8 standard errors away.
- The same code reproduces the other cells, so a general error on my side is unlikely.
- Possible causes: the printed design is not the one run, or branch-and-bound did not converge at high θ. I cannot tell which from the text.
- This matters because 1.504x is the main evidence that a fixed design is dangerous and that adaptive pilots earn their cost. At about 1.02x, that argument largely disappears.

**M2. The headline method is dominated by a known one.**
- Berger–Boos (1994) is narrower in all six Table 3 cells.
- The paper checks its validity only on a (40, 20) grid. I checked 42 points at each of the four operating sizes and found a maximum miscoverage of 0.0490, so it looks valid there too.
- The reasons given for preferring `Exact2Bin` (no γ, simpler bisection) are conveniences. Berger–Boos should be the primary method, with a stated validity result.

**M3. The abstract misstates results.**
- **Berger–Boos "another 3%–7%":** these are ratio points. The relative reduction from Table 3 is **5–12%** (0.555 to 0.487 is 12.3%).
- **"0.884–0.966x at p_hot ≤ 0.1":** this omits the p_hot = 0.02 row of Table A2, which shows **0.999x**. I get about 0.99 exactly.
- **Pilots "0.955–1.013x" on homogeneous risk:** a 5% pilot that then abstains has 95% of the budget left, which gives a ratio of about **1.025**. The 0.955 is Monte Carlo noise, not performance.

**M4. The gains depend on a narrow family of laws.**
- Headline gains use p_hot = 0.5 with an exactly zero background rate. With G₁ = 4, the screen then catches 94% of hot prompts.
- They shrink quickly: 0.745x at eps = 3e-4, 0.884x at p_hot = 0.1, about 1.0x for the Beta law, and 0.968 ± 0.025 for the post-hoc matched real matrix.
- No evidence shows that real models fall in the favorable region. The paper's own pilots suggest otherwise.

**M5. The "canonical f₁ = 0.25" is not what was run at k ≥ 256.**
- The n₁ ≤ 1,100 cap binds in every such cell. Phase 1 receives 7.7% of budget on `polar_80_20 (256)`, not 25%.
- The effective design is "screen every available prompt". The paper should say so.

**M6. Cap-aware Proposition 1 predicts poorly where it matters.**
- The text cites k = 256, where η_cap is 0.540 and the exact ratio is 0.599.
- At k = 1024, Table A3 gives η_cap = **0.379** against an exact **0.555**, with no comment.
- The expected number of Phase-2 hits there is below 1, so the normal approximation fails. State a validity condition such as a minimum m₂q₀.

**M7. Baselines are incomplete.**
- Active inference and betting estimators are dismissed for 1/ρ inflation, but never compared numerically.
- There is no multi-stage screen (for example 4, 16, 64, k), the natural competitor under a prompt cap.
- The law-agnostic `SubES` baseline leaves up to 30% of budget unspent on the polarized laws. A sequential, budget-exhausting version is the fair deployable comparison.
- Table A1 shows simple stratification beating `Exact2Bin` by more than 2x (0.262 vs 0.612) when strata isolate risk. This belongs in the main text.

**M8. The real-model evidence is weak even as a negative result.**
- It uses the first 50 prompts, one annotator, flagged outputs only, and no false-negative estimate.
- G₁ differs by pilot (1, 4, 2, 1, 0) with no stated selection rule, so selection on the same data may bias the projections.
- Pilot D has a known prompt artifact, and Pilots B and C confound framing with judge mode.
- The r* intervals, such as [7.57, 36629], support almost no conclusion about abstention.

**M9. Theoretical novelty is modest.** Validity follows from test inversion on a finite sample space with any fixed ordering. The crossover is standard Neyman allocation under a constraint. The new parts are the suffix-max envelope and its corner bound, and the paper reports that smoothing changes width by at most 0.0097 pp.

## 4. Minor Issues & Clarity

- **Judge false negatives (Section 1):** "Any nonzero false-negative rate makes a judge-flag bound anti-conservative" is false. False positives can offset false negatives. Write "can make".
- **Appendix B contradicts Table B1:** the text says 0–1 unsafe candidates reach D_s under (400, 80) screening. `Plugin_Seldonian_2x` sends **5**.
- **Appendix B value:** the rules coincide within 0.7 pp at matched acceptance, so this section could be cut.
- **"Strict θ-monotonicity" (Section 3):** Theorem 1 proves only non-increasing.
- **Rare-risk text:** it claims strong gains "across τ ∈ [0.02, 0.05]", then lists two reversals at τ = 0.025 inside that range.
- **`ModSel64` uses true-law parameters.** Call it an oracle, and do not bold it as the best method.
- **Proposition 1b** is cited in the abstract but never labeled in the body.
- **Line 79** contains invalid LaTeX, a double subscript in `m_2_{\mathrm{cap}}`.
- **"Supremacy inversion"** should be "supremum inversion".
- **Undefined or odd notation:** `heavy_tail` is never defined, and `beta_01_10` meaning Beta(0.1, 10) is confusing.
- **Remark 1:** two-value witnesses are *dominated by* `Jensen + CP`. The abstract says they "reduce to" it.
- **Presentation is a serious barrier.** The abstract holds dozens of numbers, table cells hold up to four quantities, internal function names leak into the prose, and there are no figures.

## 5. Verdict & Numerical Scores

| Track | Score |
| :--- | :---: |
| Workshop | **5/10** (borderline; 6–7 if conditions 1–4 are met) |
| Main conference / TMLR | **4/10** (reject, major revision) |
| Confidence | **4/5** |

The core mathematics is sound and most numbers reproduce. One prominent result appears wrong, the proposed bound is dominated by a 1994 method, and no real setting shows a benefit.

## 6. Concrete Conditions for Acceptance

**Required for the workshop:**
1. Resolve the 1.504x cell with an exact summation and a convergence check. If it is about 1.02x, rewrite the abstention and pilot claims.
2. Correct the three abstract misstatements in M3.
3. Make Berger–Boos primary, or clearly recommend it, with a validity statement and operating-size checks.
4. Fix the false-negative claim and the Appendix B contradiction.
5. State that the prompt cap, not f₁ = 0.25, sets the k ≥ 256 designs. Report the k = 1024 failure of η_cap.
6. Cut the abstract to about 200 words. Add one figure of ratio against p_hot and eps.

**Additionally required for TMLR or a main conference:**

7. Add numerical comparisons with active/betting inference, a multi-stage screen, and a budget-exhausting single-stage baseline.
8. Run a real-model study on several hundred randomly sampled prompts, with G₁ fixed in advance, at least two annotators, and audited unflagged outputs.
9. Either show one realistic setting with a gain at matched spend, or reframe the paper as a characterization of when two-phase certification does not help.

**Not checked:** `ModSel64` and pilot simulations, Table A1, the Table A4 audit, most Table C1 bounds, `real_exp2` widths (they need the underlying data), and whether the 2026 citations exist.
