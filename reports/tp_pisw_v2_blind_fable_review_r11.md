# Blind review: `reports/tp_pisw_v2_workshop_draft.md`

**Process:** I read only the draft and Figure 1. I also wrote my own solver from the draft's formulas, without using repo code, and recomputed many of the cells.

**Verdict:** accept-leaning workshop paper. I found no proof error that breaks a claim, and the numbers reproduce well. One appendix definition is wrong and distorts a main-text conclusion. The abstract also mislabels some results as deployable.

## Proof check

| Result | Status | Notes |
|---|---|---|
| Thm 1(i) | Correct | `U < R` gives `P(R) ≤ δ`, then `F_S(S) ≤ δ`. The `R = 0`, `R = 1` and `M_2 = 0` cases are handled. |
| Thm 1(ii) | Correct for exact `P(θ)` | The "exceeds by at most `tol`" clause does not carry over to the implementation (Minor 1). |
| Thm 1(iii) | Correct | `q_0(θ, ·)` is decreasing, and `g̃` is non-increasing in both arguments. |
| Thm 1(iv) | Correct | The union bound, the `R = 1` case at `p_1* = L_{γ/2}`, and the growing-interval monotonicity all hold. |
| Prop 1(a) | Correct | Algebraic identity. |
| Prop 1(b) | Correct, proof terse | Skips the Cauchy–Schwarz step and the case where the constraint binds (Minor 2). |
| Prop 1(c) | Correct | Convexity and the `η_cap = 1` case hold. |
| Prop 2 | Correct | Needs `n_1 ≥ m_{2,plan}` as a general hypothesis (Minor 3). |
| Remark 1 | Correct | The `B_min` formula, tangent argument and Jensen step hold. Limiting dominance to Clopper–Pearson evaluation is right. |

## Numerical check

**Reproduced by my solver:**
- **Table 1:** 10 of the 11 small-grid cells I tried match to six decimals. The other, `(60,30)`, gave `0.049719` vs. `0.049673`. My `p_1` grid only lower-bounds the supremum, so this is not evidence of an error.
- **Table 2:** tested `Fixed` and `Fixed-BB` ratios agree within about `0.002`. These cover `polar_80_20`, `95_05`, `98_02`, `99_01`, `995_005`, two red-teaming rows, and the `eps` sweep (`Fixed-BB` WC only).
- **Table A2:** `Fixed-BB (WC)` matches for `p_hot = 0.2` to `0.02`.
- **Table 4:** all two-phase entries match.
- **Prop 2:** the minimum margin is `9.3e-4`, as stated. `S(0,1) > S(0,0)` also holds in all 15 designs I checked.
- **MOVER:** the `5.54%` and `5.86%` violations reproduce.
- **Closed-form values:** `η_feas`, `η_cap`, `r*`, design sizes, spend percentages, Table 5 `r*`/`η`, Table C1 `B_min`, the synthetic-law `Jensen + CP` values, and the `0.4505` prior all match.
- **Table B1:** rates and differences agree with the printed counts.

**Not verified:** Table 5 projections and audit labels, pilot and `Quad-Sel` Monte Carlo, SABER (Table A4), LP/betting columns in Table C1, the B1 simulation itself, hardware timings, and citations, including Li (2026).

## Abstract and Figure 1

| Claim | Status |
|---|---|
| Grid maxima `0.04973` / `0.04898` | Supported |
| `37–44%` / `41–51%` on polarized laws | Supported by WC rows |
| `21–33%` / `21–38%` on rare risk, "deployable" | **Mislabeled:** upper ends come from a non-deployable row (Major 2) |
| `25–44%` / `29–50%` on low-`q_0` red-teaming | Numbers right, **scope wrong:** these are not `G_1 = 4` designs (Major 2) |
| `0.640–0.922x`, `0.820–1.069x` | Supported, but values above `1` are losses, not "weakening" |
| `Berger–Boos` trims `1–12%` across positive-signal Table 2 cells | True only where reported; `beta`, `homog` and `real_exp2_perm` are blank (Major 3) |
| All listed negatives | Supported |

Figure 1 matches Tables 2 and A2 at every plotted point.

## Major issues

1. **Table A1 defines `f_A` incorrectly, and the conclusion inherits the error.**
   - The note (line 236) calls `f_A` "the fraction of all hot prompts lying in stratum A". The numbers show it is the **hot fraction within stratum A**.
   - `w_A · f_A = 0.20` in every row, which is the total hot share.
   - Row 3 costs about `51.2k` under the within-stratum reading but `61.6k` under the stated one.
   - Row 3's `δ/2` ratio is `0.847` under the within-stratum reading and `1.437` under the stated one. The paper reports `0.873`.
   - All hot prompts therefore sit in stratum A in every row. What varies is stratum **purity and size**, not how broadly vulnerability spreads. Lines 164 and 236 both need rewriting.

2. **The abstract calls non-deployable results deployable.**
   - The `33%` and `38%` endpoints come from `polar_98_02`, tagged `[Ora m2=186]`.
   - I computed the deployable `m_2 = 185` design: `0.667x` and `0.616x`. The range survives, so report that row instead.
   - Table 4 has the same problem. At `R = 2%, τ = 0.04`, `Fixed-BB` power is `81.3%` at `m_2 = 186` but `79.7%` at `185`.
   - The `G_1 = 4, n_1 ≤ 1,100` qualifier does not describe the red-teaming designs, which use `G_1 = 1, n_1 = 1,000`.

3. **The recommended bound is missing where the method struggles.** `Fixed-BB` is blank for `beta`, `homog` and `real_exp2_perm`. My values on `homog_001` are `0.996x` (oracle) and `1.596x` (WC), so the conclusion holds, but readers should see them. There is also no `γ` sensitivity.

4. **The theoretical novelty is narrow.** The cap binds with probability at most `8.5e-175` in the large designs, and suffix-max smoothing changes widths by about zero. The headline gains come from known Buehler and Berger–Boos inversion plus Neyman-style allocation. The draft admits this, but the abstract leads with the cap extension.

5. **There is no positive real-model evidence.** Gains appear only on favorable synthetic laws. The pilots use 50 non-random prompts, one annotator and posterior projections. This is disclosed and acceptable for a workshop, but not for a methods journal.

6. **The draft is very hard to read.** The abstract is a wall of ratios, Table 2 packs several quantities into single cells, and four appendices cover loosely related topics. This is the largest acceptance risk.

## Minor issues

1. Theorem 1(ii)'s `tol` guarantee holds for exact `P(θ)`. The code compares a looser branch-and-bound envelope, and the draft itself reports a `0.0059 pp` maximum excess, above `tol = 1e-5`. State that the implementation is conservative but not `tol`-tight.
2. Add the Cauchy–Schwarz equality condition and the binding case to the Prop 1(b) proof.
3. State `n_1 ≥ m_{2,plan}` as a hypothesis of Prop 2, not only for `S_CP`. Also address rounding of `m_ES`.
4. "Maximal finite-sample sharpness" overclaims. `Berger–Boos` loses slightly at `R = 0.5%` and at two `τ = 0.03` entries in Table 4.
5. `S_Wilson`, the exact stratified method and the pilot procedure are not defined well enough to reproduce.
6. State that `S_stud` keeps `z_{1-δ}`, not `z_{1-δ+γ}`, under `Berger–Boos`. My match depends on this.
7. Pilot5 is called deployable but compared with oracle-sized `Fixed`. Compare it with `Fixed (WC)` too.
8. Report WC spend for the `eps` rows. I get about `87%` at `eps = 1e-3`, outside the header's `95.9–99.1%`.
9. The `polar_{a}_{b}` naming rule does not parse `polar_995_005`.
10. Table A1 gives no Monte Carlo standard errors.
11. In Figure 1, dark blue means oracle `Fixed` in panel (a) but WC `Fixed` in panel (b). Panel (a) omits `Fixed (WC)`, panel (b)'s legend covers part of a line, and the axis should say the denominator is oracle `Sub-ES-CP`.
12. Give an anonymized code link, not just local paths.

## Needed for TMLR

- A real-model setting with a realized gain, or a full reframing as a negative or diagnostic study.
- A random, larger prompt sample, multiple annotators, and an estimate of judge false negatives.
- `Berger–Boos` in every cell, a `γ` sweep, and a comparison of candidate orderings.
- A fully specified adaptive method that competes without oracle costs.
- Interval arithmetic or a rigorous floating-point error bound, if "exact" stays in the title.
- A sharper novelty comparison with Buehler, Berger–Boos and Li.
- Removal or separate publication of Appendices B and C.

## Scores

- **Workshop: 7/10**
- **TMLR: 5/10**
- **Confidence: 4/5**

## Are any fixable workshop-level blockers remaining?

**Yes, two. Both need only small corrections, with no change to the method or proofs:**

1. Correct the `f_A` definition and the conclusions drawn from it (lines 164 and 236).
2. Fix the abstract's "deployable" and `G_1 = 4` scope, ideally by reporting `polar_98_02` at `m_2 = 185` in Tables 2 and 4.

I found **no mathematical, validity or headline-number blocker**. With those two fixed, I would consider it ready for workshop submission. I would also strongly recommend shortening the abstract and simplifying Table 2, and filling in the missing `Fixed-BB` cells is worthwhile but not blocking.
