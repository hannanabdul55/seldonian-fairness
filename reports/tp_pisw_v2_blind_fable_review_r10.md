# Blind review: "Exact Finite-Sample Two-Phase Certification for Multi-Attempt LLM Failure Risk"

**Verdict:** the maths is sound apart from one over-general claim in Proposition 2. Two Abstract claims contradict the paper's own tables, and a third mixes deployable with oracle-sized results. All three can be fixed in text plus four extra table cells.

**Method:** I read only the draft and Figure 1. I re-derived the proofs by hand and recomputed many cells with my own code, written outside the repo.

**Not recomputed:**
- All Monte Carlo cells, real-LLM projections and `real_exp2` rows.
- Tables A1 and A4 (only the Beta-law truths in A4 were checked).
- Exact `Fixed`/`Fixed-BB` values for four of the five red-teaming rows, because my run hit its time limit.
- The existence of cited papers, including arXiv:2611.00711.

## Proof check

| Result | Verdict |
|---|---|
| Thm 1(i) | Correct, including the `R=0`, `R=1` and `M_2=0` cases. |
| Thm 1(ii) | Correct. Wording is too weak: the returned upper bracket is always certified, so it is fully conservative, not "up to `tol`". |
| Thm 1(iii) | Correct. |
| Thm 1(iv) | Correct: union bound, `R=1` argument and monotonicity on `[L, 1)`. |
| Prop 1(a), (b) | Correct. `r*` and `eta_feas` re-derived. |
| Prop 1(c) | Correct. The proof only covers the budget-binding case. Add one line for `m_2cap = (1-p_1)n_1max`, where the ratio is 1. |
| Prop 2 | Closed forms and inferiority are correct **given** the strict-minimizer premise. The claim that `S_stud` meets it "whenever `n_1 >= m_2,plan`" is false for general `delta`. |
| Remark 1 | Correct for `k >= G` with Clopper–Pearson evaluation. It does not cover betting evaluation of two-value witnesses. |

**Prop 2 counterexample:** at `delta = 0.025`, `m_2 = 1`, `n_1 = 10`, `(0,0)` is not the strict minimizer of `S_stud`. My scan found no failures at `delta = 0.05`, and only `m_2 = 1` failures for the smaller `delta` values tried. No reported number changes. Restrict the claim to the `delta` and designs used, or state a condition on `z`.

## Major issues

**M1. Abstract presents oracle-sized `p_hot` results as deployable.**
- The sentence's subject is "deployable worst-case splits", but `0.782–0.981x` comes from Table A2, whose `m_2` values (205, 215, 220, 218) need true-law costs.
- My recomputation with the deployable `(1100, 185)` split, against the same oracle `SubES`:

| `p_hot` | Paper BB (oracle) | Deployable BB | Deployable unconditional |
|---|---|---|---|
| 0.2 | 0.782 | **0.819** | 0.842 |
| 0.1 | 0.887 | **0.957** | 0.975 |
| 0.05 | 0.944 | **1.033** | 1.047 |
| 0.02 | 0.981 | **1.069** | 1.078 |

- The deployable method misses the 0.80x gate at `p_hot = 0.2` and **loses** by `p_hot = 0.05`. This is a qualitative change, not a rounding issue.
- Fix: add these cells to Table A2 and correct the Abstract and Figure 1(a) caption.

**M2. Abstract's headline range omits rows from its own stated class.**
- It claims 37–44% (41–51% BB) on polarized `k >= 256` laws with `p_hot = 0.5, eps = 0`.
- Table 2's rare-risk rows are in that class and show `0.667`, `0.728`, `0.790`: gains of 33%, 27% and 21% (BB 38%, 32%, 21%).
- The `R = 1%` and `0.5%` rows already use the deployable `(1100, 185)` split.
- "Reading Tables 2–4" repeats the error with `0.493–0.594x`.
- Fix: add "for `R >= 5%`" and report 21–33% (21–38% BB) for rare risk.

**M3. The "Berger–Boos trims 2–12%" claim is false at `eps = 1e-3`.**
- Table 2 gives `0.872` to `0.860` (1.4%, 0.012 units) and `0.937` to `0.922` (1.6%, 0.015 units).
- The text claims 2–12% and 0.022–0.078 units across all positive-signal cells. Table A2 falls to 0.7%.
- Fix: "1–12%, 0.012–0.078 units" for Table 2.

**M4. Limited novelty and no positive real-LLM result.**
- Validity is the standard Buehler and Berger–Boos argument. The variable cap is the new part, yet it binds with probability at most `8.5e-175` in the operating designs.
- All five pilots fail the 0.80x gate. They use 50 non-random prompts and one annotator.
- The paper discloses this honestly, so it is acceptable for a workshop but not for a journal.

**M5. `G_1 = 4` is not justified as a law-agnostic choice.** Sizing is law-free given `G_1`, but the choice of 4 is unexplained, and the best `G_1` moves from 8 to 64 as `p_hot` falls. State when and how it was chosen, or add a `G_1` sensitivity table.

**M6. Readability.** The Abstract holds dozens of numbers, Table 2 mixes several comparators per cell, and Theorem 1 embeds its proof in its statement. Move the proofs and about half of Table 2 to an appendix.

## Minor issues

1. **Figure 1(b):** the caption lists `Fixed-BB (WC)`, but that curve is not plotted. This is the recommended deployable method.
2. **Table 2, `eps = 1e-3`:** `SubES` miscoverage is printed as `0.048`. I get `0.0434` at `m = 282`; the width matches.
3. **Bolding:** Tables 3 and A2 bold oracle-sized cells, against the stated rule for Tables 2–4.
4. **Figure 1 caption:** degradation starts at `eps = 1e-4`, not `3e-4`.
5. **`SubES (Ora)` spend:** "99.7–99.9%" does not cover every row. I get 99.5% at `R = 0.5%` and 99.2% for `r = 100`.
6. **Rounding:** `1.385` is reported as `1.38`, and the Beta truths should be `0.185` and `0.454`. `0.048973` is not `<= 0.04897`.
7. **`Pilot5` vs `Pilot10`:** `0.727` against `0.596` on `polar_80_20` is a large unexplained gap.
8. **"Certified" branch-and-bound:** it uses floating point, not interval arithmetic. Say so.
9. **"Pre-specified" 0.80x gate:** give evidence or soften the wording.
10. **Reproducibility:** there is no code or data availability statement.

## Numerical consistency

**These match:**
- Four of the Table 1 worst points I tried, and two `MOVER` violations.
- The Table 2 `SubES` widths I recomputed, and `(n_1, m_2 | m_ES)` sizing for the polarized, `eps`, homogeneous and red-teaming rows.
- `Fixed`/`Fixed-BB` for `polar_80_20` (both budgets), rare-risk, `eps = 1e-3` WC and the first red-teaming row, to about 0.002.
- Table 3 `Bonf-CP`, `MOVER` and `Lindström–Madden`, and all of Table 4.
- Table 5 `r*`, `eta_feas` and confidence intervals.
- Table B1 rates and differences, and Table C1 `B_min`.

**Abstract claims:**

| Claim | Status |
|---|---|
| Grid maxima `0.049725` / `0.048973` | Supported |
| BB trims 2–12% | **Incorrect** (M3) |
| BB trims 5–12% in Table 3 | Supported |
| 37–44% / 41–51% on polarized laws | **Incorrect as scoped** (M2) |
| 25–44% / 29–50% on low-`q_0` red-teaming | Supported |
| `0.640–0.922x` under background flags | Supported |
| `0.782–0.981x` under softer `p_hot` | **Mislabelled as deployable** (M1) |
| Homogeneous `1.009x` / `1.632x` | Supported |
| Pilots `0.808–1.021x` | Supported; the Pilot D counterfactual (`1.126x`) is separate |
| Two-value witnesses dominated | Supported under CP evaluation |

## Needed for TMLR

1. A positive real-LLM result, or a reframing as a methods-plus-negative-result paper, on several hundred randomly sampled prompts.
2. Multiple annotators, with judge false negatives measured.
3. A clean Pilot D rerun without the `Goal:` artifact.
4. A principled `G_1` rule and deployable results throughout.
5. Regimes where the variable cap binds, or a smaller theory claim.
6. Comparison with sequential or betting-based valid alternatives, and a sharper distinction from Li (2026).
7. Released code and a much clearer presentation.

## Scores

- **Workshop: 6.5/10** now, about 7.5 once M1–M3 are fixed.
- **TMLR: 4.5/10.**
- **Confidence: 4/5.**

## Are any fixable Workshop-level blockers remaining?

**Yes, three: M1, M2 and M3.** M1 is the most serious, because the deployable method loses in cells where the Abstract implies it wins. M2 and M3 need text changes only; M1 also needs the deployable `p_hot` cells above, which you should confirm with your own solver.

Fix the Figure 1(b) caption mismatch and the Prop 2 qualifier in the same pass; neither blocks alone. I found no validity error in Theorem 1, so with those fixes I would recommend workshop acceptance.
