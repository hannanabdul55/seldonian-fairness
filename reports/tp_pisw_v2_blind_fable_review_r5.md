# Blind review: "Exact Finite-Sample Two-Phase Certification for Multi-Attempt LLM Failure Risk"

**Blinding:** I opened only the manuscript. Session context showed me repo filenames, including prior review titles, but no contents. Claims marked **[recomputed]** come from fresh code written from the paper's formulas alone; scripts sit in a temp directory.

## 1. Summary and core claims

Multi-attempt risk factors as R = 1-(1-p₁)(1-q₀). The paper screens many prompts cheaply, escalates a subsample of the clean ones, and inverts an exact two-binomial test (Buehler-type, studentized ordering).

Claims:
1. Finite-sample validity with a random Phase-2 cap (Theorem 1).
2. Closed-form asymptotic crossover r* (Proposition 1).
3. 20–45% lower excess width than `Sub-ES-CP` on favorable synthetic laws.
4. Validation-screening comparison.
5. Minimax witness frontier for offline logs (Theorem 2).
6. No real-LLM gain.

## 2. Strengths

- **Core theory holds.** I found no fatal error in Theorem 1 or Proposition 1.
- **Core numbers reproduce [recomputed].**
  - Miscoverage is 0.049075 at (40,20) and 0.049725 at (40,40), both matching Table 1.
  - `exact_2bin_upper(0,1100,0,196)` = 0.015175, also matching.

| Cell | Exact `Fixed` ratio | Reported |
|---|---|---|
| `polar_80_20` (256) | 0.598 | 0.614±0.010 |
| `polar_70_30` | 0.618 | 0.624±0.011 |
| `polar_95_05` | 0.618 | 0.620±0.010 |
| `polar_80_20` (1024) | 0.555 | 0.547±0.009 |
| R = 2% | 0.666 | 0.644±0.013 |
| R = 1% | 0.727 | 0.714±0.013 |
| R = 0.5% | 0.789 | 0.797±0.013 |

- **Useful ablation.** Table 2D separates exact inversion from ordering choice.
- **Candid negative result.** Section 6 and the limitations do not hide the failed transfer.

## 3. Major weaknesses and audit

**M1. Theorem 2's frontier adds nothing over the Jensen baseline.**
- Let u = P(K≥1 | p) = 1-(1-p)^G and r = k/G. The target becomes φ(u) = 1-(1-u)^r, which is concave.
- The extremal witness is a line in u. So b_min(h₀) is the value at u=1 of the tangent to φ with intercept h₀.
- Closed form: b_min = 1+(r-1)(1-u₀)^r, where h₀ = φ(u₀) - u₀φ'(u₀).
- **[recomputed]** This tangent form equals the theorem's supremum on all 12 Table 4 rows, to three decimals.
- The envelope of those tangents is φ itself, i.e. `Jensen + CP`. With the same CP bound on u, every frontier witness is therefore dominated by `Jensen + CP`.
- The paper drops `cp_atleast1_full` for this reason but misses that the argument covers the whole frontier.
- Minimal range is also not minimal width. Where `poly_BET_split` wins, it does so by using more than 1{K≥1}, which the theorem does not address.

**M2. The abstract misreports the Bonferroni range.**
- It says `Bonf-CP` "ranges over 0.90–1.24x".
- Table 2 shows 1.336, 1.357, 1.376, 1.431 and 1.693.
- The true range is about 0.90–1.69x. Lindström–Madden's 1.07–1.37x also covers only six cells, which the abstract omits.

**M3. The "pre-registered fixed design" uses true-law costs.**
- Only G₁ and f₁ are fixed. The m₂ values of 190, 193 and 186 vary by law.
- **[recomputed]** They match (C - n₁c̄₁)/c̄₂ under the true p₁ and q₀: 190.5, 193.5, 186.8. Worst-case costs give 185.7 in all three.
- `Sub-ES-CP` sizing, m = C/c̄_full, likewise needs the true law.
- `real_exp2_perm` instead uses worst-case costs, spends 74.6% of budget, and yields 1.114x.
- Costs are thus handled inconsistently across rows. The hard-cap check covers only two cells.
- This need not favor the method, since worst-case sizing may hurt `Sub-ES-CP` more. It must still be disclosed and tested.

**M4. The "cost-matched" real-matrix row is not matched.**
- `Fixed (625,185)` spends 100.1% of C; `Sub-ES-CP` spends 94.9%.
- Under 1/√n scaling, 0.947 becomes about 0.972.
- The design was also resized after seeing the 1.114 result. Call it post hoc.

**M5. Suffix-max is mis-motivated, and its reported cost looks wrong.**
- Validity does not need it. With P(θ) defined by the unsmoothed g, F_S(s) ≤ P(R) still holds, and U < R gives P(R) ≤ δ from the supremum definition.
- Smoothing is needed for monotone bisection and the corner bound. The text instead credits it with "preserving exact validity" under variable caps.
- **[recomputed]** At (1100,190), S_stud is monotone in k₁ up to about 3e-6. Smoothing cost was 0.000 pp on 60 draws, against the reported mean of 0.031 pp and maximum of 0.11 pp.
- The reported figure may reflect envelope slack or tolerance. Please explain.

**M6. The certification-power claim depends on the chosen τ.**
- Each risk level gets one τ, and τ changes by row.
- **[recomputed]** The reported direction holds at those points, but the order reverses near the floor:

| R | τ | `Exact2Bin` | `Sub-ES-CP` |
|---|---|---|---|
| 1% | 0.015 | 0% | 13% |
| 1% | 0.02 | 17% | 13% |
| 0.5% | 0.015 | 0% | 37% |
| 0.5% | 0.02 | 80% | 37% |
| 2% | 0.08 | 99.6% | 99.1% |

- The reversal window is narrow. It exists because the zero-hit `Exact2Bin` bound exceeds the `Sub-ES-CP` one, as the paper's own Pilot C shows (1.021x).
- For very safe models, the method slightly loses. "Cleanly" is unjustified; show full power curves.

**M7. Sign error in Table 3B.**
- Five comparison rows report `BetaPost` minus rule. The `Naive_ValUB <= 0.203` row in the first split reports the opposite.
- NSF is 7.32% for naive and 8.08% for `BetaPost`, so the entry should be **+0.8 pp**, not -0.8.
- As printed, it makes `BetaPost` look better where it is slightly worse.

**M8. The unsafe count in Table 3B looks off.**
- **[recomputed]** Under the stated prior, P(R > 0.25) = 0.450, so about 2251±35 unsafe draws are expected per 5,000.
- The first split reports 2,146, roughly 3 SD low. Check the seed, prior, or count definition.

**M9. Baselines are weak.**
- Lindström–Madden uses m = min(n₁,M₂), discarding most Phase-1 data. Its loss is largely a sample-size effect: √(249/190) ≈ 1.14, against the reported 1.166.
- The stratified baseline uses a Bonferroni split, while the proposed method gets exact inversion.
- Missing comparisons: likelihood-ratio ordering, Berger–Boos, and approximate score or MOVER intervals with measured coverage.

**M10. Prompt usage is not equalized.**
- Two-phase uses 1,100 prompts. `Sub-ES-CP` uses about 200–284 in the k=256 polarized cells **[recomputed]**.
- The paper motivates its cap by prompt scarcity, yet never reports m_ES in Table 2.

**M11. Real evidence does not support practical relevance.**
- Pilots use the *first* 50 prompts of a dataset, not a random sample.
- Gains require low q₀ and concentrated hot prompts. No pilot established that regime.
- Table 5's ± values reflect simulation noise, not uncertainty from 50 prompts.
- A2 (0.945±0.016) is labelled a tie, though it sits over 3 SE below 1. B projected 0.848 before its post-audit rejection. "No meaningful gain" needs a stated threshold.

**M12. Novelty is modest.** The paper concedes that inversion, branch-and-bound and two-phase allocation are prior work. What remains is the ordering, the random cap, r*, and the application.

### Verified without objection

- Theorem 1(i)–(iii), including the R = 1 edge case.
- Proposition 1's variance identity, optimal ratio and η.
- Table 5's r* for all five pilots, plus η for Pilots C and D.
- NSF percentages in the six Table 3B rows that I compared.
- `Jensen + CP` means for the beta, polarized and homogeneous rows, assuming the definition 1-(1-u_CP)^(k/G).

## 4. Minor issues and clarity

- **Density is the main readability problem.** The abstract carries about 30 numbers, and table cells hold up to four quantities.
- **"Oracle" is not an oracle.** It loses to `Fixed` in several cells (0.680 vs. 0.644 at R = 2%). Rename it "model-selected".
- **Unneeded Monte Carlo.** Expected widths can be enumerated. One design appears as 0.614, 0.625, 0.617 and 0.593 across the text and tables; I get 0.598.
- **Mixed units in Table 2D's reading.** S_CP to S_stud (0.745 to 0.593) is a 20% relative saving, or 15 points of `Sub-ES-CP` width. The text says 15%.
- **`Pilot5` claim is too broad.** `Fixed` loses to it on five Table 2 rows, including (0.20, 0.005, r=100).
- **`Pilot10` comparison is weak.** The two gaps are under about 2.5 SE, with no paired test.
- **`polar_995_005`** lists R = 0.0051; zero background gives 0.0050. State ε.
- **`real_exp2`** has R₆₄ = 0.523 in Table 4 and 0.577 in Table 2. Explain the two estimands.
- **Undefined or late terms:** `Jensen + CP`, `union_kp_full`, `NSF`, f_A, κ.
- **θ = 1** is in the supremum, but q₀(θ,p₁) is defined only for θ < 1.
- **Hard-cap rule** of marking aborted prompts as failures needs a one-line monotonicity argument.
- **Table 1** reports maxima over grids, not suprema. Say so in the abstract.
- **Absolute widths** should accompany ratios. The `polar_80_20` gain is about 1.9 pp.

## 5. Verdict and scores

| Criterion | Score |
|---|---|
| Workshop track | **6/10**, weak accept, conditional on reporting fixes |
| Main conference / TMLR | **4/10**, reject in current form; major revision for TMLR |
| Confidence | **4/5** |

The central method is valid and its synthetic gains are real. The workshop score reflects that, plus the honest negative result. The lower score reflects limited novelty, a redundant second theorem, weak baselines and no positive real use case.

## 6. Conditions for acceptance

**Required for workshop:**
1. Correct the `Bonf-CP` range in the abstract (M2).
2. Fix the Table 3B sign and explain the 2,146 count (M7, M8).
3. Disclose true-law cost sizing, and add worst-case-cost rows for both methods (M3).
4. Relabel or rerun the "matched" row at equal realized cost (M4).
5. State the tangent/Jensen equivalence, and demote Theorem 2 to a remark or cut it (M1).
6. Correct the suffix-max rationale and explain its reported cost (M5).
7. Replace single-τ power claims with curves, including the near-floor reversal (M6).
8. Report m_ES and prompt counts (M10).

**Additionally required for TMLR / main conference:**

9. One real evaluation with n ≥ 1,000 randomly sampled prompts, ideally in a low-q₀ regime.
10. Exact stratified inversion and stronger two-binomial baselines.
11. Exact enumeration in place of Monte Carlo widths.
12. Rerun Pilot D without the `Goal:` artifact, with at least two annotators and agreement scores.
13. Restructure around one contribution. Move Sections 4 and 5 to an appendix or a separate paper.
