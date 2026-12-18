# Blind review: "Exact Finite-Sample Two-Phase Certification for Multi-Attempt LLM Failure Risk"

**Scope.** In the repo I read only the draft and Figure 1. I also wrote an independent solver in `/tmp/blindrev` from the paper's definitions. It uses a dense p1 grid for the supremum instead of `BnB`, so it is a cross-check, not a certificate.

## Verdict

- **Math is sound:** I found no error that invalidates a theorem.
- **Numbers hold:** almost everything I could recompute reproduces. Exceptions are the Monte Carlo noise in M3 and one small atom difference in Table 1.
- **Weak points:** modest novelty, gains only on synthetic laws, an abstract that underplays this, and very dense writing.

## Proof check

| Result | Status | Notes |
|---|---|---|
| Thm 1(i) | Correct | `U < R` implies `P(R) ≤ δ`, then the discrete CDF bound. R=0, R=1 and `M2=0` cases are handled. |
| Thm 1(ii) | Correct | The newly included `p1 ∈ (θ, θ']` case is covered by `q0(θ,θ)=0` plus stochastic dominance. |
| Thm 1(iii) | Correct | `q0(θ,·)` decreases in `p1`, so the corner `(a, q0(θ,b))` is right. |
| Thm 1(iv) | Correct | Union bound is right. R=1 needs `1-γ/2 > δ-γ`, always true. Both monotonicity cases hold. |
| Prop 1(a)–(c) | Correct | Identity, optimal ratio, `r*` and convexity all check. |
| Prop 2 | Closed forms correct | Strict `m2 < m_ES` needs a qualifier (minor 1). The `S_stud` violation example at `δ=0.025, m2=1, n1=10` is real. |
| Remark 1 (text and App. D) | Correct | `B_min(h0)` and tangent-envelope dominance hold. Its proof is inline in App. C; **App. D has none**. |

## Number check

**Reproduced:**
- **Table 1:** every worst-point value I ran matches to all printed digits, except `(60,30)` `S_stud`: I get `0.049719`, paper `0.049673`. That is the direction expected from conservative `BnB` slack.
- **Table 2:** design sizes, `SubES` widths and misses, spend percentages, and WC/Ora conversions match. Polarized `Fixed` and `Fixed-BB` ratios match within about `0.003`.
- **Table 2 (other rows), Table A2, Table 3 `S_CP`:** I used a coarser sampled check; all agree within about `0.02`.
- **Table 4:** all entries match.
- **Table 5:** prompt CIs, `r*` and `η_feas` match. CrIs match up to simulation noise.
- **Tables A3, B1, C1:** `η` values and design sizes, NSF rates and CIs, `B_min(h0)`, and the non-`real_exp2` `Jensen + CP` values match.
- **MOVER:** the `5.54%` and `5.86%` violations are real.

**Not verifiable from the paper alone:** pilot and `Quad-Sel` Monte Carlo cells, Table 5 projections, `Lindström–Madden` and Wilson columns, SABER audit, B1 raw counts, betting columns, `real_exp2` rows, and the newest arXiv citations.

## Abstract and Figure 1

Every abstract range matches the tables:

| Abstract claim | Source values |
|---|---|
| `37–44%` / `41–51%` | `0.562–0.628` / `0.493–0.594` |
| `21–33%` / `21–38%` | `0.667–0.790` / `0.616–0.791` |
| `25–44%` / `29–50%` | `0.558–0.747` / `0.497–0.708` |
| `0.8–12%` trim | beta row to `k=1024` row |

Figure 1 agrees with Tables 2 and A2, and its caption is accurate. The abstract's problems are omissions (M1).

## Major issues

None of these is a correctness error.

**M1. Abstract does not call the headline gains synthetic.**
- "Synthetic" appears only in the `Berger–Boos` trim sentence. The `37–44%` and `25–44%` claims read as general results.
- It also omits the near-tie red-teaming row `(0.295, 0.418)` at `0.984x`/`0.962x`. "Low-q0" excludes it silently.
- **Fix:** add "on synthetic laws" to both claims and mention the high-q0 near-tie.

**M2. "Deployable" depends on a favorable `G1`.**
- `G1=4` is justified by its `93.75%` detection at `p_hot=0.5`, the same law that gives the headline.
- With `p_hot` unknown, the same design gives `0.820–1.069x`. `Pilot5`, which needs no such guess, gives `0.659–0.786x` on the headline cells.
- Validity is law-agnostic; efficiency is not. Section 3.2 half-says this, but the abstract should say it.

**M3. Table A1 prints Monte Carlo noise as if it were a trend.**
- All five rows have `w_A f_A = 0.20`, so the pooled law is identical at fixed `eps`. `Exact2Bin Fixed` cannot depend on the split.
- Printed values drift `0.612, 0.623` (`eps=0`) and `0.643, 0.654, 0.675` (`eps=1e-4`). The exact oracle-sized values are `0.599` and `0.662`.
- At `50%` purity the bold flips: stratified `0.658` against exact pooled `0.662`. The text says "ties", but the bold says pooled wins.
- **Fix:** use the exact sums already in Table 2 and remove that bold.

**M4. A simple valid baseline is missing.**
- The paper defines `Jensen + CP` but uses it only offline. Run online (screen many prompts at G, then extrapolate), it beats `Sub-ES-CP` on `homog_001`.
- I get about `0.76x` at an oracle-chosen `G=63, n=1091`, with miss `0.049`. The paper reports that cell as a tie or loss.
- It gives no gain on the three other laws I tried (`polar_80_20`, `eps=1e-3`, `p_hot=0.02`), so the main claim survives.
- **Fix:** one sentence for a workshop, a full column for a journal.

**M5. Pilot procedure is underspecified.**
- The paper says `2,560` rollouts cover about `170` prompts, or about 15 rollouts per prompt. A full `k=256` pilot would cover only about 12 prompts.
- So the pilot truncates, and then `q0` at `k=256` is not directly observed. The paper never says how it is estimated.
- **Fix:** state the per-prompt pilot depth and the extrapolation rule.

**M6. Novelty is narrow.**
- The random cap `M2(X1)` is the main theoretical extension, yet it binds with probability `≤ 8.5e-175` in operating designs. There the method is Buehler inversion plus Berger–Boos on a product of two binomials.
- The real contribution is the LLM mapping, the operating envelope and the honest negatives. Lead with those.

**M7. No positive real-LLM evidence.** Pilots use 50 non-random prompts, one annotator, no false-negative audit, and a known prompt artifact in `Pilot D`. All of this is disclosed, so it is acceptable for a workshop but not for a journal.

## Minor issues

1. **Prop 2:** strict `m2 < m_ES` can fail once `m_ES` is floored. Example: `c1=1, c2=10, p1=0.001, C=20` gives `m_ES=1, n1=2, m2=1`. The proof admits this; the statement should say "continuous compute" or carry the slack condition.
2. **Table 4 text:** "raises power substantially across τ ∈ [0.02, 0.05]" conflicts with the `(2%, 0.025)` reversal and the small `17.1%` vs. `13.1%` gain at `(1%, 0.02)`.
3. **Table 4, τ=0.020, `Fixed-BB`:** this column is tolerance-sensitive. `U_BB(7,0) ≈ 0.01998` barely clears. At `tol=5e-5` I get `9.8%` and `69.8%` instead of `17.1%` and `80.2%`. Add a note.
4. **Section 3.2:** says `G1 ∈ [16,64]` is "required" for softer `p_hot`, but Table A2 shows `G1=8` gives `0.670x` at `p_hot=0.2`.
5. **Same cell, different values:** `polar_80_20` `Quad-Sel64` is `0.574` (Table 2) and `0.554` (Table A2). `Fixed` is `0.599/0.600`, but `0.625±0.016` in the A3 note. Use exact values or explain.
6. **Abstract:** `0.04898` is a rounded-up bound; the observed maximum `0.048973` rounds to `0.04897`.
7. **"Strictly conservative":** means "never below the exact bound". Say that, and repeat the floating-point caveat near Theorem 1.
8. **Table A1:** state whether the stratified allocations use oracle `f_A`.
9. **Figure 1:** the legend should mark `Quad-Sel64` as non-deployable. The y-label overflows the panel, and the x-axes are categorical, not to scale.
10. **Presentation:** Table 2 packs several numbers into each cell, and the "Reading Tables" bullets are walls of text. Cut Table 2 to about 6 rows, move the rest to an appendix, and halve the abstract's numbers.

## What TMLR would need

- At least one real-LLM setting with direct end-to-end certification, on a random sample of several hundred prompts or more. A well-powered negative result would also do.
- Multiple annotators, agreement statistics, and a false-negative audit.
- A clean `Pilot D` rerun without the `Goal:` artifact.
- A data-driven `G1` rule with a robustness or regret analysis across `p_hot`.
- Online `Jensen + CP` and multi-stage (`G1 < G2 < k`) baselines.
- Interval arithmetic or a certified error bound for the solver.
- A sharper theoretical distinction from Li (2026), and released code.
- A refocused paper: the SABER audit, screening study and offline witnesses read like separate papers.

## Scores

| | Score |
|---|---|
| **Workshop** | **7/10** (accept) |
| **TMLR** | **4.5/10** (major revision) |
| **Confidence** | **4/5** |

## Are any fixable Workshop-level blockers remaining?

**No.** The proofs hold, the recomputed headline numbers reproduce, and the negatives are disclosed.

Four text or table edits are still worth making before submission; none needs new experiments:
1. Add "synthetic" and the `G1`/`p_hot` dependence to the abstract (M1, M2).
2. Put exact pooled values in Table A1 and fix the bold (M3).
3. State the pilot depth and how `q0` is estimated (M5).
4. Qualify Prop 2's strict inequality and the Table 4 power sentence (minor 1, 2).

I did not check venue formatting. At about 9,900 words including appendices, a strict page limit would force cuts to the main text.
