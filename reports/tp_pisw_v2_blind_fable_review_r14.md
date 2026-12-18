# Blind review: *Exact Finite-Sample Two-Phase Certification for Multi-Attempt LLM Failure Risk*

**Verdict:** math correct, checked numbers hold, no workshop blocker. One fixable Major remains: readability. Two more Majors need new work, not edits.

**Method:** I read only the draft and Figure 1. I wrote my own `Exact2Bin`/`Berger–Boos` solver in a temp directory, with no repo code. Session context did show repo filenames, including earlier review files; I opened none.

## Summary
Paper certifies R = 1−(1−p₁)(1−q₀) by Buehler-type inversion with a random clean-pool cap, plus Berger–Boos restriction. Gains are large on polarized synthetic laws. No real-LLM pilot reaches the paper's own `0.80x` target, and paper says so.

## Proof check

| Result | Verdict |
|---|---|
| Thm 1(i) validity | Correct. `M₂=0` and R ∈ {0,1} cases handled. |
| Thm 1(ii) θ-monotonicity | Correct. Suffix-max step is needed and used properly. Upper-envelope bisection is conservative. |
| Thm 1(iii) corner bound | Correct. |
| Thm 1(iv) Berger–Boos | Correct. Union bound, R=1 case and growing-interval monotonicity all hold. |
| Prop 1(a)–(c) | Correct. I reproduce `0.402`, `0.540`, `0.340`, `0.379`. |
| Prop 2 | Correct, including integer slack condition. My gaps on 8 large designs are all ≥ `9.3e-4`; the stated `δ=0.025, m₂=1, n₁=10` violation is real. |
| Remark 1 | Correct. Limited to Clopper–Pearson evaluation, as stated. |

Wording nit: Appendix C says Jensen is applied to `u(p)`. It is applied to concave φ(u).

## Number check

**Reproduced to rounding or within about 0.002:**
- **Table 1:** 6 of 7 small-grid maxima I tested match exactly. `(60,30)` gives `0.04972` vs `0.04967`, within my coarser grid's error.
- **Table 2:** `SubES` widths, sample sizes and spends for parametric rows. All synthetic `Fixed-BB` cells except `beta`.
- **Table 3:** `Bonf-CP`, `MOVER` and `Lindström–Madden` columns.
- **Table 4:** every entry.
- **Table A2:** all `Fixed-BB` cells at `G1=4, 8, 16`.
- **Table A3:** both η columns, designs and sample sizes.
- **Table B1:** all rates and intervals, and the `0.4505` prior.
- **Table C1:** parametric `Jensen + CP`, `B_min`, and `beta` values of `R₆₄^max`.
- **Table 5:** r*, η and prompt intervals.
- **Text claims:** online `Jensen + CP` `0.758x` at `G=63, n=1091`; `MOVER` violations `5.54%` and `5.86%`.

**Solver caveat:** first-pass unconditional `Fixed` values ran up to `0.004` low. A finer grid gave `0.5989` for the headline cell, matching `0.599`. I did not finish fine-grid reruns for every unconditional cell.

**Not verified:** pilots, `Quad-Sel64`, `S_CP` and Wilson orderings, Table A1 ratios, SABER simulations, betting columns, `real_exp2` results, Table 5 projected ratios.

## Abstract and Figure 1
- All abstract ranges match the tables.
- "Headline" has two meanings. `Pilot5` `0.659–0.786x` covers 4 cells, but "6/6 headline cells" adds two ε cells, where range reaches `0.847x`.
- `0.808–1.021x` omits Pilot D's counterfactual `1.126x`/`1.047x`.
- Figure 1 agrees with Tables 2 and A2 and its caption.

## Major issues
1. **Readability (fixable).** Abstract packs dozens of numbers and uses `p_hot`, `eps`, `G1`, `Pilot5` and `BB` undefined. Table 2 mixes deployable, oracle, exact and Monte Carlo results across 11 columns. *Fix:* cut abstract to about 150 words and 4–5 numbers. Keep 6–8 rows and 5 columns in main Table 2; move the rest to appendix.
2. **No positive real-LLM evidence (needs new experiments).** Pilots use 50 non-random prompts, one annotator and an unmeasured false-negative rate. Pilot D has a known prompt artifact.
3. **Narrow win region, modest novelty (mostly inherent).** Default `G1=4` is justified by detecting `93.75%` of `p_hot=0.5` prompts, the same law behind headline gains. Deployable `G1=4` already misses `0.80x` at `p_hot=0.2`. Theory is a careful extension of Buehler and Berger–Boos, not a new principle.

## Minor issues (all fixable)
1. **False statement, Table A2 note.** It says `G1=8` trails `G1=4` "only" at `polar_98_02` and `eps=1e-3`. It also trails at `p_hot=0.02`: `1.081x` vs `1.069x`.
2. **Wrong design in one cell.** `polar_98_02` `Bonf-CP` `1.225` matches `m2=186`. At the labelled `m2=185`, I get `1.229`.
3. **Tolerance contradiction.** Footnote 1 puts Table 3 at `1e-4`; Table A3 note puts it at `1e-5`. Printed `0.599` fits `1e-5`.
4. **Table A4, `real_exp2` sizes.**
   - `G=36` at `40k` gives n = 1,111, outside the stated `2,500–5,000`.
   - `22%` spend arises only from a capped `40k, G=8` run, which is not listed.
   - `0.425 at 99%` fits both `10k, G=9` and `40k, G=36`.
   - *Fix:* one line per configuration.
5. **Table A4 bolding.** `0.105` is 21/200, 95% CI about `[0.066, 0.156]`. Not evidence of failure at a `0.10` target.
6. **"All seven" `G1=16` laws** omits `polar_70_30` and `k=1024`. I get `0.617x` for `polar_70_30`, so adding it helps.
7. **`SubES (WC)` spend** of `70.2%–95.0%` excludes rare-risk rows, which run about 98–99.5%. Say so.
8. **Table 4 text** lists `(1%, 0.02)` as an exception, but it is still a gain: `17.1%` vs `13.1%`.
9. **`homog_001` oracle row** uses Monte Carlo with ±`0.018`. Exact sum is feasible; I get `0.9956` for `Fixed-BB`.
10. **Pilot D audit** gives "~10/14" and "~4/50". Report exact counts.
11. **Table A2 bold rule** ("`<= 0.80x` or `< 1.000x`") is ambiguous. Pick one.

## Scores

| | Score |
|---|---|
| Workshop | **6.5/10**, weak accept; about 7 after readability fix |
| TMLR | **4.5/10**, not ready |
| Confidence | **4/5** |

## Needed for TMLR
- Random prompt sample of several hundred or more, with at least one real setting where the method wins, or a reframe as a characterization paper.
- Two or more annotators, agreement statistics, and an audit of unflagged outputs.
- Goal-free Pilot D rerun, and framing separated from strict judging.
- `G1` rule fixed in advance and tested on held-out laws, including continuous ones.
- Public code, and ideally interval arithmetic to back "exact".

## Are any fixable workshop-level blockers or fixable Major Issues remaining?
- **Workshop-level blockers: No.** I found no proof error, invalid guarantee or false headline claim.
- **Fixable Major Issues: Yes, one.** Abstract and Table 2 density (Major 1), fixable by editing alone.
- Majors 2 and 3 are disclosed and acceptable for a workshop. Text edits cannot remove them.
- Fix Minors 1–4 before submission. They are factual slips a careful reviewer could catch.
