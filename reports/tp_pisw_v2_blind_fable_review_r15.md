# Blind review: Exact Finite-Sample Two-Phase Certification for Multi-Attempt LLM Failure Risk

**Scope.** Opened only the draft and Figure 1. I recomputed results with my own code, written from the paper's formulas. Context did show me repo filenames, including earlier review rounds, but I opened none of them.

## Verdict

| | |
|---|---|
| Workshop score | **7/10** (accept) |
| TMLR score | **5/10** (major revision) |
| Confidence | **4/5** |
| Workshop-level blockers remaining | **None** |
| Fixable Major Issues remaining | **One: presentation (M1)** |

The maths is correct, the numbers reproduce, and negative results are reported openly. Weak points are readability, modest novelty, and no positive real-LLM result.

## Proof check: no errors found

- **Theorem 1(i):** Correct. `U < R` implies `P(R) ≤ δ`, and `F_S(s_obs) ≤ E[g̃] ≤ P(R)` finishes it. The `R = 0`, `R = 1` and `M₂ = 0` edge cases hold.
- **Theorem 1(ii):** Correct. Newly admitted `p₁ ∈ (θ, θ']` are dominated by `p₁ = θ, q₀ = 0`. Bisection on the BnB envelope stays conservative even if that envelope is non-monotone, because exact `P` is monotone.
- **Theorem 1(iii):** Correct. Both monotonicities point the needed way.
- **Theorem 1(iv):** Correct. The union bound is valid, `R ≥ p₁ ≥ L` puts `R` in the search range, and the `q₀ = 1` argument via `1 − γ/2 > δ − γ` holds.
- **Proposition 1(a)–(c):** Correct. I re-derived the identity, the optimal ratio, `r*`, and the cap-aware case. It is asymptotic only, as stated.
- **Proposition 2:** Correct, including floored `m_ES`. The smallest ordering gap I found was `9.32e-4`, at `(1100, 54)`, which supports the claimed `≥ 9.3e-4`. The stated counterexample (`δ = 0.025, m₂ = 1, n₁ = 10`) does violate strict minimization.
- **Remark 1:** Correct, with Clopper–Pearson evaluation as the paper specifies.

## Numerical check

| Item | Result |
|---|---|
| Table 1 | All 5 small-grid worst-point values I tested match to 6 decimals |
| Tables 2, A2, A5 | 15 exact-sum designs match within about `0.002x`; high-`q₀` RT row agrees within MC error |
| `SubES` widths and misses, design sizes, spends | Match wherever recomputed |
| Table 4 | All three laws reproduce; `U_BB(7,0)` sensitivity to `tol` confirmed |
| Table A3 | `η_feas`, `η_cap` and design sizes match |
| Table 5 | `r*`, `η_feas` and prompt CIs match |
| Table A4 | Spend percentages and the `21/200` CI match; one rounding slip (minor 3) |
| Table B1 | All NSF rates, CIs, differences and the `0.4505` prior match |
| Table C1 | `B_min`, `Jensen + CP` and the beta `R₆₄^max` limits match within rounding |
| MOVER violations | `5.54%` and `5.86%` confirmed |
| Figure 1 | Agrees with caption, Table A2 and Table A5 |

**Not recomputed:** `Pilot5`/`Pilot10`, `Quad-Sel64`, Table A1 stratified cells, other Table 3 orderings, SABER runs, betting bounds, Table B1 simulations, and anything needing real data. I checked these for internal consistency only. I did not look up citations.

## Major issues

**M1. Presentation is too dense (fixable).**
- **Abstract:** It uses `Jensen + CP`, "two-value offline witnesses" and `0.80x` without explaining them. It lists Proposition 1, a heuristic, under "we prove". It also omits that bounds cover judge-flagged failure, not true harm.
- **Table 2:** Cell meaning changes by row. The `Fixed` header promises `vs Ora | vs WC, spend`, but rare-risk rows give ratio, width and spend, while RT rows give ratio, width and miss. The homogeneous row also embeds an unrelated baseline.
- **"Reading Tables" bullets:** Each packs roughly ten results into one paragraph.

**M2. Headline gains come from a law matched to the default (partly fixable by wording).** `G₁ = 4` is justified by detecting 93.75% of `p_hot = 0.5` prompts, and the 41–51% and 21–38% gains use exactly that `p_hot`. At `p_hot = 0.1`, the same default gives only `0.957x`. The body discloses this, but the abstract should state `p_hot = 0.5`.

**M3. No positive real-LLM evidence (needs new experiments).** Table 5 projects from 50 non-random prompts, and no pilot reaches `0.80x`. This is acceptable for a workshop because it is stated plainly.

**M4. Modest novelty (inherent).** The method combines Buehler inversion, Berger–Boos and Neyman allocation. The new element, the random cap, binds with probability at most `8.5e-175` in the large operating designs.

## Minor issues

1. **Wrong row count:** Table A5 is called a "17-row" matrix, also in the Table 2 note. I count 18 distinct regimes across 25 printed rows.
2. **Duplicate configuration:** In Table A4, `real_exp2, k=64, G=8, n=1,100` appears under both `C=10k` and `C=40k`, with miscoverage `0.370` and `0.330`. The gap is within MC noise, but the rows should be merged or explained.
3. **Rounding:** Table A4 gives `beta_01_01` `R₂₅₆` as `0.453`. The exact value is `0.4537`, so `0.454`.
4. **Power claim:** The text says power rises for all `τ ∈ [0.02, 0.05]` except `(2%, 0.025)`. Unconditional `Fixed` also loses at `(1%, 0.025)`. Limit the claim to `Fixed-BB`.
5. **Table 1 designs:** It tests oracle split `(1100, 190)`, not deployable `(1100, 185)` or `(1100, 54)`. Theorem 1 covers them, but the check should match the headline designs.
6. **Baseline coverage:** `Online Jensen + CP` is reported for only a few laws. Add `beta_01_10`, where deployable `Fixed` loses.
7. **`real_exp2` provenance:** Prompt source and judge are not described.
8. **Attribution:** Section 5 groups Berger & Boos (1994) with the origin of supremum inversion. Their contribution is the nuisance restriction.
9. **Related work:** Discuss double sampling for binomial data and later work on Buehler limits.
10. **References:** Split the merged Tian/Vinayak entry.
11. **Code:** Provide an anonymized archive at submission, not only "upon publication".

## Needed for TMLR

- A real-LLM study with about 1,000 randomly sampled prompts, including at least one regime where the method should help.
- A `G₁` rule fixed in advance and tested on laws not used to motivate it.
- Judge validation with several annotators, covering unflagged outputs to estimate false negatives.
- A Goal-free rerun of Pilot D, and separation of framing from strict judging in Pilots B and C.
- Wider baselines, including group-sequential designs and `Online Jensen + CP` on every law.
- Stronger theory, such as finite-sample width or optimality results, or a setting where the random cap matters.
- A substantial rewrite, with one message per table.

## Are any fixable blockers or Major Issues remaining?

- **Workshop-level blockers: No.** I found no proof error, validity gap or headline number that fails to reproduce.
- **Fixable Major Issues: Yes, one.** M1 needs an abstract rewrite, one consistent Table 2 format, and shorter results bullets. Adding `p_hot = 0.5` to the abstract resolves the fixable part of M2. Neither needs new experiments.
- **Not fixable by editing:** M3 and M4. They limit the TMLR score more than the workshop score.

I did not check page limits, since the draft is Markdown and no venue template was given.
