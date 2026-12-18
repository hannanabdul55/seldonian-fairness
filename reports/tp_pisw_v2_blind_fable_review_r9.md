# Blind review: `tp_pisw_v2_workshop_draft.md`

**Provenance.** I read only the draft. I also wrote fresh solvers from its definitions, in `/tmp/blindrev`, and opened no repo script, review or JSON. My solver searches a refined grid, so it is not certified.

I could not check MC-only cells, pilot data, SABER runs, `real_exp2` results, or whether the 2025–26 citations exist.

## Verdict

Theorem 1, Proposition 1 and Remark 1 are correct, and the headline exact cells reproduce. Remaining problems are mostly claims that contradict the paper's own tables, plus one Figure 1 point that looks wrong.

| | |
|---|---|
| **Workshop** | **6.5/10** (about 7.5 after fixes) |
| **TMLR** | **4.5/10** |
| **Confidence** | **4/5** |
| **Fixable workshop blockers remaining?** | **Yes: M1–M4.** All are text fixes except one Figure 1 rerun |

## Proof check

| Result | Status | Notes |
|---|---|---|
| Thm 1(i) | Correct | `U < R` gives `P(R) ≤ δ`, then `F_S(S) ≤ δ`. The `R = 0`, `R = 1` and `M_2 = 0` cases hold. |
| Thm 1(ii) | Correct | The case `p_1 ∈ (θ, θ']` is handled properly through `q_0(θ,θ) = 0`. |
| Thm 1(iii) | Correct | `q_0(θ,·)` is decreasing in `p_1`, so the corner bound is valid. |
| Thm 1(iv) | Correct | The union bound, `R = 1` case (`1 − γ/2 > δ − γ`) and both monotonicity cases hold. |
| Prop 1(a) | Correct | Algebraic identity verified. |
| Prop 1(b) | Correct | Lagrangian, `r*` and `η_feas` verified. |
| Prop 1(c) | Formula correct, commentary wrong | See M4. The proof should also cite convexity to show the cap boundary is optimal. |
| Remark 1 | Correct | All 12 `b_min` values in Table C1 match to about 0.015. It covers only two-value witnesses evaluated with `u_CP`. |

**Two proof-text gaps:**
- Section 2.1 credits "exchangeability" for the Binomial law. It needs i.i.d. pairs `(I_1, Y)`; exchangeability alone is not enough.
- The paper never says that bisection compares the BnB *upper* bound to `δ`. Conservativeness depends on this.

## Major issues

**M1. The abstract says offline witnesses are "dominated by `Jensen + CP`"; Table C1 contradicts this.**
- `poly_BET_split` wins 6 of 12 cells: all `polar_95_05` and all `real_exp2` (e.g. `0.212` vs `0.228`).
- Remark 1 itself explains why those wins occur.
- *Fix:* "two-value witnesses are dominated by `Jensen + CP`."

**M2. The Berger–Boos "5%–12%" claim is false as scoped.** The text claims it for all "positive-signal Table 2 cells", with trims of `0.032–0.078`. Three such cells fall outside:

| Cell | Relative trim | Ratio units |
|---|---|---|
| `eps = 1e-4` | 4.5% | 0.030 |
| `eps = 3e-4` | 3.0% | 0.022 |
| `(0.295, 0.418, r=40)` | 2.2% | 0.022 |

- The quoted range `0.487–0.708x` also omits `0.723` and `0.962`.
- *Fix:* say "2%–12%, with a tie at `R = 0.5%`", or restrict the claim to Table 3.

**M3. The headline gains are scoped too favourably.**
- **Background flags are omitted.** The abstract gives 38%–45% on "polarized `k ≥ 256` laws at `p_hot = 0.5`". The `eps` rows fit that description but give only 34% and 25%. This matters because the pilots' per-draw flag-rate lower bounds were `2.4e-4` to `1.6e-3`.
- **MC values are presented as exact.** `0.884x` and `0.999x` come from Table A2 (1k MC). My exact sums differ:

| `p_hot` | Paper (MC) | My exact sum |
|---|---|---|
| 0.2 | 0.793 | about 0.80 |
| 0.1 | 0.884 | 0.901 |
| 0.02 | 0.999 | 0.987 |

- The `p_hot = 0.2` point therefore sits on the `0.80x` gate, not clearly below it.
- **"Deployable" is misapplied.** Bolded `(ora)` rows size `m_2` from true-law costs, so they are not deployable. The worst-case rows against oracle-cost `SubES` (`0.562–0.628x`) are the honest deployable result and deserve the headline. `Fixed-BB`, the recommended method, has no worst-case rows.

**M4. Two specific technical errors.**
- **Figure 1(b), `eps = 1e-3`:** it shows `F(0.967)`. My exact calculation gives **0.869**, with `η_feas = 0.864`. My solver matched the paper within about 0.002 on the five Table 2 cells I reran, so check this point and its `P(0.950)` partner. Neither has a source table.
- **Prop 1(c) caveat:** it blames "small-count discreteness" for the gap from `η_feas = 0.402` to `η_cap = 0.540`. Both are asymptotic, so that gap comes from the *prompt cap*. Discreteness explains only `0.540` to `0.599`.

**M5. The rare-risk reversal is structural, and the paper does not say so.**
- At zero hits, the bound equals `1 − δ^{1/m_2}` to solver tolerance, so Phase 1 contributes nothing.
- At equal expected cost, `n_1 > m_ES` forces `m_2 < m_ES`. The method therefore always loses at zero hits.
- Certifying a very safe model is the main Seldonian use case. This deserves a short stated result and a limitation.

**M6. Novelty and practical evidence are thin.**
- The paper concedes the variable cap binds with probability `≤ 8.5e-175` in operating designs. There the method is Buehler inversion with a studentized ordering plus Berger–Boos.
- No real-LLM pilot meets the gate, and `real_exp2_perm` ties.
- The disclosure is honest and fine for a workshop, but it limits a journal case.

## Minor issues

1. Limitations gives "`0.945–1.021x` on realized non-rejected counts", but Pilot A2 at 60k is `0.942`.
2. Table 1 maxima depend on the grid. On a 0.01-spaced grid I get `0.04996` for `(80, 20)` at `(0.05, 0.78)`, against the reported `0.049658`. For Berger–Boos `(40, 20)` I get `0.04895` against `0.048144`. Validity holds, but the abstract should not suggest a supremum.
3. Table 4 at `τ = 0.030`: I get `90.5%` (paper `89.4%`) at `R = 1%`, and `99.4%` (paper `99.0%`) at `R = 0.5%`. This may be a `tol = 1e-4` effect at the threshold; rerun at `1e-5`.
4. Table 4 omits Berger–Boos, the recommended bound.
5. `Oracle-Sel64` is not a true oracle. It loses to `Fixed` on `polar_98_02` (`0.680` vs `0.667`), so call it "true-law quadrature selector".
6. Table A2 says `p_hot = 0.2` "Requires `G1 >= 16`", yet `G1 = 8` already gives `0.670`.
7. The normal-approximation condition `m_2 q_0 ≥ 5` fails in most headline cells (`2.92`, `0.85`, `0.61`). Say that Prop 1 is only a heuristic there.
8. `real_exp2_perm (625, 184)` is bolded although it is post-hoc and MC.
9. Appendix B's count of unsafe candidates reaching `D_s` omits the `2` for `Naive_ValUB <= 0.203` on `(200,40) -> (1000,200)`.
10. `r` means both cost ratio and `k/G`; `b` is also overloaded.
11. The abstract is close to unreadable, Table 2 packs several values into each cell, and Figure 1 is ASCII. Keep three or four headline numbers and draw a real figure.

## What checked out

- **Costs and designs:** all parametric `k ≥ 256` and synthetic red-teaming `m_2` and `m_ES` sizes, plus the cost percentages I recomputed.
- **`SubES`:** all 16 widths and miss rates I recomputed.
- **Two-phase ratios:** `0.599/0.562`, `0.564/0.497`, `0.667/0.618` and `0.984/0.962`.
- **Baselines:** five `MOVER` and five `Bonf-CP` ratios, and `MOVER` miscoverage of `5.54%` and `5.86%`.
- **Table 4:** every `Fixed` entry except the two above, to rounding.
- **Table 5:** all `r*` and `η_feas` values, and the prompt CIs.
- **Table B1:** all NSF rates and paired differences, and the prior `0.4505`.

## Needed for TMLR

1. A positive real-LLM result, or a reframing as a negative or methods study with a larger, randomly sampled prompt set.
2. A Pilot D rerun without the `Goal:` artifact, and framing separated from strict judging in Pilots B and C.
3. Multiple annotators, with judge false negatives measured on unflagged outputs.
4. Worst-case-sized Berger–Boos as the primary method throughout, with exact sums replacing MC.
5. A sharper theoretical contribution, such as the zero-hit result, optimality of the ordering, or a finite-sample crossover.
6. A direct comparison with Li (2026) and with active or betting-based two-phase estimators.
7. Certified numerics: interval arithmetic or a stated floating-point error bound.

**Recommendation:** weak accept for a workshop once M1–M4 are fixed, with M5 added to the limitations. Not ready for TMLR.
