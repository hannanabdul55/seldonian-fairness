# Blind review: `tp_pisw_v2_workshop_draft.md`

**Verdict:** No workshop blocker. Math correct, headline numbers reproduce. **Three fixable Major Issues remain**: one false claim, one internally inconsistent table, one unsupported abstract contrast. All fixable without new theory.

**How checked:** Read only draft and Figure 1. Wrote own solver from draft's formulas in `/tmp/blindrev`.

## Proofs

| Result | Status | Note |
|---|---|---|
| Thm 1(i) | Correct | `U < R` gives `P(R) ≤ δ`, then `F_S(S) ≤ δ`. `R = 0` and `R = 1` handled. |
| Thm 1(ii) | Correct | New `p1 ∈ (θ, θ']` dominated through `p1 = θ, q0 = 0`. Upper-envelope bisection stays conservative even if envelope not monotone. |
| Thm 1(iii) | Correct | Needs suffix-max `g̃` in `k1`, which is supplied. |
| Thm 1(iv) | Correct | Union bound fine with data-dependent `I_BB`. `R = 1` case gives `1 − γ/2 > δ − γ`. |
| Prop 1(a)–(c) | Correct | `r*` iff and cap case check out. I reproduce `0.402/0.540` and `0.340/0.379`. |
| Prop 2 | Correct | Integer `m2 ≤ m_ES` and slack condition both verify. Minimum gap `9.3e-4` confirmed, at `(1100, 54)`. |
| Remark 1 | Correct | Tangent and `B_min` right. All 12 `B_min(h0)` entries match within rounding of `h0`. |

Novelty modest: (i) and (iv) are standard Buehler and Berger–Boos arguments. New part is variable-cap suffix-max handling.

## Numbers

**Reproduced:**
- **Table 2:** I recomputed 11 deployable designs. `Fixed` and `Fixed-BB` ratios agree within about `0.002`.
- **Table 4:** all `Fixed` and `Fixed-BB` power entries match. `U_BB(7,0)` is `0.019985` against stated `0.019989`, within tolerance.
- **Table 1:** four small grids checked at stated worst points; match within `5e-5`.
- **MOVER:** worst violations `5.86%` and `5.54%` confirmed.
- **Table 5:** `r*`, `η_feas`, confidence intervals match.
- **Other:** `Jensen + CP` `0.758x` at `G = 63`, Table B1 rates and differences, Table A3 designs all match.

**Not verified:** pilot and selector Monte Carlo, large Table 1 grids, Table A1, raw simulations behind B1, `R64^max`, `poly_*` columns, Table 5 projections, human audits, `real_exp2` raw data, citations.

## Abstract and Figure 1

Numeric ranges all match tables: `37–44%`, `41–51%`, `21–33%`, `21–38%`, `25–44%`, `29–50%`, `0.640–0.922x`, `0.820–1.069x`, `0.659–0.786x`, `0.8–12%`. Figure 1 points match Tables 2 and A2. Interpretation has problems (M1, M3).

## Major Issues

**M1. "Needs `G1 >= 32` to beat `0.80x`" is false; `G1 = 4` envelope undersells method.** Claim sits in Table A2, `p_hot = 0.1`. My worst-case-sized, fully deployable `Fixed-BB` ratios against oracle `Sub-ES-CP`:

| Law | `G1=4 (1100,185)` | `G1=8 (1100,170)` | `G1=16 (1100,140)` |
|---|---:|---:|---:|
| `p_hot=0.5` | 0.566 | **0.519** | 0.540 |
| `p_hot=0.2` | 0.820 | 0.675 | **0.576** |
| `p_hot=0.1` | 0.957 (draft) | 0.865 | **0.747** |
| `polar_95_05` | 0.565 | **0.548** | 0.601 |
| `polar_98_02` | **0.616** | 0.633 | 0.721 |
| `eps=1e-4` | 0.640 | **0.610** | 0.646 |
| `eps=3e-4` | 0.742 (draft) | **0.730** | 0.783 |

- `G1 = 16` beats `0.80x` at `p_hot = 0.1` even without Berger–Boos (`0.788x`).
- `G1 = 8` beats `G1 = 4` on six of seven laws.
- Abstract's "requires matching `G1` to `p_hot`" therefore too strong: `G1 = 16` stays below `0.80x` on all seven.
- **Fix:** delete false claim, add deployable `G1 ∈ {8, 16}` rows and Figure 1(a) curves, soften abstract. Keep `G1 = 4` as pre-selected default; label new rows post hoc.

**M2. Table A4 sample sizes and spends contradict each other.**
- Row 1 gives `200 (100%)` for `G ∈ {8,16}, k = 256, 51.2k`. Row 2 gives `17%–34%` for same `G`, `k`, budget.
- With `n = 200`, spend `nG/C` is `3.1%–6.3%`. With `n = 1,100`, it is `17.2%–34.4%`.
- At `12.8k`, `n = 200` spends only `12.5%–25%`, not `100%`.
- Likely cause: 200 Monte Carlo trials entered as prompt count. Authors must confirm.
- **Why it matters:** table criticizes a named external method. **Fix:** correct `n` and spend per configuration, confirm miscoverage used those settings.

**M3. Abstract's `Pilot5` contrast lacks evidence.** Text says fixed designs need `G1` matching, "whereas `Pilot5`" succeeds without tuning. But `Pilot5` has no result in soft-`p_hot` Table A2, and loses to untuned deployable `G1 = 4` on all 6/6 cells where compared. **Fix:** add `Pilot5` to Table A2, or drop "whereas" and state the 6/6 loss.

**Not quickly fixable, honestly disclosed:** no positive real-LLM transfer. Acceptable for workshop, main obstacle for journal.

## Minor Issues

1. **Density.** Abstract is ratio list; Table 2 cells hold up to four quantities. Cut abstract to about five numbers, move oracle rows to appendix. Check venue page limit.
2. **PKU range.** Abstract should say `0.808–1.021x` are posterior-predictive projections. `0.808` comes from Jeffreys prior tail with zero observed failures.
3. **Homogeneous baseline.** `Jensen + CP` at `0.758x` is buried in prose. Add to Table 2; against it, two-phase `1.009x` is about `1.33x` worse. Note `G = 63` is oracle-chosen.
4. **Table C1 miscoverage.** `0.055` and `0.058` exceed nominal for a valid bound. Exact values are `0.0489` and `0.0485`. Report those, or add Monte Carlo error.
5. **`BetaPost` claim.** "Scale-transferable" generous: failure rate is `13.6% [9.7, 18.4]` on `400->200` against implied `10%`.
6. **Tolerance footnote.** Lists Berger–Boos cells at `1e-4` but Table 4 at `1e-5`. State Table 4 `Fixed-BB` explicitly, since `τ = 0.020` depends on it.
7. **`0.604x` vs `0.605x`.** Worst-case `Fixed` differs between Tables 2 and A2; note explains only oracle pair.
8. **Wording.** "Strictly conservative" should be "conservative". "`C_{1-γ}` scarcely truncates `δ−γ`" is garbled.
9. **Pilots use unconditional bound**, though Berger–Boos is recommended. Say why, or add it.
10. **Free prompts.** Headline gains use 1,100 prompts against about 200–280. Point to Table A3 in main text.

## For TMLR

- Positive result on at least one real model, with random prompt sample and several hundred prompts or more.
- Multiple annotators, agreement statistics, measured judge false negatives.
- Clean `Pilot D` rerun without `Goal:` artifact; unconfounded `Pilot B`/`C`.
- Principled default for `G1`, such as minimax over a stated law class.
- Sharper novelty statement against Buehler, Berger–Boos, Li (2026).
- Released code and major restructuring for readability.

## Scores

- **Workshop: 7/10.** Accept, conditional on M1–M3. Correct theory, reproducible numbers, unusually candid negatives.
- **TMLR: 5/10.** Not ready; real-data evidence and presentation fall short.
- **Confidence: 4/5.** High on proofs and exact tables, lower on unverified items.

## Explicit answer

- **Fixable workshop-level blockers remaining? No.** Nothing invalidates theorems or headline deployable results.
- **Fixable Major Issues remaining? Yes, three.** M1 needs a few exact runs plus rewording. M2 needs table correction and configuration check. M3 needs one sentence rewritten, or one added column. Fix all before submission.
