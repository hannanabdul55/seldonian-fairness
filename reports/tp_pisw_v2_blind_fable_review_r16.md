# Review: "Exact Finite-Sample Two-Phase Certification for Multi-Attempt LLM Failure Risk"

**Verdict:** Accept at workshop. I found no proof errors and no workshop-level blockers. The TMLR version needs new evidence, not more editing.

**What I used:** only the draft and Figure 1. I wrote my own solver from the paper's definitions (sup over a `p1` grid, not their `BnB`) and recomputed the numbers outside the repo.

## Proof check

| Claim | Status | Notes |
|---|---|---|
| Theorem 1(i) | Correct | `U < R` implies `P(R) ≤ δ`, which implies `F_S(S) ≤ δ`. The `R = 0`, `R = 1` and `M2 = 0` cases are handled. |
| Theorem 1(ii) | Correct | The newly included `p1 ∈ (θ, θ']` are handled through `q0(θ,θ) = 0`. Bisection stays conservative even if the `BnB` envelope is not monotone, because `P` is. |
| Theorem 1(iii) | Correct | `q0(θ,·)` decreases in `p1`, and `g̃` is non-increasing in both arguments. |
| Theorem 1(iv) | Correct | The `γ + (δ−γ)` split, the `R = 1` case at `p1* = L`, and monotonicity on `[L,1)` all hold. |
| Proposition 1(a)–(c) | Correct | I re-derived the identity, the `r*` condition and the strict convexity in (c). |
| Proposition 2 | Correct | This includes the integer slack condition. I reproduced the minimum gap (`9.3e-4`, at `(1100,54)`) and the stated `δ=0.025, m2=1, n1=10` violation. |
| Remark 1 | Correct | The tangent-line algebra holds, and my `B_min(h0)` matches Table C1 to about `0.02`. |

## Number check

**Reproduced:**
- **Tables 2, A2 and A5:** 27 deployable `Fixed-BB` ratios match within about `0.002`. The unconditional `Fixed` ratios I ran also match.
- **Table 4:** every entry I recomputed matches (all `Fixed` and `Fixed-BB` entries).
- **Table 1:** the five small-design maxima match within `5e-5`. On 72 extra checks for `(20,10)` and `(12,8)`, the worst miscoverage was `0.0487`.
- **Other values:**
  - all `r*` and `η` values in Table 5
  - `η_feas` and `η_cap` in Table A3
  - `Jensen + CP` at `0.758x` (`G=63, n=1091`)
  - parametric `Jensen + CP` in Table C1
  - the `0.4505` prior in Appendix B
- **Arithmetic:** Table B1 rates and differences are consistent. Figure 1 matches its tables.

**Not independently verified:**
- pilot and `Quad-Sel64` Monte Carlo cells
- the other Table 3 methods, including the `MOVER` violation rates
- Tables A1 and A4, and the `real_exp2` rows
- the Table B1 simulation counts
- `poly_BET` and `poly_EB`
- the large-design Table 1 searches

## Strengths
- Validity is proved under random caps, including the edge cases.
- The baseline is strong: deployable designs are compared with a full-spend, oracle-cost Clopper–Pearson.
- Negative results are prominent, and Proposition 2 is a useful structural warning.

## Major issues
None can be fixed by editing. Both are disclosed limits on the contribution.

1. **No positive real-LLM evidence.** All substantial gains are on synthetic laws, and the headline regime (`p_hot = 0.5`, zero noise) is the one the 4-draw screen suits.
2. **Modest theoretical novelty.** The paper itself says the operating designs reduce to Buehler's product-of-binomials inversion. The new parts are the cap handling, the Berger–Boos integration and the zero-hit result.

## Minor issues

**Fix before submission**
1. **Table A2 note omits two laws.** It says `G1 = 16` stays below `0.80x` across "all eight" `k = 256` laws tested, and names only `k = 1024` as unswept. Table A5 has two more such laws:

   | Law | `G1=16` (mine) | `G1=8` (mine) | `G1=4` (paper) |
   |---|---|---|---|
   | `polar_99_01` | `0.775x` | `0.714x` | `0.680x` |
   | `polar_995_005` | **`0.901x`** | `0.847x` | `0.791x` |

   The second breaks the pattern. Report both and limit the claim to `R ≥ 2%`.
2. **Prompt-pool dependence is missing from Limitations.** The gains use `1,100` distinct prompts against `200–284`. The paper's own sweep gives `0.760x` at a cap of `500`. This belongs in Limitations, and ideally the abstract.
3. **"Negative result" is too strong for Section 4.** With 50 prompts, the `r*` intervals run as wide as `[0.001, 643]`, and the `±` values exclude prompt uncertainty. "Inconclusive; no evidence of gain" is more accurate.
4. **Abstract endpoints are not in Table 2.** The `41%`, `21%` and `29%` figures come from `polar_70_30`, `polar_995_005` and `RT (0.30, 0.100)`. Add those rows or cite Table A5.

**Technical clarity**

5. The hard-budget-cap claim needs one more line: `U` is non-decreasing in `X2` at fixed `X1`.
6. Theorem 1(ii) mixes a mathematical statement with floating-point caveats. Move the caveats to a remark.
7. Proposition 2 reports the numerical gap only for `k1 ≥ 1`. Also state that `S(0,1) > S(0,0)`.
8. Remark 1 should state `h0 ∈ [0,1]`. The abstract should say "Clopper–Pearson-evaluated two-value bounds".
9. The "uncapped" run (`n1 = 3580`) uses `f1 = 0.25`, not the optimum (`n1* ≈ 4521`). It is not directly comparable with `η_feas = 0.402`.
10. The gap from `0.540` to `0.599` is attributed to discreteness without a test. Say "likely".
11. The `0.808–1.021x` range excludes Pilot D's `G1 = 1` counterfactual (`1.126x`). Say so.

**Presentation**

12. Bold is inconsistent. It is defined as "deployable", but Table A1 bolds oracle methods and Table B1 bolds a `p = 0.138` difference.
13. The main text is probably too long for many workshops. Table 3 or the cost-sizing details could move to the appendix.
14. Code is only promised on publication. Include an anonymized archive with the submission.

## Readability
- **Abstract:** accurate but overloaded. "Excess width" is undefined, and the last sentence packs in five negative results. Keep the problem, the guarantee, one gain range, and one sentence on limits.
- **Table 2:** the clearest table. The deployable and oracle labels work, and the negative row helps.
- **Results bullets:** correct where checked, but too dense. The rare-risk bullet has over a dozen numbers. Open each with a plain-language takeaway and leave the rest to the tables.

## Scores

| | Score |
|---|---|
| **Workshop** | **7/10** (accept) |
| **TMLR** | **5/10** (major revision) |
| **Confidence** | **4/5** |

## Needed for TMLR
1. A real-LLM study with several hundred or more randomly sampled prompts, run end to end with actual certificates.
2. Human-validated judge error rates, including false negatives, with more than one annotator.
3. At least one realistic setting with a clear gain, or a reframing around when two-phase allocation fails.
4. A pre-specified rule for choosing `G1`, tested on held-out laws.
5. Interval arithmetic, or a rigorous bound on numerical error, to support "exact".
6. Released code, and a sharper theoretical comparison with Buehler and Li. I did not check the citations, including Li (2026).

## Are any fixable workshop-level blockers or fixable Major Issues remaining?

**No to both.** The two Major Issues need new experiments or new theory, and the draft already discloses them. Minor issues 1–4 are short text fixes; make them before submitting, especially the omitted `0.901x` result.

---
*Housekeeping: a loose glob briefly put two of my scratch files in `/tmp/rev.I2a2`, a folder from another session. I saw its file names but opened none of its files, and I removed mine. My scripts are in `/tmp/rev.Jibr`; no repo files were changed.*
